"""Sync frozen evaluation media and Modal eval run outputs locally into `datasets/v2/` for QA Studio viewing."""

from __future__ import annotations

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def collect_frozen_eval_media_paths(data_root: Path, *, include_mp4: bool = True) -> list[str]:
    """Return sorted unique canonical `samples/...` media paths referenced by `eval_frozen*.jsonl`."""
    packed = data_root / "packed"
    eval_jsonl = packed / "eval_frozen.jsonl"
    ref_jsonl = packed / "eval_frozen_references.jsonl"
    if not eval_jsonl.is_file():
        raise FileNotFoundError(f"Missing frozen eval split: {eval_jsonl}")

    paths: set[str] = set()
    for line in eval_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for p in row.get("images") or []:
            if p:
                paths.add(str(p))
        for p in row.get("video_frames") or []:
            if p:
                paths.add(str(p))
        if include_mp4 and row.get("video_path"):
            paths.add(str(row["video_path"]))

    if ref_jsonl.is_file():
        for line in ref_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("reference_audio_path"):
                paths.add(str(row["reference_audio_path"]))

    return sorted(paths)


def sync_eval_media_to_local(
    data_root: Path,
    *,
    modal_volume: str = "tunelm-v2-data",
    hf_repo: str = "tensorfiend/code2music-omni",
    include_mp4: bool = True,
    workers: int = 16,
) -> dict[str, Any]:
    """Download all frozen eval media (images, video frames, mp4s, reference WAVs) locally under `data_root`."""
    root = Path(data_root).resolve()
    all_rels = collect_frozen_eval_media_paths(root, include_mp4=include_mp4)
    missing = [rel for rel in all_rels if not (root / rel).is_file()]
    if not missing:
        return {
            "data_root": str(root),
            "total_files": len(all_rels),
            "already_local": len(all_rels),
            "downloaded": 0,
            "failed": 0,
        }

    # Prefer fast parallel Modal Volume read_file (falls back to HuggingFace if needed)
    vol = None
    try:
        import modal

        vol = modal.Volume.from_name(modal_volume)
    except Exception:
        vol = None

    hf_token = os.environ.get("HF_TOKEN")
    downloaded = 0
    failed: list[str] = []

    def _fetch_one(rel: str) -> tuple[str, bool]:
        dst = root / rel
        if dst.is_file():
            return rel, True
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.part")

        # 1. Try Modal Volume (maps samples/<stage>/... -> stages/<stage>/...)
        if vol is not None:
            vol_candidates = [rel]
            if rel.startswith("samples/"):
                vol_candidates.insert(0, rel.replace("samples/", "stages/", 1))
            for vpath in vol_candidates:
                try:
                    with tmp.open("wb") as fh:
                        for chunk in vol.read_file(vpath):
                            fh.write(chunk)
                    if tmp.stat().st_size > 0:
                        tmp.replace(dst)
                        return rel, True
                except Exception:
                    tmp.unlink(missing_ok=True)

        # 2. Fallback to private HuggingFace dataset repo
        if hf_repo:
            try:
                import shutil

                from huggingface_hub import hf_hub_download

                cached = Path(
                    hf_hub_download(
                        repo_id=hf_repo,
                        repo_type="dataset",
                        filename=rel,
                        token=hf_token,
                    )
                )
                shutil.copyfile(cached, tmp)
                tmp.replace(dst)
                return rel, True
            except Exception:
                tmp.unlink(missing_ok=True)

        return rel, False

    print(
        f"[eval-sync] Downloading {len(missing)}/{len(all_rels)} frozen eval media files -> {root} "
        f"({workers} workers)...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_fetch_one, rel) for rel in missing]
        for idx, fut in enumerate(as_completed(futs), 1):
            rel, ok = fut.result()
            if ok:
                downloaded += 1
            else:
                failed.append(rel)
            if idx % 200 == 0 or idx == len(missing):
                print(
                    f"[eval-sync] Progress: {idx}/{len(missing)} (ok={downloaded}, failed={len(failed)})",
                    flush=True,
                )

    return {
        "data_root": str(root),
        "total_files": len(all_rels),
        "already_local": len(all_rels) - len(missing),
        "downloaded": downloaded,
        "failed": len(failed),
        "failed_samples": failed[:10],
    }


def sync_eval_run_from_modal(
    data_root: Path,
    *,
    run_name: str | None = None,
    modal_volume: str = "tunelm-v2-data",
    sync_all: bool = False,
) -> dict[str, Any]:
    """Pull Modal `eval_results/<run_name>/` (or all eval runs) into `<data_root>/eval_results/`."""
    root = Path(data_root).resolve()
    local_eval_root = root / "eval_results"
    local_eval_root.mkdir(parents=True, exist_ok=True)

    # Also ensure packed/eval_frozen*.jsonl exist locally
    packed_dir = root / "packed"
    if not (packed_dir / "eval_frozen.jsonl").is_file():
        packed_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("eval_frozen.jsonl", "eval_frozen_references.jsonl", "eval_frozen_manifest.json"):
            subprocess.run(
                ["modal", "volume", "get", "--force", modal_volume, f"packed/{fname}", str(packed_dir / fname)],
                check=False,
            )

    if sync_all or not run_name:
        cmd = ["modal", "volume", "get", "--force", modal_volume, "eval_results", str(root)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        ok = res.returncode == 0
    else:
        remote_sub = f"eval_results/{run_name}"
        cmd = ["modal", "volume", "get", "--force", modal_volume, remote_sub, str(local_eval_root)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        ok = res.returncode == 0

    runs = sorted(
        p.name
        for p in local_eval_root.iterdir()
        if p.is_dir() and ((p / "eval_summary.json").is_file() or (p / "metrics.json").is_file())
    )
    return {
        "ok": ok,
        "run_name": run_name or "ALL",
        "local_eval_dir": str(local_eval_root / run_name) if run_name else str(local_eval_root),
        "available_local_runs": runs,
        "stderr": res.stderr.strip() if not ok else "",
    }
