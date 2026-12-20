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


def _transcode_wav_to_mp3(wav_path: Path, mp3_path: Path, *, bitrate: str = "192k") -> bool:
    tmp_mp3 = mp3_path.with_name(f".{mp3_path.name}.part.mp3")
    res = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", bitrate, str(tmp_mp3)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and tmp_mp3.is_file() and tmp_mp3.stat().st_size > 0:
        tmp_mp3.replace(mp3_path)
        return True
    tmp_mp3.unlink(missing_ok=True)
    return False


def _load_eval_duration_map(data_root: Path) -> dict[str, float]:
    eval_jsonl = data_root / "packed" / "eval_frozen.jsonl"
    if not eval_jsonl.is_file():
        return {}
    out: dict[str, float] = {}
    for line in eval_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("example_id"):
            out[str(row["example_id"])] = float(row.get("duration_sec") or 24.0)
    return out


def render_eval_run_audio(
    data_root: Path,
    *,
    run_name: str,
    fmt: str = "mp3",
    bitrate: str = "192k",
    workers: int = 6,
    timeout_sec: float = 150.0,
    asset_cache: Path | None = None,
) -> dict[str, Any]:
    """Locally render all compiled Strudel predictions for an eval run into compact MP3 (or WAV) for QA Studio."""
    import tempfile

    from tunevlm.strudel.renderer import render_strudel_wav

    root = Path(data_root).resolve()
    eval_dir = root / "eval_results" / run_name
    preds_path = eval_dir / "predictions.jsonl"
    if not preds_path.is_file():
        raise FileNotFoundError(f"Missing predictions.jsonl for eval run: {preds_path}")

    out_dir = eval_dir / "rendered_audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (asset_cache or Path(".cache/strudel-assets")).resolve()
    dur_map = _load_eval_duration_map(root)

    preds = [json.loads(line) for line in preds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    compiled = [p for p in preds if p.get("compile_valid") and (p.get("strudel_code") or "").strip()]
    ext = ".mp3" if fmt == "mp3" else ".wav"
    pending = [p for p in compiled if not (out_dir / f"{p['example_id']}{ext}").is_file()]
    skipped = len(compiled) - len(pending)

    print(
        f"[eval-render] {run_name}: {len(pending)} pending / {len(compiled)} compiled "
        f"(cached={skipped}, fmt={fmt}, workers={workers}) -> {out_dir}",
        flush=True,
    )

    rendered = 0
    failed: list[str] = []

    def _render_one(pred: dict[str, Any]) -> tuple[str, bool]:
        ex_id = str(pred["example_id"])
        target = out_dir / f"{ex_id}{ext}"
        dur = min(35.0, max(16.0, dur_map.get(ex_id, 24.0)))
        if fmt == "wav":
            res = render_strudel_wav(str(pred["strudel_code"]), target, cache_dir, seconds=dur, timeout_sec=timeout_sec)
            ok = bool(res.valid and target.is_file())
            if not ok:
                target.unlink(missing_ok=True)
            return ex_id, ok

        with tempfile.TemporaryDirectory(prefix="tunevlm-mp3-") as tmpdir:
            tmp_wav = Path(tmpdir) / f"{ex_id}.wav"
            res = render_strudel_wav(str(pred["strudel_code"]), tmp_wav, cache_dir, seconds=dur, timeout_sec=timeout_sec)
            if not (res.valid and tmp_wav.is_file()):
                return ex_id, False
            return ex_id, _transcode_wav_to_mp3(tmp_wav, target, bitrate=bitrate)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_render_one, p) for p in pending]
        for idx, fut in enumerate(as_completed(futs), 1):
            ex_id, ok = fut.result()
            if ok:
                rendered += 1
            else:
                failed.append(ex_id)
            if idx % 20 == 0 or idx == len(pending):
                print(
                    f"[eval-render] {run_name}: {idx}/{len(pending)} done (ok={rendered}, failed={len(failed)})",
                    flush=True,
                )

    total_bytes = sum(p.stat().st_size for p in out_dir.glob(f"*{ext}"))
    return {
        "run_name": run_name,
        "format": fmt,
        "out_dir": str(out_dir),
        "compiled_total": len(compiled),
        "already_rendered": skipped,
        "newly_rendered": rendered,
        "total_audio_files": skipped + rendered,
        "failed_count": len(failed),
        "failed_ids": failed[:15],
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }
