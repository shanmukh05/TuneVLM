#!/usr/bin/env python3
"""In-container Stage 2 Multimodal SFT runner for Hugging Face Jobs.

Runs strictly on HF GPU hardware while keeping ALL checkpoints in the existing
Modal Volume (`tunelm-v2-data/checkpoints/<output_subdir>/`) and mounting the
private HF dataset (`tensorfiend/code2music-omni`) read-only at `/data`.
Never uploads SFT1 or intermediate SFT2 adapters to HF Model Hub.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal


def _run(cmd: list[str]) -> None:
    print(f"[hf-sft] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def _pull_modal_dir(vol_name: str, remote_path: str, local_parent: Path) -> None:
    local_parent.mkdir(parents=True, exist_ok=True)
    _run(["modal", "volume", "get", "--force", vol_name, remote_path, str(local_parent) + "/"])


def _list_modal_subdirs(vol: modal.Volume, remote_dir: str) -> list[str]:
    try:
        entries = vol.listdir(remote_dir, recursive=False)
    except Exception:
        return []
    out: list[str] = []
    for e in entries:
        p = getattr(e, "path", "") or ""
        name = Path(p).name
        if name:
            out.append(name)
    return out


class ModalCheckpointSyncer:
    """Incrementally uploads every new/updated file under local out_dir to Modal Volume."""

    def __init__(self, vol_name: str, local_out_dir: Path, remote_ckpt_dir: str) -> None:
        self.vol = modal.Volume.from_name(vol_name)
        self.local_out_dir = local_out_dir
        self.remote_ckpt_dir = remote_ckpt_dir.rstrip("/")
        self._uploaded: dict[str, tuple[int, int]] = {}

    def sync(self) -> None:
        if not self.local_out_dir.is_dir():
            return
        pending: list[tuple[Path, str, tuple[int, int]]] = []
        for fpath in sorted(self.local_out_dir.rglob("*")):
            if not fpath.is_file():
                continue
            rel = fpath.relative_to(self.local_out_dir).as_posix()
            st = fpath.stat()
            sig = (st.st_size, st.st_mtime_ns)
            if self._uploaded.get(rel) == sig:
                continue
            pending.append((fpath, rel, sig))

        if not pending:
            return

        total_mb = sum(sig[0] for _, _, sig in pending) / (1024 * 1024)
        t0 = time.monotonic()
        print(
            f"[modal-sync] Uploading {len(pending)} file(s) ({total_mb:.1f} MB) -> "
            f"{self.remote_ckpt_dir}/ ...",
            flush=True,
        )
        with self.vol.batch_upload(force=True) as batch:
            for fpath, rel, _ in pending:
                batch.put_file(str(fpath), f"{self.remote_ckpt_dir}/{rel}")
        for _, rel, sig in pending:
            self._uploaded[rel] = sig
        dt = time.monotonic() - t0
        print(
            f"[modal-sync] Synced {len(pending)} file(s) ({total_mb:.1f} MB) in {dt:.1f}s!",
            flush=True,
        )


def _stage_sft_media_to_local_nvme(src_root: Path, dst_root: Path, train_jsonl_rel: str, max_frames: int = 24) -> Path:
    """Copy ONLY the JSONL + exact Stage 2 images & sampled video frames onto fast local NVMe.

    Eliminates remote HF FUSE latency (~15k small JPEG reads per epoch) in ~20s once at startup.
    """
    dst_root.mkdir(parents=True, exist_ok=True)
    src_jsonl = src_root / train_jsonl_rel
    dst_jsonl = dst_root / train_jsonl_rel
    dst_jsonl.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_jsonl, dst_jsonl)

    # Collect every unique image & subsampled video frame actually read by the collator
    def _sub_idx(n: int, k: int) -> list[int]:
        if n <= k:
            return list(range(n))
        if k <= 1:
            return [0]
        return [round(i * (n - 1) / (k - 1)) for i in range(k)]

    needed: set[str] = set()
    with src_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            for p in row.get("images") or []:
                if p:
                    needed.add(p)
            vframes = [p for p in (row.get("video_frames") or []) if p]
            if vframes:
                for idx in _sub_idx(len(vframes), max_frames):
                    needed.add(vframes[idx])

    file_list = sorted(needed)
    t0 = time.monotonic()
    print(f"[hf-sft] Staging {len(file_list)} Stage 2 media files from {src_root} -> {dst_root} (32 threads)...", flush=True)

    def _copy_one(rel: str) -> int:
        s = src_root / rel
        d = dst_root / rel
        if d.is_file():
            return d.stat().st_size
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
        return d.stat().st_size

    total_bytes = 0
    with ThreadPoolExecutor(max_workers=32) as pool:
        for sz in pool.map(_copy_one, file_list):
            total_bytes += sz

    dt = time.monotonic() - t0
    print(
        f"[hf-sft] Staged {len(file_list)} files ({total_bytes / (1024 * 1024):.1f} MB) to local NVMe in {dt:.1f}s!",
        flush=True,
    )
    return dst_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TuneVLM SFT on HF GPU with Modal Volume checkpoint sync")
    parser.add_argument("--stage", default="sft_stage2", help="Stage config name (default: sft_stage2)")
    parser.add_argument("--data-root", default="/data", help="Mounted HF dataset path (default: /data)")
    parser.add_argument("--work-dir", default="/work", help="Local NVMe scratch dir (default: /work)")
    parser.add_argument("--modal-volume", default="tunelm-v2-data", help="Modal Volume name")
    parser.add_argument("--run-tag", default="v21", help="Suffix for W&B stage_name (default: v21)")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per_device_train_batch_size")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient_accumulation_steps")
    parser.add_argument("--num-workers", type=int, default=None, help="Override dataloader_num_workers")
    parser.add_argument("--no-stage-local", action="store_true", help="Read media directly from --data-root")
    parser.add_argument("--smoke-steps", type=int, default=None, help="Optional smoke step limit")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    ckpt_root = work_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_CACHE", str(work_dir / "hf_cache"))
    os.environ.setdefault("TORCH_HOME", str(work_dir / "torch_cache"))
    os.environ["TUNEVLM_REPO_ROOT"] = str(Path(__file__).resolve().parent.parent)

    print("[hf-sft] GPU info:", flush=True)
    subprocess.run(["nvidia-smi"], check=False)

    # Verify local NVMe dataset (extracted from fast single-file tar or mounted at --data-root)
    data_root = Path(args.data_root)
    train_jsonl = data_root / "packed" / "train_sft_stage2.jsonl"
    if not train_jsonl.is_file():
        raise FileNotFoundError(
            f"Missing {train_jsonl}. Contents of {data_root}: "
            f"{list(data_root.iterdir()) if data_root.exists() else 'MISSING'}"
        )
    print(f"[hf-sft] Verified local NVMe dataset: {train_jsonl} ({train_jsonl.stat().st_size / 1e6:.1f} MB)", flush=True)

    from tunevlm.train.config import load_train_config
    from tunevlm.train.sft import run_sft_stage

    cfg = load_train_config(
        args.stage,
        data_root=data_root,
        checkpoints_dir=ckpt_root,
    )
    if args.run_tag:
        cfg["stage_name"] = f"{cfg['stage_name']}_{args.run_tag}"

    tcfg = cfg["training"]
    if args.batch_size is not None:
        tcfg["per_device_train_batch_size"] = args.batch_size
    if args.grad_accum is not None:
        tcfg["gradient_accumulation_steps"] = args.grad_accum
    if args.num_workers is not None:
        tcfg["dataloader_num_workers"] = args.num_workers
    print(
        f"[hf-sft] Training config: bs={tcfg['per_device_train_batch_size']} "
        f"grad_accum={tcfg['gradient_accumulation_steps']} "
        f"eff_bs={tcfg['per_device_train_batch_size'] * tcfg['gradient_accumulation_steps']} "
        f"workers={tcfg['dataloader_num_workers']} epochs={tcfg['num_train_epochs']}",
        flush=True,
    )

    if not args.no_stage_local and str(data_root) == "/data":
        local_data = _stage_sft_media_to_local_nvme(
            src_root=data_root,
            dst_root=work_dir / "local_data",
            train_jsonl_rel=str(cfg["dataset_file"]),
            max_frames=int(cfg.get("video", {}).get("max_frames", 24)),
        )
        cfg["paths"]["data_root"] = str(local_data)
    # All Stage 2 media is already on fast local NVMe — disable silent network fallback!
    cfg["paths"]["hf_dataset_repo"] = None
    output_subdir = str(tcfg["output_subdir"])
    resume_rel = tcfg.get("resume_adapter_path")

    # 1. Pull Stage 1 adapter directly from Modal Volume (never uploaded to HF!)
    if resume_rel:
        resume_local = ckpt_root / resume_rel
        if not (resume_local / "adapter_config.json").is_file():
            remote_resume = f"checkpoints/{resume_rel}"
            print(f"[hf-sft] Pulling resume adapter from Modal Volume: {remote_resume} ...", flush=True)
            _pull_modal_dir(args.modal_volume, remote_resume, resume_local.parent)
        if not (resume_local / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"Expected adapter_config.json at {resume_local} after modal volume get; "
                f"found: {list(resume_local.parent.rglob('*'))[:20]}"
            )
        print(f"[hf-sft] Stage 1 resume adapter ready: {resume_local}", flush=True)

    # 2. Check Modal Volume for any prior checkpoints of this run (enables seamless auto-resume)
    out_dir = ckpt_root / output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    vol = modal.Volume.from_name(args.modal_volume)
    remote_out_dir = f"/checkpoints/{output_subdir}"
    existing_remote = _list_modal_subdirs(vol, remote_out_dir)
    remote_ckpts = sorted(
        [n for n in existing_remote if n.startswith("checkpoint-")],
        key=lambda s: int(s.split("-")[-1]),
    )
    if remote_ckpts:
        latest_ckpt = remote_ckpts[-1]
        print(f"[hf-sft] Found existing Modal checkpoint {latest_ckpt}; pulling for auto-resume...", flush=True)
        _pull_modal_dir(args.modal_volume, f"checkpoints/{output_subdir}/{latest_ckpt}", out_dir)

    syncer = ModalCheckpointSyncer(
        vol_name=args.modal_volume,
        local_out_dir=out_dir,
        remote_ckpt_dir=remote_out_dir,
    )
    # Mark any resumed checkpoint files as already uploaded so we don't re-upload them
    for fpath in out_dir.rglob("*"):
        if fpath.is_file():
            rel = fpath.relative_to(out_dir).as_posix()
            st = fpath.stat()
            syncer._uploaded[rel] = (st.st_size, st.st_mtime_ns)

    # 3. Run Stage 2 Multimodal SFT (no HF model push; every checkpoint synced to Modal Volume!)
    summary = run_sft_stage(
        cfg,
        smoke_steps=args.smoke_steps,
        no_push_to_hub=True,
        on_checkpoint_save=syncer.sync,
    )
    syncer.sync()
    print("[hf-sft] TRAINING + MODAL SYNC COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
