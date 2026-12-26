#!/usr/bin/env python3
"""In-container Stage 3 Audio-Reward GRPO runner for Hugging Face Jobs (1x H200 colocate or 2x H200 server).

Pulls `merged_model` + `stage3_rl_media.tar` directly from Modal Volume `tunelm-v2-data`,
runs `run_grpo_stage` with Node Superdough + CLAP + Audiobox + EmbeddingGemma-2 rewards,
and syncs every `checkpoint-*`, `final_adapter`, and `merged_model` back to Modal Volume.
Never pushes intermediate checkpoints to HF Model Hub.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import modal


def _run(cmd: list[str]) -> None:
    print(f"[hf-grpo] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def _pull_modal_dir(vol_name: str, remote_path: str, local_parent: Path) -> None:
    local_parent.mkdir(parents=True, exist_ok=True)
    _run(["modal", "volume", "get", "--force", vol_name, remote_path, str(local_parent) + "/"])


def _list_modal_subdirs(vol: modal.Volume, remote_dir: str) -> list[str]:
    try:
        entries = vol.listdir(remote_dir, recursive=False)
    except Exception:
        return []
    return [Path(getattr(e, "path", "") or "").name for e in entries if getattr(e, "path", "")]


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
            f"[modal-sync] Uploading {len(pending)} file(s) ({total_mb:.1f} MB) -> {self.remote_ckpt_dir}/ ...",
            flush=True,
        )
        with self.vol.batch_upload(force=True) as batch:
            for fpath, rel, _ in pending:
                batch.put_file(str(fpath), f"{self.remote_ckpt_dir}/{rel}")
        for _, rel, sig in pending:
            self._uploaded[rel] = sig
        print(
            f"[modal-sync] Synced {len(pending)} file(s) ({total_mb:.1f} MB) in {time.monotonic() - t0:.1f}s!",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TuneVLM Stage 3 GRPO on HF GPU with Modal Volume sync")
    parser.add_argument("--data-root", default="/work/local_data", help="Local NVMe RL data dir")
    parser.add_argument("--work-dir", default="/work", help="Local NVMe scratch dir")
    parser.add_argument("--modal-volume", default="tunelm-v2-data", help="Modal Volume name")
    parser.add_argument("--merged-sft-subdir", default="", help="Override grpo.merged_sft_model_subdir")
    parser.add_argument("--output-subdir", default="", help="Override grpo.output_subdir")
    parser.add_argument("--run-tag", default="v21", help="Suffix for W&B stage_name")
    parser.add_argument("--max-steps", type=int, default=None, help="Override grpo.max_steps")
    parser.add_argument("--smoke-steps", type=int, default=None, help="Optional smoke steps (e.g. 3)")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    ckpt_root = work_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    strudel_cache = work_dir / "strudel-cache"
    strudel_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_CACHE", str(work_dir / "hf_cache"))
    os.environ.setdefault("TORCH_HOME", str(work_dir / "torch_cache"))
    os.environ["TUNEVLM_REPO_ROOT"] = str(Path(__file__).resolve().parent.parent)
    os.environ["TUNEVLM_STRUDEL_CACHE"] = str(strudel_cache)

    print("[hf-grpo] GPU info:", flush=True)
    subprocess.run(["nvidia-smi"], check=False)

    from tunevlm.train.config import load_train_config
    from tunevlm.train.grpo import run_grpo_stage

    cfg = load_train_config(
        "grpo_stage3",
        data_root=Path(args.data_root),
        checkpoints_dir=ckpt_root,
    )
    cfg["paths"]["strudel_asset_cache"] = str(strudel_cache)
    cfg["paths"]["hf_dataset_repo"] = None  # All RL media is pre-extracted on fast local NVMe!
    if args.run_tag:
        cfg["stage_name"] = f"{cfg['stage_name']}_{args.run_tag}"
    if args.merged_sft_subdir:
        cfg["grpo"]["merged_sft_model_subdir"] = args.merged_sft_subdir
    if args.output_subdir:
        cfg["grpo"]["output_subdir"] = args.output_subdir
    if args.max_steps is not None:
        cfg["grpo"]["max_steps"] = args.max_steps

    merged_rel = str(cfg["grpo"]["merged_sft_model_subdir"])
    output_subdir = str(cfg["grpo"]["output_subdir"])

    # 1. Pull merged Stage 2 model directly from Modal Volume (~22.3 GB, ~60-90s onto 3 TB NVMe)
    merged_local = ckpt_root / merged_rel
    if not (merged_local / "config.json").is_file():
        remote_merged = f"checkpoints/{merged_rel}"
        print(f"[hf-grpo] Pulling merged Stage 2 model from Modal Volume: {remote_merged} ...", flush=True)
        _pull_modal_dir(args.modal_volume, remote_merged, merged_local.parent)
    if not (merged_local / "config.json").is_file():
        raise FileNotFoundError(f"Expected config.json at {merged_local} after modal volume get.")
    print(f"[hf-grpo] Merged Stage 2 base ready: {merged_local}", flush=True)

    # 2. Check Modal Volume for any prior GRPO checkpoints (enables seamless auto-resume)
    out_dir = ckpt_root / output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    vol = modal.Volume.from_name(args.modal_volume)
    remote_out_dir = f"/checkpoints/{output_subdir}"
    existing_remote = _list_modal_subdirs(vol, remote_out_dir)
    remote_ckpts = sorted(
        [n for n in existing_remote if n.startswith("checkpoint-")],
        key=lambda s: int(s.split("-")[-1]),
    )
    if remote_ckpts and args.smoke_steps is None:
        latest_ckpt = remote_ckpts[-1]
        print(f"[hf-grpo] Resuming from existing Modal checkpoint {latest_ckpt}...", flush=True)
        _pull_modal_dir(args.modal_volume, f"checkpoints/{output_subdir}/{latest_ckpt}", out_dir)

    syncer = ModalCheckpointSyncer(
        vol_name=args.modal_volume,
        local_out_dir=out_dir,
        remote_ckpt_dir=remote_out_dir,
    )
    for fpath in out_dir.rglob("*"):
        if fpath.is_file():
            rel = fpath.relative_to(out_dir).as_posix()
            st = fpath.stat()
            syncer._uploaded[rel] = (st.st_size, st.st_mtime_ns)

    summary = run_grpo_stage(
        cfg,
        smoke_steps=args.smoke_steps,
        no_push_to_hub=True,
        on_checkpoint_save=None if args.smoke_steps is not None else syncer.sync,
    )
    if args.smoke_steps is None:
        syncer.sync()
    print("[hf-grpo] GRPO + MODAL SYNC COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
