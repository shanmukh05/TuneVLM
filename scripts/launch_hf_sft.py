#!/usr/bin/env python3
"""Launch TuneVLM Stage 2 Multimodal SFT on Hugging Face Jobs with Modal Volume checkpoint sync.

- Mounts private HF dataset `tensorfiend/code2music-omni` read-only at `/data`
- Uploads a tiny (<500 KB) code tarball to Modal Volume `tunelm-v2-data/_code_bundles/`
- Pulls Stage 1 adapter directly from Modal Volume inside the HF GPU container (no SFT1 HF upload)
- Syncs every intermediate LoRA checkpoint, `final_adapter`, and `merged_model` back to Modal Volume
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tarfile
import tempfile
import tomllib
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, Volume

REPO_ROOT = Path(__file__).resolve().parent.parent

BUNDLE_ITEMS = (
    "pyproject.toml",
    "configs",
    "prompts",
    "assets",
    "src",
    "scripts/hf_job_sft.py",
)

IGNORE_NAMES = {"__pycache__", ".DS_Store", ".pytest_cache"}


def _read_active_modal_creds() -> tuple[str, str]:
    modal_toml = Path.home() / ".modal.toml"
    if not modal_toml.is_file():
        raise FileNotFoundError(f"Missing {modal_toml}; authenticate Modal locally first.")
    data = tomllib.loads(modal_toml.read_text(encoding="utf-8"))
    active_prof = None
    for name, val in data.items():
        if isinstance(val, dict) and val.get("active"):
            active_prof = val
            print(f"[launch-hf] Using active Modal profile: {name}")
            break
    if active_prof is None:
        for name, val in data.items():
            if isinstance(val, dict) and "token_id" in val and "token_secret" in val:
                active_prof = val
                print(f"[launch-hf] Using Modal profile: {name}")
                break
    if not active_prof:
        raise RuntimeError(f"No Modal token_id/token_secret found in {modal_toml}")
    return str(active_prof["token_id"]), str(active_prof["token_secret"])


def _build_code_tarball(out_tar: Path) -> None:
    def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(ti.name).parts
        if any(p in IGNORE_NAMES or p.endswith(".pyc") for p in parts):
            return None
        return ti

    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in BUNDLE_ITEMS:
            full = REPO_ROOT / rel
            if not full.exists():
                raise FileNotFoundError(f"Missing required bundle item: {full}")
            tf.add(full, arcname=rel, filter=_filter)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch TuneVLM SFT on Hugging Face Jobs")
    parser.add_argument("--stage", default="sft_stage2", help="Train stage config (default: sft_stage2)")
    parser.add_argument("--flavor", default="h200", help="HF Jobs GPU flavor (default: h200)")
    parser.add_argument("--timeout", default="6h", help="Max job duration (default: 6h)")
    parser.add_argument("--name", default="tunevlm-sft2-v21", help="HF Job name")
    parser.add_argument("--run-tag", default="v21_r2", help="W&B stage_name suffix (default: v21_r2)")
    parser.add_argument("--batch-size", type=int, default=4, help="per_device_train_batch_size (default: 4 for H200)")
    parser.add_argument("--grad-accum", type=int, default=4, help="gradient_accumulation_steps (default: 4 -> eff_bs=16)")
    parser.add_argument("--num-workers", type=int, default=8, help="dataloader_num_workers (default: 8)")
    parser.add_argument(
        "--image",
        default="pytorch/pytorch:2.12.1-cuda12.6-cudnn9-devel",
        help="Container Docker image",
    )
    parser.add_argument("--modal-volume", default="tunelm-v2-data", help="Modal Volume for checkpoints")
    parser.add_argument("--dataset-repo", default="tensorfiend/code2music-omni", help="HF dataset repo to mount")
    parser.add_argument("--smoke-steps", type=int, default=None, help="Optional smoke steps")
    parser.add_argument("--dry-run", action="store_true", help="Build bundle & print resolved job config without submitting")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env.local")
    hf_gpu_token = os.environ.get("HF_GPU_TOKEN")
    if not hf_gpu_token:
        raise RuntimeError("HF_GPU_TOKEN not found in .env.local")
    wandb_key = os.environ.get("WANDB_API_KEY", "")
    wandb_project = os.environ.get("WANDB_PROJECT", "tunevlm")
    modal_tid, modal_tsec = _read_active_modal_creds()

    remote_bundle = "_code_bundles/tunevlm_sft.tar.gz"
    with tempfile.TemporaryDirectory(prefix="tunevlm-hf-bundle-") as tmpdir:
        tar_path = Path(tmpdir) / "tunevlm_sft.tar.gz"
        _build_code_tarball(tar_path)
        size_kb = tar_path.stat().st_size / 1024.0
        print(f"[launch-hf] Packaged clean code bundle: {size_kb:.1f} KB")
        if not args.dry_run:
            subprocess.run(
                [
                    str(REPO_ROOT / ".venv" / "bin" / "modal"),
                    "volume",
                    "put",
                    "--force",
                    args.modal_volume,
                    str(tar_path),
                    remote_bundle,
                ],
                check=True,
            )
            print(f"[launch-hf] Uploaded bundle -> modal://{args.modal_volume}/{remote_bundle}")

    smoke_flag = f" --smoke-steps {args.smoke_steps}" if args.smoke_steps is not None else ""
    train_flags = (
        f" --run-tag {args.run_tag} --batch-size {args.batch_size} --grad-accum {args.grad_accum} "
        f"--num-workers {args.num_workers} --no-stage-local{smoke_flag}"
    )
    media_tar_remote = "_code_bundles/stage2_v21_media.tar"
    bootstrap_cmd = (
        "set -euo pipefail && "
        "mkdir -p /work/app /work/hf_cache /work/local_data && "
        "pip install -q --break-system-packages uv && "
        "uv pip install --python $(which python3) --break-system-packages --no-cache "
        "'transformers>=5.10.0' 'peft>=0.14.0' 'accelerate>=1.4.0' 'liger-kernel>=0.5.10' "
        "'kernels' 'wandb>=0.19.0' 'huggingface_hub>=0.28.0' 'pillow>=10.4.0' "
        "'pyyaml>=6.0.2' 'pydantic>=2.9.0' 'rich>=13.9.0' 'sentencepiece' 'protobuf' 'safetensors' 'modal' && "
        f"modal volume get --force {args.modal_volume} {remote_bundle} /work/bundle.tar.gz && "
        "tar -xzf /work/bundle.tar.gz -C /work/app && "
        f"echo '[hf-sft] Downloading pre-packed Stage 2 media tar from Modal Volume...' && "
        f"modal volume get --force {args.modal_volume} {media_tar_remote} /work/stage2_media.tar && "
        "tar -xf /work/stage2_media.tar -C /work/local_data && rm -f /work/stage2_media.tar && "
        "export PYTHONPATH=/work/app/src:${PYTHONPATH:-} && "
        f"python3 /work/app/scripts/hf_job_sft.py --stage {args.stage} --data-root /work/local_data "
        f"--work-dir /work --modal-volume {args.modal_volume}{train_flags}"
    )

    secrets = {
        "HF_TOKEN": hf_gpu_token,
        "MODAL_TOKEN_ID": modal_tid,
        "MODAL_TOKEN_SECRET": modal_tsec,
    }
    if wandb_key:
        secrets["WANDB_API_KEY"] = wandb_key

    env = {
        "WANDB_PROJECT": wandb_project,
        "HF_HUB_CACHE": "/work/hf_cache",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
        "PYTHONUNBUFFERED": "1",
    }

    # Local NVMe media is extracted directly from single-file stage2_v21_media.tar (~5s, zero FUSE latency!)
    volumes = None

    if args.dry_run:
        print("[launch-hf] DRY RUN config:")
        print("  image:", args.image)
        print("  flavor:", args.flavor)
        print("  timeout:", args.timeout)
        print("  name:", args.name)
        print("  volumes:", [v.to_dict() for v in volumes])
        print("  env:", env)
        print("  secret keys:", sorted(secrets.keys()))
        print("  command:", bootstrap_cmd)
        return

    api = HfApi(token=hf_gpu_token)
    job = api.run_job(
        image=args.image,
        command=["bash", "-lc", bootstrap_cmd],
        env=env,
        secrets=secrets,
        flavor=args.flavor,
        timeout=args.timeout,
        name=args.name,
        volumes=volumes,
    )
    print(f"[launch-hf] Launched HF Job!")
    print(f"  Job ID : {job.id}")
    print(f"  URL    : {job.url}")
    print(f"  Flavor : {args.flavor} (timeout={args.timeout})")
    print(f"  Logs   : HF_TOKEN=$HF_GPU_TOKEN .venv/bin/hf jobs logs {job.id}")


if __name__ == "__main__":
    main()
