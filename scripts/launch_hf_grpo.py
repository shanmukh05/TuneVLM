#!/usr/bin/env python3
"""Launch TuneVLM Stage 3 Audio-Reward GRPO on Hugging Face Jobs (1x H200 colocate or 2x H200 server).

- Uses `vllm` + `trl` + `peft` + `liger-kernel` + Node 22 Superdough + CLAP + Audiobox + EmbeddingGemma-2
- Pulls `stage3_rl_media.tar` (~65 MB) + merged Stage 2 model directly from Modal Volume
- Syncs every GRPO checkpoint (`checkpoint-25..200`), `final_adapter`, and `merged_model` back to Modal Volume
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
from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent

BUNDLE_ITEMS = (
    "pyproject.toml",
    "package.json",
    "package-lock.json",
    "verifier",
    "configs",
    "prompts",
    "assets",
    "src",
    "scripts/hf_job_grpo.py",
)

IGNORE_NAMES = {"__pycache__", ".DS_Store", ".pytest_cache", "node_modules"}


def _read_active_modal_creds() -> tuple[str, str]:
    modal_toml = Path.home() / ".modal.toml"
    data = tomllib.loads(modal_toml.read_text(encoding="utf-8"))
    for name, val in data.items():
        if isinstance(val, dict) and val.get("active"):
            print(f"[launch-hf-grpo] Using active Modal profile: {name}")
            return str(val["token_id"]), str(val["token_secret"])
    raise RuntimeError(f"No active Modal profile found in {modal_toml}")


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
    parser = argparse.ArgumentParser(description="Launch TuneVLM Stage 3 GRPO on HF Jobs")
    parser.add_argument("--flavor", default="h200", help="HF GPU flavor: h200 (1x 141GB, $5/hr) or h200x2 ($10/hr)")
    parser.add_argument("--timeout", default="6h", help="Max job duration (default: 6h)")
    parser.add_argument("--name", default="tunevlm-grpo-v21-r2", help="HF Job name")
    parser.add_argument("--run-tag", default="v21_r2", help="W&B stage_name suffix")
    parser.add_argument("--merged-sft-subdir", default="", help="Override merged SFT2 subdir on Modal Volume")
    parser.add_argument("--output-subdir", default="", help="Override GRPO output subdir on Modal Volume")
    parser.add_argument("--max-steps", type=int, default=None, help="Override grpo.max_steps")
    parser.add_argument("--smoke-steps", type=int, default=None, help="Run a quick 3-step multimodal smoke check")
    parser.add_argument(
        "--image",
        default="pytorch/pytorch:2.12.1-cuda12.6-cudnn9-devel",
        help="Container Docker image",
    )
    parser.add_argument("--modal-volume", default="tunelm-v2-data", help="Modal Volume for checkpoints & RL tar")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved job config without submitting")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env.local")
    hf_gpu_token = os.environ.get("HF_GPU_TOKEN")
    if not hf_gpu_token:
        raise RuntimeError("HF_GPU_TOKEN not found in .env.local")
    wandb_key = os.environ.get("WANDB_API_KEY", "")
    wandb_project = os.environ.get("WANDB_PROJECT", "tunevlm")
    modal_tid, modal_tsec = _read_active_modal_creds()

    remote_bundle = "_code_bundles/tunevlm_grpo.tar.gz"
    with tempfile.TemporaryDirectory(prefix="tunevlm-hf-grpo-") as tmpdir:
        tar_path = Path(tmpdir) / "tunevlm_grpo.tar.gz"
        _build_code_tarball(tar_path)
        print(f"[launch-hf-grpo] Packaged clean GRPO code bundle: {tar_path.stat().st_size / 1024:.1f} KB")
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

    extra_flags = f" --run-tag {args.run_tag}"
    if args.merged_sft_subdir:
        extra_flags += f" --merged-sft-subdir {args.merged_sft_subdir}"
    if args.output_subdir:
        extra_flags += f" --output-subdir {args.output_subdir}"
    if args.max_steps is not None:
        extra_flags += f" --max-steps {args.max_steps}"
    if args.smoke_steps is not None:
        extra_flags += f" --smoke-steps {args.smoke_steps}"

    # PipeWire/ALSA libs needed by node-web-audio-api (Superdough) on Ubuntu 22.04 or 24.04 (t64 transition)
    bootstrap_cmd = (
        "set -euo pipefail && "
        "mkdir -p /work/app /work/hf_cache /work/local_data && "
        "export DEBIAN_FRONTEND=noninteractive && "
        "apt-get update -qq && apt-get install -y -qq --no-install-recommends "
        "ffmpeg libsndfile1 curl git ca-certificates libgl1 libglib2.0-0 libpulse0 libjack-jackd2-0 && "
        "(apt-get install -y -qq --no-install-recommends libpipewire-0.3-0t64 libasound2t64 || "
        "apt-get install -y -qq --no-install-recommends libpipewire-0.3-0 libasound2) && "
        "curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null && "
        "apt-get install -y -qq nodejs && node -v && "
        "pip install -q --break-system-packages uv && "
        "uv pip install --python $(which python3) --break-system-packages --no-cache "
        "'vllm' 'transformers>=5.10.0' 'trl>=0.16.0' 'peft>=0.14.0' 'accelerate>=1.4.0' "
        "'datasets>=3.2.0' 'liger-kernel>=0.5.10' 'wandb>=0.19.0' 'huggingface_hub>=0.28.0' "
        "'pillow>=10.4.0' 'librosa>=0.10.2' 'soundfile>=0.12.1' 'scipy>=1.14.0' 'pyyaml>=6.0.2' "
        "'pydantic>=2.9.0' 'rich>=13.9.0' 'sentencepiece' 'protobuf' 'safetensors' 'modal' "
        "'audiobox-aesthetics>=0.0.4' 'ftfy' 'braceexpand' 'webdataset' 'torchlibrosa' 'wget' 'progressbar' 'h5py' && "
        "pip install -q --break-system-packages --no-deps 'laion-clap>=1.1.7' && "
        f"modal volume get --force {args.modal_volume} {remote_bundle} /work/bundle.tar.gz && "
        "tar -xzf /work/bundle.tar.gz -C /work/app && "
        "cd /work/app && npm ci --omit=dev && "
        "node -e 'import(\"node-web-audio-api\").then(m => { new m.OfflineAudioContext(2, 44100, 44100); console.log(\"node-web-audio-api OK\"); })' && "
        f"modal volume get --force {args.modal_volume} _code_bundles/stage3_rl_media.tar /work/rl_media.tar && "
        "tar -xf /work/rl_media.tar -C /work/local_data && rm -f /work/rl_media.tar && "
        "export PYTHONPATH=/work/app/src:${PYTHONPATH:-} && "
        f"python3 /work/app/scripts/hf_job_grpo.py --data-root /work/local_data "
        f"--work-dir /work --modal-volume {args.modal_volume}{extra_flags}"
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

    if args.dry_run:
        print("[launch-hf-grpo] DRY RUN config:")
        print("  image:", args.image)
        print("  flavor:", args.flavor)
        print("  timeout:", args.timeout)
        print("  name:", args.name)
        print("  secret keys:", sorted(secrets.keys()))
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
    )
    print("[launch-hf-grpo] Launched HF GRPO Job!")
    print(f"  Job ID : {job.id}")
    print(f"  URL    : {job.url}")
    print(f"  Flavor : {args.flavor} (timeout={args.timeout})")
    print(f"  Logs   : HF_TOKEN=$HF_GPU_TOKEN .venv/bin/hf jobs logs {job.id}")


if __name__ == "__main__":
    main()
