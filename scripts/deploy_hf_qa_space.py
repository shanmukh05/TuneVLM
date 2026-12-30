#!/usr/bin/env python3
"""Package and deploy the Code2Music-Omni Dataset QA Studio to Hugging Face Spaces (Docker SDK).

Examples:
  # Preview staged Space bundle without uploading
  .venv/bin/python scripts/deploy_hf_qa_space.py --dry-run

  # Deploy as a private Space synced to private tensorfiend/code2music-omni
  .venv/bin/python scripts/deploy_hf_qa_space.py \\
      --space-id tensorfiend/code2music-omni-qa-studio \\
      --dataset-repo tensorfiend/code2music-omni \\
      --private --inject-hf-secret
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent
SPACE_TEMPLATE_DIR = REPO_ROOT / "spaces" / "qa_studio"

# Minimal self-contained file set needed by the QA Studio Docker container
REQUIRED_PATHS: tuple[str, ...] = (
    "package.json",
    "package-lock.json",
    "verifier",
    "assets",
    "configs",
    "src/tunevlm/__init__.py",
    "src/tunevlm/viewer",
    "src/tunevlm/strudel",
    "src/tunevlm/data/__init__.py",
    "src/tunevlm/data/common",
    "src/tunevlm/data/pack/__init__.py",
    "src/tunevlm/data/pack/publish_hf.py",
)

IGNORE_PATTERNS = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "*.egg-info", "node_modules")


def stage_space_bundle(stage_dir: Path, *, dataset_repo: str) -> list[str]:
    """Copy minimal QA Studio runtime + Docker Space files into `stage_dir`."""
    for fname in ("README.md", "Dockerfile", "app.py"):
        src = SPACE_TEMPLATE_DIR / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing Space template file: {src}")
        text = src.read_text(encoding="utf-8")
        if fname in ("Dockerfile", "README.md") and dataset_repo != "tensorfiend/code2music-omni":
            text = text.replace("tensorfiend/code2music-omni", dataset_repo)
        (stage_dir / fname).write_text(text, encoding="utf-8")

    for rel in REQUIRED_PATHS:
        src = REPO_ROOT / rel
        if not src.exists():
            raise FileNotFoundError(f"Missing required Space asset: {src}")
        dst = stage_dir / rel
        if src.is_dir():
            shutil.copytree(src, dst, ignore=IGNORE_PATTERNS, dirs_exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    return sorted(p.relative_to(stage_dir).as_posix() for p in stage_dir.rglob("*") if p.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy Code2Music-Omni Dataset QA Studio to HF Spaces")
    parser.add_argument(
        "--space-id",
        default="tensorfiend/code2music-omni-qa-studio",
        help="Target Hugging Face Space ID (<org-or-user>/<space-name>)",
    )
    parser.add_argument(
        "--dataset-repo",
        default="tensorfiend/code2music-omni",
        help="HF Dataset repo ID streamed by the QA Studio",
    )
    parser.add_argument("--private", action="store_true", help="Create Space as private")
    parser.add_argument(
        "--inject-hf-secret",
        action="store_true",
        help="Set HF_TOKEN Space secret (needed while dataset repo is private)",
    )
    parser.add_argument("--disable-render", action="store_true", help="Disable on-demand Strudel rendering")
    parser.add_argument("--dry-run", action="store_true", help="Stage and validate bundle without uploading")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env.local")
    token = os.environ.get("HF_GPU_TOKEN") or os.environ.get("HF_TOKEN")
    if not token and not args.dry_run:
        raise RuntimeError("HF_GPU_TOKEN or HF_TOKEN not found in .env.local")

    with tempfile.TemporaryDirectory(prefix="tunevlm-qa-space-") as tmp:
        stage_dir = Path(tmp) / "space"
        stage_dir.mkdir(parents=True, exist_ok=True)
        files = stage_space_bundle(stage_dir, dataset_repo=args.dataset_repo)
        total_kb = sum((stage_dir / f).stat().st_size for f in files) / 1024.0
        print(f"[deploy-qa-space] Staged {len(files)} files ({total_kb:.1f} KB) for {args.space_id}")

        if args.dry_run:
            for f in files[:25]:
                print(f"  - {f}")
            if len(files) > 25:
                print(f"  ... (+{len(files) - 25} more files)")
            return

        api = HfApi(token=token)
        api.create_repo(
            repo_id=args.space_id,
            repo_type="space",
            space_sdk="docker",
            private=args.private,
            exist_ok=True,
        )
        api.add_space_variable(repo_id=args.space_id, key="HF_DATASET_REPO", value=args.dataset_repo)
        api.add_space_variable(repo_id=args.space_id, key="TUNEVLM_VIEWER_READ_ONLY", value="1")
        api.add_space_variable(
            repo_id=args.space_id,
            key="TUNEVLM_VIEWER_ALLOW_RENDER",
            value="0" if args.disable_render else "1",
        )
        if args.inject_hf_secret:
            ds_token = os.environ.get("HF_TOKEN") or token
            api.add_space_secret(repo_id=args.space_id, key="HF_TOKEN", value=ds_token)

        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=args.space_id,
            repo_type="space",
            commit_message=f"Deploy Code2Music-Omni QA Studio (dataset={args.dataset_repo})",
            delete_patterns=["*"],
        )
        print(f"[deploy-qa-space] Deployed! Live Space URL: https://huggingface.co/spaces/{args.space_id}")


if __name__ == "__main__":
    main()
