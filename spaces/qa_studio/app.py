#!/usr/bin/env python3
"""Hugging Face Spaces entrypoint for the Code2Music-Omni Dataset QA Studio."""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn

from tunevlm.viewer.server import create_viewer_app


def main() -> None:
    dataset_repo = os.environ.get("HF_DATASET_REPO", "tensorfiend/code2music-omni").strip()
    data_root = Path(os.environ.get("TUNEVLM_VIEWER_DATA_DIR", "/tmp/qa_studio_data"))
    cache_root = Path(os.environ.get("TUNEVLM_VIEWER_CACHE_DIR", "/tmp/qa_studio_cache"))
    data_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7860"))

    print(
        f"[qa-studio-space] Syncing metadata from hf://{dataset_repo} into {data_root} "
        f"(read_only={os.environ.get('TUNEVLM_VIEWER_READ_ONLY', '1')})...",
        flush=True,
    )
    app = create_viewer_app(
        data_root=data_root,
        asset_cache_dir=cache_root / "strudel-assets",
        hf_repo_id=dataset_repo,
        read_only=None,
        allow_render=None,
    )
    print(f"[qa-studio-space] Metadata ready. Starting server on {host}:{port}", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
