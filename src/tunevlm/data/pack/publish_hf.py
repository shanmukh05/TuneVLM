"""Publish decoupled Phase A (samples/) and Phase B (strudel/) stage snapshots + packed/ to Private HF repo."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def resolve_hf_repo_id(repo_id: str, *, token: str | None = None) -> str:
    """Resolve short repo names like 'code2music-omni' to '<username>/code2music-omni' via HF_TOKEN."""
    clean = (repo_id or "").strip()
    if not clean:
        raise ValueError("Specify --repo-id or set huggingface.private_dataset_repo in configs/data/base.yaml")
    if "/" in clean:
        return clean
    from huggingface_hub import HfApi

    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    user = api.whoami().get("name")
    if not user:
        raise RuntimeError("Could not resolve HF username from HF_TOKEN; pass full 'username/code2music-omni'.")
    return f"{user}/{clean}"


def _ensure_repo(repo_id: str, *, private: bool = True, token: str | None = None) -> tuple[Any, str]:
    from huggingface_hub import HfApi

    hf_token = token or os.environ.get("HF_TOKEN")
    resolved = resolve_hf_repo_id(repo_id, token=hf_token)
    api = HfApi(token=hf_token)
    api.create_repo(repo_id=resolved, repo_type="dataset", private=private, exist_ok=True)
    return api, resolved


def publish_stage_samples(
    *,
    data_root: Path,
    stage_id: str,
    repo_id: str,
    commit_message: str | None = None,
    private: bool = True,
    token: str | None = None,
) -> dict[str, Any]:
    """Push Phase A samples (manifest.parquet + kept media/) into decoupled `samples/<stage_id>/` on HF."""
    sdir = data_root / "stages" / stage_id
    if not sdir.is_dir():
        raise FileNotFoundError(f"Stage directory not found: {sdir}")

    api, resolved = _ensure_repo(repo_id, private=private, token=token)
    msg = commit_message or f"Phase A samples: {stage_id}"
    uploaded: list[str] = []

    manifest = sdir / "manifest.parquet"
    if manifest.is_file():
        api.upload_file(
            path_or_fileobj=str(manifest),
            path_in_repo=f"samples/{stage_id}/manifest.parquet",
            repo_id=resolved,
            repo_type="dataset",
            commit_message=f"{msg} (manifest)",
        )
        uploaded.append(f"samples/{stage_id}/manifest.parquet")

    media_dir = sdir / "media"
    if media_dir.is_dir():
        from huggingface_hub import CommitOperationAdd

        # Collect only media files referenced by manifest.parquet when present (avoids orphaned/pruned frames)
        rel_files: list[Path] = []
        if manifest.is_file():
            from tunevlm.data.common.media_utils import read_manifest_parquet
            from tunevlm.data.common.schemas import SourceItem

            items = read_manifest_parquet(manifest, SourceItem)
            wanted: set[Path] = set()
            for it in items:
                for rp in (
                    it.audio_path,
                    it.midi_path,
                    it.midi_sheet_path,
                    it.image_path,
                    it.video_path,
                    *(it.frame_paths or []),
                ):
                    if not rp:
                        continue
                    p = data_root / rp
                    if p.is_file() and media_dir in p.parents:
                        wanted.add(p)
            rel_files = sorted(wanted)
        if not rel_files:
            rel_files = sorted(p for p in media_dir.rglob("*") if p.is_file())

        # Skip files already present on HF so large media pushes are safely resumable
        existing = set(api.list_repo_files(repo_id=resolved, repo_type="dataset"))
        pending: list[tuple[Path, str]] = []
        for fpath in rel_files:
            repo_rel = f"samples/{stage_id}/media/{fpath.relative_to(media_dir).as_posix()}"
            if repo_rel not in existing:
                pending.append((fpath, repo_rel))

        # Upload in chunked commits (1,000 files/commit) to avoid HF single-commit limits & timeouts
        chunk_size = 1000
        total_chunks = max(1, (len(pending) + chunk_size - 1) // chunk_size)
        print(
            f"[hf-push] {stage_id}: {len(pending)} pending media files "
            f"({len(rel_files)} total in manifest) -> {total_chunks} chunked commits..."
        )
        for ci in range(0, len(pending), chunk_size):
            batch = pending[ci : ci + chunk_size]
            part_idx = (ci // chunk_size) + 1
            print(f"[hf-push] {stage_id}: uploading part {part_idx}/{total_chunks} ({len(batch)} files)...")
            ops = [
                CommitOperationAdd(path_in_repo=repo_rel, path_or_fileobj=str(fpath))
                for fpath, repo_rel in batch
            ]
            api.create_commit(
                repo_id=resolved,
                repo_type="dataset",
                operations=ops,
                commit_message=f"{msg} (media part {part_idx}/{total_chunks}, {len(batch)} files)",
            )
            print(f"[hf-push] {stage_id}: committed part {part_idx}/{total_chunks}!")
        uploaded.append(f"samples/{stage_id}/media ({len(pending)} new / {len(rel_files)} total)")

    return {"repo_id": resolved, "stage_id": stage_id, "phase": "samples", "uploaded": uploaded}


def publish_stage_strudel(
    *,
    data_root: Path,
    stage_id: str,
    repo_id: str,
    commit_message: str | None = None,
    private: bool = True,
    token: str | None = None,
) -> dict[str, Any]:
    """Push Phase B Gemini Strudel outputs & QA reviews into decoupled `strudel/<stage_id>/` mapped by sample_id."""
    sdir = data_root / "stages" / stage_id
    if not sdir.is_dir():
        raise FileNotFoundError(f"Stage directory not found: {sdir}")

    api, resolved = _ensure_repo(repo_id, private=private, token=token)
    msg = commit_message or f"Phase B strudel: {stage_id}"
    uploaded: list[str] = []

    files_to_push = ["candidates.jsonl", "qa_reviews.jsonl", "batch_state.jsonl"]
    if stage_id == "02_strudel_edits":
        files_to_push.append("manifest.parquet")

    for fname in files_to_push:
        fpath = sdir / fname
        if fpath.is_file():
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=f"strudel/{stage_id}/{fname}",
                repo_id=resolved,
                repo_type="dataset",
                commit_message=f"{msg} ({fname})",
            )
            uploaded.append(f"strudel/{stage_id}/{fname}")

    ledger = data_root / "cost_ledger.jsonl"
    if ledger.is_file():
        api.upload_file(
            path_or_fileobj=str(ledger),
            path_in_repo="cost_ledger.jsonl",
            repo_id=resolved,
            repo_type="dataset",
            commit_message=f"{msg} (cost_ledger)",
        )
        uploaded.append("cost_ledger.jsonl")

    return {"repo_id": resolved, "stage_id": stage_id, "phase": "strudel", "uploaded": uploaded}


def publish_to_huggingface(
    *,
    data_root: Path,
    repo_id: str,
    commit_message: str = "Update TuneVLM multimodal dataset",
    private: bool = True,
    token: str | None = None,
) -> dict[str, Any]:
    """Push packed/ Gemma 4 splits + cost_ledger.jsonl + decoupled strudel/ metadata to Private HF repo."""
    from huggingface_hub import CommitOperationAdd

    api, resolved = _ensure_repo(repo_id, private=private, token=token)

    packed_dir = data_root / "packed"
    if not packed_dir.is_dir():
        raise FileNotFoundError(f"Missing packed dataset directory: {packed_dir}. Run `tunevlm data pack` first.")

    # 1. Push top-level packed JSONLs / manifests first in one commit
    top_ops = [
        CommitOperationAdd(
            path_in_repo=f"packed/{p.relative_to(packed_dir).as_posix()}",
            path_or_fileobj=str(p),
        )
        for p in sorted(packed_dir.iterdir())
        if p.is_file()
    ]
    if top_ops:
        print(f"[hf-push] packed: uploading {len(top_ops)} top-level split/manifest files...")
        api.create_commit(
            repo_id=resolved,
            repo_type="dataset",
            operations=top_ops,
            commit_message=f"{commit_message} (packed JSONLs & manifests)",
        )

    # 2. Push packed/media/ in resumable 1,000-file chunked commits (avoids HF 10k-file commit limit)
    packed_media = packed_dir / "media"
    media_uploaded = 0
    media_total = 0
    if packed_media.is_dir():
        all_media = sorted(p for p in packed_media.rglob("*") if p.is_file())
        media_total = len(all_media)
        existing = set(api.list_repo_files(repo_id=resolved, repo_type="dataset"))
        pending = [
            (p, f"packed/media/{p.relative_to(packed_media).as_posix()}")
            for p in all_media
            if f"packed/media/{p.relative_to(packed_media).as_posix()}" not in existing
        ]
        chunk_size = 1000
        total_chunks = max(1, (len(pending) + chunk_size - 1) // chunk_size)
        print(
            f"[hf-push] packed/media: {len(pending)} pending files "
            f"({media_total} total) -> {total_chunks} chunked commits..."
        )
        for ci in range(0, len(pending), chunk_size):
            batch = pending[ci : ci + chunk_size]
            part_idx = (ci // chunk_size) + 1
            print(f"[hf-push] packed/media: uploading part {part_idx}/{total_chunks} ({len(batch)} files)...")
            ops = [
                CommitOperationAdd(path_in_repo=repo_rel, path_or_fileobj=str(fpath))
                for fpath, repo_rel in batch
            ]
            api.create_commit(
                repo_id=resolved,
                repo_type="dataset",
                operations=ops,
                commit_message=f"{commit_message} (packed media part {part_idx}/{total_chunks}, {len(batch)} files)",
            )
            media_uploaded += len(batch)
            print(f"[hf-push] packed/media: committed part {part_idx}/{total_chunks}!")

    ledger = data_root / "cost_ledger.jsonl"
    if ledger.is_file():
        api.upload_file(
            path_or_fileobj=str(ledger),
            path_in_repo="cost_ledger.jsonl",
            repo_id=resolved,
            repo_type="dataset",
            commit_message=f"{commit_message} (cost ledger)",
        )

    stages_dir = data_root / "stages"
    pushed_strudel: list[str] = []
    if stages_dir.is_dir():
        for st in sorted(stages_dir.iterdir()):
            if not st.is_dir():
                continue
            res = publish_stage_strudel(
                data_root=data_root,
                stage_id=st.name,
                repo_id=resolved,
                commit_message=commit_message,
                private=private,
                token=token,
            )
            pushed_strudel.extend(res["uploaded"])

    return {
        "repo_id": resolved,
        "private": private,
        "uploaded_packed": True,
        "packed_media_new": media_uploaded,
        "packed_media_total": media_total,
        "uploaded_strudel": pushed_strudel,
    }
