"""Dedicated Slakh2100 mix.flac downloader (HF selective pull + Zenodo streaming fallback) + smart 20-40s slicing."""

from __future__ import annotations

import tarfile
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from tunevlm.data.common.schemas import SourceItem
from tunevlm.data.text_to_strudel.smart_slice import smart_slice_audio_file


def _pull_slakh_from_hf(
    hf_repo_id: str, allow_pattern: str, cache_dir: Path, max_files: int
) -> list[tuple[str, Path]]:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = [
        f
        for f in api.list_repo_files(repo_id=hf_repo_id, repo_type="dataset")
        if f.endswith("mix.flac")
    ]
    files = sorted(files)[:max_files]
    out: list[tuple[str, Path]] = []
    for rel in tqdm(files, desc="Slakh2100 HF mix.flac"):
        local = Path(
            hf_hub_download(
                repo_id=hf_repo_id,
                filename=rel,
                repo_type="dataset",
                local_dir=str(cache_dir),
            )
        )
        track_name = local.parent.name
        out.append((track_name, local))
    return out


def _stream_slakh_from_zenodo(url: str, raw_dir: Path, max_files: int) -> list[tuple[str, Path]]:
    """Stream slakh2100_flac_redux.tar.gz in RAM, extracting ONLY mix.flac and skipping stems/MIDI."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out: list[tuple[str, Path]] = []
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
            for member in tf:
                if len(out) >= max_files:
                    break
                if not member.isfile() or not member.name.endswith("/mix.flac"):
                    continue
                parts = Path(member.name).parts
                track_name = parts[-2] if len(parts) >= 2 else Path(member.name).stem
                dst = raw_dir / f"{track_name}_mix.flac"
                if not dst.exists():
                    src_f = tf.extractfile(member)
                    if src_f is None:
                        continue
                    dst.write_bytes(src_f.read())
                out.append((track_name, dst))
    return out


def acquire_slakh_tracks(
    *,
    target_count: int,
    stage_path: Path,
    data_root: Path,
    slakh_cfg: dict[str, Any],
    slice_cfg: dict[str, Any],
) -> list[SourceItem]:
    """Acquire full-length Slakh2100 mixes (CC-BY-4.0, pure instrumental) and smart-slice clean 20-40s sections."""
    if target_count <= 0:
        return []
    raw_dir = stage_path / "_tmp_raw" / "slakh"
    out_dir = stage_path / "media" / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)

    pool_n = int(target_count * 1.25) + 5
    raw_tracks: list[tuple[str, Path]] = []
    if bool(slakh_cfg.get("use_hf_first", True)):
        try:
            raw_tracks = _pull_slakh_from_hf(
                slakh_cfg["hf_repo_id"],
                slakh_cfg.get("hf_allow_pattern", "data/Slakh2100_redux/**/mix.flac"),
                raw_dir,
                pool_n,
            )
        except Exception as exc:
            print(
                f"[slakh] HF selective pull failed ({exc}); falling back to Zenodo streaming tarball..."
            )
    if not raw_tracks:
        raw_tracks = _stream_slakh_from_zenodo(slakh_cfg["zenodo_fallback_url"], raw_dir, pool_n)

    items: list[SourceItem] = []
    for track_name, flac_path in tqdm(raw_tracks, desc="Smart-slicing Slakh2100"):
        if len(items) >= target_count:
            break
        sample_id = f"1a_slakh_{track_name}"
        clean_wav = out_dir / f"{sample_id}.wav"
        try:
            win, metrics = smart_slice_audio_file(flac_path, clean_wav, slice_cfg=slice_cfg)
        except Exception:
            flac_path.unlink(missing_ok=True)
            continue
        flac_path.unlink(missing_ok=True)
        if win is None:
            continue
        items.append(
            SourceItem(
                sample_id=sample_id,
                stage_id="01_text_to_strudel",
                source="slakh2100",
                seed_id=f"slakh_{track_name}",
                artist_id=f"slakh_{track_name}",
                license="CC-BY-4.0",
                modality="text",
                duration_sec=win.duration_sec,
                est_bpm=win.est_bpm,
                genre_hint="multi_instrument_studio",
                audio_path=str(clean_wav.relative_to(data_root)),
                prep_metrics=metrics,
            )
        )
    return items
