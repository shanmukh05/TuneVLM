"""Fast shard-based JamendoMaxCaps instrumental downloader + smart 20-40s intro-trimmed slicer."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from tqdm import tqdm

from tunevlm.data.common.schemas import SourceItem
from tunevlm.data.text_to_strudel.smart_slice import smart_slice_audio_file


def _list_parquet_shards(repo_id: str) -> list[str]:
    from huggingface_hub import HfApi

    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    shards = sorted(f for f in files if f.endswith(".parquet") and "train" in f)
    if not shards:
        shards = sorted(f for f in files if f.endswith(".parquet"))
    return shards


def acquire_jamendo_tracks(
    *,
    target_count: int,
    stage_path: Path,
    data_root: Path,
    jamendo_cfg: dict[str, Any],
    slice_cfg: dict[str, Any],
    demucs_filter: Any | None = None,
) -> list[SourceItem]:
    """Download minimal Parquet shards from amaai-lab/JamendoMaxCaps via hf_hub_download and smart-slice 20-40s phrases."""
    if target_count <= 0:
        return []
    from huggingface_hub import hf_hub_download

    repo_id = jamendo_cfg["hf_repo_id"]
    raw_dir = stage_path / "_tmp_raw" / "jamendo"
    out_dir = stage_path / "media" / "audio"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    shards = _list_parquet_shards(repo_id)
    if not shards:
        raise RuntimeError(f"No parquet shards found in {repo_id}")
    rng = random.Random(42)
    rng.shuffle(shards)

    max_per_artist = int(jamendo_cfg.get("max_per_artist", 2))
    artist_counts: dict[str, int] = defaultdict(int)
    items: list[SourceItem] = []

    pbar = tqdm(total=target_count, desc="JamendoMaxCaps 20-40s")
    global_idx = 0

    for shard_rel in shards:
        if len(items) >= target_count:
            break
        try:
            local_parquet = Path(
                hf_hub_download(repo_id=repo_id, filename=shard_rel, repo_type="dataset")
            )
        except Exception as exc:
            print(f"[jamendo] Skipped shard {shard_rel}: {exc}")
            continue

        pf = pq.ParquetFile(local_parquet)
        for batch in pf.iter_batches(batch_size=8):
            if len(items) >= target_count:
                break
            rows = batch.to_pylist()
            for row in rows:
                if len(items) >= target_count:
                    break
                global_idx += 1
                artist = str(row.get("artist_id") or row.get("artist") or f"jam_{global_idx}")
                if artist_counts[artist] >= max_per_artist:
                    continue

                audio_obj = row.get("audio")
                if not isinstance(audio_obj, dict):
                    continue
                raw_bytes = audio_obj.get("bytes")
                raw_rel = str(audio_obj.get("path") or "")
                ext = Path(raw_rel).suffix.lower() or ".mp3"
                if not raw_bytes:
                    continue

                track_id = str(row.get("id") or row.get("track_id") or Path(raw_rel).stem or f"{global_idx:06d}")
                safe_tid = "".join(c if c.isalnum() or c in "-_" else "_" for c in track_id)[:48]
                sample_id = f"1a_jam_{safe_tid}"
                tmp_audio = raw_dir / f"{sample_id}_raw{ext}"
                clean_wav = out_dir / f"{sample_id}.wav"
                tmp_audio.write_bytes(raw_bytes)

                try:
                    win, metrics = smart_slice_audio_file(
                        tmp_audio,
                        clean_wav,
                        slice_cfg=slice_cfg,
                        demucs_filter=demucs_filter,
                    )
                except Exception:
                    tmp_audio.unlink(missing_ok=True)
                    continue
                tmp_audio.unlink(missing_ok=True)
                if win is None:
                    continue

                artist_counts[artist] += 1
                genre = str(row.get("genre") or row.get("genres") or "instrumental")
                items.append(
                    SourceItem(
                        sample_id=sample_id,
                        stage_id="01_text_to_strudel",
                        source="jamendo_maxcaps",
                        seed_id=f"jamendo_{safe_tid}",
                        artist_id=f"jamendo_artist_{artist}",
                        license=str(row.get("license") or "CC-BY-NC-SA"),
                        modality="text",
                        duration_sec=win.duration_sec,
                        est_bpm=win.est_bpm,
                        genre_hint=genre,
                        audio_path=str(clean_wav.relative_to(data_root)),
                        prep_metrics=metrics,
                        extra={"raw_caption": str(row.get("caption") or "")[:500]},
                    )
                )
                pbar.update(1)
    pbar.close()
    return items
