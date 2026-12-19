"""FMA Large parallel RemoteZip instrumental downloader + smart 20-30s intro-trimmed slicer."""

from __future__ import annotations

import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from remotezip import RemoteZip
from tqdm import tqdm

from tunevlm.data.common.schemas import SourceItem
from tunevlm.data.text_to_strudel.smart_slice import smart_slice_audio_file

_thread_local = threading.local()


def _get_worker_zip(large_zip_url: str, buffer_bytes: int) -> RemoteZip:
    if not hasattr(_thread_local, "zf"):
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4)
        session.mount("https://", adapter)
        _thread_local.zf = RemoteZip(
            large_zip_url,
            session=session,
            initial_buffer_size=buffer_bytes,
        )
    return _thread_local.zf


def _download_metadata(meta_url: str, meta_dir: Path) -> None:
    tracks_csv = meta_dir / "fma_metadata" / "tracks.csv"
    echo_csv = meta_dir / "fma_metadata" / "echonest.csv"
    if tracks_csv.exists() and echo_csv.exists():
        return
    meta_dir.mkdir(parents=True, exist_ok=True)
    zip_path = meta_dir / "fma_metadata.zip"
    if not zip_path.exists():
        with requests.get(meta_url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with zip_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in ("fma_metadata/tracks.csv", "fma_metadata/echonest.csv"):
            zf.extract(member, path=meta_dir)
    zip_path.unlink(missing_ok=True)


def acquire_fma_tracks(
    *,
    target_count: int,
    stage_path: Path,
    data_root: Path,
    fma_cfg: dict[str, Any],
    slice_cfg: dict[str, Any],
    demucs_filter: Any | None = None,
) -> list[SourceItem]:
    """Select diverse pure-instrumental FMA Large tracks via HTTP range requests and smart-slice them."""
    if target_count <= 0:
        return []
    meta_dir = stage_path / "_cache" / "fma_meta"
    raw_dir = stage_path / "_tmp_raw" / "fma"
    out_dir = stage_path / "media" / "audio"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    _download_metadata(fma_cfg["meta_url"], meta_dir)
    tracks = pd.read_csv(
        meta_dir / "fma_metadata" / "tracks.csv", index_col=0, header=[0, 1], low_memory=False
    )
    echo = pd.read_csv(
        meta_dir / "fma_metadata" / "echonest.csv", index_col=0, header=[0, 1, 2], low_memory=False
    )

    large = tracks[tracks[("set", "subset")].isin(["small", "medium", "large"])].copy()
    is_inst = large[("track", "genre_top")] == "Instrumental"

    echo_ids = echo[
        (
            echo[("echonest", "audio_features", "instrumentalness")]
            > float(fma_cfg.get("min_instrumentalness", 0.75))
        )
        & (
            echo[("echonest", "audio_features", "speechiness")]
            < float(fma_cfg.get("max_speechiness", 0.10))
        )
    ].index
    g_top = large[("track", "genre_top")]
    allowed = set(fma_cfg.get("allowed_genres", []))
    excluded = set(fma_cfg.get("excluded_genres", ["Spoken"]))
    genre_ok = (g_top.isna() | g_top.isin(allowed)) & ~g_top.isin(excluded)
    filtered = large[is_inst | (genre_ok & large.index.isin(echo_ids))].copy()

    if bool(fma_cfg.get("permissive_only", False)):
        lic = filtered[("track", "license")].fillna("").str.lower()
        filtered = filtered[
            lic.str.contains("attribution|cc0|public domain") & ~lic.str.contains("noncommercial")
        ]

    title = filtered[("track", "title")].fillna("").str.lower()
    filtered = filtered[
        ~title.str.contains("acapella|spoken|podcast|interview|poem|reading|intro|skit")
    ]

    flat = pd.DataFrame(
        {
            "track_id": filtered.index.astype(int),
            "artist_id": filtered[("artist", "id")].fillna(-1).astype(int),
            "artist_name": filtered[("artist", "name")].fillna(""),
            "title": filtered[("track", "title")].fillna(""),
            "genre_top": filtered[("track", "genre_top")].fillna("Multi-Genre"),
            "listens": pd.to_numeric(filtered[("track", "listens")], errors="coerce")
            .fillna(0)
            .astype(int),
            "license": filtered[("track", "license")].fillna("FMA-CC"),
        }
    )
    max_per_artist = int(fma_cfg.get("max_per_artist", 2))
    flat = (
        flat.sort_values("listens", ascending=False)
        .groupby("artist_id", group_keys=False)
        .head(max_per_artist)
    )
    # Over-sample 1.5x before smart-slicing to absorb tracks whose clean span < 20s
    pool_n = min(len(flat), int(target_count * 1.5) + 10)
    flat = flat.sample(n=pool_n, random_state=42).reset_index(drop=True)

    url = fma_cfg["large_zip_url"]
    buf = int(fma_cfg.get("central_dir_buffer_mb", 16)) * 1024 * 1024
    workers = int(fma_cfg.get("remotezip_workers", 12))

    def _fetch(tid: int) -> tuple[int, Path | None]:
        tstr = f"{tid:06d}"
        out_mp3 = raw_dir / f"{tstr}.mp3"
        if out_mp3.exists():
            return tid, out_mp3
        try:
            zf = _get_worker_zip(url, buf)
            out_mp3.write_bytes(zf.read(f"fma_large/{tstr[:3]}/{tstr}.mp3"))
            return tid, out_mp3
        except Exception:
            return tid, None

    fetched: dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_fetch, int(tid)) for tid in flat["track_id"]]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="FMA RemoteZip"):
            tid, path = fut.result()
            if path is not None:
                fetched[tid] = path

    items: list[SourceItem] = []
    for _, row in tqdm(flat.iterrows(), total=len(flat), desc="Smart-slicing FMA"):
        if len(items) >= target_count:
            break
        tid = int(row["track_id"])
        raw_mp3 = fetched.get(tid)
        if not raw_mp3:
            continue
        sample_id = f"1a_fma_{tid:06d}"
        clean_wav = out_dir / f"{sample_id}.wav"
        try:
            win, metrics = smart_slice_audio_file(
                raw_mp3,
                clean_wav,
                slice_cfg=slice_cfg,
                demucs_filter=demucs_filter,
            )
        except Exception:
            raw_mp3.unlink(missing_ok=True)
            continue
        raw_mp3.unlink(missing_ok=True)
        if win is None:
            continue
        items.append(
            SourceItem(
                sample_id=sample_id,
                stage_id="01_text_to_strudel",
                source="fma_large",
                seed_id=f"fma_{tid:06d}",
                artist_id=f"fma_artist_{row['artist_id']}",
                license=str(row["license"]),
                modality="text",
                duration_sec=win.duration_sec,
                est_bpm=win.est_bpm,
                genre_hint=str(row["genre_top"]),
                audio_path=str(clean_wav.relative_to(data_root)),
                prep_metrics=metrics,
                extra={"title": str(row["title"]), "artist_name": str(row["artist_name"])},
            )
        )
    return items
