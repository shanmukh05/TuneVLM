"""Backfill compact cropped silent H.264 MP4s for Stage 2B (04_video_to_strudel) and Stage 3A (06_rl_pool).

Produces exact [clip_start_sec, clip_start_sec + duration_sec] silent (-an) 512px H.264 MP4s
for native Gemma 4 video ingestion and downstream multimodal analysis without re-running GPU steps.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

from tunevlm.data.common.config import data_root_path, stage_dir
from tunevlm.data.common.media_utils import (
    export_cropped_silent_video,
    read_manifest_parquet,
    write_manifest_parquet,
)
from tunevlm.data.common.schemas import SourceItem
from tunevlm.data.video_to_strudel.acquire_pexels import _download_pexels_mp4


def _is_video_item(item: SourceItem) -> bool:
    if item.modality == "video":
        return True
    if (item.extra or {}).get("rl_modality") == "video":
        return True
    return bool(item.frame_paths)


def _fetch_source_mp4(
    item: SourceItem,
    tmp_dir: Path,
    *,
    vidmuse_repo: str,
    dl_cfg: dict[str, Any] | None = None,
    cookies_path: Path | None = None,
) -> tuple[Path | None, bool]:
    """Return (mp4_path, is_temp_file_to_delete)."""
    seed = str(item.seed_id or "")
    if seed.startswith("pexels_"):
        vid = seed[len("pexels_") :]
        rec = {
            "video_id": vid,
            "download_url": f"https://pexels.com/download/video/{vid}",
        }
        return _download_pexels_mp4(rec, tmp_dir / f"raw_px_{vid}.mp4"), True

    if seed.startswith("vidmuse_"):
        vid = seed[len("vidmuse_") :]
        from huggingface_hub import hf_hub_download

        for rel in (f"benchmark/video/{vid}.mp4", f"video/{vid}.mp4"):
            try:
                p = Path(hf_hub_download(repo_id=vidmuse_repo, filename=rel, repo_type="dataset"))
                if p.is_file() and p.stat().st_size > 20_000:
                    return p, False
            except Exception:
                continue

        # Fallback: YouTube V2M-20k.txt clips downloaded via yt-dlp using the exact same section window
        dcfg = dl_cfg or {}
        start_t = str(dcfg.get("raw_window_start", "0:10"))
        end_t = str(dcfg.get("raw_window_end", "1:30"))
        max_h = int(dcfg.get("max_height", 480))
        out_mp4 = tmp_dir / f"raw_yt_{vid}.mp4"
        cmd = [
            "yt-dlp",
            "--quiet",
            "--no-warnings",
            "--no-playlist",
            "-f",
            f"bv*[height<={max_h}][ext=mp4]/b[height<={max_h}][ext=mp4]/b[height<={max_h}]/bv*[ext=mp4]/b",
            "--download-sections",
            f"*{start_t}-{end_t}",
            "--merge-output-format",
            "mp4",
            "-o",
            str(out_mp4),
        ]
        if cookies_path and cookies_path.is_file():
            cmd += ["--cookies", str(cookies_path)]
        cmd.append(f"https://www.youtube.com/watch?v={vid}")
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        if res.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 50_000:
            return out_mp4, True
        out_mp4.unlink(missing_ok=True)
    return None, False


def backfill_cropped_videos(
    cfg: dict[str, Any],
    *,
    stage_id: str,
    max_side_px: int = 512,
    fps: float = 24.0,
    crf: int = 26,
    workers: int = 8,
    cookies_path: Path | None = None,
    on_checkpoint: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Download source MP4s, export cropped silent 512px H.264 MP4s matching each clip's exact window."""
    root = data_root_path(cfg)
    sdir = stage_dir(cfg, stage_id)
    manifest_path = sdir / "manifest.parquet"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    items = read_manifest_parquet(manifest_path, SourceItem)
    vid_dir = sdir / "media" / "videos"
    tmp_dir = sdir / "_tmp_backfill_mp4"
    vid_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    prep = cfg.get("sample_prep", {})
    vidmuse_repo = str(prep.get("hf_repo_id", "HKUSTAudio/VidMuse-V2M-Dataset"))
    dl_cfg = prep.get("download", {})

    video_indices = [i for i, it in enumerate(items) if _is_video_item(it)]
    reused = 0
    pending: list[int] = []
    for idx in video_indices:
        it = items[idx]
        out_mp4 = vid_dir / f"{it.sample_id}.mp4"
        if out_mp4.is_file() and out_mp4.stat().st_size > 20_000:
            it.video_path = str(out_mp4.relative_to(root))
            reused += 1
        else:
            pending.append(idx)

    print(
        f"[backfill-videos] {stage_id}: {len(video_indices)} video items "
        f"({reused} already present, {len(pending)} to export with {workers} workers)..."
    )

    def _process_one(idx: int) -> tuple[int, str | None, str | None]:
        it = items[idx]
        out_mp4 = vid_dir / f"{it.sample_id}.mp4"
        start_sec = float((it.prep_metrics or {}).get("clip_start_sec", 0.0) or 0.0)
        duration_sec = float(it.duration_sec or 25.0)
        src_mp4: Path | None = None
        is_temp = False
        try:
            src_mp4, is_temp = _fetch_source_mp4(
                it,
                tmp_dir,
                vidmuse_repo=vidmuse_repo,
                dl_cfg=dl_cfg,
                cookies_path=cookies_path,
            )
            if src_mp4 is None:
                return idx, None, f"source MP4 unavailable ({it.seed_id})"
            export_cropped_silent_video(
                src_mp4,
                out_mp4,
                start_sec=start_sec,
                duration_sec=duration_sec,
                max_side_px=max_side_px,
                fps=fps,
                crf=crf,
            )
            return idx, str(out_mp4.relative_to(root)), None
        except Exception as exc:
            return idx, None, str(exc)
        finally:
            if is_temp and src_mp4 is not None:
                src_mp4.unlink(missing_ok=True)

    exported = 0
    failed = 0
    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_process_one, idx) for idx in pending]
            for fut in tqdm(
                as_completed(futs),
                total=len(futs),
                desc=f"Export cropped silent MP4s ({stage_id})",
            ):
                idx, rel_path, err = fut.result()
                if rel_path:
                    items[idx].video_path = rel_path
                    exported += 1
                    if exported % 100 == 0:
                        write_manifest_parquet(manifest_path, items)
                        if on_checkpoint is not None:
                            on_checkpoint()
                else:
                    failed += 1
                    print(f"[backfill-videos] Skipped {items[idx].sample_id}: {err}")

    # Clean temp raw dir
    for p in tmp_dir.glob("*"):
        p.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    write_manifest_parquet(manifest_path, items)
    if on_checkpoint is not None:
        on_checkpoint()

    total_bytes = sum(
        (root / it.video_path).stat().st_size
        for it in items
        if it.video_path and (root / it.video_path).is_file()
    )
    return {
        "stage_id": stage_id,
        "video_items": len(video_indices),
        "reused": reused,
        "exported": exported,
        "failed": failed,
        "total_with_video": sum(1 for it in items if it.video_path),
        "total_video_mb": round(total_bytes / (1024 * 1024), 1),
    }
