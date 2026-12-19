"""Smart intro-trimming & bar-aligned 20-40s musical phrase slicer for Stage 1A audio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tunevlm.data.common.media_utils import (
    SliceWindow,
    decode_audio_ffmpeg,
    export_clean_audio_slice,
    find_smart_musical_window,
)


def smart_slice_audio_file(
    raw_audio_path: Path,
    out_audio_path: Path,
    *,
    slice_cfg: dict[str, Any],
    demucs_filter: Any | None = None,
    target_sr: int = 44100,
) -> tuple[SliceWindow | None, dict[str, Any]]:
    """Trim dead/spoken intros, snap to even-bar 20-40s downbeat phrase, and optionally verify instrumental purity."""
    wav = decode_audio_ffmpeg(raw_audio_path, sample_rate=22050, mono=True)
    window = find_smart_musical_window(
        wav,
        22050,
        min_duration_sec=float(slice_cfg.get("min_duration_sec", 20.0)),
        max_duration_sec=float(slice_cfg.get("max_duration_sec", 40.0)),
        snap_bar_counts=tuple(slice_cfg.get("snap_bar_counts", [8, 12, 16, 20])),
        min_active_rms_dbfs=float(slice_cfg.get("min_active_rms_dbfs", -28.0)),
        skip_intro_max_sec=float(slice_cfg.get("skip_intro_max_sec", 25.0)),
    )
    if window is None:
        return None, {"rejected": "no_clean_20_40s_window"}

    export_clean_audio_slice(
        raw_audio_path,
        out_audio_path,
        start_sec=window.start_sec,
        duration_sec=window.duration_sec,
        sample_rate=target_sr,
    )

    metrics: dict[str, Any] = {
        "slice_start_sec": window.start_sec,
        "slice_end_sec": window.end_sec,
        "intro_trimmed_sec": window.intro_trimmed_sec,
        "bars": window.bars,
        "rms_dbfs": window.rms_dbfs,
    }

    if demucs_filter is not None and bool(slice_cfg.get("run_demucs_vocal_check", False)):
        demucs_stats = demucs_filter.separate_and_score(out_audio_path)
        metrics.update(demucs_stats)
        min_ratio = float(slice_cfg.get("min_music_to_vocal_ratio", 0.85))
        if demucs_stats["music_to_vocal_ratio"] < min_ratio:
            out_audio_path.unlink(missing_ok=True)
            return None, {**metrics, "rejected": "vocals_detected"}

    return window, metrics
