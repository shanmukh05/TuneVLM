"""Shared media processing, smart bar-aligned audio slicing, image QA, and JSONL/Parquet I/O."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


# ==============================================================================
# Clean, Atomic JSONL & Parquet I/O
# ==============================================================================
def write_jsonl(path: Path, records: list[BaseModel | dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            line = rec.model_dump_json() if isinstance(rec, BaseModel) else json.dumps(rec)
            fh.write(line + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, records: list[BaseModel | dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            line = rec.model_dump_json() if isinstance(rec, BaseModel) else json.dumps(rec)
            fh.write(line + "\n")


def read_jsonl(path: Path, model_cls: type[T] | None = None) -> list[Any]:
    if not path.is_file():
        return []
    out: list[Any] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            out.append(model_cls.model_validate(raw) if model_cls else raw)
    return out


def write_manifest_parquet(path: Path, items: list[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(item.model_dump_json()) for item in items]
    # Serialize nested dicts/lists as JSON strings for clean Arrow/Parquet compatibility
    flat_rows = []
    for row in rows:
        flat = {}
        for k, v in row.items():
            if isinstance(v, (dict, list)):
                flat[k] = json.dumps(v)
            else:
                flat[k] = v
        flat_rows.append(flat)
    df = pd.DataFrame(flat_rows)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def read_manifest_parquet(path: Path, model_cls: type[T]) -> list[T]:
    if not path.is_file():
        return []
    df = pd.read_parquet(path)
    out: list[T] = []
    json_cols = {"mood_tags", "frame_paths", "scene_cuts", "music_brief", "prep_metrics", "extra"}
    for rec in df.to_dict(orient="records"):
        for col in json_cols:
            if col in rec and isinstance(rec[col], str):
                try:
                    rec[col] = json.loads(rec[col])
                except ValueError:
                    pass
        # Convert NaN floats back to None
        cleaned = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in rec.items()}
        out.append(model_cls.model_validate(cleaned))
    return out


# ==============================================================================
# Audio Decoding, RMS Health & Smart Musical Phrase Slicing (20s-40s)
# ==============================================================================
def compute_rms_dbfs(wav: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(wav.astype(np.float32)))))
    return round(20.0 * float(np.log10(max(rms, 1e-8))), 2)


def compute_peak_dbfs(wav: np.ndarray) -> float:
    peak = float(np.max(np.abs(wav.astype(np.float32)))) if wav.size else 0.0
    return round(20.0 * float(np.log10(max(peak, 1e-8))), 2)


def probe_media_duration(path: Path) -> float:
    """Return media duration in seconds via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"ffprobe duration failed for {path}: {proc.stderr.strip()}")
    return float(proc.stdout.strip())


def decode_audio_ffmpeg(path: Path, *, sample_rate: int = 22050, mono: bool = True) -> np.ndarray:
    channels = "1" if mono else "2"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        channels,
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=90, check=False)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(
            f"ffmpeg audio decode failed for {path}: {proc.stderr.decode(errors='replace')}"
        )
    arr = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if not mono:
        arr = arr.reshape(-1, 2)
    return arr


@dataclass
class SliceWindow:
    start_sec: float
    end_sec: float
    duration_sec: float
    est_bpm: float
    bars: int
    rms_dbfs: float
    intro_trimmed_sec: float


def find_smart_musical_window(
    wav: np.ndarray,
    sr: int,
    *,
    min_duration_sec: float = 20.0,
    max_duration_sec: float = 40.0,
    snap_bar_counts: tuple[int, ...] = (8, 12, 16, 20),
    min_active_rms_dbfs: float = -28.0,
    skip_intro_max_sec: float = 25.0,
) -> SliceWindow | None:
    """Trim silent/dead intros and snap a clean 20-40s even-bar musical window to downbeats."""
    import librosa

    total_sec = len(wav) / float(sr)
    if total_sec < min_duration_sec:
        return None

    hop = 512
    rms_frames = librosa.feature.rms(y=wav, frame_length=2048, hop_length=hop)[0]
    rms_db = 20.0 * np.log10(np.maximum(rms_frames, 1e-8))
    onset_env = librosa.onset.onset_strength(y=wav, sr=sr, hop_length=hop)
    times = librosa.frames_to_time(np.arange(len(rms_frames)), sr=sr, hop_length=hop)

    # 1. Locate first sustained active musical region (skipping silent/noisy lead-in)
    active_mask = (rms_db >= min_active_rms_dbfs) & (onset_env >= np.percentile(onset_env, 25))
    win_frames = max(1, int(1.5 * sr / hop))  # require >=1.5s sustained activity
    active_start_sec = 0.0
    max_intro_search = min(skip_intro_max_sec, max(0.0, total_sec - min_duration_sec))
    for i in range(len(active_mask) - win_frames):
        t = float(times[i])
        if t > max_intro_search:
            break
        if np.mean(active_mask[i : i + win_frames]) >= 0.65:
            active_start_sec = t
            break

    # 2. Estimate tempo & beat grid on active region
    start_sample = int(active_start_sec * sr)
    active_wav = wav[start_sample:]
    tempo, beat_frames = librosa.beat.beat_track(y=active_wav, sr=sr, hop_length=hop)
    est_bpm = float(np.atleast_1d(tempo)[0])
    if not np.isfinite(est_bpm) or est_bpm < 50.0 or est_bpm > 210.0:
        est_bpm = 120.0
    beat_times = active_start_sec + librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)

    # 3. For long tracks (>45s), search for highest-energy musical phrase start after intro
    best_start = active_start_sec
    if len(beat_times) >= 8:
        # Snap start to nearest downbeat (every 4th beat) with strong local onset + energy
        downbeats = beat_times[::4]
        candidates = [
            t
            for t in downbeats
            if t + min_duration_sec <= total_sec and t <= max(max_intro_search, total_sec * 0.45)
        ]
        if candidates:
            scored = []
            for t0 in candidates:
                s0 = int(t0 * sr)
                s1 = int(min(total_sec, t0 + min_duration_sec) * sr)
                seg_rms = compute_rms_dbfs(wav[s0:s1])
                f0 = min(len(onset_env) - 1, int(t0 * sr / hop))
                local_attack = float(np.mean(onset_env[f0 : min(len(onset_env), f0 + 16)]))
                scored.append((seg_rms + 2.0 * local_attack, float(t0)))
            scored.sort(reverse=True)
            best_start = scored[0][1]

    # 4. Choose an even bar count (8/12/16/20 bars) whose duration lands cleanly in [20s, 40s]
    bar_sec = 4.0 * (60.0 / est_bpm)
    available = total_sec - best_start
    valid_bars = [
        b
        for b in snap_bar_counts
        if min_duration_sec <= b * bar_sec <= min(max_duration_sec, available)
    ]
    if valid_bars:
        # Pick the bar count closest to a balanced middle or longest available clean phrase
        chosen_bars = valid_bars[len(valid_bars) // 2]
        clip_dur = round(chosen_bars * bar_sec, 3)
    else:
        clip_dur = round(min(max_duration_sec, available), 3)
        chosen_bars = max(4, round(clip_dur / bar_sec))

    if clip_dur < min_duration_sec:
        return None

    end_sec = round(best_start + clip_dur, 3)
    seg = wav[int(best_start * sr) : int(end_sec * sr)]
    seg_rms = compute_rms_dbfs(seg)
    if seg_rms < -38.0:
        return None

    return SliceWindow(
        start_sec=round(best_start, 3),
        end_sec=end_sec,
        duration_sec=clip_dur,
        est_bpm=round(est_bpm, 2),
        bars=chosen_bars,
        rms_dbfs=seg_rms,
        intro_trimmed_sec=round(best_start, 3),
    )


def export_clean_audio_slice(
    src_path: Path,
    dst_path: Path,
    start_sec: float,
    duration_sec: float,
    *,
    sample_rate: int = 44100,
    fade_ms: float = 30.0,
) -> None:
    """Slice audio with tiny edge micro-fades to avoid clicks."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fade_s = fade_ms / 1000.0
    fade_out_start = max(0.0, duration_sec - fade_s)
    af = f"afade=t=in:st=0:d={fade_s:.3f},afade=t=out:st={fade_out_start:.3f}:d={fade_s:.3f}"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{duration_sec:.3f}",
        "-i",
        str(src_path),
        "-vn",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-af",
        af,
        str(dst_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    if proc.returncode != 0 or not dst_path.is_file():
        raise RuntimeError(f"ffmpeg slice failed: {proc.stderr.decode(errors='replace')}")


def extract_video_frames_1fps(
    video_path: Path,
    out_dir: Path,
    *,
    start_sec: float,
    duration_sec: float,
    fps: float = 1.0,
    max_side_px: int = 512,
    jpeg_quality: int = 85,
) -> list[Path]:
    """Extract clean resized 1 FPS JPEGs for [start_sec, start_sec + duration_sec]."""
    out_dir.mkdir(parents=True, exist_ok=True)
    qscale = max(2, min(31, int(round(31 - (jpeg_quality / 100.0) * 29))))
    vf = f"fps={fps},scale='min({max_side_px},iw)':'min({max_side_px},ih)':force_original_aspect_ratio=decrease"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{duration_sec:.3f}",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-q:v",
        str(qscale),
        str(out_dir / "frame_%03d.jpg"),
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=90, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extract failed: {proc.stderr.decode(errors='replace')}")
    return sorted(out_dir.glob("frame_*.jpg"))


def export_cropped_silent_video(
    video_path: Path,
    out_mp4: Path,
    *,
    start_sec: float,
    duration_sec: float,
    max_side_px: int = 512,
    fps: float = 24.0,
    crf: int = 26,
) -> Path:
    """Export a compact, strictly silent (-an) H.264 MP4 cropped to [start_sec, start_sec + duration_sec]."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
    vf = (
        f"scale='min({max_side_px},iw)':'min({max_side_px},ih)':force_original_aspect_ratio=decrease,"
        "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-t",
        f"{duration_sec:.3f}",
        "-i",
        str(video_path),
        "-an",
        "-vf",
        vf,
        "-r",
        f"{fps:g}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=180, check=False)
    if proc.returncode != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size < 10_000:
        tmp_mp4.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg cropped MP4 export failed: {proc.stderr.decode(errors='replace')}")
    tmp_mp4.replace(out_mp4)
    return out_mp4


def check_image_quality(
    pil_image: Any,
    *,
    min_side_px: int = 384,
    min_aspect: float = 0.4,
    max_aspect: float = 2.5,
    min_laplacian_var: float = 35.0,
) -> tuple[bool, dict[str, Any]]:
    """Filter out tiny, extreme-aspect, solid-color, or blurry images."""
    w, h = pil_image.size
    if min(w, h) < min_side_px:
        return False, {"reason": "too_small", "w": w, "h": h}
    aspect = w / max(1, h)
    if aspect < min_aspect or aspect > max_aspect:
        return False, {"reason": "bad_aspect", "aspect": round(aspect, 2)}

    gray = np.asarray(pil_image.convert("L"), dtype=np.float32)
    # 3x3 discrete Laplacian variance without requiring OpenCV locally
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    lap_var = float(np.var(lap))
    if lap_var < min_laplacian_var:
        return False, {"reason": "blurry_or_flat", "laplacian_var": round(lap_var, 2)}
    return True, {"w": w, "h": h, "aspect": round(aspect, 2), "laplacian_var": round(lap_var, 2)}
