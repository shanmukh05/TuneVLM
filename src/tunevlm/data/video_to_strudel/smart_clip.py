"""Smart PySceneDetect + Audio-Boundary 20-40s Video Clipper (never cuts mid-shot or dead intros)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tunevlm.data.common.media_utils import compute_rms_dbfs, decode_audio_ffmpeg
from tunevlm.data.common.schemas import SceneCut


@dataclass
class SmartVideoWindow:
    start_sec: float
    end_sec: float
    duration_sec: float
    relative_cuts: list[SceneCut]
    est_bpm: float
    window_score: float


def detect_video_scene_boundaries(
    video_path: Path, *, threshold: float = 27.0
) -> tuple[list[float], float]:
    """Run PySceneDetect (ContentDetector + AdaptiveDetector) to locate exact clean shot cuts."""
    from scenedetect import SceneManager, open_video
    from scenedetect.detectors import AdaptiveDetector, ContentDetector

    video = open_video(str(video_path))
    duration_sec = float(video.duration.get_seconds())
    manager = SceneManager()
    manager.add_detector(ContentDetector(threshold=threshold))
    manager.add_detector(AdaptiveDetector())
    manager.detect_scenes(video, show_progress=False)
    scene_list = manager.get_scene_list()

    boundaries = {0.0, round(duration_sec, 3)}
    for start_t, end_t in scene_list:
        boundaries.add(round(float(start_t.get_seconds()), 3))
        boundaries.add(round(float(end_t.get_seconds()), 3))
    return sorted(boundaries), duration_sec


def select_best_scene_aligned_window(
    video_path: Path,
    clean_music_wav: Path,
    *,
    min_duration_sec: float = 20.0,
    max_duration_sec: float = 40.0,
    min_internal_cuts: int = 2,
    max_internal_cuts: int = 10,
    threshold: float = 27.0,
) -> SmartVideoWindow | None:
    """Pick the optimal [t_start, t_end] snapping BOTH edges to PySceneDetect cuts and strong music activity."""
    import librosa

    boundaries, video_dur = detect_video_scene_boundaries(video_path, threshold=threshold)
    if video_dur < min_duration_sec:
        return None

    sr = 22050
    wav = decode_audio_ffmpeg(clean_music_wav, sample_rate=sr, mono=True)
    audio_dur = len(wav) / float(sr)
    usable_dur = min(video_dur, audio_dur)
    if usable_dur < min_duration_sec:
        return None

    hop = 512
    onset_env = librosa.onset.onset_strength(y=wav, sr=sr, hop_length=hop)
    tempo, _ = librosa.beat.beat_track(y=wav, sr=sr, hop_length=hop)
    est_bpm = float(np.atleast_1d(tempo)[0])
    if not np.isfinite(est_bpm) or est_bpm < 50.0 or est_bpm > 210.0:
        est_bpm = 120.0

    # Keep only boundaries within usable_dur
    pts = [t for t in boundaries if 0.0 <= t <= usable_dur]
    if not pts or pts[-1] < usable_dur - 0.5:
        pts.append(round(usable_dur, 3))

    def _search(min_c: int, max_c: int) -> SmartVideoWindow | None:
        chosen: SmartVideoWindow | None = None
        for i, t0 in enumerate(pts):
            for j in range(i + 1, len(pts)):
                t1 = pts[j]
                dur = round(t1 - t0, 3)
                if dur < min_duration_sec:
                    continue
                if dur > max_duration_sec:
                    break

                internal = [
                    round(t - t0, 3) for t in pts[i + 1 : j] if 0.5 < (t - t0) < (dur - 0.5)
                ]
                if not (min_c <= len(internal) <= max_c):
                    continue
                if len(internal) > max_internal_cuts:
                    step = len(internal) / float(max_internal_cuts)
                    internal = [internal[int(k * step)] for k in range(max_internal_cuts)]

                seg = wav[int(t0 * sr) : int(t1 * sr)]
                seg_rms = compute_rms_dbfs(seg)
                if seg_rms < -34.0:
                    continue

                # Reward active music right from t0 (no dead intro) + clean cut density
                open_seg = wav[int(t0 * sr) : int(min(t1, t0 + 3.0) * sr)]
                open_rms = compute_rms_dbfs(open_seg)
                f0 = min(len(onset_env) - 1, int(t0 * sr / hop))
                start_attack = float(np.mean(onset_env[f0 : min(len(onset_env), f0 + 12)]))
                score = seg_rms + 0.5 * open_rms + 1.5 * start_attack + 0.4 * len(internal)

                if chosen is None or score > chosen.window_score:
                    chosen = SmartVideoWindow(
                        start_sec=t0,
                        end_sec=t1,
                        duration_sec=dur,
                        relative_cuts=[SceneCut(cut_sec=c, cut_type="hard_cut") for c in internal],
                        est_bpm=round(est_bpm, 2),
                        window_score=round(score, 3),
                    )
        return chosen

    best = _search(min_internal_cuts, max_internal_cuts)
    if best is None:
        # Relax cut-density bounds for fast-cut trailers or gentle single-cut 20-40s scenes
        best = _search(1, max_internal_cuts * 3)
    return best
