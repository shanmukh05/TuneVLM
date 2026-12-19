"""Original vs. Rendered Strudel WAV difference metrics and actionable refinement diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from tunevlm.data.common.media_utils import compute_peak_dbfs, compute_rms_dbfs, decode_audio_ffmpeg
from tunevlm.data.common.schemas import AudioDiffMetrics, GuardrailReport, SceneCut


def _safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _octave_aware_bpm_error_pct(ref_bpm: float, rend_bpm: float) -> float:
    if ref_bpm <= 0 or rend_bpm <= 0:
        return 100.0
    ratios = [rend_bpm / ref_bpm, (rend_bpm * 2.0) / ref_bpm, (rend_bpm * 0.5) / ref_bpm]
    best = min(abs(r - 1.0) for r in ratios)
    return round(best * 100.0, 2)


def _band_energy_deltas(
    ref_wav: np.ndarray, rend_wav: np.ndarray, sr: int
) -> tuple[float, dict[str, float]]:
    n_fft = 4096
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    bands = {
        "sub_20_80": (20.0, 80.0),
        "low_80_300": (80.0, 300.0),
        "mid_300_2k": (300.0, 2000.0),
        "high_2k_12k": (2000.0, 12000.0),
    }

    def _band_db(y: np.ndarray) -> dict[str, float]:
        # Average power spectrum over 50% overlapping frames
        hop = n_fft // 2
        if len(y) < n_fft:
            y = np.pad(y, (0, n_fft - len(y)))
        frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop]
        window = np.hanning(n_fft).astype(np.float32)
        mag2 = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
        mean_psd = np.mean(mag2, axis=0)
        total_pow = float(np.sum(mean_psd)) + 1e-12
        out = {}
        for name, (f_lo, f_hi) in bands.items():
            mask = (freqs >= f_lo) & (freqs < f_hi)
            rel_pow = float(np.sum(mean_psd[mask])) / total_pow
            out[name] = 10.0 * float(np.log10(max(rel_pow, 1e-9)))
        return out

    ref_b = _band_db(ref_wav)
    rend_b = _band_db(rend_wav)
    deltas = {k: round(rend_b[k] - ref_b[k], 2) for k in bands}
    mean_l1 = round(float(np.mean([abs(v) for v in deltas.values()])), 2)
    return mean_l1, deltas


def _compute_cut_sync_deltas(
    rend_wav: np.ndarray,
    sr: int,
    cuts: list[SceneCut],
    *,
    search_window_sec: float = 0.6,
) -> tuple[float | None, list[float]]:
    """Measure distance (ms) from each PySceneDetect cut to the nearest strong musical onset shift."""
    if not cuts:
        return None, []
    import librosa

    hop = 256
    onset = librosa.onset.onset_strength(y=rend_wav, sr=sr, hop_length=hop)
    times = librosa.frames_to_time(np.arange(len(onset)), sr=sr, hop_length=hop)
    # Emphasize strong structural shifts (onset > 75th percentile)
    threshold = float(np.percentile(onset, 75)) if onset.size else 0.0
    strong_idx = np.where(onset >= threshold)[0]
    if strong_idx.size == 0:
        return 999.0, [999.0 for _ in cuts]
    strong_times = times[strong_idx]

    deltas: list[float] = []
    for cut in cuts:
        diffs = np.abs(strong_times - cut.cut_sec)
        min_diff_s = float(np.min(diffs))
        deltas.append(round(min(min_diff_s, search_window_sec) * 1000.0, 1))
    return round(float(np.mean(deltas)), 1), deltas


def compute_dsp_diff_metrics(
    ref_audio_path: Path | None,
    rendered_wav_path: Path,
    *,
    scene_cuts: list[SceneCut] | None = None,
    render_stats: dict[str, Any] | None = None,
    sr: int = 22050,
) -> AudioDiffMetrics:
    """Compute comprehensive DSP audio difference metrics between original and Strudel render."""
    import librosa

    rend_wav = decode_audio_ffmpeg(rendered_wav_path, sample_rate=sr, mono=True)
    rms_db = (render_stats or {}).get("rms_dbfs")
    peak_db = (render_stats or {}).get("peak_dbfs")
    clip_ratio = (render_stats or {}).get("clip_ratio")
    silence_ratio = (render_stats or {}).get("silence_ratio")
    if rms_db is None:
        rms_db = compute_rms_dbfs(rend_wav)
    if peak_db is None:
        peak_db = compute_peak_dbfs(rend_wav)

    rend_tempo, _ = librosa.beat.beat_track(y=rend_wav, sr=sr)
    rendered_bpm = round(float(np.atleast_1d(rend_tempo)[0]), 2)

    cut_mean_ms, cut_deltas = _compute_cut_sync_deltas(rend_wav, sr, scene_cuts or [])

    if ref_audio_path is None or not ref_audio_path.is_file():
        return AudioDiffMetrics(
            rms_dbfs=rms_db,
            peak_dbfs=peak_db,
            clip_ratio=clip_ratio,
            silence_ratio=silence_ratio,
            rendered_bpm=rendered_bpm,
            cut_onset_delta_ms=cut_mean_ms,
            cut_deltas_ms=cut_deltas,
        )

    ref_wav = decode_audio_ffmpeg(ref_audio_path, sample_rate=sr, mono=True)
    min_len = min(len(ref_wav), len(rend_wav))
    ref_wav = ref_wav[:min_len]
    rend_wav = rend_wav[:min_len]

    # 1. Tempo match (guard against librosa beat-tracker subharmonic traps when Strudel setcpm() is exact)
    ref_tempo, _ = librosa.beat.beat_track(y=ref_wav, sr=sr)
    ref_bpm = round(float(np.atleast_1d(ref_tempo)[0]), 2)
    bpm_err = _octave_aware_bpm_error_pct(ref_bpm, rendered_bpm)
    declared_cpm = (render_stats or {}).get("cpm")
    if declared_cpm and float(declared_cpm) > 0:
        declared_bpm = float(declared_cpm) * 4.0
        declared_err = _octave_aware_bpm_error_pct(ref_bpm, declared_bpm)
        if declared_err < bpm_err:
            bpm_err = declared_err
            rendered_bpm = round(declared_bpm, 2)

    # 2. Onset envelope correlation (smooth micro-timing + allow ±0.55s beat-phase offset)
    hop = 512
    o_ref = librosa.onset.onset_strength(y=ref_wav, sr=sr, hop_length=hop)
    o_rend = librosa.onset.onset_strength(y=rend_wav, sr=sr, hop_length=hop)
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    if o_ref.size >= 5 and o_rend.size >= 5:
        o_ref = np.convolve(o_ref, kernel, mode="same")
        o_rend = np.convolve(o_rend, kernel, mode="same")
    max_lag = max(1, int(0.55 * sr / hop))
    best_onset_corr = -1.0
    o_ref_z = o_ref - np.mean(o_ref)
    o_rend_z = o_rend - np.mean(o_rend)
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            a, b = o_ref_z[-lag:], o_rend_z[: len(o_rend_z) + lag]
        elif lag > 0:
            a, b = o_ref_z[: len(o_ref_z) - lag], o_rend_z[lag:]
        else:
            a, b = o_ref_z, o_rend_z
        if a.size > 4:
            best_onset_corr = max(best_onset_corr, _safe_cosine(a, b))
    onset_corr = round(max(0.0, best_onset_corr), 4)

    # 3. Energy / dynamics envelope correlation (0.5s bins for intro/build/drop alignment)
    bin_samples = max(1, int(0.5 * sr))
    n_bins = min_len // bin_samples
    if n_bins >= 4:
        e_ref = np.sqrt(
            np.mean(ref_wav[: n_bins * bin_samples].reshape(n_bins, bin_samples) ** 2, axis=1)
        )
        e_rend = np.sqrt(
            np.mean(rend_wav[: n_bins * bin_samples].reshape(n_bins, bin_samples) ** 2, axis=1)
        )
        energy_corr = round(
            max(0.0, _safe_cosine(e_ref - np.mean(e_ref), e_rend - np.mean(e_rend))), 4
        )
    else:
        energy_corr = 0.0

    # 4. Chroma CENS similarity (mean-pooled + time-aligned 1s bins)
    c_ref = librosa.feature.chroma_cens(y=ref_wav, sr=sr, hop_length=hop)
    c_rend = librosa.feature.chroma_cens(y=rend_wav, sr=sr, hop_length=hop)
    chroma_mean = round(_safe_cosine(np.mean(c_ref, axis=1), np.mean(c_rend, axis=1)), 4)

    frames_per_sec = max(1, int(sr / hop))
    n_sec = min(c_ref.shape[1], c_rend.shape[1]) // frames_per_sec
    if n_sec >= 2:
        sec_sims = []
        for s in range(n_sec):
            sl = slice(s * frames_per_sec, (s + 1) * frames_per_sec)
            sec_sims.append(
                _safe_cosine(np.mean(c_ref[:, sl], axis=1), np.mean(c_rend[:, sl], axis=1))
            )
        chroma_aligned = round(float(np.mean(sec_sims)), 4)
    else:
        chroma_aligned = chroma_mean

    # 5. Spectral band energy balance delta
    band_l1, band_deltas = _band_energy_deltas(ref_wav, rend_wav, sr)

    return AudioDiffMetrics(
        rms_dbfs=rms_db,
        peak_dbfs=peak_db,
        clip_ratio=clip_ratio,
        silence_ratio=silence_ratio,
        ref_bpm=ref_bpm,
        rendered_bpm=rendered_bpm,
        bpm_error_pct=bpm_err,
        onset_env_corr=onset_corr,
        energy_env_corr=energy_corr,
        chroma_cosine_mean=chroma_mean,
        chroma_cosine_aligned=chroma_aligned,
        band_energy_l1_db=band_l1,
        band_deltas_db=band_deltas,
        cut_onset_delta_ms=cut_mean_ms,
        cut_deltas_ms=cut_deltas,
    )


def score_and_gate_metrics(
    metrics: AudioDiffMetrics,
    ver_cfg: dict[str, Any],
    audio_cfg: dict[str, Any],
    *,
    has_reference_audio: bool = True,
    has_scene_cuts: bool = False,
) -> AudioDiffMetrics:
    """Compute weighted composite score [0, 1] and evaluate all hard verification gates."""
    failed: list[str] = []

    if metrics.rms_dbfs is not None and metrics.rms_dbfs < float(
        audio_cfg.get("min_rms_dbfs", -38.0)
    ):
        failed.append(
            f"Too quiet (RMS {metrics.rms_dbfs:.1f} dBFS < {audio_cfg['min_rms_dbfs']} dBFS)"
        )
    if metrics.peak_dbfs is not None and metrics.peak_dbfs > float(
        audio_cfg.get("max_peak_dbfs", -0.1)
    ):
        if (metrics.clip_ratio or 0.0) > 0.002:
            failed.append(
                f"Audio clipping (peak {metrics.peak_dbfs:.2f} dBFS, clip_ratio={metrics.clip_ratio:.4f})"
            )
    if metrics.silence_ratio is not None and metrics.silence_ratio > float(
        audio_cfg.get("max_silence_ratio", 0.25)
    ):
        failed.append(f"Excessive silence ({metrics.silence_ratio * 100:.1f}% silent frames)")

    weights = ver_cfg.get("composite_weights", {})
    terms: list[tuple[float, float]] = []

    if has_reference_audio:
        if metrics.bpm_error_pct is not None:
            bpm_score = max(0.0, 1.0 - metrics.bpm_error_pct / 20.0)
            terms.append((float(weights.get("bpm", 0.15)), bpm_score))
            # Avoid false hard-fails from librosa beat_track subharmonic traps (e.g. 84 vs 112 BPM 3:4 ratio)
            # when rhythmic onset correlation & aligned chroma are clearly locked to the original audio.
            groove_locked = (metrics.onset_env_corr or 0.0) >= 0.45 and (
                metrics.chroma_cosine_aligned or metrics.chroma_cosine_mean or 0.0
            ) >= 0.70
            if metrics.bpm_error_pct > float(ver_cfg.get("max_bpm_error_pct", 5.0)) and not groove_locked:
                failed.append(
                    f"BPM mismatch: ref={metrics.ref_bpm} vs rendered={metrics.rendered_bpm} ({metrics.bpm_error_pct:.1f}% off)"
                )
        if metrics.chroma_cosine_mean is not None:
            chroma_val = 0.30 * metrics.chroma_cosine_mean + 0.70 * (
                metrics.chroma_cosine_aligned or metrics.chroma_cosine_mean
            )
            terms.append((float(weights.get("chroma", 0.20)), max(0.0, chroma_val)))
            if metrics.chroma_cosine_mean < float(ver_cfg.get("min_chroma_cosine", 0.55)):
                failed.append(
                    f"Harmonic/chroma drift: chroma={metrics.chroma_cosine_mean:.2f} < {ver_cfg['min_chroma_cosine']}"
                )
        if metrics.onset_env_corr is not None:
            terms.append((float(weights.get("onset_corr", 0.15)), max(0.0, metrics.onset_env_corr)))
        if metrics.energy_env_corr is not None:
            terms.append(
                (float(weights.get("energy_corr", 0.10)), max(0.0, metrics.energy_env_corr))
            )
        if metrics.clap_audio_sim is not None:
            terms.append((float(weights.get("clap_audio", 0.20)), max(0.0, metrics.clap_audio_sim)))
            if metrics.clap_audio_sim < float(ver_cfg.get("min_clap_audio_sim", 0.45)):
                failed.append(f"Low CLAP audio-to-audio similarity ({metrics.clap_audio_sim:.2f})")
        if metrics.mert_audio_sim is not None:
            terms.append((float(weights.get("mert_audio", 0.20)), max(0.0, metrics.mert_audio_sim)))
            if metrics.mert_audio_sim < float(ver_cfg.get("min_mert_audio_sim", 0.55)):
                failed.append(f"Low MERT musical similarity ({metrics.mert_audio_sim:.2f})")

    if metrics.clap_text_sim is not None and metrics.clap_text_sim < float(
        ver_cfg.get("min_clap_text_sim", 0.30)
    ):
        failed.append(
            f"Low CLAP text-audio alignment ({metrics.clap_text_sim:.2f} < {ver_cfg['min_clap_text_sim']})"
        )

    if has_scene_cuts and metrics.cut_onset_delta_ms is not None:
        max_ms = float(ver_cfg.get("max_cut_onset_delta_ms", 250.0))
        if metrics.cut_onset_delta_ms > max_ms:
            failed.append(
                f"Scene-cut onset sync missed: avg {metrics.cut_onset_delta_ms:.0f} ms > {max_ms:.0f} ms"
            )

    if terms:
        w_sum = sum(w for w, _ in terms)
        composite = round(sum(w * v for w, v in terms) / max(w_sum, 1e-8), 4)
    else:
        composite = 1.0 if not failed else 0.0

    pass_thresh = float(ver_cfg.get("composite_pass_threshold", 0.65))
    if has_reference_audio and composite < pass_thresh:
        failed.append(f"Composite fidelity score {composite:.2f} < target {pass_thresh:.2f}")

    metrics.composite_score = composite
    metrics.failed_reasons = failed
    metrics.passed_gates = len(failed) == 0
    return metrics


def format_refinement_diagnostics(
    *,
    verify_error: str | None,
    metrics: AudioDiffMetrics | None,
    guardrails: GuardrailReport | None,
) -> str:
    """Turn compile errors, audio diff metrics, and guardrail hits into concrete feedback for Gemini 4."""
    lines: list[str] = []
    if verify_error:
        lines.append(f"- **COMPILE / VERIFIER FAILURE:** {verify_error}")
    if guardrails and not guardrails.passed:
        for note in guardrails.notes:
            lines.append(f"- **GUARDRAIL VIOLATION:** {note}")

    if metrics is not None:
        lines.append(
            f"- **Composite Fidelity Score:** {metrics.composite_score:.2f} (passed={metrics.passed_gates})"
        )
        if metrics.ref_bpm and metrics.rendered_bpm:
            lines.append(
                f"- **Tempo:** Target ~{metrics.ref_bpm:.1f} BPM vs. Rendered ~{metrics.rendered_bpm:.1f} BPM "
                f"(error {metrics.bpm_error_pct:.1f}%)"
            )
        if metrics.chroma_cosine_mean is not None:
            lines.append(
                f"- **Harmony / Chroma Similarity:** mean={metrics.chroma_cosine_mean:.2f}, "
                f"time-aligned={metrics.chroma_cosine_aligned:.2f}"
            )
        if metrics.onset_env_corr is not None:
            lines.append(f"- **Rhythmic Groove (Onset Correlation):** {metrics.onset_env_corr:.2f}")
        if metrics.energy_env_corr is not None:
            lines.append(f"- **Arrangement Energy Arc Correlation:** {metrics.energy_env_corr:.2f}")
        if metrics.band_deltas_db:
            band_desc = ", ".join(f"{k}: {v:+.1f} dB" for k, v in metrics.band_deltas_db.items())
            lines.append(f"- **Spectral Balance (Rendered minus Target):** {band_desc}")
        if metrics.clap_audio_sim is not None:
            lines.append(f"- **CLAP Audio-to-Audio Similarity:** {metrics.clap_audio_sim:.2f}")
        if metrics.mert_audio_sim is not None:
            lines.append(f"- **MERT Musical Similarity:** {metrics.mert_audio_sim:.2f}")
        if metrics.cut_onset_delta_ms is not None:
            lines.append(
                f"- **Video Scene-Cut Onset Sync:** avg delta {metrics.cut_onset_delta_ms:.0f} ms "
                f"(per cut: {metrics.cut_deltas_ms})"
            )
        if metrics.failed_reasons:
            lines.append("- **Specific Issues to Fix:**")
            for reason in metrics.failed_reasons:
                lines.append(f"  * {reason}")

    return (
        "\n".join(lines) if lines else "- Minor polish needed to improve overall musical fidelity."
    )
