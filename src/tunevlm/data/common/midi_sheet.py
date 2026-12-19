"""Path B v2 Aligned MIDI Sheet Extractor (MuScriptor .mid + WAV -> Duration & Audio-Accent Guide).

Converts a MuScriptor-large MIDI transcription + its reference WAV audio into a compact,
phase-aligned bar-by-bar Strudel guide featuring:
  - Cross-correlated WAV-to-MIDI phase alignment (removes MuScriptor's leading quantization padding)
  - Exact fractional pickup cycle alignment for Strudel `arrange([pickupCycles, pat16], [1, bar1], ...)`
  - Preserved note sustain durations (`@2`, `@3`, `@4`, `@12`, ...)
  - Automatic low (<C3) / mid-high (>=C3) register splitting for wide-range polyphonic tracks
  - Audio-weighted drum accents (`BD`/`SD`/`HH` strong, lowercase soft, `?` likely MIDI artifact)
  - Neutral spectral & bar-by-bar RMS/brightness profile (for detecting FX/breakdowns MIDI misses)
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import TYPE_CHECKING

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

if TYPE_CHECKING:
    from tunevlm.data.common.schemas import SampleRecord

NOTE_NAMES = ["c", "cs", "d", "eb", "e", "f", "fs", "g", "gs", "a", "bb", "b"]
DRUM_NAMES = {
    35: "bd",
    36: "bd",
    37: "rim",
    38: "sd",
    39: "cp",
    40: "sd",
    41: "lt",
    42: "hh",
    43: "lt",
    44: "hh",
    45: "mt",
    46: "oh",
    47: "mt",
    48: "ht",
    49: "cr",
    50: "ht",
    51: "rd",
    52: "cr",
    53: "rd",
    54: "tb",
    55: "cr",
    56: "cb",
    57: "cr",
    62: "hc",
    63: "hc",
    64: "lc",
    65: "ht",
    66: "lt",
}


def _read_vlq(data: bytes, pos: int) -> tuple[int, int]:
    val = 0
    while True:
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos


def _midi_note_name(pitch: int) -> str:
    return f"{NOTE_NAMES[pitch % 12]}{(pitch // 12) - 1}"


def parse_midi(path: Path) -> tuple[float, list[tuple[str, bool, list[tuple[float, float, int, int]]]]]:
    """Pure-Python Standard MIDI File (SMF) parser returning (bpm, [(track_name, is_drum, notes)]).

    Each note tuple is `(start_beat, duration_beats, midi_pitch, velocity)`.
    """
    data = path.read_bytes()
    if data[:4] != b"MThd":
        raise ValueError(f"Not a valid SMF MIDI file: {path}")
    hlen = struct.unpack(">I", data[4:8])[0]
    _, ntrks, tpb = struct.unpack(">HHH", data[8:14])
    pos = 8 + hlen
    tempo_us = 500000
    tracks: list[tuple[str, bool, list[tuple[float, float, int, int]]]] = []

    for t in range(ntrks):
        if pos + 8 > len(data) or data[pos : pos + 4] != b"MTrk":
            break
        tlen = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        end = min(len(data), pos + 8 + tlen)
        p = pos + 8
        tick = 0
        running: int | None = None
        name = ""
        active: dict[tuple[int, int], tuple[int, int]] = {}
        notes: list[tuple[float, float, int, int]] = []
        is_drum = False

        while p < end:
            dt, p = _read_vlq(data, p)
            tick += dt
            if p >= end:
                break
            b = data[p]
            if b == 0xFF:
                mt = data[p + 1]
                p += 2
                ml, p = _read_vlq(data, p)
                payload = data[p : p + ml]
                p += ml
                if mt == 0x51 and ml == 3:
                    tempo_us = (payload[0] << 16) | (payload[1] << 8) | payload[2]
                elif mt == 0x03:
                    name = payload.decode("utf-8", errors="replace").strip()
            elif b in (0xF0, 0xF7):
                p += 1
                ml, p = _read_vlq(data, p)
                p += ml
            else:
                if b & 0x80:
                    running = b
                    p += 1
                if running is None:
                    break
                st = running & 0xF0
                ch = running & 0x0F
                if ch == 9:
                    is_drum = True
                if st in (0xC0, 0xD0):
                    p += 1
                else:
                    if p + 2 > end:
                        break
                    d1, d2 = data[p], data[p + 1]
                    p += 2
                    if st == 0x90 and d2 > 0:
                        active[(ch, d1)] = (tick, d2)
                    elif st == 0x80 or (st == 0x90 and d2 == 0):
                        if (ch, d1) in active:
                            st_t, vel = active.pop((ch, d1))
                            notes.append((st_t / tpb, max(0.0625, (tick - st_t) / tpb), d1, vel))

        for (_, d1), (st_t, vel) in active.items():
            notes.append((st_t / tpb, 0.25, d1, vel))
        if notes:
            tracks.append((name or f"track_{t}", is_drum or ("drum" in name.lower()), sorted(notes)))
        pos = end

    bpm = 60e6 / max(tempo_us, 1)
    return bpm, tracks


def _estimate_midi_shift_sec(
    y: np.ndarray,
    sr: int,
    bpm: float,
    tracks: list[tuple[str, bool, list[tuple[float, float, int, int]]]],
) -> tuple[float, float]:
    """Find shift = (midi_sec - wav_sec) maximizing onset envelope correlation."""
    dur = len(y) / sr
    hop = 256
    fps = sr / hop
    o_wav = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    beat_sec = 60.0 / bpm
    n_frames = max(len(o_wav), int((dur + 6.0) * fps))
    o_mid = np.zeros(n_frames, dtype=np.float64)
    for _, is_d, notes in tracks:
        w = 1.5 if is_d else 1.0
        for b0, _, _, _ in notes:
            idx = int(round(b0 * beat_sec * fps))
            if 0 <= idx < n_frames:
                o_mid[idx] += w
    kern = np.exp(-0.5 * (np.arange(-3, 4) / 1.2) ** 2)
    o_mid = np.convolve(o_mid, kern, mode="same")

    best_lag, best_corr = 0.0, -1e9
    for lag_f in range(int(-0.5 * fps), int(3.5 * fps)):
        if lag_f >= 0:
            a = o_wav[: min(len(o_wav), n_frames - lag_f)]
            b = o_mid[lag_f : lag_f + len(a)]
        else:
            a = o_wav[-lag_f : min(len(o_wav), n_frames - lag_f)]
            b = o_mid[: len(a)]
        if len(a) < 50:
            continue
        c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if c > best_corr:
            best_corr, best_lag = c, lag_f / fps
    return best_lag, best_corr


def _bandpass(y: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    nyq = sr * 0.5
    sos = butter(4, [max(15.0, lo) / nyq, min(nyq * 0.96, hi) / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, y)


def _format_melodic_bar_with_durations(
    bar_notes: list[tuple[float, float, int, int]],
    b_start: float,
    step_shift: int,
    max_steps: int,
) -> str:
    """Format melodic/chord bar preserving exact durations (@2, @3, @4...) totaling 16 steps."""
    by_step: dict[int, list[tuple[int, int]]] = {}
    for b0, bdur, pitch, _ in bar_notes:
        st = int(round((b0 - b_start) * 4.0)) - step_shift
        if 0 <= st < max_steps:
            d16 = max(1, min(16 - st, int(round(bdur * 4.0))))
            by_step.setdefault(st, []).append((pitch, d16))

    if not by_step:
        return ""

    toks: list[str] = []
    sorted_starts = sorted(by_step.keys())
    pos = 0
    for idx, st in enumerate(sorted_starts):
        if st > pos:
            gap = st - pos
            toks.append("~" if gap == 1 else f"~@{gap}")
            pos = st
        next_st = sorted_starts[idx + 1] if idx + 1 < len(sorted_starts) else max_steps
        ev = by_step[st]
        pitches = sorted({p for p, _ in ev})
        raw_dur = max(d for _, d in ev)
        slot_dur = max(1, min(raw_dur, next_st - st))
        lbl = (
            _midi_note_name(pitches[0])
            if len(pitches) == 1
            else f"[{','.join(_midi_note_name(p) for p in pitches)}]"
        )
        toks.append(lbl if slot_dur == 1 else f"{lbl}@{slot_dur}")
        pos = st + slot_dur
    if pos < 16:
        rem = 16 - pos
        toks.append("~" if rem == 1 else f"~@{rem}")
    return " ".join(toks)


def build_aligned_midi_sheet(wav_path: Path, mid_path: Path) -> str:
    """Build the Path B v2 aligned MIDI + duration + audio-accent transcription sheet."""
    bpm_raw, raw_tracks = parse_midi(mid_path)
    if not raw_tracks:
        return ""
    bpm = round(bpm_raw, 1) if abs(bpm_raw - round(bpm_raw)) > 0.25 else float(round(bpm_raw))
    beat_sec = 60.0 / bpm_raw
    bar_sec = 4.0 * beat_sec

    y, sr = librosa.load(str(wav_path), sr=44100, mono=True)
    dur = len(y) / sr
    y22 = librosa.resample(y, orig_sr=sr, target_sr=22050)
    midi_shift_sec, align_corr = _estimate_midi_shift_sec(y22, 22050, bpm_raw, raw_tracks)

    # Split wide-range polyphonic tracks into Bass (<C3) and Mid/High (>=C3)
    tracks: list[tuple[str, bool, list[tuple[float, float, int, int]]]] = []
    for tname, is_drum, notes in raw_tracks:
        if is_drum:
            tracks.append((tname, True, notes))
            continue
        pitches = [n[2] for n in notes]
        if min(pitches) < 48 and max(pitches) >= 57:
            lo = [n for n in notes if n[2] < 48]
            hi = [n for n in notes if n[2] >= 48]
            if lo:
                tracks.append((f"{tname} (low <C3)", False, lo))
            if hi:
                tracks.append((f"{tname} (mid/hi >=C3)", False, hi))
        else:
            tracks.append((tname, False, notes))

    # Audio-weighted percussive transient envelopes for true drum accent annotations
    _, y_perc = librosa.effects.hpss(y, margin=1.5)
    hop = 256
    fps = sr / hop
    env_bands = {
        "Kick": librosa.onset.onset_strength(y=_bandpass(y_perc, sr, 25, 160), sr=sr, hop_length=hop),
        "Snare/Rim": librosa.onset.onset_strength(y=_bandpass(y_perc, sr, 200, 3200), sr=sr, hop_length=hop),
        "Hats/Cym": librosa.onset.onset_strength(y=_bandpass(y_perc, sr, 4200, 15000), sr=sr, hop_length=hop),
        "Perc": librosa.onset.onset_strength(y=_bandpass(y_perc, sr, 300, 5000), sr=sr, hop_length=hop),
    }
    env_p97 = {k: max(float(np.percentile(v, 97)), 1e-6) for k, v in env_bands.items()}

    def _hit_strength(gname: str, t_wav: float) -> float:
        env = env_bands[gname]
        c = int(round(t_wav * fps))
        lo = max(0, c - 4)
        hi = min(len(env), c + 5)
        if hi <= lo:
            return 0.0
        return float(np.max(env[lo:hi])) / env_p97[gname]

    # Neutral spectral reference (no artificial low-pass muffling bias)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    def _band_db(f_lo: float, f_hi: float) -> float:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        return 10.0 * math.log10(max(float(np.mean(S[mask])) if np.any(mask) else 1e-12, 1e-12))

    b_sub, b_low, b_mid, b_hi = _band_db(20, 80), _band_db(80, 300), _band_db(300, 2000), _band_db(2000, 12000)
    b_ref = max(b_sub, b_low, b_mid, b_hi)
    centroid_hz = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    rolloff_hz = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)))
    rms_all = float(np.sqrt(np.mean(y**2))) + 1e-9

    k_first_full = int(math.ceil((midi_shift_sec - 0.05) / bar_sec))
    bar1_wav_sec = max(0.0, k_first_full * bar_sec - midi_shift_sec)
    pickup_steps = int(round(bar1_wav_sec / (bar_sec / 16.0)))
    pickup_cycles = pickup_steps / 16.0
    max_bar_idx = int(math.ceil((dur - bar1_wav_sec) / bar_sec))
    has_pickup = pickup_steps >= 1 and any(
        (b0 < k_first_full * 4.0 - 0.05) and (b0 * beat_sec - midi_shift_sec >= -0.08)
        for _, _, ns in tracks
        for b0, _, _, _ in ns
    )
    start_bar_idx = 0 if has_pickup else 1

    if has_pickup:
        align_note = (
            f" — {pickup_steps}/16-step pickup ({pickup_cycles:.4f} cycles) before Bar 1; "
            f"Pickup row is already shifted to start at t=0.00s for `arrange([{pickup_cycles:.4f}, pickup16], [1, bar1], ...)`."
        )
    elif pickup_cycles >= 0.02:
        align_note = f" — lead with `[{pickup_cycles:.4f}, silence]` so Bar 1 lands at {bar1_wav_sec:.3f}s."
    else:
        align_note = " — Bar 1 starts right at t=0.0s."

    header = (
        f"=== MUSCRIPTOR ALIGNED MIDI (WITH DURATIONS & AUDIO ACCENTS) ===\n"
        f"Audio Duration: {dur:.2f}s | Tempo: {bpm:.1f} BPM -> setcpm({bpm:.1f}/4) (exact={bpm_raw:.2f}, bar={bar_sec:.3f}s, align_corr={align_corr:.2f})\n"
        f"Bar 1 Downbeat: t={bar1_wav_sec:.3f}s ({pickup_cycles:.4f} cycles){align_note}\n"
        f"Neutral Spectral Reference (verify brightness/warmth by EAR): centroid={centroid_hz:.0f}Hz, rolloff85={rolloff_hz:.0f}Hz | "
        f"sub={b_sub - b_ref:+.1f}dB, low={b_low - b_ref:+.1f}dB, mid={b_mid - b_ref:+.1f}dB, high={b_hi - b_ref:+.1f}dB\n"
        f"MIDI Tracks (Guide Only — override artifacts by ear!): {', '.join(tname for tname, _, _ in tracks)}\n"
        f"Legend: Melodic/chord rows use Strudel `@n` durations totaling 16 sixteenth-steps per bar.\n"
        f"        Drum rows are audio-accent weighted: UPPERCASE=strong hit, lowercase=soft/ghost hit, `tok?`=very weak in audio (likely MIDI artifact — skip unless you clearly hear it!).\n\n"
    )

    lines: list[str] = []
    for bi in range(start_bar_idx, max_bar_idx + 1):
        k_bar = k_first_full + bi - 1
        t0 = max(0.0, k_bar * bar_sec - midi_shift_sec)
        t1 = min(dur, (k_bar + 1) * bar_sec - midi_shift_sec)
        if t1 - t0 < 0.08:
            continue
        seg = y[int(t0 * sr) : int(t1 * sr)]
        bar_rms = float(np.sqrt(np.mean(seg**2))) / rms_all
        bar_cent = (
            float(np.mean(librosa.feature.spectral_centroid(y=seg, sr=sr)))
            if len(seg) > 2048
            else centroid_hz
        )

        if bi == 0:
            bar_title = (
                f"Pickup (0.00s-{t1:.2f}s, [{pickup_cycles:.4f}, pat16], first {pickup_steps}/16 active) "
                f"| energy={bar_rms:.2f}x | bright={bar_cent:.0f}Hz"
            )
        else:
            bar_title = f"Bar {bi} ({t0:.2f}s-{t1:.2f}s) | energy={bar_rms:.2f}x | bright={bar_cent:.0f}Hz"

        bar_entries = [bar_title]
        any_midi = False
        b_start = k_bar * 4.0
        b_end = (k_bar + 1) * 4.0
        step_shift = (16 - pickup_steps) if bi == 0 else 0
        max_st = pickup_steps if bi == 0 else 16

        for tname, is_drum, notes in tracks:
            bar_notes = [n for n in notes if b_start - 0.06 <= n[0] < b_end - 0.06]
            if not bar_notes:
                continue
            any_midi = True
            if is_drum:
                groups = {
                    "Kick": {35, 36},
                    "Snare/Rim": {37, 38, 39, 40},
                    "Hats/Cym": {42, 44, 46, 49, 51, 52, 53, 55, 57},
                    "Perc": set(),
                }
                known = groups["Kick"] | groups["Snare/Rim"] | groups["Hats/Cym"]
                for gname, pset in groups.items():
                    steps: list[list[str]] = [[] for _ in range(16)]
                    for b0, _, pitch, _ in bar_notes:
                        if gname == "Perc":
                            if pitch in known:
                                continue
                        elif pitch not in pset:
                            continue
                        st = int(round((b0 - b_start) * 4.0)) - step_shift
                        if 0 <= st < max_st:
                            t_wav = b0 * beat_sec - midi_shift_sec
                            strength = _hit_strength(gname, t_wav)
                            base = DRUM_NAMES.get(pitch, f"d{pitch}")
                            if strength >= 0.55:
                                tok = base.upper()
                            elif strength >= 0.22:
                                tok = base.lower()
                            else:
                                tok = f"{base.lower()}?"
                            if tok not in steps[st]:
                                steps[st].append(tok)
                    if any(steps):
                        grid = " ".join(
                            "~" if not s else (s[0] if len(s) == 1 else f"[{','.join(s)}]")
                            for s in steps
                        )
                        bar_entries.append(f"  {gname:10s}: {grid}")
            else:
                row = _format_melodic_bar_with_durations(bar_notes, b_start, step_shift, max_st)
                if row:
                    bar_entries.append(f"  {tname:24s}: {row}")

        if not any_midi:
            if bar_rms > 0.25:
                bar_entries.append(
                    "  (NO MIDI notes here, but audio energy is ACTIVE — listen closely for FX, breakdown, synth swell, or drums MIDI missed!)"
                )
            else:
                bar_entries.append("  (silent / fade-out)")

        lines.append("\n".join(bar_entries))

    return header + "\n".join(lines)


def find_midi_for_record(record: SampleRecord, data_root: Path) -> Path | None:
    """Resolve the MuScriptor `.mid` file for a SampleRecord if present."""
    candidates: list[Path] = []
    if record.midi_path:
        p = Path(record.midi_path)
        candidates.append(p if p.is_absolute() else (data_root / p))
    candidates.append(data_root / "stages" / record.stage_id / "media" / "midi" / f"{record.sample_id}.mid")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_or_build_midi_sheet_block(record: SampleRecord, data_root: Path) -> str:
    """Load pre-built Path B v2 MIDI sheet `<sample_id>.txt` (or build & cache it next to the .mid) for Call-1 prompts."""
    if not record.audio_path:
        return ""
    sheet = ""
    # 1. Prefer canonical `<sample_id>.txt` (same naming convention as audio/image/video)
    txt_candidates: list[Path] = []
    if getattr(record, "midi_sheet_path", None):
        p = Path(str(record.midi_sheet_path))
        txt_candidates.append(p if p.is_absolute() else (data_root / p))
    txt_candidates.append(
        data_root / "stages" / record.stage_id / "media" / "midi" / f"{record.sample_id}.txt"
    )
    for cand in txt_candidates:
        if cand.is_file():
            sheet = cand.read_text(encoding="utf-8").strip()
            break

    # 2. Fallback to `.mid` + legacy `*_midi_sheet_v2.txt` or build on the fly
    if not sheet:
        mid_path = find_midi_for_record(record, data_root)
        if mid_path is None:
            return ""
        canonical_txt = mid_path.with_suffix(".txt")
        legacy_txt = mid_path.with_name(f"{mid_path.stem}_midi_sheet_v2.txt")
        if canonical_txt.is_file():
            sheet = canonical_txt.read_text(encoding="utf-8").strip()
        elif legacy_txt.is_file():
            sheet = legacy_txt.read_text(encoding="utf-8").strip()
        else:
            wav_path = data_root / record.audio_path
            if not wav_path.is_file():
                return ""
            sheet = build_aligned_midi_sheet(wav_path, mid_path).strip()
            if sheet:
                canonical_txt.write_text(sheet + "\n", encoding="utf-8")
    if not sheet:
        return ""
    return (
        "\nBelow is an aligned MuScriptor MIDI guide (with note durations `@n` and audio-weighted drum accents). "
        "Remember: **the attached audio is always ground truth** — use this MIDI for exact tempo, bar alignment, pitches, durations, and structure, "
        "but override any robotic 16th-note clutter, `?` ghost artifacts, or missing drums/FX by ear:\n\n"
        f"{sheet}\n"
    )
