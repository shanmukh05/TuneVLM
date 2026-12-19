"""Pure-Node offline Strudel WAV renderer supporting variable 20s-40s clip durations."""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from tunevlm.strudel.verifier import REPO_ROOT, StrudelVerifier, VerificationResult


@dataclass
class RenderResult:
    valid: bool
    wav_path: Path | None = None
    cpm: float | None = None
    duration_sec: float = 0.0
    sample_rate: int = 48000
    rms_dbfs: float | None = None
    peak_dbfs: float | None = None
    clip_ratio: float | None = None
    silence_ratio: float | None = None
    render_ms: float = 0.0
    verification: VerificationResult | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "wav_path": str(self.wav_path) if self.wav_path else None,
            "cpm": self.cpm,
            "duration_sec": self.duration_sec,
            "sample_rate": self.sample_rate,
            "rms_dbfs": self.rms_dbfs,
            "peak_dbfs": self.peak_dbfs,
            "clip_ratio": self.clip_ratio,
            "silence_ratio": self.silence_ratio,
            "render_ms": self.render_ms,
            "error": self.error,
        }


def render_strudel_wav(
    code: str,
    target_wav: Path,
    asset_cache_dir: Path,
    *,
    seconds: float = 30.0,
    verifier: StrudelVerifier | None = None,
    timeout_sec: float = 120.0,
) -> RenderResult:
    """Verify Strudel JS and render exact variable duration WAV via verifier/render.mjs."""
    t0 = time.monotonic()
    ver = verifier or StrudelVerifier(timeout_sec=12.0)

    # First verify with default 24 cycles, then expand if needed to cover exact clip seconds.
    v_res = ver.verify(code, cycles=24)
    if not v_res.valid:
        return RenderResult(
            valid=False,
            verification=v_res,
            error=f"Verification failed [{v_res.stage}]: {v_res.error}",
            render_ms=round((time.monotonic() - t0) * 1000.0, 2),
        )

    cpm = float(v_res.cpm or 30.0)
    needed_cycles = math.ceil(seconds * cpm / 60.0) + 1
    if v_res.cycles < needed_cycles:
        if needed_cycles > 128:
            return RenderResult(
                valid=False,
                verification=v_res,
                error=f"Render window ({seconds:.1f}s at {cpm:.1f} CPM) exceeds 128-cycle limit",
                render_ms=round((time.monotonic() - t0) * 1000.0, 2),
            )
        v_res = ver.verify(code, cycles=needed_cycles)
        if not v_res.valid:
            return RenderResult(
                valid=False,
                verification=v_res,
                error=f"Expanded cycle verification failed [{v_res.stage}]: {v_res.error}",
                render_ms=round((time.monotonic() - t0) * 1000.0, 2),
            )

    target_wav = Path(target_wav).resolve()
    target_wav.parent.mkdir(parents=True, exist_ok=True)
    asset_cache_dir = Path(asset_cache_dir).resolve()
    asset_cache_dir.mkdir(parents=True, exist_ok=True)

    payload = {"cpm": cpm, "seconds": float(seconds), "events": v_res.events}
    render_js = REPO_ROOT / "verifier" / "render.mjs"

    with TemporaryDirectory(prefix="tunevlm-render-", dir=target_wav.parent) as scratch:
        tmp_wav = Path(scratch) / "audio.wav"
        payload_json = json.dumps(payload)
        proc = None
        for attempt_i in range(3):
            try:
                proc = subprocess.run(
                    ["node", str(render_js), str(tmp_wav), str(asset_cache_dir)],
                    input=payload_json,
                    text=True,
                    capture_output=True,
                    timeout=timeout_sec,
                    cwd=scratch,
                    env={"PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")},
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return RenderResult(
                    valid=False,
                    cpm=cpm,
                    verification=v_res,
                    error=f"Superdough render timed out after {timeout_sec:.0f}s",
                    render_ms=round((time.monotonic() - t0) * 1000.0, 2),
                )

            if proc.returncode == 0 and tmp_wav.is_file():
                break
            err_preview = (proc.stderr or proc.stdout or "")
            is_transient = any(
                tok in err_preview
                for tok in ("AudioWorkletGlobalScope", "decodeAudioData", "InvalidArg")
            )
            if attempt_i < 2 and is_transient:
                tmp_wav.unlink(missing_ok=True)
                time.sleep(0.3 * (attempt_i + 1))
                continue
            break

        assert proc is not None
        if proc.returncode != 0 or not tmp_wav.is_file():
            err = (proc.stderr or proc.stdout or "Strudel renderer produced no WAV").strip()
            return RenderResult(
                valid=False,
                cpm=cpm,
                verification=v_res,
                error=err,
                render_ms=round((time.monotonic() - t0) * 1000.0, 2),
            )

        stats: dict[str, Any] = {}
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    stats = json.loads(line)
                    break
                except ValueError:
                    pass

        tmp_wav.replace(target_wav)

    return RenderResult(
        valid=True,
        wav_path=target_wav,
        cpm=cpm,
        duration_sec=float(stats.get("duration_sec", seconds)),
        sample_rate=int(stats.get("sample_rate", 48000)),
        rms_dbfs=stats.get("rms_dbfs"),
        peak_dbfs=stats.get("peak_dbfs"),
        clip_ratio=stats.get("clip_ratio"),
        silence_ratio=stats.get("silence_ratio"),
        render_ms=round((time.monotonic() - t0) * 1000.0, 2),
        verification=v_res,
    )


def render_batch_parallel(
    items: list[tuple[str, str, Path, float]],
    asset_cache_dir: Path,
    *,
    max_workers: int = 4,
    timeout_sec: float = 120.0,
) -> dict[str, RenderResult]:
    """Render multiple (sample_id, code, target_wav, seconds) tuples in parallel."""
    results: dict[str, RenderResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        future_map = {
            pool.submit(
                render_strudel_wav,
                code,
                out_wav,
                asset_cache_dir,
                seconds=sec,
                timeout_sec=timeout_sec,
            ): sid
            for sid, code, out_wav, sec in items
        }
        for fut in as_completed(future_map):
            sid = future_map[fut]
            try:
                results[sid] = fut.result()
            except Exception as exc:
                results[sid] = RenderResult(valid=False, error=str(exc))
    return results
