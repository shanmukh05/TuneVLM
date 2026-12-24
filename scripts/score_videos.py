#!/usr/bin/env python3
"""Score silent videos with TuneVLM (Modal vLLM) -> Strudel JS, MP3 audio, scored MP4, and metadata JSON.

Usage examples:
  # Score all videos in datasets/v2/trials/videos using GRPO Step 200 (default):
  .venv/bin/python scripts/score_videos.py

  # Score with a different checkpoint alias (grpo_200, grpo_100, sft2, sft1, base, hf) or custom path:
  .venv/bin/python scripts/score_videos.py --model sft2 --results-dir datasets/v2/trials/results_sft2

  # Add optional musical direction or overwrite existing outputs:
  .venv/bin/python scripts/score_videos.py --prompt "Dark cinematic synthwave tension." --overwrite
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tunevlm.data.common.media_utils import extract_video_frames_1fps
from tunevlm.data.video_to_strudel.smart_clip import detect_video_scene_boundaries
from tunevlm.modal_apps.train_jobs import app as modal_app
from tunevlm.modal_apps.train_jobs import run_vllm_video_infer_remote
from tunevlm.strudel.renderer import render_strudel_wav

REPO_ROOT = Path(__file__).resolve().parent.parent

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}

MODEL_PRESETS: dict[str, tuple[str, str | None]] = {
    "grpo_200": ("tunevlm_gemma4_12b_stage3_grpo/merged_model", None),
    "grpo": ("tunevlm_gemma4_12b_stage3_grpo/merged_model", None),
    "grpo_100": (
        "tunevlm_gemma4_12b_stage2_multimodal/merged_model",
        "tunevlm_gemma4_12b_stage3_grpo/checkpoint-100",
    ),
    "sft2": ("tunevlm_gemma4_12b_stage2_multimodal/merged_model", None),
    "sft1": ("google/gemma-4-12B-it", "tunevlm_gemma4_12b_stage1_sft/final_adapter"),
    "base": ("google/gemma-4-12B-it", None),
    "hf": ("tensorfiend/tunevlm-gemma4-12b", None),
}


def resolve_checkpoint(model_arg: str, adapter_arg: str | None) -> tuple[str, str | None]:
    if model_arg in MODEL_PRESETS:
        preset_model, preset_adapter = MODEL_PRESETS[model_arg]
        return preset_model, (adapter_arg or preset_adapter)
    return model_arg, (adapter_arg or None)


def probe_video(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)
    v_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    duration = float(info.get("format", {}).get("duration") or v_stream.get("duration") or 0.0)
    fps_raw = str(v_stream.get("r_frame_rate") or "0/1")
    try:
        num, den = fps_raw.split("/")
        fps = round(float(num) / max(float(den), 1.0), 3)
    except Exception:
        fps = 0.0
    return {
        "duration_sec": round(duration, 3),
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "fps": fps,
        "video_codec": v_stream.get("codec_name"),
        "had_original_audio": a_stream is not None,
        "original_audio_codec": a_stream.get("codec_name") if a_stream else None,
        "size_bytes": video_path.stat().st_size,
    }


def strip_audio_to_mp4(src_video: Path, silent_mp4: Path) -> None:
    silent_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Try lossless stream copy first for MP4/MOV/M4V; fall back to H.264 re-encode if needed
    cmd_copy = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src_video),
        "-an",
        "-c:v",
        "copy",
        "-movflags",
        "+faststart",
        str(silent_mp4),
    ]
    res = subprocess.run(cmd_copy, capture_output=True, text=True, check=False)
    if res.returncode == 0 and silent_mp4.is_file() and silent_mp4.stat().st_size > 0:
        return
    cmd_reencode = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src_video),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(silent_mp4),
    ]
    subprocess.run(cmd_reencode, capture_output=True, text=True, check=True)


def detect_cuts(silent_mp4: Path, duration_sec: float, threshold: float = 27.0) -> list[float]:
    try:
        boundaries, _ = detect_video_scene_boundaries(silent_mp4, threshold=threshold)
        return [round(float(t), 3) for t in boundaries if 0.5 < float(t) < max(0.6, duration_sec - 0.5)][:12]
    except Exception:
        pass
    # Pure-ffmpeg fallback (no PySceneDetect required locally)
    try:
        import re

        res = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "info",
                "-i",
                str(silent_mp4),
                "-vf",
                "select='gt(scene,0.35)',showinfo",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        raw_cuts = [
            round(float(m.group(1)), 3)
            for m in re.finditer(r"pts_time:([0-9]+(?:\.[0-9]+)?)", res.stderr or "")
        ]
        # Debounce rapid frame-to-frame motion triggers so only genuine shot transitions remain
        debounced: list[float] = []
        for t in raw_cuts:
            if not (0.4 < t < max(0.5, duration_sec - 0.4)):
                continue
            if not debounced or (t - debounced[-1]) >= 0.45:
                debounced.append(t)
        return debounced[:12]
    except Exception as exc:
        print(f"[video] Warning: scene cut detection failed on {silent_mp4.name}: {exc}", flush=True)
        return []


def prepare_frames_b64(
    silent_mp4: Path,
    *,
    duration_sec: float,
    max_frames: int = 32,
    max_side_px: int = 512,
    jpeg_quality: int = 85,
) -> tuple[list[str], float]:
    """Extract 1 FPS frames (or uniform sub-1-FPS if video > max_frames) as base64 JPEGs."""
    target_fps = 1.0 if duration_sec <= max_frames else max(0.2, max_frames / max(duration_sec, 1.0))
    with tempfile.TemporaryDirectory(prefix="tunevlm-frames-") as tmpdir:
        frame_files = extract_video_frames_1fps(
            silent_mp4,
            Path(tmpdir),
            start_sec=0.0,
            duration_sec=duration_sec,
            fps=target_fps,
            max_side_px=max_side_px,
            jpeg_quality=jpeg_quality,
        )
        if len(frame_files) > max_frames:
            step = (len(frame_files) - 1) / max(max_frames - 1, 1)
            frame_files = [frame_files[round(i * step)] for i in range(max_frames)]
        b64_list = [base64.b64encode(p.read_bytes()).decode("ascii") for p in frame_files]
    eff_fps = round(len(b64_list) / max(duration_sec, 1e-3), 4)
    return b64_list, eff_fps


def build_video_prompt(duration_sec: float, scene_cuts: list[float], extra_prompt: str = "") -> str:
    cuts_str = ", ".join(f"{t:.1f}s" for t in scene_cuts)
    prefix = f"{duration_sec:.1f}s clip, scene cuts at [{cuts_str}]."
    if extra_prompt.strip():
        return f"{prefix} {extra_prompt.strip()}"
    return f"{prefix} Score this video in Strudel."


def transcode_and_trim_mp3(
    wav_path: Path,
    mp3_path: Path,
    *,
    duration_sec: float,
    bitrate: str = "192k",
) -> None:
    fade_dur = min(0.25, max(0.05, duration_sec * 0.03))
    fade_start = max(0.0, duration_sec - fade_dur)
    af = f"afade=t=out:st={fade_start:.3f}:d={fade_dur:.3f}"
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-t",
        f"{duration_sec:.3f}",
        "-af",
        af,
        "-codec:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        str(mp3_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)


def mux_video_and_audio(silent_mp4: Path, audio_mp3: Path, scored_mp4: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(silent_mp4),
        "-i",
        str(audio_mp3),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(scored_mp4),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)


def render_best_candidate(
    candidates: list[dict[str, Any]],
    *,
    duration_sec: float,
    mp3_path: Path,
    asset_cache: Path,
    bitrate: str,
    timeout_sec: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Render candidates in order and keep the first valid & audio-healthy soundtrack."""
    best_cand = candidates[0]
    best_render_meta: dict[str, Any] = {"valid": False, "error": "No candidates"}
    render_sec = max(duration_sec + 0.5, 4.0)

    for cand in candidates:
        code = str(cand.get("strudel_code") or "").strip()
        if not code:
            continue
        with tempfile.TemporaryDirectory(prefix="tunevlm-trial-wav-") as tmpdir:
            tmp_wav = Path(tmpdir) / "render.wav"
            r_res = render_strudel_wav(
                code,
                tmp_wav,
                asset_cache,
                seconds=render_sec,
                timeout_sec=timeout_sec,
            )
            ver = r_res.verification
            meta = {
                "valid": bool(r_res.valid and tmp_wav.is_file()),
                "error": r_res.error,
                "duration_rendered_sec": r_res.duration_sec,
                "rms_dbfs": r_res.rms_dbfs,
                "peak_dbfs": r_res.peak_dbfs,
                "silence_ratio": r_res.silence_ratio,
                "verification": {
                    "valid": bool(ver.valid) if ver else False,
                    "stage": ver.stage if ver else None,
                    "error_code": ver.error_code if ver else None,
                    "error": ver.error if ver else None,
                    "cpm": ver.cpm if ver else None,
                    "bpm_4_4": round(ver.cpm * 4.0, 2) if (ver and ver.cpm) else None,
                    "cycles": ver.cycles if ver else None,
                    "sounds": list(ver.sounds) if ver else [],
                    "methods": list(ver.methods) if ver else [],
                    "onset_count": ver.onset_count if ver else None,
                    "has_form_modifiers": ver.has_form_modifiers if ver else None,
                },
            }
            if meta["valid"]:
                transcode_and_trim_mp3(tmp_wav, mp3_path, duration_sec=duration_sec, bitrate=bitrate)
                healthy = (
                    (r_res.rms_dbfs is not None and r_res.rms_dbfs >= -38.0)
                    and (r_res.silence_ratio is None or r_res.silence_ratio <= 0.35)
                )
                meta["audio_healthy"] = healthy
                best_cand = cand
                best_render_meta = meta
                if healthy:
                    return best_cand, best_render_meta
            else:
                if not best_render_meta.get("valid"):
                    best_cand = cand
                    best_render_meta = meta

    return best_cand, best_render_meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Strip audio from videos, run TuneVLM Modal inference, render MP3, mux new MP4, and save metadata JSON."
    )
    p.add_argument(
        "--videos-dir",
        type=Path,
        default=REPO_ROOT / "datasets/v2/trials/videos",
        help="Input directory containing videos (or path to a single video file).",
    )
    p.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "datasets/v2/trials/results",
        help="Output root directory; each video gets its own subfolder <results-dir>/<video_stem>/.",
    )
    p.add_argument(
        "--model",
        type=str,
        default="grpo_200",
        help=f"Checkpoint preset ({', '.join(MODEL_PRESETS)}) OR Modal checkpoint subdir / HuggingFace repo ID.",
    )
    p.add_argument(
        "--adapter",
        type=str,
        default="",
        help="Optional LoRA adapter subdir on Modal volume (overrides preset adapter if set).",
    )
    p.add_argument(
        "--prompt",
        type=str,
        default="",
        help="Optional guided musical brief (matches TuneVLM training format after duration + scene cuts).",
    )
    p.add_argument(
        "--cuts",
        type=str,
        default="",
        help="Optional comma-separated cut timestamps in seconds (e.g. '0.5,1.5,2.5,7.0') overriding auto-detection.",
    )
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument(
        "--candidates",
        type=int,
        default=2,
        help="Number of vLLM samples per video (picks first valid & audio-healthy render; 1 = strict single-shot).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-frames", type=int, default=32)
    p.add_argument("--bitrate", type=str, default="192k")
    p.add_argument("--render-timeout-sec", type=float, default=150.0)
    p.add_argument(
        "--asset-cache",
        type=Path,
        default=REPO_ROOT / ".cache/strudel-assets",
        help="Local Superdough sound asset cache directory.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run inference and overwrite existing results for videos already scored.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model_path, adapter_path = resolve_checkpoint(args.model, args.adapter or None)

    src = args.videos_dir.resolve()
    if src.is_file():
        videos = [src]
    elif src.is_dir():
        videos = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    else:
        raise FileNotFoundError(f"Input videos path not found: {src}")

    if not videos:
        print(f"No videos found in {src}.")
        return

    results_root = args.results_dir.resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    asset_cache = args.asset_cache.resolve()

    print(
        f"[score-videos] Found {len(videos)} video(s) | model={args.model} -> {model_path}"
        f"{f' + adapter={adapter_path}' if adapter_path else ''}",
        flush=True,
    )

    prepared: list[dict[str, Any]] = []
    for vid_path in videos:
        out_dir = results_root / vid_path.stem
        result_json = out_dir / "result.json"
        scored_mp4 = out_dir / "scored_video.mp4"
        if not args.overwrite and result_json.is_file() and scored_mp4.is_file():
            print(f"[skip] {vid_path.name} already scored in {out_dir} (pass --overwrite to re-run)", flush=True)
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[prep] {vid_path.name} -> stripping audio & extracting 1 FPS frames...", flush=True)
        v_info = probe_video(vid_path)
        silent_mp4 = out_dir / "silent_video.mp4"
        strip_audio_to_mp4(vid_path, silent_mp4)
        if args.cuts.strip():
            cuts = [round(float(x.strip()), 3) for x in args.cuts.split(",") if x.strip()]
        else:
            cuts = detect_cuts(silent_mp4, v_info["duration_sec"])
        frames_b64, eff_fps = prepare_frames_b64(
            silent_mp4,
            duration_sec=v_info["duration_sec"],
            max_frames=args.max_frames,
        )
        prompt = build_video_prompt(v_info["duration_sec"], cuts, args.prompt)
        print(
            f"       dur={v_info['duration_sec']}s | {v_info['width']}x{v_info['height']} | "
            f"cuts={cuts} | frames={len(frames_b64)} ({eff_fps} fps)",
            flush=True,
        )
        prepared.append(
            {
                "video_id": vid_path.stem,
                "source_video": str(vid_path),
                "out_dir": out_dir,
                "silent_mp4": silent_mp4,
                "video_info": v_info,
                "scene_cuts": cuts,
                "prompt": prompt,
                "frames_jpeg_b64": frames_b64,
                "fps": eff_fps,
            }
        )

    if not prepared:
        print("[score-videos] All videos already processed. Nothing to run.")
        return

    modal_payload = [
        {
            "video_id": it["video_id"],
            "duration_sec": it["video_info"]["duration_sec"],
            "scene_cuts": it["scene_cuts"],
            "prompt": it["prompt"],
            "frames_jpeg_b64": it["frames_jpeg_b64"],
            "fps": it["fps"],
        }
        for it in prepared
    ]

    print(
        f"[modal] Running TuneVLM vLLM inference on Modal A100-80GB for {len(modal_payload)} silent video(s)...",
        flush=True,
    )
    t_modal = time.perf_counter()
    with modal_app.run():
        infer_results = run_vllm_video_infer_remote.remote(
            items=modal_payload,
            model_path=model_path,
            adapter_path=adapter_path,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            num_candidates=args.candidates,
            seed=args.seed,
        )
    modal_wall_sec = round(time.perf_counter() - t_modal, 2)
    print(f"[modal] Inference finished in {modal_wall_sec}s.", flush=True)

    by_id = {r["video_id"]: r for r in infer_results}
    summary_rows: list[dict[str, Any]] = []

    for it in prepared:
        vid_id = it["video_id"]
        out_dir: Path = it["out_dir"]
        inf = by_id[vid_id]
        dur = float(it["video_info"]["duration_sec"])

        mp3_path = out_dir / "music.mp3"
        scored_mp4 = out_dir / "scored_video.mp4"
        strudel_js = out_dir / "strudel.js"
        result_json = out_dir / "result.json"

        print(f"[render] {vid_id} ({dur}s) -> rendering Strudel audio to MP3...", flush=True)
        t_ren = time.perf_counter()
        best_cand, render_meta = render_best_candidate(
            inf["candidates"],
            duration_sec=dur,
            mp3_path=mp3_path,
            asset_cache=asset_cache,
            bitrate=args.bitrate,
            timeout_sec=args.render_timeout_sec,
        )
        render_sec = round(time.perf_counter() - t_ren, 2)

        code = str(best_cand.get("strudel_code") or "")
        strudel_js.write_text(code + ("\n" if code and not code.endswith("\n") else ""), encoding="utf-8")

        muxed_ok = False
        if render_meta.get("valid") and mp3_path.is_file():
            mux_video_and_audio(it["silent_mp4"], mp3_path, scored_mp4)
            muxed_ok = scored_mp4.is_file() and scored_mp4.stat().st_size > 0
            print(
                f"[done] {vid_id}: valid=True | healthy={render_meta.get('audio_healthy')} | "
                f"bpm={render_meta.get('verification', {}).get('bpm_4_4')} | "
                f"rms={render_meta.get('rms_dbfs')} dBFS | render={render_sec}s -> {scored_mp4}",
                flush=True,
            )
        else:
            print(f"[warn] {vid_id}: Strudel render failed ({render_meta.get('error')})", flush=True)

        record = {
            "video_id": vid_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "model": {
                "preset_or_arg": args.model,
                "model_path": inf["model_path"],
                "adapter_path": inf["adapter_path"],
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "seed": args.seed,
                "num_candidates": len(inf["candidates"]),
                "selected_candidate_index": best_cand["candidate_index"],
            },
            "input_video": {
                "source_path": it["source_video"],
                **it["video_info"],
                "scene_cuts_sec": it["scene_cuts"],
                "frames_extracted": len(it["frames_jpeg_b64"]),
                "effective_fps": it["fps"],
            },
            "prompt": it["prompt"],
            "generation": {
                "prompt_tokens": inf["prompt_tokens"],
                "output_tokens": best_cand["output_tokens"],
                "finish_reason": best_cand["finish_reason"],
                "batch_generation_sec": inf["batch_generation_sec"],
                "modal_wall_sec": modal_wall_sec,
                "thinking": best_cand["thinking"],
                "strudel_code": code,
                "raw_output": best_cand["raw_output"],
                "all_candidates": [
                    {
                        "candidate_index": c["candidate_index"],
                        "output_tokens": c["output_tokens"],
                        "finish_reason": c["finish_reason"],
                        "thinking": c["thinking"],
                        "strudel_code": c["strudel_code"],
                    }
                    for c in inf["candidates"]
                ],
            },
            "audio_render": {
                "render_wall_sec": render_sec,
                "mp3_bitrate": args.bitrate,
                **render_meta,
            },
            "outputs": {
                "result_dir": str(out_dir),
                "result_json": str(result_json),
                "strudel_js": str(strudel_js),
                "silent_video_mp4": str(it["silent_mp4"]),
                "music_mp3": str(mp3_path) if mp3_path.is_file() else None,
                "scored_video_mp4": str(scored_mp4) if muxed_ok else None,
            },
        }
        result_json.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary_rows.append(
            {
                "video_id": vid_id,
                "valid": bool(render_meta.get("valid")),
                "audio_healthy": render_meta.get("audio_healthy"),
                "muxed": muxed_ok,
                "result_dir": str(out_dir),
            }
        )

    print("\n=== SUMMARY ===")
    print(json.dumps(summary_rows, indent=2))


if __name__ == "__main__":
    main()
