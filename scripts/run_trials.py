#!/usr/bin/env python3
"""Unified multimodal trial runner for TuneVLM (Text, Image, and Silent Video).

Directory layout under `--trials-dir` (default: datasets/trials):
  prompts.txt          One text prompt per line (blank lines and '#' comments ignored)
  images/              Test images (.jpg/.png/.webp); optional <stem>.txt sidecar prompt
  videos/              Test videos (.mp4/.mov/.mkv/.webm); optional <stem>.txt sidecar prompt
  results/
    text/<item_id>/    result.json, strudel.js, music.mp3
    images/<stem>/     result.json, strudel.js, music.mp3
    videos/<stem>/     result.json, strudel.js, music.mp3, silent_video.mp4, scored_video.mp4

Examples:
  # Run everything (text + images + videos) in a single Modal A100 vLLM batch using GRPO Step 200:
  .venv/bin/python scripts/run_trials.py --modality all

  # Run only text prompts, only images, or only videos:
  .venv/bin/python scripts/run_trials.py --modality text
  .venv/bin/python scripts/run_trials.py --modality image
  .venv/bin/python scripts/run_trials.py --modality video

  # Filter to specific files/IDs or test a different checkpoint (grpo_200, grpo_100, sft2, sft1, base, hf):
  .venv/bin/python scripts/run_trials.py --modality image --only 01_cyberpunk,02_varanasi
  .venv/bin/python scripts/run_trials.py --modality text --model sft2 --results-dir datasets/trials/results_sft2
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from tunevlm.data.common.media_utils import extract_video_frames_1fps
from tunevlm.data.video_to_strudel.smart_clip import detect_video_scene_boundaries
from tunevlm.modal_apps.train_jobs import app as modal_app
from tunevlm.modal_apps.train_jobs import run_vllm_multimodal_infer_remote
from tunevlm.strudel.renderer import render_strudel_wav

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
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


def slugify(text: str, max_len: int = 42) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (s[:max_len].rstrip("_")) or "prompt"


def matches_filter(item_id: str, filters: list[str]) -> bool:
    if not filters:
        return True
    low = item_id.lower()
    return any(f in low for f in filters)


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
    subprocess.run(
        [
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
        ],
        capture_output=True,
        text=True,
        check=True,
    )


def detect_cuts(silent_mp4: Path, duration_sec: float, threshold: float = 27.0) -> list[float]:
    try:
        boundaries, _ = detect_video_scene_boundaries(silent_mp4, threshold=threshold)
        return [round(float(t), 3) for t in boundaries if 0.4 < float(t) < max(0.5, duration_sec - 0.4)][:12]
    except Exception:
        pass
    try:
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
        debounced: list[float] = []
        for t in raw_cuts:
            if not (0.4 < t < max(0.5, duration_sec - 0.4)):
                continue
            if not debounced or (t - debounced[-1]) >= 0.45:
                debounced.append(t)
        return debounced[:12]
    except Exception:
        return []


def encode_image_b64(img_path: Path, max_side_px: int = 1024, quality: int = 88) -> tuple[str, int, int]:
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        orig_w, orig_h = im.size
        im.thumbnail((max_side_px, max_side_px))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("ascii"), orig_w, orig_h


def prepare_frames_b64(
    silent_mp4: Path,
    *,
    duration_sec: float,
    max_frames: int = 32,
    max_side_px: int = 512,
    jpeg_quality: int = 85,
) -> tuple[list[str], float]:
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
    fade_dur = min(0.30, max(0.08, duration_sec * 0.02))
    fade_start = max(0.0, duration_sec - fade_dur)
    af = f"afade=t=out:st={fade_start:.3f}:d={fade_dur:.3f}"
    subprocess.run(
        [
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
        ],
        capture_output=True,
        text=True,
        check=True,
    )


def mux_video_and_audio(silent_mp4: Path, audio_mp3: Path, scored_mp4: Path) -> None:
    subprocess.run(
        [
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
        ],
        capture_output=True,
        text=True,
        check=True,
    )


def render_best_candidate(
    candidates: list[dict[str, Any]],
    *,
    duration_sec: float,
    mp3_path: Path,
    asset_cache: Path,
    bitrate: str,
    timeout_sec: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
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
            elif not best_render_meta.get("valid"):
                best_cand = cand
                best_render_meta = meta
    return best_cand, best_render_meta


def collect_text_items(
    prompts_file: Path,
    results_root: Path,
    *,
    duration_sec: float,
    filters: list[str],
    overwrite: bool,
) -> list[dict[str, Any]]:
    if not prompts_file.is_file():
        return []
    lines = [
        ln.strip()
        for ln in prompts_file.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    items: list[dict[str, Any]] = []
    for idx, prompt_text in enumerate(lines, 1):
        item_id = f"{idx:02d}_{slugify(prompt_text)}"
        if not matches_filter(item_id, filters):
            continue
        out_dir = results_root / "text" / item_id
        if not overwrite and (out_dir / "result.json").is_file() and (out_dir / "music.mp3").is_file():
            print(f"[skip] text/{item_id} already exists", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        items.append(
            {
                "item_id": f"text/{item_id}",
                "short_id": item_id,
                "modality": "text",
                "prompt": prompt_text,
                "duration_sec": duration_sec,
                "out_dir": out_dir,
                "input_meta": {"source_file": str(prompts_file), "prompt_index": idx},
            }
        )
    return items


def collect_image_items(
    images_dir: Path,
    results_root: Path,
    *,
    duration_sec: float,
    override_prompt: str,
    filters: list[str],
    overwrite: bool,
) -> list[dict[str, Any]]:
    if not images_dir.is_dir():
        return []
    imgs = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    items: list[dict[str, Any]] = []
    for img_path in imgs:
        stem = img_path.stem
        if not matches_filter(stem, filters):
            continue
        out_dir = results_root / "images" / stem
        if not overwrite and (out_dir / "result.json").is_file() and (out_dir / "music.mp3").is_file():
            print(f"[skip] images/{stem} already exists", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        sidecar = img_path.with_suffix(".txt")
        sidecar_text = sidecar.read_text(encoding="utf-8").strip() if sidecar.is_file() else ""
        prompt_text = override_prompt.strip() or sidecar_text or "Write a Strudel composition that matches this image."
        b64, w, h = encode_image_b64(img_path)
        items.append(
            {
                "item_id": f"image/{stem}",
                "short_id": stem,
                "modality": "image",
                "prompt": prompt_text,
                "image_path": img_path,
                "image_jpeg_b64": b64,
                "duration_sec": duration_sec,
                "out_dir": out_dir,
                "input_meta": {
                    "source_path": str(img_path),
                    "width": w,
                    "height": h,
                    "size_bytes": img_path.stat().st_size,
                    "sidecar_prompt": bool(sidecar_text),
                },
            }
        )
    return items


def collect_video_items(
    videos_dir: Path,
    results_root: Path,
    *,
    override_prompt: str,
    override_cuts: str,
    max_frames: int,
    filters: list[str],
    overwrite: bool,
) -> list[dict[str, Any]]:
    if not videos_dir.is_dir():
        return []
    vids = sorted(p for p in videos_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    items: list[dict[str, Any]] = []
    for vid_path in vids:
        stem = vid_path.stem
        if not matches_filter(stem, filters):
            continue
        out_dir = results_root / "videos" / stem
        if not overwrite and (out_dir / "result.json").is_file() and (out_dir / "scored_video.mp4").is_file():
            print(f"[skip] videos/{stem} already exists", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[prep] video/{stem} -> stripping audio, detecting cuts & extracting 1 FPS frames...", flush=True)
        v_info = probe_video(vid_path)
        silent_mp4 = out_dir / "silent_video.mp4"
        strip_audio_to_mp4(vid_path, silent_mp4)
        if override_cuts.strip():
            cuts = [round(float(x.strip()), 3) for x in override_cuts.split(",") if x.strip()]
        else:
            cuts = detect_cuts(silent_mp4, v_info["duration_sec"])
        frames_b64, eff_fps = prepare_frames_b64(
            silent_mp4,
            duration_sec=v_info["duration_sec"],
            max_frames=max_frames,
        )
        sidecar = vid_path.with_suffix(".txt")
        sidecar_text = sidecar.read_text(encoding="utf-8").strip() if sidecar.is_file() else ""
        prompt_text = build_video_prompt(v_info["duration_sec"], cuts, override_prompt or sidecar_text)
        print(
            f"       dur={v_info['duration_sec']}s | {v_info['width']}x{v_info['height']} | "
            f"cuts={cuts} | frames={len(frames_b64)} ({eff_fps} fps)",
            flush=True,
        )
        items.append(
            {
                "item_id": f"video/{stem}",
                "short_id": stem,
                "modality": "video",
                "prompt": prompt_text,
                "frames_jpeg_b64": frames_b64,
                "fps": eff_fps,
                "duration_sec": v_info["duration_sec"],
                "silent_mp4": silent_mp4,
                "out_dir": out_dir,
                "input_meta": {
                    "source_path": str(vid_path),
                    **v_info,
                    "scene_cuts_sec": cuts,
                    "frames_extracted": len(frames_b64),
                    "effective_fps": eff_fps,
                    "sidecar_prompt": bool(sidecar_text),
                },
            }
        )
    return items


def run_agy_trial_inference(
    items: list[dict[str, Any]],
    *,
    model: str,
    with_docs: bool = True,
    max_attempts: int = 2,
    max_video_frames: int = 8,
) -> list[dict[str, Any]]:
    """Run multimodal trial inference locally via Antigravity CLI (`agy`) instead of Modal vLLM."""
    from tunevlm.data.common.agy_client import resolve_agy_model, run_agy_prompt
    from tunevlm.eval.provider_eval import _parse_provider_text, build_provider_system_prompt
    from tunevlm.strudel.verifier import StrudelVerifier
    from tunevlm.train.config import load_train_config

    tcfg = load_train_config("eval_frozen")
    sys_prompt = build_provider_system_prompt(tcfg.get("system_prompt", ""), with_docs=with_docs)
    agy_model = resolve_agy_model(model)
    verifier = StrudelVerifier()
    results: list[dict[str, Any]] = []

    for it in items:
        t0 = time.perf_counter()
        tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        media_paths: list[Path] = []
        try:
            if it["modality"] == "image" and it.get("image_path"):
                media_paths = [Path(it["image_path"])]
            elif it["modality"] == "video" and it.get("frames_jpeg_b64"):
                frames = list(it["frames_jpeg_b64"])
                if len(frames) > max_video_frames:
                    step = (len(frames) - 1) / max(max_video_frames - 1, 1)
                    frames = [frames[round(i * step)] for i in range(max_video_frames)]
                tmp_dir = tempfile.TemporaryDirectory(prefix="tunevlm-agy-frames-")
                for idx, b64 in enumerate(frames):
                    fp = Path(tmp_dir.name) / f"frame_{idx:02d}.jpg"
                    fp.write_bytes(base64.b64decode(b64))
                    media_paths.append(fp)

            candidates: list[dict[str, Any]] = []
            prompt_tokens = 0
            cur_prompt = it["prompt"]
            cur_media = media_paths
            for att_idx in range(max(1, max_attempts)):
                raw_text, _, usage = run_agy_prompt(
                    model=agy_model,
                    system_prefix=sys_prompt,
                    media_paths=cur_media,
                    prompt_text=cur_prompt,
                )
                prompt_tokens += usage.prompt_tokens
                thinking, code = _parse_provider_text(raw_text)
                candidates.append(
                    {
                        "candidate_index": att_idx,
                        "output_tokens": usage.output_tokens,
                        "finish_reason": "stop",
                        "thinking": thinking,
                        "strudel_code": code,
                        "raw_output": raw_text,
                    }
                )
                if att_idx + 1 >= max_attempts:
                    break
                ver = verifier.verify(code)
                if ver.valid:
                    break
                cur_media = []
                cur_prompt = (
                    f"Original request:\n{it['prompt']}\n\n"
                    f"Your Strudel JS failed verification with error:\n{ver.error}\n\n"
                    f"Previous code:\n```js\n{code}\n```\n\n"
                    "Fix the script so it compiles cleanly with valid verified sounds and output "
                    "ONLY the complete fixed Strudel JS."
                )

            gen_sec = round(time.perf_counter() - t0, 2)
            results.append(
                {
                    "item_id": it["item_id"],
                    "model_path": f"agy:{agy_model}",
                    "adapter_path": None,
                    "prompt_tokens": prompt_tokens,
                    "batch_generation_sec": gen_sec,
                    "candidates": list(reversed(candidates)),
                }
            )
        finally:
            if tmp_dir is not None:
                tmp_dir.cleanup()
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run TuneVLM trials on Text, Image, and/or Silent Video inputs.")
    p.add_argument(
        "--modality",
        choices=["all", "text", "image", "video"],
        default="all",
        help="Which trial modality to run (all batches text+image+video in one Modal A100 pass).",
    )
    p.add_argument("--trials-dir", type=Path, default=REPO_ROOT / "datasets/trials")
    p.add_argument("--results-dir", type=Path, default=None, help="Defaults to <trials-dir>/results")
    p.add_argument(
        "--model",
        type=str,
        default="grpo_200",
        help=f"Checkpoint preset ({', '.join(MODEL_PRESETS)}) or Modal subdir / HF repo ID.",
    )
    p.add_argument("--adapter", type=str, default="")
    p.add_argument(
        "--provider",
        choices=["modal", "agy"],
        default="modal",
        help="Inference backend: 'modal' (TuneVLM vLLM on A100) or 'agy' (local Antigravity CLI).",
    )
    p.add_argument(
        "--no-docs",
        action="store_true",
        help="Omit Strudel reference docs from system prompt when using --provider agy.",
    )
    p.add_argument("--only", type=str, default="", help="Comma-separated substring filter(s) for item IDs/filenames.")
    p.add_argument("--prompt", type=str, default="", help="Optional prompt override for image/video items.")
    p.add_argument("--cuts", type=str, default="", help="Optional comma-separated cut timestamps (seconds) for video.")
    p.add_argument("--text-duration", type=float, default=28.0, help="Rendered MP3 length (sec) for text prompts.")
    p.add_argument("--image-duration", type=float, default=24.0, help="Rendered MP3 length (sec) for image prompts.")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument("--candidates", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-frames", type=int, default=32)
    p.add_argument("--bitrate", type=str, default="192k")
    p.add_argument("--render-timeout-sec", type=float, default=150.0)
    p.add_argument("--asset-cache", type=Path, default=REPO_ROOT / ".cache/strudel-assets")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    trials_dir = args.trials_dir.resolve()
    results_root = (args.results_dir or (trials_dir / "results")).resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    asset_cache = args.asset_cache.resolve()
    model_path, adapter_path = resolve_checkpoint(args.model, args.adapter or None)
    filters = [f.strip().lower() for f in args.only.split(",") if f.strip()]

    items: list[dict[str, Any]] = []
    if args.modality in ("all", "text"):
        items.extend(
            collect_text_items(
                trials_dir / "prompts.txt",
                results_root,
                duration_sec=args.text_duration,
                filters=filters,
                overwrite=args.overwrite,
            )
        )
    if args.modality in ("all", "image"):
        items.extend(
            collect_image_items(
                trials_dir / "images",
                results_root,
                duration_sec=args.image_duration,
                override_prompt=args.prompt,
                filters=filters,
                overwrite=args.overwrite,
            )
        )
    if args.modality in ("all", "video"):
        items.extend(
            collect_video_items(
                trials_dir / "videos",
                results_root,
                override_prompt=args.prompt,
                override_cuts=args.cuts,
                max_frames=args.max_frames,
                filters=filters,
                overwrite=args.overwrite,
            )
        )

    if not items:
        print("[run-trials] No pending items to process (pass --overwrite to re-run existing outputs).")
        return

    counts = {m: sum(1 for it in items if it["modality"] == m) for m in ("text", "image", "video")}
    print(
        f"[run-trials] Running {len(items)} item(s) {counts} | model={args.model} -> {model_path}"
        f"{f' + adapter={adapter_path}' if adapter_path else ''}",
        flush=True,
    )

    t_modal = time.perf_counter()
    if args.provider == "agy":
        agy_model = args.model if args.model not in MODEL_PRESETS else "gemini-4-hydrogen-medium"
        infer_results = run_agy_trial_inference(
            items,
            model=agy_model,
            with_docs=not args.no_docs,
            max_attempts=args.candidates,
        )
        modal_wall_sec = round(time.perf_counter() - t_modal, 2)
        print(f"[agy] Inference finished in {modal_wall_sec}s (model={agy_model}).", flush=True)
    else:
        modal_payload = []
        for it in items:
            entry: dict[str, Any] = {
                "item_id": it["item_id"],
                "modality": it["modality"],
                "prompt": it["prompt"],
                "duration_sec": it["duration_sec"],
            }
            if it["modality"] == "image":
                entry["image_jpeg_b64"] = it["image_jpeg_b64"]
            elif it["modality"] == "video":
                entry["frames_jpeg_b64"] = it["frames_jpeg_b64"]
                entry["fps"] = it["fps"]
            modal_payload.append(entry)

        with modal_app.run():
            infer_results = run_vllm_multimodal_infer_remote.remote(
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
        print(f"[modal] Batched inference finished in {modal_wall_sec}s.", flush=True)

    by_id = {r["item_id"]: r for r in infer_results}
    summary_rows: list[dict[str, Any]] = []

    for it in items:
        item_id = it["item_id"]
        mod = it["modality"]
        out_dir: Path = it["out_dir"]
        dur = float(it["duration_sec"])
        inf = by_id[item_id]

        mp3_path = out_dir / "music.mp3"
        strudel_js = out_dir / "strudel.js"
        result_json = out_dir / "result.json"
        scored_mp4 = out_dir / "scored_video.mp4" if mod == "video" else None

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
        if mod == "video" and scored_mp4 is not None and render_meta.get("valid") and mp3_path.is_file():
            mux_video_and_audio(it["silent_mp4"], mp3_path, scored_mp4)
            muxed_ok = scored_mp4.is_file() and scored_mp4.stat().st_size > 0

        status_tag = "done" if render_meta.get("valid") else "warn"
        print(
            f"[{status_tag}] {item_id}: valid={render_meta.get('valid')} | "
            f"healthy={render_meta.get('audio_healthy')} | "
            f"bpm={render_meta.get('verification', {}).get('bpm_4_4')} | "
            f"rms={render_meta.get('rms_dbfs')} dBFS | render={render_sec}s -> {out_dir}",
            flush=True,
        )

        outputs_map: dict[str, str | None] = {
            "result_dir": str(out_dir),
            "result_json": str(result_json),
            "strudel_js": str(strudel_js),
            "music_mp3": str(mp3_path) if mp3_path.is_file() else None,
        }
        if mod == "video":
            outputs_map["silent_video_mp4"] = str(it["silent_mp4"])
            outputs_map["scored_video_mp4"] = str(scored_mp4) if (muxed_ok and scored_mp4) else None

        record = {
            "item_id": item_id,
            "modality": mod,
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
            "input": it["input_meta"],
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
            "outputs": outputs_map,
        }
        result_json.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary_rows.append(
            {
                "item_id": item_id,
                "valid": bool(render_meta.get("valid")),
                "audio_healthy": render_meta.get("audio_healthy"),
                "bpm": render_meta.get("verification", {}).get("bpm_4_4"),
                "result_dir": str(out_dir),
            }
        )

    print("\n=== SUMMARY ===")
    print(json.dumps(summary_rows, indent=2))


if __name__ == "__main__":
    main()
