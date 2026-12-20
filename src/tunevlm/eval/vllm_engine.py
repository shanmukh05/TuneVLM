"""High-throughput vLLM offline batch inference engine for TuneVLM (Gemma 4 12B + LoRA).

Delivers 10-15x faster evaluation over HuggingFace `model.generate()` via PagedAttention,
continuous batching, and CUDA graphs, while preserving exact Gemma 4 chat-template formatting,
`<|channel>thought...<channel|>` parsing, image/video multimodal inputs, and LoRA adapter support.

Also serves as the foundation for production TuneVLM deployment (`vllm serve --reasoning-parser gemma4`).
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tunevlm.train.formatting import (
    _MEDIA_TAG_PREFIX_RE,
    _load_pil_frames,
    load_packed_jsonl,
    parse_gemma4_output,
    resolve_media_path,
)


def _build_vllm_prompt_and_mm(
    row: dict[str, Any],
    *,
    processor: Any,
    data_root: Path,
    system_prompt: str,
    max_video_frames: int,
    enable_thinking: bool,
    hf_dataset_repo: str | None = None,
) -> dict[str, Any]:
    """Convert a packed StudentExample row into a vLLM request dict (`prompt` + optional `multi_modal_data`)."""
    from PIL import Image

    raw_msgs = list(row.get("messages") or [])
    if raw_msgs and raw_msgs[-1].get("role") == "assistant":
        raw_msgs = raw_msgs[:-1]

    messages: list[dict[str, Any]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    mm_data: dict[str, Any] = {}
    placeholder_parts: list[dict[str, Any]] = []

    raw_images = [p for p in (row.get("images") or []) if p]
    raw_frames = [p for p in (row.get("video_frames") or []) if p]

    if raw_images:
        pil_images = []
        for img_rel in raw_images:
            resolved = resolve_media_path(img_rel, data_root=data_root, hf_dataset_repo=hf_dataset_repo)
            if resolved is None:
                raise FileNotFoundError(f"Missing image '{img_rel}' for {row.get('example_id')}")
            with Image.open(resolved) as im:
                pil_images.append(im.convert("RGB"))
            placeholder_parts.append({"type": "image"})
        mm_data["image"] = pil_images[0] if len(pil_images) == 1 else pil_images
    elif raw_frames:
        resolved_frames = [
            fp
            for fp in (
                resolve_media_path(f_rel, data_root=data_root, hf_dataset_repo=hf_dataset_repo)
                for f_rel in raw_frames
            )
            if fp is not None
        ]
        if not resolved_frames:
            raise FileNotFoundError(f"Missing video frames for {row.get('example_id')}")
        pil_frames = _load_pil_frames(resolved_frames, max_video_frames)
        # Pass pre-sampled 1 FPS frames as (uint8 ndarray, VideoMetadata) so Gemma 4 gets exact 1s timestamps
        frames_np = np.stack([np.asarray(fr, dtype=np.uint8) for fr in pil_frames], axis=0)
        v_meta = {
            "fps": 1.0,
            "total_num_frames": len(pil_frames),
            "frames_indices": list(range(len(pil_frames))),
            "duration": float(len(pil_frames)),
        }
        placeholder_parts.append({"type": "video"})
        mm_data["video"] = (frames_np, v_meta)

    attached = False
    for msg in raw_msgs:
        role = msg["role"]
        text = str(msg.get("content") or "")
        if role == "user" and not attached and placeholder_parts:
            clean_text = _MEDIA_TAG_PREFIX_RE.sub("", text).strip()
            content: list[dict[str, Any]] = list(placeholder_parts)
            if clean_text:
                content.append({"type": "text", "text": clean_text})
            messages.append({"role": "user", "content": content})
            attached = True
        elif role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": text}
            if msg.get("thinking"):
                entry["reasoning_content"] = str(msg["thinking"]).strip()
            messages.append(entry)
        else:
            messages.append({"role": role, "content": text})

    prompt_str = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    req: dict[str, Any] = {"prompt": prompt_str}
    if mm_data:
        req["multi_modal_data"] = mm_data
    return req


def _init_vllm_engine(
    *,
    model_id: str,
    adapter_path: str | None,
    has_images: bool,
    has_videos: bool,
    max_model_len: int = 20480,
    gpu_memory_utilization: float = 0.85,
) -> tuple[Any, Any | None]:
    """Initialize `vllm.LLM` for Gemma 4 12B with optional LoRA adapter support."""
    from vllm import LLM

    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "trust_remote_code": True,
    }
    mm_limits: dict[str, int] = {}
    if has_images:
        mm_limits["image"] = 1
    if has_videos:
        mm_limits["video"] = 1
        llm_kwargs["mm_processor_kwargs"] = {"do_sample_frames": False}
    if mm_limits:
        llm_kwargs["limit_mm_per_prompt"] = mm_limits

    lora_req = None
    if adapter_path:
        from vllm.lora.request import LoRARequest

        ap = Path(adapter_path)
        if not ap.is_dir():
            raise FileNotFoundError(f"LoRA adapter directory not found for vLLM: {ap}")
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 64
        lora_req = LoRARequest("tunevlm_adapter", 1, str(ap))

    llm = LLM(**llm_kwargs)
    return llm, lora_req


def generate_frozen_with_vllm(
    cfg: dict[str, Any],
    *,
    run_name: str,
    model_path: str | None = None,
    adapter_path: str | None = None,
    modalities: list[str] | None = None,
    limit: int | None = None,
    on_model_loaded: Callable[[], None] | None = None,
    on_progress_save: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run high-throughput vLLM continuous-batched generation on `packed/eval_frozen.jsonl`.

    Writes resumable `raw_generations.jsonl` to `results_dir/<run_name>/` in the exact schema
    consumed by `score_frozen_from_cache()`.
    """
    from transformers import AutoProcessor
    from vllm import SamplingParams

    data_root = Path(cfg["paths"]["data_root"])
    hf_repo = cfg["paths"].get("hf_dataset_repo")
    ecfg = cfg["eval"]
    vcfg = cfg.get("video", {})

    eval_jsonl = data_root / cfg["eval_file"]
    if not eval_jsonl.is_file():
        raise FileNotFoundError(f"Missing frozen eval split: {eval_jsonl}")

    mods = modalities or list(ecfg.get("modalities", ["text", "edit", "image", "video"]))
    rows = load_packed_jsonl(eval_jsonl, modalities=mods, limit=limit)
    out_dir = Path(cfg["paths"]["results_dir"]) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cache_path = out_dir / "raw_generations.jsonl"

    cached_by_id: dict[str, dict[str, Any]] = {}
    if raw_cache_path.is_file():
        for line in raw_cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("example_id"):
                cached_by_id[str(rec["example_id"])] = rec

    pending_rows = [r for r in rows if str(r["example_id"]) not in cached_by_id]
    mod_counts = dict(Counter(r.get("modality") for r in rows))
    if not pending_rows:
        print(f"[vllm-eval] All {len(rows)} rows already cached in {raw_cache_path}.", flush=True)
        return {
            "run_name": run_name,
            "engine": "vllm",
            "total_rows": len(rows),
            "generated_new": 0,
            "raw_generations_path": str(raw_cache_path),
        }

    model_id = model_path or cfg["model"]["base_model_id"]
    token = os.environ.get("HF_TOKEN")
    processor = AutoProcessor.from_pretrained(model_id, token=token)

    has_images = any(bool(r.get("images")) for r in pending_rows)
    has_videos = any(bool(r.get("video_frames")) for r in pending_rows)
    max_video_frames = int(vcfg.get("max_frames", 24))
    enable_thinking = bool(cfg["model"].get("enable_thinking", True))
    max_new_tokens = int(ecfg.get("max_new_tokens", 16384))
    temp = float(ecfg.get("temperature", 0.6))
    top_p = float(ecfg.get("top_p", 0.95))
    top_k = int(ecfg.get("top_k", 64))

    print(
        f"[vllm-eval] Initializing vLLM for {model_id}"
        f"{f' + LoRA({adapter_path})' if adapter_path else ''} "
        f"({len(pending_rows)} pending / {len(rows)} total, {mod_counts})...",
        flush=True,
    )
    llm, lora_req = _init_vllm_engine(
        model_id=model_id,
        adapter_path=adapter_path,
        has_images=has_images,
        has_videos=has_videos,
        max_model_len=max(20480, max_new_tokens + 4096),
    )
    if on_model_loaded is not None:
        on_model_loaded()

    sampling_params = SamplingParams(
        temperature=temp if (bool(ecfg.get("do_sample", True)) and temp > 0) else 0.0,
        top_p=top_p if temp > 0 else 1.0,
        top_k=top_k if temp > 0 else -1,
        max_tokens=max_new_tokens,
        skip_special_tokens=False,
    )

    # Chunk into groups of 64 (or 32 for videos) so peak host RAM stays modest and progress commits cleanly
    chunk_size = 32 if has_videos else 64
    t_start = time.perf_counter()
    total_new_toks = 0
    done = len(cached_by_id)

    with raw_cache_path.open("a", encoding="utf-8") as cache_fh:
        for start in range(0, len(pending_rows), chunk_size):
            chunk = pending_rows[start : start + chunk_size]
            reqs = [
                _build_vllm_prompt_and_mm(
                    r,
                    processor=processor,
                    data_root=data_root,
                    system_prompt=cfg.get("system_prompt", ""),
                    max_video_frames=max_video_frames,
                    enable_thinking=enable_thinking,
                    hf_dataset_repo=hf_repo,
                )
                for r in chunk
            ]
            t0 = time.perf_counter()
            outputs = llm.generate(reqs, sampling_params, lora_request=lora_req)
            dt = max(time.perf_counter() - t0, 1e-3)

            chunk_toks = 0
            for r, out in zip(chunk, outputs, strict=True):
                cand = out.outputs[0]
                raw_out = cand.text
                nt = len(cand.token_ids)
                chunk_toks += nt
                thinking, code = parse_gemma4_output(raw_out)
                rec = {
                    "example_id": str(r["example_id"]),
                    "modality": str(r.get("modality", "")),
                    "raw_output": raw_out,
                    "thinking": thinking,
                    "strudel_code": code,
                    "new_tokens": nt,
                }
                cache_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cache_fh.flush()
            total_new_toks += chunk_toks
            done += len(chunk)
            print(
                f"[vllm-eval] {done}/{len(rows)} | chunk={len(chunk)} in {dt:.1f}s "
                f"| avg_tok={chunk_toks / len(chunk):.0f} | agg={chunk_toks / dt:.1f} tok/s",
                flush=True,
            )
            if on_progress_save is not None:
                on_progress_save()

    total_dt = max(time.perf_counter() - t_start, 1e-3)
    return {
        "run_name": run_name,
        "engine": "vllm",
        "model_path": model_id,
        "adapter_path": adapter_path,
        "total_rows": len(rows),
        "generated_new": len(pending_rows),
        "elapsed_sec": round(total_dt, 1),
        "agg_tok_per_sec": round(total_new_toks / total_dt, 1),
        "raw_generations_path": str(raw_cache_path),
    }


def generate_musicprefs_with_vllm(
    cfg: dict[str, Any],
    *,
    run_name: str,
    prompts_csv: Path,
    raw_out_path: Path,
    model_path: str | None = None,
    adapter_path: str | None = None,
    limit: int | None = None,
    on_model_loaded: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Generate Strudel JS for all MusicPrefs text prompts in one continuous-batched vLLM call."""
    from transformers import AutoProcessor
    from vllm import SamplingParams

    from tunevlm.eval.musicprefs_eval import load_musicprefs_prompts

    prompts = load_musicprefs_prompts(prompts_csv, limit=limit)
    raw_out_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, Any]] = {}
    if raw_out_path.is_file():
        for line in raw_out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("prompt_id"):
                cached[str(rec["prompt_id"])] = rec

    pending = [(pid, txt) for pid, txt in prompts if pid not in cached]
    if not pending:
        return {"run_name": run_name, "engine": "vllm", "total_prompts": len(prompts), "generated_new": 0}

    model_id = model_path or cfg["model"]["base_model_id"]
    token = os.environ.get("HF_TOKEN")
    processor = AutoProcessor.from_pretrained(model_id, token=token)
    ecfg = cfg.get("eval", {})
    enable_thinking = bool(cfg["model"].get("enable_thinking", True))
    system_prompt = str(cfg.get("system_prompt") or "")

    max_new_tokens = int(ecfg.get("max_new_tokens", 16384))
    llm, lora_req = _init_vllm_engine(
        model_id=model_id,
        adapter_path=adapter_path,
        has_images=False,
        has_videos=False,
        max_model_len=max(20480, max_new_tokens + 4096),
    )
    if on_model_loaded is not None:
        on_model_loaded()

    temp = float(ecfg.get("temperature", 0.6))
    sampling_params = SamplingParams(
        temperature=temp if temp > 0 else 0.0,
        top_p=float(ecfg.get("top_p", 0.95)) if temp > 0 else 1.0,
        top_k=int(ecfg.get("top_k", 64)) if temp > 0 else -1,
        max_tokens=max_new_tokens,
        skip_special_tokens=False,
    )

    reqs = []
    for _, ptxt in pending:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": ptxt},
        ]
        prompt_str = processor.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        reqs.append({"prompt": prompt_str})

    t0 = time.perf_counter()
    outputs = llm.generate(reqs, sampling_params, lora_request=lora_req)
    dt = max(time.perf_counter() - t0, 1e-3)
    tot_toks = 0
    with raw_out_path.open("a", encoding="utf-8") as fh:
        for (pid, ptxt), out in zip(pending, outputs, strict=True):
            cand = out.outputs[0]
            tot_toks += len(cand.token_ids)
            thinking, code = parse_gemma4_output(cand.text)
            rec = {
                "prompt_id": pid,
                "prompt": ptxt,
                "raw_output": cand.text,
                "thinking": thinking,
                "strudel_code": code,
                "new_tokens": len(cand.token_ids),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[vllm-musicprefs] Generated {len(pending)} prompts in {dt:.1f}s "
        f"(avg_tok={tot_toks / len(pending):.0f}, agg={tot_toks / dt:.1f} tok/s)",
        flush=True,
    )
    return {
        "run_name": run_name,
        "engine": "vllm",
        "total_prompts": len(prompts),
        "generated_new": len(pending),
        "elapsed_sec": round(dt, 1),
        "agg_tok_per_sec": round(tot_toks / dt, 1),
        "raw_out_path": str(raw_out_path),
    }
