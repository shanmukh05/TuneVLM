"""High-throughput Modal vLLM multimodal serving for TuneVLM (Gemma 4 12B).

Production stack (empirically validated on 20 stratified Frozen Eval prompts):
  1. Strudel-calibrated W4A16 GPTQ (7.24 GB Marlin INT4; vision/audio/embeddings/lm_head BF16)
     + FP8 KV cache on L40S (~30 GiB free KV cache headroom).
  2. Lossless Arctic Suffix Speculative Decoding (`method="suffix"`, `num_speculative_tokens=5`):
     247.6 tok/s median single-stream, 400.3 tok/s on 4-turn edits, 696.9 tok/s @ 4x conc,
     95.0% Strudel AST compile, $2.34-$6.07 per 1,000 compositions.
  3. Automatic Prefix Caching (APC) + Chunked Prefill (`max_num_batched_tokens=4096`)
     + `@modal.concurrent(max_inputs=8)` for shared system prompt & multi-turn edit reuse.
  4. Modal GPU Memory Snapshots (`VLLM_ENABLE_V1_MULTIPROCESSING=0` + text/image warmup inside
     `@modal.enter(snap=True)`) + persistent `VLLM_CACHE_ROOT` & `FLASHINFER_WORKSPACE_BASE`.
  5. True incremental SSE token streaming (`POST /v1/compose/stream`) separating
     `<|channel>thought` and Strudel JS code deltas with TTFT & tok/s telemetry.

Deploy:
  modal deploy scripts/modal_inference.py
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import modal
import yaml
from pydantic import BaseModel, Field


class InferenceConfig(BaseModel):
    model: str = (
        "/vol/tunelm-v2-data/checkpoints/"
        "tunevlm_gemma4_12b_stage3_grpo_v21_r2/quant_w4a16_gptq"
    )
    revision: str = "main"
    hf_secret: str | None = "tunelm"
    hf_cache_volume: str = "tunelm-v2-hf-cache"
    data_volume: str | None = "tunelm-v2-data"
    gpu: str | list[str] = "L40S"
    quantization: str | None = None
    kv_cache_dtype: str = "fp8"
    gpu_memory_utilization: float = 0.88
    max_num_batched_tokens: int = Field(default=4096, ge=2496)
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    speculative_method: Literal["none", "suffix", "ngram"] = "suffix"
    num_speculative_tokens: int = Field(default=5, ge=1, le=10)
    enable_gpu_snapshot: bool = True
    snapshot_key: str = "w4a16-gptq-suffix-v1"
    max_model_len: int = Field(default=16384, ge=2048)
    max_new_tokens: int = Field(default=6144, ge=256)
    max_video_frames: int = Field(default=24, ge=1, le=32)
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=64, ge=-1)
    max_concurrent_inputs: int = Field(default=8, ge=1, le=32)
    scaledown_window: int = Field(default=120, ge=15)
    max_containers: int = Field(default=2, ge=1)
    system_prompt: str = ""


class HistoryTurn(BaseModel):
    prompt: str = Field(min_length=1, max_length=1200)
    code: str = Field(min_length=1, max_length=24000)


class ComposeRequest(BaseModel):
    modality: Literal["text", "image", "video"] = "text"
    prompt: str = Field(default="", max_length=2000)
    enable_thinking: bool = True
    image_jpeg_b64: str | None = None
    frames_jpeg_b64: list[str] | None = None
    video_duration_sec: float | None = None
    scene_cuts_sec: list[float] = Field(default_factory=list, max_length=12)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=6)


class StemsRequest(BaseModel):
    refresh: bool = False
    code: str = Field(min_length=1, max_length=64000)
    seconds: float = Field(default=28.0, ge=8.0, le=35.0)


SETTINGS_ENV = "TUNEVLM_INFERENCE_SETTINGS"


def _load_local_config() -> InferenceConfig:
    cfg_path = Path(os.getenv("TUNEVLM_INFERENCE_CONFIG", "configs/inference.yaml"))
    if cfg_path.is_file():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        return InferenceConfig.model_validate(raw)
    return InferenceConfig()


if modal.is_local():
    config = _load_local_config()
else:
    config = InferenceConfig.model_validate_json(os.environ[SETTINGS_ENV])

secrets = (
    [modal.Secret.from_name(config.hf_secret, required_keys=["HF_TOKEN"])]
    if config.hf_secret
    else []
)

app = modal.App("tunevlm-vllm-inference")
hf_cache = modal.Volume.from_name(config.hf_cache_volume, create_if_missing=True)
stems_dict = modal.Dict.from_name("tunevlm-web-stems", create_if_missing=True)
volumes: dict[str, modal.Volume] = {"/hf-cache": hf_cache}
if config.data_volume:
    data_vol = modal.Volume.from_name(config.data_volume, create_if_missing=False)
    volumes["/vol/tunelm-v2-data"] = data_vol

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.2-cudnn-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install("git", "ca-certificates", "libgl1", "libglib2.0-0")
    .uv_pip_install(
        "vllm>=0.35.0",
        "transformers>=5.25.1",
        "huggingface-hub>=2.4.0",
        "pillow",
        "numpy",
        "pydantic",
        "PyYAML",
        "fastapi>=0.115,<1",
    )
    .run_commands("pip install --no-cache-dir --no-deps arctic-inference || true")
    .env(
        {
            "HF_HUB_CACHE": "/hf-cache",
            "VLLM_CACHE_ROOT": "/hf-cache/vllm",
            "FLASHINFER_WORKSPACE_BASE": "/hf-cache/flashinfer",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "OMP_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("tunevlm")
)

web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("fastapi>=0.115,<1", "pydantic>=2.10,<3", "PyYAML>=6.0,<7")
)

stems_image = (
    modal.Image.from_registry("node:22-bookworm-slim", add_python="3.12")
    .apt_install("ffmpeg", "ca-certificates", "libasound2", "libpipewire-0.3-0")
    .uv_pip_install("pydantic>=2.10,<3", "PyYAML>=6.0,<7")
    .add_local_file("package.json", "/app/package.json", copy=True)
    .add_local_file("package-lock.json", "/app/package-lock.json", copy=True)
    .add_local_dir("verifier", "/app/verifier", copy=True)
    .run_commands("cd /app && npm ci --omit=dev")
)

_STEM_HASH_RE = re.compile(r"^[a-f0-9]{16,32}$")
_STEM_FILE_RE = re.compile(r"^(?:mix|stem_\d{1,2})\.(?:mp3|wav)$")


def _stems_cache_hash(code: str, seconds: float) -> str:
    key = f"v3::{seconds:.3f}::{code.strip()}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def _format_video_prompt(duration_sec: float | None, cuts: list[float], prompt: str) -> str:
    clean = prompt.strip()
    if duration_sec is not None:
        cuts_str = ", ".join(f"{t:.1f}s" for t in cuts)
        prefix = f"{duration_sec:.1f}s clip, scene cuts at [{cuts_str}]."
        return f"{prefix} {clean}" if clean else f"{prefix} Score this video in Strudel."
    return clean or "Score this video in Strudel."


def _build_vllm_request(req: ComposeRequest, processor: Any) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    messages: list[dict[str, Any]] = []
    if config.system_prompt.strip():
        messages.append({"role": "system", "content": config.system_prompt.strip()})

    mm_data: dict[str, Any] = {}
    media_parts: list[dict[str, Any]] = []

    if req.modality == "image" and req.image_jpeg_b64:
        with Image.open(io.BytesIO(base64.b64decode(req.image_jpeg_b64))) as im:
            mm_data["image"] = im.convert("RGB")
        media_parts.append({"type": "image"})
    elif req.modality == "video" and req.frames_jpeg_b64:
        frames_b64 = req.frames_jpeg_b64[: config.max_video_frames]
        pil_frames = []
        for b64 in frames_b64:
            with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
                pil_frames.append(im.convert("RGB"))
        frames_np = np.stack([np.asarray(fr, dtype=np.uint8) for fr in pil_frames], axis=0)
        dur = float(req.video_duration_sec or len(pil_frames))
        fps = len(pil_frames) / max(dur, 1e-3)
        mm_data["video"] = (
            frames_np,
            {
                "fps": fps,
                "total_num_frames": len(pil_frames),
                "frames_indices": list(range(len(pil_frames))),
                "duration": dur,
            },
        )
        media_parts.append({"type": "video"})

    # Attach prior turns for multi-turn revisions (reuses vLLM APC KV cache)
    attached_media = False
    for turn in req.history:
        if not attached_media and media_parts:
            messages.append(
                {
                    "role": "user",
                    "content": [*media_parts, {"type": "text", "text": turn.prompt.strip()}],
                }
            )
            attached_media = True
        else:
            messages.append({"role": "user", "content": turn.prompt.strip()})
        messages.append({"role": "assistant", "content": turn.code.strip()})

    user_text = (
        _format_video_prompt(req.video_duration_sec, req.scene_cuts_sec, req.prompt)
        if req.modality == "video" and not req.history
        else (req.prompt.strip() or "Write a Strudel composition that matches this visual.")
    )

    if not attached_media and media_parts:
        messages.append(
            {
                "role": "user",
                "content": [*media_parts, {"type": "text", "text": user_text}],
            }
        )
    else:
        messages.append({"role": "user", "content": user_text})

    prompt_str = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=req.enable_thinking,
    )
    out: dict[str, Any] = {"prompt": prompt_str}
    if mm_data:
        out["multi_modal_data"] = mm_data
    return out


def _strip_code_fence_prefix(raw_code: str) -> str:
    s = raw_code.lstrip("\n")
    for prefix in ("```javascript\n", "```js\n", "```strudel\n", "```\n"):
        if s.startswith(prefix):
            return s[len(prefix) :]
    return s


@app.cls(
    image=vllm_image,
    gpu=config.gpu,
    env={
        SETTINGS_ENV: config.model_dump_json(),
        "TUNEVLM_SNAPSHOT_KEY": config.snapshot_key,
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        # Single-process EngineCore required so Modal CUDA GPU memory snapshot freezes cleanly
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0" if config.enable_gpu_snapshot else "1",
    },
    volumes=volumes,
    secrets=secrets,
    enable_memory_snapshot=config.enable_gpu_snapshot,
    experimental_options={"enable_gpu_snapshot": config.enable_gpu_snapshot},
    max_containers=config.max_containers,
    scaledown_window=config.scaledown_window,
    startup_timeout=900,
    timeout=300,
)
@modal.concurrent(max_inputs=config.max_concurrent_inputs)
class TuneVLMComposer:
    @modal.enter(snap=True)
    async def load_engine(self):
        from PIL import Image
        from transformers import AutoProcessor
        from vllm import SamplingParams
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.engine.async_llm_engine import AsyncLLMEngine

        token = os.environ.get("HF_TOKEN")
        is_local_path = Path(config.model).is_dir()
        print(
            f"[tunevlm-serve] Loading processor + vLLM engine: {config.model} "
            f"(kv={config.kv_cache_dtype}, spec={config.speculative_method}, "
            f"snap={config.enable_gpu_snapshot})",
            flush=True,
        )
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(
            config.model,
            revision=None if is_local_path else config.revision,
            token=None if is_local_path else token,
            trust_remote_code=True,
        )

        engine_kwargs: dict[str, Any] = {
            "model": config.model,
            "dtype": "bfloat16",
            "kv_cache_dtype": config.kv_cache_dtype,
            "max_model_len": config.max_model_len,
            "max_num_batched_tokens": config.max_num_batched_tokens,
            "gpu_memory_utilization": config.gpu_memory_utilization,
            "enable_prefix_caching": config.enable_prefix_caching,
            "enable_chunked_prefill": config.enable_chunked_prefill,
            "trust_remote_code": True,
            "limit_mm_per_prompt": {"image": 1, "video": 1},
            "mm_processor_kwargs": {"do_sample_frames": False},
        }
        if not is_local_path:
            engine_kwargs["revision"] = config.revision
        if config.quantization:
            engine_kwargs["quantization"] = config.quantization

        if config.speculative_method == "suffix":
            engine_kwargs["speculative_config"] = {
                "method": "suffix",
                "num_speculative_tokens": config.num_speculative_tokens,
            }
        elif config.speculative_method == "ngram":
            engine_kwargs["speculative_config"] = {
                "method": "ngram",
                "num_speculative_tokens": config.num_speculative_tokens,
                "prompt_lookup_max": 4,
                "prompt_lookup_min": 2,
            }

        self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**engine_kwargs))

        # Warm up text + vision kernels BEFORE snapshot so Triton/FlashInfer JIT & APC
        # system-prompt prefix are baked into the GPU memory snapshot.
        warm_sp = SamplingParams(temperature=0.0, max_tokens=16, skip_special_tokens=False)
        warm_text = _build_vllm_request(
            ComposeRequest(modality="text", prompt="Warmup 118 BPM house groove."),
            self.processor,
        )
        async for _ in self.engine.generate(warm_text, warm_sp, f"warm-txt-{uuid.uuid4().hex}"):
            pass

        dummy_buf = io.BytesIO()
        Image.new("RGB", (512, 512), color=(48, 64, 96)).save(dummy_buf, format="JPEG", quality=80)
        warm_img = _build_vllm_request(
            ComposeRequest(
                modality="image",
                prompt="Score this image.",
                image_jpeg_b64=base64.b64encode(dummy_buf.getvalue()).decode("ascii"),
            ),
            self.processor,
        )
        async for _ in self.engine.generate(warm_img, warm_sp, f"warm-img-{uuid.uuid4().hex}"):
            pass

        hf_cache.commit()
        print(
            f"[tunevlm-serve] Ready & warmed in {time.perf_counter() - t0:.1f}s: {config.model}",
            flush=True,
        )

    @modal.method()
    async def compose(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Non-streaming generation (for async POST /jobs -> GET /jobs/{id} fallback)."""
        from vllm import SamplingParams
        from tunevlm.train.formatting import parse_gemma4_output

        req = ComposeRequest.model_validate(payload)
        vllm_req = _build_vllm_request(req, self.processor)
        temp = config.temperature if config.temperature > 0 else 0.0
        params = SamplingParams(
            n=1,
            temperature=temp,
            top_p=config.top_p if temp > 0 else 1.0,
            top_k=config.top_k if temp > 0 else -1,
            max_tokens=config.max_new_tokens,
            skip_special_tokens=False,
        )
        req_id = f"tunevlm-{uuid.uuid4().hex}"
        t0 = time.perf_counter()
        ttft_s: float | None = None
        final_out = None
        async for out in self.engine.generate(vllm_req, params, req_id):
            final_out = out
            if ttft_s is None and out.outputs and len(out.outputs[0].token_ids) > 0:
                ttft_s = time.perf_counter() - t0

        elapsed_s = time.perf_counter() - t0
        primary = {"thinking": "", "code": "", "output_tokens": 0}
        finish_reason = None
        if final_out is not None and final_out.outputs:
            cand = final_out.outputs[0]
            thinking, code = parse_gemma4_output(cand.text)
            finish_reason = getattr(cand, "finish_reason", None)
            primary = {
                "thinking": thinking,
                "code": code,
                "output_tokens": len(cand.token_ids),
            }
        ttft_val = ttft_s if ttft_s is not None else elapsed_s
        decode_tps = round(
            max(primary["output_tokens"] - 1, 1) / max(elapsed_s - ttft_val, 1e-4), 1
        )
        return {
            "model": config.model,
            "speculative": config.speculative_method,
            "thinking": primary["thinking"],
            "code": primary["code"],
            "finishReason": finish_reason,
            "ttftMs": round(ttft_val * 1000),
            "totalMs": round(elapsed_s * 1000),
            "decodeTokPerSec": decode_tps,
            "outputTokens": primary["output_tokens"],
        }

    @modal.method(is_generator=True)
    async def stream_compose(self, payload: dict[str, Any]):
        """True token-level SSE generator emitting stage, thought, code, and done events."""
        from vllm import SamplingParams
        from tunevlm.train.formatting import parse_gemma4_output

        req = ComposeRequest.model_validate(payload)
        yield {"type": "stage", "step": 0, "label": "Encoding multimodal input"}

        vllm_req = _build_vllm_request(req, self.processor)
        temp = config.temperature if config.temperature > 0 else 0.0
        params = SamplingParams(
            n=1,
            temperature=temp,
            top_p=config.top_p if temp > 0 else 1.0,
            top_k=config.top_k if temp > 0 else -1,
            max_tokens=config.max_new_tokens,
            skip_special_tokens=False,
        )

        req_id = f"tunevlm-{uuid.uuid4().hex}"
        t0 = time.perf_counter()
        ttft_s: float | None = None
        sent_thinking_len = 0
        sent_code_len = 0
        in_code_stage = False
        final_outputs: dict[int, Any] = {}

        yield {"type": "stage", "step": 1, "label": "Gemma 4 planning arrangement"}

        async for out in self.engine.generate(vllm_req, params, req_id):
            if not out.outputs:
                continue
            for cand in out.outputs:
                final_outputs[cand.index] = cand
            cand0 = final_outputs.get(0) or out.outputs[0]
            text = cand0.text
            if ttft_s is None and len(cand0.token_ids) > 0:
                ttft_s = time.perf_counter() - t0

            # Parse Gemma 4 <|channel>thought ... <channel|> boundary incrementally
            if "<channel|>" in text:
                thought_part, raw_code = text.split("<channel|>", 1)
                thought_clean = thought_part.replace("<|channel>thought", "").lstrip("\n")
                if len(thought_clean) > sent_thinking_len:
                    yield {"type": "thought", "delta": thought_clean[sent_thinking_len:]}
                    sent_thinking_len = len(thought_clean)
                if not in_code_stage:
                    in_code_stage = True
                    yield {"type": "stage", "step": 2, "label": "Generating Strudel voices"}

                # Stream Strudel JS code deltas incrementally
                code_clean = _strip_code_fence_prefix(raw_code).replace("<turn|>", "")
                if code_clean.endswith("```"):
                    code_clean = code_clean[:-3]
                if len(code_clean) > sent_code_len:
                    yield {"type": "code", "delta": code_clean[sent_code_len:]}
                    sent_code_len = len(code_clean)
            elif not req.enable_thinking:
                if not in_code_stage:
                    in_code_stage = True
                    yield {"type": "stage", "step": 2, "label": "Generating Strudel voices"}
                code_clean = _strip_code_fence_prefix(text).replace("<turn|>", "")
                if len(code_clean) > sent_code_len:
                    yield {"type": "code", "delta": code_clean[sent_code_len:]}
                    sent_code_len = len(code_clean)
            else:
                thought_clean = text.replace("<|channel>thought", "").lstrip("\n")
                if len(thought_clean) > sent_thinking_len:
                    yield {"type": "thought", "delta": thought_clean[sent_thinking_len:]}
                    sent_thinking_len = len(thought_clean)

        yield {"type": "stage", "step": 3, "label": "Finalizing Strudel stems"}

        elapsed_s = time.perf_counter() - t0
        candidates = []
        out_tokens = 0
        finish_reason = None
        for idx in sorted(final_outputs.keys()):
            cand = final_outputs[idx]
            if idx == 0:
                out_tokens = len(cand.token_ids)
                finish_reason = getattr(cand, "finish_reason", None)
            thinking, code = parse_gemma4_output(cand.text)
            candidates.append({"thinking": thinking, "code": code})

        primary = candidates[0] if candidates else {"thinking": "", "code": ""}
        ttft_val = ttft_s if ttft_s is not None else elapsed_s
        decode_tps = round(max(out_tokens - 1, 1) / max(elapsed_s - ttft_val, 1e-4), 1)
        yield {
            "type": "done",
            "thinking": primary["thinking"],
            "code": primary["code"],
            "finishReason": finish_reason,
            "ttftMs": round(ttft_val * 1000),
            "totalMs": round(elapsed_s * 1000),
            "decodeTokPerSec": decode_tps,
            "outputTokens": out_tokens,
            "speculative": config.speculative_method,
            "mock": False,
        }


@app.function(
    image=stems_image,
    cpu=8.0,
    memory=6144,
    env={
        SETTINGS_ENV: config.model_dump_json(),
        "STRUDEL_SAMPLE_RATE": "24000",
        "STEM_CONCURRENCY": "6",
    },
    volumes={"/hf-cache": hf_cache},
    scaledown_window=180,
    timeout=180,
)
@modal.concurrent(max_inputs=4)
def render_stems_cpu(code: str, seconds: float = 28.0, refresh: bool = False) -> dict[str, Any]:
    """Render full mix + isolated Superdough stems to compact 128kbps MP3s + PCM peaks."""
    clean_code = code.strip()
    clamped_sec = max(8.0, min(35.0, float(seconds)))
    code_hash = _stems_cache_hash(clean_code, clamped_sec)

    cached = None if refresh else stems_dict.get(f"manifest:{code_hash}")
    if isinstance(cached, dict) and cached.get("ok"):
        return {"hash": code_hash, "cache": "hit", **cached}

    asset_cache = Path("/hf-cache/strudel-assets")
    asset_cache.mkdir(parents=True, exist_ok=True)
    before_count = sum(1 for _ in asset_cache.iterdir()) if asset_cache.exists() else 0

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"stems-{code_hash}-"))
    try:
        proc = subprocess.run(
            ["node", "/app/verifier/render-stems.mjs", str(tmp_dir), str(asset_cache)],
            input=json.dumps({"code": clean_code, "seconds": clamped_sec}),
            text=True,
            capture_output=True,
            cwd="/app",
            timeout=155,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "Stem rendering failed").strip()
            raise RuntimeError(err_msg[-320:])

        manifest = None
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                manifest = json.loads(line)
                break
        if not isinstance(manifest, dict) or not manifest.get("ok"):
            raise RuntimeError("Missing stem manifest JSON from renderer.")

        wav_names: list[str] = []
        if manifest.get("mix", {}).get("file"):
            wav_names.append(manifest["mix"]["file"])
        for st in manifest.get("stems", []):
            if st.get("file"):
                wav_names.append(st["file"])

        def encode_mp3(wav_name: str) -> None:
            mp3_name = wav_name.rsplit(".", 1)[0] + ".mp3"
            wav_path = tmp_dir / wav_name
            mp3_path = tmp_dir / mp3_name
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(wav_path),
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "128k",
                    str(mp3_path),
                ],
                check=True,
                timeout=30,
            )
            stems_dict[f"file:{code_hash}:{mp3_name}"] = mp3_path.read_bytes()

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(encode_mp3, wav_names))

        if manifest.get("mix", {}).get("file"):
            manifest["mix"]["file"] = manifest["mix"]["file"].rsplit(".", 1)[0] + ".mp3"
        for st in manifest.get("stems", []):
            if st.get("file"):
                st["file"] = st["file"].rsplit(".", 1)[0] + ".mp3"

        stems_dict[f"manifest:{code_hash}"] = manifest
        return {"hash": code_hash, "cache": "miss", **manifest}
    finally:
        # Persist any newly fetched soundfonts even if a cold render timed out partway through
        after_count = sum(1 for _ in asset_cache.iterdir()) if asset_cache.exists() else 0
        if after_count > before_count:
            try:
                hf_cache.commit()
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.function(image=web_image, env={SETTINGS_ENV: config.model_dump_json()})
@modal.asgi_app(requires_proxy_auth=True)
def web():
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.responses import JSONResponse, Response, StreamingResponse

    service = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @service.get("/health")
    async def health():
        return {
            "status": "ok",
            "model": config.model,
            "gpu": config.gpu,
            "kv_cache_dtype": config.kv_cache_dtype,
            "speculative": config.speculative_method,
            "gpu_snapshot": config.enable_gpu_snapshot,
            "max_concurrent_inputs": config.max_concurrent_inputs,
            "stems_renderer": True,
        }

    @service.post("/v1/stems")
    async def render_stems(body: StemsRequest):
        code_hash = _stems_cache_hash(body.code, body.seconds)
        cached = None if body.refresh else await stems_dict.get.aio(f"manifest:{code_hash}")
        if isinstance(cached, dict) and cached.get("ok"):
            return JSONResponse(
                {"hash": code_hash, **cached},
                headers={"X-Strudel-Cache": "hit"},
            )
        try:
            result = await render_stems_cpu.remote.aio(body.code, body.seconds, body.refresh)
            cache_status = result.pop("cache", "miss")
            return JSONResponse(result, headers={"X-Strudel-Cache": cache_status})
        except Exception as exc:
            return JSONResponse(
                {"available": True, "error": str(exc)[:320]},
                status_code=422,
            )

    @service.get("/v1/stems/{code_hash}/{filename}")
    async def get_stem_audio(
        code_hash: str,
        filename: str,
        range_hdr: str | None = Header(default=None, alias="range"),
    ):
        if not _STEM_HASH_RE.match(code_hash) or not _STEM_FILE_RE.match(filename):
            raise HTTPException(400, "Invalid stem asset path.")
        data = await stems_dict.get.aio(f"file:{code_hash}:{filename}")
        if not isinstance(data, (bytes, bytearray)):
            raise HTTPException(404, "Stem audio not found.")

        total = len(data)
        media_type = "audio/mpeg" if filename.endswith(".mp3") else "audio/wav"
        if range_hdr:
            m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
            if m:
                start = int(m[1]) if m[1] else max(0, total - int(m[2] or 0))
                end = min(total - 1, int(m[2])) if m[1] and m[2] else total - 1
                if start > end:
                    return Response(status_code=416, headers={"Content-Range": f"bytes */{total}"})
                if 0 <= start <= end < total:
                    chunk = bytes(data[start : end + 1])
                    return Response(
                        content=chunk,
                        status_code=206,
                        media_type=media_type,
                        headers={
                            "Content-Range": f"bytes {start}-{end}/{total}",
                            "Accept-Ranges": "bytes",
                            "Content-Length": str(len(chunk)),
                            "Cache-Control": "private, max-age=3600",
                        },
                    )
        return Response(
            content=bytes(data),
            status_code=200,
            media_type=media_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(total),
                "Cache-Control": "private, max-age=3600",
            },
        )

    @service.post("/v1/compose/stream")
    async def compose_stream(body: ComposeRequest):
        composer = TuneVLMComposer()

        async def event_gen():
            try:
                async for event in composer.stream_compose.remote_gen.aio(body.model_dump()):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @service.post("/jobs", status_code=202)
    async def start_job(body: ComposeRequest):
        call = await TuneVLMComposer().compose.spawn.aio(body.model_dump())
        return {"job_id": call.object_id}

    @service.get("/jobs/{job_id}")
    async def poll_job(job_id: str):
        try:
            call = modal.FunctionCall.from_id(job_id)
            return await call.get.aio(timeout=0)
        except (
            modal.exception.NotFoundError,
            modal.exception.InvalidError,
            modal.exception.OutputExpiredError,
        ):
            raise HTTPException(404, "Composition job not found.") from None
        except modal.exception.FunctionTimeoutError:
            raise HTTPException(504, "Composition timed out.") from None
        except (TimeoutError, modal.exception.TimeoutError):
            return JSONResponse({"status": "pending"}, status_code=202)

    return service
