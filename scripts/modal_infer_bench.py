"""Modal Inference Optimization & Benchmarking Suite for TuneVLM (Gemma 4 12B).

Builds calibrated language-only quantized checkpoints (`FP8_DYNAMIC`, `W4A16 GPTQ`) via
`llm-compressor` (keeping vision/audio/embeddings/lm_head in BF16) and runs apples-to-apples
latency, TTFT, throughput, VRAM, cost-per-1k-tracks, and real Strudel AST+Superdough quality
benchmarks across:
  - Engines: vLLM V1 (APC + chunked prefill + CUDA graphs) vs. SGLang (RadixAttention + FlashInfer)
  - Precision: BF16 vs. Pre-quantized FP8 (W8A8) vs. Pre-quantized W4A16 (Marlin) + FP8 KV Cache
  - Speculative decoding: None vs. Suffix Decoding vs. N-gram Prompt Lookup (lossless!)
  - GPUs: L4 (24GB, $0.80/hr) vs. L40S (48GB, $1.95/hr) vs. H100 (80GB, $3.95/hr)

Usage:
  # 1. Quantize finalized GRPO checkpoint -> FP8_DYNAMIC + W4A16 GPTQ on Modal Volume
  modal run --detach scripts/modal_infer_bench.py::quantize

  # 2. Run a vLLM benchmark config (e.g. L40S FP8 + Suffix spec decode)
  modal run scripts/modal_infer_bench.py::bench_vllm --gpu L40S --variant fp8_dynamic --kv-dtype fp8 --spec suffix

  # 3. Run SGLang benchmark on L40S
  modal run scripts/modal_infer_bench.py::bench_sglang --gpu L40S --variant bf16
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import shutil
import statistics
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import modal

app = modal.App("tunevlm-infer-bench")

data_vol = modal.Volume.from_name("tunelm-v2-data", create_if_missing=True)
hf_vol = modal.Volume.from_name("tunelm-v2-hf-cache", create_if_missing=True)
strudel_vol = modal.Volume.from_name("tunelm-v2-strudel-assets", create_if_missing=True)

VOLUMES = {
    "/vol/tunelm-v2-data": data_vol,
    "/hf-cache": hf_vol,
    "/strudel-assets": strudel_vol,
}
SECRETS = [modal.Secret.from_name("tunelm", required_keys=["HF_TOKEN"])]

BASE_CKPT = "/vol/tunelm-v2-data/checkpoints/tunevlm_gemma4_12b_stage3_grpo_v21_r2/merged_model"
QUANT_ROOT = "/vol/tunelm-v2-data/checkpoints/tunevlm_gemma4_12b_stage3_grpo_v21_r2"
BENCH_OUT_DIR = "/vol/tunelm-v2-data/eval_results/infer_bench"

GPU_HOURLY_USD: dict[str, float] = {
    "L4": 0.80,
    "A10G": 1.10,
    "L40S": 1.95,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
    "H200": 4.54,
}

SYSTEM_PROMPT = (
    "You are TuneVLM, an expert Strudel live-coding composer and audio programmer. "
    "Given a text brief, edit request, image, or silent video clip (with optional scene-cut timestamps), "
    "first reason concretely in your thinking block: for an image or silent video, briefly name the actual "
    "visual subjects, setting, lighting, motion, and scene cuts you observe, then map those cues (or the text "
    "brief) to tempo (`setcpm`), key/harmony, verified built-in/GM Strudel instruments, multi-bar `arrange()` "
    "form, and cut pacing. Output a complete, idiomatic, directly executable Strudel JS script where every "
    "defined voice is played via `$:`. Never reference external audio files or claim to hear audio. Output ONLY "
    "valid Strudel JS in your final answer."
)

# Quantization image (llm-compressor + transformers>=5.27 + huggingface-hub>=2.4 for Gemma 4)
quant_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.2-cudnn-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git")
    .uv_pip_install(
        "torch>=2.5",
        "torchvision",
        "accelerate>=1.2",
        "datasets>=3.2",
        "safetensors>=0.4",
        "llmcompressor",
        "pillow>=10.4,<12",
        "numpy>=1.26,<3",
        "scipy",
        "soundfile",
        "sentencepiece",
    )
    .run_commands("pip install --no-cache-dir --upgrade 'transformers>=5.27.0' 'huggingface-hub>=2.4.0'")
    .env({"HF_HUB_CACHE": "/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
)

# vLLM + Arctic Inference (Suffix Decoding) + Node 22 Superdough verifier image
vllm_bench_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.2-cudnn-devel-ubuntu22.04", add_python="3.12")
    .apt_install(
        "git",
        "curl",
        "ca-certificates",
        "libgl1",
        "libglib2.0-0",
        "libpipewire-0.3-0",
        "libasound2",
    )
    .run_commands(
        "curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && apt-get install -y nodejs"
    )
    .uv_pip_install(
        "vllm>=0.35.0",
        "transformers>=5.25.1",
        "huggingface-hub>=2.4.0",
        "pillow",
        "numpy",
        "pydantic",
        "PyYAML",
    )
    .run_commands("pip install --no-cache-dir --no-deps arctic-inference || true")
    .add_local_file("package.json", "/app/package.json", copy=True)
    .add_local_file("package-lock.json", "/app/package-lock.json", copy=True)
    .add_local_file("verifier/patch-kabelsalat.mjs", "/app/verifier/patch-kabelsalat.mjs", copy=True)
    .run_commands("cd /app && npm ci --no-audit --no-fund")
    .env(
        {
            "HF_HUB_CACHE": "/hf-cache",
            "VLLM_CACHE_ROOT": "/hf-cache/vllm",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TUNEVLM_REPO_ROOT": "/app",
            "OMP_NUM_THREADS": "1",
        }
    )
    .add_local_dir("configs", "/app/configs")
    .add_local_dir("verifier", "/app/verifier")
    .add_local_python_source("tunevlm")
)

# SGLang + Node 22 verifier image
sglang_bench_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.2-cudnn-devel-ubuntu22.04", add_python="3.12")
    .apt_install(
        "git",
        "curl",
        "ca-certificates",
        "libgl1",
        "libglib2.0-0",
        "libpipewire-0.3-0",
        "libasound2",
        "libnuma1",
    )
    .run_commands(
        "curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && apt-get install -y nodejs"
    )
    .uv_pip_install(
        "sglang[all]",
        "pillow>=10.4,<12",
        "numpy>=1.26,<3",
        "pydantic>=2.10,<3",
        "PyYAML>=6.0,<7",
        "httpx>=0.27",
    )
    .run_commands("pip install --no-cache-dir --upgrade 'transformers>=5.27.0' 'huggingface-hub>=2.4.0'")
    .add_local_file("package.json", "/app/package.json", copy=True)
    .add_local_file("package-lock.json", "/app/package-lock.json", copy=True)
    .add_local_file("verifier/patch-kabelsalat.mjs", "/app/verifier/patch-kabelsalat.mjs", copy=True)
    .run_commands("cd /app && npm ci --no-audit --no-fund")
    .env(
        {
            "HF_HUB_CACHE": "/hf-cache",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TUNEVLM_REPO_ROOT": "/app",
            "SGLANG_FP8_IGNORED_LAYERS": "vision_tower,embed_vision,audio_tower,embed_audio",
        }
    )
    .add_local_dir("verifier", "/app/verifier")
    .add_local_python_source("tunevlm")
)


# ---------------------------------------------------------------------------
# 1. Quantization Job: FP8_DYNAMIC (W8A8) + W4A16 GPTQ (Strudel-calibrated)
# ---------------------------------------------------------------------------
@app.function(
    image=quant_image,
    gpu="A100-80GB",
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes=VOLUMES,
    secrets=SECRETS,
)
def run_quantize_remote(schemes: str = "fp8_dynamic,w4a16_gptq", num_calib: int = 128) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    data_vol.reload()
    src_dir = Path(BASE_CKPT)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing merged model on volume: {src_dir}")

    # Inspect actual module names so we never miss a Gemma 4 multimodal or embedding layer
    ignore_patterns = [
        "lm_head",
        "re:.*lm_head.*",
        "re:.*embed_tokens.*",
        "re:.*vision_tower.*",
        "re:.*embed_vision.*",
        "re:.*audio_tower.*",
        "re:.*embed_audio.*",
        "re:.*multi_modal_projector.*",
    ]

    processor = AutoProcessor.from_pretrained(str(src_dir), trust_remote_code=True)
    wanted = [s.strip() for s in schemes.split(",") if s.strip()]
    results: dict[str, Any] = {}

    def _copy_processor_assets(dst: Path) -> None:
        for fname in (
            "processor_config.json",
            "preprocessor_config.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "generation_config.json",
        ):
            src_f = src_dir / fname
            if src_f.is_file() and not (dst / fname).is_file():
                shutil.copy2(src_f, dst / fname)

    def _dir_size_gb(d: Path) -> float:
        return round(sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / (1024**3), 2)

    if "fp8_dynamic" in wanted:
        out_dir = Path(QUANT_ROOT) / "quant_fp8_dynamic"
        t0 = time.perf_counter()
        print(f"[quant] Loading BF16 model for FP8_DYNAMIC -> {out_dir}", flush=True)
        model = AutoModelForMultimodalLM.from_pretrained(
            str(src_dir),
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        # Log top-level module prefixes once
        top_mods = sorted({n.split(".")[0] + ("." + n.split(".")[1] if "." in n else "") for n, _ in model.named_modules() if n})
        print(f"[quant] Module prefixes: {top_mods[:25]}", flush=True)

        recipe = QuantizationModifier(
            targets="Linear",
            scheme="FP8_DYNAMIC",
            ignore=ignore_patterns,
        )
        oneshot(model=model, recipe=recipe)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_dir), save_compressed=True)
        processor.save_pretrained(str(out_dir))
        _copy_processor_assets(out_dir)
        del model
        torch.cuda.empty_cache()
        data_vol.commit()
        results["fp8_dynamic"] = {
            "path": str(out_dir),
            "size_gb": _dir_size_gb(out_dir),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        print(f"[quant] FP8_DYNAMIC done: {results['fp8_dynamic']}", flush=True)

    if "w4a16_gptq" in wanted:
        out_dir = Path(QUANT_ROOT) / "quant_w4a16_gptq"
        t0 = time.perf_counter()
        print(f"[quant] Building {num_calib}-sample Strudel calibration set...", flush=True)
        sft1_path = Path("/vol/tunelm-v2-data/packed/train_sft_stage1.jsonl")
        texts: list[str] = []
        with sft1_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(texts) >= num_calib:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
                for m in row.get("messages") or []:
                    entry: dict[str, Any] = {"role": m["role"], "content": str(m.get("content") or "")}
                    if m.get("thinking"):
                        entry["reasoning_content"] = str(m["thinking"])
                    msgs.append(entry)
                rendered = processor.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
                texts.append(rendered)
        calib_ds = Dataset.from_dict({"text": texts})

        print(f"[quant] Loading BF16 model for W4A16 GPTQ -> {out_dir}", flush=True)
        model = AutoModelForMultimodalLM.from_pretrained(
            str(src_dir),
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        recipe = GPTQModifier(
            targets="Linear",
            scheme="W4A16",
            ignore=ignore_patterns,
        )
        oneshot(
            model=model,
            dataset=calib_ds,
            tokenizer=processor.tokenizer,
            recipe=recipe,
            max_seq_length=2048,
            num_calibration_samples=len(texts),
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_dir), save_compressed=True)
        processor.save_pretrained(str(out_dir))
        _copy_processor_assets(out_dir)
        del model
        torch.cuda.empty_cache()
        data_vol.commit()
        results["w4a16_gptq"] = {
            "path": str(out_dir),
            "size_gb": _dir_size_gb(out_dir),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        print(f"[quant] W4A16 GPTQ done: {results['w4a16_gptq']}", flush=True)

    return results


# ---------------------------------------------------------------------------
# Shared Benchmark Dataset Loader + Real Strudel Quality Verifier
# ---------------------------------------------------------------------------
def _load_stratified_bench_rows(per_modality: int = 5) -> list[dict[str, Any]]:
    """Load deterministic stratified subset (N per modality) from packed/eval_frozen.jsonl."""
    eval_path = Path("/vol/tunelm-v2-data/packed/eval_frozen.jsonl")
    by_mod: dict[str, list[dict[str, Any]]] = {"text": [], "edit": [], "image": [], "video": []}
    with eval_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            m = row.get("modality")
            if m in by_mod and len(by_mod[m]) < per_modality:
                by_mod[m].append(row)
    return by_mod["text"] + by_mod["edit"] + by_mod["image"] + by_mod["video"]


def _verify_strudel_outputs(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Run real pure-Node AST + Superdough WAV health verification on generated scripts."""
    from concurrent.futures import ThreadPoolExecutor
    from tempfile import TemporaryDirectory
    from tunevlm.strudel.renderer import render_strudel_wav
    from tunevlm.strudel.verifier import StrudelVerifier

    asset_cache = Path("/strudel-assets")
    asset_cache.mkdir(parents=True, exist_ok=True)

    def _check_one(rec: dict[str, Any]) -> dict[str, Any]:
        code = str(rec.get("code") or "").strip()
        if not code:
            return {"compile_valid": False, "render_valid": False, "audio_healthy": False, "error": "empty"}
        ver = StrudelVerifier(timeout_sec=12.0)
        with TemporaryDirectory() as td:
            wav_p = Path(td) / "out.wav"
            r = render_strudel_wav(
                code,
                wav_p,
                asset_cache,
                seconds=16.0,
                verifier=ver,
                timeout_sec=60.0,
            )
            compile_ok = bool(r.verification and r.verification.valid)
            render_ok = bool(r.valid)
            healthy = bool(
                render_ok
                and (r.rms_dbfs is not None and r.rms_dbfs >= -38.0)
                and (r.peak_dbfs is not None and r.peak_dbfs <= -0.05)
                and (r.silence_ratio is not None and r.silence_ratio <= 0.30)
            )
            return {
                "compile_valid": compile_ok,
                "render_valid": render_ok,
                "audio_healthy": healthy,
                "error": r.error,
            }

    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = list(pool.map(_check_one, records))

    for rec, chk in zip(records, checks):
        rec.update(chk)

    n = max(len(records), 1)
    by_mod: dict[str, dict[str, Any]] = {}
    for mod in ("text", "edit", "image", "video"):
        sub = [r for r in records if r["modality"] == mod]
        if not sub:
            continue
        by_mod[mod] = {
            "n": len(sub),
            "compile_pct": round(100.0 * sum(r["compile_valid"] for r in sub) / len(sub), 1),
            "healthy_pct": round(100.0 * sum(r["audio_healthy"] for r in sub) / len(sub), 1),
            "median_ttft_ms": round(statistics.median(r["ttft_ms"] for r in sub), 1),
            "median_tok_s": round(statistics.median(r["decode_tok_s"] for r in sub), 1),
            "median_e2e_s": round(statistics.median(r["e2e_s"] for r in sub), 2),
        }

    return {
        "n": len(records),
        "compile_pct": round(100.0 * sum(r["compile_valid"] for r in records) / n, 1),
        "render_pct": round(100.0 * sum(r["render_valid"] for r in records) / n, 1),
        "healthy_pct": round(100.0 * sum(r["audio_healthy"] for r in records) / n, 1),
        "by_modality": by_mod,
    }


def _resolve_model_path(variant: str) -> tuple[str, str | None]:
    """Return (model_path, vllm_quantization_arg)."""
    if variant == "bf16":
        return BASE_CKPT, None
    if variant == "fp8_online":
        return BASE_CKPT, "fp8"
    if variant == "fp8_dynamic":
        return str(Path(QUANT_ROOT) / "quant_fp8_dynamic"), None
    if variant == "w4a16_gptq":
        return str(Path(QUANT_ROOT) / "quant_w4a16_gptq"), None
    raise ValueError(f"Unknown variant: {variant}")


# ---------------------------------------------------------------------------
# 2. vLLM V1 Benchmark (Precision + KV Cache + Speculative Decoding + APC)
# ---------------------------------------------------------------------------
@app.function(
    image=vllm_bench_image,
    gpu="L40S",
    cpu=8,
    memory=49152,
    timeout=3600,
    volumes=VOLUMES,
    secrets=SECRETS,
)
def run_vllm_bench_remote(
    *,
    gpu_label: str = "L40S",
    variant: str = "bf16",
    kv_dtype: str = "auto",
    spec_method: str = "none",
    num_spec_tokens: int = 5,
    per_modality: int = 5,
    max_tokens: int = 6144,
    concurrency_test: int = 4,
) -> dict[str, Any]:
    import torch
    from transformers import AutoProcessor
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine

    from tunevlm.eval.vllm_engine import _build_vllm_prompt_and_mm
    from tunevlm.train.formatting import parse_gemma4_output

    data_vol.reload()
    model_path, quant_arg = _resolve_model_path(variant)
    if not Path(model_path).is_dir():
        raise FileNotFoundError(f"Model path missing: {model_path}. Run quantize first.")

    rows = _load_stratified_bench_rows(per_modality=per_modality)
    data_root = Path("/vol/tunelm-v2-data")

    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    engine_kwargs: dict[str, Any] = {
        "model": model_path,
        "dtype": "bfloat16",
        "kv_cache_dtype": kv_dtype,
        "max_model_len": 16384,
        "gpu_memory_utilization": 0.88,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "trust_remote_code": True,
        "limit_mm_per_prompt": {"image": 1, "video": 1},
        "mm_processor_kwargs": {"do_sample_frames": False},
    }
    if quant_arg:
        engine_kwargs["quantization"] = quant_arg

    if spec_method == "suffix":
        engine_kwargs["speculative_config"] = {
            "method": "suffix",
            "num_speculative_tokens": num_spec_tokens,
        }
    elif spec_method == "ngram":
        engine_kwargs["speculative_config"] = {
            "method": "ngram",
            "num_speculative_tokens": num_spec_tokens,
            "prompt_lookup_max": 4,
            "prompt_lookup_min": 2,
        }

    print(
        f"[vllm-bench] Starting gpu={gpu_label} variant={variant} kv={kv_dtype} spec={spec_method}",
        flush=True,
    )
    engine_args = AsyncEngineArgs(**engine_kwargs)
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    load_sec = round(time.perf_counter() - t_load0, 2)
    print(f"[vllm-bench] Engine loaded in {load_sec}s", flush=True)

    # Pre-build vLLM multimodal inputs so timing measures pure inference (not disk JPEG read)
    prepared = []
    for row in rows:
        req = _build_vllm_prompt_and_mm(
            row,
            processor=processor,
            data_root=data_root,
            system_prompt=SYSTEM_PROMPT,
            max_video_frames=24,
            enable_thinking=True,
        )
        prepared.append((row, req))

    params = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=64,
        max_tokens=max_tokens,
        skip_special_tokens=False,
    )

    async def _run_one(req: dict[str, Any], sp: SamplingParams) -> dict[str, Any]:
        req_id = f"bench-{uuid.uuid4().hex}"
        t0 = time.perf_counter()
        ttft_s: float | None = None
        final_out = None
        async for out in engine.generate(req, sp, req_id):
            final_out = out
            if ttft_s is None and out.outputs and len(out.outputs[0].token_ids) > 0:
                ttft_s = time.perf_counter() - t0
        e2e_s = time.perf_counter() - t0
        if final_out is None or not final_out.outputs:
            return {"text": "", "out_tokens": 0, "ttft_ms": 0.0, "e2e_s": e2e_s, "decode_tok_s": 0.0}
        cand = final_out.outputs[0]
        n_tok = len(cand.token_ids)
        ttft_val = ttft_s if ttft_s is not None else e2e_s
        decode_s = max(e2e_s - ttft_val, 1e-4)
        decode_tps = max(n_tok - 1, 1) / decode_s
        return {
            "text": cand.text,
            "out_tokens": n_tok,
            "prompt_tokens": len(final_out.prompt_token_ids or []),
            "ttft_ms": round(ttft_val * 1000.0, 1),
            "e2e_s": round(e2e_s, 3),
            "decode_tok_s": round(decode_tps, 1),
        }

    async def _run_all() -> dict[str, Any]:
        # Warmup (2 short requests to populate CUDA graphs & system prompt prefix cache)
        warm_sp = SamplingParams(temperature=0.0, max_tokens=16, skip_special_tokens=False)
        await _run_one(prepared[0][1], warm_sp)

        # 1. Single-stream interactive benchmark across all 20 stratified prompts
        records: list[dict[str, Any]] = []
        for idx, (row, req) in enumerate(prepared):
            res = await _run_one(req, params)
            thinking, code = parse_gemma4_output(res["text"])
            rec = {
                "example_id": row["example_id"],
                "modality": row["modality"],
                "prompt_tokens": res["prompt_tokens"],
                "out_tokens": res["out_tokens"],
                "ttft_ms": res["ttft_ms"],
                "e2e_s": res["e2e_s"],
                "decode_tok_s": res["decode_tok_s"],
                "thinking_words": len(thinking.split()),
                "code": code,
            }
            records.append(rec)
            print(
                f"  [{idx+1}/{len(prepared)}] {row['modality']:5s} "
                f"ttft={rec['ttft_ms']:6.1f}ms  tok={rec['out_tokens']:4d}  "
                f"tps={rec['decode_tok_s']:5.1f}  e2e={rec['e2e_s']:5.2f}s",
                flush=True,
            )

        # 2. Prefix Cache Hit benchmark: replay an edit prompt immediately
        edit_pair = next((p for p in prepared if p[0]["modality"] == "edit"), prepared[0])
        cold_edit = await _run_one(
            edit_pair[1], SamplingParams(temperature=0.0, max_tokens=32, skip_special_tokens=False)
        )
        warm_edit = await _run_one(
            edit_pair[1], SamplingParams(temperature=0.0, max_tokens=32, skip_special_tokens=False)
        )

        # 3. Concurrent batch throughput (concurrency = 4)
        batch_reqs = [p[1] for p in prepared[:concurrency_test]]
        t_c0 = time.perf_counter()
        conc_outs = await asyncio.gather(*[_run_one(r, params) for r in batch_reqs])
        conc_wall = time.perf_counter() - t_c0
        conc_total_tok = sum(o["out_tokens"] for o in conc_outs)
        conc_agg_tps = round(conc_total_tok / max(conc_wall, 1e-3), 1)

        return {
            "records": records,
            "apc_ttft_ms": {"first": cold_edit["ttft_ms"], "cached": warm_edit["ttft_ms"]},
            "concurrent": {
                "concurrency": concurrency_test,
                "wall_s": round(conc_wall, 2),
                "total_tokens": conc_total_tok,
                "agg_tok_s": conc_agg_tps,
            },
        }

    bench = asyncio.run(_run_all())

    # Capture GPU memory via nvidia-smi (AsyncLLMEngine worker may live in child process)
    vram_gb = 0.0
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        used_mb, total_mb = [float(x.strip()) for x in smi.splitlines()[0].split(",")]
        vram_gb = round(used_mb / 1024.0, 2)
    except Exception:
        vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    records = bench["records"]

    out_dir = Path(BENCH_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"vllm_{gpu_label}_{variant}_kv-{kv_dtype}_spec-{spec_method}"
    (out_dir / f"{tag}_raw.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    data_vol.commit()

    quality = _verify_strudel_outputs(records)

    med_ttft = round(statistics.median(r["ttft_ms"] for r in records), 1)
    med_tps = round(statistics.median(r["decode_tok_s"] for r in records), 1)
    med_e2e = round(statistics.median(r["e2e_s"] for r in records), 2)
    mean_e2e = round(statistics.mean(r["e2e_s"] for r in records), 2)
    mean_tok = round(statistics.mean(r["out_tokens"] for r in records), 1)
    hourly = GPU_HOURLY_USD.get(gpu_label, 1.95)
    cost_1k_single = round(1000.0 * mean_e2e / 3600.0 * hourly, 2)
    cost_1k_conc4 = round(
        1000.0 * (mean_tok / max(bench["concurrent"]["agg_tok_s"], 1.0)) / 3600.0 * hourly, 2
    )

    summary = {
        "engine": "vllm",
        "gpu": gpu_label,
        "gpu_hourly_usd": hourly,
        "variant": variant,
        "kv_dtype": kv_dtype,
        "spec_method": spec_method,
        "load_sec": load_sec,
        "vram_used_gb": vram_gb,
        "median_ttft_ms": med_ttft,
        "median_decode_tok_s": med_tps,
        "median_e2e_s": med_e2e,
        "mean_e2e_s": mean_e2e,
        "mean_out_tokens": mean_tok,
        "cost_per_1k_single_usd": cost_1k_single,
        "cost_per_1k_conc4_usd": cost_1k_conc4,
        "apc_ttft_ms": bench["apc_ttft_ms"],
        "concurrent": bench["concurrent"],
        "quality": quality,
    }

    (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    data_vol.commit()
    hf_vol.commit()
    strudel_vol.commit()
    print(f"[vllm-bench] SUMMARY {tag}:\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 3. SGLang Benchmark (RadixAttention + FlashInfer + FP8 Ignored Vision Layers)
# ---------------------------------------------------------------------------
@app.function(
    image=sglang_bench_image,
    gpu="L40S",
    cpu=8,
    memory=49152,
    timeout=3600,
    volumes=VOLUMES,
    secrets=SECRETS,
)
def run_sglang_bench_remote(
    *,
    gpu_label: str = "L40S",
    variant: str = "bf16",
    kv_dtype: str = "auto",
    per_modality: int = 5,
    max_tokens: int = 6144,
    concurrency_test: int = 4,
) -> dict[str, Any]:
    import httpx
    from PIL import Image
    from tunevlm.train.formatting import _MEDIA_TAG_PREFIX_RE, _load_pil_frames, parse_gemma4_output, resolve_media_path

    data_vol.reload()
    model_path, quant_arg = _resolve_model_path(variant)
    if not Path(model_path).is_dir():
        raise FileNotFoundError(f"Model path missing: {model_path}")

    port = 30000
    cmd = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--context-length",
        "16384",
        "--mem-fraction-static",
        "0.85",
        "--json-model-override-args",
        '{"vision_config": {"model_patch_size": 48}}',
        "--trust-remote-code",
    ]
    if quant_arg == "fp8":
        cmd += ["--quantization", "fp8"]
    if kv_dtype == "fp8":
        cmd += ["--kv-cache-dtype", "fp8_e4m3"]

    env = os.environ.copy()
    env["SGLANG_FP8_IGNORED_LAYERS"] = "vision_tower,embed_vision,audio_tower,embed_audio"

    print(f"[sglang-bench] Launching: {' '.join(cmd)}", flush=True)
    t_load0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env)

    # Wait for server health
    base_url = f"http://127.0.0.1:{port}"
    ready = False
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(f"SGLang server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(2)
    if not ready:
        proc.terminate()
        raise TimeoutError("SGLang server failed to start within 600s")

    load_sec = round(time.perf_counter() - t_load0, 2)
    print(f"[sglang-bench] Ready in {load_sec}s", flush=True)

    rows = _load_stratified_bench_rows(per_modality=per_modality)
    data_root = Path("/vol/tunelm-v2-data")

    def _pil_to_data_url(im: Image.Image) -> str:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def _row_to_oai_messages(row: dict[str, Any]) -> list[dict[str, Any]]:
        raw_msgs = list(row.get("messages") or [])
        if raw_msgs and raw_msgs[-1].get("role") == "assistant":
            raw_msgs = raw_msgs[:-1]
        msgs: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        media_blocks: list[dict[str, Any]] = []

        raw_images = [p for p in (row.get("images") or []) if p]
        raw_frames = [p for p in (row.get("video_frames") or []) if p]
        if raw_images:
            for rel in raw_images:
                fp = resolve_media_path(rel, data_root=data_root)
                if fp:
                    with Image.open(fp) as im:
                        media_blocks.append({"type": "image_url", "image_url": {"url": _pil_to_data_url(im)}})
        elif raw_frames:
            fps_list = [p for p in (resolve_media_path(r, data_root=data_root) for r in raw_frames) if p]
            pil_frames = _load_pil_frames(fps_list, 16)
            for fr in pil_frames:
                media_blocks.append({"type": "image_url", "image_url": {"url": _pil_to_data_url(fr)}})

        attached = False
        for m in raw_msgs:
            role = m["role"]
            text = str(m.get("content") or "")
            if role == "user" and not attached and media_blocks:
                clean = _MEDIA_TAG_PREFIX_RE.sub("", text).strip()
                content = list(media_blocks)
                if clean:
                    content.append({"type": "text", "text": clean})
                msgs.append({"role": "user", "content": content})
                attached = True
            else:
                msgs.append({"role": role, "content": text})
        return msgs

    prepared = [(row, _row_to_oai_messages(row)) for row in rows]

    async def _stream_one(client: httpx.AsyncClient, msgs: list[dict[str, Any]], max_tok: int) -> dict[str, Any]:
        payload = {
            "model": model_path,
            "messages": msgs,
            "max_tokens": max_tok,
            "temperature": 0.6,
            "top_p": 0.95,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        t0 = time.perf_counter()
        ttft_s: float | None = None
        chunks: list[str] = []
        out_tokens = 0
        prompt_tokens = 0
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, timeout=300.0) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                evt = json.loads(data_str)
                if evt.get("usage"):
                    out_tokens = int(evt["usage"].get("completion_tokens", out_tokens))
                    prompt_tokens = int(evt["usage"].get("prompt_tokens", prompt_tokens))
                choices = evt.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("reasoning_content") or delta.get("content") or ""
                    if piece:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        chunks.append(piece)
        e2e_s = time.perf_counter() - t0
        full_text = "".join(chunks)
        if out_tokens == 0:
            out_tokens = max(len(full_text) // 4, 1)
        ttft_val = ttft_s if ttft_s is not None else e2e_s
        decode_tps = max(out_tokens - 1, 1) / max(e2e_s - ttft_val, 1e-4)
        return {
            "text": full_text,
            "prompt_tokens": prompt_tokens,
            "out_tokens": out_tokens,
            "ttft_ms": round(ttft_val * 1000.0, 1),
            "e2e_s": round(e2e_s, 3),
            "decode_tok_s": round(decode_tps, 1),
        }

    try:
        async def _run_all() -> dict[str, Any]:
            async with httpx.AsyncClient() as client:
                await _stream_one(client, prepared[0][1], 16)
                records = []
                for idx, (row, msgs) in enumerate(prepared):
                    res = await _stream_one(client, msgs, max_tokens)
                    thinking, code = parse_gemma4_output(res["text"])
                    rec = {
                        "example_id": row["example_id"],
                        "modality": row["modality"],
                        "prompt_tokens": res["prompt_tokens"],
                        "out_tokens": res["out_tokens"],
                        "ttft_ms": res["ttft_ms"],
                        "e2e_s": res["e2e_s"],
                        "decode_tok_s": res["decode_tok_s"],
                        "thinking_words": len(thinking.split()),
                        "code": code,
                    }
                    records.append(rec)
                    print(
                        f"  [{idx+1}/{len(prepared)}] {row['modality']:5s} "
                        f"ttft={rec['ttft_ms']:6.1f}ms  tok={rec['out_tokens']:4d}  "
                        f"tps={rec['decode_tok_s']:5.1f}  e2e={rec['e2e_s']:5.2f}s",
                        flush=True,
                    )
                edit_pair = next((p for p in prepared if p[0]["modality"] == "edit"), prepared[0])
                c1 = await _stream_one(client, edit_pair[1], 32)
                c2 = await _stream_one(client, edit_pair[1], 32)

                t_c0 = time.perf_counter()
                conc_outs = await asyncio.gather(
                    *[_stream_one(client, p[1], max_tokens) for p in prepared[:concurrency_test]]
                )
                conc_wall = time.perf_counter() - t_c0
                conc_tok = sum(o["out_tokens"] for o in conc_outs)
                return {
                    "records": records,
                    "radix_ttft_ms": {"first": c1["ttft_ms"], "cached": c2["ttft_ms"]},
                    "concurrent": {
                        "concurrency": concurrency_test,
                        "wall_s": round(conc_wall, 2),
                        "total_tokens": conc_tok,
                        "agg_tok_s": round(conc_tok / max(conc_wall, 1e-3), 1),
                    },
                }

        bench = asyncio.run(_run_all())
        vram_gb = 0.0
        try:
            smi = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            vram_gb = round(float(smi.splitlines()[0].split(",")[0].strip()) / 1024.0, 2)
        except Exception:
            pass
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()

    records = bench["records"]

    out_dir = Path(BENCH_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"vllm_{gpu_label}_{variant}_kv-{kv_dtype}_spec-{spec_method}"
    (out_dir / f"{tag}_raw.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    data_vol.commit()

    quality = _verify_strudel_outputs(records)
    med_ttft = round(statistics.median(r["ttft_ms"] for r in records), 1)
    med_tps = round(statistics.median(r["decode_tok_s"] for r in records), 1)
    med_e2e = round(statistics.median(r["e2e_s"] for r in records), 2)
    mean_e2e = round(statistics.mean(r["e2e_s"] for r in records), 2)
    mean_tok = round(statistics.mean(r["out_tokens"] for r in records), 1)
    hourly = GPU_HOURLY_USD.get(gpu_label, 1.95)

    summary = {
        "engine": "sglang",
        "gpu": gpu_label,
        "gpu_hourly_usd": hourly,
        "variant": variant,
        "kv_dtype": kv_dtype,
        "load_sec": load_sec,
        "vram_used_gb": vram_gb,
        "median_ttft_ms": med_ttft,
        "median_decode_tok_s": med_tps,
        "median_e2e_s": med_e2e,
        "mean_e2e_s": mean_e2e,
        "mean_out_tokens": mean_tok,
        "cost_per_1k_single_usd": round(1000.0 * mean_e2e / 3600.0 * hourly, 2),
        "cost_per_1k_conc4_usd": round(
            1000.0 * (mean_tok / max(bench["concurrent"]["agg_tok_s"], 1.0)) / 3600.0 * hourly, 2
        ),
        "radix_ttft_ms": bench["radix_ttft_ms"],
        "concurrent": bench["concurrent"],
        "quality": quality,
    }

    out_dir = Path(BENCH_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"sglang_{gpu_label}_{variant}_kv-{kv_dtype}"
    (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    data_vol.commit()
    hf_vol.commit()
    strudel_vol.commit()
    print(f"[sglang-bench] SUMMARY {tag}:\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 4. Full 200-Sample Frozen Benchmark Generation (W4A16 + Suffix, FP8 vs BF16 KV)
# ---------------------------------------------------------------------------
@app.function(
    image=vllm_bench_image,
    gpu="L40S",
    cpu=8,
    memory=49152,
    timeout=3600,
    volumes=VOLUMES,
    secrets=SECRETS,
)
def run_frozen200_gen_remote(
    *,
    run_name: str = "grpo_stage3_w4a16_fp8kv",
    variant: str = "w4a16_gptq",
    kv_dtype: str = "fp8",
    spec_method: str = "suffix",
    num_spec_tokens: int = 5,
    max_tokens: int = 16384,
) -> dict[str, Any]:
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from tunevlm.eval.vllm_engine import _build_vllm_prompt_and_mm
    from tunevlm.train.formatting import load_packed_jsonl, parse_gemma4_output

    data_vol.reload()
    model_path, quant_arg = _resolve_model_path(variant)
    if not Path(model_path).is_dir():
        raise FileNotFoundError(f"Missing model path: {model_path}")

    data_root = Path("/vol/tunelm-v2-data")
    rows = load_packed_jsonl(
        data_root / "packed" / "eval_frozen.jsonl",
        modalities=["text", "edit", "image", "video"],
    )
    out_dir = data_root / "eval_results" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cache_path = out_dir / "raw_generations.jsonl"

    cached_ids: set[str] = set()
    if raw_cache_path.is_file():
        for line in raw_cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("example_id"):
                    cached_ids.add(str(rec["example_id"]))

    pending = [r for r in rows if str(r["example_id"]) not in cached_ids]
    if not pending:
        return {"run_name": run_name, "total_rows": len(rows), "generated_new": 0}

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "dtype": "bfloat16",
        "kv_cache_dtype": kv_dtype,
        "max_model_len": 20480,
        "max_num_batched_tokens": 4096,
        "gpu_memory_utilization": 0.88,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "trust_remote_code": True,
        "limit_mm_per_prompt": {"image": 1, "video": 1},
        "mm_processor_kwargs": {"do_sample_frames": False},
    }
    if quant_arg:
        llm_kwargs["quantization"] = quant_arg
    if spec_method == "suffix":
        llm_kwargs["speculative_config"] = {
            "method": "suffix",
            "num_speculative_tokens": num_spec_tokens,
        }

    print(
        f"[frozen200] Loading {run_name} ({variant}, kv={kv_dtype}, spec={spec_method}) "
        f"for {len(pending)}/{len(rows)} rows...",
        flush=True,
    )
    t_load0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_s = round(time.perf_counter() - t_load0, 1)
    print(f"[frozen200] Engine loaded in {load_s}s", flush=True)

    sp = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=64,
        max_tokens=max_tokens,
        skip_special_tokens=False,
    )

    t0 = time.perf_counter()
    total_toks = 0
    done = len(cached_ids)
    chunk_size = 32
    with raw_cache_path.open("a", encoding="utf-8") as fh:
        for start in range(0, len(pending), chunk_size):
            chunk = pending[start : start + chunk_size]
            reqs = [
                _build_vllm_prompt_and_mm(
                    r,
                    processor=processor,
                    data_root=data_root,
                    system_prompt=SYSTEM_PROMPT,
                    max_video_frames=24,
                    enable_thinking=True,
                )
                for r in chunk
            ]
            tc = time.perf_counter()
            outs = llm.generate(reqs, sp)
            dt = max(time.perf_counter() - tc, 1e-3)
            ctoks = 0
            for r, out in zip(chunk, outs, strict=True):
                cand = out.outputs[0]
                nt = len(cand.token_ids)
                ctoks += nt
                thinking, code = parse_gemma4_output(cand.text)
                fh.write(
                    json.dumps(
                        {
                            "example_id": str(r["example_id"]),
                            "modality": str(r.get("modality", "")),
                            "raw_output": cand.text,
                            "thinking": thinking,
                            "strudel_code": code,
                            "new_tokens": nt,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            fh.flush()
            total_toks += ctoks
            done += len(chunk)
            data_vol.commit()
            print(
                f"[frozen200] {run_name} {done}/{len(rows)} | {len(chunk)} in {dt:.1f}s "
                f"| agg={ctoks / dt:.1f} tok/s",
                flush=True,
            )

    total_dt = max(time.perf_counter() - t0, 1e-3)
    hf_vol.commit()
    return {
        "run_name": run_name,
        "variant": variant,
        "kv_dtype": kv_dtype,
        "spec_method": spec_method,
        "total_rows": len(rows),
        "generated_new": len(pending),
        "load_sec": load_s,
        "gen_sec": round(total_dt, 1),
        "agg_tok_per_sec": round(total_toks / total_dt, 1),
        "raw_generations_path": str(raw_cache_path),
    }


@app.local_entrypoint()
def gen_frozen200(
    run_name: str = "grpo_stage3_w4a16_fp8kv",
    variant: str = "w4a16_gptq",
    kv_dtype: str = "fp8",
    spec: str = "suffix",
) -> None:
    res = run_frozen200_gen_remote.remote(
        run_name=run_name,
        variant=variant,
        kv_dtype=kv_dtype,
        spec_method=spec,
    )
    print(json.dumps(res, indent=2))


# ---------------------------------------------------------------------------
# Local Entrypoints
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def quantize(schemes: str = "fp8_dynamic,w4a16_gptq", num_calib: int = 128) -> None:
    res = run_quantize_remote.remote(schemes=schemes, num_calib=num_calib)
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def bench_vllm(
    gpu: str = "L40S",
    variant: str = "bf16",
    kv_dtype: str = "auto",
    spec: str = "none",
    num_spec_tokens: int = 5,
    per_modality: int = 5,
) -> None:
    fn = run_vllm_bench_remote.with_options(gpu=gpu)
    res = fn.remote(
        gpu_label=gpu,
        variant=variant,
        kv_dtype=kv_dtype,
        spec_method=spec,
        num_spec_tokens=num_spec_tokens,
        per_modality=per_modality,
    )
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def bench_sglang(
    gpu: str = "L40S",
    variant: str = "bf16",
    kv_dtype: str = "auto",
    per_modality: int = 5,
) -> None:
    fn = run_sglang_bench_remote.with_options(gpu=gpu)
    res = fn.remote(
        gpu_label=gpu,
        variant=variant,
        kv_dtype=kv_dtype,
        per_modality=per_modality,
    )
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def sweep_all(per_modality: int = 5) -> None:
    """Launch the full parallel Modal inference optimization sweep and print comparison table."""
    vllm_configs = [
        ("L40S", "bf16", "auto", "none"),
        ("L40S", "fp8_dynamic", "auto", "none"),
        ("L40S", "fp8_dynamic", "fp8", "none"),
        ("L40S", "fp8_dynamic", "fp8", "suffix"),
        ("L40S", "fp8_dynamic", "fp8", "ngram"),
        ("L40S", "w4a16_gptq", "auto", "none"),
        ("L4", "w4a16_gptq", "auto", "suffix"),
        ("H100", "fp8_dynamic", "fp8", "suffix"),
    ]
    sglang_configs = [
        ("L40S", "bf16", "auto"),
        ("L40S", "fp8_online", "auto"),
    ]

    handles = []
    for gpu, var, kv, spec in vllm_configs:
        fn = run_vllm_bench_remote.with_options(gpu=gpu)
        handles.append(
            (
                f"vllm/{gpu}/{var}/kv={kv}/spec={spec}",
                fn.spawn(
                    gpu_label=gpu,
                    variant=var,
                    kv_dtype=kv,
                    spec_method=spec,
                    per_modality=per_modality,
                ),
            )
        )
    for gpu, var, kv in sglang_configs:
        fn = run_sglang_bench_remote.with_options(gpu=gpu)
        handles.append(
            (
                f"sglang/{gpu}/{var}/kv={kv}",
                fn.spawn(gpu_label=gpu, variant=var, kv_dtype=kv, per_modality=per_modality),
            )
        )

    rows_out = []
    for name, h in handles:
        try:
            r = h.get()
            rows_out.append((name, r))
        except Exception as exc:
            print(f"[sweep] FAILED {name}: {exc}", flush=True)
            rows_out.append((name, {"error": str(exc)}))

    print("\n=== TUNE-VLM MODAL INFERENCE BENCHMARK COMPARISON ===")
    for name, r in rows_out:
        if "error" in r:
            print(f"  {name:44s} -> ERROR: {r['error'][:120]}")
        else:
            q = r["quality"]
            print(
                f"  {name:44s} | TTFT {r['median_ttft_ms']:6.1f}ms | "
                f"Decode {r['median_decode_tok_s']:5.1f} tok/s | E2E {r['median_e2e_s']:5.2f}s | "
                f"Conc4 {r['concurrent']['agg_tok_s']:6.1f} tok/s | VRAM {r['vram_used_gb']:4.1f}GB | "
                f"Compile {q['compile_pct']:5.1f}% | Healthy {q['healthy_pct']:5.1f}% | "
                f"$/1k: ${r['cost_per_1k_single_usd']:.2f} (1x) / ${r['cost_per_1k_conc4_usd']:.2f} (4x)"
            )
