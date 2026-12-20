"""V1-compatible 120-prompt MusicPrefs audio benchmark generator & leaderboard scorer.

Computes the exact TuneLM V1 protocol metrics:
  - CLAP (↑):     LAION-CLAP `630k-audioset-best.pt` text-audio cosine similarity (48kHz mono PCM16 prefix)
  - FAD (↓):      FADtk VGGish Fréchet Audio Distance against FMA-Pop (`fadtk/stats/fma_pop.npz`)
  - FAD-CLAP (↓): FADtk LAION-CLAP audio Fréchet Distance against FMA-Pop
  - MAD (↓):      `-log(MAUVE)` over MERT-v1-330M (rev `5240c270...`, layer 24, max-pool) vs `fma-pop/mad-{10,20}s.npz`
Plus TuneVLM perceptual quality metrics:
  - Audiobox CE (↑) & PQ (↑): Meta Audiobox Aesthetics Content Enjoyment & Production Quality

Supports generating Strudel -> WAV from either:
  1. TuneVLM / Gemma 4 12B checkpoints (base, SFT, or GRPO) locally or on Modal GPU
  2. Frontier / provider APIs (`gemini`, `openai`, `anthropic`, `openrouter`) with optional `--with-docs`
and comparing directly against all 11 archived TuneLM V1 & diffusion/AR baseline systems.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

from tunevlm.strudel.renderer import render_strudel_wav
from tunevlm.train.formatting import parse_gemma4_output
from tunevlm.train.tracking import log_eval_summary_to_wandb, push_eval_results_to_hf

REPO_ROOT = (
    Path(os.environ.get("TUNEVLM_REPO_ROOT") or os.environ["TUNELM_REPO_ROOT"])
    if (os.environ.get("TUNEVLM_REPO_ROOT") or os.environ.get("TUNELM_REPO_ROOT"))
    else Path(__file__).resolve().parents[3]
)

AUDIO_SUFFIXES = {".wav", ".mp4", ".mp3", ".flac"}
MERT_MODEL = "m-a-p/MERT-v1-330M"
MERT_REVISION = "5240c2708a5acaee1007f43fb9735c7dcd0b78c9"
CLAP_MODEL = "630k-audioset-best.pt"
SAMPLE_RATE = 48_000
MERT_LAYER = 24
MAUVE_SEED = 25

DEFAULT_PROMPTS_CSV = "datasets/v1/audio-benchmarks/musicprefs/prompts.csv"
DEFAULT_V1_REFERENCE_METRICS_10S = "results/v1/audio-eval/musicprefs-grpo-step400-10s/metrics.json"


def default_v1_baseline_dirs(repo_root: Path, seconds: float) -> dict[str, Path]:
    """Return archived TuneLM V1 & diffusion/AR baseline audio directories matching the requested window."""
    bench_root = repo_root / "datasets" / "v1" / "audio-benchmarks"
    if seconds >= 19.0:
        base_dir = bench_root / "musicprefs-20s" / "audio"
        candidates = {
            "audioldm2": base_dir / "audioldm2",
            "musicgen_large": base_dir / "musicgen_large",
            "musicgen_medium": base_dir / "musicgen_medium",
            "musicgen_small": base_dir / "musicgen_small",
            "musicldm": base_dir / "musicldm",
            "stable_audio_open": base_dir / "stable_audio_open",
            "gemini-argon": bench_root / "musicprefs" / "audio" / "gemini-argon",
            "tunelm-v1-sft": bench_root / "musicprefs" / "audio" / "tunelm-sft-song-describer-20261115-1151",
        }
    else:
        base_dir = (
            bench_root / "musicprefs-10s" / "audio"
            if (bench_root / "musicprefs-10s" / "audio").is_dir()
            else bench_root / "musicprefs" / "audio"
        )
        candidates = {
            "audioldm2": base_dir / "audioldm2",
            "musicgen_large": base_dir / "musicgen_large",
            "musicgen_medium": base_dir / "musicgen_medium",
            "musicgen_small": base_dir / "musicgen_small",
            "musicldm": base_dir / "musicldm",
            "stable_audio_open": base_dir / "stable_audio_open",
            "gemini-argon": bench_root / "musicprefs" / "audio" / "gemini-argon",
            "tunelm-v1-sft": bench_root / "musicprefs" / "audio" / "tunelm-sft-song-describer-20261115-1151",
            "tunelm-v1-grpo-step150": bench_root / "musicprefs-grpo-step150-10s" / "audio" / "tunevlm-grpo-step150",
            "tunelm-v1-grpo-step250": bench_root / "musicprefs-grpo-step250-10s" / "audio" / "tunevlm-grpo-step250",
            "tunelm-v1-grpo-step400": bench_root / "musicprefs-grpo-step400-10s" / "audio" / "tunevlm-grpo-step400",
        }
        if seconds <= 5.5 and (bench_root / "musicprefs" / "audio" / "riffusion_v1").is_dir():
            candidates["riffusion_v1"] = bench_root / "musicprefs" / "audio" / "riffusion_v1"
    return {k: v for k, v in candidates.items() if v.is_dir()}


def load_musicprefs_prompts(prompts_csv: Path, limit: int | None = None) -> list[tuple[str, str]]:
    """Load sorted (prompt_id, prompt) pairs from MusicPrefs prompts.csv."""
    if not prompts_csv.is_file():
        raise FileNotFoundError(f"MusicPrefs prompts CSV not found: {prompts_csv}")
    prompts: dict[str, str] = {}
    with prompts_csv.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pid = (row.get("prompt_id") or "").strip()
            text = (row.get("prompt") or "").strip()
            if pid and text:
                prompts[pid] = text
    items = sorted(prompts.items())
    return items[:limit] if limit is not None else items


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_audio_prefix(path: Path, seconds: float) -> np.ndarray:
    """Decode exact V1-compatible 48kHz mono PCM16 prefix window via ffmpeg."""
    frames = round(seconds * SAMPLE_RATE)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-t",
        str(seconds),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "s16le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    if res.returncode:
        raise ValueError(f"Cannot decode audio {path}: {res.stderr.decode(errors='replace').strip()}")
    samples = np.frombuffer(res.stdout, dtype="<i2")
    if samples.size < frames:
        raise ValueError(f"{path} has {samples.size / SAMPLE_RATE:.3f}s; need {seconds:g}s")
    if not np.any(samples):
        raise ValueError(f"{path} is silent in the {seconds:g}s window")
    return samples[:frames].astype(np.float32) / 32768.0


def _collect_audio_files(directory: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    if not directory.is_dir():
        return files
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES:
            files[p.stem] = p
    return files


def generate_musicprefs_audio(
    cfg: dict[str, Any],
    *,
    run_name: str,
    prompts_csv: Path,
    audio_out_dir: Path,
    seconds: float = 10.0,
    model_path: str | None = None,
    adapter_path: str | None = None,
    provider: str | None = None,
    with_docs: bool = False,
    thinking_level: str | None = None,
    attempts: int = 1,
    concurrency: int = 4,
    limit: int | None = None,
    dry_run: bool = False,
    on_model_loaded: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Generate Strudel JS and render WAVs for MusicPrefs prompts (resumable)."""
    prompts = load_musicprefs_prompts(prompts_csv, limit=limit)
    render_seconds = max(float(seconds) + 4.0, 20.0)
    existing = _collect_audio_files(audio_out_dir)
    pending = [(pid, text) for pid, text in prompts if pid not in existing]

    if dry_run:
        return {
            "dry_run": True,
            "run_name": run_name,
            "mode": f"provider:{provider}" if provider else "gemma4_local_or_modal",
            "model": model_path or (cfg["model"]["base_model_id"] if not provider else None),
            "adapter_path": adapter_path,
            "with_docs": with_docs,
            "prompts_csv": str(prompts_csv),
            "total_prompts": len(prompts),
            "already_rendered": len(prompts) - len(pending),
            "pending_prompts": len(pending),
            "render_seconds": render_seconds,
            "score_window_seconds": seconds,
            "audio_out_dir": str(audio_out_dir),
            "sample_prompts": [{"prompt_id": pid, "prompt": txt} for pid, txt in prompts[:3]],
        }

    audio_out_dir.mkdir(parents=True, exist_ok=True)
    asset_cache = Path(cfg["paths"]["strudel_asset_cache"])
    ecfg = cfg.get("eval", {})
    render_timeout = float(ecfg.get("render_timeout_sec", 90.0))
    render_workers = max(1, int(ecfg.get("render_workers", 6)))
    gen_log_path = audio_out_dir.parent / f"{run_name}_generations.jsonl"
    system_prompt = str(cfg.get("system_prompt") or "")

    records: list[dict[str, Any]] = []

    if provider:
        from tunevlm.eval.provider_eval import (
            DEFAULT_MODELS,
            build_provider_system_prompt,
            call_provider_strudel,
        )

        prov = provider.lower().strip()
        resolved_model = model_path or DEFAULT_MODELS[prov]
        full_sys = build_provider_system_prompt(system_prompt, with_docs=with_docs)
        max_tokens = max(int(ecfg.get("max_new_tokens", 4096)), 8192)
        temp = None if prov == "gemini" else float(ecfg.get("temperature", 0.6))

        print(
            f"[musicprefs-gen] Provider {prov}:{resolved_model} (with_docs={with_docs}, attempts={attempts}) "
            f"on {len(pending)} pending / {len(prompts)} total prompts...",
            flush=True,
        )

        def _gen_and_render_provider(pid: str, prompt_text: str) -> dict[str, Any]:
            wav_path = audio_out_dir / f"{pid}.wav"
            res = call_provider_strudel(
                provider=prov,
                model=resolved_model,
                system_prompt=full_sys,
                turns=[{"role": "user", "content": f"Compose Strudel JS music for this prompt:\n{prompt_text}"}],
                thinking_level=thinking_level or ("low" if prov == "gemini" else None),
                max_output_tokens=max_tokens,
                temperature=temp,
                attempts=attempts,
            )
            r_res = render_strudel_wav(
                res["strudel_code"],
                wav_path,
                asset_cache,
                seconds=render_seconds,
                timeout_sec=render_timeout,
            )
            render_ok = bool(r_res.valid and wav_path.is_file())
            if not render_ok and wav_path.is_file():
                wav_path.unlink(missing_ok=True)
            return {
                "prompt_id": pid,
                "prompt": prompt_text,
                "compile_valid": bool(r_res.verification and r_res.verification.valid),
                "render_valid": render_ok,
                "render_error": r_res.error,
                "api_error": res.get("api_error"),
                "thinking": res.get("thinking", ""),
                "strudel_code": res.get("strudel_code", ""),
                "wav_path": str(wav_path) if render_ok else None,
            }

        if pending:
            done = 0
            with gen_log_path.open("a", encoding="utf-8") as fh:
                with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                    futs = [pool.submit(_gen_and_render_provider, pid, txt) for pid, txt in pending]
                    for fut in as_completed(futs):
                        rec = fut.result()
                        records.append(rec)
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        done += 1
                        if done % 10 == 0 or done == len(pending):
                            print(f"[musicprefs-gen] {done}/{len(pending)} finished", flush=True)
    else:
        import torch

        from tunevlm.train.sft import _load_gemma4_model_and_processor

        if pending:
            adapter = Path(adapter_path) if adapter_path else None
            model, processor = _load_gemma4_model_and_processor(
                cfg,
                model_path_override=model_path,
                resume_adapter=adapter,
                for_training=False,
            )
            if on_model_loaded is not None:
                on_model_loaded()
            model.eval()

            max_new_tokens = int(ecfg.get("max_new_tokens", 16384))
            bs = max(1, int(ecfg.get("batch_size", 8)))
            temp = float(ecfg.get("temperature", 0.6))
            top_p = float(ecfg.get("top_p", 0.95))
            top_k = int(ecfg.get("top_k", 64))
            enable_thinking = bool(cfg["model"].get("enable_thinking", True))

            if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
                processor.tokenizer.padding_side = "left"
                if processor.tokenizer.pad_token_id is None and processor.tokenizer.eos_token_id is not None:
                    processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

            print(
                f"[musicprefs-gen] Gemma 4 batched inference on {len(pending)} pending / {len(prompts)} prompts "
                f"(bs={bs}, max_new_tokens={max_new_tokens}, attempts={attempts})...",
                flush=True,
            )

            def _generate_batch_gemma(batch_items: list[tuple[str, str]], *, attempt_idx: int) -> list[tuple[str, str]]:
                msgs_list = [
                    [
                        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                        {"role": "user", "content": [{"type": "text", "text": ptxt}]},
                    ]
                    for _, ptxt in batch_items
                ]
                if len(msgs_list) == 1:
                    inputs = processor.apply_chat_template(
                        msgs_list[0],
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    ).to(model.device)
                else:
                    inputs = processor.apply_chat_template(
                        msgs_list,
                        tokenize=True,
                        padding=True,
                        return_dict=True,
                        return_tensors="pt",
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    ).to(model.device)
                in_len = int(inputs["input_ids"].shape[-1])
                cur_temp = temp if attempt_idx == 1 else max(0.4, temp)
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": cur_temp > 0,
                    "use_cache": True,
                }
                if cur_temp > 0:
                    gen_kwargs.update({"temperature": cur_temp, "top_p": top_p, "top_k": top_k})
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, **gen_kwargs)
                return [
                    parse_gemma4_output(processor.decode(out_ids[i][in_len:], skip_special_tokens=False))
                    for i in range(len(batch_items))
                ]

            # Generate first pass for all pending prompts on GPU in left-padded batches
            first_pass: list[dict[str, Any]] = []
            for start in range(0, len(pending), bs):
                chunk = pending[start : start + bs]
                parsed_chunk = _generate_batch_gemma(chunk, attempt_idx=1)
                for (pid, prompt_text), (thinking, code) in zip(chunk, parsed_chunk, strict=True):
                    first_pass.append(
                        {"prompt_id": pid, "prompt": prompt_text, "thinking": thinking, "strudel_code": code, "attempt": 1}
                    )
                print(f"[musicprefs-gen] Generated {len(first_pass)}/{len(pending)}", flush=True)

            # Parallel Node Superdough rendering
            def _render_item(item: dict[str, Any]) -> dict[str, Any]:
                wav_path = audio_out_dir / f"{item['prompt_id']}.wav"
                r_res = render_strudel_wav(
                    item["strudel_code"],
                    wav_path,
                    asset_cache,
                    seconds=render_seconds,
                    timeout_sec=render_timeout,
                )
                ok = bool(r_res.valid and wav_path.is_file())
                if not ok and wav_path.is_file():
                    wav_path.unlink(missing_ok=True)
                return {
                    **item,
                    "compile_valid": bool(r_res.verification and r_res.verification.valid),
                    "render_valid": ok,
                    "render_error": r_res.error,
                    "wav_path": str(wav_path) if ok else None,
                }

            with ThreadPoolExecutor(max_workers=render_workers) as pool:
                results_map = {r["prompt_id"]: r for r in pool.map(_render_item, first_pass)}

            # Optional retry passes (like V1's attempts: 5) for failed renders
            for retry_idx in range(2, max(1, attempts) + 1):
                failed = [r for r in results_map.values() if not r["render_valid"]]
                if not failed:
                    break
                print(f"[musicprefs-gen] Retry pass {retry_idx}/{attempts} on {len(failed)} failed clips...", flush=True)
                retry_items = []
                for start in range(0, len(failed), bs):
                    fchunk = failed[start : start + bs]
                    parsed_chunk = _generate_batch_gemma(
                        [(it["prompt_id"], it["prompt"]) for it in fchunk], attempt_idx=retry_idx
                    )
                    for item, (thinking, code) in zip(fchunk, parsed_chunk, strict=True):
                        retry_items.append(
                            {
                                "prompt_id": item["prompt_id"],
                                "prompt": item["prompt"],
                                "thinking": thinking,
                                "strudel_code": code,
                                "attempt": retry_idx,
                            }
                        )
                with ThreadPoolExecutor(max_workers=render_workers) as pool:
                    for r in pool.map(_render_item, retry_items):
                        results_map[r["prompt_id"]] = r

            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            with gen_log_path.open("a", encoding="utf-8") as fh:
                for pid, _ in pending:
                    rec = results_map[pid]
                    records.append(rec)
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    final_clips = _collect_audio_files(audio_out_dir)
    rendered_for_prompts = sum(1 for pid, _ in prompts if pid in final_clips)
    gen_summary = {
        "run_name": run_name,
        "total_prompts": len(prompts),
        "rendered_clips": rendered_for_prompts,
        "render_rate": round(rendered_for_prompts / max(1, len(prompts)), 4),
        "audio_out_dir": str(audio_out_dir),
    }
    (audio_out_dir.parent / f"{run_name}_generation_summary.json").write_text(
        json.dumps(gen_summary, indent=2) + "\n", encoding="utf-8"
    )
    return gen_summary


def render_musicprefs_from_raw(
    cfg: dict[str, Any],
    *,
    run_name: str,
    raw_jsonl_path: Path,
    audio_out_dir: Path,
    seconds: float = 10.0,
) -> dict[str, Any]:
    """Render WAVs via parallel Node Superdough from pre-generated vLLM MusicPrefs JSONL."""
    if not raw_jsonl_path.is_file():
        raise FileNotFoundError(f"Missing MusicPrefs raw generations JSONL: {raw_jsonl_path}")

    items: dict[str, dict[str, Any]] = {}
    for line in raw_jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("prompt_id"):
            items[str(rec["prompt_id"])] = rec

    audio_out_dir.mkdir(parents=True, exist_ok=True)
    existing = _collect_audio_files(audio_out_dir)
    pending = [rec for pid, rec in sorted(items.items()) if pid not in existing]
    render_seconds = max(float(seconds) + 4.0, 20.0)
    asset_cache = Path(cfg["paths"]["strudel_asset_cache"])
    ecfg = cfg.get("eval", {})
    render_timeout = float(ecfg.get("render_timeout_sec", 90.0))
    render_workers = max(1, int(ecfg.get("render_workers", 6)))

    def _render_one(rec: dict[str, Any]) -> dict[str, Any]:
        pid = str(rec["prompt_id"])
        wav_path = audio_out_dir / f"{pid}.wav"
        r_res = render_strudel_wav(
            str(rec.get("strudel_code") or ""),
            wav_path,
            asset_cache,
            seconds=render_seconds,
            timeout_sec=render_timeout,
        )
        ok = bool(r_res.valid and wav_path.is_file())
        if not ok and wav_path.is_file():
            wav_path.unlink(missing_ok=True)
        return {
            **rec,
            "compile_valid": bool(r_res.verification and r_res.verification.valid),
            "render_valid": ok,
            "render_error": r_res.error,
            "wav_path": str(wav_path) if ok else None,
        }

    if pending:
        print(
            f"[musicprefs-render] Rendering {len(pending)}/{len(items)} clips ({render_workers} Node workers)...",
            flush=True,
        )
        gen_log = audio_out_dir.parent / f"{run_name}_generations.jsonl"
        with gen_log.open("a", encoding="utf-8") as fh:
            with ThreadPoolExecutor(max_workers=render_workers) as pool:
                for res in pool.map(_render_one, pending):
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n")

    final_clips = _collect_audio_files(audio_out_dir)
    rendered = sum(1 for pid in items if pid in final_clips)
    gen_summary = {
        "run_name": run_name,
        "engine": "vllm",
        "total_prompts": len(items),
        "rendered_clips": rendered,
        "render_rate": round(rendered / max(1, len(items)), 4),
        "audio_out_dir": str(audio_out_dir),
    }
    (audio_out_dir.parent / f"{run_name}_generation_summary.json").write_text(
        json.dumps(gen_summary, indent=2) + "\n", encoding="utf-8"
    )
    return gen_summary


class _V1MusicPrefsEmbedders:
    """Lazy-loading exact V1 protocol embedders (FADtk VGGish+CLAP, MERT-v1-330M, Audiobox Aesthetics)."""

    def __init__(self, device: Any) -> None:
        self.device = device
        self.vggish: Any = None
        self.fad_clap: Any = None
        self.direct_clap: Any = None
        self.mert: Any = None
        self.mert_processor: Any = None
        self.audiobox: Any = None
        self.capabilities: dict[str, bool] = {}

    def _check_fadtk(self) -> bool:
        if "fadtk" not in self.capabilities:
            try:
                from fadtk.model_loader import CLAPLaionModel, VGGishModel

                self.vggish = VGGishModel()
                self.fad_clap = CLAPLaionModel("audio")
                for m in (self.vggish, self.fad_clap):
                    m.device = self.device
                    with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
                        m.load_model()
                self.capabilities["fadtk"] = True
            except Exception as exc:
                print(f"[musicprefs-score] FADtk unavailable ({exc}); skipping FAD/FAD-CLAP.", file=sys.stderr)
                self.capabilities["fadtk"] = False
        return self.capabilities["fadtk"]

    def _check_direct_clap(self) -> bool:
        if "direct_clap" not in self.capabilities:
            try:
                import laion_clap

                model = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base")
                model.load_ckpt()
                model.eval()
                self.direct_clap = model
                self.capabilities["direct_clap"] = True
            except Exception as exc:
                print(f"[musicprefs-score] laion-clap unavailable ({exc}); skipping CLAP.", file=sys.stderr)
                self.capabilities["direct_clap"] = False
        return self.capabilities["direct_clap"]

    def _check_mert(self) -> bool:
        if "mert" not in self.capabilities:
            try:
                import faiss  # noqa: F401
                import mauve  # noqa: F401
                from transformers import AutoModel, Wav2Vec2FeatureExtractor

                self.mert_processor = Wav2Vec2FeatureExtractor.from_pretrained(MERT_MODEL, revision=MERT_REVISION)
                self.mert = (
                    AutoModel.from_pretrained(
                        MERT_MODEL,
                        revision=MERT_REVISION,
                        trust_remote_code=True,
                        use_safetensors=False,
                    )
                    .to(self.device)
                    .eval()
                )
                self.capabilities["mert"] = True
            except Exception as exc:
                print(f"[musicprefs-score] MERT/MAUVE unavailable ({exc}); skipping MAD.", file=sys.stderr)
                self.capabilities["mert"] = False
        return self.capabilities["mert"]

    def _check_audiobox(self) -> bool:
        if "audiobox" not in self.capabilities:
            try:
                from audiobox_aesthetics.infer import initialize_predictor

                self.audiobox = initialize_predictor()
                self.capabilities["audiobox"] = True
            except Exception as exc:
                print(f"[musicprefs-score] audiobox-aesthetics unavailable ({exc}); skipping CE/PQ.", file=sys.stderr)
                self.capabilities["audiobox"] = False
        return self.capabilities["audiobox"]

    def fad_embeddings(self, samples: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not self._check_fadtk():
            return None, None
        import torch
        from scipy.signal import resample_poly

        with torch.inference_mode():
            vgg = self.vggish.get_embedding(resample_poly(samples, 1, 3))
            clap = self.fad_clap.get_embedding(samples)
        return vgg, clap

    def direct_clap_audio_embedding(self, samples: np.ndarray) -> np.ndarray | None:
        if not self._check_direct_clap():
            return None
        import torch

        with torch.inference_mode():
            emb = self.direct_clap.get_audio_embedding_from_data(x=samples[None, :], use_tensor=False)
        return np.asarray(emb, dtype=np.float32)

    def text_embeddings(self, prompts: list[str]) -> dict[str, np.ndarray]:
        import torch

        if self._check_fadtk():
            out: dict[str, np.ndarray] = {}
            for i in range(0, len(prompts), 32):
                batch = prompts[i : i + 32]
                with torch.inference_mode():
                    vecs = self.fad_clap.model.get_text_embedding(batch, use_tensor=True)
                out.update(zip(batch, vecs.float().cpu().numpy(), strict=True))
            return out
        if self._check_direct_clap():
            out = {}
            for i in range(0, len(prompts), 32):
                batch = prompts[i : i + 32]
                with torch.inference_mode():
                    vecs = self.direct_clap.get_text_embedding(batch, use_tensor=False)
                for p, v in zip(batch, vecs, strict=True):
                    out[p] = np.asarray(v, dtype=np.float32)
            return out
        return {}

    def mert_embedding(self, samples: np.ndarray) -> np.ndarray | None:
        if not self._check_mert():
            return None
        import torch
        from scipy.signal import resample_poly

        wav = resample_poly(samples, 1, 2)
        inputs = self.mert_processor(wav, sampling_rate=24_000, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            hidden = self.mert(**inputs, output_hidden_states=True).hidden_states[MERT_LAYER]
        return hidden.amax(dim=1).squeeze(0).float().cpu().numpy()

    def audiobox_scores(self, wav_paths: list[Path]) -> list[dict[str, float]]:
        if not wav_paths or not self._check_audiobox():
            return [{} for _ in wav_paths]
        import torch

        try:
            import soundfile as sf
        except ImportError:
            sf = None

        out: list[dict[str, float]] = []
        for i in range(0, len(wav_paths), 16):
            batch = []
            for p in wav_paths[i : i + 16]:
                if sf is not None:
                    arr, sr = sf.read(str(p), dtype="float32", always_2d=True)
                    batch.append({"path": torch.from_numpy(arr.T.copy()), "sample_rate": int(sr)})
                else:
                    batch.append({"path": str(p)})
            preds = self.audiobox.forward(batch)
            for pred in preds:
                out.append(
                    {
                        "ce": float(pred.get("CE", 0.0)),
                        "pq": float(pred.get("PQ", 0.0)),
                    }
                )
        return out


def _load_fad_reference() -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    try:
        import importlib.metadata

        dist = importlib.metadata.distribution("fadtk")
        path = Path(dist.locate_file("fadtk/stats/fma_pop.npz"))
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as stats:
            return {
                "vggish": (stats["vggish.mu"], stats["vggish.cov"]),
                "clap-laion-audio": (stats["clap-laion-audio.mu"], stats["clap-laion-audio.cov"]),
            }
    except Exception:
        return None


def _load_mad_reference(mad_ref_path: Path | None, seconds: float) -> np.ndarray | None:
    if mad_ref_path is None:
        cand = REPO_ROOT / "datasets" / "v1" / "audio-benchmarks" / "fma-pop" / f"mad-{int(round(seconds))}s.npz"
        if cand.is_file():
            mad_ref_path = cand
    if mad_ref_path is None or not mad_ref_path.is_file():
        return None
    with np.load(mad_ref_path, allow_pickle=False) as data:
        return np.asarray(data["embeddings"])


def _clap_cosine(audio: np.ndarray, text: np.ndarray) -> float:
    audio = np.atleast_2d(audio.astype(np.float32))
    norms = np.maximum(np.linalg.norm(audio, axis=1) * np.linalg.norm(text), 1e-8)
    return float(np.clip(((audio @ text) / norms).mean(), -1.0, 1.0))


def _compute_fad(features: list[np.ndarray], ref: tuple[np.ndarray, np.ndarray]) -> float:
    from fadtk.fad import calc_frechet_distance

    pts = np.concatenate(features).astype(np.float64)
    return float(calc_frechet_distance(pts.mean(axis=0), np.cov(pts, rowvar=False), *ref))


def _compute_mad(features: list[np.ndarray], ref: np.ndarray) -> float:
    import faiss
    from mauve import compute_mauve

    workers = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        res = compute_mauve(p_features=np.stack(features), q_features=ref, seed=MAUVE_SEED, verbose=False)
    finally:
        faiss.omp_set_num_threads(workers)
    return -math.log(max(float(res.mauve), 1e-12))


def _resolve_scored_systems(
    *,
    run_name: str,
    candidate_audio_dir: Path,
    prompts: list[tuple[str, str]],
    seconds: float,
    include_v1_baselines: bool,
    match_rendered: bool,
) -> tuple[list[str], list[str], dict[str, dict[str, Path]]]:
    systems: dict[str, Path] = {run_name: candidate_audio_dir}
    if include_v1_baselines:
        for bname, bdir in default_v1_baseline_dirs(REPO_ROOT, seconds).items():
            if bname != run_name:
                systems[bname] = bdir

    clips_by_system = {
        sname: {pid: files[pid] for pid, _ in prompts if pid in files}
        for sname, sdir in systems.items()
        for files in (_collect_audio_files(sdir),)
    }
    if not clips_by_system.get(run_name):
        raise ValueError(f"No rendered clips found for {run_name!r} in {candidate_audio_dir}")

    active = [sname for sname, fmap in clips_by_system.items() if len(fmap) >= 2]
    if match_rendered and len(active) > 1:
        shared = set(clips_by_system[run_name].keys())
        for sname in active:
            shared &= set(clips_by_system[sname].keys())
        scored_ids = sorted(shared)
    else:
        scored_ids = sorted(clips_by_system[run_name].keys())

    if len(scored_ids) < 2:
        return [run_name], sorted(clips_by_system[run_name].keys()), clips_by_system
    return sorted(active), scored_ids, clips_by_system


def _load_or_extract_clip_features(
    audio_path: Path,
    *,
    cache_dir: Path,
    seconds: float,
    embedders: _V1MusicPrefsEmbedders,
    want_mert: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    cfile = cache_dir / f"{_file_sha256(audio_path)}.npz"
    if cfile.is_file():
        with np.load(cfile, allow_pickle=False) as cached:
            vgg = cached["vggish"] if ("vggish" in cached and cached["vggish"].size) else None
            clap_arr = cached["clap"] if ("clap" in cached and cached["clap"].size) else None
            mert = cached["mert"] if ("mert" in cached and cached["mert"].size) else None
            if vgg is not None or clap_arr is not None or mert is not None:
                return vgg, clap_arr, mert

    wav = decode_audio_prefix(audio_path, seconds)
    vgg, clap_arr = embedders.fad_embeddings(wav)
    if clap_arr is None:
        clap_arr = embedders.direct_clap_audio_embedding(wav)
    mert = embedders.mert_embedding(wav) if want_mert else None

    save_dict = {k: v for k, v in (("vggish", vgg), ("clap", clap_arr), ("mert", mert)) if v is not None}
    if save_dict:
        np.savez(cfile, **save_dict)
    return vgg, clap_arr, mert


def _score_audiobox_cached(
    paths: list[Path], cache_dir: Path, embedders: _V1MusicPrefsEmbedders
) -> tuple[list[float], list[float]]:
    ab_cache = cache_dir / "audiobox_cache.json"
    cached_map: dict[str, dict[str, float]] = (
        json.loads(ab_cache.read_text(encoding="utf-8")) if ab_cache.is_file() else {}
    )
    shas = [_file_sha256(p) for p in paths]
    uncached = [(sha, p) for sha, p in zip(shas, paths, strict=True) if sha not in cached_map]
    if uncached:
        fresh = embedders.audiobox_scores([p for _, p in uncached])
        dirty = False
        for (sha, _), sc in zip(uncached, fresh, strict=True):
            if sc:
                cached_map[sha] = sc
                dirty = True
        if dirty:
            ab_cache.write_text(json.dumps(cached_map, indent=2) + "\n", encoding="utf-8")

    ce_vals = [cached_map[s]["ce"] for s in shas if s in cached_map and "ce" in cached_map[s]]
    pq_vals = [cached_map[s]["pq"] for s in shas if s in cached_map and "pq" in cached_map[s]]
    return ce_vals, pq_vals


def _score_single_system(
    sname: str,
    fmap: dict[str, Path],
    scored_ids: list[str],
    *,
    prompt_map: dict[str, str],
    text_embs: dict[str, np.ndarray],
    cache_dir: Path,
    seconds: float,
    embedders: _V1MusicPrefsEmbedders,
    fad_refs: dict[str, tuple[np.ndarray, np.ndarray]] | None,
    mert_ref: np.ndarray | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    use_ids = [pid for pid in scored_ids if pid in fmap]
    print(f"[musicprefs-score] Scoring {sname} on {len(use_ids)} prompts ({seconds:g}s window)...", flush=True)

    vgg_list: list[np.ndarray] = []
    clap_fad_list: list[np.ndarray] = []
    mert_list: list[np.ndarray] = []
    clap_scores: list[float] = []
    valid_paths: list[Path] = []
    details: list[dict[str, Any]] = []

    for pid in use_ids:
        ap = fmap[pid]
        try:
            vgg, clap_arr, mert = _load_or_extract_clip_features(
                ap, cache_dir=cache_dir, seconds=seconds, embedders=embedders, want_mert=(mert_ref is not None)
            )
        except Exception as exc:
            print(f"[musicprefs-score] Skipping {sname}/{pid}: {exc}", file=sys.stderr)
            continue

        valid_paths.append(ap)
        if vgg is not None:
            vgg_list.append(vgg)
        if mert is not None:
            mert_list.append(mert)
        cs = None
        if clap_arr is not None:
            clap_fad_list.append(clap_arr)
            if prompt_map[pid] in text_embs:
                cs = _clap_cosine(clap_arr, text_embs[prompt_map[pid]])
                clap_scores.append(cs)
        details.append(
            {"model_name": sname, "prompt_id": pid, "audio_path": str(ap), "clap": round(cs, 4) if cs is not None else None}
        )

    ce_vals, pq_vals = _score_audiobox_cached(valid_paths, cache_dir, embedders)
    summary: dict[str, Any] = {
        "model_name": sname,
        "source": "freshly_scored",
        "prompts": len(valid_paths),
        "clap": round(float(statistics.mean(clap_scores)), 4) if clap_scores else None,
        "fad": round(_compute_fad(vgg_list, fad_refs["vggish"]), 4) if (fad_refs and len(vgg_list) >= 2) else None,
        "fad_clap": round(_compute_fad(clap_fad_list, fad_refs["clap-laion-audio"]), 4)
        if (fad_refs and len(clap_fad_list) >= 2 and embedders.capabilities.get("fadtk"))
        else None,
        "mad": round(_compute_mad(mert_list, mert_ref), 4) if (mert_ref is not None and len(mert_list) >= 2) else None,
        "audiobox_ce": round(float(statistics.mean(ce_vals)), 4) if ce_vals else None,
        "audiobox_pq": round(float(statistics.mean(pq_vals)), 4) if pq_vals else None,
    }
    return summary, details


def _load_archived_v1_rows(
    run_name: str, *, seconds: float, v1_reference_metrics: Path | None
) -> list[dict[str, Any]]:
    if abs(seconds - 10.0) >= 0.5:
        return []
    ref_json = v1_reference_metrics or (REPO_ROOT / DEFAULT_V1_REFERENCE_METRICS_10S)
    if not ref_json.is_file():
        return []
    archived = json.loads(ref_json.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for m in archived.get("models") or []:
        if m.get("model_name") == run_name:
            continue
        rows.append(
            {
                "model_name": m["model_name"],
                "source": "archived_v1_10s_reference",
                "prompts": m.get("prompts"),
                "clap": round(float(m["clap"]), 4) if m.get("clap") is not None else None,
                "fad": round(float(m["fad"]), 4) if m.get("fad") is not None else None,
                "fad_clap": round(float(m["fad_clap"]), 4) if m.get("fad_clap") is not None else None,
                "mad": round(float(m["mad"]), 4) if m.get("mad") is not None else None,
                "audiobox_ce": None,
                "audiobox_pq": None,
            }
        )
    return rows


def score_musicprefs_leaderboard(
    cfg: dict[str, Any],
    *,
    run_name: str,
    candidate_audio_dir: Path,
    prompts_csv: Path,
    out_dir: Path,
    seconds: float = 10.0,
    include_v1_baselines: bool = True,
    match_rendered: bool = True,
    mad_reference: Path | None = None,
    embedding_cache: Path | None = None,
    v1_reference_metrics: Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Score `<run_name>` (and available V1 baselines) on MusicPrefs for CLAP, FAD, FAD-CLAP, MAD, Audiobox CE/PQ."""
    import torch

    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required to score MusicPrefs audio.")

    prompts = load_musicprefs_prompts(prompts_csv, limit=limit)
    prompt_map = dict(prompts)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (embedding_cache or (out_dir / "embeddings")) / f"v1_win_{int(round(seconds))}s"
    cache_dir.mkdir(parents=True, exist_ok=True)

    active_systems, scored_ids, clips_by_system = _resolve_scored_systems(
        run_name=run_name,
        candidate_audio_dir=candidate_audio_dir,
        prompts=prompts,
        seconds=seconds,
        include_v1_baselines=include_v1_baselines,
        match_rendered=match_rendered,
    )

    embedders = _V1MusicPrefsEmbedders(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    fad_refs = _load_fad_reference()
    mert_ref = _load_mad_reference(mad_reference, seconds)
    text_embs = embedders.text_embeddings(sorted({prompt_map[pid] for pid in scored_ids}))

    leaderboard_rows: list[dict[str, Any]] = []
    clip_details: list[dict[str, Any]] = []
    for sname in active_systems:
        row_summary, details = _score_single_system(
            sname,
            clips_by_system[sname],
            scored_ids,
            prompt_map=prompt_map,
            text_embs=text_embs,
            cache_dir=cache_dir,
            seconds=seconds,
            embedders=embedders,
            fad_refs=fad_refs,
            mert_ref=mert_ref,
        )
        leaderboard_rows.append(row_summary)
        clip_details.extend(details)

    if include_v1_baselines and len(active_systems) == 1:
        leaderboard_rows.extend(
            _load_archived_v1_rows(run_name, seconds=seconds, v1_reference_metrics=v1_reference_metrics)
        )

    leaderboard_rows.sort(key=lambda r: (r["clap"] is None, -(r["clap"] or 0.0)))

    result = {
        "run_name": run_name,
        "protocol": {
            "seconds": seconds,
            "window": "prefix",
            "sample_rate": SAMPLE_RATE,
            "mert_model": MERT_MODEL,
            "mert_revision": MERT_REVISION,
            "mert_layer": MERT_LAYER,
            "mauve_seed": MAUVE_SEED,
            "capabilities": embedders.capabilities,
            "matched_prompt_count": len(scored_ids),
        },
        "models": leaderboard_rows,
    }

    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "clip_scores.jsonl").open("w", encoding="utf-8") as fh:
        for c in clip_details:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    cols = ["model_name", "source", "prompts", "clap", "fad", "fad_clap", "mad", "audiobox_ce", "audiobox_pq"]
    with (out_dir / "leaderboard.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in leaderboard_rows:
            w.writerow({k: row.get(k) for k in cols})

    # Log target run's MusicPrefs metrics to W&B
    cand_row = next((r for r in leaderboard_rows if r["model_name"] == run_name), None)
    if cand_row:
        wb_summary = {
            "run_name": f"musicprefs_{run_name}",
            "model_path": run_name,
            "overall": {
                "count": cand_row.get("prompts", 0),
                "clap_text_sim": {"mean": cand_row["clap"]} if cand_row.get("clap") is not None else None,
                "audiobox_ce": {"mean": cand_row["audiobox_ce"]} if cand_row.get("audiobox_ce") is not None else None,
                "audiobox_pq": {"mean": cand_row["audiobox_pq"]} if cand_row.get("audiobox_pq") is not None else None,
                "musicprefs_fad": cand_row.get("fad"),
                "musicprefs_fad_clap": cand_row.get("fad_clap"),
                "musicprefs_mad": cand_row.get("mad"),
            },
            "by_modality": {},
        }
        log_eval_summary_to_wandb(cfg, run_name=f"musicprefs_{run_name}", summary=wb_summary)

    if limit is None:
        archived = push_eval_results_to_hf(cfg, run_name=f"musicprefs_{run_name}", out_dir=out_dir)
        if archived:
            result["hf_eval_archive"] = archived
            (out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result
