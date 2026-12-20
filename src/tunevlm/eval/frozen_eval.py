"""Evaluate base or finetuned Gemma 4 12B checkpoints on the stratified 200-sample frozen benchmark."""

from __future__ import annotations

import gc
import json
import re
import shutil
import statistics
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tunevlm.data.common.audio_metrics import compute_dsp_diff_metrics, score_and_gate_metrics
from tunevlm.data.common.config import load_base_config
from tunevlm.data.common.guardrails import evaluate_guardrails
from tunevlm.data.common.schemas import SceneCut
from tunevlm.strudel.renderer import render_strudel_wav
from tunevlm.train.formatting import (
    example_to_gemma4_messages,
    load_packed_jsonl,
    parse_gemma4_output,
    resolve_media_path,
)
from tunevlm.train.sft import _load_gemma4_model_and_processor
from tunevlm.train.tracking import log_eval_summary_to_wandb, push_eval_results_to_hf


def compute_strudel_ngram_diversity(codes: list[str], n: int = 3) -> float:
    """Ratio of unique n-grams across generated Strudel scripts (tracks GRPO mode collapse)."""
    total = 0
    uniq: set[tuple[str, ...]] = set()
    for code in codes:
        toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?|\"[^\"]*\"|'[^']*'", code or "")
        if len(toks) < n:
            continue
        for i in range(len(toks) - n + 1):
            uniq.add(tuple(toks[i : i + n]))
            total += 1
    return round(len(uniq) / max(1, total), 4)


def _summarize_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"count": 0}

    compile_ok = sum(1 for r in records if r["compile_valid"])
    render_ok = sum(1 for r in records if r["render_valid"])
    healthy_ok = sum(1 for r in records if r["audio_healthy"])
    guard_ok = sum(1 for r in records if r["guardrails_passed"])
    has_think = sum(1 for r in records if bool(r["thinking"].strip()))

    def _agg(key: str) -> dict[str, float] | None:
        vals = [
            float(r["metrics"][key])
            for r in records
            if r.get("metrics") and r["metrics"].get(key) is not None
        ]
        if not vals:
            return None
        return {
            "mean": round(statistics.mean(vals), 4),
            "median": round(statistics.median(vals), 4),
            "n": len(vals),
        }

    cut_vals = [
        float(r["metrics"]["cut_onset_delta_ms"])
        for r in records
        if r.get("metrics") and r["metrics"].get("cut_onset_delta_ms") is not None
    ]

    return {
        "count": n,
        "compile_rate": round(compile_ok / n, 4),
        "render_rate": round(render_ok / n, 4),
        "audio_health_rate": round(healthy_ok / n, 4),
        "zero_audio_leak_rate": round(guard_ok / n, 4),
        "has_thinking_rate": round(has_think / n, 4),
        "code_lines_mean": round(statistics.mean(len(r["strudel_code"].splitlines()) for r in records), 1),
        "thinking_words_mean": round(statistics.mean(len(r["thinking"].split()) for r in records), 1),
        "ngram3_diversity": compute_strudel_ngram_diversity(
            [r["strudel_code"] for r in records if r["compile_valid"]]
        ),
        "composite_vs_ref": _agg("composite_score"),
        "chroma_vs_ref": _agg("chroma_cosine_aligned"),
        "onset_corr_vs_ref": _agg("onset_env_corr"),
        "bpm_err_pct_vs_ref": _agg("bpm_error_pct"),
        "clap_text_sim": _agg("clap_text_sim"),
        "visual_audio_sim": _agg("visual_audio_sim"),
        "audiobox_ce": _agg("audiobox_ce"),
        "audiobox_pq": _agg("audiobox_pq"),
        "cut_sync_median_ms": round(statistics.median(cut_vals), 1) if cut_vals else None,
        "cut_sync_pass_rate": round(sum(1 for x in cut_vals if x <= 250.0) / len(cut_vals), 4)
        if cut_vals
        else None,
    }


def score_and_finalize_frozen_eval(
    cfg: dict[str, Any],
    *,
    run_name: str,
    model_label: str,
    generations: list[dict[str, Any]],
    out_dir: Path,
    adapter_path: str | None = None,
    use_neural_scorers: bool | None = None,
    extra_metadata: dict[str, Any] | None = None,
    archive_to_hf: bool = True,
) -> dict[str, Any]:
    """Render Strudel outputs, compute DSP + neural metrics, write predictions/summary, log to W&B & HF."""
    data_root = Path(cfg["paths"]["data_root"])
    hf_repo = cfg["paths"].get("hf_dataset_repo")
    ecfg = cfg["eval"]

    out_dir.mkdir(parents=True, exist_ok=True)
    base_data_cfg = load_base_config()
    ver_cfg = base_data_cfg["verification"]
    audio_cfg = base_data_cfg["audio"]

    asset_cache = Path(cfg["paths"]["strudel_asset_cache"])
    keep_wavs = bool(ecfg.get("keep_rendered_wavs", False))
    wav_root = out_dir / "rendered_wavs" if keep_wavs else Path(tempfile.mkdtemp(prefix="tunevlm-eval-wavs-"))
    wav_root.mkdir(parents=True, exist_ok=True)
    render_timeout = float(ecfg.get("render_timeout_sec", 90.0))

    def _score_one(item: dict[str, Any]) -> dict[str, Any]:
        row = item["row"]
        ref = item["ref"]
        ex_id = str(row["example_id"])
        modality = str(row["modality"])
        thinking = item.get("thinking", "")
        code = item.get("strudel_code", "")
        dur = float(row.get("duration_sec") or 24.0)

        guard = evaluate_guardrails(thinking, complementary_text=None, enforce_non_visual=False)
        wav_out = wav_root / f"{ex_id}.wav"
        r_res = render_strudel_wav(
            code,
            wav_out,
            asset_cache,
            seconds=min(35.0, max(16.0, dur)),
            timeout_sec=render_timeout,
        )

        compile_valid = bool(r_res.verification and r_res.verification.valid)
        render_valid = bool(r_res.valid and wav_out.is_file())
        audio_healthy = bool(
            render_valid
            and (r_res.rms_dbfs is not None and r_res.rms_dbfs >= -38.0)
            and (r_res.peak_dbfs is not None and r_res.peak_dbfs <= -0.05)
            and (r_res.silence_ratio is not None and r_res.silence_ratio <= 0.30)
        )

        metrics_dict: dict[str, Any] = {
            "rms_dbfs": r_res.rms_dbfs,
            "peak_dbfs": r_res.peak_dbfs,
            "silence_ratio": r_res.silence_ratio,
        }

        if render_valid:
            ref_audio_rel = ref.get("reference_audio_path")
            ref_audio = (
                resolve_media_path(ref_audio_rel, data_root=data_root, hf_dataset_repo=hf_repo)
                if ref_audio_rel
                else None
            )
            cuts = [SceneCut.model_validate(c) for c in (row.get("scene_cuts") or [])]
            try:
                dsp = compute_dsp_diff_metrics(
                    ref_audio,
                    wav_out,
                    scene_cuts=cuts or None,
                    render_stats={
                        "rms_dbfs": r_res.rms_dbfs,
                        "peak_dbfs": r_res.peak_dbfs,
                        "clip_ratio": r_res.clip_ratio,
                        "silence_ratio": r_res.silence_ratio,
                    },
                )
                has_ref = bool(ref_audio and ref_audio.is_file())
                dsp = score_and_gate_metrics(
                    dsp,
                    ver_cfg,
                    audio_cfg,
                    has_reference_audio=has_ref,
                    has_scene_cuts=bool(cuts),
                )
                metrics_dict = dsp.model_dump()
                if not has_ref:
                    metrics_dict["composite_score"] = None
            except Exception as exc:
                metrics_dict["diff_error"] = str(exc)

        rec: dict[str, Any] = {
            "example_id": ex_id,
            "sample_id": row.get("sample_id"),
            "modality": modality,
            "source": ref.get("source") or row.get("slice_name"),
            "prompt_style": row.get("prompt_style"),
            "compile_valid": compile_valid,
            "render_valid": render_valid,
            "audio_healthy": audio_healthy,
            "render_error": r_res.error,
            "guardrails_passed": bool(guard.passed),
            "audio_leak_hits": list(guard.audio_leak_hits),
            "thinking": thinking,
            "strudel_code": code,
            "wav_path": str(wav_out) if render_valid else None,
            "metrics": metrics_dict,
        }
        if item.get("api_error"):
            rec["api_error"] = item["api_error"]
        if item.get("usage"):
            rec["usage"] = item["usage"]
        return rec

    workers = max(1, int(ecfg.get("render_workers", 6)))
    scored: list[dict[str, Any]] = []
    print(f"[eval] Rendering & verifying {len(generations)} Strudel outputs ({workers} Node workers)...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_score_one, g) for g in generations]
        for fut in as_completed(futs):
            scored.append(fut.result())

    # Optional GPU neural scoring (LAION-CLAP, EmbeddingGemma-2 multi-frame visual-audio, Audiobox Aesthetics)
    want_neural = (
        bool(ecfg.get("use_neural_scorers", True)) if use_neural_scorers is None else bool(use_neural_scorers)
    )
    if want_neural:
        from tunevlm.train.formatting import _subsample_indices
        from tunevlm.train.rewards import MultimodalRewardScorer, is_minimal_visual_prompt

        neural = MultimodalRewardScorer(enable_neural=True, offload_to_cpu=False, fail_fast=False)
        row_by_id = {str(g["row"]["example_id"]): g["row"] for g in generations}
        valid_recs = [rec for rec in scored if rec["render_valid"] and rec["wav_path"]]
        batch_items: list[dict[str, Any]] = []
        for rec in valid_recs:
            row = row_by_id[rec["example_id"]]
            user_prompt = str((row.get("messages") or [{}])[0].get("content") or "")
            vpaths: list[Path] = []
            if row.get("images"):
                ip = resolve_media_path(row["images"][0], data_root=data_root, hf_dataset_repo=hf_repo)
                if ip is not None:
                    vpaths.append(ip)
            elif row.get("video_frames"):
                frames = [f for f in row["video_frames"] if f]
                for fi in _subsample_indices(len(frames), 6):
                    fp = resolve_media_path(frames[fi], data_root=data_root, hf_dataset_repo=hf_repo)
                    if fp is not None:
                        vpaths.append(fp)
            batch_items.append(
                {
                    "wav_path": Path(rec["wav_path"]),
                    "prompt_text": user_prompt,
                    "visual_paths": vpaths,
                    "skip_clap": rec["modality"] in ("image", "video") and is_minimal_visual_prompt(user_prompt),
                }
            )
        neural_scores = neural.score_batch_neural(batch_items)
        for rec, ns in zip(valid_recs, neural_scores):
            rec["metrics"].update(ns)

    if not keep_wavs:
        shutil.rmtree(wav_root, ignore_errors=True)
        for rec in scored:
            rec["wav_path"] = None

    scored.sort(key=lambda r: r["example_id"])
    by_mod: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored:
        by_mod[r["modality"]].append(r)

    summary: dict[str, Any] = {
        "run_name": run_name,
        "model_path": model_label,
        "adapter_path": adapter_path,
        **(extra_metadata or {}),
        "overall": _summarize_group(scored),
        "by_modality": {m: _summarize_group(by_mod[m]) for m in sorted(by_mod)},
    }

    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for r in scored:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Log metrics to W&B and archive eval_summary.json + predictions.jsonl to HF dataset repo
    log_eval_summary_to_wandb(cfg, run_name=run_name, summary=summary)
    if archive_to_hf:
        archived = push_eval_results_to_hf(cfg, run_name=run_name, out_dir=out_dir)
        if archived:
            summary["hf_eval_archive"] = archived
            (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _load_raw_generations_cache(raw_cache_path: Path) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if not raw_cache_path.is_file():
        return cached
    for line in raw_cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("example_id"):
            cached[str(rec["example_id"])] = rec
    return cached


def _generate_hf_batch(
    model: Any,
    processor: Any,
    batch_rows: list[dict[str, Any]],
    *,
    cfg: dict[str, Any],
    gen_kwargs: dict[str, Any],
    enable_thinking: bool,
) -> list[tuple[dict[str, Any], str, int]]:
    import torch

    data_root = Path(cfg["paths"]["data_root"])
    hf_repo = cfg["paths"].get("hf_dataset_repo")
    vcfg = cfg.get("video", {})
    msgs_list = [
        example_to_gemma4_messages(
            r,
            data_root=data_root,
            system_prompt=cfg.get("system_prompt", ""),
            prefer_mp4=bool(vcfg.get("prefer_mp4", False)),
            max_video_frames=int(vcfg.get("max_frames", 24)),
            include_target_assistant=False,
            hf_dataset_repo=hf_repo,
        )
        for r in batch_rows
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
    with torch.inference_mode():
        out_ids = model.generate(**inputs, **gen_kwargs)

    out_pairs: list[tuple[dict[str, Any], str, int]] = []
    for i, r in enumerate(batch_rows):
        new_toks = out_ids[i][in_len:]
        out_pairs.append((r, processor.decode(new_toks, skip_special_tokens=False), int(new_toks.numel())))
    return out_pairs


def _generate_hf_batch_safe(
    model: Any,
    processor: Any,
    batch_rows: list[dict[str, Any]],
    *,
    cfg: dict[str, Any],
    gen_kwargs: dict[str, Any],
    enable_thinking: bool,
) -> list[tuple[dict[str, Any], str, int]]:
    import torch

    try:
        return _generate_hf_batch(
            model, processor, batch_rows, cfg=cfg, gen_kwargs=gen_kwargs, enable_thinking=enable_thinking
        )
    except Exception as exc:
        if len(batch_rows) == 1:
            raise
        print(
            f"[eval] Batch of {len(batch_rows)} failed ({type(exc).__name__}: {exc}); splitting...",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mid = len(batch_rows) // 2
        left = _generate_hf_batch_safe(
            model, processor, batch_rows[:mid], cfg=cfg, gen_kwargs=gen_kwargs, enable_thinking=enable_thinking
        )
        right = _generate_hf_batch_safe(
            model, processor, batch_rows[mid:], cfg=cfg, gen_kwargs=gen_kwargs, enable_thinking=enable_thinking
        )
        return left + right


def _generate_pending_hf_rows(
    model: Any,
    processor: Any,
    pending_rows: list[dict[str, Any]],
    *,
    total_rows: int,
    cached_by_id: dict[str, dict[str, Any]],
    raw_cache_path: Path,
    cfg: dict[str, Any],
    on_progress_save: Callable[[], None] | None,
) -> None:
    ecfg = cfg["eval"]
    max_new_tokens = int(ecfg.get("max_new_tokens", 16384))
    text_bs = max(1, int(ecfg.get("batch_size", 8)))
    video_bs = max(1, int(ecfg.get("video_batch_size", 4)))
    temp = float(ecfg.get("temperature", 0.6))
    enable_thinking = bool(cfg["model"].get("enable_thinking", True))

    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None and processor.tokenizer.eos_token_id is not None:
            processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": bool(ecfg.get("do_sample", True)) and temp > 0,
        "use_cache": True,
    }
    if gen_kwargs["do_sample"]:
        gen_kwargs.update(
            {"temperature": temp, "top_p": float(ecfg.get("top_p", 0.95)), "top_k": int(ecfg.get("top_k", 64))}
        )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pending_rows:
        grouped[str(row.get("modality", "text"))].append(row)

    completed = len(cached_by_id)
    since_commit = 0
    with raw_cache_path.open("a", encoding="utf-8") as cache_fh:
        for mod_name in ("text", "edit", "image", "video"):
            mod_rows = grouped.get(mod_name, [])
            if not mod_rows:
                continue
            bs = video_bs if mod_name == "video" else text_bs
            for start in range(0, len(mod_rows), bs):
                chunk = mod_rows[start : start + bs]
                t0 = time.perf_counter()
                pairs = _generate_hf_batch_safe(
                    model, processor, chunk, cfg=cfg, gen_kwargs=gen_kwargs, enable_thinking=enable_thinking
                )
                dt = max(time.perf_counter() - t0, 1e-3)
                tot_toks = sum(nt for _, _, nt in pairs)
                for row, raw_out, nt in pairs:
                    thinking, code = parse_gemma4_output(raw_out)
                    rec = {
                        "example_id": str(row["example_id"]),
                        "modality": mod_name,
                        "raw_output": raw_out,
                        "thinking": thinking,
                        "strudel_code": code,
                        "new_tokens": nt,
                    }
                    cached_by_id[rec["example_id"]] = rec
                    cache_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cache_fh.flush()
                completed += len(pairs)
                since_commit += len(pairs)
                print(
                    f"[eval] [{mod_name}] {completed}/{total_rows} | batch={len(pairs)} in {dt:.1f}s "
                    f"| avg_tok={tot_toks / len(pairs):.0f} | agg={tot_toks / dt:.1f} tok/s",
                    flush=True,
                )
                if on_progress_save is not None and since_commit >= 24:
                    on_progress_save()
                    since_commit = 0
            if on_progress_save is not None and since_commit > 0:
                on_progress_save()
                since_commit = 0
    if on_progress_save is not None:
        on_progress_save()


def run_frozen_eval(
    cfg: dict[str, Any],
    *,
    run_name: str,
    model_path: str | None = None,
    adapter_path: str | None = None,
    modalities: list[str] | None = None,
    limit: int | None = None,
    use_neural_scorers: bool | None = None,
    dry_run: bool = False,
    on_model_loaded: Callable[[], None] | None = None,
    on_progress_save: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint on `packed/eval_frozen.jsonl` against `packed/eval_frozen_references.jsonl`."""
    data_root = Path(cfg["paths"]["data_root"])
    hf_repo = cfg["paths"].get("hf_dataset_repo")
    ecfg = cfg["eval"]
    vcfg = cfg.get("video", {})

    eval_jsonl = data_root / cfg["eval_file"]
    ref_jsonl = data_root / cfg["references_file"]
    if not eval_jsonl.is_file():
        raise FileNotFoundError(f"Missing frozen eval split: {eval_jsonl}")

    mods = modalities or list(ecfg.get("modalities", ["text", "edit", "image", "video"]))
    rows = load_packed_jsonl(eval_jsonl, modalities=mods, limit=limit)
    refs_by_id: dict[str, dict[str, Any]] = {}
    if ref_jsonl.is_file():
        for r in load_packed_jsonl(ref_jsonl):
            refs_by_id[str(r["example_id"])] = r

    out_dir = Path(cfg["paths"]["results_dir"]) / run_name
    mod_counts = dict(Counter(r.get("modality") for r in rows))

    if dry_run:
        preview = []
        seen_mods: set[str] = set()
        for r in rows:
            m = str(r.get("modality", ""))
            if m in seen_mods and len(preview) >= 8:
                continue
            msgs = example_to_gemma4_messages(
                r,
                data_root=data_root,
                system_prompt=cfg.get("system_prompt", ""),
                prefer_mp4=bool(vcfg.get("prefer_mp4", True)),
                max_video_frames=int(vcfg.get("max_frames", 24)),
                include_target_assistant=False,
                hf_dataset_repo=hf_repo,
            )
            seen_mods.add(m)
            preview.append({"example_id": r["example_id"], "modality": m, "prompt_turns": len(msgs)})
        return {
            "dry_run": True,
            "run_name": run_name,
            "model_path": model_path or cfg["model"]["base_model_id"],
            "adapter_path": adapter_path,
            "total_eval_rows": len(rows),
            "references_loaded": len(refs_by_id),
            "modality_counts": mod_counts,
            "output_dir": str(out_dir),
            "preview": preview,
        }

    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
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

    # 1. Left-padded batched GPU generation grouped by modality (resumable via raw_generations.jsonl)
    raw_cache_path = out_dir / "raw_generations.jsonl"
    cached_by_id = _load_raw_generations_cache(raw_cache_path)
    pending_rows = [r for r in rows if str(r["example_id"]) not in cached_by_id]
    print(
        f"[eval] Running Gemma 4 inference on {len(rows)} frozen benchmark samples "
        f"({mod_counts}, {len(cached_by_id)} cached, {len(pending_rows)} pending)...",
        flush=True,
    )
    if pending_rows:
        _generate_pending_hf_rows(
            model,
            processor,
            pending_rows,
            total_rows=len(rows),
            cached_by_id=cached_by_id,
            raw_cache_path=raw_cache_path,
            cfg=cfg,
            on_progress_save=on_progress_save,
        )

    generations = [
        {
            "row": row,
            "ref": refs_by_id.get(str(row["example_id"]), {}),
            "raw_output": cached_by_id[str(row["example_id"])]["raw_output"],
            "thinking": cached_by_id[str(row["example_id"])]["thinking"],
            "strudel_code": cached_by_id[str(row["example_id"])]["strudel_code"],
        }
        for row in rows
    ]

    # Free LLM VRAM before loading neural audio/visual scorers
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return score_and_finalize_frozen_eval(
        cfg,
        run_name=run_name,
        model_label=model_path or cfg["model"]["base_model_id"],
        generations=generations,
        out_dir=out_dir,
        adapter_path=adapter_path,
        use_neural_scorers=use_neural_scorers,
        archive_to_hf=(limit is None),
    )


def score_frozen_from_cache(
    cfg: dict[str, Any],
    *,
    run_name: str,
    model_path: str | None = None,
    adapter_path: str | None = None,
    modalities: list[str] | None = None,
    limit: int | None = None,
    use_neural_scorers: bool | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render & score pre-generated `raw_generations.jsonl` (e.g. from vLLM) without loading the 12B LLM."""
    data_root = Path(cfg["paths"]["data_root"])
    ecfg = cfg["eval"]

    eval_jsonl = data_root / cfg["eval_file"]
    ref_jsonl = data_root / cfg["references_file"]
    if not eval_jsonl.is_file():
        raise FileNotFoundError(f"Missing frozen eval split: {eval_jsonl}")

    mods = modalities or list(ecfg.get("modalities", ["text", "edit", "image", "video"]))
    rows = load_packed_jsonl(eval_jsonl, modalities=mods, limit=limit)
    refs_by_id: dict[str, dict[str, Any]] = {}
    if ref_jsonl.is_file():
        for r in load_packed_jsonl(ref_jsonl):
            refs_by_id[str(r["example_id"])] = r

    out_dir = Path(cfg["paths"]["results_dir"]) / run_name
    raw_cache_path = out_dir / "raw_generations.jsonl"
    if not raw_cache_path.is_file():
        raise FileNotFoundError(f"Missing cached raw generations: {raw_cache_path}")

    cached_by_id: dict[str, dict[str, Any]] = {}
    for line in raw_cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("example_id"):
            cached_by_id[str(rec["example_id"])] = rec

    generations: list[dict[str, Any]] = []
    missing = 0
    for row in rows:
        ex_id = str(row["example_id"])
        rec = cached_by_id.get(ex_id)
        if rec is None:
            missing += 1
            rec = {"raw_output": "", "thinking": "", "strudel_code": ""}
        generations.append(
            {
                "row": row,
                "ref": refs_by_id.get(ex_id, {}),
                "raw_output": rec.get("raw_output", ""),
                "thinking": rec.get("thinking", ""),
                "strudel_code": rec.get("strudel_code", ""),
            }
        )
    if missing:
        print(f"[eval-score] Warning: {missing}/{len(rows)} rows missing in {raw_cache_path}", flush=True)

    return score_and_finalize_frozen_eval(
        cfg,
        run_name=run_name,
        model_label=model_path or cfg["model"]["base_model_id"],
        generations=generations,
        out_dir=out_dir,
        adapter_path=adapter_path,
        use_neural_scorers=use_neural_scorers,
        extra_metadata=extra_metadata,
        archive_to_hf=(limit is None),
    )
