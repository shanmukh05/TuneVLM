"""Exact per-sample USD cost accounting, dry-run budget estimation, and cost ledger."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from tunevlm.data.common.schemas import CostLedgerEntry, TokenUsage


def parse_usage_metadata(raw_usage: Any) -> TokenUsage:
    """Extract token counts cleanly from google-genai usage_metadata (object or dict)."""
    if raw_usage is None:
        return TokenUsage()

    def _get(snake_name: str, camel_name: str, default: int = 0) -> int:
        if isinstance(raw_usage, dict):
            val = raw_usage.get(snake_name)
            if val is None:
                val = raw_usage.get(camel_name, default)
        else:
            val = getattr(raw_usage, snake_name, None)
            if val is None:
                val = getattr(raw_usage, camel_name, default)
        return int(val or 0)

    prompt = _get("prompt_token_count", "promptTokenCount")
    cached = _get("cached_content_token_count", "cachedContentTokenCount")
    uncached = max(0, prompt - cached)
    candidates = _get("candidates_token_count", "candidatesTokenCount")
    thoughts = _get("thoughts_token_count", "thoughtsTokenCount")
    total = _get("total_token_count", "totalTokenCount") or (prompt + candidates + thoughts)
    hit_ratio = round(cached / prompt, 4) if prompt > 0 else 0.0

    return TokenUsage(
        prompt_tokens=prompt,
        cached_tokens=cached,
        uncached_input_tokens=uncached,
        output_tokens=candidates,
        thoughts_tokens=thoughts,
        total_tokens=total,
        cache_hit_ratio=hit_ratio,
    )


def compute_cost_usd(
    usage: TokenUsage,
    *,
    model: str,
    execution_mode: str,
    pricing_cfg: dict[str, Any],
) -> float:
    """Compute exact USD cost using pricing.yaml (thinking tokens bill at output rate)."""
    models = pricing_cfg.get("models", {})
    if model not in models:
        raise KeyError(f"Model '{model}' missing from pricing.yaml (available: {list(models)})")
    mode_key = "batch" if execution_mode == "batch" else "standard"
    rates = models[model][mode_key]

    uncached_cost = (usage.uncached_input_tokens / 1_000_000.0) * float(rates["input_per_1m"])
    cached_cost = (usage.cached_tokens / 1_000_000.0) * float(rates["cached_input_per_1m"])
    billable_output = usage.output_tokens + usage.thoughts_tokens
    output_cost = (billable_output / 1_000_000.0) * float(rates["output_per_1m"])
    return round(uncached_cost + cached_cost + output_cost, 6)


def estimate_stage_dry_run_cost(
    *,
    num_samples: int,
    modality: str,
    avg_duration_sec: float,
    model: str,
    enrich_model: str | None = None,
    execution_mode: str,
    thinking_level: str,
    refine_thinking_level: str | None = None,
    max_refinement_loops: int,
    pricing_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Project expected USD spend before submitting any Gemini 4 API calls."""
    est = pricing_cfg["dry_run_estimates"]
    cached_tokens = int(est["cached_prefix_tokens"])
    audio_tok = int(avg_duration_sec * float(est["audio_tokens_per_sec"]))
    txt_tok = int(est["text_overhead_tokens"])

    if modality in {"text", "image", "video"}:
        # Stage 1A, 2A, and 2B send audio-only (+ compact text metadata/cuts + ~36.5K cached strudel_llms.txt)
        uncached_r0 = audio_tok + txt_tok
    else:
        # Stage 1B edits are text-only (v1_code + v2_code + diff summary, NO strudel_llms.txt)
        cached_tokens = 0
        uncached_r0 = int(est.get("edit_input_tokens", 3200))

    def _out_tok_for(level: str) -> int:
        if modality == "edit":
            return int(est.get("avg_output_tokens_edit", 380))
        return int(est["avg_output_tokens_medium"] if level == "medium" else est["avg_output_tokens_low"])

    out_tok_r0 = _out_tok_for(thinking_level)
    out_tok_ref = _out_tok_for(refine_thinking_level or thinking_level)

    u0 = TokenUsage(
        prompt_tokens=cached_tokens + uncached_r0,
        cached_tokens=cached_tokens,
        uncached_input_tokens=uncached_r0,
        output_tokens=out_tok_r0,
        total_tokens=cached_tokens + uncached_r0 + out_tok_r0,
        cache_hit_ratio=round(cached_tokens / (cached_tokens + uncached_r0), 4),
    )
    cost_r0_each = compute_cost_usd(
        u0, model=model, execution_mode=execution_mode, pricing_cfg=pricing_cfg
    )

    # Refinement rounds carry BOTH original audio AND rendered audio (~2x audio tokens)
    ref_rate = float(est["expected_refinement_rate"])
    uncached_ref = uncached_r0 + (audio_tok if modality in {"text", "image", "video"} else 0) + 400
    u_ref = TokenUsage(
        prompt_tokens=cached_tokens + uncached_ref,
        cached_tokens=cached_tokens,
        uncached_input_tokens=uncached_ref,
        output_tokens=out_tok_ref,
        total_tokens=cached_tokens + uncached_ref + out_tok_ref,
    )
    cost_ref_each = compute_cost_usd(
        u_ref, model=model, execution_mode=execution_mode, pricing_cfg=pricing_cfg
    )

    expected_ref_calls = 0.0
    for loop_i in range(1, max_refinement_loops + 1):
        expected_ref_calls += num_samples * (ref_rate**loop_i)

    r0_total = num_samples * cost_r0_each
    ref_total = expected_ref_calls * cost_ref_each

    # Call 2 (text-only Verified Strudel -> <think> + prompts, NO audio, NO strudel_llms.txt)
    resolved_enrich_model = enrich_model or model
    enrich_cost_each = 0.0
    enrich_total = 0.0
    if modality in {"text", "image", "video"}:
        e_in = int(est.get("enrich_input_tokens", 1600))
        e_out = int(est.get("enrich_output_tokens_low", 1100))
        u_en = TokenUsage(
            prompt_tokens=e_in,
            cached_tokens=0,
            uncached_input_tokens=e_in,
            output_tokens=e_out,
            total_tokens=e_in + e_out,
        )
        enrich_cost_each = compute_cost_usd(
            u_en, model=resolved_enrich_model, execution_mode=execution_mode, pricing_cfg=pricing_cfg
        )
        enrich_total = num_samples * enrich_cost_each

    grand_total = r0_total + ref_total + enrich_total

    return {
        "num_samples": num_samples,
        "modality": modality,
        "model": model,
        "enrich_model": resolved_enrich_model,
        "execution_mode": execution_mode,
        "avg_duration_sec": avg_duration_sec,
        "round0_cost_per_sample_usd": round(cost_r0_each, 5),
        "round0_total_usd": round(r0_total, 2),
        "expected_refinement_calls": round(expected_ref_calls, 1),
        "expected_refinement_total_usd": round(ref_total, 2),
        "enrich_cost_per_sample_usd": round(enrich_cost_each, 5),
        "enrich_total_usd": round(enrich_total, 2),
        "projected_total_usd": round(grand_total, 2),
    }


def append_cost_entries(ledger_path: Path, entries: list[CostLedgerEntry]) -> None:
    if not entries:
        return
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(entry.model_dump_json() + "\n")


def summarize_cost_ledger(ledger_path: Path) -> dict[str, Any]:
    if not ledger_path.is_file():
        return {"total_usd": 0.0, "total_calls": 0, "by_stage": {}, "by_model": {}, "by_round": {}}

    total_usd = 0.0
    total_calls = 0
    total_prompt = 0
    total_cached = 0
    total_output = 0
    by_stage: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"usd": 0.0, "calls": 0, "samples": set()}
    )
    by_model: dict[str, dict[str, Any]] = defaultdict(lambda: {"usd": 0.0, "calls": 0})
    by_round: dict[str, dict[str, Any]] = defaultdict(lambda: {"usd": 0.0, "calls": 0})

    with ledger_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            usd = float(row.get("cost_usd", 0.0))
            u = row.get("usage", {})
            total_usd += usd
            total_calls += 1
            total_prompt += int(u.get("prompt_tokens", 0))
            total_cached += int(u.get("cached_tokens", 0))
            total_output += int(u.get("output_tokens", 0)) + int(u.get("thoughts_tokens", 0))

            st = row.get("stage_id", "unknown")
            by_stage[st]["usd"] += usd
            by_stage[st]["calls"] += 1
            by_stage[st]["samples"].add(row.get("sample_id", ""))

            mod = f"{row.get('model', 'unknown')}:{row.get('execution_mode', 'batch')}"
            by_model[mod]["usd"] += usd
            by_model[mod]["calls"] += 1

            rd = f"round_{row.get('round_idx', 0)}"
            by_round[rd]["usd"] += usd
            by_round[rd]["calls"] += 1

    stage_clean = {
        k: {
            "usd": round(v["usd"], 4),
            "calls": v["calls"],
            "unique_samples": len(v["samples"]),
            "avg_usd_per_sample": round(v["usd"] / max(1, len(v["samples"])), 5),
        }
        for k, v in sorted(by_stage.items())
    }
    return {
        "total_usd": round(total_usd, 4),
        "total_calls": total_calls,
        "total_prompt_tokens": total_prompt,
        "total_cached_tokens": total_cached,
        "total_output_tokens": total_output,
        "avg_cache_hit_ratio": round(total_cached / max(1, total_prompt), 4),
        "by_stage": stage_clean,
        "by_model": {
            k: {"usd": round(v["usd"], 4), "calls": v["calls"]} for k, v in sorted(by_model.items())
        },
        "by_round": {
            k: {"usd": round(v["usd"], 4), "calls": v["calls"]} for k, v in sorted(by_round.items())
        },
    }
