"""Deterministic Strudel AST/code mutator & real refinement-pair harvester for Stage 1B."""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any

from tunelm.data.common.config import (
    load_immutable_system_prefix,
    load_prompt_template,
    resolve_tier_value,
    stage_dir,
)
from tunelm.data.common.media_utils import write_manifest_parquet
from tunelm.data.common.refinement import load_candidates
from tunelm.data.common.schemas import SampleRecord, SourceItem, Wf1BResponse
from tunelm.strudel.verifier import StrudelVerifier


def mutate_strudel_code(code: str, category: str, rng: random.Random) -> tuple[str, str]:
    """Deterministically degrade a verified Strudel script into a realistic draft/buggy v1."""
    if category == "strip_form_mask":
        mutated = re.sub(r"\.mask\([^)]*\)", "", code)
        mutated = re.sub(r"\.when\([^)]*,[^)]*\)", "", mutated)
        if mutated != code:
            return (
                mutated,
                "Removed .mask()/.when() dynamic section transitions so the track loops flatly.",
            )

    if category == "harsh_filter_mix":
        mutated = re.sub(r"\.lpf\([^)]*\)", ".hpf(2400)", code, count=1)
        if mutated == code:
            mutated = code + "\n// harsh mix"
            mutated = re.sub(r"\.gain\(([^)]+)\)", ".gain(0.95)", code, count=2)
        return mutated, "Degraded frequency balance (harsh high-pass / over-pushed gains)."

    if category == "wrong_tempo":
        m = re.search(r"setcpm\(\s*([0-9.]+)\s*/\s*([0-9.]+)\s*\)", code)
        if m:
            bpm = float(m.group(1))
            factor = rng.choice([0.72, 1.32])
            new_bpm = round(bpm * factor, 1)
            mutated = code[: m.start()] + f"setcpm({new_bpm}/{m.group(2)})" + code[m.end() :]
            return mutated, f"Shifted tempo from {bpm} BPM to {new_bpm} BPM."

    if category == "thin_arrangement":
        lines = code.splitlines()
        track_idxs = [i for i, ln in enumerate(lines) if ln.strip().startswith("$:")]
        if len(track_idxs) >= 2:
            drop_i = track_idxs[-1]
            # Drop last $: statement block
            mutated = "\n".join(lines[:drop_i]).rstrip()
            if mutated:
                return (
                    mutated,
                    "Dropped a key melodic/bass/percussion layer leaving the arrangement sparse.",
                )

    # Default / syntax_or_sound_bug: introduce an authentic live-coding bug
    bug_choice = rng.choice(["unknown_sound", "unclosed_quote", "note_vs_n"])
    if bug_choice == "unknown_sound":
        mutated = re.sub(r'\.s\("([^"]+)"\)', '.s("super_rhodes_deluxe")', code, count=1)
        if mutated != code:
            return (
                mutated,
                "Replaced valid sound with an invalid sound name ('super_rhodes_deluxe').",
            )
    if bug_choice == "note_vs_n":
        mutated = re.sub(r'note\("([^"]+)"\)', r'note("\1', code, count=1)
        if mutated != code:
            return mutated, "Unclosed mini-notation string quote causing syntax error."
    return code.replace(
        "setcpm(", "setcpm_invalid(", 1
    ), "Misspelled tempo function name causing runtime error."


def prepare_stage_1b_edits(cfg: dict[str, Any]) -> dict[str, Any]:
    """Phase A for Stage 1B: harvest real Round 0->Fixed pairs + AST mutations from verified Stage 1A."""
    sdir = stage_dir(cfg)
    prep = cfg["sample_prep"]
    tier = cfg["tier"]
    target_n = resolve_tier_value(prep["target_pairs"], tier)

    src_dir = stage_dir(cfg, prep["source_stage"])
    src_records = load_candidates(src_dir)
    if not src_records:
        raise FileNotFoundError(
            f"Stage 1B requires completed Stage 1A candidates at {src_dir / 'candidates.jsonl'}."
        )

    verifier = StrudelVerifier(timeout_sec=10.0)
    items: list[SourceItem] = []

    # 1. Harvest authentic failure-to-fix pairs from Stage 1A refinement trajectories
    harvest_cap = int(round(target_n * float(prep.get("harvested_repair_share", 0.35))))
    for rec in sorted(src_records.values(), key=lambda r: r.sample_id):
        if len(items) >= harvest_cap:
            break
        if rec.status not in {"accepted", "accepted_floor"} or len(rec.attempt_history) < 2:
            continue
        best = rec.best_attempt
        first = rec.attempt_history[0]
        if not best or best.round_idx == 0 or not first.strudel_code.strip():
            continue
        if first.strudel_code.strip() == best.strudel_code.strip():
            continue
        items.append(
            SourceItem(
                sample_id=f"1b_harvest_{rec.sample_id}",
                stage_id="02_strudel_edits",
                source="harvested_refinement",
                seed_id=rec.seed_id,
                artist_id=rec.artist_id,
                license=rec.license,
                modality="edit",
                duration_sec=rec.duration_sec,
                extra={
                    "edit_category": "compile_repair"
                    if not first.compile_valid
                    else "audio_fidelity_polish",
                    "v1_code": first.strudel_code,
                    "v2_code": best.strudel_code,
                    "v1_error": first.verify_error or "",
                    "diff_summary": first.diagnostic_feedback,
                },
            )
        )

    # 2. Fill remaining quota with deterministic AST mutations of verified Stage 1A scripts
    rng = random.Random(42)
    weights = prep["ast_mutation_weights"]
    cats = list(weights.keys())
    probs = [float(weights[c]) for c in cats]
    accepted_1a = [
        r
        for r in sorted(src_records.values(), key=lambda x: x.sample_id)
        if r.status in {"accepted", "accepted_floor"}
        and r.best_attempt
        and r.best_attempt.strudel_code
    ]

    mut_idx = 0
    while len(items) < target_n and accepted_1a:
        rec = accepted_1a[mut_idx % len(accepted_1a)]
        mut_idx += 1
        cat = rng.choices(cats, weights=probs, k=1)[0]
        v2 = rec.best_attempt.strudel_code  # type: ignore[union-attr]
        v1, summary = mutate_strudel_code(v2, cat, rng)
        if v1.strip() == v2.strip():
            continue
        v1_check = verifier.verify(v1, cycles=8)
        items.append(
            SourceItem(
                sample_id=f"1b_ast_{mut_idx:05d}_{rec.sample_id}",
                stage_id="02_strudel_edits",
                source=f"ast_{cat}",
                seed_id=rec.seed_id,
                artist_id=rec.artist_id,
                license=rec.license,
                modality="edit",
                duration_sec=rec.duration_sec,
                extra={
                    "edit_category": cat,
                    "v1_code": v1,
                    "v2_code": v2,
                    "v1_error": "" if v1_check.valid else (v1_check.error or "verify_failed"),
                    "diff_summary": summary,
                },
            )
        )

    write_manifest_parquet(sdir / "manifest.parquet", items)
    return {
        "stage_id": "02_strudel_edits",
        "total_pairs": len(items),
        "harvested": sum(1 for x in items if x.source == "harvested_refinement"),
        "ast_mutated": sum(1 for x in items if x.source.startswith("ast_")),
    }


def build_stage_1b_request(
    record: SampleRecord,
    *,
    round_idx: int,
    cfg: dict[str, Any],
    data_root: Path,
) -> tuple[list[Path], str]:
    del round_idx, data_root
    tmpl = load_prompt_template(cfg, cfg["teacher_gen"]["task_prompt_file"])
    prompt = tmpl.format(
        v1_code=record.extra.get("v1_code", ""),
        v2_code=record.extra.get("v2_code", ""),
        edit_category=record.extra.get("edit_category", "arrangement_edit"),
        v1_error=record.extra.get("v1_error")
        or "None (compiles cleanly; musical/mix improvement needed)",
        diff_summary=record.extra.get("diff_summary", ""),
    )
    return [], prompt


def stage_1b_schema_and_prefix(cfg: dict[str, Any]) -> tuple[type[Wf1BResponse], str]:
    return Wf1BResponse, load_immutable_system_prefix(cfg)
