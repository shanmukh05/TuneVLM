"""Deterministic Strudel AST/code mutator & real refinement-pair harvester for Stage 1B."""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any

from tunevlm.data.common.config import (
    load_enrich_system_prefix,
    load_prompt_template,
    resolve_tier_value,
    stage_dir,
)
from tunevlm.data.common.media_utils import write_manifest_parquet
from tunevlm.data.common.refinement import load_candidates
from tunevlm.data.common.schemas import SampleRecord, SourceItem, Wf1BResponse
from tunevlm.strudel.verifier import StrudelVerifier


def _find_balanced_call(code: str, func_name: str) -> list[tuple[int, int, str]]:
    """Find all `func_name(...)` balanced-paren call spans returning (start, end, inner_args)."""
    out: list[tuple[int, int, str]] = []
    for m in re.finditer(rf"\b{re.escape(func_name)}\s*\(", code):
        start = m.start()
        i = m.end()
        depth = 1
        in_q: str | None = None
        esc = False
        while i < len(code) and depth > 0:
            ch = code[i]
            if in_q is not None:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == in_q:
                    in_q = None
            elif ch in {"'", '"', "`"}:
                in_q = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            i += 1
        if depth == 0:
            out.append((start, i, code[m.end() : i - 1]))
    return out


def _split_top_level_args(arg_str: str) -> list[str]:
    """Split comma-separated JS arguments respecting quotes and (), [], {} nesting."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_q: str | None = None
    esc = False
    for ch in arg_str:
        if in_q is not None:
            buf.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_q:
                in_q = None
            continue
        if ch in {"'", '"', "`"}:
            in_q = ch
            buf.append(ch)
        elif ch in {"(", "[", "{"}:
            depth += 1
            buf.append(ch)
        elif ch in {")", "]", "}"}:
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def mutate_strudel_code(code: str, category: str, rng: random.Random) -> tuple[str, str]:
    """Deterministically degrade a verified Strudel script (both arrange/stack & $: styles) into a realistic v1."""
    if category == "strip_form_mask":
        mutated = re.sub(r"\.mask\([^)]*\)", "", code)
        mutated = re.sub(r"\.when\([^)]*,[^)]*\)", "", mutated)
        if mutated != code:
            return (
                mutated,
                "Removed .mask()/.when() dynamic section transitions so the track loops flatly.",
            )
        # Path B v2 style: collapse a multi-section arrange(...) call into a single static looped section
        arr_calls = _find_balanced_call(code, "arrange")
        candidates: list[tuple[int, int, str]] = []
        for s_i, e_i, inner in arr_calls:
            args = _split_top_level_args(inner)
            if len(args) >= 3:
                # Pick first non-silence [dur, pat] entry as a static loop
                for a in args:
                    a_s = a.strip()
                    if a_s.startswith("[") and a_s.endswith("]") and "silence" not in a_s:
                        pair = _split_top_level_args(a_s[1:-1])
                        if len(pair) == 2:
                            candidates.append((s_i, e_i, pair[1].strip()))
                            break
        if candidates:
            # Collapse 1–2 arrange() layers into flat repeating patterns
            chosen = rng.sample(candidates, k=min(2, len(candidates)))
            mutated = code
            for s_i, e_i, pat in sorted(chosen, key=lambda x: x[0], reverse=True):
                mutated = mutated[:s_i] + pat + mutated[e_i:]
            if mutated != code:
                return (
                    mutated,
                    "Collapsed multi-bar arrange() progression into a flat repeating loop without section evolution or breaks.",
                )

    if category == "harsh_filter_mix":
        mutated = re.sub(r"\.lpf\([^)]*\)", ".hpf(2400)", code, count=1)
        if mutated == code:
            mutated = re.sub(r"\.gain\(([^)]+)\)", ".gain(0.95)", code, count=2)
        if mutated != code:
            return mutated, "Degraded frequency balance (harsh high-pass / over-pushed gains)."

    if category == "wrong_tempo":
        m = re.search(r"setcpm\(\s*([0-9.]+)\s*/\s*([0-9.]+)\s*\)", code)
        if m:
            bpm = float(m.group(1))
            factor = rng.choice([0.72, 1.32])
            new_bpm = round(bpm * factor, 1)
            mutated = code[: m.start()] + f"setcpm({new_bpm}/{m.group(2)})" + code[m.end() :]
            return mutated, f"Shifted tempo from {bpm} BPM to {new_bpm} BPM."
        m2 = re.search(r"setcpm\(\s*([0-9.]+)\s*\)", code)
        if m2:
            cpm = float(m2.group(1))
            factor = rng.choice([0.72, 1.32])
            new_cpm = round(cpm * factor, 2)
            mutated = code[: m2.start()] + f"setcpm({new_cpm})" + code[m2.end() :]
            return mutated, f"Shifted tempo from {round(cpm * 4, 1)} BPM to {round(new_cpm * 4, 1)} BPM."

    if category == "thin_arrangement":
        # Path B v2 style: drop one layer from the final stack(a, b, c, ...) call
        stack_calls = _find_balanced_call(code, "stack")
        for s_i, e_i, inner in reversed(stack_calls):
            args = _split_top_level_args(inner)
            if len(args) >= 3:
                drop_idx = rng.randrange(len(args))
                dropped_name = args[drop_idx].strip()[:32]
                kept_args = [a for j, a in enumerate(args) if j != drop_idx]
                mutated = code[:s_i] + f"stack({', '.join(kept_args)})" + code[e_i:]
                if mutated != code:
                    return (
                        mutated,
                        f"Dropped layer '{dropped_name}' from stack(), leaving the arrangement noticeably thinner.",
                    )
        # Legacy $: style fallback
        lines = code.splitlines()
        track_idxs = [i for i, ln in enumerate(lines) if ln.strip().startswith("$:")]
        if len(track_idxs) >= 2:
            drop_i = track_idxs[-1]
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
                    "initial_prompt": (best.prompts[0].text if best.prompts else "Write a Strudel music script."),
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
                    "initial_prompt": (
                        rec.best_attempt.prompts[0].text
                        if (rec.best_attempt and rec.best_attempt.prompts)
                        else "Write a Strudel music script."
                    ),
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
    # Text-only diff -> user_edit_request + thinking (no code gen, NO 36k strudel_llms.txt!)
    return Wf1BResponse, load_enrich_system_prefix(cfg)
