"""Stage 1A orchestrator: Phase A (real audio + Open T2M) and Phase B (Gemini 4 mini-batch + refinement)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from tunevlm.data.common.config import (
    data_root_path,
    load_enrich_system_prefix,
    load_prompt_template,
    load_transcribe_system_prefix,
    resolve_tier_value,
    stage_dir,
)
from tunevlm.data.common.media_utils import read_manifest_parquet, write_manifest_parquet
from tunevlm.data.common.midi_sheet import load_or_build_midi_sheet_block
from tunevlm.data.common.schemas import SampleRecord, SourceItem, WfAEnrichResponse
from tunevlm.data.text_to_strudel.acquire_fma import acquire_fma_tracks
from tunevlm.data.text_to_strudel.acquire_jamendo import acquire_jamendo_tracks
from tunevlm.data.text_to_strudel.acquire_slakh import acquire_slakh_tracks


def run_phase_a_real_audio(cfg: dict[str, Any]) -> dict[str, Any]:
    """Phase A (CPU): Acquire & smart-slice Slakh2100 + JamendoMaxCaps + FMA Large into manifest.parquet."""
    root = data_root_path(cfg)
    sdir = stage_dir(cfg)
    tier = cfg["tier"]
    prep = cfg["sample_prep"]
    total = resolve_tier_value(prep["target_tracks"], tier)
    shares = prep["source_shares"]
    slice_cfg = prep["smart_slice"]

    n_slakh = round(total * float(shares.get("slakh2100", 0.30)))
    n_jamendo = round(total * float(shares.get("jamendo_maxcaps", 0.20)))
    n_fma = round(total * float(shares.get("fma_large", 0.20)))

    manifest_path = sdir / "manifest.parquet"
    existing = read_manifest_parquet(manifest_path, SourceItem)
    by_id = {x.sample_id: x for x in existing}

    def _checkpoint(new_items: list[SourceItem]) -> None:
        if not new_items:
            return
        for item in new_items:
            by_id[item.sample_id] = item
        write_manifest_parquet(manifest_path, [by_id[k] for k in sorted(by_id.keys())])

    existing_by_source = {
        src: [x for x in existing if x.source == src]
        for src in ("slakh2100", "jamendo_maxcaps", "fma_large")
    }

    slakh_items = acquire_slakh_tracks(
        target_count=max(0, n_slakh - len(existing_by_source["slakh2100"])),
        stage_path=sdir,
        data_root=root,
        slakh_cfg=prep["slakh2100"],
        slice_cfg=slice_cfg,
    )
    _checkpoint(slakh_items)

    jamendo_items = acquire_jamendo_tracks(
        target_count=max(0, n_jamendo - len(existing_by_source["jamendo_maxcaps"])),
        stage_path=sdir,
        data_root=root,
        jamendo_cfg=prep["jamendo_maxcaps"],
        slice_cfg=slice_cfg,
    )
    _checkpoint(jamendo_items)

    fma_items = acquire_fma_tracks(
        target_count=max(0, n_fma - len(existing_by_source["fma_large"])),
        stage_path=sdir,
        data_root=root,
        fma_cfg=prep["fma_large"],
        slice_cfg=slice_cfg,
    )
    _checkpoint(fma_items)

    all_items = [by_id[k] for k in sorted(by_id.keys())]
    write_manifest_parquet(manifest_path, all_items)

    return {
        "stage_id": "01_text_to_strudel",
        "added_slakh": len(slakh_items),
        "added_jamendo": len(jamendo_items),
        "added_fma": len(fma_items),
        "total_manifest": len(all_items),
        "manifest_path": str(manifest_path),
    }


def assign_prompt_styles(sample_id: str, weights: dict[str, float], k: int = 3) -> list[str]:
    """Deterministically pick k distinct prompt styles per track following configured global weights."""
    rng = random.Random(sample_id)
    styles = list(weights.keys())
    probs = [float(weights[s]) for s in styles]
    chosen: list[str] = []
    avail_styles = list(styles)
    avail_probs = list(probs)
    for _ in range(min(k, len(styles))):
        picked = rng.choices(avail_styles, weights=avail_probs, k=1)[0]
        chosen.append(picked)
        idx = avail_styles.index(picked)
        avail_styles.pop(idx)
        avail_probs.pop(idx)
    return chosen


def build_stage_1a_request(
    record: SampleRecord,
    *,
    round_idx: int,
    cfg: dict[str, Any],
    data_root: Path,
) -> tuple[list[Path], str]:
    """Build Call-1 free-form audio-to-Strudel request (Round 0 or Audio-Guided Refinement Round r)."""
    tcfg = cfg["teacher_gen"]
    assert record.audio_path, f"Missing audio_path on {record.sample_id}"
    orig_wav = data_root / record.audio_path

    if round_idx == 0:
        tmpl = load_prompt_template(cfg, tcfg["task_prompt_file"])
        midi_sheet_block = (
            load_or_build_midi_sheet_block(record, data_root)
            if bool(cfg.get("teacher", {}).get("use_midi_guide", True))
            else ""
        )
        prompt = tmpl.format(
            duration_sec=record.duration_sec,
            est_bpm=record.extra.get("est_bpm") or 120.0,
            midi_sheet_block=midi_sheet_block,
        )
        return [orig_wav], prompt

    prev = record.attempt_history[-1]
    # Pure compile/syntax/AST failure: repair in text-only mode without resending audio
    if not prev.compile_valid:
        media: list[Path] = []
    else:
        media = [orig_wav]
        if prev.rendered_wav_path and (data_root / prev.rendered_wav_path).is_file():
            media.append(data_root / prev.rendered_wav_path)
    tmpl = load_prompt_template(cfg, tcfg["refine_prompt_file"])
    prompt = tmpl.format(
        round_idx=round_idx,
        max_rounds=int(tcfg.get("max_refinement_loops", 1)),
        prev_round_idx=prev.round_idx,
        duration_sec=record.duration_sec,
        previous_code=prev.strudel_code or "// (previous round failed before producing code)",
        diagnostics_block=prev.diagnostic_feedback,
    )
    return media, prompt


def stage_1a_schema_and_prefix(cfg: dict[str, Any]) -> tuple[None, str]:
    return None, load_transcribe_system_prefix(cfg)


def build_stage_1a_enrich_request(
    record: SampleRecord,
    *,
    cfg: dict[str, Any],
    data_root: Path,
) -> tuple[list[Path], str]:
    """Build Call-2 text-only request: Verified Strudel -> Student <think> + 3 User Prompts (ZERO audio)."""
    del data_root
    tcfg = cfg["teacher_gen"]
    best = record.best_attempt
    assert best and best.strudel_code, f"No verified strudel_code on {record.sample_id}"
    styles = assign_prompt_styles(
        record.sample_id,
        tcfg["prompt_style_weights"],
        k=int(tcfg.get("prompts_per_track", 3)),
    )
    assigned_block = "\n".join(f"- Prompt {i + 1}: style = `{s}`" for i, s in enumerate(styles))
    bpm = (
        round(best.cpm * 4.0, 1)
        if best.cpm and best.cpm > 0
        else float(record.extra.get("est_bpm") or 120.0)
    )
    tmpl = load_prompt_template(cfg, tcfg.get("enrich_prompt_file", "wf_a_enrich.md"))
    prompt = tmpl.format(
        duration_sec=record.duration_sec,
        bpm=bpm,
        strudel_code=best.strudel_code,
        num_prompts=len(styles),
        assigned_styles_block=assigned_block,
    )
    return [], prompt


def stage_1a_enrich_schema_and_prefix(cfg: dict[str, Any]) -> tuple[type[WfAEnrichResponse], str]:
    return WfAEnrichResponse, load_enrich_system_prefix(cfg)
