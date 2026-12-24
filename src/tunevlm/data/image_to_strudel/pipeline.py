"""Stage 2A (Image-to-Strudel) Phase B request builders for Gemini 4 distillation & audio refinement."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from tunevlm.data.common.config import (
    load_enrich_system_prefix,
    load_prompt_template,
    load_transcribe_system_prefix,
)
from tunevlm.data.common.midi_sheet import load_or_build_midi_sheet_block
from tunevlm.data.common.schemas import SampleRecord, WfBEnrichResponse

MINIMAL_IMAGE_PROMPTS = [
    "Score this image in Strudel.",
    "Write a Strudel composition that matches this image.",
    "Turn this scene into an evolving Strudel music piece.",
    "Compose instrumental Strudel music inspired by this photo.",
    "Create a Strudel soundtrack for this image.",
    "Match the atmosphere of this image with a Strudel script.",
    "Compose a full Strudel arrangement fitting this picture.",
    "Score this scene in Strudel code.",
]


def pick_complementary_style(sample_id: str, weights: dict[str, float]) -> str:
    rng = random.Random(sample_id)
    styles = list(weights.keys())
    probs = [float(weights[s]) for s in styles]
    return rng.choices(styles, weights=probs, k=1)[0]


def pick_minimal_image_prompt(sample_id: str) -> str:
    return random.Random(f"min_{sample_id}").choice(MINIMAL_IMAGE_PROMPTS)


def _format_list_or_str(val: Any) -> str:
    if isinstance(val, list):
        return ", ".join(str(x).strip() for x in val if str(x).strip())
    return str(val).strip() if val is not None else ""


def _build_image_metadata_block(record: SampleRecord) -> str:
    """Format rich Phase A Qwen2.5-VL visual + musical metadata for audio-only teacher generation."""
    mb = record.music_brief or {}
    lines: list[str] = []
    vis = _format_list_or_str(mb.get("image_summary"))
    if vis:
        lines.append(f"- **Visual Scene (what the student sees):** {vis}")
    genre = _format_list_or_str(mb.get("genre") or record.extra.get("genre_hint"))
    if genre:
        lines.append(f"- **Genre / Style Hint:** {genre}")
    mood = _format_list_or_str(mb.get("mood") or record.extra.get("emotion_label"))
    if mood:
        lines.append(f"- **Mood / Emotion:** {mood}")
    tempo_feel = _format_list_or_str(mb.get("tempo_feel"))
    if tempo_feel:
        lines.append(f"- **Visual Pacing / Tempo Feel:** {tempo_feel}")
    instruments = _format_list_or_str(mb.get("instruments"))
    if instruments:
        lines.append(f"- **Expected Instruments:** {instruments}")
    mprompt = _format_list_or_str(mb.get("music_prompt"))
    if mprompt:
        lines.append(f"- **Audio Synthesis Brief:** {mprompt}")
    if record.extra.get("scene_category"):
        lines.append(f"- **Scene Category:** {record.extra['scene_category']}")
    return "\n".join(lines) if lines else "- **Visual Scene:** realistic photograph"


def _build_image_style_hint_block(record: SampleRecord) -> str:
    """Compact audio-only genre/instrument hint for Call-1 transcription (no visual clutter)."""
    mb = record.music_brief or {}
    lines: list[str] = []
    genre = _format_list_or_str(mb.get("genre") or record.extra.get("genre_hint"))
    if genre:
        lines.append(f"- Genre: {genre}")
    mood = _format_list_or_str(mb.get("mood") or record.extra.get("emotion_label"))
    if mood:
        lines.append(f"- Mood: {mood}")
    instruments = _format_list_or_str(mb.get("instruments"))
    if instruments:
        lines.append(f"- Instruments hint: {instruments}")
    key_hint = _format_list_or_str(mb.get("key"))
    if key_hint:
        lines.append(f"- Key hint: {key_hint}")
    return "\n".join(lines) if lines else "- Genre: instrumental soundtrack"


def build_stage_2a_request(
    record: SampleRecord,
    *,
    round_idx: int,
    cfg: dict[str, Any],
    data_root: Path,
) -> tuple[list[Path], str]:
    """Build Call-1 free-form Audio->Strudel request for Stage 2A."""
    tcfg = cfg["teacher_gen"]
    assert record.audio_path, f"Missing audio on {record.sample_id}"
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
            est_bpm=record.extra.get("est_bpm") or 115.0,
            style_hint_block=_build_image_style_hint_block(record),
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


def stage_2a_schema_and_prefix(cfg: dict[str, Any]) -> tuple[None, str]:
    return None, load_transcribe_system_prefix(cfg)


def build_stage_2a_enrich_request(
    record: SampleRecord,
    *,
    cfg: dict[str, Any],
    data_root: Path,
) -> tuple[list[Path], str]:
    """Build Call-2 multimodal enrich request: Actual Image + Verified Strudel -> Visually-Grounded <think> + Complementary Text (ZERO audio)."""
    tcfg = cfg["teacher_gen"]
    best = record.best_attempt
    assert best and best.strudel_code, f"No verified strudel_code on {record.sample_id}"
    style = pick_complementary_style(record.sample_id, tcfg["complementary_style_weights"])
    bpm = (
        round(best.cpm * 4.0, 1)
        if best.cpm and best.cpm > 0
        else float(record.extra.get("est_bpm") or 115.0)
    )
    tmpl = load_prompt_template(cfg, tcfg.get("enrich_prompt_file", "wf_b_enrich.md"))
    prompt = tmpl.format(
        duration_sec=record.duration_sec,
        bpm=bpm,
        image_metadata_block=_build_image_metadata_block(record),
        strudel_code=best.strudel_code,
        complementary_style=style,
    )
    media: list[Path] = []
    if record.image_path:
        img_file = data_root / record.image_path
        if img_file.is_file():
            media.append(img_file)
    return media, prompt


def stage_2a_enrich_schema_and_prefix(cfg: dict[str, Any]) -> tuple[type[WfBEnrichResponse], str]:
    return WfBEnrichResponse, load_enrich_system_prefix(cfg)
