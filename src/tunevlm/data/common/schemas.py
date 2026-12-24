"""Unified Pydantic data contracts across all TuneVLM data stages."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class BaseRecord(BaseModel):
    model_config = ConfigDict(extra="allow")


# ==============================================================================
# Phase A: Acquired / Prepared Source Manifest Item
# ==============================================================================
class SceneCut(BaseRecord):
    cut_sec: float
    cut_type: str = "hard_cut"


class SourceItem(BaseRecord):
    sample_id: str
    stage_id: str
    source: str  # fma_large, slakh2100, jamendo_maxcaps, open_t2m, unsplash_lite, ...
    seed_id: str  # Canonical source ID for split isolation
    artist_id: str = ""  # Artist/creator ID for zero-overlap splits
    license: str = "unknown"
    modality: Literal["text", "edit", "image", "video", "rl"]
    duration_sec: float = 30.0
    est_bpm: float | None = None
    genre_hint: str = ""
    mood_tags: list[str] = Field(default_factory=list)
    emotion_label: str = ""
    scene_category: str = ""
    cluster_id: int | None = None
    # Relative paths inside data_root (kept compact, portable across Modal & local)
    audio_path: str | None = None  # Stripped before student packing!
    midi_path: str | None = None   # Step-0 MuScriptor-large MIDI (teacher-only, stripped before packing)
    midi_sheet_path: str | None = None  # Aligned Path B v2 MIDI text sheet (<sample_id>.txt)
    image_path: str | None = None
    video_path: str | None = None  # Optional raw/trimmed video ref
    frames_dir: str | None = None  # Directory of 1 FPS JPEGs
    frame_paths: list[str] = Field(default_factory=list)
    scene_cuts: list[SceneCut] = Field(default_factory=list)
    music_brief: dict[str, Any] = Field(default_factory=dict)  # VLM / T2M brief (Phase A)
    prep_metrics: dict[str, Any] = Field(
        default_factory=dict
    )  # Demucs ratio, EmbeddingGemma sim, slice bounds
    extra: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


# ==============================================================================
# Phase B: Generation, Audio Difference Metrics, Refinement & Cost Accounting
# ==============================================================================
class PromptVariant(BaseRecord):
    style: str  # simple_short, casual_conversational, vibe_poetic, detailed_producer, ...
    text: str


class TokenUsage(BaseRecord):
    prompt_tokens: int = 0
    cached_tokens: int = 0
    uncached_input_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0
    cache_hit_ratio: float = 0.0


class AudioDiffMetrics(BaseRecord):
    # Audio health
    rms_dbfs: float | None = None
    peak_dbfs: float | None = None
    clip_ratio: float | None = None
    silence_ratio: float | None = None
    # Rhythm & tempo
    ref_bpm: float | None = None
    rendered_bpm: float | None = None
    bpm_error_pct: float | None = None
    onset_env_corr: float | None = None
    # Arrangement dynamics
    energy_env_corr: float | None = None
    # Harmony
    chroma_cosine_mean: float | None = None
    chroma_cosine_aligned: float | None = None
    # Spectral balance (dB L1 delta across Sub/Low/Mid/High bands)
    band_energy_l1_db: float | None = None
    band_deltas_db: dict[str, float] = Field(default_factory=dict)
    # Semantic / neural audio-to-audio similarity
    clap_audio_sim: float | None = None
    mert_audio_sim: float | None = None
    # Cross-modal & cut sync
    clap_text_sim: float | None = None
    visual_audio_sim: float | None = None
    cut_onset_delta_ms: float | None = None
    cut_deltas_ms: list[float] = Field(default_factory=list)
    # Meta Audiobox Aesthetics
    audiobox_pq: float | None = None
    audiobox_ce: float | None = None
    audiobox_pc: float | None = None
    audiobox_cu: float | None = None
    # Composite fidelity score [0, 1] & gate booleans
    composite_score: float = 0.0
    passed_gates: bool = False
    failed_reasons: list[str] = Field(default_factory=list)


class GuardrailReport(BaseRecord):
    passed: bool = True
    audio_leak_hits: list[str] = Field(default_factory=list)
    visual_redundancy_hits: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class AttemptRecord(BaseRecord):
    round_idx: int
    mini_batch_id: str | None = None
    model: str
    execution_mode: Literal["batch", "realtime", "agy"] = "batch"
    thinking_level: str = "medium"
    compile_valid: bool = False
    verify_stage: str = ""
    verify_error: str | None = None
    cpm: float | None = None
    sounds: list[str] = Field(default_factory=list)
    has_form_modifiers: bool = False
    audio_analysis: dict[str, Any] | None = None  # Teacher-only ear transcription (stripped before packing)
    thinking: str = ""
    strudel_code: str = ""
    prompts: list[PromptVariant] = Field(default_factory=list)
    complementary_text: str | None = None
    rendered_wav_path: str | None = None  # Kept only for audit subset; otherwise None
    diff_metrics: AudioDiffMetrics | None = None
    guardrails: GuardrailReport = Field(default_factory=GuardrailReport)
    diagnostic_feedback: str = ""  # Feedback fed into the NEXT round
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)


class SampleRecord(BaseRecord):
    """Unified single-row provenance record written to stages/<stage>/candidates.jsonl."""

    sample_id: str
    stage_id: str
    slice_name: str
    modality: Literal["text", "edit", "image", "video", "rl"]
    source: str
    seed_id: str
    artist_id: str = ""
    license: str = "unknown"
    duration_sec: float = 30.0
    # Media & context references
    audio_path: str | None = None
    midi_path: str | None = None
    midi_sheet_path: str | None = None
    image_path: str | None = None
    video_path: str | None = None
    frames_dir: str | None = None
    frame_paths: list[str] = Field(default_factory=list)
    scene_cuts: list[SceneCut] = Field(default_factory=list)
    music_brief: dict[str, Any] = Field(default_factory=dict)
    prep_metrics: dict[str, Any] = Field(default_factory=dict)
    # Refinement trajectory & selected winner
    status: Literal["pending", "refining", "accepted", "accepted_floor", "rejected"] = "pending"
    best_round_idx: int | None = None
    best_composite_score: float = 0.0
    attempt_history: list[AttemptRecord] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)
    updated_at: str = Field(default_factory=utc_now_iso)

    @property
    def best_attempt(self) -> AttemptRecord | None:
        if self.best_round_idx is None:
            return self.attempt_history[-1] if self.attempt_history else None
        for att in self.attempt_history:
            if att.round_idx == self.best_round_idx:
                return att
        return self.attempt_history[-1] if self.attempt_history else None


class MiniBatchRecord(BaseRecord):
    mini_batch_id: str
    stage_id: str
    round_idx: int
    phase: Literal["transcribe", "enrich"] = "transcribe"
    freeform_code: bool = False
    model: str
    execution_mode: Literal["batch", "realtime", "agy"] = "batch"
    provider_job_name: str | None = None  # Gemini Batch API job resource name
    sample_ids: list[str] = Field(default_factory=list)
    status: Literal["created", "submitted", "running", "completed", "processed", "failed"] = (
        "created"
    )
    input_jsonl_path: str | None = None
    output_jsonl_path: str | None = None
    submitted_at: str | None = None
    completed_at: str | None = None
    cost_usd: float = 0.0
    error: str | None = None


class CostLedgerEntry(BaseRecord):
    timestamp: str = Field(default_factory=utc_now_iso)
    stage_id: str
    mini_batch_id: str
    sample_id: str
    round_idx: int
    model: str
    execution_mode: Literal["batch", "realtime", "agy"]
    usage: TokenUsage
    cost_usd: float


class QAReviewRecord(BaseRecord):
    sample_id: str
    stage_id: str
    verdict: Literal["unreviewed", "approved", "flagged", "rejected"] = "unreviewed"
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    updated_at: str = Field(default_factory=utc_now_iso)


# ==============================================================================
# Gemini Structured-Output Response Schemas (passed to response_json_schema)
# ==============================================================================
class AudioAnalysis(BaseModel):
    """Teacher-only structured audio transcription generated BEFORE strudel_code (stripped before student packing)."""

    tempo_and_meter: str
    key_and_progression: str
    audible_stems: list[str]
    groove_and_melody: str
    mix_and_space: str
    section_timeline: str


class WfAPromptItem(BaseModel):
    style: str
    text: str


class WfAResponse(BaseModel):
    audio_analysis: AudioAnalysis
    bpm: float
    key: str
    strudel_code: str
    thinking: str
    prompts: list[WfAPromptItem]


class Wf1BResponse(BaseModel):
    user_edit_request: str
    thinking: str


class WfBResponse(BaseModel):
    audio_analysis: AudioAnalysis
    bpm: float
    key: str
    strudel_code: str
    thinking: str
    complementary_text: str


class WfCResponse(BaseModel):
    audio_analysis: AudioAnalysis
    bpm: float
    key: str
    strudel_code: str
    thinking: str
    director_text: str


class WfAEnrichResponse(BaseModel):
    thinking: str
    prompts: list[WfAPromptItem]


class WfBEnrichResponse(BaseModel):
    thinking: str
    complementary_text: str


class WfCEnrichResponse(BaseModel):
    thinking: str
    director_text: str


class Wf3AResponse(BaseModel):
    normalized_prompt: str


# ==============================================================================
# Final Packed Gemma 4 12B Multimodal Training Row (Audio Stripped!)
# ==============================================================================
class StudentExample(BaseRecord):
    example_id: str
    sample_id: str
    stage_id: str
    slice_name: str
    split: Literal["train_stage1", "train_stage2", "rl_stage3", "eval_frozen"]
    modality: Literal["text", "edit", "image", "video", "rl"]
    seed_id: str
    artist_id: str = ""
    prompt_style: str = ""
    duration_sec: float = 30.0
    images: list[str] = Field(default_factory=list)
    video_path: str | None = None
    video_frames: list[str] = Field(default_factory=list)
    scene_cuts: list[SceneCut] = Field(default_factory=list)
    messages: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
