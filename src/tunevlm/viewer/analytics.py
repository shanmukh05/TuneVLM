"""Stage analytics, histograms, refinement recovery lift, and unified Phase A/B sample loaders for Viewer."""

from __future__ import annotations

import difflib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from tunevlm.data.common.config import STAGE_CONFIG_MAP
from tunevlm.data.common.cost_tracker import summarize_cost_ledger
from tunevlm.data.common.media_utils import read_jsonl, read_manifest_parquet
from tunevlm.data.common.refinement import load_candidates
from tunevlm.data.common.schemas import QAReviewRecord, SourceItem

STAGE_LABELS = {
    "01_text_to_strudel": ("1A · Text", "text"),
    "02_strudel_edits": ("1B · Edits", "edit"),
    "03_image_to_strudel": ("2A · Image", "image"),
    "04_video_to_strudel": ("2B · Video", "video"),
    "06_rl_pool": ("3A · RL Pool", "rl"),
}


def load_qa_map(stage_path: Path) -> dict[str, QAReviewRecord]:
    out: dict[str, QAReviewRecord] = {}
    for rec in read_jsonl(stage_path / "qa_reviews.jsonl", QAReviewRecord):
        out[rec.sample_id] = rec
    return out


# Superseded SFT / GRPO eval runs hidden from the Viewer tabs (kept on disk for archival/ablations)
HIDDEN_EVAL_RUNS: frozenset[str] = frozenset(
    {
        "sft_stage2",
        "sft_stage2_v21",
        "grpo_stage3",
        "grpo_stage3_v21",
    }
)


def _discover_eval_runs(data_root: Path) -> list[str]:
    eval_root = data_root / "eval_results"
    if not eval_root.is_dir():
        return []
    return sorted(
        p.name
        for p in eval_root.iterdir()
        if p.is_dir() and p.name not in HIDDEN_EVAL_RUNS and (p / "predictions.jsonl").is_file()
    )


def _index_jsonl_by_id(path: Path, key: str = "example_id") -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get(key):
                out[str(rec[key])] = rec
    return out


def _eval_pred_status(pred: dict[str, Any]) -> str:
    if pred.get("audio_healthy"):
        return "accepted"
    if pred.get("render_valid"):
        return "accepted_floor"
    if pred.get("compile_valid"):
        return "refining"
    return "rejected"


def _extract_eval_prompt_and_gold(
    msgs: list[dict[str, Any]], modality: str
) -> tuple[str, str, str, str]:
    if not msgs:
        return "", "", "", ""
    gold_code = str(msgs[-1].get("content") or "") if msgs[-1].get("role") == "assistant" else ""
    gold_thinking = str(msgs[-1].get("thinking") or "") if msgs[-1].get("role") == "assistant" else ""
    if modality == "edit" and len(msgs) >= 3:
        prompt = f"[Initial] {msgs[0].get('content', '')}\n\n[Edit Instruction] {msgs[2].get('content', '')}"
        return prompt, str(msgs[1].get("content") or ""), gold_code, gold_thinking
    return str(msgs[0].get("content") or ""), "", gold_code, gold_thinking


def _find_eval_rendered_audio(data_root: Path, run_name: str, ex_id: str) -> str | None:
    """Locate a locally rendered eval audio file (MP3 preferred, WAV fallback) relative to data_root."""
    for folder in ("rendered_audio", "rendered_wavs"):
        for ext in (".mp3", ".wav"):
            rel = f"eval_results/{run_name}/{folder}/{ex_id}{ext}"
            if (data_root / rel).is_file():
                return rel
    return None


def _build_eval_attempts(
    pred: dict[str, Any],
    *,
    data_root: Path,
    run_name: str,
    modality: str,
    user_prompt: str,
    gold_code: str,
    gold_thinking: str,
) -> list[dict[str, Any]]:
    diag_parts = [
        f"{label}: {pred[key]}"
        for label, key in (("Render error", "render_error"), ("API error", "api_error"))
        if pred.get(key)
    ]
    if not diag_parts:
        diag_parts.append(
            f"compile_valid={pred.get('compile_valid')} | "
            f"render_valid={pred.get('render_valid')} | "
            f"audio_healthy={pred.get('audio_healthy')}"
        )
    rendered_rel = _find_eval_rendered_audio(data_root, run_name, str(pred["example_id"]))
    attempts: list[dict[str, Any]] = [
        {
            "round_idx": 0,
            "label": f"Model ({run_name})",
            "strudel_code": str(pred.get("strudel_code") or ""),
            "thinking": str(pred.get("thinking") or ""),
            "compile_valid": bool(pred.get("compile_valid")),
            "diff_metrics": dict(pred.get("metrics") or {}),
            "guardrails": {
                "passed": bool(pred.get("guardrails_passed", True)),
                "audio_leak_hits": list(pred.get("audio_leak_hits") or []),
            },
            "diagnostics": "\n".join(diag_parts),
            "prompts": [{"style": str(pred.get("prompt_style") or modality), "text": user_prompt}],
            "rendered_wav_path": rendered_rel,
        }
    ]
    if gold_code:
        attempts.append(
            {
                "round_idx": 1,
                "label": "Gold Reference",
                "strudel_code": gold_code,
                "thinking": gold_thinking,
                "compile_valid": True,
                "diff_metrics": {"passed_gates": True},
                "guardrails": {"passed": True, "audio_leak_hits": []},
                "diagnostics": "Teacher-verified gold reference Strudel script from packed/eval_frozen.jsonl",
                "prompts": [],
                "rendered_wav_path": None,
            }
        )
    return attempts


def _build_eval_record(
    pred: dict[str, Any],
    *,
    data_root: Path,
    run_name: str,
    row: dict[str, Any],
    ref: dict[str, Any],
    qa: QAReviewRecord | None,
) -> dict[str, Any]:
    ex_id = str(pred["example_id"])
    modality = str(pred.get("modality") or row.get("modality") or "text")
    src_name = str(pred.get("source") or ref.get("source") or row.get("slice_name") or "eval")
    user_prompt, v1_code, gold_code, gold_thinking = _extract_eval_prompt_and_gold(
        list(row.get("messages") or []), modality
    )
    metrics = dict(pred.get("metrics") or {})
    comp = metrics.get("composite_score")
    images = [p for p in (row.get("images") or []) if p]
    frames = [p for p in (row.get("video_frames") or []) if p]
    extra: dict[str, Any] = {
        "eval_run": run_name,
        "compile_valid": bool(pred.get("compile_valid")),
        "render_valid": bool(pred.get("render_valid")),
        "audio_healthy": bool(pred.get("audio_healthy")),
        "render_error": pred.get("render_error") or "",
        "prompt_style": pred.get("prompt_style") or "",
    }
    if modality == "edit":
        extra["v1_code"] = v1_code
        extra["v2_code"] = str(pred.get("strudel_code") or "")
    return {
        "sample_id": ex_id,
        "stage_id": f"eval__{run_name}",
        "phase": "phase_b_generated",
        "modality": modality,
        "source": f"{modality}:{src_name}",
        "seed_id": str(pred.get("sample_id") or ex_id),
        "artist_id": str(ref.get("artist_id") or ""),
        "license": "",
        "duration_sec": float(row.get("duration_sec") or 24.0),
        "est_bpm": metrics.get("gen_bpm") or metrics.get("ref_bpm"),
        "genre_hint": modality,
        "emotion_label": "",
        "scene_category": "",
        "cluster_id": None,
        "audio_path": ref.get("reference_audio_path"),
        "image_path": images[0] if images else None,
        "frames_dir": None,
        "frame_paths": frames,
        "scene_cuts": list(row.get("scene_cuts") or []),
        "music_brief": user_prompt,
        "prep_metrics": {},
        "extra": extra,
        "status": _eval_pred_status(pred),
        "best_round_idx": 0,
        "best_composite_score": float(comp) if comp is not None else None,
        "attempt_history": _build_eval_attempts(
            pred,
            data_root=data_root,
            run_name=run_name,
            modality=modality,
            user_prompt=user_prompt,
            gold_code=gold_code,
            gold_thinking=gold_thinking,
        ),
        "total_cost_usd": 0.0,
        "total_tokens": 0,
        "qa": qa.model_dump() if qa else {"verdict": "unreviewed", "tags": [], "notes": ""},
    }


def _load_eval_run_records(data_root: Path, run_name: str) -> list[dict[str, Any]]:
    """Load a downloaded frozen eval run joined with packed eval inputs & references for QA Studio."""
    eval_dir = data_root / "eval_results" / run_name
    preds_path = eval_dir / "predictions.jsonl"
    if not preds_path.is_file():
        return []

    rows_by_id = _index_jsonl_by_id(data_root / "packed" / "eval_frozen.jsonl")
    refs_by_id = _index_jsonl_by_id(data_root / "packed" / "eval_frozen_references.jsonl")
    qa_map = load_qa_map(eval_dir)

    out = [
        _build_eval_record(
            pred,
            data_root=data_root,
            run_name=run_name,
            row=rows_by_id.get(str(pred["example_id"]), {}),
            ref=refs_by_id.get(str(pred["example_id"]), {}),
            qa=qa_map.get(str(pred["example_id"])),
        )
        for pred in (json.loads(line) for line in preds_path.read_text(encoding="utf-8").splitlines() if line.strip())
    ]
    return sorted(out, key=lambda r: r["sample_id"])


def load_stage_unified_records(data_root: Path, stage_id: str) -> list[dict[str, Any]]:
    """Load Phase B candidates.jsonl merged with Phase A manifest.parquet (or downloaded eval runs)."""
    if stage_id.startswith("eval__"):
        return _load_eval_run_records(data_root, stage_id[len("eval__") :])

    sdir = data_root / "stages" / stage_id
    candidates = load_candidates(sdir)
    manifest = read_manifest_parquet(sdir / "manifest.parquet", SourceItem)
    qa_map = load_qa_map(sdir)

    unified: dict[str, dict[str, Any]] = {}

    # Seed from Phase A manifest first (works even before any Gemini run!)
    for item in manifest:
        qa = qa_map.get(item.sample_id)
        unified[item.sample_id] = {
            "sample_id": item.sample_id,
            "stage_id": stage_id,
            "phase": "phase_a_sample",
            "modality": item.modality,
            "source": item.source,
            "seed_id": item.seed_id,
            "artist_id": item.artist_id,
            "license": item.license,
            "duration_sec": item.duration_sec,
            "est_bpm": item.est_bpm,
            "genre_hint": item.genre_hint,
            "emotion_label": item.emotion_label,
            "scene_category": item.scene_category,
            "cluster_id": item.cluster_id,
            "audio_path": item.audio_path,
            "image_path": item.image_path,
            "frames_dir": item.frames_dir,
            "frame_paths": item.frame_paths,
            "scene_cuts": [c.model_dump() for c in item.scene_cuts],
            "music_brief": item.music_brief,
            "prep_metrics": item.prep_metrics,
            "extra": item.extra,
            "status": "prepared",
            "best_round_idx": None,
            "best_composite_score": None,
            "attempt_history": [],
            "total_cost_usd": 0.0,
            "total_tokens": 0,
            "qa": qa.model_dump() if qa else {"verdict": "unreviewed", "tags": [], "notes": ""},
        }

    # Overlay Phase B candidates (if Gemini generation has run)
    for sid, rec in candidates.items():
        qa = qa_map.get(sid)
        base = unified.get(sid, {})
        d = rec.model_dump()
        d["phase"] = "phase_b_generated"
        d["est_bpm"] = rec.extra.get("est_bpm", base.get("est_bpm"))
        d["genre_hint"] = rec.extra.get("genre_hint", base.get("genre_hint", ""))
        d["emotion_label"] = rec.extra.get("emotion_label", base.get("emotion_label", ""))
        d["scene_category"] = rec.extra.get("scene_category", base.get("scene_category", ""))
        d["cluster_id"] = rec.extra.get("cluster_id", base.get("cluster_id"))
        d["qa"] = qa.model_dump() if qa else {"verdict": "unreviewed", "tags": [], "notes": ""}
        unified[sid] = d

    return [unified[k] for k in sorted(unified.keys())]


def build_histogram(
    values: list[float], *, bins: int = 10, lo: float | None = None, hi: float | None = None
) -> list[dict[str, Any]]:
    if not values:
        return []
    mn = float(min(values)) if lo is None else lo
    mx = float(max(values)) if hi is None else hi
    if mx <= mn:
        mx = mn + 1.0
    step = (mx - mn) / bins
    counts = [0] * bins
    for v in values:
        idx = int((v - mn) / step)
        idx = max(0, min(bins - 1, idx))
        counts[idx] += 1
    return [
        {
            "lo": round(mn + i * step, 3),
            "hi": round(mn + (i + 1) * step, 3),
            "count": counts[i],
        }
        for i in range(bins)
    ]


def compute_code_diff(code_a: str, code_b: str) -> list[dict[str, Any]]:
    """Compute structured unified line diff for UI side-by-side/inline highlighting."""
    lines_a = (code_a or "").splitlines()
    lines_b = (code_b or "").splitlines()
    diff_rows: list[dict[str, Any]] = []
    for line in difflib.unified_diff(lines_a, lines_b, lineterm="", n=3):
        if line.startswith(("---", "+++")):
            continue
        kind = (
            "hunk"
            if line.startswith("@@")
            else ("add" if line.startswith("+") else ("del" if line.startswith("-") else "ctx"))
        )
        diff_rows.append({"kind": kind, "text": line})
    return diff_rows


def build_overview(data_root: Path) -> dict[str, Any]:
    stages = []
    for sid in STAGE_CONFIG_MAP:
        if sid == "07_pack_splits":
            continue
        label, modality = STAGE_LABELS.get(sid, (sid, "text"))
        recs = load_stage_unified_records(data_root, sid)
        status_counts = Counter(r["status"] for r in recs)
        qa_counts = Counter(r["qa"]["verdict"] for r in recs)
        stages.append(
            {
                "stage_id": sid,
                "label": label,
                "modality": modality,
                "total": len(recs),
                "status_counts": dict(status_counts),
                "qa_counts": dict(qa_counts),
                "cost_usd": round(sum(float(r.get("total_cost_usd", 0.0)) for r in recs), 4),
            }
        )

    # Include every downloaded frozen evaluation run as a first-class Studio tab
    for run_name in _discover_eval_runs(data_root):
        sid = f"eval__{run_name}"
        recs = _load_eval_run_records(data_root, run_name)
        status_counts = Counter(r["status"] for r in recs)
        qa_counts = Counter(r["qa"]["verdict"] for r in recs)
        stages.append(
            {
                "stage_id": sid,
                "label": f"Eval · {run_name}",
                "modality": "eval",
                "total": len(recs),
                "status_counts": dict(status_counts),
                "qa_counts": dict(qa_counts),
                "cost_usd": 0.0,
            }
        )

    packed_summary_path = data_root / "packed" / "dataset_summary.json"
    packed_summary = None
    if packed_summary_path.is_file():
        packed_summary = json.loads(packed_summary_path.read_text(encoding="utf-8"))

    return {
        "data_root": str(data_root),
        "stages": stages,
        "costs": summarize_cost_ledger(data_root / "cost_ledger.jsonl"),
        "packed_summary": packed_summary,
    }


def build_stage_analytics(data_root: Path, stage_id: str) -> dict[str, Any]:
    recs = load_stage_unified_records(data_root, stage_id)
    durations = [float(r["duration_sec"]) for r in recs if r.get("duration_sec")]
    bpms = [float(r["est_bpm"]) for r in recs if r.get("est_bpm")]
    composites = [
        float(r["best_composite_score"]) for r in recs if r.get("best_composite_score") is not None
    ]

    chromas: list[float] = []
    bpm_errs: list[float] = []
    cut_deltas: list[float] = []
    prompt_styles = Counter()
    round_pass = Counter()

    # Phase A audio & video purity metrics
    retentions: list[float] = []
    quiets: list[float] = []
    harmonics: list[float] = []
    mv_ratios: list[float] = []
    cuts_counts: list[float] = []
    xmodal_sims: list[float] = []
    dbfs_vals: list[float] = []

    for r in recs:
        pm = r.get("prep_metrics") or {}
        if pm.get("clean_energy_retention") is not None:
            retentions.append(float(pm["clean_energy_retention"]))
        if pm.get("quiet_frame_fraction") is not None:
            quiets.append(float(pm["quiet_frame_fraction"]))
        if pm.get("harmonic_ratio") is not None:
            harmonics.append(float(pm["harmonic_ratio"]))
        if pm.get("music_to_vocal_ratio") is not None:
            mv_ratios.append(float(pm["music_to_vocal_ratio"]))
        if r.get("scene_cuts"):
            cuts_counts.append(float(len(r["scene_cuts"])))
        elif pm.get("num_cuts"):
            cuts_counts.append(float(pm["num_cuts"]))
        sim_val = pm.get("video_audio_sim") if pm.get("video_audio_sim") is not None else pm.get("image_audio_sim")
        if sim_val is not None:
            xmodal_sims.append(float(sim_val))
        db_val = pm.get("music_dbfs") if pm.get("music_dbfs") is not None else pm.get("rms_dbfs")
        if db_val is not None:
            dbfs_vals.append(float(db_val))

        atts = r.get("attempt_history") or []
        best_i = r.get("best_round_idx")
        best = next((a for a in atts if a["round_idx"] == best_i), atts[-1] if atts else None)
        if best:
            dm = best.get("diff_metrics") or {}
            if dm.get("chroma_cosine_mean") is not None:
                chromas.append(float(dm["chroma_cosine_mean"]))
            if dm.get("bpm_error_pct") is not None:
                bpm_errs.append(float(dm["bpm_error_pct"]))
            if dm.get("cut_onset_delta_ms") is not None:
                cut_deltas.append(float(dm["cut_onset_delta_ms"]))
            for pv in best.get("prompts") or []:
                prompt_styles[pv.get("style", "unknown")] += 1
        for a in atts:
            dm = a.get("diff_metrics") or {}
            if a.get("compile_valid") and dm.get("passed_gates"):
                round_pass[f"round_{a['round_idx']}"] += 1
                break

    def _range_stat(vals: list[float], *, decimals: int = 3) -> dict[str, Any] | None:
        if not vals:
            return None
        return {
            "count": len(vals),
            "min": round(min(vals), decimals),
            "max": round(max(vals), decimals),
            "avg": round(sum(vals) / len(vals), decimals),
        }

    prep_quality = {
        k: v
        for k, v in {
            "clean_energy_retention": _range_stat(retentions, decimals=4),
            "quiet_frame_fraction": _range_stat(quiets, decimals=4),
            "harmonic_ratio": _range_stat(harmonics, decimals=3),
            "music_to_vocal_ratio": _range_stat(mv_ratios, decimals=1),
            "num_cuts": _range_stat(cuts_counts, decimals=1),
            "cross_modal_sim": _range_stat(xmodal_sims, decimals=4),
            "loudness_dbfs": _range_stat(dbfs_vals, decimals=2),
        }.items()
        if v is not None
    }

    return {
        "stage_id": stage_id,
        "total": len(recs),
        "status_counts": dict(Counter(r["status"] for r in recs)),
        "qa_counts": dict(Counter(r["qa"]["verdict"] for r in recs)),
        "source_counts": dict(Counter(r["source"] for r in recs)),
        "emotion_counts": dict(Counter(r["emotion_label"] for r in recs if r.get("emotion_label"))),
        "prompt_style_counts": dict(prompt_styles),
        "refinement_pass_by_round": dict(round_pass),
        "prep_quality": prep_quality,
        "total_cost_usd": round(sum(float(r.get("total_cost_usd", 0.0)) for r in recs), 4),
        "histograms": {
            "duration_sec": build_histogram(durations, bins=8, lo=18.0, hi=42.0),
            "est_bpm": build_histogram(bpms, bins=10, lo=60.0, hi=180.0),
            "composite_score": build_histogram(composites, bins=10, lo=0.0, hi=1.0),
            "chroma_cosine": build_histogram(chromas, bins=10, lo=0.0, hi=1.0),
            "bpm_error_pct": build_histogram(bpm_errs, bins=10, lo=0.0, hi=25.0),
            "cut_onset_delta_ms": build_histogram(cut_deltas, bins=10, lo=0.0, hi=500.0),
        },
    }
