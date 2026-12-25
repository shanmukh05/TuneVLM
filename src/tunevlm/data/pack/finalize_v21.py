"""Finalize TuneVLM v2.1 dataset: Call-2 visual re-enrichment of clean v2.0 samples, safe merge, repack, verify & HF sync."""

from __future__ import annotations

import json
import random
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from tunevlm.data.common.config import load_stage_config
from tunevlm.data.common.cost_tracker import summarize_cost_ledger
from tunevlm.data.common.gemini_client import GeminiTeacherClient
from tunevlm.data.common.guardrails import (
    evaluate_guardrails,
    expand_seed_keys,
    verify_split_isolation,
)
from tunevlm.data.common.media_utils import (
    read_jsonl,
    read_manifest_parquet,
    write_jsonl,
    write_manifest_parquet,
)
from tunevlm.data.common.minibatch import (
    load_batch_state,
    poll_active_mini_batches,
    save_batch_state,
    shard_into_mini_batches,
    submit_mini_batch_async,
)
from tunevlm.data.common.refinement import apply_enrichment_result, load_candidates, save_candidates
from tunevlm.data.common.schemas import SampleRecord, SourceItem, StudentExample, TokenUsage
from tunevlm.data.image_to_strudel.pipeline import (
    build_stage_2a_enrich_request,
    stage_2a_enrich_schema_and_prefix,
)
from tunevlm.data.pack.pack_student import _sample_to_student_examples
from tunevlm.data.video_to_strudel.pipeline import (
    build_stage_2b_enrich_request,
    stage_2b_enrich_schema_and_prefix,
)
from tunevlm.strudel.verifier import _find_unused_voice_vars

VISUAL_STAGES = ("03_image_to_strudel", "04_video_to_strudel")

_BPM_PATTERNS = (
    (re.compile(r"setcpm\s*\(\s*([\d.]+)\s*/\s*([\d.]+)\s*\)"), 1.0),
    (re.compile(r"setcpm\s*\(\s*([\d.]+)\s*\)"), 4.0),
    (re.compile(r"setcps\s*\(\s*([\d.]+)\s*/\s*60\s*/\s*4\s*\)"), 1.0),
)


def _extract_code_bpm(code: str) -> float | None:
    for pat, mult in _BPM_PATTERNS:
        m = pat.search(code)
        if m:
            try:
                return float(m.group(1)) * mult
            except ValueError:
                pass
    return None


def _load_locked_exclusions(data_root: Path) -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    """Return (eval_sids, eval_seeds, eval_artists, rl_seeds, rl_artists) from locked packed splits."""
    packed_dir = data_root / "packed"
    eval_manifest = json.loads((packed_dir / "eval_frozen_manifest.json").read_text(encoding="utf-8"))
    eval_sids = set(eval_manifest["eval_sample_ids"])
    eval_seeds = set(eval_manifest["eval_locked_seed_ids"])
    eval_artists = set(eval_manifest["eval_locked_artist_ids"])

    rl_rows = read_jsonl(packed_dir / "rl_pool_stage3.jsonl", StudentExample)
    rl_seeds: set[str] = set()
    rl_artists: set[str] = set()
    for r in rl_rows:
        rl_seeds.update(expand_seed_keys(r.seed_id))
        if r.artist_id:
            rl_artists.add(r.artist_id)
    return eval_sids, eval_seeds, eval_artists, rl_seeds, rl_artists


def select_clean_v21_and_v20(
    *,
    data_root: Path,
    v21_root: Path,
    stage_id: str,
) -> tuple[list[SampleRecord], list[SampleRecord], dict[str, Any]]:
    """Deterministically select disjoint clean v2.1 records and reusable non-collapsed v2.0 records."""
    eval_sids, eval_seeds, eval_artists, rl_seeds, rl_artists = _load_locked_exclusions(data_root)
    v21_all = load_candidates(v21_root / "stages" / stage_id)
    v20_all = load_candidates(data_root / "stages" / stage_id)

    v21_clean: list[SampleRecord] = []
    v21_seeds: set[str] = set()
    v21_sids: set[str] = set()
    v21_drops: Counter[str] = Counter()

    for rec in sorted(v21_all.values(), key=lambda r: r.sample_id):
        if rec.status not in {"accepted", "accepted_floor"} or rec.best_attempt is None:
            v21_drops["not_accepted"] += 1
            continue
        best = rec.best_attempt
        if not best.compile_valid or not best.guardrails.passed or not best.thinking.strip():
            v21_drops["invalid_or_unenriched"] += 1
            continue
        sk = expand_seed_keys(rec.seed_id)
        if rec.sample_id in eval_sids or (sk & eval_seeds) or (rec.artist_id and rec.artist_id in eval_artists):
            v21_drops["eval_overlap"] += 1
            continue
        if (sk & rl_seeds) or (rec.artist_id and rec.artist_id in rl_artists):
            v21_drops["rl_overlap"] += 1
            continue
        if _find_unused_voice_vars(best.strudel_code):
            v21_drops["unused_voice"] += 1
            continue
        if stage_id == "03_image_to_strudel":
            if not rec.image_path or not (v21_root / rec.image_path).is_file():
                v21_drops["missing_media"] += 1
                continue
        else:
            if not rec.frame_paths or not all((v21_root / fp).is_file() for fp in rec.frame_paths):
                v21_drops["missing_media"] += 1
                continue
        v21_clean.append(rec)
        v21_seeds.update(sk)
        v21_sids.add(rec.sample_id)

    bad_bpm = 110.0 if stage_id == "03_image_to_strudel" else 112.0
    bad_key = "d minor" if stage_id == "03_image_to_strudel" else "g major"
    key_pat = re.compile(r"\bd:minor\b" if stage_id == "03_image_to_strudel" else r"\bg:major\b")

    v20_clean: list[SampleRecord] = []
    v20_drops: Counter[str] = Counter()

    for rec in sorted(v20_all.values(), key=lambda r: r.sample_id):
        if rec.status not in {"accepted", "accepted_floor"} or rec.best_attempt is None:
            v20_drops["not_accepted"] += 1
            continue
        if stage_id == "04_video_to_strudel" and "vidmuse" in (rec.source or "").lower():
            v20_drops["vidmuse"] += 1
            continue
        sk = expand_seed_keys(rec.seed_id)
        if rec.sample_id in eval_sids or (sk & eval_seeds) or (rec.artist_id and rec.artist_id in eval_artists):
            v20_drops["eval_overlap"] += 1
            continue
        if (sk & rl_seeds) or (rec.artist_id and rec.artist_id in rl_artists):
            v20_drops["rl_overlap"] += 1
            continue
        if rec.sample_id in v21_sids or (sk & v21_seeds):
            v20_drops["v21_overlap"] += 1
            continue
        best = rec.best_attempt
        if not best.compile_valid:
            v20_drops["invalid_compile"] += 1
            continue
        score = float(best.diff_metrics.composite_score) if best.diff_metrics else 0.0
        if score < 0.60:
            v20_drops["low_score"] += 1
            continue
        if _find_unused_voice_vars(best.strudel_code):
            v20_drops["unused_voice"] += 1
            continue
        mb = rec.music_brief or {}
        mb_bpm = mb.get("bpm")
        try:
            mb_bpm_f = float(mb_bpm) if mb_bpm is not None else None
        except (TypeError, ValueError):
            mb_bpm_f = None
        code_bpm = _extract_code_bpm(best.strudel_code)
        key_str = str(mb.get("key") or "").lower()
        code_l = best.strudel_code.lower()
        if (
            (mb_bpm_f is not None and abs(mb_bpm_f - bad_bpm) <= 1.5)
            or (code_bpm is not None and abs(code_bpm - bad_bpm) <= 1.5)
            or (bad_key in key_str)
            or bool(key_pat.search(code_l))
        ):
            v20_drops[f"collapse_{int(bad_bpm)}"] += 1
            continue
        if stage_id == "03_image_to_strudel":
            if not rec.image_path or not (data_root / rec.image_path).is_file():
                v20_drops["missing_media"] += 1
                continue
        else:
            if not rec.frame_paths or not all((data_root / fp).is_file() for fp in rec.frame_paths):
                v20_drops["missing_media"] += 1
                continue
        v20_clean.append(rec)

    stats = {
        "stage_id": stage_id,
        "v21_clean": len(v21_clean),
        "v21_drops": dict(v21_drops),
        "v20_clean": len(v20_clean),
        "v20_drops": dict(v20_drops),
        "merged_train_target": len(v21_clean) + len(v20_clean),
    }
    return v21_clean, v20_clean, stats


def run_call2_visual_reenrich_v20_reuse(
    *,
    data_root: Path,
    v21_root: Path,
    reuse_root: Path,
    poll_sec: int = 30,
    on_checkpoint: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run strictly Call-2 visual enrichment (gemini-3.8-flash Batch + image/6 keyframes) on clean v2.0 samples."""
    data_root = data_root.resolve()
    v21_root = v21_root.resolve()
    reuse_root = reuse_root.resolve()
    reuse_root.mkdir(parents=True, exist_ok=True)

    handlers = {
        "03_image_to_strudel": (build_stage_2a_enrich_request, stage_2a_enrich_schema_and_prefix),
        "04_video_to_strudel": (build_stage_2b_enrich_request, stage_2b_enrich_schema_and_prefix),
    }

    stage_state: dict[str, dict[str, Any]] = {}
    selection_stats: dict[str, Any] = {}

    for sid in VISUAL_STAGES:
        cfg = load_stage_config(sid, tier="full", data_root=reuse_root, execution_mode="batch")
        sdir = reuse_root / "stages" / sid
        sdir.mkdir(parents=True, exist_ok=True)

        existing = load_candidates(sdir)
        _, v20_clean, sel_stats = select_clean_v21_and_v20(
            data_root=data_root, v21_root=v21_root, stage_id=sid
        )
        selection_stats[sid] = sel_stats

        # Bootstrap isolated reuse candidates with thinking & complementary_text cleared for fresh Call-2!
        records: dict[str, SampleRecord] = {}
        for rec in v20_clean:
            if rec.sample_id in existing:
                records[rec.sample_id] = existing[rec.sample_id]
            else:
                cloned = rec.model_copy(deep=True)
                best = cloned.best_attempt
                assert best is not None
                best.thinking = ""
                best.complementary_text = None
                records[cloned.sample_id] = cloned
        save_candidates(sdir, records)

        tcfg = cfg["teacher_gen"]
        enrich_model = tcfg.get("enrich_model") or cfg["teacher"].get("enrich_model") or "gemini-3.8-flash"
        enrich_thinking = tcfg.get(
            "enrich_thinking_level", cfg["teacher"].get("enrich_thinking_level", "low")
        )
        enrich_max_tokens = int(tcfg.get("enrich_max_output_tokens", 4096))
        builder_fn, schema_prefix_fn = handlers[sid]
        schema_cls, enrich_prefix = schema_prefix_fn(cfg)
        client = GeminiTeacherClient(model=enrich_model, pricing_cfg=cfg["pricing"])

        stage_state[sid] = {
            "cfg": cfg,
            "sdir": sdir,
            "records": records,
            "batches": load_batch_state(sdir),
            "client": client,
            "builder_fn": builder_fn,
            "schema_cls": schema_cls,
            "enrich_prefix": enrich_prefix,
            "enrich_model": enrich_model,
            "enrich_thinking": enrich_thinking,
            "enrich_max_tokens": enrich_max_tokens,
        }

    if on_checkpoint:
        on_checkpoint()

    # Submit both stages' single Call-2 Batch jobs up front so they run concurrently on Gemini Batch
    for sid in VISUAL_STAGES:
        st = stage_state[sid]
        records: dict[str, SampleRecord] = st["records"]
        batches = st["batches"]
        eligible = [
            k
            for k, r in sorted(records.items())
            if r.best_attempt is not None and not r.best_attempt.thinking.strip()
        ]
        if eligible and not any(b.status in {"created", "submitted", "running"} for b in batches):
            new_batches = shard_into_mini_batches(
                eligible,
                stage_id=sid,
                round_idx=99,
                model=st["enrich_model"],
                execution_mode="batch",
                mini_batch_size=500,
                existing_batches=batches,
                phase="enrich",
                freeform_code=False,
            )
            batches.extend(new_batches)
            save_batch_state(st["sdir"], batches)

        for batch in [b for b in batches if b.status == "created"]:
            def _req_builder(sample_id: str, _st: dict[str, Any] = st):
                # Read actual image / 6 video keyframes from original v2.0 data_root!
                return _st["builder_fn"](_st["records"][sample_id], cfg=_st["cfg"], data_root=data_root)

            print(
                f"[v20-reuse-enrich] Submitting Call-2 Batch for {sid}: "
                f"{len(batch.sample_ids)} samples ({st['enrich_model']}, thinking={st['enrich_thinking']})...",
                flush=True,
            )
            submit_mini_batch_async(
                batch,
                stage_path=st["sdir"],
                client=st["client"],
                system_prefix=st["enrich_prefix"],
                request_builder=_req_builder,
                response_schema_cls=st["schema_cls"],
                thinking_level=st["enrich_thinking"],
                max_output_tokens=st["enrich_max_tokens"],
                cached_content_name=None,
            )
            save_batch_state(st["sdir"], batches)

    if on_checkpoint:
        on_checkpoint()

    # Poll until both stages' Call-2 Batches complete
    done_stages: set[str] = set()
    for iteration in range(1, 500):
        for sid in VISUAL_STAGES:
            if sid in done_stages:
                continue
            st = stage_state[sid]
            completed = poll_active_mini_batches(
                st["batches"],
                stage_path=st["sdir"],
                client=st["client"],
                pricing_cfg=st["cfg"]["pricing"],
                wait_until_any_done=False,
                poll_interval_sec=poll_sec,
            )
            for batch, parsed_map in completed:
                records = st["records"]
                for sample_id in batch.sample_ids:
                    best = records[sample_id].best_attempt
                    if best is not None and best.thinking.strip():
                        continue
                    parsed, usage, cost, err = parsed_map.get(
                        sample_id, (None, None, 0.0, "Missing from enrich batch output")
                    )
                    apply_enrichment_result(
                        records[sample_id],
                        mini_batch_id=batch.mini_batch_id,
                        model=batch.model,
                        execution_mode=batch.execution_mode,
                        parsed_response=parsed,
                        usage=usage or TokenUsage(),
                        cost_usd=cost,
                        api_error=err,
                        data_root=reuse_root,
                    )
                batch.status = "processed"
                save_candidates(st["sdir"], records)
                save_batch_state(st["sdir"], st["batches"])
                if on_checkpoint:
                    on_checkpoint()

            active = sum(1 for b in st["batches"] if b.status in {"submitted", "running", "created"})
            enriched_n = sum(
                1 for r in st["records"].values() if r.best_attempt and r.best_attempt.thinking.strip()
            )
            passed_g = sum(
                1
                for r in st["records"].values()
                if r.best_attempt and r.best_attempt.thinking.strip() and r.best_attempt.guardrails.passed
            )
            print(
                f"[v20-reuse-enrich] iter={iteration} {sid}: active={active} "
                f"enriched={enriched_n}/{len(st['records'])} guardrails_passed={passed_g}",
                flush=True,
            )
            if active == 0:
                done_stages.add(sid)

        if len(done_stages) >= len(VISUAL_STAGES):
            break
        time.sleep(poll_sec)

    # Final audit summary
    audit: dict[str, Any] = {
        "selection": selection_stats,
        "costs": summarize_cost_ledger(reuse_root / "cost_ledger.jsonl"),
        "stages": {},
    }
    for sid in VISUAL_STAGES:
        recs = load_candidates(reuse_root / "stages" / sid)
        n_total = len(recs)
        n_enriched = sum(1 for r in recs.values() if r.best_attempt and r.best_attempt.thinking.strip())
        n_guard = sum(
            1
            for r in recs.values()
            if r.best_attempt and r.best_attempt.thinking.strip() and r.best_attempt.guardrails.passed
        )
        n_audio_leak = sum(
            1
            for r in recs.values()
            if r.best_attempt and r.best_attempt.guardrails.audio_leak_hits
        )
        n_cuts_leak = sum(
            1
            for r in recs.values()
            if r.best_attempt and "cuts_json" in (r.best_attempt.thinking or "").lower()
        )
        sample_thoughts = [
            {
                "sample_id": r.sample_id,
                "thinking_preview": (r.best_attempt.thinking or "")[:260],
                "complementary_text": r.best_attempt.complementary_text,
            }
            for r in list(recs.values())[:2]
            if r.best_attempt and r.best_attempt.thinking.strip()
        ]
        audit["stages"][sid] = {
            "total": n_total,
            "enriched": n_enriched,
            "guardrails_passed": n_guard,
            "audio_leak_hits": n_audio_leak,
            "cuts_json_leaks": n_cuts_leak,
            "sample_thoughts": sample_thoughts,
        }
    return audit


def _copy_if_needed(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dst)
        return True
    return False


def _record_to_source_item(rec: SampleRecord) -> SourceItem:
    return SourceItem(
        sample_id=rec.sample_id,
        stage_id=rec.stage_id,
        source=rec.source,
        seed_id=rec.seed_id,
        artist_id=rec.artist_id,
        license=rec.license,
        modality=rec.modality,
        duration_sec=rec.duration_sec,
        est_bpm=rec.extra.get("est_bpm"),
        genre_hint=rec.extra.get("genre_hint"),
        emotion_label=rec.extra.get("emotion_label"),
        scene_category=rec.extra.get("scene_category"),
        cluster_id=rec.extra.get("cluster_id"),
        audio_path=rec.audio_path,
        midi_path=rec.midi_path,
        midi_sheet_path=rec.midi_sheet_path,
        image_path=rec.image_path,
        video_path=rec.video_path,
        frames_dir=rec.frames_dir,
        frame_paths=rec.frame_paths,
        scene_cuts=rec.scene_cuts,
        music_brief=rec.music_brief,
        prep_metrics=rec.prep_metrics,
        extra=rec.extra,
    )


def merge_repack_and_verify_v21(
    *,
    data_root: Path,
    v21_root: Path,
    reuse_root: Path,
    minimal_visual_ratio: float = 0.70,
    stage1_replay_ratio: float = 0.40,
    on_checkpoint: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Merge clean v2.1 + re-enriched v2.0 into data_root, preserve locked splits, repack Stage 2, and verify 100% integrity."""
    data_root = data_root.resolve()
    v21_root = v21_root.resolve()
    reuse_root = reuse_root.resolve()
    packed_dir = data_root / "packed"

    # 1. Backup original v2.0 metadata files (idempotent — only writes backup once!)
    backup_dir = data_root / "_backup_v20"
    if not backup_dir.exists():
        backup_dir.mkdir(parents=True, exist_ok=True)
        for sid in VISUAL_STAGES:
            for fname in ("candidates.jsonl", "manifest.parquet"):
                src = data_root / "stages" / sid / fname
                if src.is_file():
                    dst = backup_dir / "stages" / sid / fname
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
        for fname in ("train_sft_stage2.jsonl", "dataset_summary.json"):
            src = packed_dir / fname
            if src.is_file():
                dst = backup_dir / "packed" / fname
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        if (data_root / "cost_ledger.jsonl").is_file():
            shutil.copy2(data_root / "cost_ledger.jsonl", backup_dir / "cost_ledger.jsonl")
        print(f"[finalize-v21] Backed up v2.0 metadata to {backup_dir}", flush=True)

    # Load locked eval/stage1/rl splits (NEVER modified!)
    eval_manifest = json.loads((packed_dir / "eval_frozen_manifest.json").read_text(encoding="utf-8"))
    eval_sids = set(eval_manifest["eval_sample_ids"])
    train_s1 = read_jsonl(packed_dir / "train_sft_stage1.jsonl", StudentExample)
    rl_examples = read_jsonl(packed_dir / "rl_pool_stage3.jsonl", StudentExample)
    eval_frozen = read_jsonl(packed_dir / "eval_frozen.jsonl", StudentExample)
    eval_refs = [
        json.loads(line)
        for line in (packed_dir / "eval_frozen_references.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # 2. Merge each visual stage: locked eval records + clean v2.1 + verified re-enriched v2.0
    stage_merge_stats: dict[str, Any] = {}
    stage2_train_records: list[SampleRecord] = []

    for sid in VISUAL_STAGES:
        # Read original v2.0 candidates from backup so re-runs are 100% idempotent!
        v20_orig_dir = backup_dir / "stages" / sid if (backup_dir / "stages" / sid / "candidates.jsonl").is_file() else data_root / "stages" / sid
        v20_orig_all = load_candidates(v20_orig_dir)
        v20_orig_manifest = {
            it.sample_id: it
            for it in read_manifest_parquet(v20_orig_dir / "manifest.parquet", SourceItem)
        }
        v21_manifest = {
            it.sample_id: it
            for it in read_manifest_parquet(v21_root / "stages" / sid / "manifest.parquet", SourceItem)
        }

        v21_clean, _, sel_stats = select_clean_v21_and_v20(
            data_root=data_root, v21_root=v21_root, stage_id=sid
        )
        v20_reenriched_all = load_candidates(reuse_root / "stages" / sid)

        # Keep ONLY re-enriched v2.0 records that passed Call-2 visual guardrails cleanly
        v20_verified: list[SampleRecord] = []
        v20_reenrich_dropped = 0
        for rec in sorted(v20_reenriched_all.values(), key=lambda r: r.sample_id):
            best = rec.best_attempt
            if (
                best is None
                or not best.compile_valid
                or not best.thinking.strip()
                or not best.guardrails.passed
                or "cuts_json" in best.thinking.lower()
            ):
                v20_reenrich_dropped += 1
                continue
            # Double-check guardrails cleanly
            g = evaluate_guardrails(
                best.thinking,
                complementary_text=best.complementary_text,
                enforce_non_visual=True,
            )
            if not g.passed:
                v20_reenrich_dropped += 1
                continue
            v20_verified.append(rec)

        # Copy clean v2.1 media files into data_root/stages/<sid>/media/ (NEVER touches eval_frozen!)
        eval_media_protected: set[str] = set()
        eval_records: list[SampleRecord] = []
        for esid in sorted(eval_sids):
            erec = v20_orig_all.get(esid)
            if erec is not None:
                eval_records.append(erec)
                for rp in (
                    erec.audio_path,
                    erec.midi_path,
                    erec.midi_sheet_path,
                    erec.image_path,
                    erec.video_path,
                    *(erec.frame_paths or []),
                ):
                    if rp:
                        eval_media_protected.add(rp)

        copied_files = 0
        for rec in v21_clean:
            for rp in (
                rec.image_path,
                rec.video_path,
                rec.audio_path,
                rec.midi_path,
                rec.midi_sheet_path,
                *(rec.frame_paths or []),
            ):
                if not rp or rp in eval_media_protected:
                    continue
                if _copy_if_needed(v21_root / rp, data_root / rp):
                    copied_files += 1

        # Assemble final stage candidates.jsonl & manifest.parquet:
        # locked eval_frozen (60) + clean v2.1 + verified re-enriched v2.0
        merged_records: dict[str, SampleRecord] = {}
        merged_manifest: dict[str, SourceItem] = {}

        for rec in eval_records:
            merged_records[rec.sample_id] = rec
            merged_manifest[rec.sample_id] = v20_orig_manifest.get(rec.sample_id) or _record_to_source_item(rec)

        for rec in v21_clean:
            assert rec.sample_id not in merged_records, f"ID collision with eval: {rec.sample_id}"
            merged_records[rec.sample_id] = rec
            merged_manifest[rec.sample_id] = v21_manifest.get(rec.sample_id) or _record_to_source_item(rec)
            stage2_train_records.append(rec)

        for rec in v20_verified:
            assert rec.sample_id not in merged_records, f"ID collision with v21/eval: {rec.sample_id}"
            merged_records[rec.sample_id] = rec
            merged_manifest[rec.sample_id] = v20_orig_manifest.get(rec.sample_id) or _record_to_source_item(rec)
            stage2_train_records.append(rec)

        sdir = data_root / "stages" / sid
        save_candidates(sdir, merged_records)
        write_manifest_parquet(
            sdir / "manifest.parquet",
            [merged_manifest[k] for k in sorted(merged_manifest.keys())],
        )

        stage_merge_stats[sid] = {
            "eval_preserved": len(eval_records),
            "v21_clean_added": len(v21_clean),
            "v20_reenriched_added": len(v20_verified),
            "v20_reenriched_dropped": v20_reenrich_dropped,
            "total_train_visual": len(v21_clean) + len(v20_verified),
            "total_in_stage_manifest": len(merged_records),
            "v21_media_files_copied": copied_files,
            "v21_drops": sel_stats["v21_drops"],
            "v20_selection_drops": sel_stats["v20_drops"],
        }
        print(f"[finalize-v21] Merged {sid}: {stage_merge_stats[sid]}", flush=True)

    # 3. Merge deduplicated cost_ledger.jsonl (v2.0 backup + v2.1 + v20_reuse)
    seen_ledger: set[str] = set()
    merged_ledger_lines: list[str] = []
    for lp in (
        backup_dir / "cost_ledger.jsonl",
        v21_root / "cost_ledger.jsonl",
        reuse_root / "cost_ledger.jsonl",
    ):
        if not lp.is_file():
            continue
        for line in lp.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and s not in seen_ledger:
                seen_ledger.add(s)
                merged_ledger_lines.append(s)
    (data_root / "cost_ledger.jsonl").write_text(
        "\n".join(merged_ledger_lines) + ("\n" if merged_ledger_lines else ""),
        encoding="utf-8",
    )

    # 4. Repack ONLY train_sft_stage2.jsonl (70% minimal visual prompts + 40% Stage 1 replay)
    packed_media = packed_dir / "media"
    train_s2_visual: list[StudentExample] = []
    for rec in sorted(stage2_train_records, key=lambda r: r.sample_id):
        train_s2_visual.extend(
            _sample_to_student_examples(
                rec,
                split="train_stage2",
                data_root=data_root,
                packed_media=packed_media,
                minimal_visual_ratio=minimal_visual_ratio,
            )
        )

    rng = random.Random(2026)
    n_replay = min(
        len(train_s1),
        int(round(len(train_s2_visual) * stage1_replay_ratio / max(0.05, 1.0 - stage1_replay_ratio))),
    )
    replay_rows = [
        ex.model_copy(update={"split": "train_stage2"}) for ex in rng.sample(train_s1, n_replay)
    ]
    train_s2 = train_s2_visual + replay_rows

    # 5. STRICT INTEGRITY & ZERO-LEAKAGE VERIFICATION (aborts before HF publish on ANY failure!)
    ok_iso, iso_errors = verify_split_isolation(train_s1 + train_s2 + rl_examples + eval_frozen)
    if not ok_iso:
        raise RuntimeError("Split isolation check FAILED:\n" + "\n".join(iso_errors[:30]))

    def _canon_to_disk(rel: str) -> Path:
        if rel.startswith("samples/"):
            return data_root / ("stages/" + rel[len("samples/") :])
        return data_root / rel

    missing_media: list[str] = []
    for split_name, rows in (
        ("train_sft_stage2", train_s2),
        ("rl_pool_stage3", rl_examples),
        ("eval_frozen", eval_frozen),
    ):
        for ex in rows:
            for p in (*ex.images, *ex.video_frames, *([ex.video_path] if ex.video_path else [])):
                if not _canon_to_disk(p).is_file():
                    missing_media.append(f"{split_name}:{ex.example_id}:{p}")
            if ex.modality == "image" and not ex.images:
                missing_media.append(f"{split_name}:{ex.example_id}:EMPTY_IMAGES")
            if ex.modality == "video" and not (ex.video_frames or ex.video_path):
                missing_media.append(f"{split_name}:{ex.example_id}:EMPTY_VIDEO")

    for ref in eval_refs:
        for k in ("reference_audio_path", "image_path", "video_path"):
            p = ref.get(k)
            if p and not _canon_to_disk(p).is_file():
                missing_media.append(f"eval_ref:{ref.get('example_id')}:{p}")

    if missing_media:
        raise RuntimeError(
            f"Media integrity check FAILED ({len(missing_media)} missing):\n"
            + "\n".join(missing_media[:25])
        )

    # Audit train_sft_stage2 visual quality: zero audio leaks, zero cuts_json leaks, zero unused voices, zero empty thoughts
    s2_audit_errors: list[str] = []
    prompt_styles = Counter()
    s2_modalities = Counter()
    for ex in train_s2:
        s2_modalities[ex.modality] += 1
        prompt_styles[(ex.modality, ex.prompt_style)] += 1
        asst = ex.messages[-1]
        thinking = str(asst.get("thinking") or "").strip()
        code = str(asst.get("content") or "").strip()
        if not thinking or not code:
            s2_audit_errors.append(f"empty_output:{ex.example_id}")
        if ex.modality in {"image", "video"}:
            if "cuts_json" in thinking.lower():
                s2_audit_errors.append(f"cuts_json_leak:{ex.example_id}")
            g = evaluate_guardrails(thinking)
            if not g.passed:
                s2_audit_errors.append(f"guardrail_fail:{ex.example_id}:{g.audio_leak_hits}")
            if _find_unused_voice_vars(code):
                s2_audit_errors.append(f"unused_voice:{ex.example_id}")

    if s2_audit_errors:
        raise RuntimeError(
            f"Stage 2 quality audit FAILED ({len(s2_audit_errors)} issues):\n"
            + "\n".join(s2_audit_errors[:25])
        )

    write_jsonl(packed_dir / "train_sft_stage2.jsonl", train_s2)

    img_total = s2_modalities["image"]
    vid_total = s2_modalities["video"]
    img_min = prompt_styles[("image", "minimal_visual")]
    vid_min = prompt_styles[("video", "minimal_video")]

    summary = {
        "tier": "full",
        "dataset_version": "v2.1_final",
        "counts": {
            "train_sft_stage1": len(train_s1),
            "train_sft_stage2": len(train_s2),
            "rl_pool_stage3": len(rl_examples),
            "eval_frozen": len(eval_frozen),
        },
        "train_sft_stage2_breakdown": {
            "modalities": dict(s2_modalities),
            "image_minimal_visual_share": round(img_min / max(1, img_total), 4),
            "video_minimal_visual_share": round(vid_min / max(1, vid_total), 4),
            "replay_ratio": round(len(replay_rows) / max(1, len(train_s2)), 4),
            "prompt_styles": {f"{m}:{s}": c for (m, s), c in sorted(prompt_styles.items())},
        },
        "visual_merge_details": stage_merge_stats,
        "eval_frozen_by_modality": eval_manifest["by_modality"],
        "eval_frozen_excluded_siblings": eval_manifest["excluded_sibling_records"],
        "split_isolation_verified": ok_iso,
        "media_integrity_verified": True,
        "costs": summarize_cost_ledger(data_root / "cost_ledger.jsonl"),
    }
    (packed_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    if on_checkpoint:
        on_checkpoint()
    return summary
