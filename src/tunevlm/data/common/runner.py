"""Unified Phase B Gemini 4 Mini-Batch & Audio-Feedback Refinement Runner across all stages."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

from tunevlm.data.common.agy_client import AgyTeacherClient
from tunevlm.data.common.config import data_root_path, resolve_stage_id, stage_dir
from tunevlm.data.common.cost_tracker import estimate_stage_dry_run_cost
from tunevlm.data.common.gemini_client import GeminiTeacherClient
from tunevlm.data.common.media_utils import read_manifest_parquet
from tunevlm.data.common.minibatch import (
    execute_mini_batch_realtime,
    load_batch_state,
    poll_active_mini_batches,
    save_batch_state,
    shard_into_mini_batches,
    submit_mini_batch_async,
)
from tunevlm.data.common.refinement import (
    apply_enrichment_result,
    evaluate_and_record_attempt,
    load_candidates,
    save_candidates,
)
from tunevlm.data.common.schemas import SampleRecord, SourceItem
from tunevlm.data.image_to_strudel.pipeline import (
    build_stage_2a_enrich_request,
    build_stage_2a_request,
    stage_2a_enrich_schema_and_prefix,
    stage_2a_schema_and_prefix,
)
from tunevlm.data.strudel_edits.pipeline import build_stage_1b_request, stage_1b_schema_and_prefix
from tunevlm.data.text_to_strudel.pipeline import (
    build_stage_1a_enrich_request,
    build_stage_1a_request,
    stage_1a_enrich_schema_and_prefix,
    stage_1a_schema_and_prefix,
)
from tunevlm.data.video_to_strudel.pipeline import (
    build_stage_2b_enrich_request,
    build_stage_2b_request,
    stage_2b_enrich_schema_and_prefix,
    stage_2b_schema_and_prefix,
)

STAGE_HANDLERS: dict[
    str,
    tuple[
        Callable[..., tuple[list[Path], str]],
        Callable[[dict[str, Any]], tuple[type[BaseModel] | None, str]],
    ],
] = {
    "01_text_to_strudel": (build_stage_1a_request, stage_1a_schema_and_prefix),
    "02_strudel_edits": (build_stage_1b_request, stage_1b_schema_and_prefix),
    "03_image_to_strudel": (build_stage_2a_request, stage_2a_schema_and_prefix),
    "04_video_to_strudel": (build_stage_2b_request, stage_2b_schema_and_prefix),
}

ENRICH_HANDLERS: dict[
    str,
    tuple[
        Callable[..., tuple[list[Path], str]],
        Callable[[dict[str, Any]], tuple[type[BaseModel], str]],
    ],
] = {
    "01_text_to_strudel": (build_stage_1a_enrich_request, stage_1a_enrich_schema_and_prefix),
    "03_image_to_strudel": (build_stage_2a_enrich_request, stage_2a_enrich_schema_and_prefix),
    "04_video_to_strudel": (build_stage_2b_enrich_request, stage_2b_enrich_schema_and_prefix),
}


def _bootstrap_candidates_from_manifest(cfg: dict[str, Any]) -> dict[str, SampleRecord]:
    sdir = stage_dir(cfg)
    manifest_items = read_manifest_parquet(sdir / "manifest.parquet", SourceItem)
    if not manifest_items:
        raise FileNotFoundError(
            f"No Phase A manifest found at {sdir / 'manifest.parquet'}. Run Phase A sample prep first!"
        )
    records = load_candidates(sdir)
    for item in manifest_items:
        if item.sample_id not in records:
            records[item.sample_id] = SampleRecord(
                sample_id=item.sample_id,
                stage_id=item.stage_id,
                slice_name=cfg.get("slice_name", item.stage_id),
                modality=item.modality,
                source=item.source,
                seed_id=item.seed_id,
                artist_id=item.artist_id,
                license=item.license,
                duration_sec=item.duration_sec,
                audio_path=item.audio_path,
                midi_path=item.midi_path,
                midi_sheet_path=item.midi_sheet_path,
                image_path=item.image_path,
                video_path=item.video_path,
                frames_dir=item.frames_dir,
                frame_paths=item.frame_paths,
                scene_cuts=item.scene_cuts,
                music_brief=item.music_brief,
                prep_metrics=item.prep_metrics,
                extra={
                    **item.extra,
                    "est_bpm": item.est_bpm,
                    "genre_hint": item.genre_hint,
                    "emotion_label": item.emotion_label,
                    "scene_category": item.scene_category,
                    "cluster_id": item.cluster_id,
                },
            )
    save_candidates(sdir, records)
    return records


def dry_run_stage_budget(cfg: dict[str, Any]) -> dict[str, Any]:
    """Zero-spend dry-run budget projection for Phase B teacher generation."""
    sdir = stage_dir(cfg)
    manifest = read_manifest_parquet(sdir / "manifest.parquet", SourceItem)
    if manifest:
        n = len(manifest)
        avg_dur = sum(x.duration_sec for x in manifest) / max(1, n)
        modality = manifest[0].modality
    else:
        prep = cfg.get("sample_prep", {})
        tier = cfg["tier"]
        target_map = (
            prep.get("target_tracks")
            or prep.get("target_pairs")
            or prep.get("target_clips")
            or prep.get("target_items")
            or 100
        )
        n = target_map[tier] if isinstance(target_map, dict) else int(target_map)
        avg_dur = 30.0
        modality_map = {
            "01_text_to_strudel": "text",
            "02_strudel_edits": "edit",
            "03_image_to_strudel": "image",
            "04_video_to_strudel": "video",
            "06_rl_pool": "rl",
        }
        modality = modality_map.get(cfg["stage_id"], "text")

    tcfg = cfg.get("teacher_gen", {})
    cli_override = bool(cfg["teacher"].get("_cli_model_override", False))
    stage_model = cfg["teacher"]["model"] if cli_override else (tcfg.get("model") or cfg["teacher"]["model"])
    enrich_model = tcfg.get("enrich_model") or cfg["teacher"].get("enrich_model") or stage_model
    base_thinking = cfg["teacher"].get("thinking_level", "medium")
    base_refine_thinking = cfg["teacher"].get("refine_thinking_level", "low")
    exec_mode = cfg["teacher"]["execution_mode"]
    if exec_mode == "agy":
        from tunevlm.data.common.agy_client import resolve_agy_model

        t_lvl = tcfg.get("thinking_level", base_thinking)
        e_lvl = tcfg.get("enrich_thinking_level", cfg["teacher"].get("enrich_thinking_level", "low"))
        return {
            "num_samples": n,
            "modality": modality,
            "avg_duration_sec": round(avg_dur, 1),
            "execution_mode": "agy",
            "model": resolve_agy_model(stage_model, thinking_level=t_lvl),
            "enrich_model": resolve_agy_model(enrich_model, thinking_level=e_lvl),
            "round0_total_usd": 0.0,
            "expected_refinement_total_usd": 0.0,
            "projected_total_usd": 0.0,
            "note": "Uses local Antigravity CLI subscription quota ($0 API spend); check `agy usage`.",
        }
    return estimate_stage_dry_run_cost(
        num_samples=n,
        modality=modality,
        avg_duration_sec=round(avg_dur, 1),
        model=stage_model,
        enrich_model=enrich_model,
        execution_mode=exec_mode,
        thinking_level=tcfg.get("thinking_level", base_thinking),
        refine_thinking_level=tcfg.get("refine_thinking_level", base_refine_thinking),
        max_refinement_loops=int(
            tcfg.get("max_refinement_loops", cfg["teacher"]["max_refinement_loops"])
        ),
        pricing_cfg=cfg["pricing"],
    )


def _build_teacher_client(
    model: str,
    exec_mode: str,
    pricing_cfg: dict[str, Any],
    cfg: dict[str, Any],
) -> GeminiTeacherClient | AgyTeacherClient:
    if exec_mode == "agy":
        timeout_sec = int(cfg["teacher"].get("agy_timeout_sec", 300))
        return AgyTeacherClient(model=model, timeout_sec=timeout_sec)
    return GeminiTeacherClient(model=model, pricing_cfg=pricing_cfg)


def _sync_workers_for_mode(execution_mode: str, cfg: dict[str, Any]) -> int:
    if execution_mode == "agy":
        return max(1, int(cfg["teacher"].get("agy_max_workers", 2)))
    return max(1, int(cfg["teacher"].get("realtime_max_workers", 4)))


def run_phase_b_generation(
    cfg: dict[str, Any],
    *,
    poll_only: bool = False,
    wait_for_batches: bool = False,
    limit: int | None = None,
    only_round: int | None = None,
    enable_neural_scorers: bool = False,
) -> dict[str, Any]:
    """Execute or resume Phase B Gemini 4 Mini-Batch generation + audio-feedback refinement loops."""
    sid = resolve_stage_id(cfg["stage_id"])
    if sid not in STAGE_HANDLERS:
        raise ValueError(f"Stage {sid} does not run Gemini teacher generation.")

    req_builder_fn, schema_prefix_fn = STAGE_HANDLERS[sid]
    schema_cls, system_prefix = schema_prefix_fn(cfg)
    root = data_root_path(cfg)
    sdir = stage_dir(cfg)
    asset_cache = Path(cfg["paths"]["strudel_asset_cache"])
    if not asset_cache.is_absolute():
        asset_cache = Path.cwd() / asset_cache

    records = _bootstrap_candidates_from_manifest(cfg)
    batches = load_batch_state(sdir)

    tcfg = cfg["teacher_gen"]
    cli_override = bool(cfg["teacher"].get("_cli_model_override", False))
    model = cfg["teacher"]["model"] if cli_override else (tcfg.get("model") or cfg["teacher"]["model"])
    exec_mode = cfg["teacher"]["execution_mode"]
    enrich_model = tcfg.get("enrich_model") or cfg["teacher"].get("enrich_model") or model
    mb_size = int(tcfg.get("mini_batch_size", cfg["teacher"]["mini_batch_size"]))
    max_concurrent = int(cfg["teacher"].get("max_concurrent_batches", 3))
    max_loops = int(tcfg.get("max_refinement_loops", cfg["teacher"]["max_refinement_loops"]))
    realtime_tail = int(cfg["teacher"].get("refinement_realtime_threshold", 20))
    max_out_tokens = int(
        tcfg.get("max_output_tokens", cfg["teacher"].get("max_output_tokens", 32768))
    )
    enrich_thinking = tcfg.get(
        "enrich_thinking_level", cfg["teacher"].get("enrich_thinking_level", "low")
    )
    enrich_max_tokens = int(tcfg.get("enrich_max_output_tokens", 4096))
    is_freeform = schema_cls is None

    client = _build_teacher_client(model, exec_mode, cfg["pricing"], cfg)
    enrich_client = (
        client
        if enrich_model == model
        else _build_teacher_client(enrich_model, exec_mode, cfg["pricing"], cfg)
    )
    neural_scorer = None
    if enable_neural_scorers:
        from tunevlm.data.common.gpu_models import NeuralAudioScorer

        neural_scorer = NeuralAudioScorer()

    audit_dir = sdir / "audit_renders"
    existing_audits = len(list(audit_dir.glob("*.wav"))) if audit_dir.is_dir() else 0
    audit_counter = [existing_audits]

    def _process_batch_results(batch, parsed_map):
        from tunevlm.data.common.schemas import TokenUsage

        if batch.phase == "enrich":
            for sid_k in batch.sample_ids:
                best = records[sid_k].best_attempt
                if best is not None and best.thinking:
                    continue
                parsed, usage, cost, err = parsed_map.get(
                    sid_k, (None, None, 0.0, "Missing from enrich batch output")
                )
                if usage is None:
                    usage = TokenUsage()
                apply_enrichment_result(
                    records[sid_k],
                    mini_batch_id=batch.mini_batch_id,
                    model=batch.model,
                    execution_mode=batch.execution_mode,
                    parsed_response=parsed,
                    usage=usage,
                    cost_usd=cost,
                    api_error=err,
                    data_root=root,
                )
            batch.status = "processed"
            save_candidates(sdir, records)
            save_batch_state(sdir, batches)
            return

        base_thinking = cfg["teacher"].get("thinking_level", "medium")
        base_refine_thinking = cfg["teacher"].get("refine_thinking_level", "low")
        t_level = (
            tcfg.get("thinking_level", base_thinking)
            if batch.round_idx == 0
            else tcfg.get("refine_thinking_level", base_refine_thinking)
        )
        # Idempotent resume: skip any sample that already recorded this round_idx
        pending_ids = [
            sid_k
            for sid_k in batch.sample_ids
            if not any(a.round_idx == batch.round_idx for a in records[sid_k].attempt_history)
        ]

        def _eval_one(sample_id: str):
            parsed, usage, cost, err = parsed_map.get(
                sample_id, (None, None, 0.0, "Missing from batch output")
            )
            if usage is None:
                usage = TokenUsage()
            evaluate_and_record_attempt(
                records[sample_id],
                round_idx=batch.round_idx,
                mini_batch_id=batch.mini_batch_id,
                model=batch.model,
                execution_mode=batch.execution_mode,
                thinking_level=t_level,
                parsed_response=parsed,
                usage=usage,
                cost_usd=cost,
                api_error=err,
                cfg=cfg,
                data_root=root,
                asset_cache_dir=asset_cache,
                audit_counter=audit_counter,
                neural_scorer=neural_scorer,
            )
            return sample_id

        # Parallelize CPU/Node WAV renders when GPU neural_scorer is not active
        workers = 1 if neural_scorer is not None else min(4, max(1, len(pending_ids)))
        done_n = 0
        if workers == 1:
            for sid_k in pending_ids:
                _eval_one(sid_k)
                done_n += 1
                if done_n % 10 == 0:
                    save_candidates(sdir, records)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_eval_one, sid_k) for sid_k in pending_ids]
                for fut in as_completed(futs):
                    fut.result()
                    done_n += 1
                    if done_n % 10 == 0:
                        save_candidates(sdir, records)

        batch.status = "processed"
        save_candidates(sdir, records)
        save_batch_state(sdir, batches)

    # 1. Always poll and checkpoint any already-submitted Gemini Batch API jobs first
    if isinstance(client, GeminiTeacherClient):
        completed = poll_active_mini_batches(
            batches,
            stage_path=sdir,
            client=client,
            pricing_cfg=cfg["pricing"],
            wait_until_any_done=wait_for_batches,
            poll_interval_sec=int(cfg["teacher"].get("poll_interval_sec", 60)),
        )
        for batch, parsed_map in completed:
            _process_batch_results(batch, parsed_map)

    if poll_only:
        return _summarize_stage_state(sid, records, batches)

    # 2. Optionally create/reuse an Explicit Context Cache (guarantees 95% cached rate across Batch API)
    cached_content_name: str | None = None
    if bool(cfg["teacher"].get("use_explicit_cache", True)):
        cached_content_name = client.ensure_context_cache(
            system_prefix=system_prefix,
            ttl_seconds=int(cfg["teacher"].get("explicit_cache_ttl_sec", 28800)),
        )

    # 3. Enqueue & run pending Round 0 and Refining Round 1..max_loops mini-batches
    rounds_to_run = [only_round] if only_round is not None else list(range(0, max_loops + 1))
    for round_idx in rounds_to_run:
        if round_idx < 0 or round_idx > max_loops:
            continue
        eligible = [
            sid_k
            for sid_k, rec in sorted(records.items())
            if (round_idx == 0 and rec.status == "pending")
            or (
                round_idx > 0 and rec.status == "refining" and len(rec.attempt_history) == round_idx
            )
        ]
        if limit is not None:
            eligible = eligible[:limit]
        if not eligible:
            continue

        # Automatically finish tiny tail refinement batches in realtime if configured
        if exec_mode == "agy":
            round_mode = "agy"
        elif exec_mode == "realtime" or (round_idx > 0 and len(eligible) <= realtime_tail):
            round_mode = "realtime"
        else:
            round_mode = "batch"
        new_batches = shard_into_mini_batches(
            eligible,
            stage_id=sid,
            round_idx=round_idx,
            model=model,
            execution_mode=round_mode,
            mini_batch_size=mb_size,
            existing_batches=batches,
            phase="transcribe",
            freeform_code=is_freeform,
        )
        batches.extend(new_batches)
        save_batch_state(sdir, batches)

        base_thinking = cfg["teacher"].get("thinking_level", "medium")
        base_refine_thinking = cfg["teacher"].get("refine_thinking_level", "low")
        t_level = (
            tcfg.get("thinking_level", base_thinking)
            if round_idx == 0
            else tcfg.get("refine_thinking_level", base_refine_thinking)
        )

        for batch in [
            b
            for b in batches
            if b.phase == "transcribe" and b.round_idx == round_idx and b.status == "created"
        ]:

            def _builder(s_id: str, r_i: int = round_idx):
                return req_builder_fn(records[s_id], round_idx=r_i, cfg=cfg, data_root=root)

            if batch.execution_mode in {"realtime", "agy"}:
                parsed_map = execute_mini_batch_realtime(
                    batch,
                    client=client,
                    system_prefix=system_prefix,
                    request_builder=_builder,
                    response_schema_cls=schema_cls,
                    thinking_level=t_level,
                    max_output_tokens=max_out_tokens,
                    max_workers=_sync_workers_for_mode(batch.execution_mode, cfg),
                    cached_content_name=cached_content_name,
                )
                _process_batch_results(batch, parsed_map)
            else:
                active_count = sum(1 for b in batches if b.status in {"submitted", "running"})
                if active_count >= max_concurrent:
                    break
                submit_mini_batch_async(
                    batch,
                    stage_path=sdir,
                    client=client,
                    system_prefix=system_prefix,
                    request_builder=_builder,
                    response_schema_cls=schema_cls,
                    thinking_level=t_level,
                    max_output_tokens=max_out_tokens,
                    cached_content_name=cached_content_name,
                )
                save_batch_state(sdir, batches)

    # 4. Call-2 text-only enrichment pass: Verified Strudel -> Student <think> + User Prompts (ZERO audio, NO strudel_llms.txt!)
    if sid in ENRICH_HANDLERS and (only_round is None or only_round == 99):
        enrich_builder_fn, enrich_schema_prefix_fn = ENRICH_HANDLERS[sid]
        enrich_schema_cls, enrich_prefix = enrich_schema_prefix_fn(cfg)
        eligible_enrich = [
            sid_k
            for sid_k, rec in sorted(records.items())
            if rec.status in {"accepted", "accepted_floor"}
            and rec.best_attempt is not None
            and bool(rec.best_attempt.strudel_code)
            and not rec.best_attempt.thinking
        ]
        if limit is not None:
            eligible_enrich = eligible_enrich[:limit]
        if eligible_enrich:
            if exec_mode == "agy":
                enrich_mode = "agy"
            elif exec_mode == "realtime" or len(eligible_enrich) <= realtime_tail:
                enrich_mode = "realtime"
            else:
                enrich_mode = "batch"
            new_enrich_batches = shard_into_mini_batches(
                eligible_enrich,
                stage_id=sid,
                round_idx=99,
                model=enrich_model,
                execution_mode=enrich_mode,
                mini_batch_size=mb_size,
                existing_batches=batches,
                phase="enrich",
                freeform_code=False,
            )
            batches.extend(new_enrich_batches)
            save_batch_state(sdir, batches)

            for batch in [b for b in batches if b.phase == "enrich" and b.status == "created"]:

                def _enrich_builder(s_id: str):
                    return enrich_builder_fn(records[s_id], cfg=cfg, data_root=root)

                if batch.execution_mode in {"realtime", "agy"}:
                    parsed_map = execute_mini_batch_realtime(
                        batch,
                        client=enrich_client,
                        system_prefix=enrich_prefix,
                        request_builder=_enrich_builder,
                        response_schema_cls=enrich_schema_cls,
                        thinking_level=enrich_thinking,
                        max_output_tokens=enrich_max_tokens,
                        max_workers=_sync_workers_for_mode(batch.execution_mode, cfg),
                        cached_content_name=None,
                    )
                    _process_batch_results(batch, parsed_map)
                else:
                    active_count = sum(1 for b in batches if b.status in {"submitted", "running"})
                    if active_count >= max_concurrent:
                        break
                    submit_mini_batch_async(
                        batch,
                        stage_path=sdir,
                        client=enrich_client,
                        system_prefix=enrich_prefix,
                        request_builder=_enrich_builder,
                        response_schema_cls=enrich_schema_cls,
                        thinking_level=enrich_thinking,
                        max_output_tokens=enrich_max_tokens,
                        cached_content_name=None,
                    )
                    save_batch_state(sdir, batches)

    return _summarize_stage_state(sid, records, batches)


def _summarize_stage_state(
    stage_id: str,
    records: dict[str, SampleRecord],
    batches: list[Any],
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for rec in records.values():
        counts[rec.status] = counts.get(rec.status, 0) + 1
    return {
        "stage_id": stage_id,
        "total_samples": len(records),
        "status_counts": counts,
        "active_batches": sum(1 for b in batches if b.status in {"submitted", "running"}),
        "processed_batches": sum(1 for b in batches if b.status == "processed"),
        "total_cost_usd": round(sum(r.total_cost_usd for r in records.values()), 4),
    }
