"""Resumable mini-batch sharder, submitter, poller, and checkpointer for Gemini 4 Batch API."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

from tunevlm.data.common.gemini_client import (
    GeminiTeacherClient,
    build_batch_request_line,
    inline_part_dict,
    parse_batch_output_line,
)
from tunevlm.data.common.media_utils import read_jsonl, write_jsonl
from tunevlm.data.common.schemas import MiniBatchRecord, TokenUsage, utc_now_iso

TERMINAL_SUCCESS = {"JOB_STATE_SUCCEEDED", "SUCCEEDED"}
TERMINAL_FAIL = {
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
    "FAILED",
    "CANCELLED",
}


def load_batch_state(stage_path: Path) -> list[MiniBatchRecord]:
    return read_jsonl(stage_path / "batch_state.jsonl", MiniBatchRecord)


def save_batch_state(stage_path: Path, batches: list[MiniBatchRecord]) -> None:
    write_jsonl(stage_path / "batch_state.jsonl", batches)


def shard_into_mini_batches(
    sample_ids: list[str],
    *,
    stage_id: str,
    round_idx: int,
    model: str,
    execution_mode: str,
    mini_batch_size: int,
    existing_batches: list[MiniBatchRecord],
    phase: str = "transcribe",
    freeform_code: bool = False,
) -> list[MiniBatchRecord]:
    """Create new mini-batch records for any sample_ids not yet assigned in this round/phase."""
    already_queued: set[str] = set()
    for b in existing_batches:
        if b.round_idx != round_idx or b.phase != phase or b.status == "failed":
            continue
        # For enrich retries, a processed batch that failed to populate thinking should be retryable
        # on resume (eligible_enrich already excludes samples that have non-empty thinking).
        if phase == "enrich" and b.status == "processed":
            continue
        already_queued.update(b.sample_ids)

    pending = [sid for sid in sample_ids if sid not in already_queued]
    if not pending:
        return []

    existing_round_count = sum(
        1 for b in existing_batches if b.round_idx == round_idx and b.phase == phase
    )
    new_batches: list[MiniBatchRecord] = []
    phase_tag = "enrich" if phase == "enrich" else f"r{round_idx}"
    for idx in range(0, len(pending), max(1, mini_batch_size)):
        chunk = pending[idx : idx + mini_batch_size]
        seq = existing_round_count + len(new_batches)
        mb_id = f"{stage_id}_{phase_tag}_b{seq:03d}"
        new_batches.append(
            MiniBatchRecord(
                mini_batch_id=mb_id,
                stage_id=stage_id,
                round_idx=round_idx,
                phase="enrich" if phase == "enrich" else "transcribe",
                freeform_code=freeform_code,
                model=model,
                execution_mode=execution_mode if execution_mode in {"batch", "realtime", "agy"} else "realtime",
                sample_ids=chunk,
                status="created",
            )
        )
    return new_batches


def execute_mini_batch_realtime(
    batch: MiniBatchRecord,
    *,
    client: GeminiTeacherClient,
    system_prefix: str,
    request_builder: Callable[[str], tuple[list[Path], str]],
    response_schema_cls: type[BaseModel] | None,
    thinking_level: str,
    max_output_tokens: int,
    max_workers: int = 4,
    cached_content_name: str | None = None,
) -> dict[str, tuple[dict[str, Any] | None, TokenUsage, float, str | None]]:
    """Run a mini-batch synchronously using bounded worker threads (for smoke tests & small tail fixes)."""
    batch.status = "running"
    batch.submitted_at = utc_now_iso()
    results: dict[str, tuple[dict[str, Any] | None, TokenUsage, float, str | None]] = {}

    def _run_one(sid: str):
        try:
            media_paths, prompt_text = request_builder(sid)
            parsed, usage, cost = client.generate_realtime(
                system_prefix=system_prefix,
                media_paths=media_paths,
                prompt_text=prompt_text,
                response_schema_cls=response_schema_cls,
                thinking_level=thinking_level,
                max_output_tokens=max_output_tokens,
                cached_content_name=cached_content_name,
            )
            return sid, parsed, usage, cost, None
        except Exception as exc:
            return sid, None, TokenUsage(), 0.0, str(exc)

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_run_one, sid) for sid in batch.sample_ids]
        for fut in as_completed(futs):
            sid, parsed, usage, cost, err = fut.result()
            results[sid] = (parsed, usage, cost, err)
            batch.cost_usd = round(batch.cost_usd + cost, 6)

    batch.status = "completed"
    batch.completed_at = utc_now_iso()
    return results


def submit_mini_batch_async(
    batch: MiniBatchRecord,
    *,
    stage_path: Path,
    client: GeminiTeacherClient,
    system_prefix: str,
    request_builder: Callable[[str], tuple[list[Path], str]],
    response_schema_cls: type[BaseModel] | None,
    thinking_level: str,
    max_output_tokens: int,
    cached_content_name: str | None = None,
) -> MiniBatchRecord:
    """Serialize one mini-batch JSONL and submit to Gemini Batch API (50% cheaper)."""
    batch_dir = stage_path / "batches"
    batch_dir.mkdir(parents=True, exist_ok=True)
    input_jsonl = batch_dir / f"{batch.mini_batch_id}_in.jsonl"

    with input_jsonl.open("w", encoding="utf-8") as fh:
        for sid in batch.sample_ids:
            media_paths, prompt_text = request_builder(sid)
            parts = [inline_part_dict(p) for p in media_paths]
            parts.append({"text": prompt_text})
            req_line = build_batch_request_line(
                custom_key=sid,
                system_prefix=system_prefix,
                user_parts=parts,
                response_schema_cls=response_schema_cls,
                thinking_level=thinking_level,
                max_output_tokens=max_output_tokens,
                cached_content_name=cached_content_name,
            )
            fh.write(json.dumps(req_line) + "\n")

    job_name = client.submit_batch_file(input_jsonl, display_name=batch.mini_batch_id)
    batch.input_jsonl_path = str(input_jsonl)
    batch.provider_job_name = job_name
    batch.status = "submitted"
    batch.submitted_at = utc_now_iso()
    return batch


def poll_active_mini_batches(
    batches: list[MiniBatchRecord],
    *,
    stage_path: Path,
    client: GeminiTeacherClient,
    pricing_cfg: dict[str, Any],
    wait_until_any_done: bool = False,
    poll_interval_sec: int = 60,
) -> list[
    tuple[MiniBatchRecord, dict[str, tuple[dict[str, Any] | None, TokenUsage, float, str | None]]]
]:
    """Poll submitted Gemini Batch jobs and download any newly completed mini-batches immediately."""
    active = [b for b in batches if b.status in {"submitted", "running"} and b.provider_job_name]
    if not active:
        return []

    completed_payloads: list[
        tuple[
            MiniBatchRecord, dict[str, tuple[dict[str, Any] | None, TokenUsage, float, str | None]]
        ]
    ] = []

    while True:
        still_running = 0
        for b in active:
            if b.status not in {"submitted", "running"}:
                continue
            info = client.get_batch_status(b.provider_job_name or "")
            state = info["state"]
            if state in TERMINAL_SUCCESS:
                dest = info.get("dest_file_name")
                if not dest:
                    b.status = "failed"
                    b.error = "Batch succeeded without destination file"
                    continue
                out_jsonl = stage_path / "batches" / f"{b.mini_batch_id}_out.jsonl"
                client.download_batch_results(dest, out_jsonl)
                parsed_map: dict[
                    str, tuple[dict[str, Any] | None, TokenUsage, float, str | None]
                ] = {}
                batch_cost = 0.0
                for raw in read_jsonl(out_jsonl):
                    sid, parsed, usage, cost, err = parse_batch_output_line(
                        raw,
                        model=b.model,
                        pricing_cfg=pricing_cfg,
                        freeform_code=bool(b.freeform_code),
                    )
                    parsed_map[sid] = (parsed, usage, cost, err)
                    batch_cost += cost
                b.output_jsonl_path = str(out_jsonl)
                b.cost_usd = round(batch_cost, 6)
                b.status = "completed"
                b.completed_at = utc_now_iso()
                completed_payloads.append((b, parsed_map))
            elif state in TERMINAL_FAIL:
                b.status = "failed"
                b.error = info.get("error") or f"Batch ended in state {state}"
            else:
                b.status = "running"
                still_running += 1

        save_batch_state(stage_path, batches)
        if completed_payloads or not wait_until_any_done or still_running == 0:
            break
        time.sleep(max(5, poll_interval_sec))

    return completed_payloads
