#!/usr/bin/env python3
"""Run frontier commercial API baselines on the 200-sample frozen Code2Music-Omni benchmark.

Supports:
  - OpenAI Batch API (`--mode openai-batch`) for `gpt-6.2-sol` (reasoning_effort=low)
  - OpenRouter batched concurrent runner (`--mode openrouter-concurrent`) with prompt-cache warmup
    for models without a `:batch` endpoint (`moonshotai/kimi-k3.2-flash`, `meta/muse-glimmer-1.5`)

Outputs `datasets/eval_results/<run_name>/raw_generations.jsonl` in the exact schema expected by
`score_frozen_from_cache()` / `tunevlm eval-frozen --score-only`.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env.local")
sys.path.insert(0, str(REPO_ROOT / "src"))

from tunevlm.data.common.gemini_client import _guess_mime
from tunevlm.eval.provider_eval import (
    _extract_prompt_turns,
    _parse_provider_text,
    _resolve_row_media,
    build_provider_system_prompt,
)
from tunevlm.train.config import load_train_config
from tunevlm.train.formatting import load_packed_jsonl


def _build_chat_messages(
    row: dict[str, Any],
    *,
    system_prompt: str,
    data_root: Path,
    hf_repo: str | None,
    max_video_frames: int = 12,
    is_openrouter: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    turns = _extract_prompt_turns(row)
    mpaths, mkind = _resolve_row_media(
        row,
        data_root=data_root,
        hf_dataset_repo=hf_repo,
        prefer_mp4=False,
        max_video_frames=max_video_frames,
    )
    messages: list[dict[str, Any]] = []
    if system_prompt:
        if is_openrouter:
            # Structured cache_control helps providers enable prefix caching for the 15k Strudel docs
            messages.append({
                "role": "system",
                "content": [
                    {"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}
                ],
            })
        else:
            messages.append({"role": "system", "content": system_prompt})

    for idx, turn in enumerate(turns):
        if idx == 0 and turn["role"] == "user" and mpaths:
            blocks: list[dict[str, Any]] = []
            for mp in mpaths:
                mime = _guess_mime(mp)
                b64 = base64.b64encode(mp.read_bytes()).decode("ascii")
                blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            blocks.append({"type": "text", "text": turn["content"]})
            messages.append({"role": "user", "content": blocks})
        else:
            messages.append({"role": turn["role"], "content": turn["content"]})
    return messages, mkind


def _load_existing_raw(raw_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not raw_path.is_file():
        return done
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        eid = rec.get("example_id")
        if eid and not rec.get("api_error") and (rec.get("strudel_code") or rec.get("raw_output")):
            done[str(eid)] = rec
    return done


def _save_all_raw(raw_path: Path, rows: list[dict[str, Any]], recs_by_id: dict[str, dict[str, Any]]) -> None:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            eid = str(r["example_id"])
            if eid in recs_by_id:
                fh.write(json.dumps(recs_by_id[eid], ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Mode 1: OpenAI Native Batch API (/v1/batches)
# ---------------------------------------------------------------------------
def run_openai_batch(
    *,
    run_name: str,
    model: str,
    reasoning_effort: str,
    rows: list[dict[str, Any]],
    system_prompt: str,
    data_root: Path,
    hf_repo: str | None,
    out_dir: Path,
    max_output_tokens: int = 16384,
    max_video_frames: int = 12,
    poll: bool = False,
) -> None:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "openai_batch_meta.json"
    jsonl_path = out_dir / "openai_batch_input.jsonl"
    raw_path = out_dir / "raw_generations.jsonl"

    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    batch_id = meta.get("batch_id")

    if not batch_id:
        print(f"[openai-batch] Building {len(rows)} requests for {model} (reasoning_effort={reasoning_effort})...", flush=True)
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                eid = str(row["example_id"])
                msgs, _ = _build_chat_messages(
                    row,
                    system_prompt=system_prompt,
                    data_root=data_root,
                    hf_repo=hf_repo,
                    max_video_frames=max_video_frames,
                    is_openrouter=False,
                )
                body: dict[str, Any] = {
                    "model": model,
                    "messages": msgs,
                    "max_completion_tokens": max_output_tokens,
                }
                if reasoning_effort:
                    body["reasoning_effort"] = reasoning_effort
                line_obj = {
                    "custom_id": eid,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": body,
                }
                fh.write(json.dumps(line_obj, ensure_ascii=False) + "\n")
        sz_mb = jsonl_path.stat().st_size / (1024 * 1024)
        print(f"[openai-batch] Built {jsonl_path.name} ({sz_mb:.2f} MB). Uploading file...", flush=True)
        with jsonl_path.open("rb") as fh:
            up = client.files.create(file=fh, purpose="batch")
        print(f"[openai-batch] Uploaded file_id={up.id}. Creating batch...", flush=True)
        batch = client.batches.create(
            input_file_id=up.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"run_name": run_name, "model": model, "reasoning_effort": reasoning_effort},
        )
        batch_id = batch.id
        meta = {
            "batch_id": batch_id,
            "input_file_id": up.id,
            "model": model,
            "reasoning_effort": reasoning_effort,
            "status": batch.status,
            "created_at": time.time(),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"[openai-batch] SUBMITTED batch_id={batch_id} status={batch.status}", flush=True)

    # Check status (and optionally poll until done)
    while True:
        b = client.batches.retrieve(batch_id)
        rc = b.request_counts
        print(
            f"[openai-batch] {batch_id} status={b.status} "
            f"completed={rc.completed}/{rc.total} failed={rc.failed}",
            flush=True,
        )
        meta["status"] = b.status
        meta["output_file_id"] = b.output_file_id
        meta["error_file_id"] = b.error_file_id
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        if b.status in ("completed", "failed", "expired", "cancelled"):
            break
        if not poll:
            return
        time.sleep(20)

    if b.status != "completed" or not b.output_file_id:
        if b.error_file_id:
            err_txt = client.files.content(b.error_file_id).text
            (out_dir / "openai_batch_errors.jsonl").write_text(err_txt, encoding="utf-8")
            print(f"[openai-batch] Errors saved ({len(err_txt.splitlines())} lines).", flush=True)
        raise RuntimeError(f"OpenAI batch {batch_id} ended with status={b.status}")

    out_txt = client.files.content(b.output_file_id).text
    (out_dir / "openai_batch_output.jsonl").write_text(out_txt, encoding="utf-8")

    row_by_id = {str(r["example_id"]): r for r in rows}
    recs_by_id: dict[str, dict[str, Any]] = {}
    tot_in = tot_out = tot_cached = tot_reason = 0
    errors = 0

    for line in out_txt.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        eid = str(obj["custom_id"])
        mod = str(row_by_id.get(eid, {}).get("modality", "text"))
        resp = obj.get("response") or {}
        if obj.get("error") or resp.get("status_code") != 200:
            errors += 1
            recs_by_id[eid] = {
                "example_id": eid,
                "modality": mod,
                "raw_output": "",
                "thinking": "",
                "strudel_code": "",
                "usage": {},
                "api_error": json.dumps(obj.get("error") or resp),
            }
            continue
        body = resp["body"]
        msg = body["choices"][0]["message"]
        raw_text = (msg.get("content") or "").strip()
        expl_think = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        thinking, code = _parse_provider_text(raw_text, explicit_thinking=expl_think)
        u = body.get("usage") or {}
        in_tok = int(u.get("prompt_tokens") or 0)
        out_tok = int(u.get("completion_tokens") or 0)
        cached_tok = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        reason_tok = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        tot_in += in_tok
        tot_out += out_tok
        tot_cached += cached_tok
        tot_reason += reason_tok
        recs_by_id[eid] = {
            "example_id": eid,
            "modality": mod,
            "raw_output": raw_text,
            "thinking": thinking,
            "strudel_code": code,
            "usage": {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cached_tokens": cached_tok,
                "reasoning_tokens": reason_tok,
            },
            "api_error": None,
        }

    _save_all_raw(raw_path, rows, recs_by_id)
    summary = {
        "run_name": run_name,
        "provider": "openai_batch",
        "model": model,
        "reasoning_effort": reasoning_effort,
        "batch_id": batch_id,
        "total_rows": len(rows),
        "completed_rows": len(recs_by_id) - errors,
        "api_errors": errors,
        "usage_totals": {
            "input_tokens": tot_in,
            "cached_tokens": tot_cached,
            "output_tokens": tot_out,
            "reasoning_tokens": tot_reason,
        },
    }
    (out_dir / "generation_meta.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[openai-batch] DONE -> {raw_path} | {json.dumps(summary)}", flush=True)


# ---------------------------------------------------------------------------
# Mode 2: OpenRouter Concurrent Batched Runner (with Prompt-Cache Warmup)
# ---------------------------------------------------------------------------
def run_openrouter_concurrent(
    *,
    run_name: str,
    model: str,
    reasoning_effort: str | None,
    rows: list[dict[str, Any]],
    system_prompt: str,
    data_root: Path,
    hf_repo: str | None,
    out_dir: Path,
    max_output_tokens: int = 16384,
    max_video_frames: int = 12,
    concurrency: int = 10,
) -> None:
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_generations.jsonl"
    recs_by_id = _load_existing_raw(raw_path)
    pending = [r for r in rows if str(r["example_id"]) not in recs_by_id]
    print(
        f"[openrouter] {model} ({run_name}): {len(recs_by_id)}/{len(rows)} cached, "
        f"{len(pending)} pending (concurrency={concurrency})",
        flush=True,
    )

    def _call_one(row: dict[str, Any]) -> dict[str, Any]:
        eid = str(row["example_id"])
        mod = str(row.get("modality", "text"))
        msgs, _ = _build_chat_messages(
            row,
            system_prompt=system_prompt,
            data_root=data_root,
            hf_repo=hf_repo,
            max_video_frames=max_video_frames,
            is_openrouter=True,
        )
        last_err: str | None = None
        for attempt in range(4):
            try:
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": msgs,
                    "max_tokens": max_output_tokens,
                    "temperature": 0.6,
                }
                if reasoning_effort:
                    kwargs["extra_body"] = {"reasoning": {"effort": reasoning_effort}}
                resp = client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message
                raw_text = (msg.content or "").strip()
                expl_think = str(
                    getattr(msg, "reasoning_content", None)
                    or getattr(msg, "reasoning", None)
                    or ""
                ).strip()
                thinking, code = _parse_provider_text(raw_text, explicit_thinking=expl_think)
                u_obj = resp.usage.model_dump() if getattr(resp, "usage", None) else {}
                usage = {
                    "input_tokens": int(u_obj.get("prompt_tokens") or 0),
                    "output_tokens": int(u_obj.get("completion_tokens") or 0),
                    "cached_tokens": int((u_obj.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                    "reasoning_tokens": int((u_obj.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
                    "cost_usd": float(u_obj.get("cost") or 0.0),
                }
                return {
                    "example_id": eid,
                    "modality": mod,
                    "raw_output": raw_text,
                    "thinking": thinking,
                    "strudel_code": code,
                    "usage": usage,
                    "api_error": None,
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                # Fallback if provider rejects structured cache_control system message
                if attempt == 0 and isinstance(msgs[0].get("content"), list):
                    msgs[0] = {"role": "system", "content": system_prompt}
                    continue
                time.sleep(min(20.0, 2.0 * (2 ** attempt)))
        return {
            "example_id": eid,
            "modality": mod,
            "raw_output": "",
            "thinking": "",
            "strudel_code": "",
            "usage": {},
            "api_error": last_err,
        }

    t0 = time.perf_counter()
    if pending:
        # Warmup 1st request to seed prefix cache on the 15k Strudel docs system prompt
        first = _call_one(pending[0])
        recs_by_id[first["example_id"]] = first
        _save_all_raw(raw_path, rows, recs_by_id)
        print(
            f"[openrouter] Warmup {first['example_id']}: err={first['api_error']} "
            f"code_lines={len(first['strudel_code'].splitlines())} usage={first['usage']}",
            flush=True,
        )
        rest = pending[1:]
        done_count = len(recs_by_id)
        if rest:
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                futs = {pool.submit(_call_one, r): r for r in rest}
                for fut in as_completed(futs):
                    rec = fut.result()
                    recs_by_id[rec["example_id"]] = rec
                    done_count = len(recs_by_id)
                    if done_count % 10 == 0 or done_count == len(rows):
                        _save_all_raw(raw_path, rows, recs_by_id)
                        dt = time.perf_counter() - t0
                        tot_cost = sum(float((x.get("usage") or {}).get("cost_usd") or 0.0) for x in recs_by_id.values())
                        errs = sum(1 for x in recs_by_id.values() if x.get("api_error"))
                        print(
                            f"[openrouter] {model}: {done_count}/{len(rows)} in {dt:.1f}s "
                            f"| cost=${tot_cost:.4f} | errs={errs}",
                            flush=True,
                        )
        _save_all_raw(raw_path, rows, recs_by_id)

    tot_in = sum(int((x.get("usage") or {}).get("input_tokens") or 0) for x in recs_by_id.values())
    tot_cached = sum(int((x.get("usage") or {}).get("cached_tokens") or 0) for x in recs_by_id.values())
    tot_out = sum(int((x.get("usage") or {}).get("output_tokens") or 0) for x in recs_by_id.values())
    tot_cost = sum(float((x.get("usage") or {}).get("cost_usd") or 0.0) for x in recs_by_id.values())
    errs = sum(1 for x in recs_by_id.values() if x.get("api_error"))
    meta = {
        "run_name": run_name,
        "provider": "openrouter",
        "model": model,
        "total_rows": len(rows),
        "completed_rows": len(recs_by_id) - errs,
        "api_errors": errs,
        "usage_totals": {
            "input_tokens": tot_in,
            "cached_tokens": tot_cached,
            "output_tokens": tot_out,
            "cost_usd": round(tot_cost, 4),
        },
    }
    (out_dir / "generation_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[openrouter] DONE {run_name} -> {json.dumps(meta)}", flush=True)


# ---------------------------------------------------------------------------
# Mode 3: Gemini Native Batch API (google-genai, native silent .mp4 video!)
# ---------------------------------------------------------------------------
def run_gemini_batch(
    *,
    run_name: str,
    model: str,
    reasoning_effort: str,
    rows: list[dict[str, Any]],
    system_prompt: str,
    data_root: Path,
    hf_repo: str | None,
    out_dir: Path,
    max_output_tokens: int = 16384,
    max_video_frames: int = 16,
    poll: bool = False,
) -> None:
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    client = genai.Client(api_key=api_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "gemini_batch_meta.json"
    jsonl_path = out_dir / "gemini_batch_input.jsonl"
    raw_path = out_dir / "raw_generations.jsonl"

    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    job_name = meta.get("job_name")
    thinking_lvl = (reasoning_effort or "low").upper()

    if not job_name:
        # Warm implicit prefix cache on the 15k Strudel docs before launching the batch
        try:
            w = client.models.generate_content(
                model=model,
                contents=[types.Content(role="user", parts=[types.Part.from_text(text="Reply OK.")])],
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=32,
                    thinking_config=types.ThinkingConfig(thinking_level=thinking_lvl),
                ),
            )
            print(f"[gemini-batch] Warmed prefix cache for {model}: {getattr(w, 'usage_metadata', None)}", flush=True)
        except Exception as exc:
            print(f"[gemini-batch] Cache warmup warning: {exc}", flush=True)

        print(f"[gemini-batch] Building {len(rows)} requests for {model} (thinking_level={thinking_lvl}, native MP4 video)...", flush=True)
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                eid = str(row["example_id"])
                turns = _extract_prompt_turns(row)
                # Prefer native silent .mp4 for video rows!
                mpaths: list[Path] = []
                if row.get("images"):
                    p = data_root / row["images"][0]
                    if p.is_file():
                        mpaths = [p]
                elif row.get("video_path") and (data_root / row["video_path"]).is_file():
                    mpaths = [data_root / row["video_path"]]
                else:
                    mpaths, _ = _resolve_row_media(
                        row,
                        data_root=data_root,
                        hf_dataset_repo=hf_repo,
                        prefer_mp4=True,
                        max_video_frames=max_video_frames,
                    )

                contents: list[dict[str, Any]] = []
                for idx, turn in enumerate(turns):
                    role = "model" if turn["role"] == "assistant" else "user"
                    parts: list[dict[str, Any]] = []
                    if idx == 0 and role == "user":
                        for mp in mpaths:
                            b64 = base64.b64encode(mp.read_bytes()).decode("ascii")
                            parts.append({"inline_data": {"mime_type": _guess_mime(mp), "data": b64}})
                    parts.append({"text": turn["content"]})
                    contents.append({"role": role, "parts": parts})

                req_body: dict[str, Any] = {
                    "contents": contents,
                    "generation_config": {
                        "max_output_tokens": max_output_tokens,
                        "thinking_config": {
                            "thinking_level": thinking_lvl,
                            "include_thoughts": True,
                        },
                    },
                }
                if system_prompt:
                    req_body["system_instruction"] = {"parts": [{"text": system_prompt}]}

                fh.write(json.dumps({"key": eid, "request": req_body}, ensure_ascii=False) + "\n")

        sz_mb = jsonl_path.stat().st_size / (1024 * 1024)
        print(f"[gemini-batch] Built {jsonl_path.name} ({sz_mb:.2f} MB). Uploading via Files API...", flush=True)
        uploaded = client.files.upload(
            file=str(jsonl_path),
            config=types.UploadFileConfig(display_name=f"{run_name}_input", mime_type="jsonl"),
        )
        print(f"[gemini-batch] Uploaded {uploaded.name}. Creating Gemini Batch job...", flush=True)
        job = client.batches.create(
            model=model,
            src=uploaded.name,
            config={"display_name": run_name},
        )
        job_name = str(job.name)
        meta = {
            "job_name": job_name,
            "input_file": uploaded.name,
            "model": model,
            "thinking_level": thinking_lvl,
            "state": str(getattr(job.state, "name", job.state)),
            "created_at": time.time(),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"[gemini-batch] SUBMITTED job_name={job_name} state={meta['state']}", flush=True)

    while True:
        job = client.batches.get(name=job_name)
        state = str(getattr(job.state, "name", job.state))
        dest_file = getattr(getattr(job, "dest", None), "file_name", None)
        err = getattr(job, "error", None)
        print(f"[gemini-batch] {job_name} state={state} dest={dest_file}", flush=True)
        meta["state"] = state
        meta["dest_file"] = dest_file
        meta["error"] = str(err) if err else None
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        if any(k in state for k in ("SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED")):
            break
        if not poll:
            return
        time.sleep(20)

    if "SUCCEEDED" not in state or not dest_file:
        raise RuntimeError(f"Gemini batch {job_name} ended with state={state}, error={err}")

    out_bytes = client.files.download(file=dest_file)
    out_txt = out_bytes.decode("utf-8") if isinstance(out_bytes, bytes) else str(out_bytes)
    (out_dir / "gemini_batch_output.jsonl").write_text(out_txt, encoding="utf-8")

    row_by_id = {str(r["example_id"]): r for r in rows}
    recs_by_id: dict[str, dict[str, Any]] = {}
    tot_in = tot_cached = tot_out = tot_thought = 0
    errors = 0

    for line in out_txt.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        eid = str(obj.get("key", ""))
        mod = str(row_by_id.get(eid, {}).get("modality", "text"))
        if obj.get("error"):
            errors += 1
            recs_by_id[eid] = {
                "example_id": eid,
                "modality": mod,
                "raw_output": "",
                "thinking": "",
                "strudel_code": "",
                "usage": {},
                "api_error": json.dumps(obj["error"]),
            }
            continue
        resp = obj.get("response") or {}
        cands = resp.get("candidates") or []
        parts = (cands[0].get("content") or {}).get("parts") or [] if cands else []
        thought_chunks = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("thought")]
        text_chunks = [p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought") and p.get("text")]
        raw_text = "\n".join(text_chunks).strip()
        expl_think = "\n".join(thought_chunks).strip()
        thinking, code = _parse_provider_text(raw_text, explicit_thinking=expl_think)
        um = resp.get("usageMetadata") or resp.get("usage_metadata") or {}
        in_tok = int(um.get("promptTokenCount") or um.get("prompt_token_count") or 0)
        cached_tok = int(um.get("cachedContentTokenCount") or um.get("cached_content_token_count") or 0)
        out_tok = int(um.get("candidatesTokenCount") or um.get("candidates_token_count") or 0)
        th_tok = int(um.get("thoughtsTokenCount") or um.get("thoughts_token_count") or 0)
        tot_in += in_tok
        tot_cached += cached_tok
        tot_out += out_tok
        tot_thought += th_tok
        recs_by_id[eid] = {
            "example_id": eid,
            "modality": mod,
            "raw_output": raw_text,
            "thinking": thinking,
            "strudel_code": code,
            "usage": {
                "input_tokens": in_tok,
                "cached_tokens": cached_tok,
                "output_tokens": out_tok,
                "thought_tokens": th_tok,
            },
            "api_error": None,
        }

    _save_all_raw(raw_path, rows, recs_by_id)
    summary = {
        "run_name": run_name,
        "provider": "gemini_batch",
        "model": model,
        "thinking_level": thinking_lvl,
        "job_name": job_name,
        "total_rows": len(rows),
        "completed_rows": len(recs_by_id) - errors,
        "api_errors": errors,
        "usage_totals": {
            "input_tokens": tot_in,
            "cached_tokens": tot_cached,
            "output_tokens": tot_out,
            "thought_tokens": tot_thought,
        },
    }
    (out_dir / "generation_meta.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[gemini-batch] DONE -> {raw_path} | {json.dumps(summary)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["openai-batch", "openrouter-concurrent", "gemini-batch"], required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--with-docs", action="store_true", default=True)
    ap.add_argument("--max-output-tokens", type=int, default=16384)
    ap.add_argument("--max-video-frames", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--poll", action="store_true")
    args = ap.parse_args()

    cfg = load_train_config(REPO_ROOT / "configs/train/eval_frozen.yaml")
    data_root = REPO_ROOT / cfg["paths"]["data_root"]
    hf_repo = cfg["paths"].get("hf_dataset_repo")
    rows = load_packed_jsonl(data_root / cfg["eval_file"])
    system_prompt = build_provider_system_prompt(cfg.get("system_prompt", ""), with_docs=args.with_docs)
    out_dir = REPO_ROOT / cfg["paths"]["results_dir"] / args.run_name

    if args.mode == "openai-batch":
        run_openai_batch(
            run_name=args.run_name,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            rows=rows,
            system_prompt=system_prompt,
            data_root=data_root,
            hf_repo=hf_repo,
            out_dir=out_dir,
            max_output_tokens=args.max_output_tokens,
            max_video_frames=args.max_video_frames,
            poll=args.poll,
        )
    elif args.mode == "gemini-batch":
        run_gemini_batch(
            run_name=args.run_name,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            rows=rows,
            system_prompt=system_prompt,
            data_root=data_root,
            hf_repo=hf_repo,
            out_dir=out_dir,
            max_output_tokens=args.max_output_tokens,
            max_video_frames=args.max_video_frames,
            poll=args.poll,
        )
    else:
        run_openrouter_concurrent(
            run_name=args.run_name,
            model=args.model,
            reasoning_effort=args.reasoning_effort or None,
            rows=rows,
            system_prompt=system_prompt,
            data_root=data_root,
            hf_repo=hf_repo,
            out_dir=out_dir,
            max_output_tokens=args.max_output_tokens,
            max_video_frames=args.max_video_frames,
            concurrency=args.concurrency,
        )


if __name__ == "__main__":
    main()
