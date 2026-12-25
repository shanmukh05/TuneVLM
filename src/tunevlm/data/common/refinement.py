"""Configurable N-round audio-feedback verification and refinement loop."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Any

from tunevlm.data.common.audio_metrics import (
    compute_dsp_diff_metrics,
    format_refinement_diagnostics,
    score_and_gate_metrics,
)
from tunevlm.data.common.cost_tracker import append_cost_entries
from tunevlm.data.common.guardrails import evaluate_guardrails
from tunevlm.data.common.media_utils import read_jsonl, write_jsonl
from tunevlm.data.common.schemas import (
    AttemptRecord,
    CostLedgerEntry,
    PromptVariant,
    SampleRecord,
    TokenUsage,
    utc_now_iso,
)
from tunevlm.strudel.renderer import render_strudel_wav

_AUDIT_LOCK = threading.Lock()


def _expand_minified_strudel(code: str) -> str:
    """Split semicolon-minified single-line Strudel code into clean multi-line statements.

    Only activates when code has <= 2 lines and > 250 chars; multi-line code is returned verbatim.
    """
    if len(code) <= 250 or len(code.splitlines()) > 2:
        return code

    stmts: list[str] = []
    buf: list[str] = []
    in_quote: str | None = None
    in_block_comment = False
    escaped = False
    depth = 0
    i = 0
    n = len(code)

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if in_block_comment:
            buf.append(ch)
            if ch == "*" and nxt == "/":
                buf.append(nxt)
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue

        if in_quote is not None:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue

        if ch == "/" and nxt == "*":
            buf.append(ch)
            buf.append(nxt)
            in_block_comment = True
            i += 2
            continue

        if ch in {"'", '"', "`"}:
            in_quote = ch
            buf.append(ch)
        elif ch in {"(", "[", "{"}:
            depth += 1
            buf.append(ch)
        elif ch in {")", "]", "}"}:
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == ";" and depth == 0:
            stmt = "".join(buf).strip()
            if stmt:
                stmts.append(stmt)
            buf = []
        else:
            buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)

    if len(stmts) <= 1:
        return code

    lines: list[str] = []
    for idx, stmt in enumerate(stmts):
        if idx > 0 and (stmt.startswith("$:") or stmts[idx - 1].startswith("setcpm(")):
            lines.append("")
        lines.append(stmt)
    return "\n".join(lines)


def load_candidates(stage_path: Path) -> dict[str, SampleRecord]:
    rows = read_jsonl(stage_path / "candidates.jsonl", SampleRecord)
    return {row.sample_id: row for row in rows}


def save_candidates(stage_path: Path, records: dict[str, SampleRecord]) -> None:
    ordered = [records[k] for k in sorted(records.keys())]
    write_jsonl(stage_path / "candidates.jsonl", ordered)


def evaluate_and_record_attempt(
    record: SampleRecord,
    *,
    round_idx: int,
    mini_batch_id: str,
    model: str,
    execution_mode: str,
    thinking_level: str,
    parsed_response: dict[str, Any] | None,
    usage: TokenUsage,
    cost_usd: float,
    api_error: str | None,
    cfg: dict[str, Any],
    data_root: Path,
    asset_cache_dir: Path,
    audit_counter: list[int],
    neural_scorer: Any | None = None,
) -> AttemptRecord:
    """Verify, render 20-40s WAV, compute audio diff metrics, update best_attempt & diagnostics."""
    data_root = Path(data_root).resolve()
    asset_cache_dir = Path(asset_cache_dir).resolve()
    max_loops = int(
        cfg.get("teacher_gen", {}).get(
            "max_refinement_loops", cfg["teacher"]["max_refinement_loops"]
        )
    )
    ver_cfg = cfg["verification"]
    audio_cfg = cfg["audio"]
    keep_audit_limit = int(cfg["teacher"].get("keep_audit_wav_limit", 50))
    delete_wavs = bool(cfg["teacher"].get("delete_rendered_wavs_after_scoring", True))

    if api_error or not parsed_response:
        attempt = AttemptRecord(
            round_idx=round_idx,
            mini_batch_id=mini_batch_id,
            model=model,
            execution_mode="batch" if execution_mode == "batch" else "realtime",
            thinking_level=thinking_level,
            compile_valid=False,
            verify_stage="api",
            verify_error=api_error or "Empty parsed response",
            diagnostic_feedback=f"- **API FAILURE:** {api_error or 'No JSON output returned'}",
            usage=usage,
            cost_usd=cost_usd,
        )
        _attach_attempt(record, attempt, max_loops, ver_cfg)
        if cost_usd > 0 or usage.total_tokens > 0:
            append_cost_entries(
                data_root / "cost_ledger.jsonl",
                [
                    CostLedgerEntry(
                        stage_id=record.stage_id,
                        mini_batch_id=mini_batch_id,
                        sample_id=record.sample_id,
                        round_idx=round_idx,
                        model=model,
                        execution_mode="batch" if execution_mode == "batch" else "realtime",
                        usage=usage,
                        cost_usd=cost_usd,
                    )
                ],
            )
        return attempt

    # Extract Strudel code, thinking, prompts, complementary/director/blend text across schemas
    # For Stage 1B edits, reuse the already-verified v2_code verbatim when omitted from Wf1BResponse.
    code = _expand_minified_strudel(
        str(
            parsed_response.get("strudel_code")
            or parsed_response.get("revised_strudel_code")
            or parsed_response.get("adapted_strudel_code")
            or (record.extra.get("v2_code") if record.modality == "edit" else "")
            or ""
        ).strip()
    )
    thinking = str(parsed_response.get("thinking", "")).strip()
    raw_analysis = parsed_response.get("audio_analysis")
    audio_analysis = raw_analysis if isinstance(raw_analysis, dict) else None
    comp_text = (
        parsed_response.get("complementary_text")
        or parsed_response.get("director_text")
        or parsed_response.get("blend_text")
        or parsed_response.get("user_edit_request")
    )
    prompts = [
        PromptVariant(style=str(p["style"]), text=str(p["text"]).strip())
        for p in parsed_response.get("prompts", [])
        if isinstance(p, dict) and p.get("text")
    ]

    enforce_non_visual = record.modality in {"image", "video"}
    guardrails = evaluate_guardrails(
        thinking,
        complementary_text=str(comp_text) if comp_text else None,
        enforce_non_visual=enforce_non_visual,
    )

    # Stage 1B edits pair already-verified Stage 1A v2_code with newly generated user_edit_request + thinking:
    # skip redundant 30s WAV rendering and run fast AST/runtime verification + text guardrails instead.
    if record.modality == "edit":
        from tunevlm.strudel.verifier import StrudelVerifier

        ver = StrudelVerifier(timeout_sec=float(ver_cfg.get("verifier_timeout_sec", 12.0))).verify(
            code, cycles=8
        )
        text_ok = bool(thinking) and bool(comp_text)
        err_msg = None if (ver.valid and text_ok) else (ver.error or "Missing user_edit_request or thinking")
        attempt = AttemptRecord(
            round_idx=round_idx,
            mini_batch_id=mini_batch_id,
            model=model,
            execution_mode="batch" if execution_mode == "batch" else "realtime",
            thinking_level=thinking_level,
            compile_valid=ver.valid and text_ok,
            verify_stage=ver.stage if ver.valid else "verify",
            verify_error=err_msg,
            cpm=ver.cpm,
            sounds=ver.sounds,
            has_form_modifiers=ver.has_form_modifiers,
            audio_analysis=None,
            thinking=thinking,
            strudel_code=code,
            prompts=prompts,
            complementary_text=str(comp_text).strip() if comp_text else None,
            rendered_wav_path=None,
            diff_metrics=None,
            guardrails=guardrails,
            diagnostic_feedback="" if (ver.valid and text_ok) else f"- {err_msg}",
            usage=usage,
            cost_usd=cost_usd,
        )
        _attach_attempt(record, attempt, max_loops, ver_cfg)
        append_cost_entries(
            data_root / "cost_ledger.jsonl",
            [
                CostLedgerEntry(
                    stage_id=record.stage_id,
                    mini_batch_id=mini_batch_id,
                    sample_id=record.sample_id,
                    round_idx=round_idx,
                    model=model,
                    execution_mode="batch" if execution_mode == "batch" else "realtime",
                    usage=usage,
                    cost_usd=cost_usd,
                )
            ],
        )
        return attempt

    # Render exact variable clip duration WAV to temporary scratch path
    scratch_wav = (
        data_root
        / "stages"
        / record.stage_id
        / "_tmp_renders"
        / f"{record.sample_id}_r{round_idx}.wav"
    )
    render_res = render_strudel_wav(
        code,
        scratch_wav,
        asset_cache_dir,
        seconds=record.duration_sec,
        timeout_sec=float(ver_cfg.get("render_timeout_sec", 120.0)),
    )

    ref_audio = (data_root / record.audio_path) if record.audio_path else None
    diff_metrics = None
    kept_wav_rel: str | None = None

    if render_res.valid and render_res.wav_path and render_res.wav_path.is_file():
        diff_metrics = compute_dsp_diff_metrics(
            ref_audio,
            render_res.wav_path,
            scene_cuts=record.scene_cuts,
            render_stats=render_res.to_dict(),
        )
        if neural_scorer is not None:
            neural_scorer.enrich_metrics(
                diff_metrics,
                ref_audio_path=ref_audio,
                rendered_wav_path=render_res.wav_path,
                prompt_text=prompts[0].text if prompts else (str(comp_text) if comp_text else None),
            )
        diff_metrics = score_and_gate_metrics(
            diff_metrics,
            ver_cfg,
            audio_cfg,
            has_reference_audio=bool(ref_audio and ref_audio.is_file()),
            has_scene_cuts=bool(record.scene_cuts),
        )

        # Keep WAV temporarily if this sample needs another refinement round (Gemini hears both WAVs!),
        # OR if within the compact audit sample cap; otherwise delete immediately to save disk.
        needs_next_round = (
            not diff_metrics.passed_gates or not guardrails.passed
        ) and round_idx < max_loops
        if needs_next_round:
            kept_wav_rel = str(render_res.wav_path.relative_to(data_root))
        else:
            keep_audit = False
            with _AUDIT_LOCK:
                if (not delete_wavs) or (audit_counter[0] < keep_audit_limit):
                    audit_counter[0] += 1
                    keep_audit = True
            if keep_audit:
                audit_dir = data_root / "stages" / record.stage_id / "audit_renders"
                audit_dir.mkdir(parents=True, exist_ok=True)
                final_audit = audit_dir / f"{record.sample_id}_r{round_idx}.wav"
                shutil.move(str(render_res.wav_path), str(final_audit))
                kept_wav_rel = str(final_audit.relative_to(data_root))
            else:
                render_res.wav_path.unlink(missing_ok=True)
    else:
        scratch_wav.unlink(missing_ok=True)

    diagnostics = format_refinement_diagnostics(
        verify_error=None if render_res.valid else render_res.error,
        metrics=diff_metrics,
        guardrails=guardrails,
    )

    attempt = AttemptRecord(
        round_idx=round_idx,
        mini_batch_id=mini_batch_id,
        model=model,
        execution_mode="batch" if execution_mode == "batch" else "realtime",
        thinking_level=thinking_level,
        compile_valid=render_res.valid,
        verify_stage=render_res.verification.stage
        if render_res.verification
        else ("passed" if render_res.valid else "render"),
        verify_error=None if render_res.valid else render_res.error,
        cpm=render_res.cpm,
        sounds=render_res.verification.sounds if render_res.verification else [],
        has_form_modifiers=render_res.verification.has_form_modifiers
        if render_res.verification
        else False,
        audio_analysis=audio_analysis,
        thinking=thinking,
        strudel_code=code,
        prompts=prompts,
        complementary_text=str(comp_text) if comp_text else None,
        rendered_wav_path=kept_wav_rel,
        diff_metrics=diff_metrics,
        guardrails=guardrails,
        diagnostic_feedback=diagnostics,
        usage=usage,
        cost_usd=cost_usd,
    )
    _attach_attempt(record, attempt, max_loops, ver_cfg)

    # Prune older transient scratch renders once superseded
    if round_idx > 0:
        for prev in record.attempt_history[:-1]:
            if prev.rendered_wav_path and "_tmp_renders" in prev.rendered_wav_path:
                (data_root / prev.rendered_wav_path).unlink(missing_ok=True)
                prev.rendered_wav_path = None

    ledger_entry = CostLedgerEntry(
        stage_id=record.stage_id,
        mini_batch_id=mini_batch_id,
        sample_id=record.sample_id,
        round_idx=round_idx,
        model=model,
        execution_mode="batch" if execution_mode == "batch" else "realtime",
        usage=usage,
        cost_usd=cost_usd,
    )
    append_cost_entries(data_root / "cost_ledger.jsonl", [ledger_entry])
    return attempt


def _attach_attempt(
    record: SampleRecord,
    attempt: AttemptRecord,
    max_loops: int,
    ver_cfg: dict[str, Any],
) -> None:
    record.attempt_history.append(attempt)
    record.total_cost_usd = round(sum(a.cost_usd for a in record.attempt_history), 6)
    record.total_tokens = sum(a.usage.total_tokens for a in record.attempt_history)
    record.updated_at = utc_now_iso()

    # Select argmax best valid attempt across all rounds
    valid_attempts = [a for a in record.attempt_history if a.compile_valid and a.guardrails.passed]
    if valid_attempts:
        best = max(
            valid_attempts, key=lambda a: a.diff_metrics.composite_score if a.diff_metrics else 0.0
        )
        record.best_round_idx = best.round_idx
        record.best_composite_score = (
            best.diff_metrics.composite_score if best.diff_metrics else 0.0
        )
    else:
        record.best_round_idx = None
        record.best_composite_score = 0.0

    passed_now = (
        attempt.compile_valid
        and attempt.guardrails.passed
        and (attempt.diff_metrics is None or attempt.diff_metrics.passed_gates)
    )
    floor = float(ver_cfg.get("composite_floor_threshold", 0.50))

    if passed_now:
        record.status = "accepted"
    elif attempt.round_idx < max_loops:
        record.status = "refining"
    elif record.best_round_idx is not None and record.best_composite_score >= floor:
        record.status = "accepted_floor"
    else:
        record.status = "rejected"


def apply_enrichment_result(
    record: SampleRecord,
    *,
    mini_batch_id: str,
    model: str,
    execution_mode: str,
    parsed_response: dict[str, Any] | None,
    usage: TokenUsage,
    cost_usd: float,
    api_error: str | None,
    data_root: Path,
) -> bool:
    """Attach Call-2 text-only composer <think> + user prompts/complementary text onto record.best_attempt."""
    data_root = Path(data_root).resolve()
    record.total_cost_usd = round(record.total_cost_usd + cost_usd, 6)
    record.total_tokens += usage.total_tokens
    record.updated_at = utc_now_iso()

    append_cost_entries(
        data_root / "cost_ledger.jsonl",
        [
            CostLedgerEntry(
                stage_id=record.stage_id,
                mini_batch_id=mini_batch_id,
                sample_id=record.sample_id,
                round_idx=99,
                model=model,
                execution_mode="batch" if execution_mode == "batch" else "realtime",
                usage=usage,
                cost_usd=cost_usd,
            )
        ],
    )

    best = record.best_attempt
    if api_error or not parsed_response or best is None:
        return False

    thinking = str(parsed_response.get("thinking", "")).strip()
    comp_text = (
        parsed_response.get("complementary_text")
        or parsed_response.get("director_text")
        or parsed_response.get("user_edit_request")
    )
    prompts = [
        PromptVariant(style=str(p["style"]), text=str(p["text"]).strip())
        for p in parsed_response.get("prompts", [])
        if isinstance(p, dict) and p.get("text")
    ]

    if thinking:
        best.thinking = thinking
    if prompts:
        best.prompts = prompts
    if comp_text:
        best.complementary_text = str(comp_text).strip()

    enforce_non_visual = record.modality in {"image", "video"}
    best.guardrails = evaluate_guardrails(
        best.thinking,
        complementary_text=best.complementary_text,
        enforce_non_visual=enforce_non_visual,
    )
    return bool(best.thinking)


def rescore_existing_stage_attempts(
    cfg: dict[str, Any],
    *,
    data_root: Path,
    asset_cache_dir: Path,
    max_workers: int = 8,
    limit: int | None = None,
    on_checkpoint: Any | None = None,
) -> dict[str, Any]:
    """Re-render and DSP-score already-saved R0/R1 attempts in place ($0 Gemini API spend)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from tunevlm.data.common.config import stage_dir

    root = Path(data_root).resolve()
    asset_cache = Path(asset_cache_dir).resolve()
    sdir = stage_dir(cfg).resolve()
    records = load_candidates(sdir)
    if not records:
        raise FileNotFoundError(f"No candidates.jsonl found in {sdir}")

    ver_cfg = cfg["verification"]
    audio_cfg = cfg["audio"]
    floor = float(ver_cfg.get("composite_floor_threshold", 0.50))
    keep_audit_limit = int(cfg["teacher"].get("keep_audit_wav_limit", 50))
    render_timeout = float(ver_cfg.get("render_timeout_sec", 120.0))

    audit_dir = sdir / "audit_renders"
    existing_audits = len(list(audit_dir.glob("*.wav"))) if audit_dir.is_dir() else 0
    audit_counter = [existing_audits]

    pending_ids = [
        sid
        for sid, rec in sorted(records.items())
        if rec.attempt_history
        and not (
            rec.status in {"accepted", "accepted_floor"}
            and rec.best_attempt is not None
            and rec.best_attempt.diff_metrics is not None
        )
    ]
    if limit is not None:
        pending_ids = pending_ids[:limit]

    def _rescore_one(sample_id: str) -> str:
        rec = records[sample_id]
        ref_audio = (root / rec.audio_path) if rec.audio_path else None
        has_ref = bool(ref_audio and ref_audio.is_file())
        has_cuts = bool(rec.scene_cuts)

        for att in rec.attempt_history:
            code = (att.strudel_code or "").strip()
            if not code:
                att.compile_valid = False
                att.diff_metrics = None
                continue
            scratch_wav = (
                sdir / "_tmp_renders" / f"{rec.sample_id}_r{att.round_idx}_rescore.wav"
            )
            r_res = render_strudel_wav(
                code,
                scratch_wav,
                asset_cache,
                seconds=rec.duration_sec,
                timeout_sec=render_timeout,
            )
            att.compile_valid = bool(r_res.valid)
            att.verify_stage = (
                r_res.verification.stage
                if r_res.verification
                else ("passed" if r_res.valid else "render")
            )
            att.verify_error = None if r_res.valid else r_res.error
            att.cpm = r_res.cpm
            if r_res.verification:
                att.sounds = list(r_res.verification.sounds)
                att.has_form_modifiers = bool(r_res.verification.has_form_modifiers)

            if r_res.valid and r_res.wav_path and r_res.wav_path.is_file():
                dm = compute_dsp_diff_metrics(
                    ref_audio,
                    r_res.wav_path,
                    scene_cuts=rec.scene_cuts,
                    render_stats=r_res.to_dict(),
                )
                att.diff_metrics = score_and_gate_metrics(
                    dm,
                    ver_cfg,
                    audio_cfg,
                    has_reference_audio=has_ref,
                    has_scene_cuts=has_cuts,
                )
                keep_audit = False
                with _AUDIT_LOCK:
                    if audit_counter[0] < keep_audit_limit:
                        audit_counter[0] += 1
                        keep_audit = True
                if keep_audit:
                    audit_dir.mkdir(parents=True, exist_ok=True)
                    dst = (audit_dir / f"{rec.sample_id}_r{att.round_idx}.wav").resolve()
                    shutil.move(str(r_res.wav_path), str(dst))
                    att.rendered_wav_path = str(dst.relative_to(root))
                else:
                    r_res.wav_path.unlink(missing_ok=True)
                    att.rendered_wav_path = None
            else:
                scratch_wav.unlink(missing_ok=True)
                att.diff_metrics = None
                att.rendered_wav_path = None

            att.guardrails = evaluate_guardrails(
                att.thinking,
                complementary_text=att.complementary_text,
                enforce_non_visual=rec.modality in {"image", "video"},
            )
            att.diagnostic_feedback = format_refinement_diagnostics(
                verify_error=att.verify_error,
                metrics=att.diff_metrics,
                guardrails=att.guardrails,
            )
            # Fast path: if Round 0 already passes every gate cleanly with strong composite, skip re-rendering R1
            if (
                att.round_idx == 0
                and att.compile_valid
                and att.guardrails.passed
                and att.diff_metrics is not None
                and att.diff_metrics.passed_gates
                and att.diff_metrics.composite_score >= 0.70
            ):
                break

        valid_atts = [a for a in rec.attempt_history if a.compile_valid and a.guardrails.passed]
        if valid_atts:
            best = max(
                valid_atts,
                key=lambda a: a.diff_metrics.composite_score if a.diff_metrics else 0.0,
            )
            rec.best_round_idx = best.round_idx
            rec.best_composite_score = (
                best.diff_metrics.composite_score if best.diff_metrics else 0.0
            )
            passed_any = any(
                a.diff_metrics is None or a.diff_metrics.passed_gates for a in valid_atts
            )
            if passed_any:
                rec.status = "accepted"
            elif rec.best_composite_score >= floor:
                rec.status = "accepted_floor"
            else:
                rec.status = "rejected"
        else:
            rec.best_round_idx = None
            rec.best_composite_score = 0.0
            rec.status = "rejected"
        rec.updated_at = utc_now_iso()
        return sample_id

    done = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = {pool.submit(_rescore_one, sid): sid for sid in pending_ids}
        for fut in as_completed(futs):
            sid = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                errors += 1
                print(f"[rescore] WARN {cfg['stage_id']} {sid} failed: {exc}", flush=True)
            done += 1
            if done % 25 == 0 or done == len(pending_ids):
                save_candidates(sdir, records)
                if on_checkpoint is not None:
                    on_checkpoint()
                counts: dict[str, int] = {}
                for r in records.values():
                    counts[r.status] = counts.get(r.status, 0) + 1
                print(
                    f"[rescore] {cfg['stage_id']}: {done}/{len(pending_ids)} "
                    f"(errs={errors}) | status={counts}",
                    flush=True,
                )

    counts = {}
    scores: list[float] = []
    for r in records.values():
        counts[r.status] = counts.get(r.status, 0) + 1
        if r.best_composite_score > 0:
            scores.append(r.best_composite_score)
    return {
        "stage_id": cfg["stage_id"],
        "rescored": done,
        "total_samples": len(records),
        "status_counts": counts,
        "mean_composite": round(sum(scores) / len(scores), 4) if scores else 0.0,
    }
