"""Benchmark frontier / commercial multimodal APIs on the 200-sample frozen benchmark and text prompts.

Supports:
  - `gemini`     (Google GenAI SDK — native text, multi-turn, image, and silent .mp4 video)
  - `openai`     (OpenAI SDK — text, multi-turn, image, and uniformly sampled video frames)
  - `anthropic`  (Anthropic SDK — text, multi-turn, image, and uniformly sampled video frames)
  - `openrouter` (OpenAI-compatible endpoint via https://openrouter.ai/api/v1)

Uses the exact same rendering, DSP audio-diff, cut-sync, guardrail, and neural scoring
pipeline (`score_and_finalize_frozen_eval`) as TuneVLM checkpoints for apples-to-apples comparison.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tunevlm.data.common.gemini_client import _guess_mime, extract_strudel_code_from_text
from tunevlm.eval.frozen_eval import score_and_finalize_frozen_eval
from tunevlm.strudel.verifier import StrudelVerifier
from tunevlm.train.formatting import (
    _MEDIA_TAG_PREFIX_RE,
    _subsample_indices,
    load_packed_jsonl,
    parse_gemma4_output,
    resolve_media_path,
)

REPO_ROOT = (
    Path(os.environ.get("TUNEVLM_REPO_ROOT") or os.environ["TUNELM_REPO_ROOT"])
    if (os.environ.get("TUNEVLM_REPO_ROOT") or os.environ.get("TUNELM_REPO_ROOT"))
    else Path(__file__).resolve().parents[3]
)

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-4-hydrogen",
    "openai": "gpt-5.2",
    "anthropic": "claude-sonnet-4-6",
    "openrouter": "google/gemini-2.5-pro",
    "agy": "gemini-4-hydrogen-low",
}


def build_provider_system_prompt(base_system_prompt: str, *, with_docs: bool = False) -> str:
    """Return the system prompt, optionally appending the compacted Strudel reference docs."""
    sys_text = (base_system_prompt or "").strip()
    if not with_docs:
        return sys_text
    docs_path = REPO_ROOT / "assets" / "strudel_llms_teacher.txt"
    if not docs_path.is_file():
        docs_path = REPO_ROOT / "assets" / "strudel_llms.txt"
    if not docs_path.is_file():
        raise FileNotFoundError(f"Requested --with-docs but Strudel docs not found under {REPO_ROOT / 'assets'}")
    docs = docs_path.read_text(encoding="utf-8").strip()
    return f"{sys_text}\n\n---\nSTRUDEL REFERENCE DOCUMENTATION:\n{docs}"


def _parse_provider_text(raw_text: str, explicit_thinking: str = "") -> tuple[str, str]:
    """Extract (thinking, strudel_code) from provider response text."""
    text = (raw_text or "").strip()
    thinking = (explicit_thinking or "").strip()

    # Check Gemma-style or <think> tags if no native thought block was returned
    if "<|channel>thought" in text:
        t_parsed, code_parsed = parse_gemma4_output(text)
        return (thinking or t_parsed), code_parsed

    m = re.search(r"<think>(.*?)</think>", text, flags=re.S | re.I)
    if m:
        if not thinking:
            thinking = m.group(1).strip()
        remainder = (text[: m.start()] + "\n" + text[m.end() :]).strip()
        code = extract_strudel_code_from_text(remainder)
        return thinking, code

    code = extract_strudel_code_from_text(text)
    return thinking, code


def _resolve_row_media(
    row: dict[str, Any],
    *,
    data_root: Path,
    hf_dataset_repo: str | None,
    prefer_mp4: bool,
    max_video_frames: int,
) -> tuple[list[Path], str]:
    """Resolve media paths for one frozen-eval row. Returns (paths, kind) where kind in {none,image,video_mp4,video_frames}."""
    images = [p for p in (row.get("images") or []) if p]
    if images:
        resolved = [
            p
            for p in (resolve_media_path(x, data_root=data_root, hf_dataset_repo=hf_dataset_repo) for x in images)
            if p is not None
        ]
        return resolved, "image"

    videos = [p for p in (row.get("videos") or []) if p]
    frames = [p for p in (row.get("video_frames") or []) if p]
    if prefer_mp4 and videos:
        vp = resolve_media_path(videos[0], data_root=data_root, hf_dataset_repo=hf_dataset_repo)
        if vp is not None:
            return [vp], "video_mp4"
    if frames:
        idxs = _subsample_indices(len(frames), max_video_frames)
        resolved = [
            p
            for p in (
                resolve_media_path(frames[i], data_root=data_root, hf_dataset_repo=hf_dataset_repo) for i in idxs
            )
            if p is not None
        ]
        return resolved, "video_frames"
    return [], "none"


def _extract_prompt_turns(row: dict[str, Any]) -> list[dict[str, str]]:
    """Extract clean user/assistant prompt turns (excluding final target assistant turn)."""
    raw_msgs = list(row.get("messages") or [])
    if raw_msgs and raw_msgs[-1].get("role") == "assistant":
        raw_msgs = raw_msgs[:-1]
    turns: list[dict[str, str]] = []
    for i, m in enumerate(raw_msgs):
        role = str(m.get("role") or "user")
        content = str(m.get("content") or "")
        if i == 0 and role == "user":
            content = _MEDIA_TAG_PREFIX_RE.sub("", content).strip()
        turns.append({"role": role, "content": content})
    return turns


def _call_gemini(
    *,
    model: str,
    system_prompt: str,
    turns: list[dict[str, str]],
    media_paths: list[Path],
    thinking_level: str | None,
    max_output_tokens: int,
) -> tuple[str, str, dict[str, Any]]:
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in .env.local or environment.")
    client = genai.Client(api_key=api_key)

    contents: list[Any] = []
    for idx, turn in enumerate(turns):
        role = "model" if turn["role"] == "assistant" else "user"
        parts: list[Any] = []
        if idx == 0 and role == "user":
            for mp in media_paths:
                parts.append(types.Part.from_bytes(data=mp.read_bytes(), mime_type=_guess_mime(mp)))
        parts.append(types.Part.from_text(text=turn["content"]))
        contents.append(types.Content(role=role, parts=parts))

    cfg_kwargs: dict[str, Any] = {
        "max_output_tokens": max_output_tokens,
    }
    if system_prompt:
        cfg_kwargs["system_instruction"] = system_prompt
    if thinking_level:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level=thinking_level,
            include_thoughts=True,
        )

    resp = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(**cfg_kwargs),
    )

    thought_chunks: list[str] = []
    text_chunks: list[str] = []
    cands = getattr(resp, "candidates", None) or []
    if cands and getattr(cands[0], "content", None):
        for p in getattr(cands[0].content, "parts", None) or []:
            pt = getattr(p, "text", None)
            if not pt:
                continue
            if getattr(p, "thought", False):
                thought_chunks.append(pt)
            else:
                text_chunks.append(pt)

    raw_text = "\n".join(text_chunks).strip() or (getattr(resp, "text", "") or "").strip()
    thought_text = "\n".join(thought_chunks).strip()
    um = getattr(resp, "usage_metadata", None)
    usage = {
        "input_tokens": int(getattr(um, "prompt_token_count", 0) or 0),
        "output_tokens": int(getattr(um, "candidates_token_count", 0) or 0),
        "thought_tokens": int(getattr(um, "thoughts_token_count", 0) or 0),
        "cached_tokens": int(getattr(um, "cached_content_token_count", 0) or 0),
    }
    return raw_text, thought_text, usage


def _call_openai_compat(
    *,
    provider: str,
    model: str,
    system_prompt: str,
    turns: list[dict[str, str]],
    media_paths: list[Path],
    max_output_tokens: int,
    temperature: float | None,
) -> tuple[str, str, dict[str, Any]]:
    from openai import OpenAI

    if provider == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("Set OPENROUTER_API_KEY in .env.local or environment.")
        client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
    else:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Set OPENAI_API_KEY in .env.local or environment.")
        client = OpenAI(api_key=api_key)

    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    for idx, turn in enumerate(turns):
        if idx == 0 and turn["role"] == "user" and media_paths:
            blocks: list[dict[str, Any]] = []
            for mp in media_paths:
                mime = _guess_mime(mp)
                b64 = base64.b64encode(mp.read_bytes()).decode("ascii")
                blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            blocks.append({"type": "text", "text": turn["content"]})
            messages.append({"role": "user", "content": blocks})
        else:
            messages.append({"role": turn["role"], "content": turn["content"]})

    req: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_output_tokens,
    }
    if provider == "openrouter":
        req.pop("max_completion_tokens")
        req["max_tokens"] = max_output_tokens
    if temperature is not None:
        req["temperature"] = temperature

    try:
        resp = client.chat.completions.create(**req)
    except Exception:
        # Some OpenAI reasoning models reject temperature or max_completion_tokens variations
        if "temperature" in req:
            req.pop("temperature")
            resp = client.chat.completions.create(**req)
        else:
            raise

    msg = resp.choices[0].message
    raw_text = (msg.content or "").strip()
    thought_text = str(getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or "").strip()
    u = getattr(resp, "usage", None)
    usage = {
        "input_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
        "output_tokens": int(getattr(u, "completion_tokens", 0) or 0),
    }
    return raw_text, thought_text, usage


def _call_anthropic(
    *,
    model: str,
    system_prompt: str,
    turns: list[dict[str, str]],
    media_paths: list[Path],
    max_output_tokens: int,
    temperature: float | None,
) -> tuple[str, str, dict[str, Any]]:
    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("Set ANTHROPIC_API_KEY in .env.local or environment.")
    client = anthropic.Anthropic(api_key=api_key)

    messages: list[dict[str, Any]] = []
    for idx, turn in enumerate(turns):
        if idx == 0 and turn["role"] == "user" and media_paths:
            blocks: list[dict[str, Any]] = []
            for mp in media_paths:
                mime = _guess_mime(mp)
                b64 = base64.b64encode(mp.read_bytes()).decode("ascii")
                blocks.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": mime, "data": b64},
                    }
                )
            blocks.append({"type": "text", "text": turn["content"]})
            messages.append({"role": "user", "content": blocks})
        else:
            messages.append({"role": turn["role"], "content": turn["content"]})

    req: dict[str, Any] = {
        "model": model,
        "max_tokens": max_output_tokens,
        "messages": messages,
    }
    if system_prompt:
        req["system"] = system_prompt
    if temperature is not None:
        req["temperature"] = temperature

    resp = client.messages.create(**req)
    thought_chunks: list[str] = []
    text_chunks: list[str] = []
    for block in resp.content:
        btype = getattr(block, "type", "")
        if btype == "thinking":
            thought_chunks.append(getattr(block, "thinking", "") or "")
        elif btype == "text":
            text_chunks.append(getattr(block, "text", "") or "")

    raw_text = "\n".join(text_chunks).strip()
    thought_text = "\n".join(thought_chunks).strip()
    u = getattr(resp, "usage", None)
    usage = {
        "input_tokens": int(getattr(u, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(u, "output_tokens", 0) or 0),
    }
    return raw_text, thought_text, usage


def _call_agy(
    *,
    model: str,
    system_prompt: str,
    turns: list[dict[str, str]],
    media_paths: list[Path],
    thinking_level: str | None,
) -> tuple[str, str, dict[str, Any]]:
    from tunevlm.data.common.agy_client import resolve_agy_model, run_agy_prompt

    agy_model = resolve_agy_model(model, thinking_level=thinking_level)
    if len(turns) == 1:
        prompt_text = turns[0]["content"]
    else:
        prompt_text = "\n\n".join(
            f"[{t['role'].upper()}]\n{t['content']}" for t in turns
        )
    raw_text, _, token_usage = run_agy_prompt(
        model=agy_model,
        system_prefix=system_prompt,
        media_paths=media_paths,
        prompt_text=prompt_text,
    )
    usage = {
        "input_tokens": token_usage.prompt_tokens,
        "output_tokens": token_usage.output_tokens,
        "thought_tokens": token_usage.thoughts_tokens,
        "cached_tokens": token_usage.cached_tokens,
    }
    return raw_text, "", usage


def call_provider_strudel(
    *,
    provider: str,
    model: str,
    system_prompt: str,
    turns: list[dict[str, str]],
    media_paths: list[Path] | None = None,
    thinking_level: str | None = None,
    max_output_tokens: int = 8192,
    temperature: float | None = None,
    attempts: int = 1,
    api_retries: int = 3,
) -> dict[str, Any]:
    """Call a commercial/API provider and return parsed thinking + Strudel JS (+ optional syntax repair)."""
    mpaths = list(media_paths or [])
    cur_turns = [dict(t) for t in turns]
    last_err: str | None = None
    total_usage: dict[str, int] = {}
    thinking = ""
    code = ""
    raw_text = ""

    for attempt in range(1, max(1, attempts) + 1):
        resp_ok = False
        for retry in range(api_retries):
            try:
                if provider == "gemini":
                    raw_text, explicit_thought, usage = _call_gemini(
                        model=model,
                        system_prompt=system_prompt,
                        turns=cur_turns,
                        media_paths=mpaths,
                        thinking_level=thinking_level,
                        max_output_tokens=max_output_tokens,
                    )
                elif provider in {"openai", "openrouter"}:
                    raw_text, explicit_thought, usage = _call_openai_compat(
                        provider=provider,
                        model=model,
                        system_prompt=system_prompt,
                        turns=cur_turns,
                        media_paths=mpaths,
                        max_output_tokens=max_output_tokens,
                        temperature=temperature,
                    )
                elif provider == "anthropic":
                    raw_text, explicit_thought, usage = _call_anthropic(
                        model=model,
                        system_prompt=system_prompt,
                        turns=cur_turns,
                        media_paths=mpaths,
                        max_output_tokens=max_output_tokens,
                        temperature=temperature,
                    )
                elif provider == "agy":
                    raw_text, explicit_thought, usage = _call_agy(
                        model=model,
                        system_prompt=system_prompt,
                        turns=cur_turns,
                        media_paths=mpaths,
                        thinking_level=thinking_level,
                    )
                else:
                    raise ValueError(f"Unsupported provider: {provider}")

                for k, v in usage.items():
                    total_usage[k] = total_usage.get(k, 0) + int(v)
                thinking, code = _parse_provider_text(raw_text, explicit_thinking=explicit_thought)
                resp_ok = True
                last_err = None
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if retry + 1 < api_retries:
                    time.sleep(min(20.0, 2.0 * (2**retry)))

        if not resp_ok:
            break

        # If more attempts remain, verify Strudel syntax and ask the model to repair if broken
        if attempt < attempts:
            ver = StrudelVerifier().verify(code)
            if ver.valid:
                break
            cur_turns.append({"role": "assistant", "content": code or raw_text})
            cur_turns.append(
                {
                    "role": "user",
                    "content": (
                        f"Your Strudel JS failed verification with error:\n{ver.error}\n\n"
                        "Fix the script and output ONLY the complete, valid Strudel JS."
                    ),
                }
            )

    return {
        "raw_output": raw_text,
        "thinking": thinking,
        "strudel_code": code,
        "usage": total_usage,
        "api_error": last_err,
    }


def run_provider_frozen_eval(
    cfg: dict[str, Any],
    *,
    run_name: str,
    provider: str,
    model: str | None = None,
    with_docs: bool = False,
    thinking_level: str | None = None,
    attempts: int = 1,
    concurrency: int = 4,
    modalities: list[str] | None = None,
    limit: int | None = None,
    use_neural_scorers: bool | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Evaluate a commercial/API multimodal model on the exact 200-sample `packed/eval_frozen.jsonl`."""
    provider = provider.lower().strip()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unknown provider {provider!r}; choose from {sorted(DEFAULT_MODELS)}")
    resolved_model = model or DEFAULT_MODELS[provider]

    data_root = Path(cfg["paths"]["data_root"])
    hf_repo = cfg["paths"].get("hf_dataset_repo")
    ecfg = cfg["eval"]
    vcfg = cfg.get("video", {})

    eval_jsonl = data_root / cfg["eval_file"]
    ref_jsonl = data_root / cfg["references_file"]
    if not eval_jsonl.is_file():
        raise FileNotFoundError(f"Missing frozen eval split: {eval_jsonl}")

    mods = modalities or list(ecfg.get("modalities", ["text", "edit", "image", "video"]))
    rows = load_packed_jsonl(eval_jsonl, modalities=mods, limit=limit)
    refs_by_id: dict[str, dict[str, Any]] = {}
    if ref_jsonl.is_file():
        for r in load_packed_jsonl(ref_jsonl):
            refs_by_id[str(r["example_id"])] = r

    system_prompt = build_provider_system_prompt(cfg.get("system_prompt", ""), with_docs=with_docs)
    prefer_mp4 = provider == "gemini" and bool(vcfg.get("prefer_mp4", True))
    max_frames = 12 if provider != "gemini" else int(vcfg.get("max_frames", 16))
    out_dir = Path(cfg["paths"]["results_dir"]) / run_name
    mod_counts = dict(Counter(r.get("modality") for r in rows))

    if dry_run:
        preview = []
        seen_mods: set[str] = set()
        for r in rows:
            m = str(r.get("modality", ""))
            if m in seen_mods and len(preview) >= 8:
                continue
            turns = _extract_prompt_turns(r)
            mpaths, mkind = _resolve_row_media(
                r,
                data_root=data_root,
                hf_dataset_repo=hf_repo,
                prefer_mp4=prefer_mp4,
                max_video_frames=max_frames,
            )
            seen_mods.add(m)
            preview.append(
                {
                    "example_id": r["example_id"],
                    "modality": m,
                    "turns": len(turns),
                    "media_kind": mkind,
                    "media_count": len(mpaths),
                }
            )
        return {
            "dry_run": True,
            "run_name": run_name,
            "provider": provider,
            "model": resolved_model,
            "with_docs": with_docs,
            "system_prompt_chars": len(system_prompt),
            "thinking_level": thinking_level,
            "attempts": attempts,
            "total_eval_rows": len(rows),
            "references_loaded": len(refs_by_id),
            "modality_counts": mod_counts,
            "output_dir": str(out_dir),
            "preview": preview,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "provider_generations.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("example_id") and not rec.get("api_error"):
                cached[str(rec["example_id"])] = rec

    pending = [r for r in rows if str(r["example_id"]) not in cached]
    print(
        f"[provider-eval] {provider}:{resolved_model} (with_docs={with_docs}, attempts={attempts}) "
        f"on {len(rows)} rows ({len(cached)} cached, {len(pending)} to call)...",
        flush=True,
    )

    max_tokens = max(int(ecfg.get("max_new_tokens", 4096)), 8192)
    temp = None if provider == "gemini" else float(ecfg.get("temperature", 0.6))

    def _run_one(row: dict[str, Any]) -> dict[str, Any]:
        ex_id = str(row["example_id"])
        turns = _extract_prompt_turns(row)
        mpaths, mkind = _resolve_row_media(
            row,
            data_root=data_root,
            hf_dataset_repo=hf_repo,
            prefer_mp4=prefer_mp4,
            max_video_frames=max_frames,
        )
        res = call_provider_strudel(
            provider=provider,
            model=resolved_model,
            system_prompt=system_prompt,
            turns=turns,
            media_paths=mpaths,
            thinking_level=thinking_level or ("low" if provider == "gemini" else None),
            max_output_tokens=max_tokens,
            temperature=temp,
            attempts=attempts,
        )
        return {
            "example_id": ex_id,
            "modality": row.get("modality"),
            "media_kind": mkind,
            **res,
        }

    if pending:
        done = 0
        with cache_path.open("a", encoding="utf-8") as fh:
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                futs = {pool.submit(_run_one, r): r for r in pending}
                for fut in as_completed(futs):
                    rec = fut.result()
                    cached[rec["example_id"]] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    done += 1
                    if done % 10 == 0 or done == len(pending):
                        print(f"[provider-eval] Completed {done}/{len(pending)} API calls", flush=True)

    generations: list[dict[str, Any]] = []
    usage_totals: dict[str, int] = {}
    api_errors = 0
    for row in rows:
        ex_id = str(row["example_id"])
        rec = cached.get(ex_id, {})
        if rec.get("api_error"):
            api_errors += 1
        for k, v in (rec.get("usage") or {}).items():
            usage_totals[k] = usage_totals.get(k, 0) + int(v)
        generations.append(
            {
                "row": row,
                "ref": refs_by_id.get(ex_id, {}),
                "raw_output": rec.get("raw_output", ""),
                "thinking": rec.get("thinking", ""),
                "strudel_code": rec.get("strudel_code", ""),
                "usage": rec.get("usage"),
                "api_error": rec.get("api_error"),
            }
        )

    return score_and_finalize_frozen_eval(
        cfg,
        run_name=run_name,
        model_label=f"{provider}:{resolved_model}",
        generations=generations,
        out_dir=out_dir,
        adapter_path=None,
        use_neural_scorers=use_neural_scorers,
        extra_metadata={
            "provider": provider,
            "with_docs": with_docs,
            "thinking_level": thinking_level,
            "attempts": attempts,
            "api_errors": api_errors,
            "usage_totals": usage_totals,
        },
        archive_to_hf=(limit is None),
    )
