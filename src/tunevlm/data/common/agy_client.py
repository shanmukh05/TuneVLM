"""Antigravity CLI (`agy`) headless backend for TuneVLM Strudel generation, enrichment, and evals."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from tunevlm.data.common.gemini_client import (
    _strip_unsupported_schema_fields,
    extract_strudel_code_from_text,
)
from tunevlm.data.common.schemas import TokenUsage

# Map TuneVLM short model aliases -> agy CLI model prefixes (effort suffix appended if absent).
_AGY_MODEL_PREFIXES: dict[str, str] = {
    "gemini-4-hydrogen": "gemini-4-hydrogen",
    "gemini-4-neon": "gemini-4-neon",
    "gemini-4-carbon": "gemini-4-carbon",
    "gemini-helium": "gemini-helium",
    "gemini-3.8-flash": "gemini-4-carbon",
    "claude-opus-5-5": "claude-opus-5-5",
    "claude-sonnet-5-5": "claude-sonnet-5-5",
}

_EFFORT_ALIASES: dict[str, str] = {
    "minimal": "low",
    "none": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "high",
}

_VALID_SUFFIXES = ("-low", "-medium", "-high", "-xhigh")


def find_agy_binary() -> str:
    """Locate the installed Antigravity CLI binary (`agy`)."""
    env_bin = os.environ.get("AGY_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("agy")
    if found:
        return found
    default_local = Path.home() / ".local" / "bin" / "agy"
    if default_local.is_file():
        return str(default_local)
    raise RuntimeError(
        "Antigravity CLI (`agy`) not found. Install it with: "
        "curl -fsSL https://antigravity.google/cli/install.sh | bash"
    )


def resolve_agy_model(model: str, thinking_level: str | None = None) -> str:
    """Resolve a TuneVLM model name or explicit `agy models` ID to a valid `agy --model` value."""
    name = (model or "gemini-4-hydrogen-low").strip()
    if name.endswith(_VALID_SUFFIXES) or name.startswith("gemini-pro-orchestrator"):
        return name
    prefix = _AGY_MODEL_PREFIXES.get(name, name)
    effort = _EFFORT_ALIASES.get((thinking_level or "low").strip().lower(), "low")
    # Carbon and Claude models support low/medium/high (not xhigh).
    if effort == "xhigh" and (prefix == "gemini-4-carbon" or prefix.startswith("claude-")):
        effort = "high"
    return f"{prefix}-{effort}"


def _parse_agy_json_output(stdout: str) -> dict[str, Any]:
    text = (stdout or "").strip()
    if not text:
        raise RuntimeError("agy CLI returned empty stdout")
    try:
        return json.loads(text)
    except ValueError:
        pass
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    raise RuntimeError(f"Could not parse JSON from agy output: {text[:400]}")


def _usage_from_agy(raw_usage: dict[str, Any] | None) -> TokenUsage:
    u = raw_usage or {}
    raw_in = int(u.get("input_tokens") or 0)
    cached_tok = int(u.get("cache_read_tokens") or 0)
    out_tok = int(u.get("output_tokens") or 0)
    think_tok = int(u.get("thinking_tokens") or 0)
    # Claude reports input_tokens exclusive of cache_read_tokens; Gemini reports inclusive.
    if cached_tok > raw_in:
        prompt_tok = raw_in + cached_tok
        uncached = raw_in
    else:
        prompt_tok = raw_in
        uncached = max(0, raw_in - cached_tok)
    total_tok = max(int(u.get("total_tokens") or 0), prompt_tok + out_tok + think_tok)
    ratio = round(cached_tok / prompt_tok, 4) if prompt_tok > 0 else 0.0
    return TokenUsage(
        prompt_tokens=prompt_tok,
        cached_tokens=cached_tok,
        uncached_input_tokens=uncached,
        output_tokens=out_tok,
        thoughts_tokens=think_tok,
        total_tokens=total_tok,
        cache_hit_ratio=ratio,
    )


def _compose_agy_prompt(
    *,
    system_prefix: str,
    media_paths: list[Path],
    prompt_text: str,
) -> str:
    sections: list[str] = []
    if system_prefix.strip():
        sections.append(system_prefix.strip())

    resolved_media = [Path(p).resolve() for p in media_paths if Path(p).is_file()]
    if resolved_media:
        file_lines = "\n".join(f"- {p}" for p in resolved_media)
        sections.append(
            "## Attached Local Media Files (MUST Inspect First)\n"
            "Use your `read_file` tool in parallel to inspect EVERY file listed below before "
            "answering. Do NOT run shell commands, do NOT search the workspace, and do NOT "
            "create or edit any files.\n"
            f"{file_lines}"
        )
    else:
        sections.append(
            "## Execution Rule\n"
            "Answer directly in a single turn. Do NOT call any tools, do NOT run commands, "
            "and do NOT read or edit any files."
        )

    sections.append(prompt_text.strip())
    return "\n\n---\n\n".join(sections)


def run_agy_prompt(
    *,
    model: str,
    prompt_text: str,
    system_prefix: str = "",
    media_paths: list[Path] | None = None,
    json_schema: dict[str, Any] | None = None,
    timeout_sec: int = 300,
    cwd: Path | None = None,
) -> tuple[str, dict[str, Any] | None, TokenUsage]:
    """Execute one headless `agy --print` call and return (response_text, structured_output, usage)."""
    agy_bin = find_agy_binary()
    mpaths = list(media_paths or [])
    full_prompt = _compose_agy_prompt(
        system_prefix=system_prefix,
        media_paths=mpaths,
        prompt_text=prompt_text,
    )

    schema_file: Path | None = None
    try:
        cmd: list[str] = [
            agy_bin,
            "--model",
            model,
            "--output-format",
            "json",
            "--disable-slash-commands",
            "--print-timeout",
            f"{int(timeout_sec)}s",
        ]
        if mpaths:
            cmd.extend(["--mode", "auto", "--dangerously-skip-permissions"])
        if json_schema is not None:
            tmp = tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".schema.json",
                prefix="tunevlm-agy-",
                encoding="utf-8",
                delete=False,
            )
            json.dump(json_schema, tmp)
            tmp.close()
            schema_file = Path(tmp.name)
            cmd.extend(["--json-schema", str(schema_file)])

        cmd.append(f"--print={full_prompt}")

        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=int(timeout_sec) + 30,
            check=False,
        )
        payload = _parse_agy_json_output(proc.stdout)
        status = str(payload.get("status") or "").upper()
        if proc.returncode != 0 or status != "SUCCESS":
            err = payload.get("error") or proc.stderr.strip() or f"agy exited {proc.returncode}"
            raise RuntimeError(f"agy CLI failed ({status or proc.returncode}): {err}")

        response_text = str(payload.get("response") or "").strip()
        structured = payload.get("structured_output")
        if not isinstance(structured, dict):
            structured = None
        usage = _usage_from_agy(payload.get("usage"))
        return response_text, structured, usage
    finally:
        if schema_file is not None:
            schema_file.unlink(missing_ok=True)


class AgyTeacherClient:
    """Drop-in Phase B teacher client powered by local `agy` CLI subscription quota ($0 API spend)."""

    def __init__(
        self,
        *,
        model: str,
        timeout_sec: int = 300,
    ) -> None:
        self.model = model
        self.timeout_sec = timeout_sec
        find_agy_binary()

    def ensure_context_cache(self, **_kwargs: Any) -> str | None:
        return None

    def generate_realtime(
        self,
        *,
        system_prefix: str,
        media_paths: list[Path],
        prompt_text: str,
        response_schema_cls: type[BaseModel] | None,
        thinking_level: str = "low",
        max_output_tokens: int = 32768,
        cached_content_name: str | None = None,
    ) -> tuple[dict[str, Any], TokenUsage, float]:
        del max_output_tokens, cached_content_name
        agy_model = resolve_agy_model(self.model, thinking_level=thinking_level)
        schema = (
            _strip_unsupported_schema_fields(response_schema_cls.model_json_schema())
            if response_schema_cls is not None
            else None
        )
        raw_text, structured, usage = run_agy_prompt(
            model=agy_model,
            system_prefix=system_prefix,
            media_paths=media_paths,
            prompt_text=prompt_text,
            json_schema=schema,
            timeout_sec=self.timeout_sec,
        )
        if response_schema_cls is None:
            code = extract_strudel_code_from_text(raw_text)
            if not code:
                raise ValueError("Empty Strudel code in agy free-form response")
            return {"strudel_code": code}, usage, 0.0

        if structured is not None:
            parsed = structured
        else:
            parsed = json.loads(raw_text)
        return parsed, usage, 0.0
