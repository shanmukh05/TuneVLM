"""Gemini 4 Neon / Carbon teacher client (Batch API + Realtime) with 95% implicit prefix caching."""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from tunevlm.data.common.cost_tracker import compute_cost_usd, parse_usage_metadata
from tunevlm.data.common.schemas import TokenUsage


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".wav":
        return "audio/wav"
    if ext == ".mp3":
        return "audio/mpeg"
    if ext == ".flac":
        return "audio/flac"
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    if ext == ".mp4":
        return "video/mp4"
    return mimetypes.guess_type(str(path))[0] or "application/octet-stream"


def _strip_unsupported_schema_fields(node: Any) -> Any:
    """Clean JSON schema for Gemini structured output compatibility."""
    if isinstance(node, list):
        return [_strip_unsupported_schema_fields(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for k, v in node.items():
        if k in {"title", "default", "additionalProperties"}:
            continue
        out[k] = _strip_unsupported_schema_fields(v)
    return out


def extract_strudel_code_from_text(raw_text: str) -> str:
    """Extract clean Strudel JS code from a free-form Gemini response (fenced code block or raw JS)."""
    text = (raw_text or "").strip()
    if not text:
        return ""
    # Prefer the largest ```js / ```javascript / ```strudel fenced block
    blocks = re.findall(r"```(?:js|javascript|strudel|ts)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return max(blocks, key=len).strip()
    # Fallback: any generic fenced block
    any_blocks = re.findall(r"```\s*\n(.*?)```", text, flags=re.S)
    if any_blocks:
        return max(any_blocks, key=len).strip()
    # Strip dangling opening fence if truncated
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def _encode_media_bytes(path: Path, *, compress_wav_to_mp3: bool = True) -> tuple[bytes, str]:
    """Read media bytes, optionally transcoding bulky WAVs to compact 44.1kHz stereo 128kbps MP3.

    Gemini tokenizes audio strictly by duration (~32 tok/sec), so keeping 44.1kHz stereo 128kbps
    preserves stereo imaging and crisp high-frequency transients at $0 extra token cost while
    shrinking WAV payloads ~10x for Batch JSONL upload.
    """
    mime = _guess_mime(path)
    if compress_wav_to_mp3 and path.suffix.lower() == ".wav" and shutil.which("ffmpeg"):
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-ac",
                    "2",
                    "-ar",
                    "44100",
                    "-b:a",
                    "128k",
                    "-f",
                    "mp3",
                    "pipe:1",
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and len(proc.stdout) > 512:
                return proc.stdout, "audio/mpeg"
        except Exception:
            pass
    return path.read_bytes(), mime


def inline_part_dict(path: Path) -> dict[str, Any]:
    """Encode a local media file as a Gemini Batch JSONL inline_data part."""
    raw, mime = _encode_media_bytes(path, compress_wav_to_mp3=True)
    data_b64 = base64.b64encode(raw).decode("ascii")
    return {
        "inline_data": {
            "mime_type": mime,
            "data": data_b64,
        }
    }


def build_batch_request_line(
    *,
    custom_key: str,
    system_prefix: str,
    user_parts: list[dict[str, Any]],
    response_schema_cls: type[BaseModel] | None,
    thinking_level: str = "medium",
    max_output_tokens: int = 32768,
    cached_content_name: str | None = None,
) -> dict[str, Any]:
    """Build one Gemini Batch API JSONL request line.

    Enforces Gemini 4 Neon/Carbon rules:
      - Uses explicit cached_content when provided, otherwise immutable system_instruction prefix
      - Omits temperature, top_p, top_k
      - When response_schema_cls is None, uses free-form text output (ideal for Audio -> Strudel)
      - Explicit thinking_config.thinking_level
    """
    gen_cfg: dict[str, Any] = {
        "max_output_tokens": max_output_tokens,
        "thinking_config": {"thinking_level": thinking_level},
    }
    if response_schema_cls is not None:
        schema = _strip_unsupported_schema_fields(response_schema_cls.model_json_schema())
        gen_cfg["response_mime_type"] = "application/json"
        gen_cfg["response_json_schema"] = schema
    req_body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": user_parts}],
        "generation_config": gen_cfg,
    }
    if cached_content_name:
        req_body["cached_content"] = cached_content_name
    elif system_prefix:
        req_body["system_instruction"] = {"parts": [{"text": system_prefix}]}
    return {"key": custom_key, "request": req_body}


class GeminiTeacherClient:
    """Unified wrapper over google-genai for both Batch API jobs and Realtime generation."""

    def __init__(
        self,
        *,
        model: str,
        pricing_cfg: dict[str, Any],
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.pricing_cfg = pricing_cfg
        self.api_key = (
            api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        )
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError(
                    "Set GEMINI_API_KEY in environment or .env.local before calling Gemini."
                )
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def ensure_context_cache(
        self,
        *,
        system_prefix: str,
        ttl_seconds: int = 28800,
        min_remaining_sec: int = 3600,
    ) -> str | None:
        """Reuse or create an explicit Gemini Context Cache for the immutable system prefix.

        Returns the cached_content resource name (e.g. 'cachedContents/...') or None on graceful fallback.
        """
        from google.genai import types

        client = self._ensure_client()
        digest = hashlib.sha256(f"{self.model}\n{system_prefix}".encode("utf-8")).hexdigest()[:16]
        display_name = f"tunevlm-prefix-{digest}"

        try:
            now = datetime.now(timezone.utc)
            for existing in client.caches.list():
                if getattr(existing, "display_name", None) != display_name:
                    continue
                exp = getattr(existing, "expire_time", None)
                if exp is not None:
                    if isinstance(exp, str):
                        exp = datetime.fromisoformat(exp.replace("Z", "+00:00"))
                    if exp.tzinfo is None:
                        exp = exp.replace(tzinfo=timezone.utc)
                    if (exp - now).total_seconds() >= min_remaining_sec:
                        return str(existing.name)

            created = client.caches.create(
                model=self.model,
                config=types.CreateCachedContentConfig(
                    display_name=display_name,
                    system_instruction=system_prefix,
                    ttl=f"{int(ttl_seconds)}s",
                ),
            )
            return str(created.name)
        except Exception as exc:
            print(
                f"[gemini] Warning: explicit context cache unavailable ({exc}); "
                "falling back to implicit system_instruction caching."
            )
            return None

    def warm_implicit_prefix_cache(
        self,
        *,
        system_prefix: str,
        thinking_level: str = "low",
    ) -> bool:
        """Fire one tiny request with the exact system_prefix to warm Gemini implicit prefix caching (~$0.03)."""
        if not system_prefix:
            return False
        try:
            from google.genai import types

            client = self._ensure_client()
            resp = client.models.generate_content(
                model=self.model,
                contents=[types.Content(role="user", parts=[types.Part.from_text(text="Reply OK.")])],
                config=types.GenerateContentConfig(
                    system_instruction=system_prefix,
                    max_output_tokens=32,
                    thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
                ),
            )
            um = parse_usage_metadata(getattr(resp, "usage_metadata", None))
            print(
                f"[gemini] Warmed implicit prefix cache for {self.model} "
                f"(prompt={um.prompt_tokens}, cached={um.cached_tokens}, hit={um.cache_hit_ratio*100:.1f}%)",
                flush=True,
            )
            return True
        except Exception as exc:
            print(f"[gemini] Warning: implicit cache warmup skipped ({exc})", flush=True)
            return False

    def generate_realtime(
        self,
        *,
        system_prefix: str,
        media_paths: list[Path],
        prompt_text: str,
        response_schema_cls: type[BaseModel] | None,
        thinking_level: str = "medium",
        max_output_tokens: int = 32768,
        cached_content_name: str | None = None,
    ) -> tuple[dict[str, Any], TokenUsage, float]:
        """Run one synchronous multimodal Gemini 4 call (structured JSON or free-form Strudel JS)."""
        from google.genai import types

        client = self._ensure_client()
        parts: list[Any] = []
        for path in media_paths:
            raw, mime = _encode_media_bytes(path, compress_wav_to_mp3=True)
            parts.append(types.Part.from_bytes(data=raw, mime_type=mime))
        parts.append(types.Part.from_text(text=prompt_text))

        cfg_kwargs: dict[str, Any] = {
            "max_output_tokens": max_output_tokens,
            "thinking_config": types.ThinkingConfig(thinking_level=thinking_level),
        }
        if response_schema_cls is not None:
            schema = _strip_unsupported_schema_fields(response_schema_cls.model_json_schema())
            cfg_kwargs["response_mime_type"] = "application/json"
            cfg_kwargs["response_json_schema"] = schema
        if cached_content_name:
            cfg_kwargs["cached_content"] = cached_content_name
        elif system_prefix:
            cfg_kwargs["system_instruction"] = system_prefix
        config = types.GenerateContentConfig(**cfg_kwargs)
        response = client.models.generate_content(
            model=self.model,
            contents=[types.Content(role="user", parts=parts)],
            config=config,
        )
        raw_text = (response.text or "").strip()
        if response_schema_cls is None:
            code = extract_strudel_code_from_text(raw_text)
            if not code:
                raise ValueError("Empty Strudel code in free-form response")
            parsed: dict[str, Any] = {"strudel_code": code}
        else:
            parsed = json.loads(raw_text)
        usage = parse_usage_metadata(getattr(response, "usage_metadata", None))
        cost = compute_cost_usd(
            usage,
            model=self.model,
            execution_mode="realtime",
            pricing_cfg=self.pricing_cfg,
        )
        return parsed, usage, cost

    def submit_batch_file(self, input_jsonl: Path, *, display_name: str) -> str:
        """Upload a mini-batch JSONL via Files API and launch a Gemini Batch job."""
        from google.genai import types

        client = self._ensure_client()
        uploaded = client.files.upload(
            file=str(input_jsonl),
            config=types.UploadFileConfig(display_name=display_name, mime_type="jsonl"),
        )
        job = client.batches.create(
            model=self.model,
            src=uploaded.name,
            config={"display_name": display_name},
        )
        return str(job.name)

    def get_batch_status(self, job_name: str) -> dict[str, Any]:
        """Inspect current status and result file name of a Gemini Batch job."""
        client = self._ensure_client()
        job = client.batches.get(name=job_name)
        state = str(getattr(job.state, "name", job.state))
        dest_file = getattr(getattr(job, "dest", None), "file_name", None)
        err = getattr(job, "error", None)
        return {
            "job_name": job_name,
            "state": state,
            "dest_file_name": dest_file,
            "error": str(err) if err else None,
        }

    def download_batch_results(self, dest_file_name: str, output_jsonl: Path) -> Path:
        """Download completed Gemini Batch output JSONL."""
        client = self._ensure_client()
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        content = client.files.download(file=dest_file_name)
        if isinstance(content, bytes):
            output_jsonl.write_bytes(content)
        else:
            output_jsonl.write_text(str(content), encoding="utf-8")
        return output_jsonl


def parse_batch_output_line(
    raw_line: dict[str, Any],
    *,
    model: str,
    pricing_cfg: dict[str, Any],
    freeform_code: bool = False,
) -> tuple[str, dict[str, Any] | None, TokenUsage, float, str | None]:
    """Parse one line from a completed Gemini Batch output JSONL."""
    key = str(raw_line.get("key", ""))
    if "error" in raw_line and raw_line["error"]:
        return key, None, TokenUsage(), 0.0, str(raw_line["error"])

    resp = raw_line.get("response", {})
    usage = parse_usage_metadata(resp.get("usageMetadata") or resp.get("usage_metadata"))
    cost = compute_cost_usd(usage, model=model, execution_mode="batch", pricing_cfg=pricing_cfg)

    candidates = resp.get("candidates", [])
    if not candidates:
        return key, None, usage, cost, "Batch response had zero candidates"

    parts = candidates[0].get("content", {}).get("parts", [])
    text_chunks = [p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought")]
    raw_text = "".join(text_chunks).strip()
    if not raw_text:
        return key, None, usage, cost, "Empty text payload in batch response"
    if freeform_code:
        code = extract_strudel_code_from_text(raw_text)
        if not code:
            return key, None, usage, cost, "Empty Strudel code in free-form batch response"
        return key, {"strudel_code": code}, usage, cost, None
    try:
        parsed = json.loads(raw_text)
    except ValueError as exc:
        return key, None, usage, cost, f"Invalid JSON response: {exc}"
    return key, parsed, usage, cost, None
