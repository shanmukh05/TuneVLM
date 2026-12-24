"""Credential-free bounded Node Strudel verifier with sound catalog validation."""

from __future__ import annotations

import json
import os
import re
import selectors
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

REPO_ROOT = (
    Path(os.environ.get("TUNEVLM_REPO_ROOT") or os.environ["TUNELM_REPO_ROOT"])
    if (os.environ.get("TUNEVLM_REPO_ROOT") or os.environ.get("TUNELM_REPO_ROOT"))
    else Path(__file__).resolve().parents[3]
)


@lru_cache(maxsize=4)
def load_sound_catalog(catalog_path: Path | None = None) -> tuple[str, frozenset[str]]:
    path = catalog_path or (REPO_ROOT / "configs" / "registry" / "sounds.yaml")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    version = str(data.get("version", "unknown"))
    keys = set(data.get("sounds", {}).keys())
    extra_path = path.parent / "strudel_prebaked.yaml"
    if extra_path.is_file():
        extra = yaml.safe_load(extra_path.read_text(encoding="utf-8")) or {}
        keys.update(str(k) for k in extra.get("sounds", []))
    return version, frozenset(keys)


@dataclass
class VerificationResult:
    valid: bool
    stage: str
    error_code: str | None = None
    error: str | None = None
    normalized_code: str | None = None
    cpm: float | None = None
    cycles: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)
    sounds: list[str] = field(default_factory=list)
    unknown_sounds: list[str] = field(default_factory=list)
    onset_count: int = 0
    has_form_modifiers: bool = False
    duration_ms: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "stage": self.stage,
            "error_code": self.error_code,
            "error": self.error,
            "cpm": self.cpm,
            "cycles": self.cycles,
            "onset_count": self.onset_count,
            "sounds": self.sounds,
            "unknown_sounds": self.unknown_sounds,
            "methods": self.methods,
            "has_form_modifiers": self.has_form_modifiers,
            "duration_ms": self.duration_ms,
        }


_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
_TOP_DECL_RE = re.compile(r"(?m)^\s*(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=")
_STEM_BUILDER_RE = re.compile(r"\b(?:arrange|stack)\s*\(")
_STEM_SOUND_RE = re.compile(r"\.(?:s|bank|piano)\s*\(")
_STEM_MIX_RE = re.compile(r"\.(?:gain|orbit)\s*\(")


def _find_unused_voice_vars(code: str) -> list[str]:
    """Detect full instrument stems (e.g. `const bass = arrange(...).s(...)`) never played via `$:` or referenced."""
    no_comments = _LINE_COMMENT_RE.sub("", _BLOCK_COMMENT_RE.sub("", code))
    matches = list(_TOP_DECL_RE.finditer(no_comments))
    unused: list[str] = []
    for idx, m in enumerate(matches):
        var_name = m.group(1)
        body_start = m.end()
        # Slice until next top-level declaration or `$:` statement
        next_decl = matches[idx + 1].start() if idx + 1 < len(matches) else len(no_comments)
        next_play = no_comments.find("$:", body_start)
        body_end = min(next_decl, next_play) if next_play != -1 else next_decl
        body = no_comments[body_start:body_end]
        is_full_stem = bool(
            _STEM_BUILDER_RE.search(body)
            or (_STEM_SOUND_RE.search(body) and _STEM_MIX_RE.search(body))
        )
        if not is_full_stem:
            continue
        occurrences = len(re.findall(rf"\b{re.escape(var_name)}\b", no_comments))
        if occurrences <= 1:
            unused.append(var_name)
    return unused


class _OutputLimit(RuntimeError):
    """Raised when child process output exceeds bounded buffer."""


@dataclass(frozen=True)
class StrudelVerifier:
    timeout_sec: float = 12.0
    max_events: int = 30000
    heap_mb: int = 512
    catalog_path: Path | None = None

    def verify(self, code: str, *, cycles: int = 24) -> VerificationResult:
        if not isinstance(code, str) or not code.strip():
            return VerificationResult(False, "request", "EMPTY_CODE", "Empty Strudel code")
        if len(code.encode("utf-8")) > 200_000:
            return VerificationResult(False, "request", "CODE_LIMIT", "Code exceeds 200 KB")

        payload = {
            "schema_version": 2,
            "request_id": uuid4().hex,
            "operation": "verify",
            "code": code,
            "cycles": max(1, min(128, int(cycles))),
            "max_events": self.max_events,
        }
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="tunevlm-verify-") as cwd:
            try:
                raw, returncode = _run_node(payload, cwd, self.timeout_sec, self.heap_mb)
            except FileNotFoundError:
                return VerificationResult(
                    False, "runtime_setup", "NODE_MISSING", "Node.js not found"
                )
            except subprocess.TimeoutExpired:
                return VerificationResult(False, "timeout", "TIMEOUT", "Verifier deadline exceeded")
            except _OutputLimit:
                return VerificationResult(
                    False, "protocol", "OUTPUT_LIMIT", "Output exceeded 32 MiB"
                )

        elapsed_ms = round((time.monotonic() - start) * 1000.0, 2)
        parsed = _decode_response(raw, returncode)
        if not parsed.get("valid"):
            return VerificationResult(
                valid=False,
                stage=str(parsed.get("stage", "evaluate")),
                error_code=str(parsed.get("error_code", "VERIFY_FAILED")),
                error=str(parsed.get("error", "Unknown verification error")),
                duration_ms=elapsed_ms,
            )

        _, valid_sounds = load_sound_catalog(self.catalog_path)
        used_sounds = [str(s) for s in parsed.get("sounds", [])]
        unknown = sorted(set(used_sounds) - valid_sounds)
        events = list(parsed.get("events", []))
        methods_list = [str(m) for m in parsed.get("methods", [])]
        onset_count = sum(1 for ev in events if ev.get("onset"))
        form_mods = bool(
            {"mask", "when", "arrange", "struct", "every", "chunk"} & set(methods_list)
        )

        if unknown:
            return VerificationResult(
                valid=False,
                stage="sound_catalog",
                error_code="UNKNOWN_SOUND",
                error="Unknown sounds not in verified catalog: " + ", ".join(unknown),
                normalized_code=parsed.get("normalized_code"),
                cpm=parsed.get("cpm"),
                cycles=int(parsed.get("cycles", 0)),
                methods=methods_list,
                sounds=used_sounds,
                unknown_sounds=unknown,
                onset_count=onset_count,
                has_form_modifiers=form_mods,
                duration_ms=elapsed_ms,
            )

        unused_voices = _find_unused_voice_vars(code)
        if unused_voices:
            return VerificationResult(
                valid=False,
                stage="unused_voice",
                error_code="UNUSED_VOICE",
                error="Defined voice variable(s) never played with $: " + ", ".join(unused_voices),
                normalized_code=parsed.get("normalized_code"),
                cpm=parsed.get("cpm"),
                cycles=int(parsed.get("cycles", 0)),
                methods=methods_list,
                sounds=used_sounds,
                onset_count=onset_count,
                has_form_modifiers=form_mods,
                duration_ms=elapsed_ms,
            )

        return VerificationResult(
            valid=True,
            stage="passed",
            normalized_code=parsed.get("normalized_code"),
            cpm=parsed.get("cpm"),
            cycles=int(parsed.get("cycles", 0)),
            events=events,
            methods=methods_list,
            sounds=used_sounds,
            onset_count=onset_count,
            has_form_modifiers=form_mods,
            duration_ms=elapsed_ms,
        )


def _run_node(payload: dict[str, Any], cwd: str, timeout: float, heap_mb: int) -> tuple[str, int]:
    started = time.monotonic()
    runtime_js = REPO_ROOT / "verifier" / "runtime.mjs"
    with tempfile.TemporaryFile() as request_file:
        request_file.write(json.dumps(payload).encode("utf-8"))
        request_file.seek(0)
        with subprocess.Popen(
            [
                "node",
                f"--max-old-space-size={heap_mb}",
                "--disable-proto=delete",
                str(runtime_js),
            ],
            stdin=request_file,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env={"PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")},
        ) as child:
            try:
                raw = _collect_stdout(child, timeout)
                remaining = max(0.05, timeout - (time.monotonic() - started))
                return raw, child.wait(timeout=remaining)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()


def _collect_stdout(child: subprocess.Popen[bytes], timeout: float) -> str:
    deadline = time.monotonic() + timeout
    out = bytearray()
    total = 0
    with selectors.DefaultSelector() as sel:
        assert child.stdout is not None and child.stderr is not None
        sel.register(child.stdout, selectors.EVENT_READ)
        sel.register(child.stderr, selectors.EVENT_READ)
        while sel.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(child.args, timeout)
            for key, _ in sel.select(remaining):
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    sel.unregister(key.fileobj)
                    continue
                total += len(chunk)
                if total > 32 * 1024 * 1024:
                    raise _OutputLimit()
                if key.fileobj is child.stdout:
                    out.extend(chunk)
    return out.decode("utf-8", errors="replace")


def _decode_response(raw: str, returncode: int) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {
            "valid": False,
            "stage": "runtime_setup",
            "error_code": "WORKER_EXIT",
            "error": f"Node verifier exited without JSON (code {returncode})",
        }
    if not isinstance(parsed, dict) or parsed.get("schema_version") != 2:
        return {
            "valid": False,
            "stage": "protocol",
            "error_code": "INVALID_RESPONSE",
            "error": "Unexpected verifier payload",
        }
    return parsed
