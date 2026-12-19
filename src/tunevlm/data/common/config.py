"""Typed YAML configuration loader merging base.yaml + stage YAML + pricing.yaml."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = (
    Path(os.environ.get("TUNEVLM_REPO_ROOT") or os.environ["TUNELM_REPO_ROOT"])
    if (os.environ.get("TUNEVLM_REPO_ROOT") or os.environ.get("TUNELM_REPO_ROOT"))
    else Path(__file__).resolve().parents[4]
)

STAGE_CONFIG_MAP = {
    "01_text_to_strudel": "configs/data/01_text_to_strudel.yaml",
    "02_strudel_edits": "configs/data/02_strudel_edits.yaml",
    "03_image_to_strudel": "configs/data/03_image_to_strudel.yaml",
    "04_video_to_strudel": "configs/data/04_video_to_strudel.yaml",
    "06_rl_pool": "configs/data/06_rl_pool.yaml",
    "07_pack_splits": "configs/data/07_pack_splits.yaml",
}

STAGE_ALIASES = {
    "1a": "01_text_to_strudel",
    "text": "01_text_to_strudel",
    "1b": "02_strudel_edits",
    "edits": "02_strudel_edits",
    "2a": "03_image_to_strudel",
    "image": "03_image_to_strudel",
    "2b": "04_video_to_strudel",
    "video": "04_video_to_strudel",
    "3a": "06_rl_pool",
    "rl": "06_rl_pool",
    "pack": "07_pack_splits",
}


def resolve_stage_id(name: str) -> str:
    key = name.strip().lower()
    if key in STAGE_CONFIG_MAP:
        return key
    if key in STAGE_ALIASES:
        return STAGE_ALIASES[key]
    raise ValueError(f"Unknown stage '{name}'. Valid stages: {', '.join(STAGE_CONFIG_MAP)}")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_base_config(base_path: Path | None = None) -> dict[str, Any]:
    path = base_path or (REPO_ROOT / "configs" / "data" / "base.yaml")
    return _read_yaml(path)


def load_pricing_config(pricing_path: Path | None = None) -> dict[str, Any]:
    path = pricing_path or (REPO_ROOT / "configs" / "data" / "pricing.yaml")
    return _read_yaml(path)


def load_stage_config(
    stage: str,
    *,
    tier: str | None = None,
    data_root: Path | None = None,
    model_override: str | None = None,
    execution_mode: str | None = None,
) -> dict[str, Any]:
    """Load merged config for a stage with optional CLI overrides."""
    stage_id = resolve_stage_id(stage)
    base = load_base_config()
    stage_cfg = _read_yaml(REPO_ROOT / STAGE_CONFIG_MAP[stage_id])
    merged = _deep_merge(base, stage_cfg)
    merged["pricing"] = load_pricing_config(REPO_ROOT / merged["paths"]["pricing_config"])

    if tier:
        merged["tier"] = tier
    if data_root:
        merged["paths"]["data_root"] = str(data_root)
    if model_override:
        merged["teacher"]["model"] = model_override
        merged["teacher"]["_cli_model_override"] = True
    if execution_mode:
        merged["teacher"]["execution_mode"] = execution_mode

    return merged


def resolve_tier_value(mapping: dict[str, Any] | int, tier: str) -> int:
    if isinstance(mapping, int):
        return mapping
    if tier not in mapping:
        raise KeyError(f"Tier '{tier}' not found in {list(mapping.keys())}")
    return int(mapping[tier])


def stage_dir(
    cfg: dict[str, Any], stage_id: str | None = None, *, use_modal_root: bool = False
) -> Path:
    sid = stage_id or cfg["stage_id"]
    root_key = "modal_data_root" if use_modal_root else "data_root"
    root = Path(cfg["paths"][root_key])
    if not root.is_absolute():
        root = REPO_ROOT / root
    return root / "stages" / sid


def data_root_path(cfg: dict[str, Any], *, use_modal_root: bool = False) -> Path:
    root_key = "modal_data_root" if use_modal_root else "data_root"
    root = Path(cfg["paths"][root_key])
    return root if root.is_absolute() else (REPO_ROOT / root)


_NON_AUDIO_DOC_HEADINGS = (
    "## Retrieval Index & Canonical Documentation Map",
    "### 3.7 Xenharmonic & Microtonal Functions (Experimental)",
    "### 3.8 Strudel vs TidalCycles",
    "### 4.4. MIDI, OSC & MQTT",
    "### 5.11. Stepwise Functions *(Experimental)*",
    "### 6.2 Visual Feedback Widgets",
    "### 6.3 Music Metadata Tags",
    "### 6.4 Mondo Notation",
    "### 6.5 Hydra Visual Live Coding",
    "### 6.6 CSound Integration (Experimental)",
    "### 6.7 Input Devices & Device Motion",
    "### 6.8 Offline PWA, Core Pattern Model & FAQ",
)


def _strip_non_audio_doc_sections(text: str) -> str:
    """Remove strictly non-audio/browser-only sections (MIDI/OSC/Hydra/CSound/PWA) while keeping 100% of synthesis & pattern docs."""
    out_lines: list[str] = []
    skip_level: int | None = None
    for line in text.splitlines():
        stripped = line.strip()
        heading_level = 0
        if stripped.startswith("### "):
            heading_level = 3
        elif stripped.startswith("## "):
            heading_level = 2
        elif stripped.startswith("# "):
            heading_level = 1

        if heading_level:
            if any(stripped.startswith(h) for h in _NON_AUDIO_DOC_HEADINGS):
                skip_level = heading_level
                continue
            if skip_level is not None and heading_level <= skip_level:
                skip_level = None

        if skip_level is None:
            out_lines.append(line)
    return "\n".join(out_lines).strip()


def load_immutable_system_prefix(cfg: dict[str, Any]) -> str:
    """Build the immutable cache prefix: assets/strudel_llms.txt + prompts/system_global_rules.md."""
    docs_path = REPO_ROOT / cfg["paths"]["strudel_docs"]
    rules_path = REPO_ROOT / cfg["paths"]["prompts_dir"] / "system_global_rules.md"
    docs_text = docs_path.read_text(encoding="utf-8").strip()
    if bool(cfg.get("teacher", {}).get("strip_non_audio_docs", True)):
        docs_text = _strip_non_audio_doc_sections(docs_text)
    rules_text = rules_path.read_text(encoding="utf-8").strip()
    return f"{docs_text}\n\n---\n\n{rules_text}\n"


def load_transcribe_system_prefix(cfg: dict[str, Any]) -> str:
    """Build the focused Call-1 cache prefix: compacted strudel_llms_teacher.txt + prompts/system_transcribe_rules.md."""
    rel_docs = cfg["paths"].get("strudel_teacher_docs") or cfg["paths"]["strudel_docs"]
    docs_path = REPO_ROOT / rel_docs
    if not docs_path.is_file():
        docs_path = REPO_ROOT / cfg["paths"]["strudel_docs"]
    rules_path = REPO_ROOT / cfg["paths"]["prompts_dir"] / "system_transcribe_rules.md"
    docs_text = docs_path.read_text(encoding="utf-8").strip()
    if bool(cfg.get("teacher", {}).get("strip_non_audio_docs", True)):
        docs_text = _strip_non_audio_doc_sections(docs_text)
    rules_text = rules_path.read_text(encoding="utf-8").strip()
    return f"{docs_text}\n\n---\n\n{rules_text}\n"


def load_enrich_system_prefix(cfg: dict[str, Any]) -> str:
    """Build the lightweight Call-2 text-only system prompt (NO strudel_llms.txt needed)."""
    rules_path = REPO_ROOT / cfg["paths"]["prompts_dir"] / "system_enrich_rules.md"
    return rules_path.read_text(encoding="utf-8").strip() + "\n"


def load_prompt_template(cfg: dict[str, Any], filename: str) -> str:
    path = REPO_ROOT / cfg["paths"]["prompts_dir"] / filename
    return path.read_text(encoding="utf-8")
