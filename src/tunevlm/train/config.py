"""Configuration loader for TuneVLM post-training & frozen benchmark evaluation."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = (
    Path(os.environ.get("TUNEVLM_REPO_ROOT") or os.environ["TUNELM_REPO_ROOT"])
    if (os.environ.get("TUNEVLM_REPO_ROOT") or os.environ.get("TUNELM_REPO_ROOT"))
    else Path(__file__).resolve().parents[3]
)
TRAIN_CONFIGS_DIR = REPO_ROOT / "configs" / "train"

STAGE_CONFIG_ALIASES: dict[str, str] = {
    "sft1": "sft_stage1",
    "stage1": "sft_stage1",
    "sft_stage1": "sft_stage1",
    "sft2": "sft_stage2",
    "stage2": "sft_stage2",
    "sft_stage2": "sft_stage2",
    "grpo": "grpo_stage3",
    "stage3": "grpo_stage3",
    "rl": "grpo_stage3",
    "grpo_stage3": "grpo_stage3",
    "eval": "eval_frozen",
    "eval_frozen": "eval_frozen",
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def resolve_train_stage(name: str) -> str:
    key = name.strip().lower()
    if key in STAGE_CONFIG_ALIASES:
        return STAGE_CONFIG_ALIASES[key]
    raise ValueError(
        f"Unknown train/eval stage '{name}'. Valid options: {sorted(set(STAGE_CONFIG_ALIASES.values()))}"
    )


def load_train_config(
    stage_or_path: str | Path,
    *,
    data_root: str | Path | None = None,
    checkpoints_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    base_model_id: str | None = None,
) -> dict[str, Any]:
    """Load configs/train/base.yaml deep-merged with a stage YAML (or custom YAML path)."""
    base_path = TRAIN_CONFIGS_DIR / "base.yaml"
    base_cfg = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}

    candidate = Path(stage_or_path)
    if candidate.is_file():
        stage_cfg = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
    else:
        canonical = resolve_train_stage(str(stage_or_path))
        stage_path = TRAIN_CONFIGS_DIR / f"{canonical}.yaml"
        stage_cfg = yaml.safe_load(stage_path.read_text(encoding="utf-8")) or {}

    cfg = _deep_merge(base_cfg, stage_cfg)

    env_root = os.environ.get("TUNEVLM_DATA_ROOT") or os.environ.get("TUNELM_DATA_ROOT")
    if data_root is not None:
        cfg["paths"]["data_root"] = str(data_root)
    elif env_root:
        cfg["paths"]["data_root"] = env_root

    if checkpoints_dir is not None:
        cfg["paths"]["checkpoints_dir"] = str(checkpoints_dir)
    elif env_root and str(env_root).startswith("/vol/"):
        cfg["paths"]["checkpoints_dir"] = cfg["paths"]["modal_checkpoints_dir"]

    if results_dir is not None:
        cfg["paths"]["results_dir"] = str(results_dir)
    elif env_root and str(env_root).startswith("/vol/"):
        cfg["paths"]["results_dir"] = cfg["paths"]["modal_results_dir"]

    if env_root and str(env_root).startswith("/vol/"):
        cfg["paths"]["strudel_asset_cache"] = cfg["paths"]["modal_strudel_asset_cache"]

    if base_model_id:
        cfg["model"]["base_model_id"] = base_model_id

    return cfg
