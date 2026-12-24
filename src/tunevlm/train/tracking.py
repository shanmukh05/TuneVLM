"""Shared W&B experiment tracking, Modal Volume checkpoint-commit callbacks, and HF model/eval publishing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable


def configure_wandb_env(
    cfg: dict[str, Any],
    *,
    run_name: str,
    is_smoke: bool = False,
) -> tuple[str, str]:
    """Configure W&B env vars for HF Trainer / TRL GRPOTrainer; return `(report_to, run_name)`."""
    wcfg = cfg.get("wandb") or {}
    enabled = bool(wcfg.get("enabled", True))
    full_name = f"{run_name}-smoke" if is_smoke else run_name

    if not enabled:
        return "none", full_name

    if not os.environ.get("WANDB_API_KEY"):
        print("[wandb] WANDB_API_KEY not set in environment; disabling W&B logging (report_to='none').", flush=True)
        return "none", full_name

    project = os.environ.get("WANDB_PROJECT") or str(wcfg.get("project") or "tunevlm")
    os.environ["WANDB_PROJECT"] = project
    if wcfg.get("entity") and not os.environ.get("WANDB_ENTITY"):
        os.environ["WANDB_ENTITY"] = str(wcfg["entity"])
    tags = list(wcfg.get("tags") or [])
    if is_smoke and "smoke" not in tags:
        tags.append("smoke")
    if tags:
        os.environ["WANDB_TAGS"] = ",".join(tags)
    os.environ.setdefault("WANDB_LOG_MODEL", "false")
    print(f"[wandb] Enabled -> project={project} run_name={full_name}", flush=True)
    return "wandb", full_name


def build_volume_commit_callback(on_checkpoint_save: Callable[[], None] | None) -> Any | None:
    """Return a transformers.TrainerCallback that commits Modal Volume on every checkpoint save."""
    if on_checkpoint_save is None:
        return None
    from transformers import TrainerCallback

    class _ModalVolumeCommitCallback(TrainerCallback):
        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            print(f"[modal-vol] Committing checkpoint at global_step={state.global_step}...", flush=True)
            on_checkpoint_save()
            print(f"[modal-vol] Committed checkpoint at global_step={state.global_step}.", flush=True)

    return _ModalVolumeCommitCallback()


def resolve_target_hub_repo(
    cfg: dict[str, Any],
    *,
    stage_cfg_key: str,
    override: str | None,
    no_push: bool = False,
    is_smoke: bool = False,
) -> str | None:
    """Determine target private HF model repo ID (skipped automatically on `--smoke-steps` unless explicit)."""
    if no_push:
        return None
    if override:
        return override
    if is_smoke:
        return None
    hf_cfg = cfg.get("huggingface") or {}
    if not bool(hf_cfg.get("auto_push_on_complete", True)):
        return None
    return (cfg.get(stage_cfg_key) or {}).get("hub_repo_id")


def push_checkpoint_to_hf(
    *,
    repo_id: str,
    primary_dir: Path,
    adapter_dir: Path | None = None,
    summary_file: Path | None = None,
    private: bool = True,
    commit_message: str = "Upload TuneVLM checkpoint",
) -> str:
    """Push merged model (or final adapter) + optional lora_adapter/ + summary JSON to Private HF Hub."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required to push checkpoints to HuggingFace Hub.")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    print(f"[hf-hub] Uploading {primary_dir} -> {repo_id} (private={private})...", flush=True)
    api.upload_folder(
        folder_path=str(primary_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
    if adapter_dir is not None and adapter_dir.is_dir() and adapter_dir.resolve() != primary_dir.resolve():
        print(f"[hf-hub] Archiving LoRA adapter {adapter_dir} -> {repo_id}/lora_adapter/...", flush=True)
        api.upload_folder(
            folder_path=str(adapter_dir),
            path_in_repo="lora_adapter",
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=["README.md"],
            commit_message=f"{commit_message} (LoRA adapter)",
        )
    if summary_file is not None and summary_file.is_file():
        api.upload_file(
            path_or_fileobj=str(summary_file),
            path_in_repo=summary_file.name,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"{commit_message} ({summary_file.name})",
        )
    print(f"[hf-hub] Push complete -> https://huggingface.co/{repo_id}", flush=True)
    return repo_id


def log_eval_summary_to_wandb(
    cfg: dict[str, Any],
    *,
    run_name: str,
    summary: dict[str, Any],
) -> None:
    """Log Frozen Eval overall & per-modality metrics to W&B if WANDB_API_KEY is available."""
    report_to, full_name = configure_wandb_env(cfg, run_name=f"eval-{run_name}", is_smoke=False)
    if report_to != "wandb":
        return
    try:
        import wandb

        wcfg = cfg.get("wandb") or {}
        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT") or str(wcfg.get("project") or "tunevlm"),
            entity=os.environ.get("WANDB_ENTITY") or wcfg.get("entity"),
            name=full_name,
            job_type="eval_frozen",
            tags=list(wcfg.get("tags") or []) + ["eval_frozen"],
            config={
                "run_name": run_name,
                "model_path": summary.get("model_path"),
                "adapter_path": summary.get("adapter_path"),
            },
            reinit=True,
        )
        flat: dict[str, float] = {}

        def _flatten(prefix: str, d: dict[str, Any]) -> None:
            for k, v in d.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    flat[f"{prefix}/{k}"] = float(v)
                elif isinstance(v, dict) and "mean" in v and isinstance(v["mean"], (int, float)):
                    flat[f"{prefix}/{k}_mean"] = float(v["mean"])
                    if isinstance(v.get("median"), (int, float)):
                        flat[f"{prefix}/{k}_median"] = float(v["median"])

        _flatten("eval_overall", summary.get("overall") or {})
        for mod, md in (summary.get("by_modality") or {}).items():
            _flatten(f"eval_{mod}", md or {})

        wandb.log(flat)
        run.finish()
        print(f"[wandb] Logged {len(flat)} eval metrics for {full_name}.", flush=True)
    except Exception as exc:
        print(f"[wandb] WARNING: Failed to log eval summary to W&B ({exc})", flush=True)


def push_eval_results_to_hf(
    cfg: dict[str, Any],
    *,
    run_name: str,
    out_dir: Path,
) -> str | None:
    """Archive eval_summary.json & predictions.jsonl under code2music-omni/eval_results/<run_name>/."""
    hf_cfg = cfg.get("huggingface") or {}
    if not bool(hf_cfg.get("push_eval_to_dataset_repo", True)):
        return None
    repo_id = cfg["paths"].get("hf_dataset_repo")
    token = os.environ.get("HF_TOKEN")
    if not repo_id or not token:
        return None

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    for fname in ("eval_summary.json", "predictions.jsonl", "metrics.json", "leaderboard.csv", "clip_scores.jsonl"):
        fp = out_dir / fname
        if fp.is_file():
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=f"eval_results/{run_name}/{fname}",
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Archive TuneVLM eval: {run_name} ({fname})",
            )
    print(f"[hf-hub] Archived eval results -> {repo_id}/eval_results/{run_name}/", flush=True)
    return f"{repo_id}/eval_results/{run_name}"
