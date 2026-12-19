"""Stage 3 Audio-Reward GRPO trainer for Gemma 4 12B (TRL GRPOTrainer + merged Stage 2 base + fresh LoRA)."""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tunevlm.train.formatting import _subsample_indices, example_to_gemma4_messages, load_packed_jsonl
from tunevlm.train.rewards import StrudelGRPORewardFunction
from tunevlm.train.sft import _ListDataset, merge_lora_adapter
from tunevlm.train.tracking import (
    build_volume_commit_callback,
    configure_wandb_env,
    push_checkpoint_to_hf,
    resolve_target_hub_repo,
)


def _prepare_grpo_rows(
    rows: list[dict[str, Any]],
    *,
    data_root: Path,
    system_prompt: str,
    prefer_mp4: bool,
    max_video_frames: int,
    video_reward_keyframes: int,
    hf_dataset_repo: str | None,
) -> list[dict[str, Any]]:
    """Build TRL GRPOTrainer rows carrying Gemma 4 multimodal `prompt` messages + reward metadata columns."""
    out: list[dict[str, Any]] = []
    for r in rows:
        msgs = example_to_gemma4_messages(
            r,
            data_root=data_root,
            system_prompt=system_prompt,
            prefer_mp4=prefer_mp4,
            max_video_frames=max_video_frames,
            include_target_assistant=False,
            hf_dataset_repo=hf_dataset_repo,
        )
        pstyle = str(r.get("prompt_style") or "rl_text")
        rl_mod = pstyle.replace("rl_", "", 1) if pstyle.startswith("rl_") else "text"
        user_txt = str((r.get("messages") or [{}])[0].get("content") or "")
        visual_rels: list[str] = []
        if r.get("images"):
            visual_rels = [str(p) for p in r["images"][:1] if p]
        elif r.get("video_frames"):
            frames = [str(p) for p in r["video_frames"] if p]
            if frames:
                idxs = _subsample_indices(len(frames), max(1, video_reward_keyframes))
                visual_rels = [frames[i] for i in idxs]

        out.append(
            {
                "example_id": r["example_id"],
                "prompt": msgs,
                "rl_modality": rl_mod,
                "prompt_text": user_txt,
                "duration_sec": float(r.get("duration_sec") or 20.0),
                "visual_rels_json": json.dumps(visual_rels),
                "scene_cuts_json": json.dumps(r.get("scene_cuts") or []),
            }
        )
    return out


def run_grpo_stage(
    cfg: dict[str, Any],
    *,
    smoke_steps: int | None = None,
    limit: int | None = None,
    merged_sft_model_override: str | None = None,
    output_dir_override: str | None = None,
    dry_run: bool = False,
    push_to_hub_repo: str | None = None,
    no_push_to_hub: bool = False,
    on_checkpoint_save: Callable[[], None] | None = None,
    on_model_loaded: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run Stage 3 Audio-Reward GRPO starting from the merged Stage 2 SFT checkpoint."""
    data_root = Path(cfg["paths"]["data_root"])
    hf_repo = cfg["paths"].get("hf_dataset_repo")
    gcfg = cfg["grpo"]
    vcfg = cfg.get("video", {})

    rl_jsonl = data_root / cfg["dataset_file"]
    if not rl_jsonl.is_file():
        raise FileNotFoundError(f"Missing packed RL pool: {rl_jsonl}")

    raw_rows = load_packed_jsonl(rl_jsonl, limit=limit)
    if not raw_rows:
        raise ValueError(f"No RL prompts loaded from {rl_jsonl}")

    merged_model_path = (
        Path(merged_sft_model_override)
        if merged_sft_model_override
        else Path(cfg["paths"]["checkpoints_dir"]) / gcfg["merged_sft_model_subdir"]
    )
    out_dir = (
        Path(output_dir_override)
        if output_dir_override
        else Path(cfg["paths"]["checkpoints_dir"]) / gcfg["output_subdir"]
    )
    mod_counts = dict(Counter(r.get("prompt_style", "rl_text") for r in raw_rows))

    if dry_run:
        sample_prepared = _prepare_grpo_rows(
            raw_rows[:6],
            data_root=data_root,
            system_prompt=cfg.get("system_prompt", ""),
            prefer_mp4=bool(vcfg.get("prefer_mp4", True)),
            max_video_frames=int(vcfg.get("max_frames", 24)),
            video_reward_keyframes=int(cfg["reward"].get("video_reward_keyframes", 6)),
            hf_dataset_repo=hf_repo,
        )
        return {
            "dry_run": True,
            "stage_name": cfg["stage_name"],
            "merged_sft_model": str(merged_model_path),
            "dataset_file": str(rl_jsonl),
            "total_rl_prompts": len(raw_rows),
            "modality_counts": mod_counts,
            "output_dir": str(out_dir),
            "sample_preview": [
                {"example_id": x["example_id"], "rl_modality": x["rl_modality"], "prompt_turns": len(x["prompt"])}
                for x in sample_prepared[:4]
            ],
        }

    if not merged_model_path.is_dir():
        raise FileNotFoundError(
            f"Merged Stage 2 SFT checkpoint not found: {merged_model_path}. "
            "Run Stage 2 SFT with merge_on_complete=true (or `tunevlm train merge`) first."
        )

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    processor = AutoProcessor.from_pretrained(str(merged_model_path), token=token)
    if hasattr(processor, "video_processor") and processor.video_processor is not None:
        if not bool(vcfg.get("prefer_mp4", False)):
            if hasattr(processor.video_processor, "do_sample_frames"):
                processor.video_processor.do_sample_frames = False
        elif hasattr(processor.video_processor, "num_frames"):
            processor.video_processor.num_frames = int(vcfg.get("max_frames", 24))

    dtype_name = str(cfg["model"].get("dtype", "bfloat16"))
    torch_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
    model = AutoModelForMultimodalLM.from_pretrained(
        str(merged_model_path),
        dtype=torch_dtype,
        device_map="auto",
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
    )
    model.config.use_cache = False

    lcfg = cfg["lora"]
    peft_cfg = LoraConfig(
        r=int(lcfg.get("r", 32)),
        lora_alpha=int(lcfg.get("lora_alpha", 64)),
        lora_dropout=float(lcfg.get("lora_dropout", 0.05)),
        bias=str(lcfg.get("bias", "none")),
        target_modules=list(lcfg["target_modules"]),
        task_type="CAUSAL_LM",
    )

    prepared = _prepare_grpo_rows(
        raw_rows,
        data_root=data_root,
        system_prompt=cfg.get("system_prompt", ""),
        prefer_mp4=bool(vcfg.get("prefer_mp4", True)),
        max_video_frames=int(vcfg.get("max_frames", 24)),
        video_reward_keyframes=int(cfg["reward"].get("video_reward_keyframes", 6)),
        hf_dataset_repo=hf_repo,
    )
    # Use map-style Python dataset to avoid PyArrow schema conflicts across mixed text/image/video prompts
    train_ds = _ListDataset(prepared)

    is_smoke = smoke_steps is not None
    report_to, run_name = configure_wandb_env(
        cfg,
        run_name=f"tunevlm-{cfg['stage_name']}",
        is_smoke=is_smoke,
    )
    max_steps = int(smoke_steps) if smoke_steps is not None else int(gcfg.get("max_steps", 300))
    grpo_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "run_name": run_name,
        "max_steps": max_steps,
        "per_device_train_batch_size": int(gcfg.get("per_device_train_batch_size", 1)),
        "gradient_accumulation_steps": int(gcfg.get("gradient_accumulation_steps", 8)),
        "num_generations": int(gcfg.get("num_generations", 6)),
        "max_prompt_length": int(gcfg.get("max_prompt_length", 2560)),
        "max_completion_length": int(gcfg.get("max_completion_length", 3072)),
        "learning_rate": float(gcfg.get("learning_rate", 5.0e-6)),
        "lr_scheduler_type": str(gcfg.get("lr_scheduler_type", "cosine")),
        "beta": float(gcfg.get("beta", 0.04)),
        "temperature": float(gcfg.get("temperature", 1.0)),
        "top_p": float(gcfg.get("top_p", 0.95)),
        "top_k": int(gcfg.get("top_k", 64)),
        "bf16": bool(gcfg.get("bf16", True)),
        "logging_steps": int(gcfg.get("logging_steps", 5)),
        "save_steps": int(gcfg.get("save_steps", 50)),
        "save_total_limit": int(gcfg.get("save_total_limit", 4)),
        "remove_unused_columns": False,
        "report_to": report_to,
        "seed": int(gcfg.get("seed", 2026)),
    }
    import inspect

    grpo_sig = inspect.signature(GRPOConfig.__init__).parameters
    warmup_val = float(gcfg.get("warmup_ratio", 0.05))
    if "warmup_ratio" in grpo_sig:
        grpo_kwargs["warmup_ratio"] = warmup_val
    else:
        grpo_kwargs["warmup_steps"] = warmup_val
    if "chat_template_kwargs" in grpo_sig:
        grpo_kwargs["chat_template_kwargs"] = {
            "enable_thinking": bool(cfg["model"].get("enable_thinking", True))
        }
    grpo_args = GRPOConfig(**grpo_kwargs)

    reward_fn = StrudelGRPORewardFunction(cfg)
    # Fail fast if any required neural reward scorer (CLAP, Audiobox, EmbeddingGemma-2) cannot load
    reward_fn.warmup()
    if on_model_loaded is not None:
        on_model_loaded()

    callbacks = []
    vol_cb = build_volume_commit_callback(on_checkpoint_save)
    if vol_cb is not None:
        callbacks.append(vol_cb)

    trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=[reward_fn],
        args=grpo_args,
        train_dataset=train_ds,
        peft_config=peft_cfg,
        callbacks=callbacks,
    )

    existing_ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    resume_from_ckpt = str(existing_ckpts[-1]) if existing_ckpts else None
    train_result = trainer.train(resume_from_checkpoint=resume_from_ckpt)

    final_adapter = out_dir / "final_adapter"
    final_adapter.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(final_adapter))
    processor.save_pretrained(str(final_adapter))
    if on_checkpoint_save is not None:
        on_checkpoint_save()

    summary: dict[str, Any] = {
        "stage_name": cfg["stage_name"],
        "merged_sft_model": str(merged_model_path),
        "total_rl_prompts": len(raw_rows),
        "modality_counts": mod_counts,
        "global_step": int(train_result.global_step),
        "final_adapter_dir": str(final_adapter),
    }

    if bool(gcfg.get("merge_on_complete", True)) and not is_smoke:
        del trainer, model
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        merged_dir = out_dir / "merged_model"
        merge_lora_adapter(
            base_model_id=str(merged_model_path),
            adapter_dir=final_adapter,
            merged_output_dir=merged_dir,
            dtype=dtype_name,
        )
        summary["merged_model_dir"] = str(merged_dir)
        if on_checkpoint_save is not None:
            on_checkpoint_save()

    summary_file = out_dir / "grpo_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    target_repo = resolve_target_hub_repo(
        cfg,
        stage_cfg_key="grpo",
        override=push_to_hub_repo,
        no_push=no_push_to_hub,
        is_smoke=is_smoke,
    )
    if target_repo:
        primary_src = Path(summary.get("merged_model_dir", str(final_adapter)))
        push_checkpoint_to_hf(
            repo_id=target_repo,
            primary_dir=primary_src,
            adapter_dir=final_adapter,
            summary_file=summary_file,
            private=bool((cfg.get("huggingface") or {}).get("private", True)),
            commit_message=f"TuneVLM Stage 3 GRPO ({train_result.global_step} steps)",
        )
        summary["hf_hub_repo"] = target_repo
        summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if on_checkpoint_save is not None:
        on_checkpoint_save()
    return summary
