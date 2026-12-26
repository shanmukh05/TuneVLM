"""Unified Stage 1 (Text + Edits) and Stage 2 (Multimodal Image + Video + Replay) SFT trainer for Gemma 4 12B."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tunevlm.train.formatting import (
    Gemma4MultimodalCollator,
    estimate_row_token_length,
    example_to_gemma4_messages,
    load_packed_jsonl,
)
from tunevlm.train.tracking import (
    build_volume_commit_callback,
    configure_wandb_env,
    push_checkpoint_to_hf,
    resolve_target_hub_repo,
)


def _resolve_checkpoint_path(cfg: dict[str, Any], subdir_or_path: str | None) -> Path | None:
    if not subdir_or_path:
        return None
    p = Path(subdir_or_path)
    if p.is_absolute() or p.exists():
        return p
    return Path(cfg["paths"]["checkpoints_dir"]) / subdir_or_path


def _resolve_attn_implementation(requested: str | None) -> str:
    """Resolve `auto` -> kernels-community/flash-attn2 -> flash_attention_2 -> sdpa safely."""
    req = (requested or "auto").strip()
    if req != "auto":
        return req
    try:
        import torch

        if not torch.cuda.is_available():
            return "sdpa"
        # Check for native flash_attn first (fastest zero-overhead path)
        try:
            import flash_attn  # noqa: F401

            return "flash_attention_2"
        except Exception:
            pass
        # Otherwise prefer HuggingFace `kernels` prebuilt Hopper/Ampere FA2 kernel
        try:
            import kernels  # noqa: F401

            return "kernels-community/flash-attn2"
        except Exception:
            pass
    except Exception:
        pass
    return "sdpa"


def _maybe_patch_liger_gemma4() -> bool:
    """Apply Liger Triton kernels (RMSNorm, GeGLU, RoPE) if supported by installed liger-kernel."""
    try:
        import liger_kernel.transformers as lkt

        for fn_name in ("apply_liger_kernel_to_gemma4", "apply_liger_kernel_to_gemma4_text"):
            fn = getattr(lkt, fn_name, None)
            if callable(fn):
                # Keep cross_entropy=False here because `_TuneVLMTrainer` applies exact softcapped FLCE directly
                try:
                    fn(fused_linear_cross_entropy=False, cross_entropy=False)
                except TypeError:
                    fn()
                print(f"[liger] Applied {fn_name}()", flush=True)
                return True
    except Exception as exc:
        print(f"[liger] Optional model patch skipped ({exc}); fused linear CE still active in Trainer.", flush=True)
    return False


def _load_gemma4_model_and_processor(
    cfg: dict[str, Any],
    *,
    model_path_override: str | None = None,
    resume_adapter: Path | None = None,
    for_training: bool = True,
) -> tuple[Any, Any]:
    """Load `google/gemma-4-12B-it` (or merged checkpoint) + AutoProcessor with optional LoRA attach/resume."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    mcfg = cfg["model"]
    model_id = model_path_override or mcfg["base_model_id"]
    token = os.environ.get("HF_TOKEN")

    if for_training and bool(mcfg.get("use_liger_kernel", True)):
        _maybe_patch_liger_gemma4()

    processor = AutoProcessor.from_pretrained(model_id, token=token)
    if hasattr(processor, "video_processor") and processor.video_processor is not None:
        vcfg = cfg.get("video", {})
        if not bool(vcfg.get("prefer_mp4", False)):
            if hasattr(processor.video_processor, "do_sample_frames"):
                processor.video_processor.do_sample_frames = False
        elif hasattr(processor.video_processor, "num_frames"):
            processor.video_processor.num_frames = int(vcfg.get("max_frames", 24))

    dtype_name = str(mcfg.get("dtype", "bfloat16"))
    torch_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16

    attn_impl = _resolve_attn_implementation(mcfg.get("attn_implementation"))
    load_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "device_map": "auto",
        "token": token,
        "attn_implementation": attn_impl,
    }

    if bool(mcfg.get("load_in_4bit", False)):
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )

    try:
        model = AutoModelForMultimodalLM.from_pretrained(model_id, **load_kwargs)
        print(f"[model] Loaded {model_id} with attn_implementation={attn_impl}", flush=True)
    except Exception as exc:
        if attn_impl != "sdpa":
            print(
                f"[model] attn_implementation={attn_impl!r} unavailable ({exc}); falling back to 'sdpa'.",
                flush=True,
            )
            load_kwargs["attn_implementation"] = "sdpa"
            model = AutoModelForMultimodalLM.from_pretrained(model_id, **load_kwargs)
        else:
            raise
    if for_training:
        model.config.use_cache = False
        if bool(mcfg.get("load_in_4bit", False)):
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=bool(mcfg.get("gradient_checkpointing", True)),
            )
        elif bool(mcfg.get("gradient_checkpointing", True)):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if resume_adapter is not None:
            if not resume_adapter.is_dir():
                raise FileNotFoundError(f"Resume adapter directory not found: {resume_adapter}")
            model = PeftModel.from_pretrained(model, str(resume_adapter), is_trainable=True)
        else:
            lcfg = cfg["lora"]
            peft_cfg = LoraConfig(
                r=int(lcfg.get("r", 32)),
                lora_alpha=int(lcfg.get("lora_alpha", 64)),
                lora_dropout=float(lcfg.get("lora_dropout", 0.05)),
                bias=str(lcfg.get("bias", "none")),
                target_modules=list(lcfg["target_modules"]),
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()
    elif resume_adapter is not None:
        if not resume_adapter.is_dir():
            raise FileNotFoundError(f"Adapter directory not found for inference: {resume_adapter}")
        model = PeftModel.from_pretrained(model, str(resume_adapter), is_trainable=False)

    return model, processor


def merge_lora_adapter(
    *,
    base_model_id: str,
    adapter_dir: Path,
    merged_output_dir: Path,
    dtype: str = "bfloat16",
) -> Path:
    """Merge a LoRA adapter cleanly into a standalone bfloat16 checkpoint (required before Stage 3 GRPO)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    token = os.environ.get("HF_TOKEN")
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    merged_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[merge] Loading base {base_model_id} in {dtype} and merging adapter {adapter_dir}...")
    base = AutoModelForMultimodalLM.from_pretrained(
        base_model_id, dtype=torch_dtype, device_map="auto", token=token
    )
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merged_output_dir), safe_serialization=True)

    processor = AutoProcessor.from_pretrained(str(adapter_dir) if (adapter_dir / "processor_config.json").is_file() else base_model_id, token=token)
    processor.save_pretrained(str(merged_output_dir))
    print(f"[merge] Saved merged standalone model -> {merged_output_dir}")
    return merged_output_dir


class _ListDataset:
    """Minimal torch-compatible map-style dataset holding raw StudentExample dicts (formatted lazily in collator)."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


def _build_sft_dry_run_report(
    cfg: dict[str, Any],
    *,
    rows: list[dict[str, Any]],
    train_jsonl: Path,
    mod_counts: dict[str, int],
    resume_adapter: Path | None,
    out_dir: Path,
) -> dict[str, Any]:
    data_root = Path(cfg["paths"]["data_root"])
    hf_repo = cfg["paths"].get("hf_dataset_repo")
    vcfg = cfg.get("video", {})
    checked = 0
    sample_msgs = []
    seen_mods: set[str] = set()
    for row in rows:
        mod = str(row.get("modality", ""))
        if mod in seen_mods and checked >= 12:
            continue
        msgs = example_to_gemma4_messages(
            row,
            data_root=data_root,
            system_prompt=cfg.get("system_prompt", ""),
            prefer_mp4=bool(vcfg.get("prefer_mp4", False)),
            max_video_frames=int(vcfg.get("max_frames", 24)),
            include_target_assistant=True,
            hf_dataset_repo=hf_repo,
        )
        seen_mods.add(mod)
        checked += 1
        if len(sample_msgs) < 4:
            last_asst = msgs[-1]
            sample_msgs.append(
                {
                    "example_id": row.get("example_id"),
                    "modality": mod,
                    "num_turns": len(msgs),
                    "has_reasoning_content": bool(last_asst.get("reasoning_content")),
                    "target_code_chars": len(str(last_asst.get("content") or "")),
                }
            )
    return {
        "dry_run": True,
        "stage_name": cfg["stage_name"],
        "base_model_id": cfg["model"]["base_model_id"],
        "dataset_file": str(train_jsonl),
        "total_rows": len(rows),
        "modality_counts": mod_counts,
        "resume_adapter": str(resume_adapter) if resume_adapter else None,
        "output_dir": str(out_dir),
        "validated_samples": checked,
        "sample_preview": sample_msgs,
    }


def _build_sft_training_args(
    tcfg: dict[str, Any],
    *,
    out_dir: Path,
    run_name: str,
    report_to: str,
    smoke_steps: int | None,
) -> Any:
    import inspect

    from transformers import TrainingArguments

    max_steps = int(smoke_steps) if smoke_steps is not None else int(tcfg.get("max_steps", -1))
    num_workers = int(tcfg.get("dataloader_num_workers", 4))
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "run_name": run_name,
        "num_train_epochs": float(tcfg.get("num_train_epochs", 2.0)),
        "max_steps": max_steps,
        "per_device_train_batch_size": int(tcfg.get("per_device_train_batch_size", 1)),
        "gradient_accumulation_steps": int(tcfg.get("gradient_accumulation_steps", 16)),
        "learning_rate": float(tcfg.get("learning_rate", 2.0e-4)),
        "lr_scheduler_type": str(tcfg.get("lr_scheduler_type", "cosine")),
        "weight_decay": float(tcfg.get("weight_decay", 0.01)),
        "max_grad_norm": float(tcfg.get("max_grad_norm", 1.0)),
        "bf16": bool(tcfg.get("bf16", True)),
        "optim": str(tcfg.get("optim", "adamw_torch_fused")),
        "logging_steps": int(tcfg.get("logging_steps", 10)),
        "save_strategy": str(tcfg.get("save_strategy", "steps")),
        "save_steps": int(tcfg.get("save_steps", 100)),
        "save_total_limit": int(tcfg.get("save_total_limit", 3)),
        "dataloader_num_workers": num_workers,
        "dataloader_pin_memory": bool(tcfg.get("dataloader_pin_memory", True)),
        "remove_unused_columns": False,
        "report_to": report_to,
        "seed": int(tcfg.get("seed", 2026)),
    }
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    if num_workers > 0:
        if "dataloader_persistent_workers" in ta_sig:
            ta_kwargs["dataloader_persistent_workers"] = bool(tcfg.get("dataloader_persistent_workers", True))
        if "dataloader_prefetch_factor" in ta_sig and tcfg.get("dataloader_prefetch_factor") is not None:
            ta_kwargs["dataloader_prefetch_factor"] = int(tcfg["dataloader_prefetch_factor"])
    warmup_val = float(tcfg.get("warmup_ratio", 0.05))
    ta_kwargs["warmup_ratio" if "warmup_ratio" in ta_sig else "warmup_steps"] = warmup_val
    return TrainingArguments(**ta_kwargs)


def _build_liger_flce(model: Any, enabled: bool) -> tuple[Any | None, Any | None]:
    if not enabled:
        return None, None
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

        softcap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
        flce_mean = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, softcap=softcap, reduction="mean")
        flce_sum = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, softcap=softcap, reduction="sum")
        print(f"[liger] Enabled LigerFusedLinearCrossEntropyLoss (softcap={softcap})", flush=True)
        return flce_mean, flce_sum
    except Exception as exc:
        print(f"[liger] LigerFusedLinearCrossEntropyLoss unavailable ({exc}); using standard CE.", flush=True)
        return None, None


def _make_tunevlm_trainer(
    *,
    model: Any,
    train_args: Any,
    rows: list[dict[str, Any]],
    collator: Any,
    callbacks: list[Any],
    precomputed_lengths: list[int] | None,
    liger_flce: tuple[Any | None, Any | None],
) -> Any:
    from torch.utils.data import Sampler
    from transformers import Trainer

    flce_mean, flce_sum = liger_flce

    class _ShuffledMicrobatchLengthSampler(Sampler[int]):
        """Group similar-length rows into microbatches (zero padding waste), then shuffle microbatches
        so every gradient-accumulation step mixes Video/Image/Text/Edit uniformly without modality shocks."""

        def __init__(self, lengths: list[int], batch_size: int, seed: int = 2026) -> None:
            super().__init__()
            self.lengths = lengths
            self.batch_size = max(1, int(batch_size))
            self.seed = int(seed)
            self._epoch = 0

        def __iter__(self):
            import random

            rng = random.Random(self.seed + self._epoch)
            self._epoch += 1
            # Add tiny relative jitter (±5%) so microbatch pairings vary cleanly across epochs
            order = sorted(
                range(len(self.lengths)),
                key=lambda i: self.lengths[i] * (0.95 + 0.10 * rng.random()),
                reverse=True,
            )
            microbatches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
            rng.shuffle(microbatches)
            for mb in microbatches:
                yield from mb

        def __len__(self) -> int:
            return len(self.lengths)

    class _TuneVLMTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            if precomputed_lengths is not None:
                return _ShuffledMicrobatchLengthSampler(
                    precomputed_lengths,
                    batch_size=self.args.train_batch_size,
                    seed=int(self.args.seed),
                )
            return super()._get_train_sampler(train_dataset)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if flce_mean is None or return_outputs or "labels" not in inputs:
                return super().compute_loss(
                    model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
                )
            base = model.get_base_model() if hasattr(model, "get_base_model") else model
            if not (hasattr(base, "model") and hasattr(base, "lm_head")):
                return super().compute_loss(
                    model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
                )
            labels = inputs["labels"]
            outputs = base.model(**{k: v for k, v in inputs.items() if k != "labels"})
            hidden = outputs.last_hidden_state
            shift_hidden = hidden[..., :-1, :].contiguous().view(-1, hidden.size(-1))
            shift_labels = labels[..., 1:].contiguous().view(-1)
            weight = base.lm_head.weight
            if num_items_in_batch is not None:
                return flce_sum(weight, shift_hidden, shift_labels) / num_items_in_batch
            return flce_mean(weight, shift_hidden, shift_labels)

    return _TuneVLMTrainer(
        model=model,
        args=train_args,
        train_dataset=_ListDataset(rows),
        data_collator=collator,
        callbacks=callbacks,
    )


def run_sft_stage(
    cfg: dict[str, Any],
    *,
    smoke_steps: int | None = None,
    limit: int | None = None,
    resume_adapter_override: str | None = None,
    output_dir_override: str | None = None,
    dry_run: bool = False,
    push_to_hub_repo: str | None = None,
    no_push_to_hub: bool = False,
    on_checkpoint_save: Callable[[], None] | None = None,
    on_model_loaded: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run Stage 1 or Stage 2 Gemma 4 12B SFT (or validate dataset + formatting in `--dry-run` mode)."""
    data_root = Path(cfg["paths"]["data_root"])
    hf_repo = cfg["paths"].get("hf_dataset_repo")
    tcfg = cfg["training"]
    vcfg = cfg.get("video", {})

    train_jsonl = data_root / cfg["dataset_file"]
    if not train_jsonl.is_file():
        raise FileNotFoundError(
            f"Missing packed SFT dataset: {train_jsonl}. Run Stage 07 pack or point --data-root to packed data."
        )

    rows = load_packed_jsonl(train_jsonl, limit=limit)
    if not rows:
        raise ValueError(f"No training rows loaded from {train_jsonl}")

    from collections import Counter

    mod_counts = dict(Counter(r.get("modality", "unknown") for r in rows))
    resume_spec = resume_adapter_override if resume_adapter_override is not None else tcfg.get("resume_adapter_path")
    resume_adapter = _resolve_checkpoint_path(cfg, resume_spec)

    out_dir = (
        Path(output_dir_override)
        if output_dir_override
        else Path(cfg["paths"]["checkpoints_dir"]) / tcfg["output_subdir"]
    )

    if dry_run:
        return _build_sft_dry_run_report(
            cfg,
            rows=rows,
            train_jsonl=train_jsonl,
            mod_counts=mod_counts,
            resume_adapter=resume_adapter,
            out_dir=out_dir,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    model, processor = _load_gemma4_model_and_processor(
        cfg,
        resume_adapter=resume_adapter,
        for_training=True,
    )
    if on_model_loaded is not None:
        on_model_loaded()

    collator = Gemma4MultimodalCollator(
        processor,
        data_root=data_root,
        system_prompt=cfg.get("system_prompt", ""),
        max_seq_length=int(tcfg.get("max_seq_length", 4096)),
        prefer_mp4=bool(vcfg.get("prefer_mp4", False)),
        max_video_frames=int(vcfg.get("max_frames", 24)),
        enable_thinking=bool(cfg["model"].get("enable_thinking", True)),
        mask_prompt_and_earlier_turns=bool(tcfg.get("mask_prompt_and_earlier_turns", True)),
        hf_dataset_repo=hf_repo,
    )

    is_smoke = smoke_steps is not None
    report_to, run_name = configure_wandb_env(
        cfg,
        run_name=f"tunevlm-{cfg['stage_name']}",
        is_smoke=is_smoke,
    )
    train_args = _build_sft_training_args(
        tcfg,
        out_dir=out_dir,
        run_name=run_name,
        report_to=report_to,
        smoke_steps=smoke_steps,
    )
    max_vid_frames = int(vcfg.get("max_frames", 24))
    precomputed_lengths = (
        [estimate_row_token_length(r, max_video_frames=max_vid_frames) for r in rows]
        if bool(tcfg.get("group_by_length", True))
        else None
    )
    liger_flce = _build_liger_flce(model, bool(cfg["model"].get("use_liger_kernel", True)))

    vol_cb = build_volume_commit_callback(on_checkpoint_save)
    callbacks = [vol_cb] if vol_cb is not None else []
    trainer = _make_tunevlm_trainer(
        model=model,
        train_args=train_args,
        rows=rows,
        collator=collator,
        callbacks=callbacks,
        precomputed_lengths=precomputed_lengths,
        liger_flce=liger_flce,
    )

    existing_ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    resume_from_ckpt = str(existing_ckpts[-1]) if existing_ckpts else None
    if resume_from_ckpt:
        print(f"[sft] Auto-resuming from {resume_from_ckpt}...", flush=True)
    train_result = trainer.train(resume_from_checkpoint=resume_from_ckpt)

    final_adapter_dir = out_dir / "final_adapter"
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(final_adapter_dir))
    processor.save_pretrained(str(final_adapter_dir))
    if on_checkpoint_save is not None:
        on_checkpoint_save()

    summary: dict[str, Any] = {
        "stage_name": cfg["stage_name"],
        "base_model_id": cfg["model"]["base_model_id"],
        "total_rows": len(rows),
        "modality_counts": mod_counts,
        "global_step": int(train_result.global_step),
        "train_loss": float(train_result.training_loss),
        "final_adapter_dir": str(final_adapter_dir),
    }

    if bool(tcfg.get("merge_on_complete", False)) and not is_smoke:
        del trainer, model
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        merged_dir = out_dir / "merged_model"
        merge_lora_adapter(
            base_model_id=cfg["model"]["base_model_id"],
            adapter_dir=final_adapter_dir,
            merged_output_dir=merged_dir,
            dtype=str(cfg["model"].get("dtype", "bfloat16")),
        )
        summary["merged_model_dir"] = str(merged_dir)
        if on_checkpoint_save is not None:
            on_checkpoint_save()

    summary_file = out_dir / "train_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    target_repo = resolve_target_hub_repo(
        cfg,
        stage_cfg_key="training",
        override=push_to_hub_repo,
        no_push=no_push_to_hub,
        is_smoke=is_smoke,
    )
    if target_repo:
        primary_src = Path(summary.get("merged_model_dir", str(final_adapter_dir)))
        push_checkpoint_to_hf(
            repo_id=target_repo,
            primary_dir=primary_src,
            adapter_dir=final_adapter_dir,
            summary_file=summary_file,
            private=bool((cfg.get("huggingface") or {}).get("private", True)),
            commit_message=f"TuneVLM {cfg['stage_name']} ({train_result.global_step} steps)",
        )
        summary["hf_hub_repo"] = target_repo
        summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if on_checkpoint_save is not None:
        on_checkpoint_save()
    return summary
