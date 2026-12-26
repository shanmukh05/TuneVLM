"""Stage 3 Audio-Reward GRPO trainer for Gemma 4 12B (TRL GRPOTrainer + merged Stage 2 base + fresh LoRA)."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tunevlm.train.formatting import _subsample_indices, example_to_gemma4_messages, load_packed_jsonl
from tunevlm.train.rewards import StrudelGRPORewardFunction
from tunevlm.train.sft import (
    _maybe_patch_liger_gemma4,
    _resolve_attn_implementation,
    merge_lora_adapter,
)
from tunevlm.train.tracking import (
    build_volume_commit_callback,
    configure_wandb_env,
    push_checkpoint_to_hf,
    resolve_target_hub_repo,
)


def _build_grpo_video_prompt_messages(
    r: dict[str, Any],
    *,
    data_root: Path,
    system_prompt: str,
    video_prompt_keyframes: int,
    hf_dataset_repo: str | None,
) -> list[dict[str, Any]]:
    """Build multi-image keyframe messages for `rl_video` compatible with TRL 1.20 vLLM server."""
    from PIL import Image

    from tunevlm.train.formatting import _MEDIA_TAG_PREFIX_RE, resolve_media_path

    frames = [str(p) for p in (r.get("video_frames") or []) if p]
    idxs = _subsample_indices(len(frames), max(1, video_prompt_keyframes)) if frames else []
    content: list[dict[str, Any]] = []
    for i in idxs:
        fp = resolve_media_path(frames[i], data_root=data_root, hf_dataset_repo=hf_dataset_repo)
        if fp is not None and fp.is_file():
            with Image.open(fp) as im:
                content.append({"type": "image", "image": im.convert("RGB")})
    raw_user = str((r.get("messages") or [{}])[0].get("content") or "")
    clean_user = _MEDIA_TAG_PREFIX_RE.sub("", raw_user).strip()
    dur = float(r.get("duration_sec") or 20.0)
    prefix = f"[Silent video clip ({dur:.0f}s) shown as {len(content)} evenly-spaced keyframes from start to end.]\n"
    content.append({"type": "text", "text": prefix + clean_user})
    msgs: list[dict[str, Any]] = []
    if system_prompt.strip():
        msgs.append({"role": "system", "content": system_prompt.strip()})
    msgs.append({"role": "user", "content": content})
    return msgs


def _materialize_pil_images_in_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure every `{"type": "image", "image": ...}` block carries a PIL.Image (required by TRL vllm_client)."""
    from PIL import Image

    for msg in msgs:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image" and isinstance(part.get("image"), str):
                with Image.open(part["image"]) as im:
                    part["image"] = im.convert("RGB")
    return msgs


def _prepare_single_grpo_row(
    r: dict[str, Any],
    *,
    data_root: Path,
    system_prompt: str,
    prefer_mp4: bool,
    max_video_frames: int,
    video_prompt_keyframes: int,
    video_reward_keyframes: int,
    hf_dataset_repo: str | None,
) -> dict[str, Any]:
    """Build one TRL GRPOTrainer row carrying Gemma 4 multimodal `prompt` messages + reward metadata."""
    pstyle = str(r.get("prompt_style") or "rl_text")
    rl_mod = pstyle.replace("rl_", "", 1) if pstyle.startswith("rl_") else "text"
    if rl_mod == "video" and r.get("video_frames"):
        msgs = _build_grpo_video_prompt_messages(
            r,
            data_root=data_root,
            system_prompt=system_prompt,
            video_prompt_keyframes=video_prompt_keyframes,
            hf_dataset_repo=hf_dataset_repo,
        )
    else:
        msgs = _materialize_pil_images_in_messages(
            example_to_gemma4_messages(
                r,
                data_root=data_root,
                system_prompt=system_prompt,
                prefer_mp4=prefer_mp4,
                max_video_frames=max_video_frames,
                include_target_assistant=False,
                hf_dataset_repo=hf_dataset_repo,
            )
        )
    user_txt = str((r.get("messages") or [{}])[0].get("content") or "")
    visual_rels: list[str] = []
    if r.get("images"):
        visual_rels = [str(p) for p in r["images"][:1] if p]
    elif r.get("video_frames"):
        frames = [str(p) for p in r["video_frames"] if p]
        if frames:
            idxs = _subsample_indices(len(frames), max(1, video_reward_keyframes))
            visual_rels = [frames[i] for i in idxs]

    return {
        "example_id": r["example_id"],
        "prompt": msgs,
        "rl_modality": rl_mod,
        "prompt_text": user_txt,
        "duration_sec": float(r.get("duration_sec") or 20.0),
        "visual_rels_json": json.dumps(visual_rels),
        "scene_cuts_json": json.dumps(r.get("scene_cuts") or []),
    }


def _prepare_grpo_rows(
    rows: list[dict[str, Any]],
    *,
    data_root: Path,
    system_prompt: str,
    prefer_mp4: bool,
    max_video_frames: int,
    video_prompt_keyframes: int,
    video_reward_keyframes: int,
    hf_dataset_repo: str | None,
) -> list[dict[str, Any]]:
    """Eagerly prepare a small slice of GRPO rows (used by `--dry-run`)."""
    return [
        _prepare_single_grpo_row(
            r,
            data_root=data_root,
            system_prompt=system_prompt,
            prefer_mp4=prefer_mp4,
            max_video_frames=max_video_frames,
            video_prompt_keyframes=video_prompt_keyframes,
            video_reward_keyframes=video_reward_keyframes,
            hf_dataset_repo=hf_dataset_repo,
        )
        for r in rows
    ]


def _build_lazy_grpo_dataset(
    rows: list[dict[str, Any]],
    *,
    data_root: Path,
    system_prompt: str,
    prefer_mp4: bool,
    max_video_frames: int,
    video_prompt_keyframes: int,
    video_reward_keyframes: int,
    hf_dataset_repo: str | None,
) -> Any:
    """Build a genuine HF `datasets.Dataset` with lazy on-the-fly image/keyframe loading (0s startup)."""
    from datasets import Dataset

    ds = Dataset.from_dict({"row_idx": list(range(len(rows)))})

    def _transform(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        prepared = [
            _prepare_single_grpo_row(
                rows[int(i)],
                data_root=data_root,
                system_prompt=system_prompt,
                prefer_mp4=prefer_mp4,
                max_video_frames=max_video_frames,
                video_prompt_keyframes=video_prompt_keyframes,
                video_reward_keyframes=video_reward_keyframes,
                hf_dataset_repo=hf_dataset_repo,
            )
            for i in batch["row_idx"]
        ]
        keys = list(prepared[0].keys())
        return {k: [item[k] for item in prepared] for k in keys}

    return ds.with_transform(_transform)


def _select_smoke_multimodal_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure a 3-step smoke run exercises all 3 RL modalities (text, image, video)."""
    picked: list[dict[str, Any]] = []
    for pstyle in ("rl_text", "rl_image", "rl_video"):
        match = next((r for r in raw_rows if r.get("prompt_style") == pstyle), None)
        if match is not None:
            picked.append(match)
    return picked or raw_rows[:3]


def _start_local_vllm_server(
    *,
    model_path: str,
    host: str = "127.0.0.1",
    port: int = 8000,
    gpu_id: int = 0,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 6144,
    max_images_per_prompt: int = 8,
    startup_timeout_sec: int = 360,
) -> subprocess.Popen[Any]:
    """Launch `trl vllm-serve` pinned to a dedicated GPU and wait for /health/ to return 200."""
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    cmd = [
        "trl",
        "vllm-serve",
        "--model",
        str(model_path),
        "--host",
        str(host),
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
        "--trust-remote-code",
        "--limit-mm-per-prompt",
        json.dumps({"image": max(1, int(max_images_per_prompt))}),
    ]
    print(f"[grpo-vllm] Launching server on GPU {gpu_id}: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, env=env)
    health_url = f"http://{host}:{port}/health/"
    deadline = time.time() + startup_timeout_sec
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"trl vllm-serve exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=3) as resp:
                if resp.status == 200:
                    print(f"[grpo-vllm] Server healthy at {health_url}", flush=True)
                    return proc
        except Exception:
            pass
        time.sleep(3.0)
    proc.terminate()
    raise TimeoutError(f"trl vllm-serve did not become healthy at {health_url} within {startup_timeout_sec}s")


def _count_physical_gpus() -> int:
    """Count NVIDIA GPUs via nvidia-smi WITHOUT initializing torch.cuda (preserves CUDA_VISIBLE_DEVICES)."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            return len([line for line in res.stdout.splitlines() if line.strip()])
    except Exception:
        pass
    return 0


def _setup_grpo_vllm(
    gcfg: dict[str, Any], merged_model_path: Path
) -> tuple[bool, str, str, int, subprocess.Popen[Any] | None, Any]:
    """Configure TRL vLLM rollout server (GPU 0 -> vLLM, GPU 1 -> trainer) BEFORE importing torch."""
    want_vllm = bool(gcfg.get("use_vllm", True))
    vllm_mode = str(gcfg.get("vllm_mode", "server"))
    vllm_host = str(gcfg.get("vllm_server_host", "127.0.0.1"))
    vllm_port = int(gcfg.get("vllm_server_port", 8000))
    if not want_vllm:
        return False, vllm_mode, vllm_host, vllm_port, None, "auto"

    import importlib.util

    if importlib.util.find_spec("vllm") is None:
        print("[grpo] vLLM not installed; falling back to HF generate().", flush=True)
        return False, vllm_mode, vllm_host, vllm_port, None, "auto"

    if vllm_mode != "server":
        return True, vllm_mode, vllm_host, vllm_port, None, "auto"

    n_gpus = _count_physical_gpus()
    if n_gpus < 2:
        print(
            f"[grpo] Single GPU detected ({n_gpus} GPU); using vllm_mode='colocate' "
            f"(gpu_memory_utilization={gcfg.get('vllm_colocate_gpu_memory_utilization', 0.42)}).",
            flush=True,
        )
        return True, "colocate", vllm_host, vllm_port, None, {"": "cuda:0"}

    proc = _start_local_vllm_server(
        model_path=str(merged_model_path),
        host=vllm_host,
        port=vllm_port,
        gpu_id=0,
        gpu_memory_utilization=float(gcfg.get("vllm_gpu_memory_utilization", 0.85)),
        max_model_len=int(gcfg.get("vllm_max_model_len", 6144)),
        max_images_per_prompt=int(gcfg.get("video_prompt_keyframes", 8)),
    )
    # Pin the trainer process strictly to physical GPU 1 so accelerate/Trainer's cuda:0 never touches vLLM's GPU 0
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    print("[grpo] Pinned trainer process to physical GPU 1 (CUDA_VISIBLE_DEVICES=1).", flush=True)
    return True, "server", vllm_host, vllm_port, proc, {"": "cuda:0"}


def _load_grpo_policy_model(cfg: dict[str, Any], merged_model_path: Path, device_map: Any) -> Any:
    import torch
    from transformers import AutoModelForMultimodalLM

    if bool(cfg["model"].get("use_liger_kernel", True)):
        _maybe_patch_liger_gemma4()
    torch_dtype = torch.bfloat16 if str(cfg["model"].get("dtype", "bfloat16")) == "bfloat16" else torch.float16
    attn_impl = _resolve_attn_implementation(cfg["model"].get("attn_implementation"))
    try:
        model = AutoModelForMultimodalLM.from_pretrained(
            str(merged_model_path), dtype=torch_dtype, device_map=device_map, attn_implementation=attn_impl
        )
        print(f"[grpo] Loaded {merged_model_path} with attn_implementation={attn_impl}", flush=True)
    except Exception as exc:
        if attn_impl == "sdpa":
            raise
        print(f"[grpo] attn_implementation={attn_impl!r} unavailable ({exc}); falling back to 'sdpa'.")
        model = AutoModelForMultimodalLM.from_pretrained(
            str(merged_model_path), dtype=torch_dtype, device_map=device_map, attn_implementation="sdpa"
        )
    model.config.use_cache = False
    return model


def _build_grpo_config(
    cfg: dict[str, Any],
    *,
    out_dir: Path,
    run_name: str,
    report_to: str,
    smoke_steps: int | None,
    want_vllm: bool,
    vllm_mode: str,
    vllm_host: str,
    vllm_port: int,
) -> Any:
    import inspect

    from trl import GRPOConfig

    gcfg = cfg["grpo"]
    max_steps = int(smoke_steps) if smoke_steps is not None else int(gcfg.get("max_steps", 300))
    grpo_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "run_name": run_name,
        "max_steps": max_steps,
        "per_device_train_batch_size": int(gcfg.get("per_device_train_batch_size", 1)),
        "gradient_accumulation_steps": int(gcfg.get("gradient_accumulation_steps", 8)),
        "num_generations": int(gcfg.get("num_generations", 6)),
        "num_iterations": int(gcfg.get("num_iterations", 1)),
        "max_prompt_length": int(gcfg.get("max_prompt_length", 2560)),
        "max_completion_length": int(gcfg.get("max_completion_length", 3072)),
        "learning_rate": float(gcfg.get("learning_rate", 5.0e-6)),
        "lr_scheduler_type": str(gcfg.get("lr_scheduler_type", "cosine")),
        "max_grad_norm": float(gcfg.get("max_grad_norm", 1.0)),
        "beta": float(gcfg.get("beta", 0.04)),
        "temperature": float(gcfg.get("temperature", 1.0)),
        "top_p": float(gcfg.get("top_p", 0.95)),
        "top_k": int(gcfg.get("top_k", 64)),
        "bf16": bool(gcfg.get("bf16", True)),
        "logging_steps": 1 if smoke_steps is not None else int(gcfg.get("logging_steps", 5)),
        "save_steps": int(gcfg.get("save_steps", 50)),
        "save_total_limit": int(gcfg.get("save_total_limit", 4)),
        "remove_unused_columns": False,
        "report_to": report_to,
        "seed": int(gcfg.get("seed", 2026)),
    }
    sig = inspect.signature(GRPOConfig.__init__).parameters
    if "loss_type" in sig and gcfg.get("loss_type"):
        grpo_kwargs["loss_type"] = str(gcfg["loss_type"])
    warmup_val = float(gcfg.get("warmup_ratio", 0.05))
    grpo_kwargs["warmup_ratio" if "warmup_ratio" in sig else "warmup_steps"] = warmup_val
    if "gradient_checkpointing" in sig:
        grpo_kwargs["gradient_checkpointing"] = bool(cfg["model"].get("gradient_checkpointing", True))
    if "gradient_checkpointing_kwargs" in sig and grpo_kwargs.get("gradient_checkpointing"):
        grpo_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if "chat_template_kwargs" in sig:
        grpo_kwargs["chat_template_kwargs"] = {
            "enable_thinking": bool(cfg["model"].get("enable_thinking", True))
        }
    if want_vllm and "use_vllm" in sig:
        grpo_kwargs["use_vllm"] = True
        if "vllm_mode" in sig:
            grpo_kwargs["vllm_mode"] = vllm_mode
        # Token-level IS avoids exp(-2800 * 0.017) ~ 1e-13 gradient collapse on long Strudel sequences
        if "vllm_importance_sampling_mode" in sig:
            grpo_kwargs["vllm_importance_sampling_mode"] = "token_truncate"
        # Keep mask_truncated_completions=False so runaway 8,192-token repetition loops receive their 0.0 reward penalty!
        if "mask_truncated_completions" in sig:
            grpo_kwargs["mask_truncated_completions"] = bool(gcfg.get("mask_truncated_completions", False))
        if vllm_mode == "server":
            if "vllm_server_base_url" in sig:
                grpo_kwargs["vllm_server_base_url"] = f"http://{vllm_host}:{vllm_port}"
            if "vllm_server_host" in sig:
                grpo_kwargs["vllm_server_host"] = vllm_host
            if "vllm_server_port" in sig:
                grpo_kwargs["vllm_server_port"] = vllm_port
        else:
            if "vllm_gpu_memory_utilization" in sig:
                grpo_kwargs["vllm_gpu_memory_utilization"] = float(
                    gcfg.get("vllm_colocate_gpu_memory_utilization", 0.42)
                )
            if "vllm_enable_sleep_mode" in sig:
                grpo_kwargs["vllm_enable_sleep_mode"] = bool(gcfg.get("vllm_enable_sleep_mode", True))
            if "vllm_max_model_length" in sig:
                grpo_kwargs["vllm_max_model_length"] = int(gcfg.get("vllm_max_model_len", 12288))

    dropped = [k for k in list(grpo_kwargs) if k not in sig]
    if dropped:
        print(f"[grpo] Dropping unsupported GRPOConfig kwargs for installed TRL: {dropped}", flush=True)
        for k in dropped:
            grpo_kwargs.pop(k, None)
    return GRPOConfig(**grpo_kwargs)


def _patch_vllm_gemma4_weight_sync(trainer: Any, merged_model_path: Path) -> None:
    """Align HF Gemma 4 parameter + buffer names 1:1 with the exact safetensors keys vLLM loaded at cold start."""
    vg = getattr(trainer, "vllm_generation", None)
    if vg is None or not hasattr(vg, "_iter_named_params"):
        return
    from safetensors import safe_open

    sf_keys: set[str] = set()
    for sf in sorted(merged_model_path.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt") as f:
            sf_keys.update(f.keys())
    if not sf_keys:
        return

    # Persistent buffers (e.g. Gemma 4's 48 `layer_scalar` tensors) are saved in safetensors
    # and loaded by vLLM at cold start, but omitted by HF `named_parameters()`.
    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    base_model = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
    buffer_map = dict(base_model.named_buffers())

    orig_iter = vg._iter_named_params
    logged_once = {"done": False}

    def _remap_key(name: str) -> str | None:
        if name in sf_keys:
            return name
        for old, new in (
            ("embed_vision.multimodal_embedder.", "embed_vision."),
            ("embed_vision.", "vision_embedder."),
        ):
            cand = name.replace(old, new)
            if cand in sf_keys:
                return cand
        return None

    def _aligned_iter():
        seen: set[str] = set()
        remapped = 0
        skipped: list[str] = []
        extra_bufs = 0
        for name, param in orig_iter():
            out_name = _remap_key(name)
            if out_name is None:
                skipped.append(name)
                continue
            if out_name != name:
                remapped += 1
            seen.add(out_name)
            yield out_name, param
        # Yield any cold-start persistent buffers (e.g. 48x `layer_scalar`) not in named_parameters()
        for bname, buf in buffer_map.items():
            out_name = _remap_key(bname)
            if out_name is not None and out_name not in seen:
                seen.add(out_name)
                extra_bufs += 1
                yield out_name, buf
        if not logged_once["done"]:
            logged_once["done"] = True
            missing = sorted(sf_keys - seen)
            print(
                f"[grpo-vllm] Syncing {len(seen)}/{len(sf_keys)} cold-start tensors "
                f"(remapped={remapped}, buffers={extra_bufs}, skipped={len(skipped)}, missing={len(missing)}).",
                flush=True,
            )
            if missing:
                print(f"[grpo-vllm] Still missing: {missing[:8]}", flush=True)

    vg._iter_named_params = _aligned_iter
    vg._weight_metadata = None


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
            prefer_mp4=bool(vcfg.get("prefer_mp4", False)),
            max_video_frames=int(vcfg.get("max_frames", 24)),
            video_prompt_keyframes=int(gcfg.get("video_prompt_keyframes", 8)),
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

    # Start vLLM on GPU 0 and pin trainer process to CUDA_VISIBLE_DEVICES=1 BEFORE importing torch
    want_vllm, vllm_mode, vllm_host, vllm_port, vllm_proc, device_map = _setup_grpo_vllm(
        gcfg, merged_model_path
    )

    import torch
    from peft import LoraConfig
    from transformers import AutoProcessor
    from trl import GRPOTrainer

    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    processor = AutoProcessor.from_pretrained(str(merged_model_path), token=token)
    vp = getattr(processor, "video_processor", None)
    if vp is not None:
        if not bool(vcfg.get("prefer_mp4", False)) and hasattr(vp, "do_sample_frames"):
            vp.do_sample_frames = False
        elif hasattr(vp, "num_frames"):
            vp.num_frames = int(vcfg.get("max_frames", 24))

    try:
        model = _load_grpo_policy_model(cfg, merged_model_path, device_map)
        lcfg = cfg["lora"]
        peft_cfg = LoraConfig(
            r=int(lcfg.get("r", 32)),
            lora_alpha=int(lcfg.get("lora_alpha", 64)),
            lora_dropout=float(lcfg.get("lora_dropout", 0.05)),
            bias=str(lcfg.get("bias", "none")),
            target_modules=list(lcfg["target_modules"]),
            task_type="CAUSAL_LM",
        )
        is_smoke = smoke_steps is not None
        active_rows = _select_smoke_multimodal_rows(raw_rows) if is_smoke else raw_rows
        train_ds = _build_lazy_grpo_dataset(
            active_rows,
            data_root=data_root,
            system_prompt=cfg.get("system_prompt", ""),
            prefer_mp4=bool(vcfg.get("prefer_mp4", False)),
            max_video_frames=int(vcfg.get("max_frames", 24)),
            video_prompt_keyframes=int(gcfg.get("video_prompt_keyframes", 8)),
            video_reward_keyframes=int(cfg["reward"].get("video_reward_keyframes", 6)),
            hf_dataset_repo=hf_repo,
        )
        report_to, run_name = configure_wandb_env(
            cfg, run_name=f"tunevlm-{cfg['stage_name']}", is_smoke=is_smoke
        )
        grpo_args = _build_grpo_config(
            cfg,
            out_dir=out_dir,
            run_name=run_name,
            report_to=report_to,
            smoke_steps=smoke_steps,
            want_vllm=want_vllm,
            vllm_mode=vllm_mode,
            vllm_host=vllm_host,
            vllm_port=vllm_port,
        )
        print(f"[grpo] Warming up reward scorers ({len(raw_rows)} lazy RL prompts)...", flush=True)
        reward_fn = StrudelGRPORewardFunction(cfg)
        reward_fn.warmup()
        print("[grpo] Reward scorers ready; initializing GRPOTrainer...", flush=True)
        if on_model_loaded is not None:
            on_model_loaded()

        vol_cb = build_volume_commit_callback(on_checkpoint_save)
        callbacks = [vol_cb] if vol_cb is not None else []

        # In single-GPU `colocate` mode, ensure vLLM allows multi-image video keyframes (default is 1 image!)
        _orig_vllm_llm_init = None
        if want_vllm and vllm_mode == "colocate":
            try:
                import vllm

                max_imgs = max(1, int(gcfg.get("video_prompt_keyframes", 8)))
                _orig_vllm_llm_init = vllm.LLM.__init__

                def _patched_vllm_llm_init(self_llm: Any, *a: Any, **kw: Any) -> None:
                    kw.setdefault("limit_mm_per_prompt", {"image": max_imgs})
                    kw.setdefault("trust_remote_code", True)
                    kw.setdefault("max_model_len", int(gcfg.get("vllm_max_model_len", 12288)))
                    _orig_vllm_llm_init(self_llm, *a, **kw)

                vllm.LLM.__init__ = _patched_vllm_llm_init  # type: ignore[method-assign]
                print(
                    f"[grpo-vllm] Patched colocate vllm.LLM defaults: limit_mm_per_prompt={{'image': {max_imgs}}}, "
                    f"max_model_len={gcfg.get('vllm_max_model_len', 12288)}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[grpo-vllm] Warning: could not patch colocate vllm.LLM defaults: {exc}", flush=True)

        try:
            trainer = GRPOTrainer(
                model=model,
                processing_class=processor,
                reward_funcs=[reward_fn],
                args=grpo_args,
                train_dataset=train_ds,
                peft_config=peft_cfg,
                callbacks=callbacks,
            )
        finally:
            if _orig_vllm_llm_init is not None:
                import vllm

                vllm.LLM.__init__ = _orig_vllm_llm_init  # type: ignore[method-assign]
        _patch_vllm_gemma4_weight_sync(trainer, merged_model_path)
        existing_ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        resume_from_ckpt = str(existing_ckpts[-1]) if existing_ckpts else None
        print(
            f"[grpo] Starting GRPOTrainer.train (max_steps={grpo_args.max_steps}, resume={resume_from_ckpt})...",
            flush=True,
        )
        train_result = trainer.train(resume_from_checkpoint=resume_from_ckpt)
    finally:
        if vllm_proc is not None and vllm_proc.poll() is None:
            print("[grpo-vllm] Terminating vLLM rollout server...", flush=True)
            vllm_proc.terminate()
            try:
                vllm_proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()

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
            dtype=str(cfg["model"].get("dtype", "bfloat16")),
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
