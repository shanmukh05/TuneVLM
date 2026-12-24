"""Modal GPU entrypoints for TuneVLM (Gemma 4 12B) Frozen Eval, Stage 1–2 SFT, Merge, and Stage 3 GRPO RL."""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

REPO_ROOT = (
    Path(os.environ.get("TUNEVLM_REPO_ROOT") or os.environ["TUNELM_REPO_ROOT"])
    if (os.environ.get("TUNEVLM_REPO_ROOT") or os.environ.get("TUNELM_REPO_ROOT"))
    else Path(__file__).resolve().parents[3]
)
APP_NAME = "tunevlm-train"
DATA_VOL_NAME = "tunelm-v2-data"
HF_CACHE_VOL_NAME = "tunelm-v2-hf-cache"
STRUDEL_CACHE_VOL_NAME = "tunelm-v2-strudel-cache"

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name(DATA_VOL_NAME, create_if_missing=True)
hf_vol = modal.Volume.from_name(HF_CACHE_VOL_NAME, create_if_missing=True)
strudel_vol = modal.Volume.from_name(STRUDEL_CACHE_VOL_NAME, create_if_missing=True)

VOLUMES = {
    "/vol/tunelm-v2-data": data_vol,
    "/hf-cache": hf_vol,
    "/strudel-cache": strudel_vol,
}

COMMON_ENV = {
    "HF_HOME": "/hf-cache",
    "HF_HUB_CACHE": "/hf-cache/hub",
    "HF_DATASETS_CACHE": "/hf-cache/datasets",
    "TORCH_HOME": "/hf-cache/torch",
    "TUNEVLM_DATA_ROOT": "/vol/tunelm-v2-data",
    "TUNEVLM_REPO_ROOT": "/app",
    "TUNEVLM_STRUDEL_CACHE": "/strudel-cache",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TOKENIZERS_PARALLELISM": "false",
}


def _read_local_env_keys(env_path: Path, keys: tuple[str, ...]) -> dict[str, str]:
    found: dict[str, str] = {}
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k in keys:
                val = v.strip().strip('"').strip("'")
                if val:
                    found[k] = val
    for k in keys:
        if os.environ.get(k):
            found[k] = os.environ[k]
    return found


def _build_secrets() -> list[modal.Secret]:
    """Attach Modal secret `tunelm` plus local `.env.local` keys (HF, W&B, and provider API keys)."""
    local_dict: dict[str, str] = {}
    if modal.is_local():
        local_dict = _read_local_env_keys(
            REPO_ROOT / ".env.local",
            (
                "HF_TOKEN",
                "WANDB_API_KEY",
                "WANDB_PROJECT",
                "WANDB_ENTITY",
                "GEMINI_API_KEY",
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "OPENROUTER_API_KEY",
            ),
        )
    return [
        modal.Secret.from_name("tunelm"),
        modal.Secret.from_dict(local_dict),
    ]


SECRETS = _build_secrets()


_PIPEWIRE_FIX_CMDS = (
    "apt-get update && apt-get install -y --no-install-recommends software-properties-common",
    "add-apt-repository -y ppa:pipewire-debian/pipewire-upstream",
    "apt-get update && apt-get install -y --no-install-recommends libpipewire-0.3-0 libasound2 libpulse0 libjack-jackd2-0",
    "cd /app && node -e 'import(\"node-web-audio-api\").then(m => { new m.OfflineAudioContext(2, 44100, 44100); console.log(\"node-web-audio-api OK\"); })'",
)


def _attach_local_sources(img: modal.Image) -> modal.Image:
    """Attach mutable local configs/prompts/verifier/tunevlm LAST so code edits never rebuild Docker layers."""
    if not modal.is_local():
        return img
    return (
        img.add_local_dir(str(REPO_ROOT / "configs"), "/app/configs")
        .add_local_dir(str(REPO_ROOT / "assets"), "/app/assets")
        .add_local_dir(str(REPO_ROOT / "prompts"), "/app/prompts")
        .add_local_dir(str(REPO_ROOT / "verifier"), "/app/verifier")
        .add_local_python_source("tunevlm")
    )


def _build_base_train_image() -> modal.Image:
    """CUDA 12.6 + Python 3.12 + Node 22 + Gemma 4 transformers/trl/peft/wandb + Strudel + neural scorers."""
    img = (
        modal.Image.from_registry("nvidia/cuda:12.6.2-cudnn-devel-ubuntu22.04", add_python="3.12")
        .apt_install(
            "ffmpeg",
            "libsndfile1",
            "git",
            "curl",
            "ca-certificates",
            "libgl1",
            "libglib2.0-0",
        )
        .run_commands(
            "curl -fsSL https://deb.nodesource.com/setup_22.x | bash -",
            "apt-get install -y nodejs",
            "node -v && npm -v",
        )
        .pip_install(
            "torch>=2.6.0",
            "torchvision",
            "torchaudio",
            "transformers>=5.10.0",
            "trl>=0.16.0",
            "peft>=0.14.0",
            "accelerate>=1.4.0",
            "bitsandbytes>=0.45.0",
            "datasets>=3.2.0",
            "huggingface_hub>=0.28.0",
            "wandb>=0.19.0",
            "av>=13.0.0",
            "pillow>=10.4.0",
            "librosa>=0.10.2",
            "soundfile>=0.12.1",
            "scipy>=1.14.0",
            "numpy>=1.26.4",
            "pydantic>=2.9.0",
            "pyyaml>=6.0.2",
            "pyarrow>=18.0.0",
            "rich>=13.9.0",
            "laion-clap>=1.1.7",
            "audiobox-aesthetics>=0.0.4",
            "google-genai>=1.12.0",
            "openai>=1.70.0",
            "anthropic>=0.49.0",
        )
    )
    if modal.is_local():
        img = (
            img.add_local_file(str(REPO_ROOT / "package.json"), "/app/package.json", copy=True)
            .add_local_file(str(REPO_ROOT / "package-lock.json"), "/app/package-lock.json", copy=True)
            .add_local_file(
                str(REPO_ROOT / "verifier" / "patch-kabelsalat.mjs"),
                "/app/verifier/patch-kabelsalat.mjs",
                copy=True,
            )
            .run_commands("cd /app && npm ci --omit=dev")
            .pip_install("pyarrow>=18.0.0,<21.0.0", "numpy>=1.26.4,<2.0")
            .pip_install("liger-kernel>=0.5.10")
            .run_commands(*_PIPEWIRE_FIX_CMDS)
        )
        prompts_csv = REPO_ROOT / "datasets" / "audio-benchmarks" / "musicprefs" / "prompts.csv"
        if prompts_csv.is_file():
            img = img.add_local_file(
                str(prompts_csv),
                "/app/datasets/audio-benchmarks/musicprefs/prompts.csv",
            )
    return img


def _build_musicprefs_score_image() -> modal.Image:
    """Dedicated V1-exact MusicPrefs scoring image (FADtk 1.1.0 + MERT-v1-330M + MAUVE + CLAP + Audiobox).

    Isolated from `train_image` because MERT (`transformers==4.51.3`) and `fadtk==1.1.0` conflict with
    `transformers>=5.10.0` required by Gemma 4.
    """
    img = (
        modal.Image.from_registry("nvidia/cuda:12.6.2-cudnn-devel-ubuntu22.04", add_python="3.12")
        .apt_install("ffmpeg", "libsndfile1", "git", "ca-certificates")
        .pip_install(
            "torch==2.8.0",
            "torchaudio==2.8.0",
            "torchvision==0.23.0",
            "transformers==4.51.3",
            "huggingface-hub>=0.28.0",
            "fadtk==1.1.0",
            "laion-clap==1.1.7",
            "mauve-text==0.4.0",
            "faiss-cpu==1.12.0",
            "audiobox-aesthetics>=0.0.4",
            "numpy==1.26.4",
            "scipy==1.16.3",
            "pyyaml>=6.0.2",
            "wandb>=0.19.0",
            "toml==0.10.2",
        )
    )
    if modal.is_local():
        img = (
            img.add_local_dir(str(REPO_ROOT / "configs"), "/app/configs")
            .add_local_python_source("tunevlm")
        )
        for rel in (
            "datasets/audio-benchmarks/musicprefs/prompts.csv",
            "datasets/audio-benchmarks/fma-pop/mad-10s.npz",
            "datasets/audio-benchmarks/fma-pop/mad-20s.npz",
            "results/audio-eval/musicprefs-grpo-step400-10s/metrics.json",
        ):
            src = REPO_ROOT / rel
            if src.is_file():
                img = img.add_local_file(str(src), f"/app/{rel}")
    return img


def _build_vllm_base_image() -> modal.Image:
    """Cached base vLLM image (vllm + transformers>=5.10) shared by fast eval, deployment, and GRPO."""
    return (
        modal.Image.from_registry("nvidia/cuda:12.6.2-cudnn-devel-ubuntu22.04", add_python="3.12")
        .apt_install("git", "ca-certificates", "libgl1", "libglib2.0-0")
        .pip_install(
            "vllm",
            "transformers>=5.10.0",
            "huggingface_hub>=0.28.0",
            "pillow>=10.4.0",
            "pyyaml>=6.0.2",
            "pydantic>=2.9.0",
            "numpy",
        )
    )


def _build_vllm_image(base: modal.Image) -> modal.Image:
    """Clean production vLLM image for Gemma 4 12B offline batch eval and future online deployment."""
    img = base
    if modal.is_local():
        img = (
            img.add_local_dir(str(REPO_ROOT / "configs"), "/app/configs")
            .add_local_python_source("tunevlm")
        )
        prompts_csv = REPO_ROOT / "datasets" / "audio-benchmarks" / "musicprefs" / "prompts.csv"
        if prompts_csv.is_file():
            img = img.add_local_file(
                str(prompts_csv),
                "/app/datasets/audio-benchmarks/musicprefs/prompts.csv",
            )
    return img


def _build_grpo_vllm_image(base: modal.Image) -> modal.Image:
    """Stage 3 GRPO image inheriting cached `vllm_base`: TRL vLLM server + PEFT + Liger + Node Superdough + audio rewards."""
    img = (
        base.apt_install("ffmpeg", "libsndfile1", "curl")
        .run_commands(
            "curl -fsSL https://deb.nodesource.com/setup_22.x | bash -",
            "apt-get install -y nodejs",
            "node -v && npm -v",
        )
        .pip_install(
            "trl>=0.16.0",
            "peft>=0.14.0",
            "accelerate>=1.4.0",
            "datasets>=3.2.0",
            "wandb>=0.19.0",
            "liger-kernel>=0.5.10",
            "librosa>=0.10.2",
            "soundfile>=0.12.1",
            "scipy>=1.14.0",
            "rich>=13.9.0",
            "audiobox-aesthetics>=0.0.4",
            "ftfy",
            "braceexpand",
            "webdataset",
            "torchlibrosa",
            "wget",
            "progressbar",
            "h5py",
        )
        .run_commands("pip install --no-deps 'laion-clap>=1.1.7'")
    )
    if modal.is_local():
        img = (
            img.add_local_file(str(REPO_ROOT / "package.json"), "/app/package.json", copy=True)
            .add_local_file(str(REPO_ROOT / "package-lock.json"), "/app/package-lock.json", copy=True)
            .add_local_file(
                str(REPO_ROOT / "verifier" / "patch-kabelsalat.mjs"),
                "/app/verifier/patch-kabelsalat.mjs",
                copy=True,
            )
            .run_commands("cd /app && npm ci --omit=dev")
            .run_commands(*_PIPEWIRE_FIX_CMDS)
        )
    return _attach_local_sources(img)


_vllm_base = _build_vllm_base_image()
train_image = _attach_local_sources(_build_base_train_image())
musicprefs_score_image = _build_musicprefs_score_image()
vllm_image = _build_vllm_image(_vllm_base)
grpo_vllm_image = _build_grpo_vllm_image(_vllm_base)


@app.function(
    image=train_image,
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=3600 * 12,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_sft_remote(
    stage: str = "sft_stage1",
    smoke_steps: int | None = None,
    limit: int | None = None,
    resume_adapter: str | None = None,
    base_model_id: str | None = None,
    push_to_hub_repo: str | None = None,
    no_push_to_hub: bool = False,
) -> dict:
    from tunevlm.train.config import load_train_config
    from tunevlm.train.sft import run_sft_stage

    cfg = load_train_config(stage, base_model_id=base_model_id)
    res = run_sft_stage(
        cfg,
        smoke_steps=smoke_steps,
        limit=limit,
        resume_adapter_override=resume_adapter,
        push_to_hub_repo=push_to_hub_repo,
        no_push_to_hub=no_push_to_hub,
        on_checkpoint_save=data_vol.commit,
        on_model_loaded=hf_vol.commit,
    )
    data_vol.commit()
    hf_vol.commit()
    return res


@app.function(
    image=train_image,
    gpu="A100-80GB",
    cpu=8,
    memory=49152,
    timeout=3600 * 2,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_merge_remote(
    adapter_subdir: str,
    merged_output_subdir: str,
    base_model_id: str = "google/gemma-4-12B-it",
    push_to_hub_repo: str | None = None,
) -> dict:
    from tunevlm.train.sft import merge_lora_adapter
    from tunevlm.train.tracking import push_checkpoint_to_hf

    ckpt_root = Path("/vol/tunelm-v2-data/checkpoints")
    adapter_dir = Path(adapter_subdir) if Path(adapter_subdir).is_absolute() else ckpt_root / adapter_subdir
    merged_dir = (
        Path(merged_output_subdir)
        if Path(merged_output_subdir).is_absolute()
        else ckpt_root / merged_output_subdir
    )
    out = merge_lora_adapter(
        base_model_id=base_model_id,
        adapter_dir=adapter_dir,
        merged_output_dir=merged_dir,
    )
    data_vol.commit()
    res: dict = {"merged_model_dir": str(out)}
    if push_to_hub_repo:
        push_checkpoint_to_hf(
            repo_id=push_to_hub_repo,
            primary_dir=out,
            adapter_dir=adapter_dir,
            private=True,
            commit_message=f"TuneVLM merged checkpoint ({merged_output_subdir})",
        )
        res["hf_hub_repo"] = push_to_hub_repo
    return res


@app.function(
    image=train_image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_push_hub_remote(
    primary_subdir: str,
    repo_id: str,
    adapter_subdir: str | None = None,
    summary_subpath: str | None = None,
    private: bool = True,
    commit_message: str = "Upload TuneVLM final verified checkpoint",
) -> dict:
    from tunevlm.train.tracking import push_checkpoint_to_hf

    data_vol.reload()
    ckpt_root = Path("/vol/tunelm-v2-data/checkpoints")
    primary_dir = Path(primary_subdir) if Path(primary_subdir).is_absolute() else ckpt_root / primary_subdir
    if not primary_dir.is_dir():
        raise FileNotFoundError(f"Primary checkpoint directory not found on Modal volume: {primary_dir}")
    adapter_dir = None
    if adapter_subdir:
        cand = Path(adapter_subdir) if Path(adapter_subdir).is_absolute() else ckpt_root / adapter_subdir
        if cand.is_dir():
            adapter_dir = cand
    summary_file = None
    if summary_subpath:
        cand = Path(summary_subpath) if Path(summary_subpath).is_absolute() else ckpt_root / summary_subpath
        if cand.is_file():
            summary_file = cand
    pushed = push_checkpoint_to_hf(
        repo_id=repo_id,
        primary_dir=primary_dir,
        adapter_dir=adapter_dir,
        summary_file=summary_file,
        private=private,
        commit_message=commit_message,
    )
    return {
        "hf_hub_repo": pushed,
        "primary_dir": str(primary_dir),
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "summary_file": str(summary_file) if summary_file else None,
        "private": private,
    }


@app.function(
    image=grpo_vllm_image,
    gpu="H100:2",
    cpu=14,
    memory=98304,
    timeout=3600 * 12,
    volumes=VOLUMES,
    env={
        **COMMON_ENV,
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_CACHE_ROOT": "/hf-cache/vllm",
        "FLASHINFER_WORKSPACE_DIR": "/hf-cache/flashinfer",
    },
    secrets=SECRETS,
)
def run_grpo_remote(
    smoke_steps: int | None = None,
    limit: int | None = None,
    merged_sft_model: str | None = None,
    push_to_hub_repo: str | None = None,
    no_push_to_hub: bool = False,
) -> dict:
    from tunevlm.train.config import load_train_config
    from tunevlm.train.grpo import run_grpo_stage

    def _commit_grpo_vols() -> None:
        data_vol.commit()
        strudel_vol.commit()

    cfg = load_train_config("grpo_stage3")
    res = run_grpo_stage(
        cfg,
        smoke_steps=smoke_steps,
        limit=limit,
        merged_sft_model_override=merged_sft_model,
        push_to_hub_repo=push_to_hub_repo,
        no_push_to_hub=no_push_to_hub,
        on_checkpoint_save=_commit_grpo_vols,
        on_model_loaded=hf_vol.commit,
    )
    data_vol.commit()
    hf_vol.commit()
    strudel_vol.commit()
    return res


@app.function(
    image=train_image,
    gpu="A100-80GB",
    cpu=10,
    memory=49152,
    timeout=3600 * 4,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_eval_remote(
    run_name: str = "base_gemma4_12b_it",
    model_path: str | None = None,
    adapter_path: str | None = None,
    modalities: str = "text,edit,image,video",
    limit: int | None = None,
    neural_scorers: bool = True,
) -> dict:
    from tunevlm.eval.frozen_eval import run_frozen_eval
    from tunevlm.train.config import load_train_config

    cfg = load_train_config("eval_frozen")
    mods = [m.strip() for m in modalities.split(",") if m.strip()]
    resolved_adapter = adapter_path
    if resolved_adapter and not Path(resolved_adapter).is_absolute():
        resolved_adapter = str(Path("/vol/tunelm-v2-data/checkpoints") / resolved_adapter)
    resolved_model = model_path
    if resolved_model and not resolved_model.startswith("google/") and not Path(resolved_model).is_absolute():
        cand = Path("/vol/tunelm-v2-data/checkpoints") / resolved_model
        if cand.exists():
            resolved_model = str(cand)

    res = run_frozen_eval(
        cfg,
        run_name=run_name,
        model_path=resolved_model,
        adapter_path=resolved_adapter,
        modalities=mods,
        limit=limit,
        use_neural_scorers=neural_scorers,
        on_model_loaded=hf_vol.commit,
        on_progress_save=data_vol.commit,
    )
    data_vol.commit()
    hf_vol.commit()
    strudel_vol.commit()
    return res


@app.local_entrypoint()
def train_sft(
    stage: str = "sft_stage1",
    smoke_steps: int = 0,
    limit: int = 0,
    resume_adapter: str = "",
    base_model_id: str = "",
    push_to_hub_repo: str = "",
    no_push_to_hub: bool = False,
    spawn: bool = False,
) -> None:
    kwargs = dict(
        stage=stage,
        smoke_steps=smoke_steps or None,
        limit=limit or None,
        resume_adapter=resume_adapter or None,
        base_model_id=base_model_id or None,
        push_to_hub_repo=push_to_hub_repo or None,
        no_push_to_hub=no_push_to_hub,
    )
    if spawn:
        fc = run_sft_remote.spawn(**kwargs)
        print(json.dumps({"spawned": True, "function": "run_sft_remote", "call_id": fc.object_id}, indent=2))
        return
    res = run_sft_remote.remote(**kwargs)
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def merge_adapter(
    adapter_subdir: str = "tunevlm_gemma4_12b_stage2_multimodal/final_adapter",
    merged_output_subdir: str = "tunevlm_gemma4_12b_stage2_multimodal/merged_model",
    base_model_id: str = "google/gemma-4-12B-it",
    push_to_hub_repo: str = "",
) -> None:
    res = run_merge_remote.remote(
        adapter_subdir,
        merged_output_subdir,
        base_model_id,
        push_to_hub_repo or None,
    )
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def push_hub(
    primary_subdir: str = "tunevlm_gemma4_12b_stage3_grpo/merged_model",
    repo_id: str = "tensorfiend/tunevlm-gemma4-12b",
    adapter_subdir: str = "tunevlm_gemma4_12b_stage3_grpo/final_adapter",
    summary_subpath: str = "tunevlm_gemma4_12b_stage3_grpo/grpo_summary.json",
    private: bool = True,
    commit_message: str = "Upload TuneVLM Stage 3 GRPO final verified checkpoint",
) -> None:
    res = run_push_hub_remote.remote(
        primary_subdir=primary_subdir,
        repo_id=repo_id,
        adapter_subdir=adapter_subdir or None,
        summary_subpath=summary_subpath or None,
        private=private,
        commit_message=commit_message,
    )
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def train_grpo(
    smoke_steps: int = 0,
    limit: int = 0,
    merged_sft_model: str = "",
    push_to_hub_repo: str = "",
    no_push_to_hub: bool = False,
    spawn: bool = False,
) -> None:
    kwargs = dict(
        smoke_steps=smoke_steps or None,
        limit=limit or None,
        merged_sft_model=merged_sft_model or None,
        push_to_hub_repo=push_to_hub_repo or None,
        no_push_to_hub=no_push_to_hub,
    )
    if spawn:
        fc = run_grpo_remote.spawn(**kwargs)
        print(json.dumps({"spawned": True, "function": "run_grpo_remote", "call_id": fc.object_id}, indent=2))
        return
    res = run_grpo_remote.remote(**kwargs)
    print(json.dumps(res, indent=2))


@app.function(
    image=train_image,
    gpu="A100-80GB",
    cpu=10,
    memory=49152,
    timeout=3600 * 4,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_provider_eval_remote(
    run_name: str,
    provider: str = "gemini",
    model: str | None = None,
    with_docs: bool = False,
    thinking_level: str | None = None,
    attempts: int = 1,
    concurrency: int = 4,
    modalities: str = "text,edit,image,video",
    limit: int | None = None,
    neural_scorers: bool = True,
) -> dict:
    from tunevlm.eval.provider_eval import run_provider_frozen_eval
    from tunevlm.train.config import load_train_config

    cfg = load_train_config("eval_frozen")
    mods = [m.strip() for m in modalities.split(",") if m.strip()]
    res = run_provider_frozen_eval(
        cfg,
        run_name=run_name,
        provider=provider,
        model=model,
        with_docs=with_docs,
        thinking_level=thinking_level,
        attempts=attempts,
        concurrency=concurrency,
        modalities=mods,
        limit=limit,
        use_neural_scorers=neural_scorers,
    )
    data_vol.commit()
    hf_vol.commit()
    strudel_vol.commit()
    return res


@app.function(
    image=train_image,
    gpu="A100-80GB",
    cpu=10,
    memory=49152,
    timeout=3600 * 4,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_musicprefs_gen_remote(
    run_name: str,
    model_path: str | None = None,
    adapter_path: str | None = None,
    provider: str | None = None,
    with_docs: bool = False,
    thinking_level: str | None = None,
    seconds: float = 10.0,
    attempts: int = 1,
    concurrency: int = 4,
    limit: int | None = None,
) -> dict:
    from tunevlm.eval.musicprefs_eval import DEFAULT_PROMPTS_CSV, generate_musicprefs_audio
    from tunevlm.train.config import load_train_config

    cfg = load_train_config("eval_frozen")
    resolved_adapter = adapter_path
    if resolved_adapter and not Path(resolved_adapter).is_absolute():
        resolved_adapter = str(Path("/vol/tunelm-v2-data/checkpoints") / resolved_adapter)
    resolved_model = model_path
    if (
        not provider
        and resolved_model
        and not resolved_model.startswith("google/")
        and not Path(resolved_model).is_absolute()
    ):
        cand = Path("/vol/tunelm-v2-data/checkpoints") / resolved_model
        if cand.exists():
            resolved_model = str(cand)

    audio_out_dir = Path("/vol/tunelm-v2-data/musicprefs/audio") / run_name
    res = generate_musicprefs_audio(
        cfg,
        run_name=run_name,
        prompts_csv=Path("/app") / DEFAULT_PROMPTS_CSV,
        audio_out_dir=audio_out_dir,
        seconds=seconds,
        model_path=resolved_model,
        adapter_path=resolved_adapter,
        provider=provider,
        with_docs=with_docs,
        thinking_level=thinking_level,
        attempts=attempts,
        concurrency=concurrency,
        limit=limit,
        on_model_loaded=hf_vol.commit,
    )
    data_vol.commit()
    hf_vol.commit()
    strudel_vol.commit()
    return res


@app.function(
    image=musicprefs_score_image,
    gpu="L4",
    cpu=6,
    memory=32768,
    timeout=3600 * 2,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_musicprefs_score_remote(
    run_name: str,
    seconds: float = 10.0,
    include_v1_baselines: bool = True,
    limit: int | None = None,
) -> dict:
    from tunevlm.eval.musicprefs_eval import DEFAULT_PROMPTS_CSV, score_musicprefs_leaderboard
    from tunevlm.train.config import load_train_config

    data_vol.reload()
    cfg = load_train_config("eval_frozen")
    audio_dir = Path("/vol/tunelm-v2-data/musicprefs/audio") / run_name
    out_dir = Path("/vol/tunelm-v2-data/eval_results") / f"musicprefs_{run_name}"
    mad_ref = Path("/app/datasets/audio-benchmarks/fma-pop") / f"mad-{int(round(seconds))}s.npz"
    res = score_musicprefs_leaderboard(
        cfg,
        run_name=run_name,
        candidate_audio_dir=audio_dir,
        prompts_csv=Path("/app") / DEFAULT_PROMPTS_CSV,
        out_dir=out_dir,
        seconds=seconds,
        include_v1_baselines=include_v1_baselines,
        mad_reference=mad_ref if mad_ref.is_file() else None,
        embedding_cache=Path("/vol/tunelm-v2-data/musicprefs/embeddings"),
        limit=limit,
    )
    data_vol.commit()
    hf_vol.commit()
    return res


def _resolve_modal_model_and_adapter(
    model_path: str | None,
    adapter_path: str | None,
    *,
    is_provider: bool = False,
) -> tuple[str | None, str | None]:
    resolved_adapter = adapter_path
    if resolved_adapter and not Path(resolved_adapter).is_absolute():
        resolved_adapter = str(Path("/vol/tunelm-v2-data/checkpoints") / resolved_adapter)
    resolved_model = model_path
    if (
        not is_provider
        and resolved_model
        and not resolved_model.startswith("google/")
        and not Path(resolved_model).is_absolute()
    ):
        cand = Path("/vol/tunelm-v2-data/checkpoints") / resolved_model
        if cand.exists():
            resolved_model = str(cand)
    return resolved_model, resolved_adapter


VLLM_ENV = {
    **{k: v for k, v in COMMON_ENV.items() if k != "PYTORCH_CUDA_ALLOC_CONF"},
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_CACHE_ROOT": "/hf-cache/vllm",
    "FLASHINFER_WORKSPACE_DIR": "/hf-cache/flashinfer",
}


@app.function(
    image=vllm_image,
    gpu="A100-80GB",
    cpu=8,
    memory=49152,
    timeout=3600 * 2,
    volumes=VOLUMES,
    env=VLLM_ENV,
    secrets=SECRETS,
)
def run_vllm_video_infer_remote(
    items: list[dict],
    model_path: str = "tunevlm_gemma4_12b_stage3_grpo/merged_model",
    adapter_path: str | None = None,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 64,
    max_new_tokens: int = 16384,
    num_candidates: int = 1,
    seed: int | None = 42,
) -> list[dict]:
    """Run batched silent-video -> Strudel inference on Modal A100-80GB vLLM."""
    import base64
    import io
    import os
    import time

    import numpy as np
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import SamplingParams

    from tunevlm.eval.vllm_engine import _init_vllm_engine
    from tunevlm.train.config import load_train_config
    from tunevlm.train.formatting import parse_gemma4_output

    data_vol.reload()
    cfg = load_train_config("eval_frozen")
    resolved_model, resolved_adapter = _resolve_modal_model_and_adapter(model_path, adapter_path)
    model_id = resolved_model or cfg["model"]["base_model_id"]
    token = os.environ.get("HF_TOKEN")
    processor = AutoProcessor.from_pretrained(model_id, token=token)
    system_prompt = str(cfg.get("system_prompt") or "").strip()
    enable_thinking = bool(cfg["model"].get("enable_thinking", True))

    llm, lora_req = _init_vllm_engine(
        model_id=model_id,
        adapter_path=resolved_adapter,
        has_images=False,
        has_videos=True,
        max_model_len=max(20480, max_new_tokens + 4096),
    )
    hf_vol.commit()

    reqs: list[dict] = []
    for item in items:
        pil_frames = []
        for b64 in item["frames_jpeg_b64"]:
            with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
                pil_frames.append(im.convert("RGB"))
        frames_np = np.stack([np.asarray(fr, dtype=np.uint8) for fr in pil_frames], axis=0)
        fps = float(item.get("fps") or 1.0)
        dur = float(item.get("duration_sec") or (len(pil_frames) / max(fps, 1e-3)))
        v_meta = {
            "fps": fps,
            "total_num_frames": len(pil_frames),
            "frames_indices": list(range(len(pil_frames))),
            "duration": dur,
        }
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": str(item["prompt"]).strip()},
                ],
            }
        )
        prompt_str = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        reqs.append({"prompt": prompt_str, "multi_modal_data": {"video": (frames_np, v_meta)}})

    n_cand = max(1, int(num_candidates))
    eff_temp = float(temperature) if (temperature > 0 or n_cand > 1) else 0.0
    sampling_params = SamplingParams(
        n=n_cand,
        temperature=eff_temp if eff_temp > 0 else 0.0,
        top_p=float(top_p) if eff_temp > 0 else 1.0,
        top_k=int(top_k) if eff_temp > 0 else -1,
        max_tokens=int(max_new_tokens),
        seed=seed,
        skip_special_tokens=False,
    )

    t0 = time.perf_counter()
    outputs = llm.generate(reqs, sampling_params, lora_request=lora_req)
    total_sec = round(time.perf_counter() - t0, 3)

    results: list[dict] = []
    for item, out in zip(items, outputs, strict=True):
        cands = []
        for idx_c, cand in enumerate(out.outputs):
            thinking, code = parse_gemma4_output(cand.text)
            cands.append(
                {
                    "candidate_index": idx_c,
                    "raw_output": cand.text,
                    "thinking": thinking,
                    "strudel_code": code,
                    "output_tokens": len(cand.token_ids),
                    "finish_reason": str(cand.finish_reason),
                }
            )
        results.append(
            {
                "video_id": item["video_id"],
                "model_path": model_id,
                "adapter_path": resolved_adapter,
                "prompt_tokens": len(out.prompt_token_ids or []),
                "batch_generation_sec": total_sec,
                "candidates": cands,
            }
        )
    return results


@app.function(
    image=vllm_image,
    gpu="A100-80GB",
    cpu=8,
    memory=49152,
    timeout=3600 * 2,
    volumes=VOLUMES,
    env=VLLM_ENV,
    secrets=SECRETS,
)
def run_vllm_multimodal_infer_remote(
    items: list[dict],
    model_path: str = "tunevlm_gemma4_12b_stage3_grpo/merged_model",
    adapter_path: str | None = None,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 64,
    max_new_tokens: int = 16384,
    num_candidates: int = 2,
    seed: int | None = 42,
) -> list[dict]:
    """Run batched text + image + silent-video -> Strudel inference in one Modal A100-80GB vLLM pass."""
    import base64
    import io
    import os
    import time

    import numpy as np
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import SamplingParams

    from tunevlm.eval.vllm_engine import _init_vllm_engine
    from tunevlm.train.config import load_train_config
    from tunevlm.train.formatting import parse_gemma4_output

    data_vol.reload()
    cfg = load_train_config("eval_frozen")
    resolved_model, resolved_adapter = _resolve_modal_model_and_adapter(model_path, adapter_path)
    model_id = resolved_model or cfg["model"]["base_model_id"]
    token = os.environ.get("HF_TOKEN")
    processor = AutoProcessor.from_pretrained(model_id, token=token)
    system_prompt = str(cfg.get("system_prompt") or "").strip()
    enable_thinking = bool(cfg["model"].get("enable_thinking", True))

    has_images = any(it.get("modality") == "image" for it in items)
    has_videos = any(it.get("modality") == "video" for it in items)
    llm, lora_req = _init_vllm_engine(
        model_id=model_id,
        adapter_path=resolved_adapter,
        has_images=has_images,
        has_videos=has_videos,
        max_model_len=max(20480, max_new_tokens + 4096),
    )
    hf_vol.commit()

    reqs: list[dict] = []
    for item in items:
        mod = str(item.get("modality") or "text")
        prompt_text = str(item.get("prompt") or "").strip()
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        mm_data: dict = {}
        if mod == "image":
            with Image.open(io.BytesIO(base64.b64decode(item["image_jpeg_b64"]))) as im:
                pil_img = im.convert("RGB")
            mm_data["image"] = pil_img
            messages.append(
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": prompt_text}],
                }
            )
        elif mod == "video":
            pil_frames = []
            for b64 in item["frames_jpeg_b64"]:
                with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
                    pil_frames.append(im.convert("RGB"))
            frames_np = np.stack([np.asarray(fr, dtype=np.uint8) for fr in pil_frames], axis=0)
            fps = float(item.get("fps") or 1.0)
            dur = float(item.get("duration_sec") or (len(pil_frames) / max(fps, 1e-3)))
            v_meta = {
                "fps": fps,
                "total_num_frames": len(pil_frames),
                "frames_indices": list(range(len(pil_frames))),
                "duration": dur,
            }
            mm_data["video"] = (frames_np, v_meta)
            messages.append(
                {
                    "role": "user",
                    "content": [{"type": "video"}, {"type": "text", "text": prompt_text}],
                }
            )
        else:
            messages.append({"role": "user", "content": prompt_text})

        prompt_str = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        req: dict = {"prompt": prompt_str}
        if mm_data:
            req["multi_modal_data"] = mm_data
        reqs.append(req)

    n_cand = max(1, int(num_candidates))
    eff_temp = float(temperature) if (temperature > 0 or n_cand > 1) else 0.0
    sampling_params = SamplingParams(
        n=n_cand,
        temperature=eff_temp if eff_temp > 0 else 0.0,
        top_p=float(top_p) if eff_temp > 0 else 1.0,
        top_k=int(top_k) if eff_temp > 0 else -1,
        max_tokens=int(max_new_tokens),
        seed=seed,
        skip_special_tokens=False,
    )

    t0 = time.perf_counter()
    outputs = llm.generate(reqs, sampling_params, lora_request=lora_req)
    total_sec = round(time.perf_counter() - t0, 3)

    results: list[dict] = []
    for item, out in zip(items, outputs, strict=True):
        cands = []
        for idx_c, cand in enumerate(out.outputs):
            thinking, code = parse_gemma4_output(cand.text)
            cands.append(
                {
                    "candidate_index": idx_c,
                    "raw_output": cand.text,
                    "thinking": thinking,
                    "strudel_code": code,
                    "output_tokens": len(cand.token_ids),
                    "finish_reason": str(cand.finish_reason),
                }
            )
        results.append(
            {
                "item_id": item["item_id"],
                "modality": item.get("modality", "text"),
                "model_path": model_id,
                "adapter_path": resolved_adapter,
                "prompt_tokens": len(out.prompt_token_ids or []),
                "batch_generation_sec": total_sec,
                "candidates": cands,
            }
        )
    return results


@app.function(
    image=vllm_image,
    gpu="A100-80GB",
    cpu=8,
    memory=49152,
    timeout=3600 * 2,
    volumes=VOLUMES,
    env=VLLM_ENV,
    secrets=SECRETS,
)
def run_vllm_eval_gen_remote(
    run_name: str,
    model_path: str | None = None,
    adapter_path: str | None = None,
    modalities: str = "text,edit,image,video",
    limit: int | None = None,
) -> dict:
    from tunevlm.eval.vllm_engine import generate_frozen_with_vllm
    from tunevlm.train.config import load_train_config

    data_vol.reload()
    cfg = load_train_config("eval_frozen")
    mods = [m.strip() for m in modalities.split(",") if m.strip()]
    resolved_model, resolved_adapter = _resolve_modal_model_and_adapter(model_path, adapter_path)
    res = generate_frozen_with_vllm(
        cfg,
        run_name=run_name,
        model_path=resolved_model,
        adapter_path=resolved_adapter,
        modalities=mods,
        limit=limit,
        on_model_loaded=hf_vol.commit,
        on_progress_save=data_vol.commit,
    )
    data_vol.commit()
    hf_vol.commit()
    return res


@app.function(
    image=train_image,
    gpu="L4",
    cpu=10,
    memory=32768,
    timeout=3600 * 2,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_score_frozen_remote(
    run_name: str,
    model_path: str | None = None,
    adapter_path: str | None = None,
    modalities: str = "text,edit,image,video",
    limit: int | None = None,
    neural_scorers: bool = True,
    extra_metadata: dict | None = None,
) -> dict:
    from tunevlm.eval.frozen_eval import score_frozen_from_cache
    from tunevlm.train.config import load_train_config

    data_vol.reload()
    cfg = load_train_config("eval_frozen")
    mods = [m.strip() for m in modalities.split(",") if m.strip()]
    resolved_model, resolved_adapter = _resolve_modal_model_and_adapter(model_path, adapter_path)
    res = score_frozen_from_cache(
        cfg,
        run_name=run_name,
        model_path=resolved_model,
        adapter_path=resolved_adapter,
        modalities=mods,
        limit=limit,
        use_neural_scorers=neural_scorers,
        extra_metadata=extra_metadata,
    )
    data_vol.commit()
    hf_vol.commit()
    strudel_vol.commit()
    return res


@app.function(
    image=vllm_image,
    gpu="A100-80GB",
    cpu=8,
    memory=49152,
    timeout=3600 * 1,
    volumes=VOLUMES,
    env=VLLM_ENV,
    secrets=SECRETS,
)
def run_vllm_musicprefs_gen_remote(
    run_name: str,
    model_path: str | None = None,
    adapter_path: str | None = None,
    limit: int | None = None,
) -> dict:
    from tunevlm.eval.musicprefs_eval import DEFAULT_PROMPTS_CSV
    from tunevlm.eval.vllm_engine import generate_musicprefs_with_vllm
    from tunevlm.train.config import load_train_config

    data_vol.reload()
    cfg = load_train_config("eval_frozen")
    resolved_model, resolved_adapter = _resolve_modal_model_and_adapter(model_path, adapter_path)
    raw_out = Path("/vol/tunelm-v2-data/musicprefs/audio") / f"{run_name}_raw_vllm.jsonl"
    res = generate_musicprefs_with_vllm(
        cfg,
        run_name=run_name,
        prompts_csv=Path("/app") / DEFAULT_PROMPTS_CSV,
        raw_out_path=raw_out,
        model_path=resolved_model,
        adapter_path=resolved_adapter,
        limit=limit,
        on_model_loaded=hf_vol.commit,
    )
    data_vol.commit()
    hf_vol.commit()
    return res


@app.function(
    image=train_image,
    cpu=10,
    memory=16384,
    timeout=3600 * 1,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_render_musicprefs_remote(
    run_name: str,
    seconds: float = 10.0,
) -> dict:
    from tunevlm.eval.musicprefs_eval import render_musicprefs_from_raw
    from tunevlm.train.config import load_train_config

    data_vol.reload()
    cfg = load_train_config("eval_frozen")
    raw_out = Path("/vol/tunelm-v2-data/musicprefs/audio") / f"{run_name}_raw_vllm.jsonl"
    audio_dir = Path("/vol/tunelm-v2-data/musicprefs/audio") / run_name
    res = render_musicprefs_from_raw(
        cfg,
        run_name=run_name,
        raw_jsonl_path=raw_out,
        audio_out_dir=audio_dir,
        seconds=seconds,
    )
    data_vol.commit()
    strudel_vol.commit()
    return res


@app.function(
    image=vllm_image,
    cpu=1,
    memory=1024,
    timeout=3600 * 4,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_vllm_eval_pipeline_remote(
    run_name: str,
    model_path: str | None = None,
    adapter_path: str | None = None,
    modalities: str = "text,edit,image,video",
    limit: int | None = None,
    neural_scorers: bool = True,
) -> dict:
    """Server-side orchestrator: vLLM A100 generation -> L4 scoring (immune to local network drops)."""
    gen_meta = run_vllm_eval_gen_remote.remote(
        run_name=run_name,
        model_path=model_path,
        adapter_path=adapter_path,
        modalities=modalities,
        limit=limit,
    )
    return run_score_frozen_remote.remote(
        run_name=run_name,
        model_path=model_path,
        adapter_path=adapter_path,
        modalities=modalities,
        limit=limit,
        neural_scorers=neural_scorers,
        extra_metadata={"engine": "vllm", "vllm_gen_stats": gen_meta},
    )


@app.local_entrypoint()
def eval_frozen(
    run_name: str = "base_gemma4_12b_it",
    model_path: str = "",
    adapter_path: str = "",
    engine: str = "vllm",
    provider: str = "",
    with_docs: bool = False,
    thinking_level: str = "",
    attempts: int = 1,
    concurrency: int = 4,
    modalities: str = "text,edit,image,video",
    limit: int = 0,
    neural_scorers: bool = True,
    score_only: bool = False,
    spawn: bool = False,
) -> None:
    if score_only:
        kwargs = dict(
            run_name=run_name,
            model_path=model_path or None,
            adapter_path=adapter_path or None,
            modalities=modalities,
            limit=limit or None,
            neural_scorers=neural_scorers,
            extra_metadata={"engine": engine, "score_only": True},
        )
        if spawn:
            fc = run_score_frozen_remote.spawn(**kwargs)
            print(json.dumps({"spawned": True, "function": "run_score_frozen_remote", "call_id": fc.object_id}, indent=2))
            return
        res = run_score_frozen_remote.remote(**kwargs)
    elif provider:
        res = run_provider_eval_remote.remote(
            run_name=run_name,
            provider=provider,
            model=model_path or None,
            with_docs=with_docs,
            thinking_level=thinking_level or None,
            attempts=attempts,
            concurrency=concurrency,
            modalities=modalities,
            limit=limit or None,
            neural_scorers=neural_scorers,
        )
    elif engine == "vllm":
        pipe_kwargs = dict(
            run_name=run_name,
            model_path=model_path or None,
            adapter_path=adapter_path or None,
            modalities=modalities,
            limit=limit or None,
            neural_scorers=neural_scorers,
        )
        if spawn:
            fc = run_vllm_eval_pipeline_remote.spawn(**pipe_kwargs)
            print(json.dumps({"spawned": True, "function": "run_vllm_eval_pipeline_remote", "call_id": fc.object_id}, indent=2))
            return
        res = run_vllm_eval_pipeline_remote.remote(**pipe_kwargs)
    else:
        res = run_eval_remote.remote(
            run_name=run_name,
            model_path=model_path or None,
            adapter_path=adapter_path or None,
            modalities=modalities,
            limit=limit or None,
            neural_scorers=neural_scorers,
        )
    print(json.dumps(res, indent=2))


@app.function(
    image=vllm_image,
    cpu=1,
    memory=1024,
    timeout=3600 * 4,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_vllm_musicprefs_pipeline_remote(
    run_name: str,
    model_path: str | None = None,
    adapter_path: str | None = None,
    seconds: float = 10.0,
    limit: int | None = None,
    skip_generate: bool = False,
    skip_score: bool = False,
) -> dict:
    """Server-side MusicPrefs orchestrator: vLLM A100 gen -> CPU Node render -> L4 V1-exact leaderboard."""
    out: dict = {}
    if not skip_generate:
        out["vllm_generation"] = run_vllm_musicprefs_gen_remote.remote(
            run_name=run_name,
            model_path=model_path,
            adapter_path=adapter_path,
            limit=limit,
        )
        out["rendering"] = run_render_musicprefs_remote.remote(
            run_name=run_name,
            seconds=seconds,
        )
    if not skip_score:
        out["leaderboard"] = run_musicprefs_score_remote.remote(
            run_name=run_name,
            seconds=seconds,
            include_v1_baselines=True,
            limit=limit,
        )
    return out


@app.local_entrypoint()
def eval_musicprefs(
    run_name: str = "tunevlm_base_gemma4_12b",
    model_path: str = "",
    adapter_path: str = "",
    engine: str = "vllm",
    provider: str = "",
    with_docs: bool = False,
    thinking_level: str = "",
    seconds: float = 10.0,
    attempts: int = 1,
    concurrency: int = 4,
    limit: int = 0,
    skip_generate: bool = False,
    skip_score: bool = False,
    spawn: bool = False,
) -> None:
    if not provider and engine == "vllm":
        pipe_kwargs = dict(
            run_name=run_name,
            model_path=model_path or None,
            adapter_path=adapter_path or None,
            seconds=seconds,
            limit=limit or None,
            skip_generate=skip_generate,
            skip_score=skip_score,
        )
        if spawn:
            fc = run_vllm_musicprefs_pipeline_remote.spawn(**pipe_kwargs)
            print(
                json.dumps(
                    {"spawned": True, "function": "run_vllm_musicprefs_pipeline_remote", "call_id": fc.object_id},
                    indent=2,
                )
            )
            return
        print(json.dumps(run_vllm_musicprefs_pipeline_remote.remote(**pipe_kwargs), indent=2))
        return

    out: dict = {}
    if not skip_generate:
        out["generation"] = run_musicprefs_gen_remote.remote(
            run_name=run_name,
            model_path=model_path or None,
            adapter_path=adapter_path or None,
            provider=provider or None,
            with_docs=with_docs,
            thinking_level=thinking_level or None,
            seconds=seconds,
            attempts=attempts,
            concurrency=concurrency,
            limit=limit or None,
        )
    if not skip_score:
        out["leaderboard"] = run_musicprefs_score_remote.remote(
            run_name=run_name,
            seconds=seconds,
            include_v1_baselines=True,
            limit=limit or None,
        )
    print(json.dumps(out, indent=2))
