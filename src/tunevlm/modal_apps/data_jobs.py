"""Modal App for TuneVLM — Phase A Sample Preparation, GPU Synthesis, Verification & HF Sync.

Zero Vast.ai dependency. All heavy model weights and raw/intermediate media live on persistent
Modal Volumes so your laptop stays under ~150 MB of disk usage.

Deploy / Run examples:
    modal run src/tunevlm/modal_apps/data_jobs.py::prepare_stage --stage 1a --tier smoke
    modal run src/tunevlm/modal_apps/data_jobs.py::prepare_stage --stage 2a --tier smoke
    modal run src/tunevlm/modal_apps/data_jobs.py::prepare_stage --stage 2b --tier smoke
    modal run src/tunevlm/modal_apps/data_jobs.py::publish_packed_to_hf --repo-id user/code2music-omni
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

APP_NAME = "tunevlm-data"
DATA_VOL_NAME = "tunelm-v2-data"
HF_VOL_NAME = "tunelm-v2-hf-cache"
STRUDEL_VOL_NAME = "tunelm-v2-strudel-cache"

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name(DATA_VOL_NAME, create_if_missing=True)
hf_vol = modal.Volume.from_name(HF_VOL_NAME, create_if_missing=True)
strudel_vol = modal.Volume.from_name(STRUDEL_VOL_NAME, create_if_missing=True)

VOLUMES = {
    "/vol/tunelm-v2-data": data_vol,
    "/hf-cache": hf_vol,
    "/strudel-cache": strudel_vol,
}

COMMON_ENV = {
    "HF_HUB_CACHE": "/hf-cache/hub",
    "HF_DATASETS_CACHE": "/hf-cache/datasets",
    "HF_HUB_DOWNLOAD_TIMEOUT": "120",
    "HF_HUB_ETAG_TIMEOUT": "60",
    "TORCH_HOME": "/hf-cache/torch",
    "TUNEVLM_REPO_ROOT": "/app",
    "TUNEVLM_DATA_ROOT": "/vol/tunelm-v2-data",
    "TUNEVLM_STRUDEL_CACHE": "/strudel-cache",
}

REPO_ROOT = (
    Path(os.environ.get("TUNEVLM_REPO_ROOT") or os.environ["TUNELM_REPO_ROOT"])
    if (os.environ.get("TUNEVLM_REPO_ROOT") or os.environ.get("TUNELM_REPO_ROOT"))
    else Path(__file__).resolve().parents[3]
)


def _attach_local_sources(img: modal.Image) -> modal.Image:
    """Attach mutable local code/configs/prompts LAST so edits never rebuild Docker layers."""
    if not modal.is_local():
        return img
    return (
        img.add_local_dir(str(REPO_ROOT / "configs"), "/app/configs")
        .add_local_dir(str(REPO_ROOT / "prompts"), "/app/prompts")
        .add_local_dir(str(REPO_ROOT / "assets"), "/app/assets")
        .add_local_python_source("tunevlm")
    )


# Base CPU image (build steps only — verifier + package*.json copied for `npm ci`)
_base_cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "ffmpeg",
        "curl",
        "ca-certificates",
        "git",
        "libgl1",
        "libglib2.0-0",
        "libpipewire-0.3-0",
        "libasound2",
        "libpulse0",
        "libjack-jackd2-0",
    )
    .run_commands(
        "curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && apt-get install -y nodejs"
    )
    .uv_pip_install(
        "pydantic>=2.10,<3",
        "PyYAML>=6.0,<7",
        "numpy>=1.26,<3",
        "pandas>=2.2,<3",
        "pyarrow>=17,<21",
        "requests>=2.32,<3",
        "tqdm>=4.66,<5",
        "rich>=13.9,<15",
        "librosa>=0.10.2,<1",
        "soundfile>=0.12.1,<1",
        "scipy>=1.13,<2",
        "remotezip>=0.12.3,<1",
        "pillow>=10.4,<12",
        "scenedetect[opencv]>=0.6.4,<1",
        "yt-dlp>=2025.1.1",
        "datasets>=3.0,<6",
        "huggingface-hub>=0.28,<2",
        "google-genai>=1.10,<3",
    )
)
if modal.is_local():
    _base_cpu_image = (
        _base_cpu_image.add_local_dir(str(REPO_ROOT / "verifier"), "/app/verifier", copy=True)
        .add_local_file(str(REPO_ROOT / "package.json"), "/app/package.json", copy=True)
        .add_local_file(str(REPO_ROOT / "package-lock.json"), "/app/package-lock.json", copy=True)
        .run_commands("cd /app && npm ci")
    )

# GPU build layers MUST precede add_local_* mounts
_base_gpu_image = (
    _base_cpu_image.uv_pip_install(
        "torch>=2.5",
        "torchaudio>=2.5",
        "torchvision>=0.20",
        "transformers>=4.50",
        "diffusers @ git+https://github.com/huggingface/diffusers@dafe3733fcfdbf3c48915fe77be3aef65b5d6a2d",
        "accelerate>=1.2",
        "scikit-learn>=1.5",
        "demucs>=4.0.1",
        "av>=13.0",
        "laion-clap>=1.1.7",
        "audiobox-aesthetics>=0.0.4",
        "loguru>=0.7.3",
        "einops>=0.8.1",
        "einops-exts>=0.0.4",
        "diskcache",
        "toml",
        "matplotlib>=3.7.5",
        "numba>=0.60",
        "vector-quantize-pytorch>=1.27.15",
        "modelscope",
    )
    .run_commands(
        "pip install --no-deps 'ace-step @ git+https://github.com/ace-step/ACE-Step-1.5.git' 'stable-audio-3 @ git+https://github.com/Stability-AI/stable-audio-3.git'"
    )
)

cpu_image = _attach_local_sources(_base_cpu_image)
gpu_image = _attach_local_sources(_base_gpu_image)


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
    """Pass HF_TOKEN, GEMINI_API_KEY, and optional YT_COOKIES_TXT into Modal containers.

    Always returns a single Secret object in both local and remote contexts so Modal's
    function dependency list stays identical during container hydration.
    """
    if modal.is_local():
        secret_env = _read_local_env_keys(
            REPO_ROOT / ".env.local", ("HF_TOKEN", "GEMINI_API_KEY", "YT_COOKIES_TXT")
        )
        cookies_file = REPO_ROOT / "cookies.txt"
        if "YT_COOKIES_TXT" not in secret_env and cookies_file.is_file():
            secret_env["YT_COOKIES_TXT"] = cookies_file.read_text(encoding="utf-8")
    else:
        secret_env = {}
    return [modal.Secret.from_dict(secret_env)]


SECRETS = _build_secrets()


@app.function(
    image=cpu_image,
    cpu=8,
    memory=16384,
    timeout=3600 * 8,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_cpu_acquire(stage: str, tier: str = "mvp", data_root_subdir: str = "") -> dict:
    """Run CPU-heavy Phase A acquisition (FMA remotezip, Slakh2100, Jamendo, Images, RL pool)."""
    from tunevlm.data.common.config import load_stage_config, resolve_stage_id

    sid = resolve_stage_id(stage)
    root = Path("/vol/tunelm-v2-data") / data_root_subdir if data_root_subdir else Path("/vol/tunelm-v2-data")
    cfg = load_stage_config(sid, tier=tier, data_root=root)

    if sid == "01_text_to_strudel":
        from tunevlm.data.text_to_strudel.pipeline import run_phase_a_real_audio

        res = run_phase_a_real_audio(cfg)
    elif sid == "03_image_to_strudel":
        from tunevlm.data.image_to_strudel.acquire_images import acquire_candidate_images

        res = acquire_candidate_images(cfg)
    elif sid == "06_rl_pool":
        from tunevlm.data.rl_pool.pipeline import run_phase_a_rl_pool

        res = run_phase_a_rl_pool(cfg, on_checkpoint=data_vol.commit)
    else:
        raise ValueError(f"Stage {sid} should use run_gpu_prepare")

    data_vol.commit()
    return res


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=3600 * 20,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_gpu_l4_stage(
    stage: str,
    step: str,
    tier: str = "mvp",
    refresh_t2m: bool = False,
    t2m_backend: str = "stable_audio_3_medium",
    data_root_subdir: str = "",
) -> dict:
    """Run L4 GPU stages: Demucs, EmbeddingGemma 2 clustering, Open VLM captioning, Stable Audio 3 / ACE-Step 1.5, VidMuse."""
    from tunevlm.data.common.config import load_stage_config, resolve_stage_id

    sid = resolve_stage_id(stage)
    root = Path("/vol/tunelm-v2-data") / data_root_subdir if data_root_subdir else Path("/vol/tunelm-v2-data")
    cfg = load_stage_config(sid, tier=tier, data_root=root)

    if sid == "03_image_to_strudel" and step == "cluster":
        from tunevlm.data.image_to_strudel.cluster import cluster_and_select_images

        res = cluster_and_select_images(cfg)
    elif sid == "03_image_to_strudel" and step == "caption":
        from tunevlm.data.image_to_strudel.caption_vlm import caption_selected_images

        res = caption_selected_images(cfg, on_checkpoint=data_vol.commit)
    elif sid == "03_image_to_strudel" and step in {"synthesize_l4", "synthesize_acestep"}:
        from tunevlm.data.image_to_strudel.synthesize_t2m import synthesize_image_music

        cfg["sample_prep"]["t2m_synthesis"]["backend"] = t2m_backend
        res = synthesize_image_music(cfg, refresh_t2m=refresh_t2m, on_checkpoint=data_vol.commit)
    elif sid == "04_video_to_strudel":
        from tunevlm.data.video_to_strudel.pipeline import run_phase_a_vidmuse

        cookies = Path("/tmp/yt_cookies.txt") if os.environ.get("YT_COOKIES_TXT") else None
        if cookies and os.environ.get("YT_COOKIES_TXT"):
            cookies.write_text(os.environ["YT_COOKIES_TXT"], encoding="utf-8")
        res = run_phase_a_vidmuse(
            cfg,
            cookies_path=cookies,
            t2m_backend_override=t2m_backend,
            on_checkpoint=data_vol.commit,
        )
    elif sid == "01_text_to_strudel" and step in {"t2m_l4", "t2m_acestep"}:
        from tunevlm.data.text_to_strudel.synthesize_t2m import synthesize_text_t2m_supplement

        cfg["sample_prep"]["open_t2m"]["backend"] = t2m_backend
        res = synthesize_text_t2m_supplement(
            cfg, refresh_t2m=refresh_t2m, on_checkpoint=data_vol.commit
        )
    else:
        raise ValueError(f"Unsupported L4 job: stage={sid}, step={step}")

    data_vol.commit()
    hf_vol.commit()
    return res


@app.function(
    image=gpu_image,
    gpu="A100-40GB",
    cpu=8,
    memory=65536,
    timeout=3600 * 8,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_gpu_a100_t2m(
    stage: str, tier: str = "mvp", backend: str = "minimax_music3", refresh_t2m: bool = False
) -> dict:
    """Run MiniMax-Music3 (or ACE-Step) 20-40s instrumental synthesis on Modal A100-40GB."""
    from tunevlm.data.common.config import load_stage_config, resolve_stage_id

    sid = resolve_stage_id(stage)
    cfg = load_stage_config(sid, tier=tier, data_root=Path("/vol/tunelm-v2-data"))

    if sid == "01_text_to_strudel":
        from tunevlm.data.text_to_strudel.synthesize_t2m import synthesize_text_t2m_supplement

        cfg["sample_prep"]["open_t2m"]["backend"] = backend
        res = synthesize_text_t2m_supplement(cfg, refresh_t2m=refresh_t2m)
    elif sid == "03_image_to_strudel":
        from tunevlm.data.image_to_strudel.synthesize_t2m import synthesize_image_music

        cfg["sample_prep"]["t2m_synthesis"]["backend"] = backend
        res = synthesize_image_music(cfg, refresh_t2m=refresh_t2m)
    else:
        raise ValueError(f"T2M synthesis not applicable to stage {sid}")

    data_vol.commit()
    hf_vol.commit()
    return res


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    timeout=600,
    volumes=VOLUMES,
    env=COMMON_ENV,
)
def render_strudel_worker(sample_id: str, code: str, seconds: float) -> dict:
    """Parallel Modal CPU worker rendering one Strudel script via Node Superdough."""
    from tunevlm.strudel.renderer import render_strudel_wav

    out_wav = Path("/vol/tunelm-v2-data/_modal_renders") / f"{sample_id}.wav"
    res = render_strudel_wav(
        code,
        out_wav,
        Path("/strudel-cache"),
        seconds=seconds,
    )
    strudel_vol.commit()
    data_vol.commit()
    return {"sample_id": sample_id, **res.to_dict()}


@app.function(
    image=cpu_image,
    cpu=8,
    memory=16384,
    timeout=3600 * 4,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def publish_stage_to_hf(
    stage_id: str,
    phase: str = "samples",
    repo_id: str = "code2music-omni",
    commit_message: str = "",
) -> dict:
    """Push decoupled samples/<stage_id>/ or strudel/<stage_id>/ from Modal Volume to Private HF repo."""
    from tunevlm.data.pack.publish_hf import publish_stage_samples, publish_stage_strudel

    data_root = Path("/vol/tunelm-v2-data")
    if phase == "samples":
        return publish_stage_samples(
            data_root=data_root,
            stage_id=stage_id,
            repo_id=repo_id,
            commit_message=commit_message or f"Phase A samples: {stage_id}",
        )
    if phase == "strudel":
        return publish_stage_strudel(
            data_root=data_root,
            stage_id=stage_id,
            repo_id=repo_id,
            commit_message=commit_message or f"Phase B strudel: {stage_id}",
        )
    raise ValueError(f"Unsupported phase '{phase}'. Use 'samples' or 'strudel'.")


@app.function(
    image=cpu_image,
    cpu=8,
    memory=16384,
    timeout=3600 * 3,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_backfill_videos(
    stage_id: str = "04_video_to_strudel",
    push_hf: bool = True,
    repo_id: str = "code2music-omni",
    max_side_px: int = 512,
    crf: int = 26,
    workers: int = 8,
) -> dict:
    """Export cropped silent H.264 MP4s for an existing video stage and push only new MP4s + manifest to HF."""
    from tunevlm.data.common.config import load_stage_config, resolve_stage_id
    from tunevlm.data.pack.publish_hf import publish_stage_samples
    from tunevlm.data.video_to_strudel.backfill_videos import backfill_cropped_videos

    sid = resolve_stage_id(stage_id)
    data_root = Path("/vol/tunelm-v2-data")
    cfg = load_stage_config(sid, tier="full", data_root=data_root)
    cookies = Path("/tmp/yt_cookies.txt") if os.environ.get("YT_COOKIES_TXT") else None
    if cookies and os.environ.get("YT_COOKIES_TXT"):
        cookies.write_text(os.environ["YT_COOKIES_TXT"], encoding="utf-8")
    res = backfill_cropped_videos(
        cfg,
        stage_id=sid,
        max_side_px=max_side_px,
        crf=crf,
        workers=workers,
        cookies_path=cookies,
        on_checkpoint=data_vol.commit,
    )
    data_vol.commit()
    out: dict = {"backfill": res}
    if push_hf:
        print(f"[backfill-videos] Pushing updated manifest + new cropped MP4s for {sid} -> {repo_id}...")
        out["hf_push"] = publish_stage_samples(
            data_root=data_root,
            stage_id=sid,
            repo_id=repo_id,
            commit_message=f"Add cropped silent 512px MP4 videos: {sid}",
        )
    print(f"[backfill-videos] Completed {sid}:", out)
    return out


@app.local_entrypoint()
def backfill_videos(
    stages: str = "04_video_to_strudel",
    push_hf: bool = True,
    repo_id: str = "code2music-omni",
    max_side_px: int = 512,
    crf: int = 26,
    workers: int = 8,
) -> None:
    """Spawn CPU-only cropped silent MP4 backfill + HF sync for one or more stages in the cloud."""
    for st in [s.strip() for s in stages.split(",") if s.strip()]:
        fc = run_backfill_videos.spawn(st, push_hf, repo_id, max_side_px, crf, workers)
        print(f"[modal] Spawned cropped MP4 backfill for stage={st} -> call_id={fc.object_id}")


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    timeout=3600 * 2,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def publish_packed_to_hf(
    repo_id: str = "code2music-omni", commit_message: str = "Update TuneVLM dataset"
) -> dict:
    """Push compact packed/ dataset + cost_ledger.jsonl from Modal Volume to Private HF Dataset repo."""
    from tunevlm.data.pack.publish_hf import publish_to_huggingface

    return publish_to_huggingface(
        data_root=Path("/vol/tunelm-v2-data"),
        repo_id=repo_id,
        commit_message=commit_message,
    )


@app.function(
    image=cpu_image,
    cpu=8,
    memory=16384,
    timeout=3600 * 3,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_pack_and_publish(
    tier: str = "full",
    push_hf: bool = True,
    repo_id: str = "code2music-omni",
    commit_message: str = "Stage 07 packed Gemma 4 12B TuneVLM dataset",
) -> dict:
    """Run Stage 07 Gemma 4 12B student packing on Modal Volume and optionally publish to Private HF repo."""
    from tunevlm.data.common.config import load_stage_config
    from tunevlm.data.pack.pack_student import pack_student_dataset
    from tunevlm.data.pack.publish_hf import publish_to_huggingface

    data_root = Path("/vol/tunelm-v2-data")
    cfg = load_stage_config("07_pack_splits", tier=tier, data_root=data_root)
    summary = pack_student_dataset(cfg)
    data_vol.commit()
    print("[modal-pack] Stage 07 pack summary:", summary, flush=True)

    out: dict = {"pack_summary": summary}
    if push_hf:
        out["hf_publish"] = publish_to_huggingface(
            data_root=data_root,
            repo_id=repo_id,
            commit_message=commit_message,
        )
        print("[modal-pack] HF publish result:", out["hf_publish"], flush=True)
    return out


@app.local_entrypoint()
def pack_and_publish(
    tier: str = "full",
    push_hf: bool = True,
    repo_id: str = "code2music-omni",
) -> None:
    """Pack Stage 07 Gemma 4 12B splits on Modal Volume and push to Private HF repo."""
    import json

    res = run_pack_and_publish.remote(tier=tier, push_hf=push_hf, repo_id=repo_id)
    print(json.dumps(res, indent=2))


@app.function(
    image=cpu_image,
    cpu=0.5,
    memory=512,
    timeout=3600 * 24,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def orchestrate_stage_remote(
    stage: str = "1a",
    tier: str = "full",
    t2m_backend: str = "stable_audio_3_medium",
    refresh_t2m: bool = False,
    push_hf: bool = False,
    data_root_subdir: str = "",
) -> dict:
    """Cloud-side orchestrator so multi-step stages run end-to-end on Modal even if your laptop closes."""
    from tunevlm.data.common.config import load_base_config, resolve_stage_id

    sid = resolve_stage_id(stage)
    base_cfg = load_base_config()
    hf_cfg = base_cfg.get("huggingface", {})
    auto_tiers = hf_cfg.get("auto_push_on_tiers", ["full"])
    repo_id = str(hf_cfg.get("private_dataset_repo", "code2music-omni"))

    out: dict = {
        "stage_id": sid,
        "tier": tier,
        "t2m_backend": t2m_backend,
        "data_root_subdir": data_root_subdir,
        "steps": {},
    }
    print(f"[modal-cloud] Orchestrating {sid} (tier={tier}, subdir={data_root_subdir or 'root'}, t2m_backend={t2m_backend})...")

    if sid == "01_text_to_strudel":
        out["steps"]["acquire"] = run_cpu_acquire.remote(sid, tier, data_root_subdir)
        if t2m_backend in {"stable_audio_3_medium", "stable_audio_3_small", "ace_step_1_5"}:
            out["steps"]["t2m"] = run_gpu_l4_stage.remote(sid, "t2m_l4", tier, refresh_t2m, t2m_backend, data_root_subdir)
        else:
            out["steps"]["t2m"] = run_gpu_a100_t2m.remote(sid, tier, t2m_backend, refresh_t2m)
    elif sid == "03_image_to_strudel":
        out["steps"]["acquire"] = run_cpu_acquire.remote(sid, tier, data_root_subdir)
        out["steps"]["cluster"] = run_gpu_l4_stage.remote(sid, "cluster", tier, False, t2m_backend, data_root_subdir)
        out["steps"]["caption"] = run_gpu_l4_stage.remote(sid, "caption", tier, False, t2m_backend, data_root_subdir)
        if t2m_backend in {"stable_audio_3_medium", "stable_audio_3_small", "ace_step_1_5"}:
            out["steps"]["t2m"] = run_gpu_l4_stage.remote(
                sid, "synthesize_l4", tier, refresh_t2m, t2m_backend, data_root_subdir
            )
        else:
            out["steps"]["t2m"] = run_gpu_a100_t2m.remote(sid, tier, t2m_backend, refresh_t2m)
    elif sid == "04_video_to_strudel":
        out["steps"]["video"] = run_gpu_l4_stage.remote(
            sid, "vidmuse", tier, refresh_t2m, t2m_backend, data_root_subdir
        )
    elif sid == "06_rl_pool":
        out["steps"]["rl_pool"] = run_cpu_acquire.remote(sid, tier, data_root_subdir)
    else:
        return out

    if push_hf or tier in auto_tiers:
        print(f"[modal-cloud] Auto-pushing samples/{sid}/ -> {repo_id}...")
        out["steps"]["hf_push"] = publish_stage_to_hf.remote(
            sid, "samples", repo_id, f"Phase A samples: {sid} ({tier})"
        )
    print(f"[modal-cloud] Completed {sid}:", out)
    return out


@app.function(
    image=cpu_image,
    cpu=8,
    memory=16384,
    timeout=3600 * 24,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_phase_b_stages(
    stages: str = "2a,2b",
    tier: str = "mvp",
    mode: str = "batch",
    data_root_subdir: str = "",
    model_override: str = "",
    thinking_level: str = "",
) -> dict:
    """Run Phase B Gemini Batch loop across one or more stages in a single Modal CPU container.

    Submits all stages' R0 batches back-to-back after warming the shared implicit prefix cache,
    polls & renders completed batches without volume-commit collisions, then runs consolidated R1
    and Call-2 visual enrichment batches until all stages complete.
    """
    import time

    from tunevlm.data.common.config import load_stage_config, resolve_stage_id
    from tunevlm.data.common.config import stage_dir as _stage_dir
    from tunevlm.data.common.refinement import load_candidates
    from tunevlm.data.common.runner import run_phase_b_generation

    stage_ids = [resolve_stage_id(s) for s in stages.split(",") if s.strip()]
    root = (
        Path("/vol/tunelm-v2-data") / data_root_subdir
        if data_root_subdir
        else Path("/vol/tunelm-v2-data")
    )

    cfgs: dict[str, dict] = {}
    for sid in stage_ids:
        cfg = load_stage_config(
            sid,
            tier=tier,
            data_root=root,
            model_override=(model_override or None),
            execution_mode=mode,
        )
        cfg["paths"]["strudel_asset_cache"] = "/strudel-cache"
        if thinking_level:
            cfg["teacher"]["thinking_level"] = thinking_level
            cfg.setdefault("teacher_gen", {})["thinking_level"] = thinking_level
        cfgs[sid] = cfg
        print(
            f"[modal-phase-b] Configured {sid} (subdir={data_root_subdir or 'root'}, "
            f"model={cfg['teacher_gen'].get('model') or cfg['teacher']['model']}, "
            f"thinking={cfg['teacher_gen'].get('thinking_level') or cfg['teacher']['thinking_level']}, "
            f"mb_size={cfg['teacher_gen'].get('mini_batch_size')}, "
            f"enrich={cfg['teacher'].get('enrich_model')}, mode={mode})",
            flush=True,
        )

    summaries: dict[str, dict] = {}
    done_stages: set[str] = set()
    poll_sec = 60

    for iteration in range(1, 2000):
        for sid in stage_ids:
            if sid in done_stages:
                continue
            cfg = cfgs[sid]
            summary = run_phase_b_generation(
                cfg,
                wait_for_batches=False,
                enable_neural_scorers=False,
            )
            data_vol.commit()
            strudel_vol.commit()
            summaries[sid] = summary
            print(f"[modal-phase-b] iter={iteration} {sid}: {summary}", flush=True)

            counts = summary.get("status_counts") or {}
            active = int(summary.get("active_batches") or 0)
            pending_work = int(counts.get("pending", 0)) + int(counts.get("refining", 0))
            if active == 0 and pending_work == 0:
                recs = load_candidates(_stage_dir(cfg))
                need_enrich = sum(
                    1
                    for r in recs.values()
                    if r.status in {"accepted", "accepted_floor"}
                    and r.best_attempt is not None
                    and bool(r.best_attempt.strudel_code)
                    and not r.best_attempt.thinking
                )
                if need_enrich == 0:
                    done_stages.add(sid)
                    print(f"[modal-phase-b] {sid} COMPLETED cleanly: {summary}", flush=True)

        if len(done_stages) >= len(stage_ids):
            break
        time.sleep(poll_sec)

    print(f"[modal-phase-b] ALL STAGES COMPLETE: {summaries}", flush=True)
    return summaries


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    timeout=300,
    volumes=VOLUMES,
    env=COMMON_ENV,
)
def smoke_test_cpu_render() -> dict:
    """Verify Node Superdough WAV rendering works cleanly inside cpu_image."""
    from tunevlm.strudel.renderer import render_strudel_wav

    code = 'setcpm(120/4)\n$: s("bd sd hh*4").bank("RolandTR909").gain(0.7)\n$: note("c3 e3 g3 b3").s("gm_epiano1").gain(0.5)\n'
    out_wav = Path("/tmp/smoke_cpu_render.wav")
    res = render_strudel_wav(code, out_wav, Path("/strudel-cache"), seconds=4.0)
    size = out_wav.stat().st_size if out_wav.is_file() else 0
    out_wav.unlink(missing_ok=True)
    strudel_vol.commit()
    return {"valid": res.valid, "error": res.error, "wav_bytes": size, "rms_dbfs": res.rms_dbfs}


@app.local_entrypoint()
def verify_cpu_render() -> None:
    """Smoke-test Node Superdough rendering on Modal cpu_image before running batch jobs."""
    import json

    res = smoke_test_cpu_render.remote()
    print(json.dumps(res, indent=2))
    if not res.get("valid"):
        raise SystemExit(1)


@app.function(
    image=cpu_image,
    cpu=16,
    memory=32768,
    timeout=3600 * 12,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_rescore_and_enrich_stages(
    stages: str = "2a,2b",
    tier: str = "mvp",
    data_root_subdir: str = "v21",
    workers: int = 8,
    skip_enrich: bool = False,
) -> dict:
    """Re-render & DSP-score already-saved R0/R1 scripts ($0 Call-1 spend), then run ONLY Call-2 visual enrich."""
    import time

    from tunevlm.data.common.config import load_stage_config, resolve_stage_id
    from tunevlm.data.common.config import stage_dir as _stage_dir
    from tunevlm.data.common.refinement import load_candidates, rescore_existing_stage_attempts
    from tunevlm.data.common.runner import run_phase_b_generation

    stage_ids = [resolve_stage_id(s) for s in stages.split(",") if s.strip()]
    root = (
        Path("/vol/tunelm-v2-data") / data_root_subdir
        if data_root_subdir
        else Path("/vol/tunelm-v2-data")
    )

    cfgs: dict[str, dict] = {}
    out: dict[str, dict] = {"rescore": {}, "enrich": {}}

    # 1. Zero-API-spend re-scoring of already-saved R0 + R1 Strudel scripts
    for sid in stage_ids:
        cfg = load_stage_config(sid, tier=tier, data_root=root, execution_mode="batch")
        cfg["paths"]["strudel_asset_cache"] = "/strudel-cache"
        cfgs[sid] = cfg
        print(f"[modal-rescore] Re-rendering & DSP-scoring saved R0/R1 scripts for {sid}...", flush=True)
        res = rescore_existing_stage_attempts(
            cfg,
            data_root=root,
            asset_cache_dir=Path("/strudel-cache"),
            max_workers=workers,
            on_checkpoint=lambda: (data_vol.commit(), strudel_vol.commit()),
        )
        data_vol.commit()
        strudel_vol.commit()
        out["rescore"][sid] = res
        print(f"[modal-rescore] {sid} DONE: {res}", flush=True)

    if skip_enrich:
        return out

    # 2. Strictly Call-2 visual enrichment ONLY (only_round=99 -> NEVER calls Call-1!)
    done_stages: set[str] = set()
    for iteration in range(1, 1000):
        for sid in stage_ids:
            if sid in done_stages:
                continue
            cfg = cfgs[sid]
            summary = run_phase_b_generation(
                cfg,
                wait_for_batches=False,
                only_round=99,
                enable_neural_scorers=False,
            )
            data_vol.commit()
            out["enrich"][sid] = summary
            print(f"[modal-enrich] iter={iteration} {sid}: {summary}", flush=True)

            active = int(summary.get("active_batches") or 0)
            if active == 0:
                recs = load_candidates(_stage_dir(cfg))
                need_enrich = sum(
                    1
                    for r in recs.values()
                    if r.status in {"accepted", "accepted_floor"}
                    and r.best_attempt is not None
                    and bool(r.best_attempt.strudel_code)
                    and not r.best_attempt.thinking
                )
                if need_enrich == 0:
                    done_stages.add(sid)
                    print(f"[modal-enrich] {sid} COMPLETED: {summary}", flush=True)
        if len(done_stages) >= len(stage_ids):
            break
        time.sleep(60)

    print(f"[modal-rescore-enrich] ALL COMPLETE: {out}", flush=True)
    return out


@app.local_entrypoint()
def rescore_and_enrich(
    stages: str = "2a,2b",
    tier: str = "mvp",
    data_root_subdir: str = "v21",
    workers: int = 8,
    skip_enrich: bool = False,
) -> None:
    """Spawn detached zero-Call-1 rescore + Call-2 visual enrich on Modal CPU."""
    fc = run_rescore_and_enrich_stages.spawn(
        stages, tier, data_root_subdir, workers, skip_enrich
    )
    print(
        f"[modal] Spawned rescore_and_enrich for stages={stages} (subdir={data_root_subdir}) "
        f"-> call_id={fc.object_id}"
    )


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    timeout=3600 * 6,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_enrich_v20_reuse_remote(poll_sec: int = 30) -> dict:
    """Run Call-2 pixel-grounded visual enrichment ONLY (gemini-3.8-flash Batch) on clean non-collapsed v2.0 samples."""
    from tunevlm.data.pack.finalize_v21 import run_call2_visual_reenrich_v20_reuse

    data_root = Path("/vol/tunelm-v2-data")
    res = run_call2_visual_reenrich_v20_reuse(
        data_root=data_root,
        v21_root=data_root / "v21",
        reuse_root=data_root / "v20_reuse",
        poll_sec=poll_sec,
        on_checkpoint=data_vol.commit,
    )
    data_vol.commit()
    print("[modal-v20-reuse] DONE:", res, flush=True)
    return res


@app.local_entrypoint()
def enrich_v20_reuse(poll_sec: int = 30) -> None:
    """Run Call-2 pixel-grounded enrichment on clean v2.0 images + Pexels videos on Modal CPU."""
    import json

    res = run_enrich_v20_reuse_remote.remote(poll_sec=poll_sec)
    print(json.dumps(res, indent=2))


@app.function(
    image=cpu_image,
    cpu=8,
    memory=16384,
    timeout=3600 * 4,
    volumes=VOLUMES,
    env=COMMON_ENV,
    secrets=SECRETS,
)
def run_finalize_v21_remote(
    push_hf: bool = True,
    repo_id: str = "code2music-omni",
    commit_message: str = "Finalize TuneVLM v2.1 dataset: visually-grounded 2A/2B + 70% unguided prompts",
) -> dict:
    """Merge v2.1 + re-enriched v2.0 into Modal root, repack Stage 2 (preserving locked eval/S1/RL), verify, and push to HF."""
    from huggingface_hub import CommitOperationAdd, HfApi

    from tunevlm.data.common.media_utils import read_jsonl
    from tunevlm.data.common.schemas import StudentExample
    from tunevlm.data.pack.finalize_v21 import VISUAL_STAGES, merge_repack_and_verify_v21
    from tunevlm.data.pack.publish_hf import (
        publish_stage_samples,
        publish_stage_strudel,
        resolve_hf_repo_id,
    )

    data_root = Path("/vol/tunelm-v2-data")
    summary = merge_repack_and_verify_v21(
        data_root=data_root,
        v21_root=data_root / "v21",
        reuse_root=data_root / "v20_reuse",
        minimal_visual_ratio=0.70,
        stage1_replay_ratio=0.40,
        on_checkpoint=data_vol.commit,
    )
    data_vol.commit()
    out: dict = {"merge_and_pack": summary}

    if push_hf:
        hf_token = os.environ.get("HF_TOKEN")
        resolved = resolve_hf_repo_id(repo_id, token=hf_token)
        api = HfApi(token=hf_token)

        hf_uploads: dict = {"repo_id": resolved, "samples": {}, "strudel": {}}
        for sid in VISUAL_STAGES:
            hf_uploads["samples"][sid] = publish_stage_samples(
                data_root=data_root,
                stage_id=sid,
                repo_id=resolved,
                commit_message=f"{commit_message} (samples {sid})",
                token=hf_token,
            )
            hf_uploads["strudel"][sid] = publish_stage_strudel(
                data_root=data_root,
                stage_id=sid,
                repo_id=resolved,
                commit_message=f"{commit_message} (strudel {sid})",
                token=hf_token,
            )

        # Update ONLY packed/train_sft_stage2.jsonl + packed/dataset_summary.json (eval/S1/RL stay untouched!)
        packed_dir = data_root / "packed"
        packed_ops = [
            CommitOperationAdd(
                path_in_repo="packed/train_sft_stage2.jsonl",
                path_or_fileobj=str(packed_dir / "train_sft_stage2.jsonl"),
            ),
            CommitOperationAdd(
                path_in_repo="packed/dataset_summary.json",
                path_or_fileobj=str(packed_dir / "dataset_summary.json"),
            ),
        ]
        api.create_commit(
            repo_id=resolved,
            repo_type="dataset",
            operations=packed_ops,
            commit_message=f"{commit_message} (packed Stage 2 + summary)",
        )

        # Post-upload HF integrity check: verify 100% of media paths across ALL 4 splits exist on HF!
        hf_files = set(api.list_repo_files(repo_id=resolved, repo_type="dataset"))
        hf_missing: list[str] = []
        for split_fname in (
            "train_sft_stage2.jsonl",
            "rl_pool_stage3.jsonl",
            "eval_frozen.jsonl",
        ):
            for ex in read_jsonl(packed_dir / split_fname, StudentExample):
                for p in (*ex.images, *ex.video_frames, *([ex.video_path] if ex.video_path else [])):
                    if p not in hf_files:
                        hf_missing.append(f"{split_fname}:{ex.example_id}:{p}")
        hf_uploads["hf_total_files"] = len(hf_files)
        hf_uploads["hf_missing_media_count"] = len(hf_missing)
        hf_uploads["hf_missing_media_sample"] = hf_missing[:10]
        if hf_missing:
            raise RuntimeError(
                f"HF media integrity check FAILED ({len(hf_missing)} missing on {resolved}):\n"
                + "\n".join(hf_missing[:20])
            )
        out["hf_publish"] = hf_uploads

    print("[modal-finalize-v21] ALL COMPLETE:", out, flush=True)
    return out


@app.local_entrypoint()
def finalize_v21_dataset(
    push_hf: bool = True,
    repo_id: str = "code2music-omni",
) -> None:
    """Merge v2.1 + re-enriched v2.0, repack Stage 2, verify zero leaks/gaps, and push final dataset to HF."""
    import json

    res = run_finalize_v21_remote.remote(push_hf=push_hf, repo_id=repo_id)
    print(json.dumps(res, indent=2))


@app.function(
    image=cpu_image,
    cpu=8,
    memory=16384,
    timeout=1800,
    volumes=VOLUMES,
    env=COMMON_ENV,
)
def build_stage2_media_tar_remote(max_frames: int = 24) -> dict:
    """Pack train_sft_stage2.jsonl + all referenced images & sampled video frames into a single fast .tar on Modal Volume."""
    import json
    import tarfile
    import time

    root = Path("/vol/tunelm-v2-data")
    train_jsonl = root / "packed" / "train_sft_stage2.jsonl"
    out_tar = root / "_code_bundles" / "stage2_v21_media.tar"
    out_tar.parent.mkdir(parents=True, exist_ok=True)

    def _sub_idx(n: int, k: int) -> list[int]:
        if n <= k:
            return list(range(n))
        if k <= 1:
            return [0]
        return [round(i * (n - 1) / (k - 1)) for i in range(k)]

    needed: set[str] = set()
    with train_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            for p in row.get("images") or []:
                if p:
                    needed.add(p)
            vframes = [p for p in (row.get("video_frames") or []) if p]
            if vframes:
                for idx in _sub_idx(len(vframes), max_frames):
                    needed.add(vframes[idx])

    t0 = time.monotonic()
    file_list = sorted(needed)
    print(f"[tar-stage2] Reading {len(file_list)} media files in parallel (32 threads) -> /tmp/stage2_v21_media.tar...", flush=True)
    import io
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    tmp_tar = Path("/tmp/stage2_v21_media.tar")

    def _read_one(rel: str) -> tuple[str, bytes]:
        disk_rel = "stages/" + rel[len("samples/"):] if rel.startswith("samples/") else rel
        src = root / disk_rel
        return rel, src.read_bytes()

    added = 0
    with tarfile.open(tmp_tar, "w") as tf:
        tf.add(train_jsonl, arcname="packed/train_sft_stage2.jsonl")
        with ThreadPoolExecutor(max_workers=32) as pool:
            for rel, data in pool.map(_read_one, file_list):
                ti = tarfile.TarInfo(name=rel)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
                added += 1
                if added % 4000 == 0:
                    print(f"[tar-stage2] packed {added}/{len(file_list)} ({time.monotonic()-t0:.1f}s)", flush=True)

    size_mb = tmp_tar.stat().st_size / (1024 * 1024)
    print(f"[tar-stage2] Copying {size_mb:.1f} MB tar to Modal Volume {out_tar}...", flush=True)
    shutil.copy2(tmp_tar, out_tar)
    tmp_tar.unlink(missing_ok=True)
    data_vol.commit()
    dt = time.monotonic() - t0
    res = {"tar_path": str(out_tar), "files": added + 1, "size_mb": round(size_mb, 1), "elapsed_sec": round(dt, 1)}
    print("[tar-stage2] DONE:", res, flush=True)
    return res


@app.local_entrypoint()
def pack_stage2_media_tar() -> None:
    """Create a single fast-download .tar of Stage 2 training media on Modal Volume."""
    import json

    print(json.dumps(build_stage2_media_tar_remote.remote(), indent=2))


@app.function(
    image=cpu_image,
    cpu=8,
    memory=16384,
    timeout=1800,
    volumes=VOLUMES,
    env=COMMON_ENV,
)
def build_stage3_rl_media_tar_remote(max_keyframes: int = 16) -> dict:
    """Pack rl_pool_stage3.jsonl + all RL images & sampled video keyframes into a single fast .tar on Modal Volume."""
    import io
    import json
    import shutil
    import tarfile
    import time
    from concurrent.futures import ThreadPoolExecutor

    root = Path("/vol/tunelm-v2-data")
    rl_jsonl = root / "packed" / "rl_pool_stage3.jsonl"
    out_tar = root / "_code_bundles" / "stage3_rl_media.tar"
    out_tar.parent.mkdir(parents=True, exist_ok=True)

    def _sub_idx(n: int, k: int) -> list[int]:
        if n <= k:
            return list(range(n))
        if k <= 1:
            return [0]
        return [round(i * (n - 1) / (k - 1)) for i in range(k)]

    needed: set[str] = set()
    with rl_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            for p in row.get("images") or []:
                if p:
                    needed.add(p)
            vframes = [p for p in (row.get("video_frames") or []) if p]
            if vframes:
                # Include both prompt keyframes (8) and reward keyframes (6)
                for k in (max_keyframes, 6):
                    for idx in _sub_idx(len(vframes), k):
                        needed.add(vframes[idx])

    t0 = time.monotonic()
    file_list = sorted(needed)
    tmp_tar = Path("/tmp/stage3_rl_media.tar")
    print(f"[tar-stage3-rl] Reading {len(file_list)} RL media files in parallel (32 threads)...", flush=True)

    def _read_one(rel: str) -> tuple[str, bytes]:
        disk_rel = "stages/" + rel[len("samples/"):] if rel.startswith("samples/") else rel
        return rel, (root / disk_rel).read_bytes()

    added = 0
    with tarfile.open(tmp_tar, "w") as tf:
        tf.add(rl_jsonl, arcname="packed/rl_pool_stage3.jsonl")
        with ThreadPoolExecutor(max_workers=32) as pool:
            for rel, data in pool.map(_read_one, file_list):
                ti = tarfile.TarInfo(name=rel)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
                added += 1

    size_mb = tmp_tar.stat().st_size / (1024 * 1024)
    shutil.copy2(tmp_tar, out_tar)
    tmp_tar.unlink(missing_ok=True)
    data_vol.commit()
    res = {
        "tar_path": str(out_tar),
        "files": added + 1,
        "size_mb": round(size_mb, 1),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    print("[tar-stage3-rl] DONE:", res, flush=True)
    return res


@app.local_entrypoint()
def pack_stage3_rl_media_tar() -> None:
    """Create a single fast-download .tar of Stage 3 RL media on Modal Volume."""
    import json

    print(json.dumps(build_stage3_rl_media_tar_remote.remote(), indent=2))


@app.local_entrypoint()
def generate_parallel(
    stages: str = "2a,2b",
    tier: str = "mvp",
    mode: str = "batch",
    data_root_subdir: str = "v21",
    model: str = "",
    thinking_level: str = "",
) -> None:
    """Spawn a single detached Modal CPU Phase B Gemini Batch orchestrator across stages."""
    fc = run_phase_b_stages.spawn(
        stages, tier, mode, data_root_subdir, model, thinking_level
    )
    print(
        f"[modal] Spawned Phase B Gemini Batch orchestrator for stages={stages} "
        f"(subdir={data_root_subdir or 'root'}) -> call_id={fc.object_id}"
    )
    print("[modal] Monitor live at https://modal.com/apps")


@app.local_entrypoint()
def prepare_parallel(
    stages: str = "1a,2a,2b",
    tier: str = "full",
    t2m_backend: str = "stable_audio_3_medium",
    refresh_t2m: bool = False,
    push_hf: bool = False,
    data_root_subdir: str = "",
) -> None:
    """Spawn multiple Phase A stages concurrently in the cloud and return immediately (safe to close laptop)."""
    stage_list = [s.strip() for s in stages.split(",") if s.strip()]
    calls = []
    for st in stage_list:
        fc = orchestrate_stage_remote.spawn(st, tier, t2m_backend, refresh_t2m, push_hf, data_root_subdir)
        calls.append((st, fc.object_id))
        print(f"[modal] Spawned cloud orchestrator for stage={st} (tier={tier}, subdir={data_root_subdir or 'root'}) -> call_id={fc.object_id}")
    print("[modal] All stages spawned in parallel! Monitor at https://modal.com/apps")


@app.local_entrypoint()
def prepare_stage(
    stage: str = "1a",
    tier: str = "smoke",
    t2m_backend: str = "stable_audio_3_medium",
    refresh_t2m: bool = False,
    push_hf: bool = False,
    data_root_subdir: str = "",
) -> None:
    """Local entrypoint dispatching Phase A sample preparation cleanly on Modal."""
    from tunevlm.data.common.config import load_base_config, resolve_stage_id

    sid = resolve_stage_id(stage)
    base_cfg = load_base_config()
    hf_cfg = base_cfg.get("huggingface", {})
    auto_tiers = hf_cfg.get("auto_push_on_tiers", ["full"])
    repo_id = str(hf_cfg.get("private_dataset_repo", "code2music-omni"))

    print(
        f"[modal] Starting Phase A sample preparation for {sid} "
        f"(tier={tier}, subdir={data_root_subdir or 'root'}, t2m_backend={t2m_backend})..."
    )
    if sid == "01_text_to_strudel":
        r1 = run_cpu_acquire.remote(sid, tier, data_root_subdir)
        print("[modal] Real audio acquired:", r1)
        if t2m_backend in {"stable_audio_3_medium", "stable_audio_3_small", "ace_step_1_5"}:
            r2 = run_gpu_l4_stage.remote(sid, "t2m_l4", tier, refresh_t2m, t2m_backend, data_root_subdir)
        else:
            r2 = run_gpu_a100_t2m.remote(sid, tier, t2m_backend, refresh_t2m)
        print("[modal] Open T2M supplement synthesized:", r2)
    elif sid == "03_image_to_strudel":
        r1 = run_cpu_acquire.remote(sid, tier, data_root_subdir)
        print("[modal] Candidate images acquired:", r1)
        r2 = run_gpu_l4_stage.remote(sid, "cluster", tier, False, t2m_backend, data_root_subdir)
        print("[modal] Images clustered:", r2)
        r3 = run_gpu_l4_stage.remote(sid, "caption", tier, False, t2m_backend, data_root_subdir)
        print("[modal] VLM music briefs generated:", r3)
        if t2m_backend in {"stable_audio_3_medium", "stable_audio_3_small", "ace_step_1_5"}:
            r4 = run_gpu_l4_stage.remote(sid, "synthesize_l4", tier, refresh_t2m, t2m_backend, data_root_subdir)
        else:
            r4 = run_gpu_a100_t2m.remote(sid, tier, t2m_backend, refresh_t2m)
        print("[modal] 20-40s image audio synthesized:", r4)
    elif sid == "04_video_to_strudel":
        r1 = run_gpu_l4_stage.remote(sid, "vidmuse", tier, refresh_t2m, t2m_backend, data_root_subdir)
        print("[modal] Stage 2B hybrid video clips prepared:", r1)
    elif sid == "06_rl_pool":
        r1 = run_cpu_acquire.remote(sid, tier, data_root_subdir)
        print("[modal] RL pool prepared:", r1)
    else:
        print(f"[modal] Stage {sid} runs directly from verified upstream manifests.")
        return

    if push_hf or tier in auto_tiers:
        print(f"[modal] Auto-pushing Phase A samples/{sid}/ to private HF repo '{repo_id}'...")
        hf_res = publish_stage_to_hf.remote(
            sid,
            "samples",
            repo_id,
            f"Phase A samples: {sid} ({tier})",
        )
        print("[modal] HF push complete:", hf_res)
