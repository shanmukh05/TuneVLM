"""Modal GPU Step-0 App: MuScriptor/muscriptor-large Audio -> Quantized MIDI transcription.

Runs on Modal L40S GPUs using the shared `tunelm-v2-hf-cache` and `tunelm-v2-data` volumes.
Supports both:
  1. Stage-level volume transcription:
     modal run src/tunevlm/modal_apps/muscriptor_jobs.py::transcribe_stage --stage 1a
  2. Local WAV batch transcription (for fast local smoke tests):
     modal run src/tunevlm/modal_apps/muscriptor_jobs.py::transcribe_local_dir --data-root datasets/v2_final_smoke_9
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import modal

APP_NAME = "tunevlm-muscriptor"
DATA_VOL_NAME = "tunelm-v2-data"
HF_VOL_NAME = "tunelm-v2-hf-cache"

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name(DATA_VOL_NAME, create_if_missing=True)
hf_vol = modal.Volume.from_name(HF_VOL_NAME, create_if_missing=True)

muscriptor_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libsndfile1")
    .pip_install(
        "torch==2.5.1",
        "torchaudio==2.5.1",
        "transformers>=4.50",
        "accelerate>=1.2",
        "huggingface-hub>=0.28",
        "pyarrow>=17,<21",
        "pandas>=2.2,<3",
        "pydantic>=2.7,<3",
        "numpy>=1.26,<3",
        "scipy>=1.13,<2",
        "librosa>=0.10,<1",
        "soundfile>=0.12.1",
        "git+https://github.com/muscriptor/muscriptor.git",
        "https://github.com/CPJKU/beat_this/archive/main.zip",
    )
    .env(
        {
            "HF_HUB_CACHE": "/hf-cache/hub",
            "TORCH_HOME": "/hf-cache/torch",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("tunevlm")
)


def _secrets() -> list[modal.Secret]:
    env_dict: dict[str, str] = {}
    env_file = Path(".env.local")
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env_dict[k.strip()] = v.strip().strip('"').strip("'")
    for key in ("HF_TOKEN",):
        if os.environ.get(key):
            env_dict[key] = os.environ[key]
    if env_dict.get("HF_TOKEN"):
        return [modal.Secret.from_dict({"HF_TOKEN": env_dict["HF_TOKEN"]})]
    return [modal.Secret.from_name("huggingface-secret")]


@app.function(
    image=muscriptor_image,
    gpu="L40S",
    timeout=3600,
    volumes={"/hf-cache": hf_vol},
    secrets=_secrets(),
)
def transcribe_wav_batch(wav_items: list[tuple[str, bytes]]) -> dict[str, bytes]:
    """Transcribe a batch of (sample_id, wav_bytes) on Modal L40S using MuScriptor/muscriptor-large."""
    import torch
    from muscriptor.transcription_model import TranscriptionModel
    from muscriptor.utils.midi import ExportOptions

    t0 = time.time()
    amt_model = TranscriptionModel.load_model(
        weights_path="large",
        device="cuda",
        dtype=torch.bfloat16,
    )
    print(f"[muscriptor-large] Loaded in {time.time() - t0:.1f}s ({len(wav_items)} tracks)", flush=True)

    export = ExportOptions(tempo_map=False, quantize=True)
    out: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, (sample_id, wav_bytes) in enumerate(wav_items, 1):
            wav_p = tmp_dir / f"{sample_id}.wav"
            wav_p.write_bytes(wav_bytes)
            ts = time.time()
            try:
                midi_bytes, _ = amt_model.transcribe_and_postprocess(
                    audio=wav_p,
                    detect_tempo="best-effort",
                    export=export,
                )
                out[sample_id] = midi_bytes
                print(
                    f"  [{idx}/{len(wav_items)}] {sample_id}: {time.time() - ts:.1f}s ({len(midi_bytes)}B)",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [{idx}/{len(wav_items)}] {sample_id}: FAILED ({exc})", flush=True)
    hf_vol.commit()
    return out


@app.function(
    image=muscriptor_image,
    gpu="L40S",
    timeout=28800,
    volumes={"/vol/tunelm-v2-data": data_vol, "/hf-cache": hf_vol},
    secrets=_secrets(),
)
def transcribe_stage_on_volume(
    stage_id: str,
    limit: int | None = None,
    overwrite: bool = False,
    push_hf: bool = True,
    hf_repo: str = "code2music-omni",
    data_root_subdir: str = "",
) -> dict:
    """Transcribe every WAV in `/vol/tunelm-v2-data[/<subdir>]/stages/<stage_id>/manifest.parquet` to `.mid` + aligned `.txt`, then optionally push to HF."""
    import pandas as pd
    import torch
    from muscriptor.transcription_model import TranscriptionModel
    from muscriptor.utils.midi import ExportOptions

    from tunevlm.data.common.midi_sheet import build_aligned_midi_sheet

    base_vol = Path("/vol/tunelm-v2-data")
    data_root = (base_vol / data_root_subdir) if data_root_subdir else base_vol
    sdir = data_root / "stages" / stage_id
    manifest_p = sdir / "manifest.parquet"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Manifest not found on Modal Volume: {manifest_p}")

    df = pd.read_parquet(manifest_p)
    midi_dir = sdir / "media" / "midi"
    midi_dir.mkdir(parents=True, exist_ok=True)

    rows = df.to_dict(orient="records")
    if limit is not None:
        rows = rows[:limit]

    pending_midi: list[tuple[str, Path, Path, Path]] = []
    pending_txt_only: list[tuple[str, Path, Path, Path]] = []
    skipped = 0
    for r in rows:
        sid = str(r["sample_id"])
        ap = r.get("audio_path")
        if not ap:
            continue
        wav_p = data_root / str(ap)
        if not wav_p.is_file():
            continue
        mid_p = midi_dir / f"{sid}.mid"
        txt_p = midi_dir / f"{sid}.txt"
        if mid_p.is_file() and not overwrite:
            if not txt_p.is_file() or overwrite:
                pending_txt_only.append((sid, wav_p, mid_p, txt_p))
            else:
                skipped += 1
        else:
            pending_midi.append((sid, wav_p, mid_p, txt_p))

    done_mid = 0
    done_txt = 0
    failed = 0

    if pending_midi:
        t0 = time.time()
        amt_model = TranscriptionModel.load_model(
            weights_path="large",
            device="cuda",
            dtype=torch.bfloat16,
        )
        print(
            f"[muscriptor-large] {stage_id}: loaded in {time.time() - t0:.1f}s | "
            f"pending_midi={len(pending_midi)} pending_txt={len(pending_txt_only)} skipped={skipped}",
            flush=True,
        )

        export = ExportOptions(tempo_map=False, quantize=True)
        for idx, (sid, wav_p, mid_p, txt_p) in enumerate(pending_midi, 1):
            ts = time.time()
            try:
                midi_bytes, _ = amt_model.transcribe_and_postprocess(
                    audio=wav_p,
                    detect_tempo="best-effort",
                    export=export,
                )
                mid_p.write_bytes(midi_bytes)
                done_mid += 1
                try:
                    sheet = build_aligned_midi_sheet(wav_p, mid_p).strip()
                    if sheet:
                        txt_p.write_text(sheet + "\n", encoding="utf-8")
                        done_txt += 1
                except Exception as sheet_exc:
                    print(f"  [{idx}/{len(pending_midi)}] {sid}: .txt sheet WARN ({sheet_exc})", flush=True)
                if done_mid % 25 == 0:
                    data_vol.commit()
                    print(
                        f"  [checkpoint] {stage_id}: {done_mid}/{len(pending_midi)} mid+txt "
                        f"(last {sid}: {time.time() - ts:.1f}s)",
                        flush=True,
                    )
            except Exception as exc:
                failed += 1
                print(f"  [{idx}/{len(pending_midi)}] {sid}: FAILED ({exc})", flush=True)

    # Backfill `.txt` sheets for any tracks that already had `.mid`
    for idx, (sid, wav_p, mid_p, txt_p) in enumerate(pending_txt_only, 1):
        try:
            sheet = build_aligned_midi_sheet(wav_p, mid_p).strip()
            if sheet:
                txt_p.write_text(sheet + "\n", encoding="utf-8")
                done_txt += 1
            if done_txt % 50 == 0:
                data_vol.commit()
        except Exception as exc:
            print(f"  [txt-backfill {idx}/{len(pending_txt_only)}] {sid}: FAILED ({exc})", flush=True)

    # Record relative midi_path + midi_sheet_path into manifest.parquet
    midi_paths: list[str | None] = []
    sheet_paths: list[str | None] = []
    for r in df.to_dict(orient="records"):
        sid = str(r["sample_id"])
        rel_mid = f"stages/{stage_id}/media/midi/{sid}.mid"
        rel_txt = f"stages/{stage_id}/media/midi/{sid}.txt"
        midi_paths.append(rel_mid if (data_root / rel_mid).is_file() else r.get("midi_path"))
        sheet_paths.append(rel_txt if (data_root / rel_txt).is_file() else r.get("midi_sheet_path"))
    df["midi_path"] = midi_paths
    df["midi_sheet_path"] = sheet_paths
    df.to_parquet(manifest_p, index=False)
    data_vol.commit()
    hf_vol.commit()

    hf_uploaded = 0
    hf_repo_resolved = None
    if push_hf and (os.environ.get("HF_TOKEN") or "").strip():
        from huggingface_hub import CommitOperationAdd, HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        if "/" in hf_repo:
            hf_repo_resolved = hf_repo
        else:
            hf_repo_resolved = f"{api.whoami()['name']}/{hf_repo}"
        api.create_repo(repo_id=hf_repo_resolved, repo_type="dataset", private=True, exist_ok=True)
        existing = set(api.list_repo_files(repo_id=hf_repo_resolved, repo_type="dataset"))

        to_upload: list[tuple[Path, str]] = []
        for fpath in sorted(midi_dir.iterdir()):
            if not fpath.is_file() or fpath.suffix.lower() not in {".mid", ".txt"}:
                continue
            repo_rel = f"samples/{stage_id}/media/midi/{fpath.name}"
            if repo_rel not in existing or overwrite:
                to_upload.append((fpath, repo_rel))

        chunk_size = 1000
        total_chunks = max(1, (len(to_upload) + chunk_size - 1) // chunk_size)
        print(
            f"[hf-push] {stage_id}: uploading {len(to_upload)} MIDI (.mid + .txt) files to {hf_repo_resolved} "
            f"in {total_chunks} chunk(s)...",
            flush=True,
        )
        for ci in range(0, len(to_upload), chunk_size):
            batch = to_upload[ci : ci + chunk_size]
            part = (ci // chunk_size) + 1
            ops = [
                CommitOperationAdd(path_in_repo=repo_rel, path_or_fileobj=str(fpath))
                for fpath, repo_rel in batch
            ]
            api.create_commit(
                repo_id=hf_repo_resolved,
                repo_type="dataset",
                operations=ops,
                commit_message=f"Phase B Step-0 MIDI (.mid + .txt): {stage_id} (part {part}/{total_chunks}, {len(batch)} files)",
            )
            hf_uploaded += len(batch)
            print(f"[hf-push] {stage_id}: committed part {part}/{total_chunks} ({len(batch)} files)", flush=True)

        # Push updated manifest.parquet with midi_path + midi_sheet_path columns
        api.upload_file(
            path_or_fileobj=str(manifest_p),
            path_in_repo=f"samples/{stage_id}/manifest.parquet",
            repo_id=hf_repo_resolved,
            repo_type="dataset",
            commit_message=f"Phase B Step-0 MIDI manifest update: {stage_id}",
        )
        print(f"[hf-push] {stage_id}: updated samples/{stage_id}/manifest.parquet on {hf_repo_resolved}", flush=True)

    return {
        "stage_id": stage_id,
        "transcribed_mid": done_mid,
        "built_txt": done_txt,
        "skipped": skipped,
        "failed": failed,
        "hf_repo": hf_repo_resolved,
        "hf_uploaded_files": hf_uploaded,
    }


STAGE_ALIASES = {
    "1a": "01_text_to_strudel",
    "text": "01_text_to_strudel",
    "2a": "03_image_to_strudel",
    "image": "03_image_to_strudel",
    "2b": "04_video_to_strudel",
    "video": "04_video_to_strudel",
}


@app.local_entrypoint()
def transcribe_stage(
    stage: str = "1a",
    limit: int = 0,
    overwrite: bool = False,
    no_push_hf: bool = False,
    data_root_subdir: str = "",
):
    sid = STAGE_ALIASES.get(stage.strip().lower(), stage.strip())
    res = transcribe_stage_on_volume.remote(
        sid,
        limit=(limit or None),
        overwrite=overwrite,
        push_hf=not no_push_hf,
        data_root_subdir=data_root_subdir,
    )
    print(res)


@app.local_entrypoint()
def launch_all_stages(
    stages: str = "01_text_to_strudel,03_image_to_strudel,04_video_to_strudel",
    overwrite: bool = False,
    no_push_hf: bool = False,
    data_root_subdir: str = "",
):
    """Spawn parallel detached Modal L40S MIDI + .txt + HF-upload jobs for all requested stages."""
    stage_list = [STAGE_ALIASES.get(s.strip().lower(), s.strip()) for s in stages.split(",") if s.strip()]
    calls = []
    for sid in stage_list:
        fc = transcribe_stage_on_volume.spawn(
            sid,
            limit=None,
            overwrite=overwrite,
            push_hf=not no_push_hf,
            data_root_subdir=data_root_subdir,
        )
        calls.append((sid, fc.object_id))
        print(f"Spawned {sid} (subdir={data_root_subdir or 'root'}): call_id={fc.object_id}", flush=True)
    print(f"All {len(calls)} detached Modal L40S MIDI jobs submitted cleanly.")


@app.local_entrypoint()
def transcribe_local_dir(data_root: str = "datasets/v2_final_smoke_9", stages: str = "01_text_to_strudel,03_image_to_strudel,04_video_to_strudel", overwrite: bool = False):
    """Send WAVs from a local data_root to Modal L40S MuScriptor-large and write `.mid` files locally."""
    import pandas as pd

    root = Path(data_root)
    stage_list = [STAGE_ALIASES.get(s.strip().lower(), s.strip()) for s in stages.split(",") if s.strip()]
    wav_items: list[tuple[str, bytes]] = []
    target_paths: dict[str, tuple[str, Path]] = {}

    for sid in stage_list:
        manifest_p = root / "stages" / sid / "manifest.parquet"
        if not manifest_p.is_file():
            continue
        df = pd.read_parquet(manifest_p)
        midi_dir = root / "stages" / sid / "media" / "midi"
        midi_dir.mkdir(parents=True, exist_ok=True)
        for r in df.to_dict(orient="records"):
            sample_id = str(r["sample_id"])
            ap = r.get("audio_path")
            if not ap:
                continue
            wav_p = root / str(ap)
            mid_p = midi_dir / f"{sample_id}.mid"
            if mid_p.is_file() and not overwrite:
                continue
            if wav_p.is_file():
                wav_items.append((sample_id, wav_p.read_bytes()))
                target_paths[sample_id] = (sid, mid_p)

    if not wav_items:
        print("All samples already have .mid files.")
        return

    print(f"Sending {len(wav_items)} WAVs to Modal L40S (MuScriptor-large)...")
    res = transcribe_wav_batch.remote(wav_items)
    for sample_id, mid_bytes in res.items():
        _, mid_p = target_paths[sample_id]
        mid_p.write_bytes(mid_bytes)

    # Update local manifests with relative midi_path
    for sid in stage_list:
        manifest_p = root / "stages" / sid / "manifest.parquet"
        if not manifest_p.is_file():
            continue
        df = pd.read_parquet(manifest_p)
        midi_paths = []
        for r in df.to_dict(orient="records"):
            sample_id = str(r["sample_id"])
            rel = f"stages/{sid}/media/midi/{sample_id}.mid"
            midi_paths.append(rel if (root / rel).is_file() else r.get("midi_path"))
        df["midi_path"] = midi_paths
        df.to_parquet(manifest_p, index=False)

    print(f"Saved {len(res)}/{len(wav_items)} MIDI files into {root}.")
