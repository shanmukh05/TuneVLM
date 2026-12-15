"""Unified CLI for TuneLM V2 (Phase A sample preparation, Phase B Gemini mini-batch, Viewer, Costs, HF Publish)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from tunelm.data.common.config import (
    data_root_path,
    load_base_config,
    load_stage_config,
    resolve_stage_id,
)
from tunelm.data.common.cost_tracker import summarize_cost_ledger

console = Console()


def _load_dotenv(env_file: Path = Path(".env.local")) -> None:
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _cmd_prepare(args: argparse.Namespace) -> None:
    _load_dotenv()
    sid = resolve_stage_id(args.stage)
    cfg = load_stage_config(sid, tier=args.tier, data_root=args.data_root)
    console.print(
        f"[bold cyan]Phase A Sample Prep[/bold cyan] · stage=[bold]{sid}[/bold] · tier=[bold]{cfg['tier']}[/bold]"
    )

    if args.modal:
        import subprocess

        cmd = [
            "modal",
            "run",
            "src/tunelm/modal_apps/data_jobs.py::prepare_stage",
            "--stage",
            sid,
            "--tier",
            cfg["tier"],
            "--t2m-backend",
            args.t2m_backend,
        ]
        if args.refresh_t2m:
            cmd.append("--refresh-t2m")
        if args.push_hf:
            cmd.append("--push-hf")
        console.print(f"[dim]Running: {' '.join(cmd)}[/dim]")
        raise SystemExit(subprocess.call(cmd))

    res: dict[str, Any]
    if sid == "01_text_to_strudel":
        from tunelm.data.text_to_strudel.pipeline import run_phase_a_real_audio

        res = run_phase_a_real_audio(cfg)
        if args.include_t2m:
            from tunelm.data.text_to_strudel.synthesize_t2m import synthesize_text_t2m_supplement

            cfg["sample_prep"]["open_t2m"]["backend"] = args.t2m_backend
            res["t2m"] = synthesize_text_t2m_supplement(cfg, refresh_t2m=args.refresh_t2m)
    elif sid == "02_strudel_edits":
        from tunelm.data.strudel_edits.pipeline import prepare_stage_1b_edits

        res = prepare_stage_1b_edits(cfg)
    elif sid == "03_image_to_strudel":
        from tunelm.data.image_to_strudel.acquire_images import acquire_candidate_images

        res = acquire_candidate_images(cfg)
        if args.run_gpu_steps:
            from tunelm.data.image_to_strudel.caption_vlm import caption_selected_images
            from tunelm.data.image_to_strudel.cluster import cluster_and_select_images
            from tunelm.data.image_to_strudel.synthesize_t2m import synthesize_image_music

            cfg["sample_prep"]["t2m_synthesis"]["backend"] = args.t2m_backend
            res["cluster"] = cluster_and_select_images(cfg)
            res["caption"] = caption_selected_images(cfg)
            res["synth"] = synthesize_image_music(cfg, refresh_t2m=args.refresh_t2m)
    elif sid == "04_video_to_strudel":
        from tunelm.data.video_to_strudel.pipeline import run_phase_a_vidmuse

        res = run_phase_a_vidmuse(cfg, cookies_path=args.cookies)
    elif sid == "06_rl_pool":
        from tunelm.data.rl_pool.pipeline import run_phase_a_rl_pool

        res = run_phase_a_rl_pool(cfg)
    else:
        raise ValueError(f"Unsupported prepare stage: {sid}")

    hf_cfg = cfg.get("huggingface", {})
    auto_tiers = hf_cfg.get("auto_push_on_tiers", ["full"])
    if args.push_hf or cfg["tier"] in auto_tiers:
        repo_id = hf_cfg.get("private_dataset_repo", "code2music-omni")
        from tunelm.data.pack.publish_hf import publish_stage_samples

        res["hf_push"] = publish_stage_samples(
            data_root=data_root_path(cfg),
            stage_id=sid,
            repo_id=repo_id,
            commit_message=f"Phase A samples: {sid} ({cfg['tier']})",
        )

    console.print_json(json.dumps(res, indent=2))


def _cmd_midi(args: argparse.Namespace) -> None:
    _load_dotenv()
    import subprocess

    sid = resolve_stage_id(args.stage)
    if args.local_dir:
        cmd = [
            "modal",
            "run",
            "src/tunelm/modal_apps/muscriptor_jobs.py::transcribe_local_dir",
            "--data-root",
            str(args.local_dir),
            "--stages",
            sid,
        ]
    else:
        cmd = [
            "modal",
            "run",
            "src/tunelm/modal_apps/muscriptor_jobs.py::transcribe_stage",
            "--stage",
            sid,
        ]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
    if args.overwrite:
        cmd.append("--overwrite")
    console.print(f"[bold cyan]Step-0 MuScriptor-large MIDI[/bold cyan] · [dim]{' '.join(cmd)}[/dim]")
    raise SystemExit(subprocess.call(cmd))


def _cmd_generate(args: argparse.Namespace) -> None:
    _load_dotenv()
    sid = resolve_stage_id(args.stage)
    cfg = load_stage_config(
        sid,
        tier=args.tier,
        data_root=args.data_root,
        model_override=args.model,
        execution_mode=args.mode,
    )
    if args.thinking_level:
        cfg["teacher"]["thinking_level"] = args.thinking_level
        cfg.setdefault("teacher_gen", {})["thinking_level"] = args.thinking_level
    from tunelm.data.common.runner import dry_run_stage_budget, run_phase_b_generation

    if args.dry_run:
        est = dry_run_stage_budget(cfg)
        console.print(f"[bold yellow]DRY RUN Budget Projection[/bold yellow] ({sid})")
        console.print_json(json.dumps(est, indent=2))
        return

    res = run_phase_b_generation(
        cfg,
        poll_only=args.poll_only,
        wait_for_batches=args.wait,
        limit=args.limit,
        only_round=args.only_round,
        enable_neural_scorers=args.neural_scorers,
    )
    console.print_json(json.dumps(res, indent=2))


def _cmd_pack(args: argparse.Namespace) -> None:
    cfg = load_stage_config("07_pack_splits", tier=args.tier, data_root=args.data_root)
    from tunelm.data.pack.pack_student import pack_student_dataset

    summary = pack_student_dataset(cfg)
    console.print("[bold green]Packed audio-stripped Gemma 4 12B splits[/bold green]")
    console.print_json(json.dumps(summary, indent=2))


def _cmd_publish(args: argparse.Namespace) -> None:
    _load_dotenv()
    cfg = load_base_config()
    root = args.data_root or data_root_path(cfg)
    repo_id = args.repo_id or cfg.get("huggingface", {}).get("private_dataset_repo", "code2music-omni")
    phase = args.phase or ("samples" if args.stage else "packed")

    if args.modal:
        import subprocess

        if phase in {"samples", "strudel"}:
            if not args.stage:
                raise ValueError("--stage is required when publishing samples or strudel on Modal")
            sid = resolve_stage_id(args.stage)
            cmd = [
                "modal",
                "run",
                "src/tunelm/modal_apps/data_jobs.py::publish_stage_to_hf",
                "--stage-id",
                sid,
                "--phase",
                phase,
                "--repo-id",
                repo_id,
                "--commit-message",
                args.message,
            ]
        else:
            cmd = [
                "modal",
                "run",
                "src/tunelm/modal_apps/data_jobs.py::publish_packed_to_hf",
                "--repo-id",
                repo_id,
                "--commit-message",
                args.message,
            ]
        console.print(f"[dim]Running: {' '.join(cmd)}[/dim]")
        raise SystemExit(subprocess.call(cmd))

    from tunelm.data.pack.publish_hf import (
        publish_stage_samples,
        publish_stage_strudel,
        publish_to_huggingface,
    )

    if phase == "samples":
        if not args.stage:
            raise ValueError("--stage is required for --phase samples")
        res = publish_stage_samples(
            data_root=Path(root),
            stage_id=resolve_stage_id(args.stage),
            repo_id=repo_id,
            commit_message=args.message,
            private=not args.public,
        )
    elif phase == "strudel":
        if not args.stage:
            raise ValueError("--stage is required for --phase strudel")
        res = publish_stage_strudel(
            data_root=Path(root),
            stage_id=resolve_stage_id(args.stage),
            repo_id=repo_id,
            commit_message=args.message,
            private=not args.public,
        )
    else:
        res = publish_to_huggingface(
            data_root=Path(root),
            repo_id=repo_id,
            commit_message=args.message,
            private=not args.public,
        )
    console.print_json(json.dumps(res, indent=2))


def _cmd_costs(args: argparse.Namespace) -> None:
    cfg = load_base_config()
    root = Path(args.data_root) if args.data_root else data_root_path(cfg)
    if args.dry_run_all:
        from tunelm.data.common.runner import dry_run_stage_budget

        table = Table(
            title=f"Projected Gemini 4 Spend (tier={args.tier}, model={args.model or cfg['teacher']['model']})"
        )
        table.add_column("Stage")
        table.add_column("Samples", justify="right")
        table.add_column("Mode")
        table.add_column("Round 0 ($)", justify="right")
        table.add_column("Refine ($)", justify="right")
        table.add_column("Total ($)", justify="right", style="bold green")
        grand = 0.0
        for sid in (
            "01_text_to_strudel",
            "02_strudel_edits",
            "03_image_to_strudel",
            "04_video_to_strudel",
        ):
            scfg = load_stage_config(
                sid,
                tier=args.tier,
                data_root=args.data_root,
                model_override=args.model,
                execution_mode=args.mode,
            )
            est = dry_run_stage_budget(scfg)
            grand += est["projected_total_usd"]
            table.add_row(
                sid,
                str(est["num_samples"]),
                est["execution_mode"],
                f"${est['round0_total_usd']:.2f}",
                f"${est['expected_refinement_total_usd']:.2f}",
                f"${est['projected_total_usd']:.2f}",
            )
        table.add_row("[bold]TOTAL[/bold]", "", "", "", "", f"[bold]${grand:.2f}[/bold]")
        console.print(table)
        return

    summary = summarize_cost_ledger(root / "cost_ledger.jsonl")
    console.print_json(json.dumps(summary, indent=2))


def _cmd_viewer(args: argparse.Namespace) -> None:
    _load_dotenv()
    cfg = load_base_config()
    hf_repo = args.hf_repo
    if hf_repo and args.data_root is None:
        safe_slug = hf_repo.replace("/", "__")
        root = Path(".cache") / "viewer-hf-meta" / safe_slug
    else:
        root = Path(args.data_root) if args.data_root else data_root_path(cfg)
    from tunelm.viewer.server import launch_viewer

    src_label = f"hf://{hf_repo} (direct stream)" if hf_repo else f"data_root={root}"
    console.print(
        f"[bold emerald]TuneLM V2 Dataset QA Studio[/bold emerald] -> http://{args.host}:{args.port} "
        f"({src_label})"
    )
    launch_viewer(
        root,
        host=args.host,
        port=args.port,
        modal_volume_name=args.modal_volume,
        hf_repo_id=hf_repo,
    )


def _cmd_verify_strudel(args: argparse.Namespace) -> None:
    code = Path(args.file).read_text(encoding="utf-8")
    from tunelm.strudel.renderer import render_strudel_wav

    res = render_strudel_wav(
        code,
        Path(args.out),
        Path(".cache/strudel-assets"),
        seconds=args.seconds,
    )
    console.print_json(json.dumps(res.to_dict(), indent=2))
    if not res.valid:
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tunelm", description="TuneLM V2 Multimodal Dataset & Strudel CLI"
    )
    sub = p.add_subparsers(dest="group", required=True)

    # `tunelm data ...`
    dp = sub.add_parser(
        "data",
        help="Dataset preparation (Phase A), Gemini generation (Phase B), Viewer, Costs & HF Publish",
    )
    dsub = dp.add_subparsers(dest="cmd", required=True)

    # prepare (Phase A)
    pp = dsub.add_parser(
        "prepare", help="Phase A: Acquire/clean/slice/synthesize raw samples ($0 Gemini spend)"
    )
    pp.add_argument("--stage", required=True, help="Stage ID or alias (1a, 1b, 2a, 2b, 3a)")
    pp.add_argument("--tier", choices=["smoke", "mvp", "full"], default="mvp")
    pp.add_argument("--data-root", type=Path, default=None)
    pp.add_argument(
        "--modal", action="store_true", help="Dispatch Phase A cleanly on Modal CPU/GPU containers"
    )
    pp.add_argument(
        "--t2m-backend",
        choices=["stable_audio_3_medium", "stable_audio_3_small", "ace_step_1_5", "minimax_music3"],
        default="stable_audio_3_medium",
    )
    pp.add_argument(
        "--include-t2m",
        action="store_true",
        help="Also run Open T2M synthesis locally (requires GPU)",
    )
    pp.add_argument(
        "--refresh-t2m",
        action="store_true",
        help="Replace existing Open T2M samples with newly synthesized ones",
    )
    pp.add_argument(
        "--push-hf",
        action="store_true",
        help="Push Phase A samples/<stage>/ to HF repo after completion (always automatic on tier=full)",
    )
    pp.add_argument(
        "--run-gpu-steps",
        action="store_true",
        help="Run GPU clustering/VLM/T2M locally (requires GPU)",
    )
    pp.add_argument(
        "--cookies", type=Path, default=None, help="Optional yt-dlp cookies.txt for VidMuse V2M-20k"
    )
    pp.set_defaults(func=_cmd_prepare)

    # midi (Phase B Step 0: MuScriptor-large on Modal GPU)
    mp = dsub.add_parser(
        "midi",
        help="Phase B Step 0: Transcribe stage WAVs to MIDI on Modal L40S (MuScriptor-large)",
    )
    mp.add_argument("--stage", required=True, help="Stage ID or alias (1a, 2a, 2b)")
    mp.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Transcribe local data_root WAVs via Modal L40S instead of Modal Volume",
    )
    mp.add_argument("--limit", type=int, default=None, help="Optional cap on tracks to transcribe")
    mp.add_argument("--overwrite", action="store_true", help="Re-transcribe existing .mid files")
    mp.set_defaults(func=_cmd_midi)

    # generate (Phase B)
    gp = dsub.add_parser(
        "generate",
        help="Phase B: Run/resume Gemini 4 Mini-Batch Strudel generation & audio refinement",
    )
    gp.add_argument("--stage", required=True, help="Stage ID or alias (1a, 1b, 2a, 2b)")
    gp.add_argument("--tier", choices=["smoke", "mvp", "full"], default="mvp")
    gp.add_argument("--data-root", type=Path, default=None)
    gp.add_argument(
        "--model",
        choices=["gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon", "gemini-3.8-flash"],
        default=None,
    )
    gp.add_argument(
        "--thinking-level",
        choices=["minimal", "low", "medium", "high"],
        default=None,
        help="Override Round-0 thinking level (default from base.yaml)",
    )
    gp.add_argument("--mode", choices=["batch", "realtime"], default=None)
    gp.add_argument("--limit", type=int, default=None, help="Cap samples queued in this invocation")
    gp.add_argument(
        "--only-round",
        type=int,
        default=None,
        help="Run only one pass: 0 (initial Batch across all samples) or 1+ (targeted edit/repair pass)",
    )
    gp.add_argument(
        "--dry-run", action="store_true", help="Print projected USD spend without making API calls"
    )
    gp.add_argument(
        "--poll-only",
        action="store_true",
        help="Only poll & checkpoint already-submitted mini-batches",
    )
    gp.add_argument(
        "--wait", action="store_true", help="Block until at least one submitted mini-batch finishes"
    )
    gp.add_argument(
        "--neural-scorers", action="store_true", help="Enable CLAP + MERT + Audiobox GPU scoring"
    )
    gp.set_defaults(func=_cmd_generate)

    # pack
    pk = dsub.add_parser(
        "pack",
        help="Strip reference audio, apply QA reviews, verify split isolation, write Gemma 4 JSONLs",
    )
    pk.add_argument("--tier", choices=["smoke", "mvp", "full"], default="mvp")
    pk.add_argument("--data-root", type=Path, default=None)
    pk.set_defaults(func=_cmd_pack)

    # publish
    pb = dsub.add_parser(
        "publish",
        help="Push decoupled samples/<stage>/, strudel/<stage>/, or packed/ to Private HF repo (default: code2music-omni)",
    )
    pb.add_argument(
        "--repo-id", default="", help="Private HF Dataset repo ID (default from base.yaml: code2music-omni)"
    )
    pb.add_argument("--stage", default=None, help="Stage ID/alias (1a, 2a, 2b...) for decoupled stage push")
    pb.add_argument(
        "--phase",
        choices=["samples", "strudel", "packed"],
        default=None,
        help="What to push (defaults to 'samples' when --stage is set, else 'packed')",
    )
    pb.add_argument("--modal", action="store_true", help="Push directly from Modal Volume")
    pb.add_argument("--data-root", type=Path, default=None)
    pb.add_argument("--message", default="Update TuneLM V2 multimodal dataset")
    pb.add_argument("--public", action="store_true")
    pb.set_defaults(func=_cmd_publish)

    # costs
    cp = dsub.add_parser(
        "costs", help="Inspect actual cost_ledger.jsonl or project dry-run budget across stages"
    )
    cp.add_argument("--data-root", type=Path, default=None)
    cp.add_argument(
        "--dry-run-all",
        action="store_true",
        help="Project Gemini spend across all stages without API calls",
    )
    cp.add_argument("--tier", choices=["smoke", "mvp", "full"], default="mvp")
    cp.add_argument(
        "--model", choices=["gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon"], default=None
    )
    cp.add_argument("--mode", choices=["batch", "realtime"], default="batch")
    cp.set_defaults(func=_cmd_costs)

    # viewer
    vp = dsub.add_parser("viewer", help="Launch the Advanced Multimodal Dataset Viewer & QA Studio")
    vp.add_argument("--data-root", type=Path, default=None)
    vp.add_argument("--host", default="127.0.0.1")
    vp.add_argument("--port", type=int, default=8420)
    vp.add_argument(
        "--modal-volume",
        default=None,
        help="Optional Modal Volume name (e.g. tunelm-v2-data) for lazy media streaming",
    )
    vp.add_argument(
        "--hf-repo",
        default=None,
        help="Stream media directly from Private HF Dataset repo (e.g. code2music-omni) with zero bulk download",
    )
    vp.set_defaults(func=_cmd_viewer)

    # strudel verify/render helper
    sp = sub.add_parser(
        "render", help="Verify and render one Strudel JS file to WAV via pure-Node Superdough"
    )
    sp.add_argument("file", help="Path to .js Strudel file")
    sp.add_argument("--out", default="/tmp/tunelm_smoke.wav")
    sp.add_argument("--seconds", type=float, default=24.0)
    sp.set_defaults(func=_cmd_verify_strudel)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
