"""Unified CLI for TuneVLM (Phase A sample preparation, Phase B Gemini mini-batch, Viewer, Costs, HF Publish)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from tunevlm.data.common.config import (
    data_root_path,
    load_base_config,
    load_stage_config,
    resolve_stage_id,
)
from tunevlm.data.common.cost_tracker import summarize_cost_ledger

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
            "src/tunevlm/modal_apps/data_jobs.py::prepare_stage",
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
        from tunevlm.data.text_to_strudel.pipeline import run_phase_a_real_audio

        res = run_phase_a_real_audio(cfg)
        if args.include_t2m:
            from tunevlm.data.text_to_strudel.synthesize_t2m import synthesize_text_t2m_supplement

            cfg["sample_prep"]["open_t2m"]["backend"] = args.t2m_backend
            res["t2m"] = synthesize_text_t2m_supplement(cfg, refresh_t2m=args.refresh_t2m)
    elif sid == "02_strudel_edits":
        from tunevlm.data.strudel_edits.pipeline import prepare_stage_1b_edits

        res = prepare_stage_1b_edits(cfg)
    elif sid == "03_image_to_strudel":
        from tunevlm.data.image_to_strudel.acquire_images import acquire_candidate_images

        res = acquire_candidate_images(cfg)
        if args.run_gpu_steps:
            from tunevlm.data.image_to_strudel.caption_vlm import caption_selected_images
            from tunevlm.data.image_to_strudel.cluster import cluster_and_select_images
            from tunevlm.data.image_to_strudel.synthesize_t2m import synthesize_image_music

            cfg["sample_prep"]["t2m_synthesis"]["backend"] = args.t2m_backend
            res["cluster"] = cluster_and_select_images(cfg)
            res["caption"] = caption_selected_images(cfg)
            res["synth"] = synthesize_image_music(cfg, refresh_t2m=args.refresh_t2m)
    elif sid == "04_video_to_strudel":
        from tunevlm.data.video_to_strudel.pipeline import run_phase_a_vidmuse

        res = run_phase_a_vidmuse(cfg, cookies_path=args.cookies)
    elif sid == "06_rl_pool":
        from tunevlm.data.rl_pool.pipeline import run_phase_a_rl_pool

        res = run_phase_a_rl_pool(cfg)
    else:
        raise ValueError(f"Unsupported prepare stage: {sid}")

    hf_cfg = cfg.get("huggingface", {})
    auto_tiers = hf_cfg.get("auto_push_on_tiers", ["full"])
    if args.push_hf or cfg["tier"] in auto_tiers:
        repo_id = hf_cfg.get("private_dataset_repo", "code2music-omni")
        from tunevlm.data.pack.publish_hf import publish_stage_samples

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
            "src/tunevlm/modal_apps/muscriptor_jobs.py::transcribe_local_dir",
            "--data-root",
            str(args.local_dir),
            "--stages",
            sid,
        ]
    else:
        cmd = [
            "modal",
            "run",
            "src/tunevlm/modal_apps/muscriptor_jobs.py::transcribe_stage",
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
    if args.enrich_model:
        cfg["teacher"]["enrich_model"] = args.enrich_model
        cfg.setdefault("teacher_gen", {})["enrich_model"] = args.enrich_model
    if args.workers:
        cfg["teacher"]["agy_max_workers"] = args.workers
        cfg["teacher"]["realtime_max_workers"] = args.workers
    from tunevlm.data.common.runner import dry_run_stage_budget, run_phase_b_generation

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
    from tunevlm.data.pack.pack_student import pack_student_dataset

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
                "src/tunevlm/modal_apps/data_jobs.py::publish_stage_to_hf",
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
                "src/tunevlm/modal_apps/data_jobs.py::publish_packed_to_hf",
                "--repo-id",
                repo_id,
                "--commit-message",
                args.message,
            ]
        console.print(f"[dim]Running: {' '.join(cmd)}[/dim]")
        raise SystemExit(subprocess.call(cmd))

    from tunevlm.data.pack.publish_hf import (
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
        from tunevlm.data.common.runner import dry_run_stage_budget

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
    from tunevlm.viewer.server import launch_viewer

    src_label = f"hf://{hf_repo} (direct stream)" if hf_repo else f"data_root={root}"
    console.print(
        f"[bold emerald]TuneVLM Dataset QA Studio[/bold emerald] -> http://{args.host}:{args.port} "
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
    from tunevlm.strudel.renderer import render_strudel_wav

    res = render_strudel_wav(
        code,
        Path(args.out),
        Path(".cache/strudel-assets"),
        seconds=args.seconds,
    )
    console.print_json(json.dumps(res.to_dict(), indent=2))
    if not res.valid:
        raise SystemExit(1)


def _cmd_train_sft(args: argparse.Namespace) -> None:
    _load_dotenv()
    if args.modal and not args.dry_run:
        import subprocess

        cmd = ["modal", "run"]
        if getattr(args, "detach", False):
            cmd.append("--detach")
        cmd.extend(["src/tunevlm/modal_apps/train_jobs.py::train_sft", "--stage", args.stage])
        if getattr(args, "detach", False):
            cmd.append("--spawn")
        if args.smoke_steps:
            cmd.extend(["--smoke-steps", str(args.smoke_steps)])
        if args.limit:
            cmd.extend(["--limit", str(args.limit)])
        if args.resume_adapter:
            cmd.extend(["--resume-adapter", args.resume_adapter])
        if args.model:
            cmd.extend(["--base-model-id", args.model])
        if args.push_to_hub:
            cmd.extend(["--push-to-hub-repo", args.push_to_hub])
        if args.no_push_to_hub:
            cmd.append("--no-push-to-hub")
        console.print(f"[dim]Running: {' '.join(cmd)}[/dim]")
        raise SystemExit(subprocess.call(cmd))

    from tunevlm.train.config import load_train_config
    from tunevlm.train.sft import run_sft_stage

    cfg = load_train_config(args.stage, data_root=args.data_root, base_model_id=args.model)
    res = run_sft_stage(
        cfg,
        smoke_steps=args.smoke_steps,
        limit=args.limit,
        resume_adapter_override=args.resume_adapter,
        dry_run=args.dry_run,
        push_to_hub_repo=args.push_to_hub,
        no_push_to_hub=args.no_push_to_hub,
    )
    console.print_json(json.dumps(res, indent=2))


def _cmd_train_merge(args: argparse.Namespace) -> None:
    _load_dotenv()
    if args.modal:
        import subprocess

        cmd = [
            "modal",
            "run",
            "src/tunevlm/modal_apps/train_jobs.py::merge_adapter",
            "--adapter-subdir",
            args.adapter,
            "--merged-output-subdir",
            args.out,
            "--base-model-id",
            args.model,
        ]
        console.print(f"[dim]Running: {' '.join(cmd)}[/dim]")
        raise SystemExit(subprocess.call(cmd))

    from tunevlm.train.sft import merge_lora_adapter

    out = merge_lora_adapter(
        base_model_id=args.model,
        adapter_dir=Path(args.adapter),
        merged_output_dir=Path(args.out),
    )
    console.print_json(json.dumps({"merged_model_dir": str(out)}, indent=2))


def _cmd_train_grpo(args: argparse.Namespace) -> None:
    _load_dotenv()
    if args.modal and not args.dry_run:
        import subprocess

        cmd = ["modal", "run"]
        if getattr(args, "detach", False):
            cmd.append("--detach")
        cmd.append("src/tunevlm/modal_apps/train_jobs.py::train_grpo")
        if getattr(args, "detach", False):
            cmd.append("--spawn")
        if args.smoke_steps:
            cmd.extend(["--smoke-steps", str(args.smoke_steps)])
        if args.limit:
            cmd.extend(["--limit", str(args.limit)])
        if args.merged_sft_model:
            cmd.extend(["--merged-sft-model", args.merged_sft_model])
        if args.push_to_hub:
            cmd.extend(["--push-to-hub-repo", args.push_to_hub])
        if args.no_push_to_hub:
            cmd.append("--no-push-to-hub")
        console.print(f"[dim]Running: {' '.join(cmd)}[/dim]")
        raise SystemExit(subprocess.call(cmd))

    from tunevlm.train.config import load_train_config
    from tunevlm.train.grpo import run_grpo_stage

    cfg = load_train_config("grpo_stage3", data_root=args.data_root)
    res = run_grpo_stage(
        cfg,
        smoke_steps=args.smoke_steps,
        limit=args.limit,
        merged_sft_model_override=args.merged_sft_model,
        dry_run=args.dry_run,
        push_to_hub_repo=args.push_to_hub,
        no_push_to_hub=args.no_push_to_hub,
    )
    console.print_json(json.dumps(res, indent=2))


def _cmd_eval_frozen(args: argparse.Namespace) -> None:
    _load_dotenv()
    if args.modal and not args.dry_run:
        import subprocess

        cmd = [
            "modal",
            "run",
            "src/tunevlm/modal_apps/train_jobs.py::eval_frozen",
            "--run-name",
            args.run_name,
            "--modalities",
            args.modalities,
        ]
        if args.provider:
            cmd.extend(["--provider", args.provider])
        else:
            cmd.extend(["--engine", args.engine])
        if args.model:
            cmd.extend(["--model-path", args.model])
        if args.adapter:
            cmd.extend(["--adapter-path", args.adapter])
        if args.with_docs:
            cmd.append("--with-docs")
        if args.thinking_level:
            cmd.extend(["--thinking-level", args.thinking_level])
        if args.attempts != 1:
            cmd.extend(["--attempts", str(args.attempts)])
        if args.concurrency != 4:
            cmd.extend(["--concurrency", str(args.concurrency)])
        if args.limit:
            cmd.extend(["--limit", str(args.limit)])
        if args.no_neural_scorers:
            cmd.append("--no-neural-scorers")
        if args.score_only:
            cmd.append("--score-only")
        console.print(f"[dim]Running: {' '.join(cmd)}[/dim]")
        rc = subprocess.call(cmd)
        if rc == 0:
            from tunevlm.eval.sync import sync_eval_run_from_modal

            local_root = Path(args.data_root or "datasets")
            console.print(
                f"[cyan]Syncing eval_results/{args.run_name} to {local_root}/eval_results/ for QA Studio...[/cyan]"
            )
            sync_res = sync_eval_run_from_modal(local_root, run_name=args.run_name)
            console.print_json(json.dumps(sync_res, indent=2))
        raise SystemExit(rc)

    from tunevlm.train.config import load_train_config

    cfg = load_train_config("eval_frozen", data_root=args.data_root)
    mods = [m.strip() for m in args.modalities.split(",") if m.strip()]
    if args.provider:
        from tunevlm.eval.provider_eval import run_provider_frozen_eval

        res = run_provider_frozen_eval(
            cfg,
            run_name=args.run_name,
            provider=args.provider,
            model=args.model,
            with_docs=args.with_docs,
            thinking_level=args.thinking_level,
            attempts=args.attempts,
            concurrency=args.concurrency,
            modalities=mods,
            limit=args.limit,
            use_neural_scorers=not args.no_neural_scorers,
            dry_run=args.dry_run,
        )
    else:
        from tunevlm.eval.frozen_eval import run_frozen_eval

        res = run_frozen_eval(
            cfg,
            run_name=args.run_name,
            model_path=args.model,
            adapter_path=args.adapter,
            modalities=mods,
            limit=args.limit,
            use_neural_scorers=not args.no_neural_scorers,
            dry_run=args.dry_run,
        )
    console.print_json(json.dumps(res, indent=2))


def _fmt_metric(val: object) -> str:
    return f"{val:.4f}" if isinstance(val, (int, float)) else "-"


def _print_musicprefs_leaderboard_table(run_name: str, seconds: float, rows: list[dict]) -> None:
    if not rows:
        return
    tbl = Table(title=f"MusicPrefs {seconds:g}s Leaderboard ({run_name})")
    for col in ("Model", "Source", "N", "CLAP ↑", "FAD ↓", "FAD-CLAP ↓", "MAD ↓", "CE ↑", "PQ ↑"):
        tbl.add_column(col)
    for r in rows:
        tbl.add_row(
            str(r.get("model_name", "")),
            str(r.get("source", "")),
            str(r.get("prompts", "")),
            _fmt_metric(r.get("clap")),
            _fmt_metric(r.get("fad")),
            _fmt_metric(r.get("fad_clap")),
            _fmt_metric(r.get("mad")),
            _fmt_metric(r.get("audiobox_ce")),
            _fmt_metric(r.get("audiobox_pq")),
        )
    console.print(tbl)


def _build_modal_eval_musicprefs_cmd(args: argparse.Namespace) -> list[str]:
    cmd = [
        "modal",
        "run",
        "src/tunevlm/modal_apps/train_jobs.py::eval_musicprefs",
        "--run-name",
        args.run_name,
        "--seconds",
        str(args.seconds),
    ]
    cmd.extend(["--provider", args.provider] if args.provider else ["--engine", args.engine])
    opt_pairs = (
        ("--model-path", args.model),
        ("--adapter-path", args.adapter),
        ("--thinking-level", args.thinking_level),
        ("--attempts", str(args.attempts) if args.attempts != 1 else None),
        ("--concurrency", str(args.concurrency) if args.concurrency != 4 else None),
        ("--limit", str(args.limit) if args.limit else None),
    )
    for flag, val in opt_pairs:
        if val:
            cmd.extend([flag, val])
    for flag, enabled in (
        ("--with-docs", args.with_docs),
        ("--skip-generate", args.skip_generate),
        ("--skip-score", args.skip_score),
    ):
        if enabled:
            cmd.append(flag)
    return cmd


def _cmd_eval_musicprefs(args: argparse.Namespace) -> None:
    _load_dotenv()
    if args.modal and not args.dry_run:
        import subprocess

        cmd = _build_modal_eval_musicprefs_cmd(args)
        console.print(f"[dim]Running: {' '.join(cmd)}[/dim]")
        rc = subprocess.call(cmd)
        if rc == 0 and not args.skip_score:
            from tunevlm.eval.sync import sync_eval_run_from_modal

            local_root = Path(args.data_root or "datasets")
            console.print(
                f"[cyan]Syncing eval_results/musicprefs_{args.run_name} to {local_root}/eval_results/...[/cyan]"
            )
            console.print_json(
                json.dumps(sync_eval_run_from_modal(local_root, run_name=f"musicprefs_{args.run_name}"), indent=2)
            )
        raise SystemExit(rc)

    from tunevlm.eval.musicprefs_eval import (
        DEFAULT_PROMPTS_CSV,
        REPO_ROOT,
        generate_musicprefs_audio,
        score_musicprefs_leaderboard,
    )
    from tunevlm.train.config import load_train_config

    cfg = load_train_config("eval_frozen", data_root=args.data_root)
    prompts_csv = args.prompts_csv or (REPO_ROOT / DEFAULT_PROMPTS_CSV)
    audio_out_dir = (
        args.audio_dir
        or (REPO_ROOT / "datasets" / "v1" / "audio-benchmarks" / "musicprefs" / "audio" / args.run_name)
    )
    out_dir = Path(cfg["paths"]["results_dir"]) / f"musicprefs_{args.run_name}"

    out: dict = {}
    if not args.skip_generate:
        out["generation"] = generate_musicprefs_audio(
            cfg,
            run_name=args.run_name,
            prompts_csv=prompts_csv,
            audio_out_dir=audio_out_dir,
            seconds=args.seconds,
            model_path=args.model,
            adapter_path=args.adapter,
            provider=args.provider,
            with_docs=args.with_docs,
            thinking_level=args.thinking_level,
            attempts=args.attempts,
            concurrency=args.concurrency,
            limit=args.limit,
            dry_run=args.dry_run,
        )
    if not args.skip_score and not args.dry_run:
        out["leaderboard"] = score_musicprefs_leaderboard(
            cfg,
            run_name=args.run_name,
            candidate_audio_dir=audio_out_dir,
            prompts_csv=prompts_csv,
            out_dir=out_dir,
            seconds=args.seconds,
            include_v1_baselines=not args.no_v1_baselines,
            match_rendered=True,
            limit=args.limit,
        )
        _print_musicprefs_leaderboard_table(args.run_name, args.seconds, out["leaderboard"].get("models") or [])

    console.print_json(json.dumps(out, indent=2))


def _cmd_eval_sync(args: argparse.Namespace) -> None:
    _load_dotenv()
    from tunevlm.eval.sync import render_eval_run_audio, sync_eval_media_to_local, sync_eval_run_from_modal

    local_root = Path(args.data_root or "datasets")
    out: dict = {}
    if args.media:
        out["media_sync"] = sync_eval_media_to_local(
            local_root,
            modal_volume=args.modal_volume,
            include_mp4=not args.no_mp4,
            workers=args.workers,
        )
    if args.run_name or args.all or (not args.media and not args.render_audio):
        if not args.render_only:
            out["eval_runs_sync"] = sync_eval_run_from_modal(
                local_root,
                run_name=args.run_name,
                modal_volume=args.modal_volume,
                sync_all=args.all or not args.run_name,
            )
    if args.render_audio or args.render_only:
        if not args.run_name:
            raise SystemExit("--render-audio / --render-only requires --run-name <run_name>")
        out["audio_render"] = render_eval_run_audio(
            local_root,
            run_name=args.run_name,
            fmt=args.audio_format,
            workers=args.render_workers,
        )
    console.print_json(json.dumps(out, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tunevlm", description="TuneVLM Multimodal Dataset & Strudel CLI"
    )
    sub = p.add_subparsers(dest="group", required=True)

    # `tunevlm data ...`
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
        default=None,
        help="Teacher model ID (e.g. gemini-4-hydrogen, gemini-4-neon, or agy IDs like gemini-4-hydrogen-low, claude-sonnet-5-5-low)",
    )
    gp.add_argument(
        "--enrich-model",
        default=None,
        help="Optional override for Call-2 enrichment model (e.g. claude-sonnet-5-5-low or gemini-4-carbon-low)",
    )
    gp.add_argument(
        "--thinking-level",
        choices=["minimal", "low", "medium", "high"],
        default=None,
        help="Override Round-0 thinking level (default from base.yaml)",
    )
    gp.add_argument("--mode", choices=["batch", "realtime", "agy"], default=None)
    gp.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel worker count for realtime or agy execution mode",
    )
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
    pb.add_argument("--message", default="Update TuneVLM multimodal dataset")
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
    sp.add_argument("--out", default="/tmp/tunevlm_smoke.wav")
    sp.add_argument("--seconds", type=float, default=24.0)
    sp.set_defaults(func=_cmd_verify_strudel)

    # train (Gemma 4 12B SFT Stage 1 & 2, Merge, Stage 3 GRPO)
    train_p = sub.add_parser("train", help="Gemma 4 12B post-training commands (Stage 1/2 SFT, Merge, Stage 3 GRPO)")
    tsub = train_p.add_subparsers(dest="train_cmd", required=True)

    tsft = tsub.add_parser("sft", help="Run Stage 1 (Text+Edit) or Stage 2 (Multimodal) Gemma 4 12B SFT")
    tsft.add_argument("--stage", required=True, choices=["stage1", "stage2", "sft_stage1", "sft_stage2"])
    tsft.add_argument("--data-root", type=Path, default=None)
    tsft.add_argument("--model", default=None, help="Override base model ID (default: google/gemma-4-12B-it)")
    tsft.add_argument("--resume-adapter", default=None, help="Adapter path/subdir to resume from")
    tsft.add_argument("--smoke-steps", type=int, default=None, help="Cap steps for a quick smoke check (e.g. 50)")
    tsft.add_argument("--limit", type=int, default=None)
    tsft.add_argument("--push-to-hub", default=None, help="Override private HF model repo ID (auto-set per stage)")
    tsft.add_argument("--no-push-to-hub", action="store_true", help="Disable auto-push to HF Hub on completion")
    tsft.add_argument("--modal", action="store_true", help="Launch on Modal H100 GPU")
    tsft.add_argument("--detach", action="store_true", help="Run Modal job detached (survives laptop sleep/disconnect)")
    tsft.add_argument("--dry-run", action="store_true", help="Validate packed dataset & Gemma 4 formatting without GPU")
    tsft.set_defaults(func=_cmd_train_sft)

    tmrg = tsub.add_parser("merge", help="Merge a LoRA adapter into a standalone bfloat16 Gemma 4 checkpoint")
    tmrg.add_argument("--adapter", required=True, help="Adapter directory or checkpoints subdir")
    tmrg.add_argument("--out", required=True, help="Merged model output directory or checkpoints subdir")
    tmrg.add_argument("--model", default="google/gemma-4-12B-it")
    tmrg.add_argument("--modal", action="store_true")
    tmrg.set_defaults(func=_cmd_train_merge)

    tgrpo = tsub.add_parser("grpo", help="Run Stage 3 Audio-Reward GRPO on unlabeled 3A RL pool")
    tgrpo.add_argument("--data-root", type=Path, default=None)
    tgrpo.add_argument("--merged-sft-model", default=None, help="Merged Stage 2 SFT checkpoint path")
    tgrpo.add_argument("--smoke-steps", type=int, default=None)
    tgrpo.add_argument("--limit", type=int, default=None)
    tgrpo.add_argument("--push-to-hub", default=None, help="Override private HF model repo ID (default: tensorfiend/tunevlm-gemma4-12b)")
    tgrpo.add_argument("--no-push-to-hub", action="store_true", help="Disable auto-push to HF Hub on completion")
    tgrpo.add_argument("--modal", action="store_true", help="Launch on Modal H100 GPU")
    tgrpo.add_argument("--detach", action="store_true", help="Run Modal job detached (survives laptop sleep/disconnect)")
    tgrpo.add_argument("--dry-run", action="store_true")
    tgrpo.set_defaults(func=_cmd_train_grpo)

    # eval (200-sample Frozen Multimodal Benchmark + V1-Compatible 120-prompt MusicPrefs)
    eval_p = sub.add_parser(
        "eval",
        help="Benchmark evaluation: 200-sample Frozen Multimodal Eval & V1-compatible 120-prompt MusicPrefs",
    )
    esub = eval_p.add_subparsers(dest="eval_cmd", required=True)
    ef = esub.add_parser(
        "frozen",
        help="Evaluate TuneVLM/Gemma 4 OR frontier APIs (--provider) on packed/eval_frozen.jsonl",
    )
    ef.add_argument("--run-name", required=True, help="Output name (e.g. base_gemma4_12b_it, gemini_4_hydrogen)")
    ef.add_argument("--data-root", type=Path, default=None)
    ef.add_argument(
        "--provider",
        choices=["gemini", "openai", "anthropic", "openrouter", "agy"],
        default=None,
        help="Evaluate an external commercial/API model instead of a local Gemma 4 checkpoint",
    )
    ef.add_argument(
        "--engine",
        choices=["vllm", "hf"],
        default="vllm",
        help="Inference engine for Gemma 4 / TuneVLM checkpoints on Modal (default: vllm, 10-15x faster)",
    )
    ef.add_argument("--model", default=None, help="Checkpoint path OR provider model ID (e.g. gemini-4-hydrogen)")
    ef.add_argument("--adapter", default=None, help="Optional LoRA adapter path/subdir (Gemma 4 mode)")
    ef.add_argument(
        "--with-docs",
        action="store_true",
        help="Inject compacted Strudel docs into system prompt (provider API mode only)",
    )
    ef.add_argument("--thinking-level", choices=["minimal", "low", "medium", "high"], default=None)
    ef.add_argument("--attempts", type=int, default=1, help="Syntax-verify retry attempts (1 = strict single-shot)")
    ef.add_argument("--concurrency", type=int, default=4, help="Parallel API requests (provider mode)")
    ef.add_argument("--modalities", default="text,edit,image,video")
    ef.add_argument("--limit", type=int, default=None)
    ef.add_argument("--no-neural-scorers", action="store_true")
    ef.add_argument("--score-only", action="store_true", help="Re-score cached raw_generations.jsonl on L4 without LLM gen")
    ef.add_argument("--modal", action="store_true", help="Launch on Modal A100-80GB GPU")
    ef.add_argument("--dry-run", action="store_true")
    ef.set_defaults(func=_cmd_eval_frozen)

    em = esub.add_parser(
        "musicprefs",
        help="V1-compatible 120-prompt MusicPrefs benchmark (CLAP, FAD, FAD-CLAP, MAD, Audiobox CE/PQ)",
    )
    em.add_argument("--run-name", required=True, help="System name on leaderboard (e.g. tunevlm_stage2_sft)")
    em.add_argument("--data-root", type=Path, default=None)
    em.add_argument("--provider", choices=["gemini", "openai", "anthropic", "openrouter", "agy"], default=None)
    em.add_argument(
        "--engine",
        choices=["vllm", "hf"],
        default="vllm",
        help="Inference engine for Gemma 4 / TuneVLM checkpoints on Modal (default: vllm, 10-15x faster)",
    )
    em.add_argument("--model", default=None, help="Checkpoint path OR provider model ID")
    em.add_argument("--adapter", default=None, help="Optional LoRA adapter path/subdir (Gemma 4 mode)")
    em.add_argument("--with-docs", action="store_true", help="Inject Strudel docs (provider mode)")
    em.add_argument("--thinking-level", choices=["minimal", "low", "medium", "high"], default=None)
    em.add_argument("--seconds", type=float, default=10.0, help="Scoring prefix window (10 or 20 to match V1)")
    em.add_argument("--prompts-csv", type=Path, default=None, help="Override MusicPrefs prompts.csv")
    em.add_argument("--audio-dir", type=Path, default=None, help="Override rendered WAV output directory")
    em.add_argument("--attempts", type=int, default=1, help="Retry attempts if Strudel rendering fails")
    em.add_argument("--concurrency", type=int, default=4, help="Parallel API requests (provider mode)")
    em.add_argument("--limit", type=int, default=None)
    em.add_argument("--skip-generate", action="store_true", help="Score existing WAVs without regenerating")
    em.add_argument("--skip-score", action="store_true", help="Only generate/render WAVs without scoring")
    em.add_argument("--no-v1-baselines", action="store_true", help="Score only the target run without V1 baselines")
    em.add_argument("--modal", action="store_true", help="Generate on Modal A100-80GB + score on Modal L4")
    em.add_argument("--dry-run", action="store_true")
    em.set_defaults(func=_cmd_eval_musicprefs)

    esync = esub.add_parser(
        "sync",
        help="Download Modal eval results and/or frozen eval media locally into datasets/ for QA Studio",
    )
    esync.add_argument("--run-name", default=None, help="Specific eval run name to pull (omit or use --all for all)")
    esync.add_argument("--all", action="store_true", help="Download all eval_results/* runs from Modal volume")
    esync.add_argument("--media", action="store_true", help="Also download all frozen eval images/frames/audio/mp4")
    esync.add_argument("--no-mp4", action="store_true", help="Skip .mp4 files when syncing media")
    esync.add_argument("--workers", type=int, default=20)
    esync.add_argument("--render-audio", action="store_true", help="Also locally render compiled predictions to MP3/WAV")
    esync.add_argument("--render-only", action="store_true", help="Skip Modal download and only render local predictions")
    esync.add_argument("--audio-format", choices=["mp3", "wav"], default="mp3")
    esync.add_argument("--render-workers", type=int, default=6)
    esync.add_argument("--data-root", type=Path, default=None)
    esync.add_argument("--modal-volume", default="tunelm-v2-data")
    esync.set_defaults(func=_cmd_eval_sync)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
