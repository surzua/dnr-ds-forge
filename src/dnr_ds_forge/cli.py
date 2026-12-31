"""Typer CLI entrypoint (`ds-forge`) for dnr-ds-forge."""

from __future__ import annotations

import contextlib
import logging
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from dnr_ds_forge.agents.ux_reviewer import (
    _serve_local_app,
    audit_url_with_browser,
    load_expected_categories,
)
from dnr_ds_forge.config import CapabilityTier, load_settings
from dnr_ds_forge.contracts.run_state import PipelinePhase, RunCheckpoint, RunStatus
from dnr_ds_forge.llm.discovery import ModelDiscoveryService
from dnr_ds_forge.llm.router import FreeLLMRouter
from dnr_ds_forge.orchestrator.engine import ForgeEngine
from dnr_ds_forge.sandbox.quality_gates import run_all_quality_gates

app = typer.Typer(
    name="ds-forge",
    help="Autonomous multi-agent Data Science studio downstream of DNR.",
    no_args_is_help=True,
)
llm_app = typer.Typer(help="Inspect and verify free LLM providers and active models.")
app.add_typer(llm_app, name="llm")

console = Console()


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


@llm_app.command("check")
def llm_check(
    refresh: bool = typer.Option(
        True,
        "--refresh/--cached",
        help="Force live /models discovery instead of reading 24h cache.",
    ),
    probe: bool = typer.Option(
        False,
        "--probe",
        help="Send a tiny live completion probe to verify end-to-end inference.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Verify configured free LLM providers and list non-deprecated active models."""
    _configure_logging(verbose)
    settings = load_settings()
    discovery = ModelDiscoveryService(settings)
    results = discovery.discover_all(force_refresh=refresh, only_configured=False)

    table = Table(title="dnr-ds-forge — Free LLM Pool Discovery")
    table.add_column("Provider", style="bold cyan")
    table.add_column("Keys", justify="right")
    table.add_column("Status")
    table.add_column("Active", justify="right")
    table.add_column("Top Reasoning")
    table.add_column("Top Coding")
    table.add_column("Top Fast")

    healthy_providers = 0
    for name, spec in settings.providers_catalog.providers.items():
        res = results.get(name)
        key_count = len(settings.provider_api_keys.get(name, []))
        if key_count == 0:
            tag = "[dim]optional (not set)[/dim]" if spec.optional else "[yellow]missing key[/yellow]"
            table.add_row(name, "0", tag, "0", "-", "-", "-")
            continue
        if res is None or res.error:
            err_msg = (res.error if res else "not queried")[:55]
            table.add_row(name, str(key_count), f"[red]ERROR: {err_msg}[/red]", "0", "-", "-", "-")
            continue

        healthy_providers += 1
        top_r = (res.ranked_by_tier.get("reasoning") or ["-"])[0]
        top_c = (res.ranked_by_tier.get("coding") or ["-"])[0]
        top_f = (res.ranked_by_tier.get("structured_fast") or ["-"])[0]
        status_label = "[green]OK (cached)[/green]" if res.from_cache else "[green]OK (live)[/green]"
        table.add_row(
            name,
            str(key_count),
            status_label,
            str(len(res.active_models)),
            top_r,
            top_c,
            top_f,
        )

    console.print(table)
    console.print(f"Cache file: [dim]{settings.models_cache_path}[/dim]")

    if healthy_providers == 0:
        console.print("[red]No healthy LLM providers discovered.[/red]")
        raise typer.Exit(code=1)

    if probe:
        router = FreeLLMRouter(settings, discovery=discovery)
        resp = router.complete_text(
            tier=CapabilityTier.STRUCTURED_FAST,
            system_prompt="Reply with exactly: OK",
            user_prompt="Ping",
            phase="llm_probe",
            temperature=0.0,
            max_tokens=128,
        )
        console.print(
            Panel.fit(
                f"Provider: [bold]{resp.provider}[/bold]\n"
                f"Model: [bold]{resp.model}[/bold]\n"
                f"Latency: {resp.latency_ms} ms | Tokens: {resp.total_tokens}\n"
                f"Reply: {resp.content[:120]}",
                title="Live Probe Result",
                border_style="green",
            )
        )


@app.command("triage")
def triage_cmd(
    window_days: int = typer.Option(7, "--window-days", "-w", min=1, max=90),
    history: Path | None = typer.Option(
        None, "--history", help="Optional override path to DNR history.json."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run Intake + Agent 0 (ChiefDSEditor) over the trailing DNR window."""
    _configure_logging(verbose)
    settings = load_settings()
    engine = ForgeEngine(settings)
    result = engine.run(
        window_days=window_days,
        stop_after=PipelinePhase.TRIAGE,
        dry_run=True,
        history_path_override=history,
    )
    assert result.triage_artifact is not None
    _render_triage(result.triage_artifact, result.checkpoint_path)


@app.command("run")
def run_cmd(
    window_days: int = typer.Option(7, "--window-days", "-w", min=1, max=90),
    stop_after: PipelinePhase = typer.Option(
        PipelinePhase.PACKAGING,
        "--stop-after",
        case_sensitive=False,
        help="Stop cleanly after completing this phase (intake, triage, framing, data_scout, data_prep, modeling, validation, packaging).",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Execute locally without external GitHub/HF/Vercel publishing side effects.",
    ),
    platform: str | None = typer.Option(
        None,
        "--platform",
        help="Optional deployment platform override: `hf_spaces` or `vercel`.",
    ),
    run_id: str | None = typer.Option(None, "--run-id", help="Optional explicit run identifier."),
    history: Path | None = typer.Option(
        None, "--history", help="Optional override path to DNR history.json."
    ),
    notify: bool | None = typer.Option(
        None,
        "--notify/--no-notify",
        help="Send Telegram HITL cards automatically on pauses/preview ready (default: on for non-dry-run).",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run the dnr-ds-forge autonomous pipeline with atomic checkpointing."""
    _configure_logging(verbose)
    if platform is not None and platform not in {"hf_spaces", "vercel"}:
        console.print("[red]--platform must be either 'hf_spaces' or 'vercel'.[/red]")
        raise typer.Exit(code=2)
    settings = load_settings()
    should_notify = (not dry_run) if notify is None else notify
    engine = ForgeEngine(settings, notify_telegram=should_notify)

    with engine.acquire_forge_lock():
        with contextlib.suppress(Exception):
            engine.cleanup_stale_workspace_venvs()
        result = engine.run(
            window_days=window_days,
            stop_after=stop_after,
            dry_run=dry_run,
            run_id=run_id,
            history_path_override=history,
            platform_override=platform,  # type: ignore[arg-type]
        )

    if result.triage_artifact:
        _render_triage(result.triage_artifact, result.checkpoint_path)

    if result.problem_spec:
        spec = result.problem_spec
        lines = [
            f"[bold]Slug:[/bold] {spec.project_slug}",
            f"[bold]Title:[/bold] {spec.title}",
            f"[bold]Task Family:[/bold] {spec.ds_task_family.value}",
            f"[bold]Question:[/bold] {spec.executive_question}",
            f"[bold]Primary DS Metric:[/bold] {spec.primary_ds_metric}",
            f"[bold]Citizen Metric:[/bold] {spec.business_or_citizen_metric}",
            f"[bold]Baseline:[/bold] {spec.baseline_definition.name} — {spec.baseline_definition.description}",
            f"[bold]Split Strategy:[/bold] {spec.recommended_split_strategy}",
            f"[bold]Target Platform:[/bold] {spec.preferred_deployment_platform}",
            f"[bold]Hypotheses:[/bold] {len(spec.hypotheses)}",
            f"[bold]Data Requirements:[/bold] {'; '.join(spec.data_requirements[:3])}",
        ]
        console.print(
            Panel(
                "\n".join(lines),
                title="Phase 1 — Business Framing (01_problem_spec.json)",
                border_style="cyan",
            )
        )

    if result.data_manifest:
        _render_data_manifest(result.data_manifest)

    if result.eda_report:
        _render_eda_report(result.eda_report, result.workspace_dir)

    if result.modeling_result:
        _render_modeling_result(result.modeling_result)

    if result.validation_card:
        _render_validation_card(result.validation_card, result.workspace_dir)

    if result.deployment_card:
        _render_deployment_card(result.deployment_card, result.workspace_dir)

    if result.checkpoint.status == RunStatus.NO_VIABLE_DATA:
        console.print(
            Panel(
                f"[yellow]Sin publicación esta semana (guardarraíl de datos reales).[/yellow]\n"
                f"Candidatos descartados: {', '.join(result.checkpoint.skipped_dnr_ids) or 'ninguno'}\n"
                f"Motivo: {result.checkpoint.last_error or 'Sin datos abiertos alineados.'}",
                title=f"Run {result.checkpoint.run_id} — NO_VIABLE_DATA",
                border_style="yellow",
            )
        )
        return

    console.print(
        f"[green]Run {result.checkpoint.run_id} finished with status={result.checkpoint.status.value} "
        f"| tokens={result.checkpoint.tokens_used} | checkpoint={result.checkpoint_path}[/green]"
    )


@app.command("resume")
def resume_cmd(
    run_id: str = typer.Argument(..., help="Existing run_id under runs/ to resume from checkpoint."),
    stop_after: PipelinePhase = typer.Option(
        PipelinePhase.PACKAGING,
        "--stop-after",
        case_sensitive=False,
        help="Stop cleanly after completing this phase (modeling, validation, packaging).",
    ),
    dry_run: bool | None = typer.Option(
        None,
        "--dry-run/--publish",
        help="Override checkpoint dry-run mode (use --publish to create private GitHub repo + preview).",
    ),
    platform: str | None = typer.Option(
        None,
        "--platform",
        help="Optional deployment platform override: `hf_spaces` or `vercel`.",
    ),
    revise: str | None = typer.Option(
        None,
        "--revise",
        help="Optional revision instruction for Agent 6.",
    ),
    notify: bool | None = typer.Option(
        None,
        "--notify/--no-notify",
        help="Send Telegram HITL card when ready for approval (default: on for non-dry-run).",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Resume an existing run from its saved checkpoint through Modeling, Validation, and Packaging."""
    _configure_logging(verbose)
    if platform is not None and platform not in {"hf_spaces", "vercel"}:
        console.print("[red]--platform must be either 'hf_spaces' or 'vercel'.[/red]")
        raise typer.Exit(code=2)
    settings = load_settings()
    run_dir = settings.runs_dir / run_id
    if not (run_dir / "checkpoint.json").exists():
        console.print(f"[red]Checkpoint not found for run_id={run_id} at {run_dir}[/red]")
        raise typer.Exit(code=1)

    cp = RunCheckpoint.load(run_dir / "checkpoint.json")
    eff_dry = cp.dry_run if dry_run is None else dry_run
    should_notify = (not eff_dry) if notify is None else notify
    engine = ForgeEngine(settings, notify_telegram=should_notify)
    with engine.acquire_forge_lock():
        result = engine.resume_from_checkpoint(
            run_dir=run_dir,
            stop_after=stop_after,
            dry_run=dry_run,
            platform_override=platform,  # type: ignore[arg-type]
            revision_instruction=revise,
        )

    if result.eda_report:
        _render_eda_report(result.eda_report, result.workspace_dir)
    if result.modeling_result:
        _render_modeling_result(result.modeling_result)
    if result.validation_card:
        _render_validation_card(result.validation_card, result.workspace_dir)
    if result.deployment_card:
        _render_deployment_card(result.deployment_card, result.workspace_dir)

    console.print(
        f"[green]Resumed run {result.checkpoint.run_id} finished with status={result.checkpoint.status.value} "
        f"| tokens={result.checkpoint.tokens_used} | checkpoint={result.checkpoint_path}[/green]"
    )


@app.command("check-gates")
def check_gates_cmd(
    workspace: Path = typer.Argument(..., help="Path to a generated project workspace directory."),
    platform: str = typer.Option(
        "hf_spaces",
        "--platform",
        help="Target deployment platform to smoke-test: `hf_spaces` or `vercel`.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run all 4 deterministic pre-GitHub Quality Gates on a workspace."""
    _configure_logging(verbose)
    if platform not in {"hf_spaces", "vercel"}:
        console.print("[red]--platform must be either 'hf_spaces' or 'vercel'.[/red]")
        raise typer.Exit(code=2)
    settings = load_settings()
    report = run_all_quality_gates(
        workspace,
        target_platform=platform,  # type: ignore[arg-type]
        max_single_file_mb=float(settings.forge.sandbox.max_single_file_mb),
        max_repo_size_mb=float(settings.forge.sandbox.max_repo_size_mb),
    )
    _render_quality_gates_table(report.gates, title=f"4 Quality Gates — {workspace.name} ({platform})")
    if not report.all_passed:
        raise typer.Exit(code=1)


@app.command("audit-ux")
def audit_ux_cmd(
    workspace: Path | None = typer.Option(
        None,
        "--workspace",
        help="Path to a local generated workspace to serve and audit in headless Chrome.",
    ),
    url: str | None = typer.Option(
        None,
        "--url",
        help="Live deployed URL to audit directly in headless Chrome (Desktop 1440px + Mobile 390px).",
    ),
    platform: str = typer.Option(
        "vercel",
        "--platform",
        help="Local workspace platform when using --workspace (`vercel` or `hf_spaces`).",
    ),
    screenshots_dir: Path | None = typer.Option(
        None,
        "--screenshots-dir",
        help="Optional directory to save Desktop & Mobile PNG screenshots.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run Agent 7's deterministic headless-Chrome UX audit on a local workspace or live URL."""
    _configure_logging(verbose)
    if not workspace and not url:
        console.print("[red]Provide either --workspace <path> or --url <https://...>.[/red]")
        raise typer.Exit(code=2)
    if platform not in {"hf_spaces", "vercel"}:
        console.print("[red]--platform must be either 'hf_spaces' or 'vercel'.[/red]")
        raise typer.Exit(code=2)

    expected_cats = load_expected_categories(workspace) if workspace is not None else None
    if url:
        audit = audit_url_with_browser(
            url,
            screenshots_dir=screenshots_dir,
            expected_categories=expected_cats or None,
        )
    else:
        assert workspace is not None
        with _serve_local_app(workspace, platform) as local_url:  # type: ignore[arg-type]
            audit = audit_url_with_browser(
                local_url,
                screenshots_dir=screenshots_dir,
                expected_categories=expected_cats or None,
            )

    table = Table(title=f"Agent 7 — Deterministic UX Audit ({audit.audited_url})")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value")
    table.add_row(
        "Deterministic UX Gate",
        "[green]PASS[/green]" if audit.deterministic_passed else "[red]FAIL[/red]",
    )
    table.add_row("JS Console Errors", str(audit.console_error_count))
    table.add_row("Failed Network Requests", str(audit.failed_request_count))
    table.add_row("Layout / Text Overlaps", str(audit.overlap_count))
    table.add_row(
        "Horizontal Overflow",
        ", ".join(audit.horizontal_overflow_viewports) or "None",
    )
    table.add_row(
        "Raw snake_case Leaks",
        ", ".join(audit.raw_identifier_leaks) or "None",
    )
    if audit.rendered_category_count or audit.expected_category_count is not None:
        cov = (
            f"{audit.rendered_category_count} / {audit.expected_category_count}"
            if audit.expected_category_count is not None
            else str(audit.rendered_category_count)
        )
        table.add_row("Rendered Categories", cov)
    if audit.screenshot_paths:
        table.add_row("Screenshots", "\n".join(str(p) for p in audit.screenshot_paths))
    console.print(table)

    if audit.findings:
        ft = Table(title="UX Findings")
        ft.add_column("Severity")
        ft.add_column("Viewport")
        ft.add_column("Code", style="bold")
        ft.add_column("Message")
        for f in audit.findings:
            sev = "[red]CRITICAL[/red]" if f.severity == "critical" else "[yellow]WARNING[/yellow]"
            ft.add_row(sev, f.viewport, f.code, f.message)
        console.print(ft)

    if not audit.deterministic_passed:
        raise typer.Exit(code=1)


@app.command("audit-ci")
def audit_ci_cmd(
    run_id: str | None = typer.Argument(
        None, help="Optional run_id to audit remote GitHub Actions CI for (defaults to latest waiting run)."
    ),
    max_fixes: int = typer.Option(
        2,
        "--max-fixes",
        min=0,
        max=5,
        help="Maximum automated CI diagnose -> patch -> push -> verify cycles (0 = inspect only).",
    ),
    notify: bool = typer.Option(
        False,
        "--notify",
        help="Resend the updated Telegram approval card once CI passes.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run Agent 8 (CIGuardianAgent) to inspect and auto-fix remote GitHub Actions CI for a run."""
    _configure_logging(verbose)
    settings = load_settings()
    engine = ForgeEngine(settings, notify_telegram=notify)
    run_dir = engine.resolve_run_dir(
        run_id,
        preferred_statuses={
            RunStatus.WAITING_HUMAN_APPROVAL,
            RunStatus.STOPPED_EARLY,
            RunStatus.COMPLETED,
        },
    )
    ci_artifact, ci_path = engine.audit_ci_for_run(
        run_dir=run_dir,
        max_fix_attempts=max_fixes,
        require_green=False,
    )
    border = "green" if ci_artifact.ci_passed else "red"
    lines = [
        f"[bold]Repository:[/bold] {ci_artifact.repo_full_name}",
        f"[bold]Final Commit SHA:[/bold] {ci_artifact.final_commit_sha[:10]}",
        f"[bold]Decision:[/bold] {ci_artifact.decision.value}",
        f"[bold]CI Passed:[/bold] {'YES' if ci_artifact.ci_passed else 'NO'} ({ci_artifact.conclusion})",
        f"[bold]Workflow Run URL:[/bold] {ci_artifact.workflow_run_url or 'N/A'}",
        f"[bold]Attempts:[/bold] {ci_artifact.attempts}",
        f"[bold]Artifact:[/bold] {ci_path}",
    ]
    if ci_artifact.fixes_applied:
        lines.append("[bold]Fixes Applied:[/bold]\n  - " + "\n  - ".join(ci_artifact.fixes_applied))
    if ci_artifact.failure_summary and not ci_artifact.ci_passed:
        lines.append(f"[bold red]Failure Summary:[/bold red]\n{ci_artifact.failure_summary[:500]}")
    console.print(Panel("\n".join(lines), title="Agent 8 — GitHub Actions CI Guardian", border_style=border))

    if notify and ci_artifact.ci_passed:
        engine.notify_run(run_dir)
    if not ci_artifact.ci_passed:
        raise typer.Exit(code=1)


@app.command("status")
def status_cmd(
    run_id: str | None = typer.Argument(
        None, help="Optional run_id (defaults to the most recent active run)."
    ),
    notify: bool = typer.Option(
        False,
        "--notify/--no-notify",
        help="Also send the status card to Telegram.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Display status and checkpoint details for the active or specified run."""
    _configure_logging(verbose)
    settings = load_settings()
    engine = ForgeEngine(settings, notify_telegram=notify)
    try:
        run_dir = engine.resolve_run_dir(
            run_id,
            preferred_statuses={
                RunStatus.WAITING_HUMAN_APPROVAL,
                RunStatus.WAITING_HUMAN_INPUT,
                RunStatus.RUNNING,
            },
        )
    except FileNotFoundError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(code=1) from exc

    cp = RunCheckpoint.load(run_dir / "checkpoint.json")
    _, _, _, _, _, _, dep = engine._load_run_artifacts(run_dir / "artifacts")
    lines = [
        f"[bold]Run ID:[/bold] {cp.run_id}",
        f"[bold]Status:[/bold] {cp.status.value}",
        f"[bold]Current Phase:[/bold] {cp.current_phase.value}",
        f"[bold]Completed Phases:[/bold] {', '.join(p.value for p in cp.completed_phases) or 'none'}",
        f"[bold]Project Slug:[/bold] {cp.project_slug or 'pending'}",
        f"[bold]DNR ID:[/bold] {cp.active_dnr_id or 'pending'}",
        f"[bold]Tokens Used:[/bold] {cp.tokens_used:,}",
    ]
    if dep:
        lines.append(f"[bold]Platform:[/bold] {dep.target_platform}")
        if dep.public_github_url:
            lines.append(f"[bold]GitHub (public):[/bold] {dep.public_github_url}")
        elif dep.private_github_url:
            lines.append(f"[bold]GitHub (private):[/bold] {dep.private_github_url}")
        if dep.public_app_url:
            lines.append(f"[bold]App (public):[/bold] {dep.public_app_url}")
        elif dep.preview_app_url:
            lines.append(f"[bold]Preview App:[/bold] {dep.preview_app_url}")
    if cp.pending_human_prompt:
        lines.append(f"[bold]Pending Prompt:[/bold]\n{cp.pending_human_prompt}")
    if cp.last_error:
        lines.append(f"[bold red]Last Error:[/bold red] {cp.last_error}")

    console.print(Panel("\n".join(lines), title="dnr-ds-forge — Run Status", border_style="cyan"))
    if notify:
        engine.notify_run(run_dir)


@app.command("notify")
def notify_cmd(
    run_id: str | None = typer.Argument(
        None, help="Optional run_id to send via Telegram (defaults to latest active run)."
    ),
    screenshots: bool = typer.Option(
        False,
        "--screenshots",
        help="Also attach Agent 7 Desktop/Mobile UX screenshots to Telegram.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Send (or resend) the Telegram HITL executive card for an existing run."""
    _configure_logging(verbose)
    settings = load_settings()
    engine = ForgeEngine(settings, notify_telegram=True)
    run_dir = engine.resolve_run_dir(
        run_id,
        preferred_statuses={
            RunStatus.WAITING_HUMAN_APPROVAL,
            RunStatus.WAITING_HUMAN_INPUT,
        },
    )
    msg_ids = engine.notify_run(run_dir, include_screenshots=screenshots)
    console.print(
        f"[green]Sent Telegram card for {run_dir.name} (message_ids={msg_ids}).[/green]"
    )


@app.command("approve")
def approve_cmd(
    run_id: str | None = typer.Argument(
        None, help="Optional run_id in WAITING_HUMAN_APPROVAL (defaults to latest awaiting approval)."
    ),
    skip_dnr_sync: bool = typer.Option(
        False,
        "--skip-dnr-sync",
        help="Skip marking the opportunity as published in DNR.",
    ),
    notify: bool = typer.Option(
        True,
        "--notify/--no-notify",
        help="Send the final public launch card to Telegram.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Promote a preview run to public GitHub + live production app and close the loop in DNR."""
    _configure_logging(verbose)
    settings = load_settings()
    engine = ForgeEngine(settings, notify_telegram=notify)
    with engine.acquire_forge_lock():
        run_dir = engine.resolve_run_dir(
            run_id,
            preferred_statuses={RunStatus.WAITING_HUMAN_APPROVAL},
        )
        result, dnr_sync = engine.approve_run(
            run_dir=run_dir,
            sync_dnr=not skip_dnr_sync,
            send_telegram_confirmation=notify,
        )
    assert result.deployment_card is not None
    dep = result.deployment_card
    lines = [
        f"[bold]Run ID:[/bold] {result.checkpoint.run_id}",
        f"[bold]Status:[/bold] {result.checkpoint.status.value}",
        f"[bold]Public GitHub:[/bold] {dep.public_github_url}",
        f"[bold]Public App ({dep.target_platform}):[/bold] {dep.public_app_url}",
        f"[bold]DNR Sync:[/bold] {dnr_sync.summary_text() if dnr_sync else 'skipped / already published'}",
    ]
    console.print(
        Panel("\n".join(lines), title="Published Successfully", border_style="green")
    )


@app.command("skip")
def skip_cmd(
    run_id: str | None = typer.Argument(
        None, help="Optional run_id in WAITING_HUMAN_INPUT (defaults to latest waiting run)."
    ),
    stop_after: PipelinePhase = typer.Option(
        PipelinePhase.PACKAGING,
        "--stop-after",
        case_sensitive=False,
        help="Stop cleanly after completing this phase.",
    ),
    notify: bool = typer.Option(
        True,
        "--notify/--no-notify",
        help="Send Telegram HITL notifications while continuing with the next fallback candidate.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Skip a candidate paused in WAITING_HUMAN_INPUT and continue with the next weekly fallback."""
    _configure_logging(verbose)
    settings = load_settings()
    engine = ForgeEngine(settings, notify_telegram=notify)
    with engine.acquire_forge_lock():
        run_dir = engine.resolve_run_dir(
            run_id,
            preferred_statuses={RunStatus.WAITING_HUMAN_INPUT},
        )
        result = engine.skip_waiting_candidate(
            run_dir=run_dir,
            stop_after=stop_after,
        )

    if result.data_manifest:
        _render_data_manifest(result.data_manifest)
    if result.eda_report:
        _render_eda_report(result.eda_report, result.workspace_dir)
    if result.modeling_result:
        _render_modeling_result(result.modeling_result)
    if result.validation_card:
        _render_validation_card(result.validation_card, result.workspace_dir)
    if result.deployment_card:
        _render_deployment_card(result.deployment_card, result.workspace_dir)

    console.print(
        f"[green]Skipped to fallback in run {result.checkpoint.run_id} "
        f"(status={result.checkpoint.status.value} | slug={result.checkpoint.project_slug}).[/green]"
    )


@app.command("revise")
def revise_cmd(
    run_id: str | None = typer.Argument(
        None, help="Optional run_id in WAITING_HUMAN_APPROVAL or STOPPED_EARLY."
    ),
    instruction: str = typer.Option(
        ...,
        "--instruction",
        "-i",
        help="Revision instruction for Agent 6 (SoftwareCraftAndPublisherAgent).",
    ),
    platform: str | None = typer.Option(
        None,
        "--platform",
        help="Optional deployment platform override: `hf_spaces` or `vercel`.",
    ),
    dry_run: bool | None = typer.Option(
        None,
        "--dry-run/--publish",
        help="Override checkpoint dry-run mode.",
    ),
    notify: bool | None = typer.Option(
        None,
        "--notify/--no-notify",
        help="Send updated Telegram approval card when ready (default: on for non-dry-run).",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Apply operator revision feedback to a paused run and re-verify Quality Gates + UX + CI."""
    _configure_logging(verbose)
    if platform is not None and platform not in {"hf_spaces", "vercel"}:
        console.print("[red]--platform must be either 'hf_spaces' or 'vercel'.[/red]")
        raise typer.Exit(code=2)
    settings = load_settings()
    resolver = ForgeEngine(settings)
    run_dir = resolver.resolve_run_dir(
        run_id,
        preferred_statuses={RunStatus.WAITING_HUMAN_APPROVAL, RunStatus.STOPPED_EARLY},
    )
    cp = RunCheckpoint.load(run_dir / "checkpoint.json")
    eff_dry = cp.dry_run if dry_run is None else dry_run
    should_notify = (not eff_dry) if notify is None else notify
    engine = ForgeEngine(settings, notify_telegram=should_notify)
    with engine.acquire_forge_lock():
        result = engine.revise_run(
            run_dir=run_dir,
            instruction=instruction,
            dry_run=dry_run,
            platform_override=platform,  # type: ignore[arg-type]
        )

    if result.deployment_card:
        _render_deployment_card(result.deployment_card, result.workspace_dir)
    console.print(
        f"[green]Revised run {result.checkpoint.run_id} finished with status={result.checkpoint.status.value}.[/green]"
    )


@app.command("iterate")
def iterate_cmd(
    run_id: str | None = typer.Argument(
        None, help="Optional run_id in WAITING_HUMAN_APPROVAL or STOPPED_EARLY."
    ),
    instruction: str = typer.Option(
        ...,
        "--instruction",
        "-i",
        help="Senior DS Peer Review instruction (extra data, features, or models) for Agent 5.5.",
    ),
    platform: str | None = typer.Option(
        None,
        "--platform",
        help="Optional deployment platform override: `hf_spaces` or `vercel`.",
    ),
    dry_run: bool | None = typer.Option(
        None,
        "--dry-run/--publish",
        help="Override checkpoint dry-run mode.",
    ),
    notify: bool | None = typer.Option(
        None,
        "--notify/--no-notify",
        help="Send updated Telegram approval card when ready (default: on for non-dry-run).",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Execute a human-directed Senior DS Peer Review round (Agent 5.5 + Agent 5 + Agent 6 + Agent 7 UX)."""
    _configure_logging(verbose)
    if platform is not None and platform not in {"hf_spaces", "vercel"}:
        console.print("[red]--platform must be either 'hf_spaces' or 'vercel'.[/red]")
        raise typer.Exit(code=2)
    settings = load_settings()
    resolver = ForgeEngine(settings)
    run_dir = resolver.resolve_run_dir(
        run_id,
        preferred_statuses={RunStatus.WAITING_HUMAN_APPROVAL, RunStatus.STOPPED_EARLY},
    )
    cp = RunCheckpoint.load(run_dir / "checkpoint.json")
    eff_dry = cp.dry_run if dry_run is None else dry_run
    should_notify = (not eff_dry) if notify is None else notify
    engine = ForgeEngine(settings, notify_telegram=should_notify)
    with engine.acquire_forge_lock():
        result = engine.iterate_run(
            run_dir=run_dir,
            instruction=instruction,
            dry_run=dry_run,
            platform_override=platform,  # type: ignore[arg-type]
        )

    if result.deployment_card:
        _render_deployment_card(result.deployment_card, result.workspace_dir)
    console.print(
        f"[green]Iterated run {result.checkpoint.run_id} (peer_review_rounds={result.checkpoint.peer_review_rounds}) "
        f"finished with status={result.checkpoint.status.value}.[/green]"
    )


@app.command("discard")
def discard_cmd(
    run_id: str | None = typer.Argument(
        None, help="Optional run_id to discard (defaults to latest waiting run)."
    ),
    delete_private_repo: bool = typer.Option(
        False,
        "--delete-private-repo",
        help="Also delete the private preview GitHub repository.",
    ),
    notify: bool = typer.Option(
        False,
        "--notify/--no-notify",
        help="Send discard confirmation to Telegram.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Discard a paused run without exposing anything publicly."""
    _configure_logging(verbose)
    settings = load_settings()
    engine = ForgeEngine(settings, notify_telegram=notify)
    with engine.acquire_forge_lock():
        run_dir = engine.resolve_run_dir(
            run_id,
            preferred_statuses={
                RunStatus.WAITING_HUMAN_APPROVAL,
                RunStatus.WAITING_HUMAN_INPUT,
                RunStatus.STOPPED_EARLY,
            },
        )
        cp = engine.discard_run(
            run_dir=run_dir,
            delete_private_repo=delete_private_repo,
            send_telegram_confirmation=notify,
        )
    console.print(
        f"[yellow]Discarded run {cp.run_id} (slug={cp.project_slug}). Nothing exposed publicly.[/yellow]"
    )


@app.command("poll-telegram")
def poll_telegram_cmd(
    watch: bool = typer.Option(
        False,
        "--watch/--once",
        help="Keep polling continuously instead of processing pending updates once.",
    ),
    interval: int = typer.Option(
        15,
        "--interval",
        min=1,
        max=3600,
        help="Seconds between poll cycles when --watch is active.",
    ),
    long_poll: int = typer.Option(
        0,
        "--long-poll",
        min=0,
        max=50,
        help="Telegram getUpdates long-poll timeout in seconds (0 for instant check).",
    ),
    max_cycles: int | None = typer.Option(
        None,
        "--max-cycles",
        min=1,
        help="Optional cap on poll cycles in --watch mode.",
    ),
    dry_run: bool | None = typer.Option(
        None,
        "--dry-run/--live",
        help="Optional override for dry-run mode on `/key` or `/revise`.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Poll Telegram for authorized HITL commands (`/status`, `/key`, `/skip`, `/revise`, `/approve`, `/discard`)."""
    _configure_logging(verbose)
    settings = load_settings()
    engine = ForgeEngine(settings, notify_telegram=True)

    cycles = 0
    try:
        while True:
            cycles += 1
            with engine.acquire_forge_lock():
                outcomes = engine.poll_telegram_once(timeout=long_poll, dry_run=dry_run)
            if outcomes:
                for cmd, _ in outcomes:
                    console.print(f"[green]Processed Telegram command:[/green] {cmd.safe_repr()}")
            elif not watch:
                console.print("[dim]No new authorized Telegram commands.[/dim]")

            if not watch:
                break
            if max_cycles is not None and cycles >= max_cycles:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        console.print("[yellow]Telegram polling stopped by user.[/yellow]")


def _render_data_manifest(manifest) -> None:
    table = Table(title=f"Phase 2 — Open Data Scout (status={manifest.status.value})")
    table.add_column("File", style="bold cyan")
    table.add_column("Source")
    table.add_column("Rows", justify="right")
    table.add_column("Cols", justify="right")
    table.add_column("Encoding")
    table.add_column("SHA-256 (prefix)")

    for vf in manifest.verified_files:
        table.add_row(
            Path(vf.local_path).name,
            vf.source_name[:45],
            f"{vf.row_count:,}",
            str(len(vf.column_names)),
            vf.encoding,
            vf.sha256[:14],
        )
    console.print(table)
    if manifest.human_input_request:
        console.print(
            Panel(
                manifest.human_input_request.instructions,
                title="Paused — WAITING_HUMAN_INPUT",
                border_style="yellow",
            )
        )


def _render_eda_report(report, workspace_dir: Path | None) -> None:
    lines = [
        f"[bold]Workspace:[/bold] {workspace_dir}",
        f"[bold]Processed Dataset:[/bold] {report.processed_dataset_path} ({report.row_count_clean:,} rows x {report.column_count} cols)",
        f"[bold]Temporal Coverage:[/bold] {report.temporal_coverage or 'N/A'}",
        f"[bold]Data Dictionary:[/bold] {report.data_dictionary_path}",
        f"[bold]Schema Tests Passed:[/bold] {'YES' if report.data_schema_tests_passed else 'NO'}",
        "[bold]Top Findings:[/bold]\n  - " + "\n  - ".join(report.preliminary_findings[:4]),
    ]
    console.print(
        Panel(
            "\n".join(lines),
            title="Phase 3 — Data Prep & Honest EDA (03_eda_report.json)",
            border_style="green",
        )
    )


def _render_modeling_result(result) -> None:
    table = Table(
        title=(
            f"Phase 4 — Feature Engineering & Modeling "
            f"(split={result.split_strategy} | repro={'YES' if result.reproducibility_verified else 'NO'})"
        )
    )
    table.add_column("Model", style="bold cyan")
    table.add_column("Role")
    table.add_column("Primary Metric")
    table.add_column("Value", justify="right")
    table.add_column("Secondary Metrics")

    for row in result.comparisons:
        role = "[yellow]Baseline[/yellow]" if row.is_baseline else "Candidate"
        sec = (
            ", ".join(f"{k}={v:.4f}" for k, v in row.secondary_metrics.items())
            if row.secondary_metrics
            else "-"
        )
        table.add_row(
            row.model_name,
            role,
            row.primary_metric_name,
            f"{row.primary_metric_value:.4f}",
            sec[:70],
        )
    console.print(table)
    top_feats = ", ".join(
        f"{item.get('feature', item.get('name', '?'))} ({item.get('importance', '?')})"
        for item in result.top_features_or_shap[:5]
    )
    console.print(
        f"[dim]Best Model:[/dim] {result.best_model_name} ({result.best_model_metric_value:.4f}) "
        f"| [dim]Beats Baseline:[/dim] {'YES' if result.beats_baseline else 'NO'}"
    )
    if top_feats:
        console.print(f"[dim]Top Features / SHAP:[/dim] {top_feats}")


def _render_validation_card(card, workspace_dir: Path | None) -> None:
    border = "green" if card.decision.value == "APPROVE_MODEL" else "yellow"
    lines = [
        f"[bold]Decision:[/bold] {card.decision.value}",
        f"[bold]Leakage Audit Passed:[/bold] {'YES' if card.leakage_audit_passed else 'NO'}",
        f"[bold]Model Card:[/bold] {(workspace_dir / card.model_card_path) if workspace_dir else card.model_card_path}",
        f"[bold]Baseline Summary:[/bold] {card.baseline_comparison_summary}",
        f"[bold]Citizen Impact:[/bold] {card.citizen_impact_translation}",
        "[bold]Limitations:[/bold]\n  - " + "\n  - ".join(card.limitations[:4]),
    ]
    if card.leakage_findings:
        lines.append("[bold]Audit Findings:[/bold]\n  - " + "\n  - ".join(card.leakage_findings[:4]))
    console.print(
        Panel(
            "\n".join(lines),
            title="Phase 5 — Skeptical Senior Review (05_validation_card.json)",
            border_style=border,
        )
    )


def _render_quality_gates_table(gates, *, title: str = "4 Deterministic Quality Gates") -> None:
    table = Table(title=title)
    table.add_column("Gate", style="bold cyan")
    table.add_column("Status")
    table.add_column("Details")
    for gate in gates:
        status = "[green]PASS[/green]" if gate.passed else "[red]FAIL[/red]"
        table.add_row(gate.gate_name, status, gate.details)
    console.print(table)


def _render_deployment_card(card, workspace_dir: Path | None) -> None:
    _render_quality_gates_table(
        card.quality_gates,
        title=f"Phase 6 — 4 Pre-GitHub Quality Gates ({card.target_platform})",
    )
    lines = [
        f"[bold]Project Slug:[/bold] {card.project_slug}",
        f"[bold]Target Platform:[/bold] {card.target_platform}",
        f"[bold]Private GitHub Repo:[/bold] {card.private_github_url or '(dry-run — not pushed)'}",
        f"[bold]Preview App URL:[/bold] {card.preview_app_url or '(dry-run — not deployed)'}",
        "[bold]UX Visual Review (Agent 7):[/bold] "
        + (
            f"{'PASS' if card.ux_review_passed else 'REVISE'} (score={card.ux_score}/10)"
            if card.ux_review_passed is not None
            else "(skipped)"
        ),
        "[bold]GitHub Actions CI (Agent 8):[/bold] "
        + (
            f"{'PASS' if card.ci_passed else 'FAIL'} ({card.ci_conclusion or 'checked'}, fixes={card.ci_fix_attempts}) {card.ci_run_url or ''}".strip()
            if card.ci_passed is not None
            else "(skipped / dry-run)"
        ),
        f"[bold]Launch Kit:[/bold] {(workspace_dir / card.launch_kit_path) if workspace_dir else card.launch_kit_path}",
    ]
    console.print(
        Panel(
            "\n".join(lines),
            title="Phase 6 — Packaging & Preview Deployment (06_deployment_card.json)",
            border_style="green",
        )
    )


def _render_triage(triage, checkpoint_path: Path) -> None:
    table = Table(title="Phase 0 — Weekly Editorial Triage (00_weekly_triage.json)")
    table.add_column("Rank", style="bold")
    table.add_column("DNR ID", style="cyan")
    table.add_column("Topic")
    table.add_column("Comm (40%)", justify="right")
    table.add_column("DS (35%)", justify="right")
    table.add_column("Data (25%)", justify="right")
    table.add_column("Score", justify="right", style="bold green")
    table.add_column("Calc?")

    rows = [("PRIMARY", triage.selected_primary)] + [
        (f"FALLBACK #{idx}", cand) for idx, cand in enumerate(triage.fallback_queue, start=1)
    ]
    for label, cand in rows:
        s = cand.scores
        table.add_row(
            label,
            cand.dnr_id,
            cand.topic[:65],
            f"{s.community_impact:.1f}",
            f"{s.ds_rigor:.1f}",
            f"{s.open_data_viability:.1f}",
            f"{s.composite_score:.2f}",
            "yes" if cand.is_pure_rule_calculator else "no",
        )
    console.print(table)
    console.print(f"[dim]Editorial Summary:[/dim] {triage.editorial_summary}")
    console.print(f"[dim]Checkpoint:[/dim] {checkpoint_path}")


if __name__ == "__main__":
    app()
