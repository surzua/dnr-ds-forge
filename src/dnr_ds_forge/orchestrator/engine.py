"""State-machine orchestrator with atomic checkpointing and Telegram HITL (Layers 1-5)."""

from __future__ import annotations

import contextlib
import html
import logging
import os
import shutil
import tempfile
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from dnr_ds_forge.agents.base import AgentContext
from dnr_ds_forge.agents.business_framing import BusinessFramingAgent
from dnr_ds_forge.agents.ci_guardian import CIGuardianAgent
from dnr_ds_forge.agents.craft_publisher import SoftwareCraftAndPublisherAgent
from dnr_ds_forge.agents.data_alignment import evaluate_data_question_alignment
from dnr_ds_forge.agents.data_prep_eda import DataPrepEDAAgent
from dnr_ds_forge.agents.data_scout import OpenDataScoutAgent
from dnr_ds_forge.agents.feature_modeler import FeatureAndModelingAgent
from dnr_ds_forge.agents.peer_reviewer import (
    PeerReviewRefinementAgent,
    cleanup_workspace_snapshot,
    compute_residual_diagnostics,
    evaluate_peer_review_outcome,
    restore_workspace_snapshot,
    snapshot_workspace,
)
from dnr_ds_forge.agents.skeptical_reviewer import SkepticalSeniorReviewerAgent
from dnr_ds_forge.agents.triage_editor import ChiefDSEditor
from dnr_ds_forge.config import ForgeSettings
from dnr_ds_forge.contracts.dnr_models import DNRHistoryEntry
from dnr_ds_forge.contracts.pipeline_contracts import (
    CIGuardianArtifact,
    DataAlignmentDecision,
    DataManifestArtifact,
    DataManifestStatus,
    DeploymentCardArtifact,
    EDAReportArtifact,
    ModelingResultArtifact,
    PeerReviewReportArtifact,
    PeerReviewRoundRecord,
    ProblemSpecArtifact,
    ReviewerDecision,
    TriagedCandidate,
    ValidationCardArtifact,
    WeeklyTriageArtifact,
)
from dnr_ds_forge.contracts.run_state import (
    PHASE_ORDER,
    PipelinePhase,
    RunCheckpoint,
    RunStatus,
)
from dnr_ds_forge.hitl.telegram_gateway import (
    TelegramCommand,
    TelegramCommandType,
    TelegramGateway,
    format_approval_card,
    format_help_message,
    format_no_viable_data_card,
    format_published_card,
    format_status_card,
    format_waiting_input_card,
)
from dnr_ds_forge.intake.dnr_bridge import DNRBridge, DNRPublishSyncResult
from dnr_ds_forge.llm.router import FreeLLMRouter
from dnr_ds_forge.publishers.github_manager import GitHubRepoInfo, GitHubRepoManager
from dnr_ds_forge.publishers.hf_spaces_deployer import HFSpacesDeployer
from dnr_ds_forge.publishers.vercel_deployer import VercelDeployer
from dnr_ds_forge.sandbox.code_runner import SandboxCodeRunner
from dnr_ds_forge.tools.global_open_data import OpenDataToolkit

logger = logging.getLogger(__name__)


@dataclass
class ForgeRunResult:
    """Structured result returned by ForgeEngine.run()."""

    checkpoint: RunCheckpoint
    checkpoint_path: Path
    run_dir: Path
    workspace_dir: Path | None = None
    triage_artifact: WeeklyTriageArtifact | None = None
    problem_spec: ProblemSpecArtifact | None = None
    data_manifest: DataManifestArtifact | None = None
    eda_report: EDAReportArtifact | None = None
    modeling_result: ModelingResultArtifact | None = None
    validation_card: ValidationCardArtifact | None = None
    peer_review_report: PeerReviewReportArtifact | None = None
    deployment_card: DeploymentCardArtifact | None = None


def _phase_reached(current: PipelinePhase, target: PipelinePhase | None) -> bool:
    if target is None:
        return False
    return PHASE_ORDER.index(current) >= PHASE_ORDER.index(target)


def _upsert_dotenv_secret(env_path: Path, key_name: str, key_value: str) -> None:
    """Safely upsert `KEY="VALUE"` into a local `.env` file atomically with 0600 permissions."""
    if "\n" in key_value or "\r" in key_value:
        raise ValueError("Credential value must be a single line without newlines.")
    existing_lines: list[str] = []
    if env_path.exists():
        existing_lines = env_path.read_text(encoding="utf-8").splitlines()

    escaped_val = key_value.replace("\\", "\\\\").replace('"', '\\"')
    prefix = f"{key_name}="
    new_line = f'{key_name}="{escaped_val}"'
    replaced = False
    updated_lines: list[str] = []
    for line in existing_lines:
        stripped = line.lstrip()
        if stripped.startswith(prefix) or stripped.startswith(f"export {prefix}"):
            if not replaced:
                updated_lines.append(new_line)
                replaced = True
        else:
            updated_lines.append(line)
    if not replaced:
        updated_lines.append(new_line)

    env_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(updated_lines) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(env_path.parent), prefix=".env_", suffix=".tmp")
    try:
        os.chmod(tmp_name, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, env_path)
        os.chmod(env_path, 0o600)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    os.environ[key_name] = key_value


class ForgeEngine:
    """Executes the weekly Data Science pipeline with resumable atomic checkpoints."""

    def __init__(
        self,
        settings: ForgeSettings,
        router: FreeLLMRouter | None = None,
        dnr_bridge: DNRBridge | None = None,
        open_data_toolkit: OpenDataToolkit | None = None,
        install_sandbox_deps: bool = True,
        code_runner_factory: Callable[[Path], SandboxCodeRunner] | None = None,
        github_manager: GitHubRepoManager | None = None,
        hf_deployer: HFSpacesDeployer | None = None,
        vercel_deployer: VercelDeployer | None = None,
        enable_ux_review: bool = True,
        enable_ci_guardian: bool = True,
        enable_peer_review: bool | None = None,
        telegram_gateway: TelegramGateway | None = None,
        notify_telegram: bool = False,
    ) -> None:
        self.settings = settings
        self.router = router or FreeLLMRouter(settings)
        self.dnr_bridge = dnr_bridge or DNRBridge(settings)
        self.open_data_toolkit = open_data_toolkit
        self.install_sandbox_deps = install_sandbox_deps
        self.code_runner_factory = code_runner_factory
        self.github_manager = github_manager
        self.hf_deployer = hf_deployer
        self.vercel_deployer = vercel_deployer
        self.enable_ux_review = enable_ux_review
        self.enable_ci_guardian = enable_ci_guardian
        self.enable_peer_review = (
            self.settings.forge.peer_review.enabled
            if enable_peer_review is None
            else enable_peer_review
        )
        self.telegram_gateway = telegram_gateway
        self.notify_telegram = notify_telegram or (telegram_gateway is not None)

    @contextlib.contextmanager
    def acquire_forge_lock(self) -> Iterator[None]:
        """Acquire exclusive file lock (`runs/.forge.lock`) to prevent cron vs poll-telegram races."""
        self.settings.runs_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.settings.runs_dir / ".forge.lock"
        with lock_path.open("a+", encoding="utf-8") as handle:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def cleanup_stale_workspace_venvs(self, *, max_age_days: int = 14) -> list[Path]:
        """Delete `.venv` folders inside discarded or stale workspaces to reclaim disk space."""
        ws_root = self.settings.workspaces_dir
        if not ws_root.exists():
            return []
        cutoff = datetime.now(UTC) - timedelta(days=max(1, max_age_days))
        removed: list[Path] = []
        active_ws_dirs: set[Path] = set()
        for _, cp in self.list_runs():
            if cp.status in {
                RunStatus.RUNNING,
                RunStatus.WAITING_HUMAN_INPUT,
                RunStatus.WAITING_HUMAN_APPROVAL,
            } and cp.workspace_dir:
                active_ws_dirs.add(Path(cp.workspace_dir).resolve())

        for venv_dir in ws_root.rglob(".venv"):
            if not venv_dir.is_dir():
                continue
            parent_ws = venv_dir.parent.resolve()
            if parent_ws in active_ws_dirs:
                continue
            mtime = datetime.fromtimestamp(venv_dir.stat().st_mtime, tz=UTC)
            if mtime < cutoff:
                shutil.rmtree(venv_dir, ignore_errors=True)
                removed.append(venv_dir)
        return removed

    def _allocate_workspace_dir(self, run_id: str, project_slug: str) -> Path:
        """Allocate an isolated per-run workspace directory `workspaces/<run_id>/<project_slug>`."""
        return (self.settings.workspaces_dir / run_id / project_slug).resolve()

    def _resolve_workspace_dir(self, checkpoint: RunCheckpoint, project_slug: str) -> Path:
        """Resolve workspace directory from checkpoint (with backward-compatible legacy fallback)."""
        if checkpoint.workspace_dir:
            candidate = Path(checkpoint.workspace_dir).resolve()
            if candidate.exists():
                return candidate
        isolated = self._allocate_workspace_dir(checkpoint.run_id, project_slug)
        if isolated.exists():
            return isolated
        legacy = (self.settings.workspaces_dir / project_slug).resolve()
        if legacy.exists():
            return legacy
        return isolated

    def run(
        self,
        *,
        window_days: int | None = None,
        stop_after: PipelinePhase | None = PipelinePhase.PACKAGING,
        dry_run: bool = False,
        run_id: str | None = None,
        reference_time_utc: datetime | None = None,
        history_path_override: Path | None = None,
        platform_override: Literal["hf_spaces", "vercel"] | None = None,
    ) -> ForgeRunResult:
        effective_window = (
            window_days
            if window_days is not None
            else self.settings.forge.intake.default_window_days
        )
        effective_run_id = run_id or self._generate_run_id()
        run_dir = self.settings.runs_dir / effective_run_id
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = run_dir / "checkpoint.json"

        checkpoint = RunCheckpoint(
            run_id=effective_run_id,
            window_days=effective_window,
            dry_run=dry_run,
            status=RunStatus.RUNNING,
            current_phase=PipelinePhase.INTAKE,
        )
        checkpoint.save_atomic(checkpoint_path)

        ctx = AgentContext(
            run_id=effective_run_id,
            run_dir=run_dir,
            artifacts_dir=artifacts_dir,
            settings=self.settings,
            router=self.router,
            checkpoint=checkpoint,
        )

        triage_artifact: WeeklyTriageArtifact | None = None
        problem_spec: ProblemSpecArtifact | None = None
        data_manifest: DataManifestArtifact | None = None
        eda_report: EDAReportArtifact | None = None
        workspace_dir: Path | None = None

        try:
            # ------------------------------------------------------------------
            # Phases 0-2: INTAKE -> TRIAGE -> FRAMING -> DATA_SCOUT
            # With automatic fallback queue AND automatic 30-day window expansion
            # when the initial 7-day window yields only UNVIABLE candidates.
            # ------------------------------------------------------------------
            window_schedule: list[int] = [effective_window]
            if effective_window < 30:
                window_schedule.append(30)

            found_viable_candidate = False
            last_unviable_reason = (
                "All triaged candidates failed the Open Data Gate / Gate 2.5 (UNVIABLE). "
                "Zero synthetic or misaligned projects published."
            )

            for win_idx, candidate_window in enumerate(window_schedule):
                if win_idx > 0:
                    logger.warning(
                        "Window=%dd yielded no viable open-data candidates (skipped=%s); "
                        "expanding DNR intake window to %dd.",
                        window_schedule[win_idx - 1],
                        checkpoint.skipped_dnr_ids,
                        candidate_window,
                    )
                    checkpoint.window_days = candidate_window
                    checkpoint.save_atomic(checkpoint_path)

                candidates, window_start, window_end = self.dnr_bridge.fetch_candidates(
                    window_days=candidate_window,
                    reference_time_utc=reference_time_utc,
                    exclude_ids=set(checkpoint.skipped_dnr_ids),
                    history_path_override=history_path_override,
                )
                if not candidates:
                    if win_idx + 1 < len(window_schedule):
                        continue
                    if win_idx == 0:
                        checkpoint.status = RunStatus.NO_VIABLE_DATA
                        checkpoint.last_error = (
                            f"No accepted & unpublished DNR opportunities found in the last {candidate_window} days."
                        )
                        checkpoint.save_atomic(checkpoint_path)
                        if not dry_run:
                            self._maybe_notify_telegram(
                                format_no_viable_data_card(
                                    checkpoint,
                                    attempted_dnr_ids=list(checkpoint.skipped_dnr_ids),
                                    reason=checkpoint.last_error,
                                )
                            )
                        return ForgeRunResult(
                            checkpoint=checkpoint,
                            checkpoint_path=checkpoint_path,
                            run_dir=run_dir,
                            triage_artifact=triage_artifact,
                        )
                    break

                checkpoint.mark_phase_completed(PipelinePhase.INTAKE)
                checkpoint.current_phase = PipelinePhase.TRIAGE
                checkpoint.save_atomic(checkpoint_path)

                if _phase_reached(PipelinePhase.INTAKE, stop_after):
                    checkpoint.status = RunStatus.STOPPED_EARLY
                    checkpoint.save_atomic(checkpoint_path)
                    return ForgeRunResult(
                        checkpoint=checkpoint,
                        checkpoint_path=checkpoint_path,
                        run_dir=run_dir,
                    )

                # Phase 0: TRIAGE (Agent 0: ChiefDSEditor)
                editor = ChiefDSEditor(ctx)
                triage_artifact, triage_path = editor.run(
                    candidates=candidates,
                    window_start_utc=window_start,
                    window_end_utc=window_end,
                    enable_source_probe=(not dry_run and self.open_data_toolkit is None),
                )

                min_score = self.settings.forge.triage.min_composite_score
                if not triage_artifact.passes_gate(min_composite_score=min_score):
                    last_unviable_reason = (
                        f"Weekly triage gate failed ({candidate_window}d): primary candidate "
                        f"'{triage_artifact.selected_primary.dnr_id}' scored "
                        f"{triage_artifact.selected_primary.scores.composite_score:.2f} "
                        f"(min={min_score}, is_pure_rule_calculator="
                        f"{triage_artifact.selected_primary.is_pure_rule_calculator})."
                    )
                    for c in candidates:
                        if c.id not in checkpoint.skipped_dnr_ids:
                            checkpoint.skipped_dnr_ids.append(c.id)
                    checkpoint.save_atomic(checkpoint_path)
                    if win_idx + 1 < len(window_schedule):
                        continue
                    break

                checkpoint.active_dnr_id = triage_artifact.selected_primary.dnr_id
                checkpoint.fallback_dnr_ids = [c.dnr_id for c in triage_artifact.fallback_queue]
                checkpoint.mark_phase_completed(PipelinePhase.TRIAGE, artifact_path=triage_path)
                checkpoint.current_phase = PipelinePhase.FRAMING
                checkpoint.save_atomic(checkpoint_path)

                if _phase_reached(PipelinePhase.TRIAGE, stop_after):
                    checkpoint.status = RunStatus.STOPPED_EARLY
                    checkpoint.save_atomic(checkpoint_path)
                    return ForgeRunResult(
                        checkpoint=checkpoint,
                        checkpoint_path=checkpoint_path,
                        run_dir=run_dir,
                        triage_artifact=triage_artifact,
                    )

                # Phases 1-2: FRAMING -> DATA_SCOUT (with automatic fallback on UNVIABLE)
                candidates_by_id: dict[str, DNRHistoryEntry] = {c.id: c for c in candidates}
                ordered_triaged: list[TriagedCandidate] = [
                    triage_artifact.selected_primary,
                    *triage_artifact.fallback_queue,
                ]
                queued_ids = {c.dnr_id for c in ordered_triaged}
                emergency_rescue = sorted(
                    [
                        c
                        for c in triage_artifact.rejected_candidates
                        if c.dnr_id in candidates_by_id
                        and c.dnr_id not in queued_ids
                        and c.candidate_open_data_sources
                        and c.scores.open_data_viability >= 3.0
                    ],
                    key=lambda c: (
                        c.scores.open_data_viability,
                        c.scores.community_impact,
                        c.scores.composite_score,
                    ),
                    reverse=True,
                )[:2]
                ordered_triaged.extend(emergency_rescue)

                for idx, triaged_candidate in enumerate(ordered_triaged):
                    selected_entry = candidates_by_id[triaged_candidate.dnr_id]
                    if idx == 0:
                        remaining_fallbacks = [c.dnr_id for c in triage_artifact.fallback_queue]
                    else:
                        remaining_fallbacks = [c.dnr_id for c in ordered_triaged[idx + 1 :]]
                    checkpoint.active_dnr_id = triaged_candidate.dnr_id
                    checkpoint.fallback_dnr_ids = remaining_fallbacks
                    checkpoint.current_phase = PipelinePhase.FRAMING
                    checkpoint.save_atomic(checkpoint_path)

                    framing_agent = BusinessFramingAgent(ctx)
                    problem_spec, framing_path = framing_agent.run(
                        entry=selected_entry,
                        triaged=triaged_candidate,
                    )

                    checkpoint.project_slug = problem_spec.project_slug
                    workspace_dir = self._allocate_workspace_dir(
                        checkpoint.run_id, problem_spec.project_slug
                    )
                    checkpoint.workspace_dir = str(workspace_dir)
                    checkpoint.mark_phase_completed(PipelinePhase.FRAMING, artifact_path=framing_path)
                    checkpoint.current_phase = PipelinePhase.DATA_SCOUT
                    checkpoint.save_atomic(checkpoint_path)

                    if _phase_reached(PipelinePhase.FRAMING, stop_after):
                        checkpoint.status = RunStatus.STOPPED_EARLY
                        checkpoint.save_atomic(checkpoint_path)
                        return ForgeRunResult(
                            checkpoint=checkpoint,
                            checkpoint_path=checkpoint_path,
                            run_dir=run_dir,
                            workspace_dir=workspace_dir,
                            triage_artifact=triage_artifact,
                            problem_spec=problem_spec,
                        )

                    scout_agent = OpenDataScoutAgent(ctx)
                    data_manifest, manifest_path = scout_agent.run(
                        problem_spec=problem_spec,
                        dnr_entry=selected_entry,
                        workspace_dir=workspace_dir,
                        toolkit=self.open_data_toolkit,
                    )

                    if data_manifest.status == DataManifestStatus.READY:
                        problem_spec, data_manifest, framing_path, manifest_path = (
                            self._apply_gate_25_alignment(
                                ctx=ctx,
                                workspace_dir=workspace_dir,
                                problem_spec=problem_spec,
                                data_manifest=data_manifest,
                                framing_path=framing_path,
                                manifest_path=manifest_path,
                                dnr_entry=selected_entry,
                            )
                        )

                    if data_manifest.status == DataManifestStatus.READY:
                        checkpoint.mark_phase_completed(
                            PipelinePhase.FRAMING, artifact_path=framing_path
                        )
                        checkpoint.mark_phase_completed(
                            PipelinePhase.DATA_SCOUT, artifact_path=manifest_path
                        )
                        checkpoint.current_phase = PipelinePhase.DATA_PREP
                        checkpoint.pending_human_prompt = None
                        checkpoint.save_atomic(checkpoint_path)
                        found_viable_candidate = True
                        break

                    if data_manifest.status == DataManifestStatus.WAITING_HUMAN_INPUT:
                        checkpoint.status = RunStatus.WAITING_HUMAN_INPUT
                        checkpoint.current_phase = PipelinePhase.DATA_SCOUT
                        checkpoint.artifact_paths[PipelinePhase.DATA_SCOUT.value] = str(manifest_path)
                        checkpoint.pending_human_prompt = (
                            data_manifest.human_input_request.instructions
                            if data_manifest.human_input_request
                            else "Open data source requires credentials. Reply /key NAME=VALUE or /skip."
                        )
                        checkpoint.save_atomic(checkpoint_path)
                        if not dry_run:
                            self._maybe_notify_telegram(
                                format_waiting_input_card(checkpoint, problem_spec, data_manifest)
                            )
                        return ForgeRunResult(
                            checkpoint=checkpoint,
                            checkpoint_path=checkpoint_path,
                            run_dir=run_dir,
                            workspace_dir=workspace_dir,
                            triage_artifact=triage_artifact,
                            problem_spec=problem_spec,
                            data_manifest=data_manifest,
                        )

                    # UNVIABLE -> skip candidate and try next fallback in queue
                    if triaged_candidate.dnr_id not in checkpoint.skipped_dnr_ids:
                        checkpoint.skipped_dnr_ids.append(triaged_candidate.dnr_id)
                    if PipelinePhase.FRAMING in checkpoint.completed_phases:
                        checkpoint.completed_phases.remove(PipelinePhase.FRAMING)
                    if data_manifest.alignment_report and data_manifest.alignment_report.reasons:
                        last_unviable_reason = "; ".join(
                            data_manifest.alignment_report.reasons[:2]
                        )
                    logger.warning(
                        "Candidate '%s' (%s) had UNVIABLE open data; remaining fallbacks=%s",
                        triaged_candidate.dnr_id,
                        problem_spec.project_slug,
                        remaining_fallbacks,
                    )
                    checkpoint.save_atomic(checkpoint_path)

                if found_viable_candidate:
                    break

            if not found_viable_candidate:
                checkpoint.status = RunStatus.NO_VIABLE_DATA
                checkpoint.last_error = last_unviable_reason
                checkpoint.save_atomic(checkpoint_path)
                if not dry_run:
                    self._maybe_notify_telegram(
                        format_no_viable_data_card(
                            checkpoint,
                            attempted_dnr_ids=list(checkpoint.skipped_dnr_ids),
                            reason=last_unviable_reason,
                        )
                    )
                return ForgeRunResult(
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                    run_dir=run_dir,
                    workspace_dir=workspace_dir,
                    triage_artifact=triage_artifact,
                    problem_spec=problem_spec,
                    data_manifest=data_manifest,
                )

            assert problem_spec is not None and data_manifest is not None and workspace_dir is not None

            if _phase_reached(PipelinePhase.DATA_SCOUT, stop_after):
                checkpoint.status = RunStatus.STOPPED_EARLY
                checkpoint.save_atomic(checkpoint_path)
                return ForgeRunResult(
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                    run_dir=run_dir,
                    workspace_dir=workspace_dir,
                    triage_artifact=triage_artifact,
                    problem_spec=problem_spec,
                    data_manifest=data_manifest,
                )

            # ------------------------------------------------------------------
            # Phase 3: DATA_PREP & EDA (Agent 3: DataPrepEDAAgent)
            # ------------------------------------------------------------------
            custom_runner = (
                self.code_runner_factory(workspace_dir) if self.code_runner_factory else None
            )
            prep_agent = DataPrepEDAAgent(ctx)
            eda_report, eda_path = prep_agent.run(
                problem_spec=problem_spec,
                data_manifest=data_manifest,
                workspace_dir=workspace_dir,
                code_runner=custom_runner,
                install_deps=self.install_sandbox_deps,
            )

            checkpoint.mark_phase_completed(PipelinePhase.DATA_PREP, artifact_path=eda_path)
            checkpoint.current_phase = PipelinePhase.MODELING
            checkpoint.save_atomic(checkpoint_path)

            if _phase_reached(PipelinePhase.DATA_PREP, stop_after):
                checkpoint.status = RunStatus.STOPPED_EARLY
                checkpoint.save_atomic(checkpoint_path)
                return ForgeRunResult(
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                    run_dir=run_dir,
                    workspace_dir=workspace_dir,
                    triage_artifact=triage_artifact,
                    problem_spec=problem_spec,
                    data_manifest=data_manifest,
                    eda_report=eda_report,
                )

            # ------------------------------------------------------------------
            # Phases 4-5: MODELING <-> SKEPTICAL VALIDATION (with retry & pivot)
            # ------------------------------------------------------------------
            modeling_result, validation_card, stopped_at_modeling = (
                self._run_modeling_and_validation(
                    ctx=ctx,
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                    problem_spec=problem_spec,
                    eda_report=eda_report,
                    workspace_dir=workspace_dir,
                    stop_after=stop_after,
                    code_runner=custom_runner,
                )
            )
            if stopped_at_modeling or _phase_reached(PipelinePhase.VALIDATION, stop_after):
                checkpoint.status = RunStatus.STOPPED_EARLY
                checkpoint.save_atomic(checkpoint_path)
                return ForgeRunResult(
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                    run_dir=run_dir,
                    workspace_dir=workspace_dir,
                    triage_artifact=triage_artifact,
                    problem_spec=problem_spec,
                    data_manifest=data_manifest,
                    eda_report=eda_report,
                    modeling_result=modeling_result,
                    validation_card=validation_card,
                )

            assert validation_card is not None
            # ------------------------------------------------------------------
            # Phase 6: PACKAGING, 4 QUALITY GATES, PRIVATE PREVIEW + PEER REVIEW
            # ------------------------------------------------------------------
            run_auto_pr = bool(self.enable_peer_review and self.settings.forge.peer_review.min_rounds >= 1)
            deployment_card = self._run_packaging(
                ctx=ctx,
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
                eda_report=eda_report,
                modeling_result=modeling_result,
                validation_card=validation_card,
                workspace_dir=workspace_dir,
                dry_run=dry_run,
                platform_override=platform_override,
                code_runner=custom_runner,
                defer_hitl_notification=run_auto_pr,
            )
            peer_review_report: PeerReviewReportArtifact | None = None
            if run_auto_pr:
                (
                    data_manifest,
                    eda_report,
                    modeling_result,
                    validation_card,
                    deployment_card,
                    peer_review_report,
                ) = self._run_peer_review_rounds(
                    ctx=ctx,
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                    problem_spec=problem_spec,
                    data_manifest=data_manifest,
                    eda_report=eda_report,
                    modeling_result=modeling_result,
                    validation_card=validation_card,
                    deployment_card=deployment_card,
                    workspace_dir=workspace_dir,
                    dry_run=dry_run,
                    platform_override=platform_override,
                    code_runner=custom_runner,
                )
            return ForgeRunResult(
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                workspace_dir=workspace_dir,
                triage_artifact=triage_artifact,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
                eda_report=eda_report,
                modeling_result=modeling_result,
                validation_card=validation_card,
                peer_review_report=peer_review_report,
                deployment_card=deployment_card,
            )

        except Exception as exc:
            if checkpoint.status not in {RunStatus.FAILED, RunStatus.WAITING_HUMAN_INPUT}:
                checkpoint.status = RunStatus.FAILED
                checkpoint.last_error = f"{type(exc).__name__}: {exc}"
                checkpoint.save_atomic(checkpoint_path)
            raise

    def skip_waiting_candidate(
        self,
        *,
        run_dir: Path,
        stop_after: PipelinePhase = PipelinePhase.DATA_PREP,
        history_path_override: Path | None = None,
    ) -> ForgeRunResult:
        """Resume a run paused in WAITING_HUMAN_INPUT by skipping to the next fallback candidate."""
        checkpoint_path = run_dir / "checkpoint.json"
        artifacts_dir = run_dir / "artifacts"
        checkpoint = RunCheckpoint.load(checkpoint_path)

        if checkpoint.status != RunStatus.WAITING_HUMAN_INPUT:
            raise ValueError(
                f"Run {checkpoint.run_id} is not in WAITING_HUMAN_INPUT (status={checkpoint.status.value})."
            )
        if not checkpoint.fallback_dnr_ids:
            checkpoint.status = RunStatus.FAILED
            checkpoint.last_error = "No fallback candidates left to skip to."
            checkpoint.save_atomic(checkpoint_path)
            raise ValueError(checkpoint.last_error)

        triage_artifact = WeeklyTriageArtifact.model_validate_json(
            (artifacts_dir / "00_weekly_triage.json").read_text(encoding="utf-8")
        )
        if checkpoint.active_dnr_id and checkpoint.active_dnr_id not in checkpoint.skipped_dnr_ids:
            checkpoint.skipped_dnr_ids.append(checkpoint.active_dnr_id)

        next_dnr_id = checkpoint.fallback_dnr_ids[0]
        remaining_fallbacks = checkpoint.fallback_dnr_ids[1:]

        triaged_by_id = {
            c.dnr_id: c for c in [triage_artifact.selected_primary, *triage_artifact.fallback_queue]
        }
        next_triaged = triaged_by_id[next_dnr_id]

        # Re-load full DNR entry from history
        entries = self.dnr_bridge.load_all_entries(history_path_override=history_path_override)
        entries_by_id = {e.id: e for e in entries}
        if next_dnr_id not in entries_by_id:
            raise ValueError(f"Fallback DNR ID '{next_dnr_id}' not found in DNR history.")
        next_entry = entries_by_id[next_dnr_id]

        checkpoint.status = RunStatus.RUNNING
        checkpoint.active_dnr_id = next_dnr_id
        checkpoint.fallback_dnr_ids = remaining_fallbacks
        checkpoint.pending_human_prompt = None
        if PipelinePhase.FRAMING in checkpoint.completed_phases:
            checkpoint.completed_phases.remove(PipelinePhase.FRAMING)
        if PipelinePhase.DATA_SCOUT in checkpoint.completed_phases:
            checkpoint.completed_phases.remove(PipelinePhase.DATA_SCOUT)
        checkpoint.current_phase = PipelinePhase.FRAMING
        checkpoint.save_atomic(checkpoint_path)

        ctx = AgentContext(
            run_id=checkpoint.run_id,
            run_dir=run_dir,
            artifacts_dir=artifacts_dir,
            settings=self.settings,
            router=self.router,
            checkpoint=checkpoint,
        )

        framing_agent = BusinessFramingAgent(ctx)
        problem_spec, framing_path = framing_agent.run(entry=next_entry, triaged=next_triaged)
        checkpoint.project_slug = problem_spec.project_slug
        workspace_dir = self._allocate_workspace_dir(
            checkpoint.run_id, problem_spec.project_slug
        )
        checkpoint.workspace_dir = str(workspace_dir)
        checkpoint.mark_phase_completed(PipelinePhase.FRAMING, artifact_path=framing_path)
        checkpoint.current_phase = PipelinePhase.DATA_SCOUT
        checkpoint.save_atomic(checkpoint_path)

        if _phase_reached(PipelinePhase.FRAMING, stop_after):
            checkpoint.status = RunStatus.STOPPED_EARLY
            checkpoint.save_atomic(checkpoint_path)
            return ForgeRunResult(
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                workspace_dir=workspace_dir,
                triage_artifact=triage_artifact,
                problem_spec=problem_spec,
            )

        scout_agent = OpenDataScoutAgent(ctx)
        data_manifest, manifest_path = scout_agent.run(
            problem_spec=problem_spec,
            dnr_entry=next_entry,
            workspace_dir=workspace_dir,
            toolkit=self.open_data_toolkit,
        )
        if data_manifest.status == DataManifestStatus.READY:
            problem_spec, data_manifest, framing_path, manifest_path = (
                self._apply_gate_25_alignment(
                    ctx=ctx,
                    workspace_dir=workspace_dir,
                    problem_spec=problem_spec,
                    data_manifest=data_manifest,
                    framing_path=framing_path,
                    manifest_path=manifest_path,
                    dnr_entry=next_entry,
                )
            )
            checkpoint.mark_phase_completed(PipelinePhase.FRAMING, artifact_path=framing_path)
        if data_manifest.status != DataManifestStatus.READY:
            checkpoint.status = (
                RunStatus.WAITING_HUMAN_INPUT
                if data_manifest.status == DataManifestStatus.WAITING_HUMAN_INPUT
                else RunStatus.FAILED
            )
            checkpoint.artifact_paths[PipelinePhase.DATA_SCOUT.value] = str(manifest_path)
            if data_manifest.human_input_request:
                checkpoint.pending_human_prompt = data_manifest.human_input_request.instructions
            checkpoint.save_atomic(checkpoint_path)
            if (
                checkpoint.status == RunStatus.WAITING_HUMAN_INPUT
                and not checkpoint.dry_run
            ):
                self._maybe_notify_telegram(
                    format_waiting_input_card(checkpoint, problem_spec, data_manifest)
                )
            return ForgeRunResult(
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                workspace_dir=workspace_dir,
                triage_artifact=triage_artifact,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
            )

        checkpoint.mark_phase_completed(PipelinePhase.DATA_SCOUT, artifact_path=manifest_path)
        checkpoint.current_phase = PipelinePhase.DATA_PREP
        checkpoint.save_atomic(checkpoint_path)

        if _phase_reached(PipelinePhase.DATA_SCOUT, stop_after):
            checkpoint.status = RunStatus.STOPPED_EARLY
            checkpoint.save_atomic(checkpoint_path)
            return ForgeRunResult(
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                workspace_dir=workspace_dir,
                triage_artifact=triage_artifact,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
            )

        custom_runner = (
            self.code_runner_factory(workspace_dir) if self.code_runner_factory else None
        )
        prep_agent = DataPrepEDAAgent(ctx)
        eda_report, eda_path = prep_agent.run(
            problem_spec=problem_spec,
            data_manifest=data_manifest,
            workspace_dir=workspace_dir,
            code_runner=custom_runner,
            install_deps=self.install_sandbox_deps,
        )
        checkpoint.mark_phase_completed(PipelinePhase.DATA_PREP, artifact_path=eda_path)
        checkpoint.current_phase = PipelinePhase.MODELING
        checkpoint.save_atomic(checkpoint_path)

        if _phase_reached(PipelinePhase.DATA_PREP, stop_after):
            checkpoint.status = RunStatus.STOPPED_EARLY
            checkpoint.save_atomic(checkpoint_path)
            return ForgeRunResult(
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                workspace_dir=workspace_dir,
                triage_artifact=triage_artifact,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
                eda_report=eda_report,
            )

        modeling_result, validation_card, stopped_at_modeling = self._run_modeling_and_validation(
            ctx=ctx,
            checkpoint=checkpoint,
            checkpoint_path=checkpoint_path,
            problem_spec=problem_spec,
            eda_report=eda_report,
            workspace_dir=workspace_dir,
            stop_after=stop_after,
            code_runner=custom_runner,
        )
        if stopped_at_modeling or _phase_reached(PipelinePhase.VALIDATION, stop_after):
            checkpoint.status = RunStatus.STOPPED_EARLY
            checkpoint.save_atomic(checkpoint_path)
            return ForgeRunResult(
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                workspace_dir=workspace_dir,
                triage_artifact=triage_artifact,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
                eda_report=eda_report,
                modeling_result=modeling_result,
                validation_card=validation_card,
            )

        assert validation_card is not None
        run_auto_pr = bool(self.enable_peer_review and self.settings.forge.peer_review.min_rounds >= 1)
        deployment_card = self._run_packaging(
            ctx=ctx,
            checkpoint=checkpoint,
            checkpoint_path=checkpoint_path,
            problem_spec=problem_spec,
            data_manifest=data_manifest,
            eda_report=eda_report,
            modeling_result=modeling_result,
            validation_card=validation_card,
            workspace_dir=workspace_dir,
            dry_run=checkpoint.dry_run,
            code_runner=custom_runner,
            defer_hitl_notification=run_auto_pr,
        )
        peer_review_report: PeerReviewReportArtifact | None = None
        if run_auto_pr:
            (
                data_manifest,
                eda_report,
                modeling_result,
                validation_card,
                deployment_card,
                peer_review_report,
            ) = self._run_peer_review_rounds(
                ctx=ctx,
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
                eda_report=eda_report,
                modeling_result=modeling_result,
                validation_card=validation_card,
                deployment_card=deployment_card,
                workspace_dir=workspace_dir,
                dry_run=checkpoint.dry_run,
                code_runner=custom_runner,
            )
        return ForgeRunResult(
            checkpoint=checkpoint,
            checkpoint_path=checkpoint_path,
            run_dir=run_dir,
            workspace_dir=workspace_dir,
            triage_artifact=triage_artifact,
            problem_spec=problem_spec,
            data_manifest=data_manifest,
            eda_report=eda_report,
            modeling_result=modeling_result,
            validation_card=validation_card,
            peer_review_report=peer_review_report,
            deployment_card=deployment_card,
        )

    def _apply_gate_25_alignment(
        self,
        *,
        ctx: AgentContext,
        workspace_dir: Path,
        problem_spec: ProblemSpecArtifact,
        data_manifest: DataManifestArtifact,
        framing_path: Path,
        manifest_path: Path,
        dnr_entry: DNRHistoryEntry | None = None,
    ) -> tuple[ProblemSpecArtifact, DataManifestArtifact, Path, Path]:
        """Gate 2.5: Audit data-to-question alignment; reframe spec or mark UNVIABLE if mismatched."""
        alignment = evaluate_data_question_alignment(
            workspace_dir=workspace_dir,
            problem_spec=problem_spec,
            data_manifest=data_manifest,
            dnr_entry=dnr_entry,
        )
        logger.info(
            "Gate 2.5 alignment for '%s': decision=%s grain=%s chile_rows=%d latest_year=%s",
            problem_spec.project_slug,
            alignment.decision.value,
            alignment.detected_grain.value,
            alignment.chile_row_count,
            alignment.chile_latest_year,
        )

        updated_spec = problem_spec
        updated_framing_path = framing_path
        updated_manifest = data_manifest.model_copy(update={"alignment_report": alignment})

        if alignment.decision == DataAlignmentDecision.UNVIABLE_DOMAIN_MISMATCH:
            reason_text = "; ".join(alignment.reasons)
            updated_manifest = updated_manifest.model_copy(
                update={
                    "status": DataManifestStatus.UNVIABLE,
                    "notes": f"[Gate 2.5 UNVIABLE_DOMAIN_MISMATCH] {reason_text} | {data_manifest.notes}".strip(),
                }
            )
        elif alignment.decision == DataAlignmentDecision.REFRAME_AS_BENCHMARK:
            framing_agent = BusinessFramingAgent(ctx)
            updated_spec, updated_framing_path = framing_agent.reframe_from_verified_data(
                problem_spec=problem_spec,
                data_manifest=updated_manifest,
                alignment_report=alignment,
            )
            alignment = alignment.model_copy(update={"reframed": True})
            updated_manifest = updated_manifest.model_copy(update={"alignment_report": alignment})

        # Persist updated manifest in both run artifacts and workspace
        manifest_json = updated_manifest.model_dump_json(indent=2)
        manifest_path.write_text(manifest_json, encoding="utf-8")
        ws_manifest = workspace_dir / "data" / "02_data_manifest.json"
        if ws_manifest.parent.exists():
            ws_manifest.write_text(manifest_json, encoding="utf-8")

        return updated_spec, updated_manifest, updated_framing_path, manifest_path

    def _run_modeling_and_validation(
        self,
        *,
        ctx: AgentContext,
        checkpoint: RunCheckpoint,
        checkpoint_path: Path,
        problem_spec: ProblemSpecArtifact,
        eda_report: EDAReportArtifact,
        workspace_dir: Path,
        stop_after: PipelinePhase | None,
        code_runner: SandboxCodeRunner | None = None,
    ) -> tuple[ModelingResultArtifact, ValidationCardArtifact | None, bool]:
        """Run Agent 4 <-> Agent 5 with bounded retries (max 2) and statistical-insight pivot."""
        max_retries = self.settings.forge.modeling.max_review_retries
        modeling_attempt = 1
        reviewer_feedback: ValidationCardArtifact | None = None
        pivot_mode = False
        already_pivoted = False

        while True:
            checkpoint.current_phase = PipelinePhase.MODELING
            checkpoint.save_atomic(checkpoint_path)

            modeler = FeatureAndModelingAgent(ctx)
            modeling_result, modeling_path = modeler.run(
                problem_spec=problem_spec,
                eda_report=eda_report,
                workspace_dir=workspace_dir,
                code_runner=code_runner,
                install_deps=self.install_sandbox_deps,
                reviewer_feedback=reviewer_feedback,
                pivot_to_statistical_insight=pivot_mode,
                iteration=modeling_attempt,
            )

            checkpoint.modeling_iterations = modeling_attempt
            checkpoint.pivoted_to_statistical_insight = already_pivoted or pivot_mode
            checkpoint.mark_phase_completed(PipelinePhase.MODELING, artifact_path=modeling_path)
            checkpoint.current_phase = PipelinePhase.VALIDATION
            checkpoint.save_atomic(checkpoint_path)

            if stop_after == PipelinePhase.MODELING:
                return modeling_result, None, True

            reviewer = SkepticalSeniorReviewerAgent(ctx)
            validation_card, validation_path = reviewer.run(
                problem_spec=problem_spec,
                eda_report=eda_report,
                modeling_result=modeling_result,
                workspace_dir=workspace_dir,
                modeling_attempt=modeling_attempt,
                already_pivoted=(already_pivoted or pivot_mode),
            )

            if validation_card.decision == ReviewerDecision.APPROVE_MODEL:
                if not validation_card.leakage_audit_passed:
                    checkpoint.status = RunStatus.FAILED
                    checkpoint.last_error = (
                        "Validation gate inconsistent: APPROVE_MODEL returned with leakage_audit_passed=False."
                    )
                    checkpoint.save_atomic(checkpoint_path)
                    raise ValueError(checkpoint.last_error)

                checkpoint.mark_phase_completed(
                    PipelinePhase.VALIDATION, artifact_path=validation_path
                )
                checkpoint.current_phase = PipelinePhase.PACKAGING
                checkpoint.save_atomic(checkpoint_path)
                return modeling_result, validation_card, False

            if (
                validation_card.decision == ReviewerDecision.RETRY_MODELING
                and modeling_attempt <= max_retries
            ):
                logger.warning(
                    "SkepticalSeniorReviewer requested RETRY_MODELING (attempt %d/%d): %s",
                    modeling_attempt,
                    max_retries + 1,
                    validation_card.retry_instructions or validation_card.leakage_findings,
                )
                reviewer_feedback = validation_card
                modeling_attempt += 1
                continue

            if (
                validation_card.decision == ReviewerDecision.PIVOT_TO_STATISTICAL_INSIGHT
                and not already_pivoted
            ):
                logger.warning(
                    "SkepticalSeniorReviewer requested PIVOT_TO_STATISTICAL_INSIGHT: %s",
                    validation_card.baseline_comparison_summary,
                )
                reviewer_feedback = validation_card
                pivot_mode = True
                already_pivoted = True
                modeling_attempt += 1
                checkpoint.pivoted_to_statistical_insight = True
                checkpoint.save_atomic(checkpoint_path)
                continue

            checkpoint.status = RunStatus.FAILED
            checkpoint.last_error = (
                f"Validation gate failed after {modeling_attempt} iteration(s) "
                f"(decision={validation_card.decision.value}, "
                f"leakage_audit_passed={validation_card.leakage_audit_passed}): "
                f"{'; '.join(validation_card.leakage_findings[:3])}"
            )
            checkpoint.save_atomic(checkpoint_path)
            raise ValueError(checkpoint.last_error)

    def _run_packaging(
        self,
        *,
        ctx: AgentContext,
        checkpoint: RunCheckpoint,
        checkpoint_path: Path,
        problem_spec: ProblemSpecArtifact,
        data_manifest: DataManifestArtifact,
        eda_report: EDAReportArtifact,
        modeling_result: ModelingResultArtifact,
        validation_card: ValidationCardArtifact,
        workspace_dir: Path,
        dry_run: bool,
        platform_override: Literal["hf_spaces", "vercel"] | None = None,
        code_runner: SandboxCodeRunner | None = None,
        revision_instruction: str | None = None,
        commit_message: str | None = None,
        defer_hitl_notification: bool = False,
    ) -> DeploymentCardArtifact:
        """Execute Phase 6 (Agent 6): blueprint, 4 Quality Gates, private GitHub + preview deploy."""
        checkpoint.current_phase = PipelinePhase.PACKAGING
        checkpoint.save_atomic(checkpoint_path)

        publisher = SoftwareCraftAndPublisherAgent(ctx)
        deployment_card, deployment_path = publisher.run(
            problem_spec=problem_spec,
            data_manifest=data_manifest,
            eda_report=eda_report,
            modeling_result=modeling_result,
            validation_card=validation_card,
            workspace_dir=workspace_dir,
            platform_override=platform_override,
            dry_run=dry_run,
            install_deps=self.install_sandbox_deps,
            code_runner=code_runner,
            github_manager=self.github_manager,
            hf_deployer=self.hf_deployer,
            vercel_deployer=self.vercel_deployer,
            revision_instruction=revision_instruction,
            commit_message=commit_message,
            run_ux_review=self.enable_ux_review,
            run_ci_guardian=self.enable_ci_guardian,
        )

        checkpoint.mark_phase_completed(PipelinePhase.PACKAGING, artifact_path=deployment_path)
        if dry_run:
            checkpoint.status = RunStatus.STOPPED_EARLY
            checkpoint.current_phase = PipelinePhase.PACKAGING
            checkpoint.pending_human_prompt = None
        else:
            checkpoint.status = RunStatus.WAITING_HUMAN_APPROVAL
            checkpoint.current_phase = PipelinePhase.PUBLISHED
            checkpoint.pending_human_prompt = (
                f"Private preview ready for `{deployment_card.project_slug}`.\n"
                f"GitHub (private): {deployment_card.private_github_url}\n"
                f"Preview ({deployment_card.target_platform}): {deployment_card.preview_app_url}\n"
                "Reply /approve to make public, /iterate <instruction>, /revise <instruction>, or /discard."
            )
        checkpoint.save_atomic(checkpoint_path)
        if not dry_run and not defer_hitl_notification:
            self._maybe_notify_telegram(
                format_approval_card(
                    checkpoint=checkpoint,
                    problem_spec=problem_spec,
                    modeling_result=modeling_result,
                    validation_card=validation_card,
                    deployment_card=deployment_card,
                )
            )
        return deployment_card

    def _run_peer_review_rounds(
        self,
        *,
        ctx: AgentContext,
        checkpoint: RunCheckpoint,
        checkpoint_path: Path,
        problem_spec: ProblemSpecArtifact,
        data_manifest: DataManifestArtifact,
        eda_report: EDAReportArtifact,
        modeling_result: ModelingResultArtifact,
        validation_card: ValidationCardArtifact,
        deployment_card: DeploymentCardArtifact,
        workspace_dir: Path,
        dry_run: bool,
        platform_override: Literal["hf_spaces", "vercel"] | None = None,
        code_runner: SandboxCodeRunner | None = None,
        human_instruction: str | None = None,
    ) -> tuple[
        DataManifestArtifact,
        EDAReportArtifact,
        ModelingResultArtifact,
        ValidationCardArtifact,
        DeploymentCardArtifact,
        PeerReviewReportArtifact,
    ]:
        """Execute automatic (min 1, up to max 3 if baseline not beaten) or human `/iterate` Peer Review rounds."""
        cfg = self.settings.forge.peer_review
        pr_agent = PeerReviewRefinementAgent(ctx)
        existing_pr_path = ctx.artifacts_dir / "05b_peer_review.json"
        prior_rounds: list[PeerReviewRoundRecord] = []
        if existing_pr_path.is_file():
            with contextlib.suppress(Exception):
                prior_report = PeerReviewReportArtifact.model_validate_json(
                    existing_pr_path.read_text(encoding="utf-8")
                )
                prior_rounds = list(prior_report.rounds)

        curr_manifest = data_manifest
        curr_eda = eda_report
        curr_modeling = modeling_result
        curr_validation = validation_card
        curr_deployment = deployment_card
        rounds: list[PeerReviewRoundRecord] = list(prior_rounds)

        # Schedule: human /iterate executes 1 targeted round; automatic executes >= min_rounds up to max_rounds
        if human_instruction:
            planned_total_rounds = len(rounds) + 1
        else:
            planned_total_rounds = max(cfg.min_rounds, cfg.max_rounds)

        while len(rounds) < planned_total_rounds:
            next_round_num = len(rounds) + 1
            # After completing min_rounds (default 1), stop early if model already beats baseline
            if (
                not human_instruction
                and next_round_num > cfg.min_rounds
                and cfg.stop_when_baseline_beaten
                and curr_modeling.beats_baseline
            ):
                break

            triggered_by: list[str] = []
            if human_instruction:
                triggered_by.append("human_iterate")
            else:
                if next_round_num <= cfg.min_rounds:
                    triggered_by.append(f"mandatory_round_{next_round_num}")
                if not curr_modeling.beats_baseline:
                    triggered_by.append("baseline_not_beaten")

            before_metric_name = (
                curr_modeling.comparisons[0].primary_metric_name
                if curr_modeling.comparisons
                else problem_spec.primary_ds_metric
            )
            pre_baseline_value = float(curr_modeling.baseline_metric_value)
            pre_best_model_name = curr_modeling.best_model_name
            pre_best_metric_value = float(curr_modeling.best_model_metric_value)
            pre_beats_baseline = bool(curr_modeling.beats_baseline)
            diagnostics = compute_residual_diagnostics(workspace_dir, modeling_result=curr_modeling)

            try:
                proposal = pr_agent.propose_round(
                    problem_spec=problem_spec,
                    data_manifest=curr_manifest,
                    eda_report=curr_eda,
                    modeling_result=curr_modeling,
                    validation_card=curr_validation,
                    residual_diagnostics=diagnostics,
                    round_number=next_round_num,
                    triggered_by=triggered_by,
                    prior_rounds=rounds,
                    human_instruction=human_instruction,
                    allow_new_data_fetch=cfg.allow_new_data_fetch,
                )
            except Exception as exc:
                logger.warning(
                    "Peer Review round %d skipped gracefully (preserving current valid state): %s",
                    next_round_num,
                    exc,
                )
                break

            snap_dir = snapshot_workspace(workspace_dir)
            added_files: list[str] = []
            cand_manifest = curr_manifest
            cand_eda = curr_eda
            cand_modeling: ModelingResultArtifact | None = None
            cand_validation: ValidationCardArtifact | None = None
            cand_ux_passed = False
            commit_sha: str | None = None
            outcome: Literal["IMPROVED_AND_KEPT", "HONEST_NULL_DOCUMENTED", "REVERTED"] = "REVERTED"
            rationale = "Round did not complete."

            try:
                # 1. Optional incremental open-data enrichment (always allowed when configured)
                if cfg.allow_new_data_fetch and proposal.extra_data_plan is not None:
                    scout = OpenDataScoutAgent(ctx)
                    cand_manifest, _, newly_added = scout.augment_manifest(
                        problem_spec=problem_spec,
                        existing_manifest=curr_manifest,
                        extra_search_plan=proposal.extra_data_plan,
                        workspace_dir=workspace_dir,
                        toolkit=self.open_data_toolkit,
                    )
                    added_files = [Path(f.local_path).name for f in newly_added]
                    if newly_added:
                        prep_agent = DataPrepEDAAgent(ctx)
                        cand_eda, _ = prep_agent.run(
                            problem_spec=problem_spec,
                            data_manifest=cand_manifest,
                            workspace_dir=workspace_dir,
                            code_runner=code_runner,
                            install_deps=self.install_sandbox_deps,
                        )

                # 2. Re-model with Peer Review guidance & re-audit with Agent 5
                guidance_payload = {
                    "round_number": next_round_num,
                    "human_instruction": human_instruction,
                    "hypotheses": [h.model_dump(mode="json") for h in proposal.hypotheses],
                    "modeling_hints": proposal.modeling_hints,
                    "added_data_files": added_files,
                }
                modeler = FeatureAndModelingAgent(ctx)
                cand_modeling, cand_mod_path = modeler.run(
                    problem_spec=problem_spec,
                    eda_report=cand_eda,
                    workspace_dir=workspace_dir,
                    code_runner=code_runner,
                    install_deps=self.install_sandbox_deps,
                    peer_review_guidance=guidance_payload,
                    iteration=checkpoint.modeling_iterations + next_round_num,
                )

                reviewer = SkepticalSeniorReviewerAgent(ctx)
                cand_validation, cand_val_path = reviewer.run(
                    problem_spec=problem_spec,
                    eda_report=cand_eda,
                    modeling_result=cand_modeling,
                    workspace_dir=workspace_dir,
                    modeling_attempt=1,
                    already_pivoted=checkpoint.pivoted_to_statistical_insight,
                )
                leakage_ok = bool(
                    cand_validation.decision == ReviewerDecision.APPROVE_MODEL
                    and cand_validation.leakage_audit_passed
                )

                # 3. Verify Quality Gates + Agent 7 Playwright UX (including zero internal jargon check)
                if leakage_ok:
                    try:
                        local_pub = SoftwareCraftAndPublisherAgent(ctx)
                        local_dep, _ = local_pub.run(
                            problem_spec=problem_spec,
                            data_manifest=cand_manifest,
                            eda_report=cand_eda,
                            modeling_result=cand_modeling,
                            validation_card=cand_validation,
                            workspace_dir=workspace_dir,
                            platform_override=platform_override,
                            dry_run=True,
                            install_deps=self.install_sandbox_deps,
                            code_runner=code_runner,
                            revision_instruction=proposal.framing_adjustments,
                            run_ux_review=bool(self.enable_ux_review and cfg.require_ux_audit_each_round),
                            run_ci_guardian=False,
                        )
                        cand_ux_passed = bool(
                            local_dep.ux_review_passed
                            if local_dep.ux_review_passed is not None
                            else True
                        )
                    except Exception as ux_exc:
                        logger.warning(
                            "Peer Review round %d failed local Quality Gates / UX audit: %s",
                            next_round_num,
                            ux_exc,
                        )
                        cand_ux_passed = False

                outcome, rationale = evaluate_peer_review_outcome(
                    before=curr_modeling,
                    after=cand_modeling,
                    leakage_audit_passed=leakage_ok,
                    ux_audit_passed=cand_ux_passed,
                    added_data_files=added_files,
                    min_improvement=cfg.min_improvement_to_promote,
                )

                if outcome == "IMPROVED_AND_KEPT":
                    curr_manifest = cand_manifest
                    curr_eda = cand_eda
                    curr_modeling = cand_modeling
                    curr_validation = cand_validation
                    checkpoint.mark_phase_completed(PipelinePhase.MODELING, artifact_path=cand_mod_path)
                    checkpoint.mark_phase_completed(PipelinePhase.VALIDATION, artifact_path=cand_val_path)
                else:
                    restore_workspace_snapshot(workspace_dir, snap_dir)
            except Exception as round_exc:
                logger.warning(
                    "Peer Review round %d encountered an error and reverted cleanly: %s",
                    next_round_num,
                    round_exc,
                )
                restore_workspace_snapshot(workspace_dir, snap_dir)
                outcome = "REVERTED"
                rationale = f"Reverted cleanly after round error: {type(round_exc).__name__}: {str(round_exc)[:220]}"
            finally:
                cleanup_workspace_snapshot(snap_dir)

            record = PeerReviewRoundRecord(
                round_number=next_round_num,
                triggered_by=triggered_by,
                human_instruction=human_instruction,
                hypotheses=proposal.hypotheses,
                added_data_files=added_files,
                before_metric_name=before_metric_name,
                before_baseline_value=pre_baseline_value,
                before_best_model_name=pre_best_model_name,
                before_best_metric_value=pre_best_metric_value,
                before_beats_baseline=pre_beats_baseline,
                after_best_model_name=cand_modeling.best_model_name if cand_modeling else None,
                after_best_metric_value=float(cand_modeling.best_model_metric_value) if cand_modeling else None,
                after_beats_baseline=bool(cand_modeling.beats_baseline) if cand_modeling else None,
                leakage_audit_passed=bool(
                    cand_validation is not None
                    and cand_validation.decision == ReviewerDecision.APPROVE_MODEL
                    and cand_validation.leakage_audit_passed
                ),
                ux_audit_passed=cand_ux_passed,
                outcome=outcome,
                decision_rationale=rationale,
                commit_sha=commit_sha,
            )
            rounds.append(record)

            # Persist 05b_peer_review.json + docs/EXPERIMENTS.md before pushing promoted commit
            intermediate_report = PeerReviewReportArtifact(
                project_slug=problem_spec.project_slug,
                rounds=rounds,
                final_beats_baseline=curr_modeling.beats_baseline,
                total_rounds_executed=len(rounds),
                promoted_rounds=sum(1 for r in rounds if r.outcome == "IMPROVED_AND_KEPT"),
            )
            pr_agent.save_report(
                workspace_dir=workspace_dir,
                problem_spec=problem_spec,
                report=intermediate_report,
            )

            if outcome == "IMPROVED_AND_KEPT":
                curr_deployment = self._run_packaging(
                    ctx=ctx,
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                    problem_spec=problem_spec,
                    data_manifest=curr_manifest,
                    eda_report=curr_eda,
                    modeling_result=curr_modeling,
                    validation_card=curr_validation,
                    workspace_dir=workspace_dir,
                    dry_run=dry_run,
                    platform_override=platform_override,
                    code_runner=code_runner,
                    revision_instruction=proposal.framing_adjustments,
                    commit_message=f"feat(peer-review): round {next_round_num} — {proposal.commit_summary}",
                    defer_hitl_notification=True,
                )

        final_report = PeerReviewReportArtifact(
            project_slug=problem_spec.project_slug,
            rounds=rounds,
            final_beats_baseline=curr_modeling.beats_baseline,
            total_rounds_executed=len(rounds),
            promoted_rounds=sum(1 for r in rounds if r.outcome == "IMPROVED_AND_KEPT"),
        )
        pr_agent.save_report(
            workspace_dir=workspace_dir,
            problem_spec=problem_spec,
            report=final_report,
        )

        curr_deployment.peer_review_rounds = final_report.total_rounds_executed
        curr_deployment.peer_review_improved = final_report.promoted_rounds > 0
        (ctx.artifacts_dir / "06_deployment_card.json").write_text(
            curr_deployment.model_dump_json(indent=2),
            encoding="utf-8",
        )
        checkpoint.peer_review_rounds = final_report.total_rounds_executed
        checkpoint.save_atomic(checkpoint_path)

        if not dry_run:
            self._maybe_notify_telegram(
                format_approval_card(
                    checkpoint=checkpoint,
                    problem_spec=problem_spec,
                    modeling_result=curr_modeling,
                    validation_card=curr_validation,
                    deployment_card=curr_deployment,
                )
            )

        return (
            curr_manifest,
            curr_eda,
            curr_modeling,
            curr_validation,
            curr_deployment,
            final_report,
        )

    def resume_from_checkpoint(
        self,
        *,
        run_dir: Path,
        stop_after: PipelinePhase = PipelinePhase.PACKAGING,
        dry_run: bool | None = None,
        platform_override: Literal["hf_spaces", "vercel"] | None = None,
        revision_instruction: str | None = None,
        history_path_override: Path | None = None,
    ) -> ForgeRunResult:
        """Resume an existing run cleanly from Data Scout, Data Prep, Modeling, Validation, or Packaging."""
        checkpoint_path = run_dir / "checkpoint.json"
        artifacts_dir = run_dir / "artifacts"
        checkpoint = RunCheckpoint.load(checkpoint_path)

        effective_dry_run = checkpoint.dry_run if dry_run is None else dry_run
        checkpoint.dry_run = effective_dry_run

        triage_artifact, problem_spec, data_manifest, eda_report, modeling_result, validation_card, _ = (
            self._load_run_artifacts(artifacts_dir)
        )

        if problem_spec is None:
            raise ValueError(
                f"Cannot resume run '{checkpoint.run_id}': missing 01_problem_spec.json."
            )

        workspace_dir = self._resolve_workspace_dir(checkpoint, problem_spec.project_slug)
        checkpoint.workspace_dir = str(workspace_dir)
        # Rehydrate ephemeral GitHub Actions workspace from private GitHub repo if already packaged/pushed
        _, _, _, _, _, _, prev_deployment_card = self._load_run_artifacts(artifacts_dir)
        if PipelinePhase.DATA_SCOUT in checkpoint.completed_phases and not (workspace_dir / "data").is_dir():
            self._maybe_rehydrate_workspace_from_github(
                workspace_dir=workspace_dir,
                slug=checkpoint.owned_github_slug or problem_spec.project_slug,
                deployment_card=prev_deployment_card,
                checkpoint=checkpoint,
            )
        # Restore persisted token & per-phase call budget so resume doesn't reset caps to 0
        self.router.budget_guard.restore_usage(
            total_tokens=checkpoint.tokens_used,
            calls_by_phase=checkpoint.llm_calls_by_phase,
        )
        checkpoint.status = RunStatus.RUNNING
        checkpoint.last_error = None
        checkpoint.save_atomic(checkpoint_path)

        ctx = AgentContext(
            run_id=checkpoint.run_id,
            run_dir=run_dir,
            artifacts_dir=artifacts_dir,
            settings=self.settings,
            router=self.router,
            checkpoint=checkpoint,
        )
        custom_runner = (
            self.code_runner_factory(workspace_dir) if self.code_runner_factory else None
        )

        try:
            # ------------------------------------------------------------------
            # Phase 2 (optional resume after WAITING_HUMAN_INPUT / `/key`)
            # ------------------------------------------------------------------
            data_scout_ready = (
                PipelinePhase.DATA_SCOUT in checkpoint.completed_phases
                and data_manifest is not None
                and data_manifest.status == DataManifestStatus.READY
            )
            if not data_scout_ready:
                dnr_entry = self._resolve_dnr_entry_for_resume(
                    dnr_id=problem_spec.dnr_id,
                    problem_spec=problem_spec,
                    triage_artifact=triage_artifact,
                    history_path_override=history_path_override,
                )
                checkpoint.current_phase = PipelinePhase.DATA_SCOUT
                checkpoint.save_atomic(checkpoint_path)

                scout_agent = OpenDataScoutAgent(ctx)
                data_manifest, manifest_path = scout_agent.run(
                    problem_spec=problem_spec,
                    dnr_entry=dnr_entry,
                    workspace_dir=workspace_dir,
                    toolkit=self.open_data_toolkit,
                )

                if data_manifest.status == DataManifestStatus.READY:
                    framing_path = artifacts_dir / "01_problem_spec.json"
                    problem_spec, data_manifest, framing_path, manifest_path = (
                        self._apply_gate_25_alignment(
                            ctx=ctx,
                            workspace_dir=workspace_dir,
                            problem_spec=problem_spec,
                            data_manifest=data_manifest,
                            framing_path=framing_path,
                            manifest_path=manifest_path,
                            dnr_entry=dnr_entry,
                        )
                    )
                    checkpoint.mark_phase_completed(PipelinePhase.FRAMING, artifact_path=framing_path)

                if data_manifest.status == DataManifestStatus.WAITING_HUMAN_INPUT:
                    checkpoint.status = RunStatus.WAITING_HUMAN_INPUT
                    checkpoint.current_phase = PipelinePhase.DATA_SCOUT
                    checkpoint.artifact_paths[PipelinePhase.DATA_SCOUT.value] = str(manifest_path)
                    checkpoint.pending_human_prompt = (
                        data_manifest.human_input_request.instructions
                        if data_manifest.human_input_request
                        else "Open data source still requires credentials. Reply /key NAME=VALUE or /skip."
                    )
                    checkpoint.save_atomic(checkpoint_path)
                    if not effective_dry_run:
                        self._maybe_notify_telegram(
                            format_waiting_input_card(checkpoint, problem_spec, data_manifest)
                        )
                    return ForgeRunResult(
                        checkpoint=checkpoint,
                        checkpoint_path=checkpoint_path,
                        run_dir=run_dir,
                        workspace_dir=workspace_dir,
                        triage_artifact=triage_artifact,
                        problem_spec=problem_spec,
                        data_manifest=data_manifest,
                    )

                if data_manifest.status != DataManifestStatus.READY:
                    checkpoint.status = RunStatus.FAILED
                    checkpoint.last_error = (
                        f"OpenDataScoutAgent returned {data_manifest.status.value} on resume "
                        f"for '{problem_spec.project_slug}'."
                    )
                    checkpoint.save_atomic(checkpoint_path)
                    raise ValueError(checkpoint.last_error)

                checkpoint.mark_phase_completed(
                    PipelinePhase.DATA_SCOUT, artifact_path=manifest_path
                )
                checkpoint.current_phase = PipelinePhase.DATA_PREP
                checkpoint.pending_human_prompt = None
                checkpoint.save_atomic(checkpoint_path)

                if _phase_reached(PipelinePhase.DATA_SCOUT, stop_after):
                    checkpoint.status = RunStatus.STOPPED_EARLY
                    checkpoint.save_atomic(checkpoint_path)
                    return ForgeRunResult(
                        checkpoint=checkpoint,
                        checkpoint_path=checkpoint_path,
                        run_dir=run_dir,
                        workspace_dir=workspace_dir,
                        triage_artifact=triage_artifact,
                        problem_spec=problem_spec,
                        data_manifest=data_manifest,
                    )

            assert data_manifest is not None

            # ------------------------------------------------------------------
            # Phase 3 (optional resume if DATA_PREP not yet completed)
            # ------------------------------------------------------------------
            data_prep_done = (
                PipelinePhase.DATA_PREP in checkpoint.completed_phases and eda_report is not None
            )
            if not data_prep_done:
                checkpoint.current_phase = PipelinePhase.DATA_PREP
                checkpoint.save_atomic(checkpoint_path)

                prep_agent = DataPrepEDAAgent(ctx)
                eda_report, eda_path = prep_agent.run(
                    problem_spec=problem_spec,
                    data_manifest=data_manifest,
                    workspace_dir=workspace_dir,
                    code_runner=custom_runner,
                    install_deps=self.install_sandbox_deps,
                )
                checkpoint.mark_phase_completed(PipelinePhase.DATA_PREP, artifact_path=eda_path)
                checkpoint.current_phase = PipelinePhase.MODELING
                checkpoint.save_atomic(checkpoint_path)

                if _phase_reached(PipelinePhase.DATA_PREP, stop_after):
                    checkpoint.status = RunStatus.STOPPED_EARLY
                    checkpoint.save_atomic(checkpoint_path)
                    return ForgeRunResult(
                        checkpoint=checkpoint,
                        checkpoint_path=checkpoint_path,
                        run_dir=run_dir,
                        workspace_dir=workspace_dir,
                        triage_artifact=triage_artifact,
                        problem_spec=problem_spec,
                        data_manifest=data_manifest,
                        eda_report=eda_report,
                    )

            assert eda_report is not None

            # ------------------------------------------------------------------
            # Phases 4-5: MODELING <-> VALIDATION
            # ------------------------------------------------------------------
            validation_already_done = (
                PipelinePhase.VALIDATION in checkpoint.completed_phases
                and modeling_result is not None
                and validation_card is not None
                and validation_card.decision == ReviewerDecision.APPROVE_MODEL
                and validation_card.leakage_audit_passed
            )

            if not validation_already_done:
                modeling_result, validation_card, stopped_at_modeling = (
                    self._run_modeling_and_validation(
                        ctx=ctx,
                        checkpoint=checkpoint,
                        checkpoint_path=checkpoint_path,
                        problem_spec=problem_spec,
                        eda_report=eda_report,
                        workspace_dir=workspace_dir,
                        stop_after=stop_after,
                        code_runner=custom_runner,
                    )
                )
                if stopped_at_modeling or _phase_reached(PipelinePhase.VALIDATION, stop_after):
                    checkpoint.status = RunStatus.STOPPED_EARLY
                    checkpoint.save_atomic(checkpoint_path)
                    return ForgeRunResult(
                        checkpoint=checkpoint,
                        checkpoint_path=checkpoint_path,
                        run_dir=run_dir,
                        workspace_dir=workspace_dir,
                        triage_artifact=triage_artifact,
                        problem_spec=problem_spec,
                        data_manifest=data_manifest,
                        eda_report=eda_report,
                        modeling_result=modeling_result,
                        validation_card=validation_card,
                    )
            elif _phase_reached(PipelinePhase.VALIDATION, stop_after):
                checkpoint.status = RunStatus.STOPPED_EARLY
                checkpoint.save_atomic(checkpoint_path)
                return ForgeRunResult(
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                    run_dir=run_dir,
                    workspace_dir=workspace_dir,
                    triage_artifact=triage_artifact,
                    problem_spec=problem_spec,
                    data_manifest=data_manifest,
                    eda_report=eda_report,
                    modeling_result=modeling_result,
                    validation_card=validation_card,
                )

            if modeling_result is None or validation_card is None:
                raise ValueError(
                    f"Cannot resume run '{checkpoint.run_id}' into packaging: "
                    "missing 04_modeling_result.json or 05_validation_card.json."
                )

            run_auto_pr = bool(
                self.enable_peer_review
                and self.settings.forge.peer_review.min_rounds >= 1
                and revision_instruction is None
                and checkpoint.peer_review_rounds == 0
            )
            deployment_card = self._run_packaging(
                ctx=ctx,
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
                eda_report=eda_report,
                modeling_result=modeling_result,
                validation_card=validation_card,
                workspace_dir=workspace_dir,
                dry_run=effective_dry_run,
                platform_override=platform_override,
                code_runner=custom_runner,
                revision_instruction=revision_instruction,
                defer_hitl_notification=run_auto_pr,
            )
            peer_review_report: PeerReviewReportArtifact | None = None
            if run_auto_pr:
                (
                    data_manifest,
                    eda_report,
                    modeling_result,
                    validation_card,
                    deployment_card,
                    peer_review_report,
                ) = self._run_peer_review_rounds(
                    ctx=ctx,
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                    problem_spec=problem_spec,
                    data_manifest=data_manifest,
                    eda_report=eda_report,
                    modeling_result=modeling_result,
                    validation_card=validation_card,
                    deployment_card=deployment_card,
                    workspace_dir=workspace_dir,
                    dry_run=effective_dry_run,
                    platform_override=platform_override,
                    code_runner=custom_runner,
                )
            return ForgeRunResult(
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                workspace_dir=workspace_dir,
                triage_artifact=triage_artifact,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
                eda_report=eda_report,
                modeling_result=modeling_result,
                validation_card=validation_card,
                peer_review_report=peer_review_report,
                deployment_card=deployment_card,
            )
        except Exception as exc:
            if checkpoint.status not in {RunStatus.FAILED, RunStatus.WAITING_HUMAN_INPUT}:
                checkpoint.status = RunStatus.FAILED
                checkpoint.last_error = f"{type(exc).__name__}: {exc}"
                checkpoint.save_atomic(checkpoint_path)
            raise

    # =========================================================================
    # Layer 5: HITL Run Discovery, Notifications & Lifecycle Actions
    # =========================================================================

    def list_runs(self) -> list[tuple[Path, RunCheckpoint]]:
        """List all saved runs sorted from most recently updated to oldest."""
        runs_root = self.settings.runs_dir
        if not runs_root.exists():
            return []
        found: list[tuple[Path, RunCheckpoint]] = []
        for candidate in runs_root.iterdir():
            cp_path = candidate / "checkpoint.json"
            if not cp_path.is_file():
                continue
            try:
                found.append((candidate, RunCheckpoint.load(cp_path)))
            except Exception as exc:
                logger.warning("Skipping unreadable checkpoint %s: %s", cp_path, exc)
        found.sort(key=lambda item: item[1].updated_at_utc, reverse=True)
        return found

    def resolve_run_dir(
        self,
        run_id: str | None = None,
        *,
        preferred_statuses: set[RunStatus] | None = None,
    ) -> Path:
        """Resolve an explicit `run_id` or pick the most relevant active run."""
        if run_id:
            run_dir = self.settings.runs_dir / run_id
            if not (run_dir / "checkpoint.json").is_file():
                raise FileNotFoundError(f"Checkpoint not found for run_id={run_id!r} at {run_dir}")
            return run_dir

        runs = self.list_runs()
        if not runs:
            raise FileNotFoundError(f"No runs found under {self.settings.runs_dir}")

        if preferred_statuses:
            # Safety guard: if the latest run is actively RUNNING and caller did not allow RUNNING
            # (e.g. /approve or /discard without run_id), refuse to silently act on an older run!
            if (
                runs[0][1].status == RunStatus.RUNNING
                and RunStatus.RUNNING not in preferred_statuses
            ):
                raise RuntimeError(
                    f"Latest run '{runs[0][1].run_id}' is currently RUNNING. "
                    "Wait for it to finish or pass an explicit `run_id`."
                )
            for run_dir, cp in runs:
                if cp.status in preferred_statuses:
                    return run_dir

        return runs[0][0]

    def notify_run(self, run_dir: Path, *, include_screenshots: bool = False) -> list[int]:
        """Send (or resend) the appropriate Telegram HTML executive card for a run."""
        gateway = self._require_telegram_gateway()
        checkpoint = RunCheckpoint.load(run_dir / "checkpoint.json")
        _, problem_spec, data_manifest, _, modeling_result, validation_card, deployment_card = (
            self._load_run_artifacts(run_dir / "artifacts")
        )

        if checkpoint.status == RunStatus.WAITING_HUMAN_INPUT:
            text = format_waiting_input_card(checkpoint, problem_spec, data_manifest)
        elif checkpoint.status == RunStatus.WAITING_HUMAN_APPROVAL and deployment_card is not None:
            text = format_approval_card(
                checkpoint=checkpoint,
                problem_spec=problem_spec,
                modeling_result=modeling_result,
                validation_card=validation_card,
                deployment_card=deployment_card,
            )
        elif checkpoint.status == RunStatus.COMPLETED and deployment_card is not None:
            text = format_published_card(
                checkpoint=checkpoint,
                deployment_card=deployment_card,
                dnr_sync_summary="publicado",
            )
        else:
            text = format_status_card(checkpoint, deployment_card=deployment_card)

        msg_ids = gateway.send_message(text)
        if include_screenshots and deployment_card and deployment_card.ux_screenshot_paths:
            for raw_path in deployment_card.ux_screenshot_paths[:2]:
                p = Path(raw_path)
                if p.is_file():
                    gateway.send_photo(
                        p,
                        caption_html=f"📸 Preview UX — <code>{html.escape(deployment_card.project_slug)}</code> ({html.escape(p.name)})",
                    )
        return msg_ids

    def inject_key_and_resume(
        self,
        *,
        run_dir: Path,
        key_name: str,
        key_value: str,
        stop_after: PipelinePhase = PipelinePhase.PACKAGING,
        dry_run: bool | None = None,
        history_path_override: Path | None = None,
    ) -> ForgeRunResult:
        """Persist a requested credential into `.env` + `os.environ` and resume from DATA_SCOUT."""
        checkpoint = RunCheckpoint.load(run_dir / "checkpoint.json")
        if checkpoint.status != RunStatus.WAITING_HUMAN_INPUT:
            raise ValueError(
                f"Run '{checkpoint.run_id}' is not in WAITING_HUMAN_INPUT (status={checkpoint.status.value})."
            )

        # Security guard: only accept the exact credential_env_var requested by Agent 2 (never GITHUB_PAT/PATH)
        _, _, data_manifest, _, _, _, _ = self._load_run_artifacts(run_dir / "artifacts")
        expected_var = (
            data_manifest.human_input_request.credential_env_var
            if data_manifest is not None and data_manifest.human_input_request is not None
            else None
        )
        if expected_var and key_name != expected_var:
            raise ValueError(
                f"Refusing unexpected credential key '{key_name}'; "
                f"run '{checkpoint.run_id}' requested '{expected_var}'."
            )

        env_path = self.settings.root_dir / ".env"
        _upsert_dotenv_secret(env_path, key_name, key_value)
        logger.info("Injected requested credential '%s' into local .env and process environment.", key_name)

        return self.resume_from_checkpoint(
            run_dir=run_dir,
            stop_after=stop_after,
            dry_run=dry_run,
            history_path_override=history_path_override,
        )

    def revise_run(
        self,
        *,
        run_dir: Path,
        instruction: str,
        dry_run: bool | None = None,
        platform_override: Literal["hf_spaces", "vercel"] | None = None,
    ) -> ForgeRunResult:
        """Re-run Agent 6 + Agent 7 + 4 Quality Gates with operator revision feedback."""
        cleaned = instruction.strip()
        if not cleaned:
            raise ValueError("Revision instruction cannot be empty.")

        checkpoint = RunCheckpoint.load(run_dir / "checkpoint.json")
        if checkpoint.status not in {RunStatus.WAITING_HUMAN_APPROVAL, RunStatus.STOPPED_EARLY}:
            raise ValueError(
                f"Run '{checkpoint.run_id}' cannot be revised in status={checkpoint.status.value}."
            )

        return self.resume_from_checkpoint(
            run_dir=run_dir,
            stop_after=PipelinePhase.PACKAGING,
            dry_run=dry_run,
            platform_override=platform_override,
            revision_instruction=cleaned,
        )

    def iterate_run(
        self,
        *,
        run_dir: Path,
        instruction: str,
        dry_run: bool | None = None,
        platform_override: Literal["hf_spaces", "vercel"] | None = None,
    ) -> ForgeRunResult:
        """Execute a human-directed Peer Review DS round (`/iterate <instruction>`) on an existing run."""
        cleaned = instruction.strip()
        if not cleaned:
            raise ValueError("Iteration instruction cannot be empty.")

        checkpoint_path = run_dir / "checkpoint.json"
        artifacts_dir = run_dir / "artifacts"
        checkpoint = RunCheckpoint.load(checkpoint_path)
        if checkpoint.status not in {RunStatus.WAITING_HUMAN_APPROVAL, RunStatus.STOPPED_EARLY}:
            raise ValueError(
                f"Run '{checkpoint.run_id}' cannot be iterated in status={checkpoint.status.value}."
            )

        (
            triage_artifact,
            problem_spec,
            data_manifest,
            eda_report,
            modeling_result,
            validation_card,
            deployment_card,
        ) = self._load_run_artifacts(artifacts_dir)

        if (
            problem_spec is None
            or data_manifest is None
            or eda_report is None
            or modeling_result is None
            or validation_card is None
            or deployment_card is None
        ):
            raise ValueError(
                f"Cannot iterate run '{checkpoint.run_id}': missing required artifacts (01..06)."
            )

        effective_dry_run = checkpoint.dry_run if dry_run is None else dry_run
        checkpoint.dry_run = effective_dry_run
        workspace_dir = self._resolve_workspace_dir(checkpoint, problem_spec.project_slug)
        checkpoint.workspace_dir = str(workspace_dir)
        if not (workspace_dir / "data").is_dir():
            self._maybe_rehydrate_workspace_from_github(
                workspace_dir=workspace_dir,
                slug=checkpoint.owned_github_slug or problem_spec.project_slug,
                deployment_card=deployment_card,
                checkpoint=checkpoint,
            )

        self.router.budget_guard.restore_usage(
            total_tokens=checkpoint.tokens_used,
            calls_by_phase=checkpoint.llm_calls_by_phase,
        )
        checkpoint.status = RunStatus.RUNNING
        checkpoint.last_error = None
        checkpoint.save_atomic(checkpoint_path)

        ctx = AgentContext(
            run_id=checkpoint.run_id,
            run_dir=run_dir,
            artifacts_dir=artifacts_dir,
            settings=self.settings,
            router=self.router,
            checkpoint=checkpoint,
        )
        custom_runner = (
            self.code_runner_factory(workspace_dir) if self.code_runner_factory else None
        )

        try:
            (
                data_manifest,
                eda_report,
                modeling_result,
                validation_card,
                deployment_card,
                peer_review_report,
            ) = self._run_peer_review_rounds(
                ctx=ctx,
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
                eda_report=eda_report,
                modeling_result=modeling_result,
                validation_card=validation_card,
                deployment_card=deployment_card,
                workspace_dir=workspace_dir,
                dry_run=effective_dry_run,
                platform_override=platform_override,
                code_runner=custom_runner,
                human_instruction=cleaned,
            )
            checkpoint.status = (
                RunStatus.STOPPED_EARLY if effective_dry_run else RunStatus.WAITING_HUMAN_APPROVAL
            )
            checkpoint.save_atomic(checkpoint_path)
            return ForgeRunResult(
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                workspace_dir=workspace_dir,
                triage_artifact=triage_artifact,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
                eda_report=eda_report,
                modeling_result=modeling_result,
                validation_card=validation_card,
                peer_review_report=peer_review_report,
                deployment_card=deployment_card,
            )
        except Exception as exc:
            checkpoint.status = RunStatus.FAILED
            checkpoint.last_error = f"{type(exc).__name__}: {exc}"
            checkpoint.save_atomic(checkpoint_path)
            raise

    def approve_run(
        self,
        *,
        run_dir: Path,
        sync_dnr: bool = True,
        history_path_override: Path | None = None,
        send_telegram_confirmation: bool = True,
    ) -> tuple[ForgeRunResult, DNRPublishSyncResult | None]:
        """Promote a WAITING_HUMAN_APPROVAL run to public GitHub + live app + DNR `published`."""
        checkpoint_path = run_dir / "checkpoint.json"
        artifacts_dir = run_dir / "artifacts"
        checkpoint = RunCheckpoint.load(checkpoint_path)

        (
            triage_artifact,
            problem_spec,
            data_manifest,
            eda_report,
            modeling_result,
            validation_card,
            deployment_card,
        ) = self._load_run_artifacts(artifacts_dir)

        if deployment_card is None:
            raise ValueError(
                f"Cannot approve run '{checkpoint.run_id}': missing 06_deployment_card.json."
            )

        slug = deployment_card.project_slug
        workspace_dir = self._resolve_workspace_dir(checkpoint, slug)

        # Idempotent fast-path if already completed
        if checkpoint.status == RunStatus.COMPLETED:
            logger.info("Run '%s' is already COMPLETED; returning idempotently.", checkpoint.run_id)
            return (
                ForgeRunResult(
                    checkpoint=checkpoint,
                    checkpoint_path=checkpoint_path,
                    run_dir=run_dir,
                    workspace_dir=workspace_dir,
                    triage_artifact=triage_artifact,
                    problem_spec=problem_spec,
                    data_manifest=data_manifest,
                    eda_report=eda_report,
                    modeling_result=modeling_result,
                    validation_card=validation_card,
                    deployment_card=deployment_card,
                ),
                None,
            )

        if checkpoint.status != RunStatus.WAITING_HUMAN_APPROVAL:
            raise ValueError(
                f"Run '{checkpoint.run_id}' is not in WAITING_HUMAN_APPROVAL "
                f"(status={checkpoint.status.value})."
            )

        gh = self.github_manager or self._build_github_manager()

        # Rehydrate ephemeral workspace (e.g. across GitHub Actions jobs) by cloning the private repo
        # so Vercel production promotion and doc link updates run on real `app/` files.
        app_dir = workspace_dir / "app"
        if deployment_card.target_platform == "vercel" and not app_dir.is_dir():
            self._maybe_rehydrate_workspace_from_github(
                workspace_dir=workspace_dir,
                slug=checkpoint.owned_github_slug or slug,
                deployment_card=deployment_card,
                checkpoint=checkpoint,
                github_manager=gh,
            )

        # 1. Promote live app to public production
        public_app_url: str | None = deployment_card.public_app_url
        if deployment_card.target_platform == "hf_spaces":
            hf = self.hf_deployer or self._build_hf_deployer()
            space_info = hf.set_space_public(slug)
            public_app_url = space_info.space_url
        else:
            vc = self.vercel_deployer or self._build_vercel_deployer()
            app_dir = workspace_dir / "app"
            if app_dir.is_dir():
                if not public_app_url or public_app_url == deployment_card.preview_app_url:
                    prod_info = vc.promote_to_production(app_dir, project_name=slug)
                    public_app_url = prod_info.url
                # Remove ephemeral preview project once canonical production is live
                if (
                    deployment_card.preview_vercel_project
                    and deployment_card.preview_vercel_project != slug
                ):
                    try:
                        vc.delete_project(deployment_card.preview_vercel_project)
                    except Exception as exc:
                        logger.warning(
                            "Non-fatal: failed to delete ephemeral Vercel preview '%s': %s",
                            deployment_card.preview_vercel_project,
                            exc,
                        )
            elif not public_app_url:
                raise RuntimeError(
                    f"Cannot promote Vercel app for '{slug}' to production: workspace '{app_dir}' "
                    "is missing locally and could not be rehydrated from GitHub."
                )

        # 2. Refresh preview URL -> public URL inside LAUNCH_KIT.md, README.md, and drafts
        old_preview_url = deployment_card.preview_app_url
        files_updated = False
        if old_preview_url and public_app_url and old_preview_url != public_app_url:
            deployment_card.linkedin_draft = deployment_card.linkedin_draft.replace(
                old_preview_url, public_app_url
            )
            deployment_card.reddit_draft = deployment_card.reddit_draft.replace(
                old_preview_url, public_app_url
            )
            deployment_card.x_draft = deployment_card.x_draft.replace(
                old_preview_url, public_app_url
            )
            for rel_doc in ("README.md", "docs/LAUNCH_KIT.md"):
                doc_path = workspace_dir / rel_doc
                if doc_path.is_file():
                    raw_text = doc_path.read_text(encoding="utf-8")
                    if old_preview_url in raw_text:
                        doc_path.write_text(
                            raw_text.replace(old_preview_url, public_app_url),
                            encoding="utf-8",
                        )
                        files_updated = True

        # 3. Promote GitHub repo to public with final homepage and topics
        topics = self._build_publish_topics(problem_spec, deployment_card.target_platform)
        repo_info: GitHubRepoInfo = gh.set_repo_public(
            slug,
            homepage=public_app_url,
            topics=topics,
        )
        public_github_url = repo_info.html_url

        if files_updated and workspace_dir.is_dir():
            try:
                gh.push_workspace(
                    workspace_dir,
                    repo_info=repo_info,
                    commit_message="docs: update live production app URL for public launch",
                )
            except Exception as exc:
                logger.warning("Non-fatal: could not push updated public URL docs to GitHub: %s", exc)

        # 4. Persist updated 06_deployment_card.json
        deployment_card.public_app_url = public_app_url
        deployment_card.public_github_url = public_github_url
        deployment_path = artifacts_dir / "06_deployment_card.json"
        deployment_path.write_text(deployment_card.model_dump_json(indent=2), encoding="utf-8")

        # 5. Close feedback loop in DNR (`--mark-published`)
        dnr_sync: DNRPublishSyncResult | None = None
        if sync_dnr and deployment_card.dnr_id:
            product_url = public_app_url or public_github_url
            notes = (
                f"Published autonomously via dnr-ds-forge ({slug}) | "
                f"GitHub: {public_github_url}"
            )
            dnr_sync = self.dnr_bridge.mark_published(
                dnr_id=deployment_card.dnr_id,
                product_url=product_url,
                notes=notes,
                history_path_override=history_path_override,
                sync_github=(history_path_override is None),
            )

        # 6. Mark checkpoint COMPLETED atomically
        checkpoint.status = RunStatus.COMPLETED
        checkpoint.current_phase = PipelinePhase.PUBLISHED
        checkpoint.pending_human_prompt = None
        checkpoint.mark_phase_completed(PipelinePhase.PUBLISHED, artifact_path=deployment_path)
        checkpoint.save_atomic(checkpoint_path)

        # 7. Notify Telegram if enabled
        if send_telegram_confirmation:
            dnr_summary = dnr_sync.summary_text() if dnr_sync else "omitido (--skip-dnr-sync)"
            self._maybe_notify_telegram(
                format_published_card(
                    checkpoint=checkpoint,
                    deployment_card=deployment_card,
                    dnr_sync_summary=dnr_summary,
                )
            )

        return (
            ForgeRunResult(
                checkpoint=checkpoint,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                workspace_dir=workspace_dir,
                triage_artifact=triage_artifact,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
                eda_report=eda_report,
                modeling_result=modeling_result,
                validation_card=validation_card,
                deployment_card=deployment_card,
            ),
            dnr_sync,
        )

    def _maybe_rehydrate_workspace_from_github(
        self,
        *,
        workspace_dir: Path,
        slug: str,
        deployment_card: DeploymentCardArtifact | None,
        checkpoint: RunCheckpoint,
        github_manager: GitHubRepoManager | None = None,
    ) -> bool:
        """Clone the run's private GitHub repo into `workspace_dir` when running on a fresh GHA runner."""
        has_remote_repo = bool(
            (deployment_card and deployment_card.private_github_url) or checkpoint.owned_github_slug
        )
        if not has_remote_repo:
            return False
        if github_manager is None and self.github_manager is None and not self.settings.github_pat:
            return False
        try:
            gh = github_manager or self.github_manager or self._build_github_manager()
            gh.clone_repo(slug, workspace_dir)
            return True
        except Exception as exc:
            logger.warning(
                "Could not rehydrate workspace '%s' from GitHub repo '%s': %s",
                workspace_dir,
                slug,
                exc,
            )
            return False

    def discard_run(
        self,
        *,
        run_dir: Path,
        delete_private_repo: bool = False,
        send_telegram_confirmation: bool = False,
    ) -> RunCheckpoint:
        """Mark a run as DISCARDED without exposing any private repository or preview publicly."""
        checkpoint_path = run_dir / "checkpoint.json"
        checkpoint = RunCheckpoint.load(checkpoint_path)
        if checkpoint.status == RunStatus.COMPLETED:
            raise ValueError(
                f"Run '{checkpoint.run_id}' is already COMPLETED and cannot be discarded."
            )

        repo_slug_to_delete = checkpoint.owned_github_slug or checkpoint.project_slug
        if (
            delete_private_repo
            and repo_slug_to_delete
            and (self.github_manager is not None or self.settings.github_pat)
        ):
            try:
                gh = self.github_manager or self._build_github_manager()
                gh.delete_repo(repo_slug_to_delete)
            except Exception as exc:
                logger.warning(
                    "Non-fatal: failed to delete private preview repo '%s' on discard: %s",
                    repo_slug_to_delete,
                    exc,
                )

        # Clean up any preview deployments (Vercel ephemeral project / HF Space) so discarded runs stay private
        _, _, _, _, _, _, deployment_card = self._load_run_artifacts(run_dir / "artifacts")
        if deployment_card is not None:
            if deployment_card.target_platform == "vercel":
                vercel_target = deployment_card.preview_vercel_project or (
                    deployment_card.project_slug if deployment_card.preview_app_url else None
                )
                if vercel_target and (
                    self.vercel_deployer is not None or self.settings.vercel_token
                ):
                    try:
                        vc = self.vercel_deployer or self._build_vercel_deployer()
                        vc.delete_project(vercel_target)
                    except Exception as exc:
                        logger.warning(
                            "Non-fatal: failed to delete Vercel preview '%s' on discard: %s",
                            vercel_target,
                            exc,
                        )
            elif (
                deployment_card.target_platform == "hf_spaces"
                and deployment_card.preview_app_url
                and (self.hf_deployer is not None or self.settings.hf_token)
            ):
                try:
                    hf = self.hf_deployer or self._build_hf_deployer()
                    hf.delete_space(deployment_card.project_slug)
                except Exception as exc:
                    logger.warning(
                        "Non-fatal: failed to delete HF Space '%s' on discard: %s",
                        deployment_card.project_slug,
                        exc,
                    )

        checkpoint.status = RunStatus.DISCARDED
        checkpoint.pending_human_prompt = None
        checkpoint.save_atomic(checkpoint_path)
        if send_telegram_confirmation:
            self._maybe_notify_telegram(
                "🗑️ <b>Corrida descartada</b>\n\n"
                f"• <b>Run ID:</b> <code>{html.escape(checkpoint.run_id)}</code>\n"
                f"• <b>Proyecto:</b> <code>{html.escape(checkpoint.project_slug or 'N/A')}</code>\n"
                "Nada fue expuesto públicamente en GitHub ni en DNR."
            )
        return checkpoint

    def audit_ci_for_run(
        self,
        *,
        run_dir: Path,
        max_fix_attempts: int = 2,
        require_green: bool = False,
    ) -> tuple[CIGuardianArtifact, Path]:
        """Run Agent 8 (CIGuardianAgent) against the latest remote GitHub Actions run for an existing run."""
        checkpoint_path = run_dir / "checkpoint.json"
        artifacts_dir = run_dir / "artifacts"
        checkpoint = RunCheckpoint.load(checkpoint_path)
        _, _, _, _, _, _, deployment_card = self._load_run_artifacts(artifacts_dir)
        if deployment_card is None:
            raise ValueError(
                f"Cannot audit CI for run '{checkpoint.run_id}': missing 06_deployment_card.json."
            )

        slug = deployment_card.project_slug
        workspace_dir = self._resolve_workspace_dir(checkpoint, slug)
        gh = self.github_manager or self._build_github_manager()
        if not workspace_dir.is_dir():
            self._maybe_rehydrate_workspace_from_github(
                workspace_dir=workspace_dir,
                slug=checkpoint.owned_github_slug or slug,
                deployment_card=deployment_card,
                checkpoint=checkpoint,
                github_manager=gh,
            )
        if not workspace_dir.is_dir():
            raise FileNotFoundError(f"Workspace directory not found: {workspace_dir}")

        runs = gh.list_workflow_runs(slug, per_page=5)
        if not runs:
            raise ValueError(f"No GitHub Actions workflow runs found for {gh.owner}/{slug}.")

        head_sha = str(runs[0].get("head_sha", "")).strip()
        repo_info = GitHubRepoInfo(
            owner=gh.owner,
            name=slug,
            full_name=f"{gh.owner}/{slug}",
            html_url=deployment_card.private_github_url or f"https://github.com/{gh.owner}/{slug}",
            clone_url=f"https://github.com/{gh.owner}/{slug}.git",
            private=(checkpoint.status != RunStatus.COMPLETED),
        )

        ctx = AgentContext(
            run_id=checkpoint.run_id,
            run_dir=run_dir,
            artifacts_dir=artifacts_dir,
            settings=self.settings,
            router=self.router,
            checkpoint=checkpoint,
        )
        custom_runner = (
            self.code_runner_factory(workspace_dir) if self.code_runner_factory else None
        )
        agent = CIGuardianAgent(ctx)
        ci_artifact, ci_path = agent.run(
            workspace_dir=workspace_dir,
            repo_info=repo_info,
            commit_sha=head_sha,
            target_platform=deployment_card.target_platform,
            github_manager=gh,
            code_runner=custom_runner,
            max_fix_attempts=max_fix_attempts,
            require_green=require_green,
        )

        # Persist updated CI status back into 06_deployment_card.json
        deployment_card.ci_passed = ci_artifact.ci_passed
        deployment_card.ci_conclusion = ci_artifact.conclusion
        deployment_card.ci_run_url = ci_artifact.workflow_run_url
        deployment_card.ci_fix_attempts = len(ci_artifact.fixes_applied)
        (artifacts_dir / "06_deployment_card.json").write_text(
            deployment_card.model_dump_json(indent=2),
            encoding="utf-8",
        )
        checkpoint.save_atomic(checkpoint_path)
        return ci_artifact, ci_path

    def handle_telegram_command(
        self,
        command: TelegramCommand,
        *,
        dry_run: bool | None = None,
        history_path_override: Path | None = None,
    ) -> str:
        """Dispatch an authorized Telegram HITL command and return an HTML reply string."""
        if command.command == TelegramCommandType.HELP:
            return format_help_message()

        if command.command == TelegramCommandType.STATUS:
            run_dir = self.resolve_run_dir(
                command.run_id,
                preferred_statuses={
                    RunStatus.WAITING_HUMAN_APPROVAL,
                    RunStatus.WAITING_HUMAN_INPUT,
                    RunStatus.RUNNING,
                },
            )
            cp = RunCheckpoint.load(run_dir / "checkpoint.json")
            _, _, _, _, _, _, dep = self._load_run_artifacts(run_dir / "artifacts")
            return format_status_card(cp, deployment_card=dep)

        if command.command == TelegramCommandType.KEY:
            assert command.key_name and command.key_value
            run_dir = self.resolve_run_dir(
                command.run_id,
                preferred_statuses={RunStatus.WAITING_HUMAN_INPUT},
            )
            prev_notify = self.notify_telegram
            self.notify_telegram = False
            try:
                res = self.inject_key_and_resume(
                    run_dir=run_dir,
                    key_name=command.key_name,
                    key_value=command.key_value,
                    stop_after=PipelinePhase.PACKAGING,
                    dry_run=dry_run,
                    history_path_override=history_path_override,
                )
            finally:
                self.notify_telegram = prev_notify
            if res.checkpoint.status == RunStatus.WAITING_HUMAN_APPROVAL and res.deployment_card:
                return format_approval_card(
                    checkpoint=res.checkpoint,
                    problem_spec=res.problem_spec,
                    modeling_result=res.modeling_result,
                    validation_card=res.validation_card,
                    deployment_card=res.deployment_card,
                )
            if res.checkpoint.status == RunStatus.WAITING_HUMAN_INPUT:
                return format_waiting_input_card(res.checkpoint, res.problem_spec, res.data_manifest)
            return format_status_card(res.checkpoint, deployment_card=res.deployment_card)

        if command.command == TelegramCommandType.SKIP:
            run_dir = self.resolve_run_dir(
                command.run_id,
                preferred_statuses={RunStatus.WAITING_HUMAN_INPUT},
            )
            prev_notify = self.notify_telegram
            self.notify_telegram = False
            try:
                res = self.skip_waiting_candidate(
                    run_dir=run_dir,
                    stop_after=PipelinePhase.PACKAGING,
                    history_path_override=history_path_override,
                )
            finally:
                self.notify_telegram = prev_notify
            if res.checkpoint.status == RunStatus.WAITING_HUMAN_APPROVAL and res.deployment_card:
                return format_approval_card(
                    checkpoint=res.checkpoint,
                    problem_spec=res.problem_spec,
                    modeling_result=res.modeling_result,
                    validation_card=res.validation_card,
                    deployment_card=res.deployment_card,
                )
            if res.checkpoint.status == RunStatus.WAITING_HUMAN_INPUT:
                return format_waiting_input_card(res.checkpoint, res.problem_spec, res.data_manifest)
            return format_status_card(res.checkpoint, deployment_card=res.deployment_card)

        if command.command == TelegramCommandType.REVISE:
            assert command.instruction
            run_dir = self.resolve_run_dir(
                command.run_id,
                preferred_statuses={RunStatus.WAITING_HUMAN_APPROVAL, RunStatus.STOPPED_EARLY},
            )
            prev_notify = self.notify_telegram
            self.notify_telegram = False
            try:
                res = self.revise_run(
                    run_dir=run_dir,
                    instruction=command.instruction,
                    dry_run=dry_run,
                )
            finally:
                self.notify_telegram = prev_notify
            if res.deployment_card is not None:
                return format_approval_card(
                    checkpoint=res.checkpoint,
                    problem_spec=res.problem_spec,
                    modeling_result=res.modeling_result,
                    validation_card=res.validation_card,
                    deployment_card=res.deployment_card,
                )
            return format_status_card(res.checkpoint)

        if command.command == TelegramCommandType.ITERATE:
            assert command.instruction
            run_dir = self.resolve_run_dir(
                command.run_id,
                preferred_statuses={RunStatus.WAITING_HUMAN_APPROVAL, RunStatus.STOPPED_EARLY},
            )
            prev_notify = self.notify_telegram
            self.notify_telegram = False
            try:
                res = self.iterate_run(
                    run_dir=run_dir,
                    instruction=command.instruction,
                    dry_run=dry_run,
                )
            finally:
                self.notify_telegram = prev_notify
            if res.deployment_card is not None:
                return format_approval_card(
                    checkpoint=res.checkpoint,
                    problem_spec=res.problem_spec,
                    modeling_result=res.modeling_result,
                    validation_card=res.validation_card,
                    deployment_card=res.deployment_card,
                )
            return format_status_card(res.checkpoint)

        if command.command == TelegramCommandType.APPROVE:
            run_dir = self.resolve_run_dir(
                command.run_id,
                preferred_statuses={RunStatus.WAITING_HUMAN_APPROVAL},
            )
            res, dnr_sync = self.approve_run(
                run_dir=run_dir,
                sync_dnr=True,
                history_path_override=history_path_override,
                send_telegram_confirmation=False,
            )
            assert res.deployment_card is not None
            return format_published_card(
                checkpoint=res.checkpoint,
                deployment_card=res.deployment_card,
                dnr_sync_summary=dnr_sync.summary_text() if dnr_sync else "ya publicado",
            )

        if command.command == TelegramCommandType.DISCARD:
            run_dir = self.resolve_run_dir(
                command.run_id,
                preferred_statuses={
                    RunStatus.WAITING_HUMAN_APPROVAL,
                    RunStatus.WAITING_HUMAN_INPUT,
                    RunStatus.STOPPED_EARLY,
                },
            )
            cp_pre = RunCheckpoint.load(run_dir / "checkpoint.json")
            cp = self.discard_run(
                run_dir=run_dir,
                delete_private_repo=bool(cp_pre.owned_github_slug),
            )
            return (
                "🗑️ <b>Corrida descartada</b>\n\n"
                f"• <b>Run ID:</b> <code>{html.escape(cp.run_id)}</code>\n"
                f"• <b>Proyecto:</b> <code>{html.escape(cp.project_slug or 'N/A')}</code>\n"
                "Nada fue expuesto públicamente en GitHub ni en DNR."
            )

        return format_help_message()

    def poll_telegram_once(
        self,
        *,
        timeout: int = 0,
        dry_run: bool | None = None,
        history_path_override: Path | None = None,
    ) -> list[tuple[TelegramCommand, str]]:
        """Poll Telegram once for authorized commands, execute them, and send HTML replies."""
        gateway = self._require_telegram_gateway()
        commands, format_errors = gateway.poll_commands(timeout=timeout, persist_offset=True)

        for err_hint in format_errors:
            gateway.send_message(f"⚠️ {err_hint}")

        outcomes: list[tuple[TelegramCommand, str]] = []
        for cmd in commands:
            try:
                reply_html = self.handle_telegram_command(
                    cmd,
                    dry_run=dry_run,
                    history_path_override=history_path_override,
                )
            except Exception as exc:
                logger.exception("Error executing Telegram command %s", cmd.safe_repr())
                reply_html = (
                    f"❌ <b>Error ejecutando <code>/{html.escape(cmd.command.value)}</code></b>\n"
                    f"<code>{html.escape(type(exc).__name__)}: {html.escape(str(exc)[:450])}</code>"
                )
            gateway.send_message(reply_html)
            outcomes.append((cmd, reply_html))
        return outcomes

    # =========================================================================
    # Internal Helpers
    # =========================================================================

    def _get_telegram_gateway(self) -> TelegramGateway | None:
        if self.telegram_gateway is not None:
            return self.telegram_gateway
        if self.settings.telegram_bot_token and self.settings.telegram_chat_id:
            self.telegram_gateway = TelegramGateway(
                bot_token=self.settings.telegram_bot_token,
                allowed_chat_id=self.settings.telegram_chat_id,
                offset_path=self.settings.state_dir / "telegram_offset.json",
            )
            return self.telegram_gateway
        return None

    def _require_telegram_gateway(self) -> TelegramGateway:
        gw = self._get_telegram_gateway()
        if gw is None:
            raise ValueError(
                "TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are required for Telegram HITL operations."
            )
        return gw

    def _maybe_notify_telegram(self, text_html: str) -> None:
        if not self.notify_telegram:
            return
        gw = self._get_telegram_gateway()
        if gw is None:
            logger.debug("Telegram notification skipped: credentials not configured.")
            return
        try:
            gw.send_message(text_html)
        except Exception as exc:
            logger.warning("Non-fatal: failed to send Telegram notification: %s", exc)

    def _build_github_manager(self) -> GitHubRepoManager:
        pat = self.settings.github_pat
        if not pat:
            raise ValueError("GITHUB_PAT is required to publish repositories on GitHub.")
        return GitHubRepoManager(owner=self.settings.github_owner, token=pat)

    def _build_hf_deployer(self) -> HFSpacesDeployer:
        token = self.settings.hf_token
        if not token:
            raise ValueError("HF_TOKEN is required to promote Hugging Face Spaces.")
        return HFSpacesDeployer(token=token, username=self.settings.hf_username)

    def _build_vercel_deployer(self) -> VercelDeployer:
        token = self.settings.vercel_token
        if not token:
            raise ValueError("VERCEL_TOKEN is required to promote Vercel deployments.")
        return VercelDeployer(token=token)

    def _resolve_dnr_entry_for_resume(
        self,
        *,
        dnr_id: str,
        problem_spec: ProblemSpecArtifact,
        triage_artifact: WeeklyTriageArtifact | None,
        history_path_override: Path | None = None,
    ) -> DNRHistoryEntry:
        try:
            entry = self.dnr_bridge.get_entry_by_id(
                dnr_id, history_path_override=history_path_override
            )
            if entry is not None:
                return entry
        except Exception as exc:
            logger.warning("Could not reload DNR entry '%s' from history: %s", dnr_id, exc)

        topic = problem_spec.title
        trigger_url: str | None = None
        if triage_artifact is not None:
            for cand in [triage_artifact.selected_primary, *triage_artifact.fallback_queue]:
                if cand.dnr_id == dnr_id:
                    topic = cand.topic
                    trigger_url = cand.trigger_article_url
                    break
        return DNRHistoryEntry(
            id=dnr_id,
            timestamp=datetime.now(UTC),
            topic=topic,
            trigger_article_url=trigger_url,
            evaluation_status="accepted",
            publication_status="unpublished",
        )

    @staticmethod
    def _build_publish_topics(
        problem_spec: ProblemSpecArtifact | None,
        target_platform: Literal["hf_spaces", "vercel"],
    ) -> list[str]:
        topics = [
            "data-science",
            "open-data",
            "python",
            "reproducible-research",
            "streamlit" if target_platform == "hf_spaces" else "interactive-dashboard",
        ]
        if problem_spec is not None:
            topics.append(problem_spec.ds_task_family.value.replace("_", "-"))
        return topics

    @staticmethod
    def _load_run_artifacts(
        artifacts_dir: Path,
    ) -> tuple[
        WeeklyTriageArtifact | None,
        ProblemSpecArtifact | None,
        DataManifestArtifact | None,
        EDAReportArtifact | None,
        ModelingResultArtifact | None,
        ValidationCardArtifact | None,
        DeploymentCardArtifact | None,
    ]:
        triage_path = artifacts_dir / "00_weekly_triage.json"
        spec_path = artifacts_dir / "01_problem_spec.json"
        manifest_path = artifacts_dir / "02_data_manifest.json"
        eda_path = artifacts_dir / "03_eda_report.json"
        modeling_path = artifacts_dir / "04_modeling_result.json"
        validation_path = artifacts_dir / "05_validation_card.json"
        deployment_path = artifacts_dir / "06_deployment_card.json"

        return (
            WeeklyTriageArtifact.model_validate_json(triage_path.read_text(encoding="utf-8"))
            if triage_path.exists()
            else None,
            ProblemSpecArtifact.model_validate_json(spec_path.read_text(encoding="utf-8"))
            if spec_path.exists()
            else None,
            DataManifestArtifact.model_validate_json(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else None,
            EDAReportArtifact.model_validate_json(eda_path.read_text(encoding="utf-8"))
            if eda_path.exists()
            else None,
            ModelingResultArtifact.model_validate_json(modeling_path.read_text(encoding="utf-8"))
            if modeling_path.exists()
            else None,
            ValidationCardArtifact.model_validate_json(validation_path.read_text(encoding="utf-8"))
            if validation_path.exists()
            else None,
            DeploymentCardArtifact.model_validate_json(deployment_path.read_text(encoding="utf-8"))
            if deployment_path.exists()
            else None,
        )

    @staticmethod
    def _generate_run_id() -> str:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        suffix = uuid.uuid4().hex[:6]
        return f"run_{stamp}_{suffix}"
