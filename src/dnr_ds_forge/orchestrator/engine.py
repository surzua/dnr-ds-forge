"""State-machine orchestrator with atomic checkpointing (Layers 1-4: Intake -> Packaging & Preview)."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from dnr_ds_forge.agents.base import AgentContext
from dnr_ds_forge.agents.business_framing import BusinessFramingAgent
from dnr_ds_forge.agents.craft_publisher import SoftwareCraftAndPublisherAgent
from dnr_ds_forge.agents.data_prep_eda import DataPrepEDAAgent
from dnr_ds_forge.agents.data_scout import OpenDataScoutAgent
from dnr_ds_forge.agents.feature_modeler import FeatureAndModelingAgent
from dnr_ds_forge.agents.skeptical_reviewer import SkepticalSeniorReviewerAgent
from dnr_ds_forge.agents.triage_editor import ChiefDSEditor
from dnr_ds_forge.config import ForgeSettings
from dnr_ds_forge.contracts.dnr_models import DNRHistoryEntry
from dnr_ds_forge.contracts.pipeline_contracts import (
    DataManifestArtifact,
    DataManifestStatus,
    DeploymentCardArtifact,
    EDAReportArtifact,
    ModelingResultArtifact,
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
from dnr_ds_forge.intake.dnr_bridge import DNRBridge
from dnr_ds_forge.llm.router import FreeLLMRouter
from dnr_ds_forge.publishers.github_manager import GitHubRepoManager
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
    deployment_card: DeploymentCardArtifact | None = None


def _phase_reached(current: PipelinePhase, target: PipelinePhase | None) -> bool:
    if target is None:
        return False
    return PHASE_ORDER.index(current) >= PHASE_ORDER.index(target)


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
            # Phase: INTAKE
            # ------------------------------------------------------------------
            candidates, window_start, window_end = self.dnr_bridge.fetch_candidates(
                window_days=effective_window,
                reference_time_utc=reference_time_utc,
                exclude_ids=set(checkpoint.skipped_dnr_ids),
                history_path_override=history_path_override,
            )
            if not candidates:
                checkpoint.status = RunStatus.FAILED
                checkpoint.last_error = (
                    f"No accepted & unpublished DNR opportunities found in the last {effective_window} days."
                )
                checkpoint.save_atomic(checkpoint_path)
                raise ValueError(checkpoint.last_error)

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

            # ------------------------------------------------------------------
            # Phase 0: TRIAGE (Agent 0: ChiefDSEditor)
            # ------------------------------------------------------------------
            editor = ChiefDSEditor(ctx)
            triage_artifact, triage_path = editor.run(
                candidates=candidates,
                window_start_utc=window_start,
                window_end_utc=window_end,
            )

            min_score = self.settings.forge.triage.min_composite_score
            if not triage_artifact.passes_gate(min_composite_score=min_score):
                checkpoint.status = RunStatus.FAILED
                checkpoint.last_error = (
                    f"Weekly triage gate failed: primary candidate '{triage_artifact.selected_primary.dnr_id}' "
                    f"scored {triage_artifact.selected_primary.scores.composite_score:.2f} "
                    f"(min={min_score}, is_pure_rule_calculator={triage_artifact.selected_primary.is_pure_rule_calculator})."
                )
                checkpoint.save_atomic(checkpoint_path)
                raise ValueError(checkpoint.last_error)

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

            # ------------------------------------------------------------------
            # Phases 1-2: FRAMING -> DATA_SCOUT (with automatic fallback on UNVIABLE)
            # ------------------------------------------------------------------
            candidates_by_id: dict[str, DNRHistoryEntry] = {c.id: c for c in candidates}
            ordered_triaged: list[TriagedCandidate] = [
                triage_artifact.selected_primary,
                *triage_artifact.fallback_queue,
            ]

            for idx, triaged_candidate in enumerate(ordered_triaged):
                selected_entry = candidates_by_id[triaged_candidate.dnr_id]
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
                workspace_dir = (self.settings.workspaces_dir / problem_spec.project_slug).resolve()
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
                    checkpoint.mark_phase_completed(
                        PipelinePhase.DATA_SCOUT, artifact_path=manifest_path
                    )
                    checkpoint.current_phase = PipelinePhase.DATA_PREP
                    checkpoint.pending_human_prompt = None
                    checkpoint.save_atomic(checkpoint_path)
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
                    return ForgeRunResult(
                        checkpoint=checkpoint,
                        checkpoint_path=checkpoint_path,
                        run_dir=run_dir,
                        workspace_dir=workspace_dir,
                        triage_artifact=triage_artifact,
                        problem_spec=problem_spec,
                        data_manifest=data_manifest,
                    )

                # UNVIABLE -> skip candidate and try next fallback in weekly queue
                if triaged_candidate.dnr_id not in checkpoint.skipped_dnr_ids:
                    checkpoint.skipped_dnr_ids.append(triaged_candidate.dnr_id)
                if PipelinePhase.FRAMING in checkpoint.completed_phases:
                    checkpoint.completed_phases.remove(PipelinePhase.FRAMING)
                logger.warning(
                    "Candidate '%s' (%s) had UNVIABLE open data; remaining fallbacks=%s",
                    triaged_candidate.dnr_id,
                    problem_spec.project_slug,
                    remaining_fallbacks,
                )
                checkpoint.save_atomic(checkpoint_path)
            else:
                checkpoint.status = RunStatus.FAILED
                checkpoint.last_error = (
                    "All triaged candidates failed the Open Data Gate (UNVIABLE). "
                    "Zero synthetic data generated."
                )
                checkpoint.save_atomic(checkpoint_path)
                raise ValueError(checkpoint.last_error)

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
            # Phase 6: PACKAGING, 4 QUALITY GATES & PRIVATE PREVIEW DEPLOY
            # ------------------------------------------------------------------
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
        workspace_dir = (self.settings.workspaces_dir / problem_spec.project_slug).resolve()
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
            deployment_card=deployment_card,
        )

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
            run_ux_review=self.enable_ux_review,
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
                "Reply /approve to make public, /revise <instruction>, or /discard."
            )
        checkpoint.save_atomic(checkpoint_path)
        return deployment_card

    def resume_from_checkpoint(
        self,
        *,
        run_dir: Path,
        stop_after: PipelinePhase = PipelinePhase.PACKAGING,
        dry_run: bool | None = None,
        platform_override: Literal["hf_spaces", "vercel"] | None = None,
        revision_instruction: str | None = None,
    ) -> ForgeRunResult:
        """Resume an existing run cleanly from its last completed phase through Packaging & Preview."""
        checkpoint_path = run_dir / "checkpoint.json"
        artifacts_dir = run_dir / "artifacts"
        checkpoint = RunCheckpoint.load(checkpoint_path)

        effective_dry_run = checkpoint.dry_run if dry_run is None else dry_run
        checkpoint.dry_run = effective_dry_run

        triage_path = artifacts_dir / "00_weekly_triage.json"
        spec_path = artifacts_dir / "01_problem_spec.json"
        manifest_path = artifacts_dir / "02_data_manifest.json"
        eda_path = artifacts_dir / "03_eda_report.json"
        modeling_path = artifacts_dir / "04_modeling_result.json"
        validation_path = artifacts_dir / "05_validation_card.json"

        triage_artifact = (
            WeeklyTriageArtifact.model_validate_json(triage_path.read_text(encoding="utf-8"))
            if triage_path.exists()
            else None
        )
        problem_spec = (
            ProblemSpecArtifact.model_validate_json(spec_path.read_text(encoding="utf-8"))
            if spec_path.exists()
            else None
        )
        data_manifest = (
            DataManifestArtifact.model_validate_json(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else None
        )
        eda_report = (
            EDAReportArtifact.model_validate_json(eda_path.read_text(encoding="utf-8"))
            if eda_path.exists()
            else None
        )
        modeling_result = (
            ModelingResultArtifact.model_validate_json(modeling_path.read_text(encoding="utf-8"))
            if modeling_path.exists()
            else None
        )
        validation_card = (
            ValidationCardArtifact.model_validate_json(validation_path.read_text(encoding="utf-8"))
            if validation_path.exists()
            else None
        )

        if problem_spec is None or eda_report is None:
            raise ValueError(
                f"Cannot resume run '{checkpoint.run_id}': "
                "missing 01_problem_spec.json or 03_eda_report.json."
            )

        workspace_dir = (self.settings.workspaces_dir / problem_spec.project_slug).resolve()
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

            if data_manifest is None or modeling_result is None or validation_card is None:
                raise ValueError(
                    f"Cannot resume run '{checkpoint.run_id}' into packaging: "
                    "missing 02_data_manifest.json, 04_modeling_result.json, or 05_validation_card.json."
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
                deployment_card=deployment_card,
            )
        except Exception as exc:
            if checkpoint.status != RunStatus.FAILED:
                checkpoint.status = RunStatus.FAILED
                checkpoint.last_error = f"{type(exc).__name__}: {exc}"
                checkpoint.save_atomic(checkpoint_path)
            raise

    @staticmethod
    def _generate_run_id() -> str:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        suffix = uuid.uuid4().hex[:6]
        return f"run_{stamp}_{suffix}"
