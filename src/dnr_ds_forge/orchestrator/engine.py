"""State-machine orchestrator with atomic checkpointing (Layer 1: Intake -> Triage -> Framing)."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from dnr_ds_forge.agents.base import AgentContext
from dnr_ds_forge.agents.business_framing import BusinessFramingAgent
from dnr_ds_forge.agents.triage_editor import ChiefDSEditor
from dnr_ds_forge.config import ForgeSettings
from dnr_ds_forge.contracts.pipeline_contracts import (
    ProblemSpecArtifact,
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

logger = logging.getLogger(__name__)


@dataclass
class ForgeRunResult:
    """Structured result returned by ForgeEngine.run()."""

    checkpoint: RunCheckpoint
    checkpoint_path: Path
    run_dir: Path
    triage_artifact: WeeklyTriageArtifact | None = None
    problem_spec: ProblemSpecArtifact | None = None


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
    ) -> None:
        self.settings = settings
        self.router = router or FreeLLMRouter(settings)
        self.dnr_bridge = dnr_bridge or DNRBridge(settings)

    def run(
        self,
        *,
        window_days: int | None = None,
        stop_after: PipelinePhase | None = PipelinePhase.FRAMING,
        dry_run: bool = False,
        run_id: str | None = None,
        reference_time_utc: datetime | None = None,
        history_path_override: Path | None = None,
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
            # Phase 1: FRAMING (Agent 1: BusinessFramingAgent)
            # ------------------------------------------------------------------
            candidates_by_id = {c.id: c for c in candidates}
            selected_entry = candidates_by_id[triage_artifact.selected_primary.dnr_id]

            framing_agent = BusinessFramingAgent(ctx)
            problem_spec, framing_path = framing_agent.run(
                entry=selected_entry,
                triaged=triage_artifact.selected_primary,
            )

            checkpoint.project_slug = problem_spec.project_slug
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
                    triage_artifact=triage_artifact,
                    problem_spec=problem_spec,
                )

            raise NotImplementedError(
                f"Phase '{checkpoint.current_phase.value}' is scheduled for Layers 2-5. "
                "Use `--stop-after framing` in Layer 1."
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
