"""Serializable run state and atomic checkpoint persistence."""

from __future__ import annotations

import os
import tempfile
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field


class PipelinePhase(StrEnum):
    """Ordered pipeline phases for state machine control and --stop-after flags."""

    INTAKE = "intake"
    TRIAGE = "triage"
    FRAMING = "framing"
    DATA_SCOUT = "data_scout"
    DATA_PREP = "data_prep"
    MODELING = "modeling"
    VALIDATION = "validation"
    PACKAGING = "packaging"
    PUBLISHED = "published"


PHASE_ORDER: list[PipelinePhase] = [
    PipelinePhase.INTAKE,
    PipelinePhase.TRIAGE,
    PipelinePhase.FRAMING,
    PipelinePhase.DATA_SCOUT,
    PipelinePhase.DATA_PREP,
    PipelinePhase.MODELING,
    PipelinePhase.VALIDATION,
    PipelinePhase.PACKAGING,
    PipelinePhase.PUBLISHED,
]


class RunStatus(StrEnum):
    """Lifecycle status of a forge run."""

    PENDING = "pending"
    RUNNING = "running"
    STOPPED_EARLY = "stopped_early"
    WAITING_HUMAN_INPUT = "waiting_human_input"
    WAITING_HUMAN_APPROVAL = "waiting_human_approval"
    NO_VIABLE_DATA = "no_viable_data"
    COMPLETED = "completed"
    DISCARDED = "discarded"
    FAILED = "failed"


class RunCheckpoint(BaseModel):
    """Atomic checkpoint file written to runs/<run_id>/checkpoint.json."""

    run_id: str
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    window_days: int = 7
    dry_run: bool = False
    status: RunStatus = RunStatus.PENDING
    current_phase: PipelinePhase = PipelinePhase.INTAKE
    completed_phases: list[PipelinePhase] = Field(default_factory=list)

    active_dnr_id: str | None = None
    project_slug: str | None = None
    workspace_dir: str | None = None
    owned_github_slug: str | None = None
    fallback_dnr_ids: list[str] = Field(default_factory=list)
    skipped_dnr_ids: list[str] = Field(default_factory=list)

    artifact_paths: dict[str, str] = Field(default_factory=dict)
    tokens_used: int = 0
    llm_calls_by_phase: dict[str, int] = Field(default_factory=dict)
    modeling_iterations: int = 0
    peer_review_rounds: int = 0
    pivoted_to_statistical_insight: bool = False

    pending_human_prompt: str | None = None
    last_error: str | None = None

    def mark_phase_completed(self, phase: PipelinePhase, artifact_path: Path | None = None) -> None:
        if phase not in self.completed_phases:
            self.completed_phases.append(phase)
        if artifact_path is not None:
            self.artifact_paths[phase.value] = str(artifact_path)
        self.updated_at_utc = datetime.now(UTC)

    def save_atomic(self, checkpoint_path: Path) -> None:
        """Atomically persist checkpoint JSON to disk via temporary file + os.replace."""
        self.updated_at_utc = datetime.now(UTC)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump_json(indent=2)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(checkpoint_path.parent),
            prefix=".checkpoint_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, checkpoint_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    @classmethod
    def load(cls, checkpoint_path: Path) -> RunCheckpoint:
        return cls.model_validate_json(checkpoint_path.read_text(encoding="utf-8"))
