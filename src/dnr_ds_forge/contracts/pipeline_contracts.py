"""Pydantic v2 contracts exchanged between the 7 pipeline agents."""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

SLUG_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


class DSTaskFamily(StrEnum):
    """Broad Data Science task families supported by dnr-ds-forge."""

    SUPERVISED_TABULAR = "supervised_tabular"
    TIME_SERIES_FORECASTING = "time_series_forecasting"
    SPATIAL_OR_COMMUNAL_CLUSTERING = "spatial_or_communal_clustering"
    ANOMALY_DETECTION = "anomaly_detection"
    STATISTICAL_OR_ECONOMETRIC_INFERENCE = "statistical_or_econometric_inference"
    EMPIRICAL_SIMULATION_OR_OPTIMIZATION = "empirical_simulation_or_optimization"


# =============================================================================
# Phase 0: 00_weekly_triage.json
# =============================================================================


class TriageScoreBreakdown(BaseModel):
    """Weighted scoring breakdown for weekly opportunity selection."""

    community_impact: float = Field(ge=0.0, le=10.0)
    ds_rigor: float = Field(ge=0.0, le=10.0)
    open_data_viability: float = Field(ge=0.0, le=10.0)
    composite_score: float = Field(default=0.0, ge=0.0, le=10.0)

    @model_validator(mode="after")
    def _compute_weighted_composite(self) -> TriageScoreBreakdown:
        expected = round(
            self.community_impact * 0.40
            + self.ds_rigor * 0.35
            + self.open_data_viability * 0.25,
            2,
        )
        # Always enforce deterministic weighted score so LLM arithmetic drift cannot sneak through.
        self.composite_score = expected
        return self


class TriagedCandidate(BaseModel):
    """Single evaluated candidate from DNR history."""

    dnr_id: str
    topic: str
    category: str | None = None
    trigger_article_url: str | None = None
    scores: TriageScoreBreakdown
    is_pure_rule_calculator: bool = Field(
        default=False,
        description="True if the idea is only a static rule calculator without real open data analysis.",
    )
    proposed_ds_angle: str = Field(min_length=10)
    candidate_open_data_sources: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=10)
    risks: list[str] = Field(default_factory=list)


class WeeklyTriageArtifact(BaseModel):
    """Output contract of Agent 0 (ChiefDSEditor)."""

    window_start_utc: datetime
    window_end_utc: datetime
    total_candidates_reviewed: int = Field(ge=1)
    selected_primary: TriagedCandidate
    fallback_queue: list[TriagedCandidate] = Field(default_factory=list, max_length=3)
    rejected_candidates: list[TriagedCandidate] = Field(default_factory=list)
    editorial_summary: str = Field(min_length=15)

    def passes_gate(self, min_composite_score: float = 6.5) -> bool:
        """Check whether the primary candidate clears the weekly triage quality bar."""
        return (
            not self.selected_primary.is_pure_rule_calculator
            and self.selected_primary.scores.composite_score >= min_composite_score
        )


# =============================================================================
# Phase 1: 01_problem_spec.json
# =============================================================================


class HypothesisItem(BaseModel):
    """Testable analytical or statistical hypothesis."""

    id: str = Field(description="Short identifier such as H1, H2, H3.")
    statement: str = Field(min_length=10)
    testable_signal: str = Field(min_length=5)
    expected_direction: str = Field(min_length=3)


class BaselineDefinition(BaseModel):
    """Explicit honest baseline model or benchmark."""

    name: str = Field(min_length=3)
    description: str = Field(min_length=10)
    why_honest_benchmark: str = Field(min_length=10)


class ProblemSpecArtifact(BaseModel):
    """Output contract of Agent 1 (BusinessFramingAgent)."""

    dnr_id: str
    project_slug: str = Field(min_length=3, max_length=60)
    title: str = Field(min_length=5, max_length=140)
    executive_question: str = Field(min_length=15)
    ds_task_family: DSTaskFamily
    target_audience: str = Field(min_length=5)
    community_value_proposition: str = Field(min_length=15)
    hypotheses: list[HypothesisItem] = Field(min_length=2, max_length=6)
    primary_ds_metric: str = Field(min_length=2)
    secondary_ds_metrics: list[str] = Field(default_factory=list)
    baseline_definition: BaselineDefinition
    business_or_citizen_metric: str = Field(min_length=10)
    recommended_split_strategy: Literal[
        "temporal", "grouped", "stratified", "descriptive_inference"
    ]
    data_requirements: list[str] = Field(min_length=1)
    candidate_data_queries: list[str] = Field(default_factory=list)
    explicit_non_goals: list[str] = Field(min_length=2)
    preferred_deployment_platform: Literal["hf_spaces", "vercel"]
    deployment_rationale: str = Field(min_length=10)

    @field_validator("project_slug")
    @classmethod
    def _validate_slug(cls, value: str) -> str:
        cleaned = value.strip().lower().replace("_", "-")
        cleaned = re.sub(r"[^a-z0-9-]+", "-", cleaned).strip("-")
        cleaned = re.sub(r"-{2,}", "-", cleaned)
        if not cleaned or not SLUG_PATTERN.match(cleaned):
            raise ValueError(f"Invalid project_slug: {value!r}")
        if len(cleaned) > 60:
            cleaned = cleaned[:60].rstrip("-")
        return cleaned


# =============================================================================
# Phase 2: 02_data_manifest.json
# =============================================================================


class DataManifestStatus(StrEnum):
    READY = "ready"
    WAITING_HUMAN_INPUT = "waiting_human_input"
    UNVIABLE = "unviable"


class DataAlignmentDecision(StrEnum):
    """Gate 2.5 decision after inspecting actual verified dataset coverage and grain."""

    ALIGNED = "ALIGNED"
    REFRAME_AS_BENCHMARK = "REFRAME_AS_BENCHMARK"
    UNVIABLE_DOMAIN_MISMATCH = "UNVIABLE_DOMAIN_MISMATCH"


class DataGrain(StrEnum):
    """Actual empirical unit of analysis detected in verified raw datasets."""

    COMUNA = "comuna"
    REGION = "region"
    EMPRESA_O_ESTACION = "empresa_o_estacion"
    PAIS_ANIO = "pais_anio"
    SERIE_MACRO_NACIONAL = "serie_macro_nacional"
    OTRO = "otro"


class DataAlignmentReport(BaseModel):
    """Deterministic Gate 2.5 audit comparing 01_problem_spec.json against real downloaded data."""

    decision: DataAlignmentDecision
    detected_grain: DataGrain = DataGrain.OTRO
    is_chile_scoped_request: bool = True
    chile_row_count: int = Field(default=0, ge=0)
    total_effective_rows: int = Field(default=0, ge=0)
    chile_latest_year: int | None = None
    domain_overlap_terms: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    reframed: bool = False


class VerifiedDataFile(BaseModel):
    """Provenance record for a real downloaded open-data file."""

    local_path: str
    source_name: str
    source_url: str
    downloaded_at_utc: datetime
    http_status: int
    content_type: str | None = None
    sha256: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(ge=1)
    row_count: int = Field(ge=0)
    column_names: list[str] = Field(default_factory=list)
    license: str = "Unknown / Public Portal"
    encoding: str = "utf-8"
    delimiter: str | None = None
    header_row_index: int = Field(default=0, ge=0)
    sheet_name: str | None = None
    preamble_lines: list[str] = Field(default_factory=list)


class HumanInputRequest(BaseModel):
    """Details sent to Telegram when an indispensable source requires credentials."""

    credential_env_var: str
    provider_name: str
    reason: str
    instructions: str
    can_skip_to_fallback: bool = True


class DataManifestArtifact(BaseModel):
    """Output contract of Agent 2 (OpenDataScoutAgent)."""

    dnr_id: str
    project_slug: str
    status: DataManifestStatus
    verified_files: list[VerifiedDataFile] = Field(default_factory=list)
    failed_sources: list[str] = Field(default_factory=list)
    human_input_request: HumanInputRequest | None = None
    alignment_report: DataAlignmentReport | None = None
    notes: str = ""


# =============================================================================
# Phase 3: 03_eda_report.json
# =============================================================================


class EDAReportArtifact(BaseModel):
    """Output contract of Agent 3 (DataPrepEDAAgent)."""

    project_slug: str
    fetch_script_path: str
    clean_script_path: str
    processed_dataset_path: str
    data_dictionary_path: str
    row_count_clean: int = Field(ge=1)
    effective_target_rows: int | None = Field(default=None, ge=0)
    column_count: int = Field(ge=1)
    temporal_coverage: str | None = None
    missingness_summary: dict[str, float] = Field(default_factory=dict)
    outlier_notes: list[str] = Field(default_factory=list)
    preliminary_findings: list[str] = Field(min_length=1)
    data_schema_tests_passed: bool = False


# =============================================================================
# Phase 4: 04_modeling_result.json
# =============================================================================


class ModelComparisonRow(BaseModel):
    """Performance row for baseline or candidate model."""

    model_name: str
    is_baseline: bool = False
    primary_metric_name: str
    primary_metric_value: float
    secondary_metrics: dict[str, float] = Field(default_factory=dict)


class ModelingResultArtifact(BaseModel):
    """Output contract of Agent 4 (FeatureAndModelingAgent)."""

    project_slug: str
    split_strategy: Literal["temporal", "grouped", "stratified", "descriptive_inference"]
    train_script_module: str = "src.models.train"
    baseline_metric_value: float
    best_model_name: str
    best_model_metric_value: float
    beats_baseline: bool
    comparisons: list[ModelComparisonRow] = Field(min_length=1)
    top_features_or_shap: list[dict[str, float | str]] = Field(default_factory=list)
    exported_artifacts: list[str] = Field(default_factory=list)
    reproducibility_verified: bool = False


# =============================================================================
# Phase 5: 05_validation_card.json
# =============================================================================


class ReviewerDecision(StrEnum):
    APPROVE_MODEL = "APPROVE_MODEL"
    RETRY_MODELING = "RETRY_MODELING"
    PIVOT_TO_STATISTICAL_INSIGHT = "PIVOT_TO_STATISTICAL_INSIGHT"


class ValidationCardArtifact(BaseModel):
    """Output contract of Agent 5 (SkepticalSeniorReviewerAgent)."""

    project_slug: str
    decision: ReviewerDecision
    leakage_audit_passed: bool
    leakage_findings: list[str] = Field(default_factory=list)
    baseline_comparison_summary: str
    citizen_impact_translation: str
    limitations: list[str] = Field(min_length=1)
    model_card_path: str
    retry_instructions: str | None = None


# =============================================================================
# Phase 6: 06_deployment_card.json
# =============================================================================


class QualityGateResult(BaseModel):
    """Outcome of one deterministic pre-GitHub quality gate."""

    gate_name: str
    passed: bool
    details: str


class DeploymentCardArtifact(BaseModel):
    """Output contract of Agent 6 (SoftwareCraftAndPublisherAgent)."""

    project_slug: str
    dnr_id: str
    target_platform: Literal["hf_spaces", "vercel"]
    private_github_url: str | None = None
    preview_app_url: str | None = None
    preview_vercel_project: str | None = None
    public_github_url: str | None = None
    public_app_url: str | None = None
    quality_gates: list[QualityGateResult] = Field(default_factory=list)
    ux_review_passed: bool | None = None
    ux_score: float | None = Field(default=None, ge=0.0, le=10.0)
    ux_screenshot_paths: list[str] = Field(default_factory=list)
    ci_passed: bool | None = None
    ci_conclusion: str | None = None
    ci_run_url: str | None = None
    ci_fix_attempts: int = 0
    peer_review_rounds: int = 0
    peer_review_improved: bool | None = None
    launch_kit_path: str
    linkedin_draft: str = ""
    reddit_draft: str = ""
    x_draft: str = ""


# =============================================================================
# Phase 6b / Agent 7: 07_ux_review.json
# =============================================================================


class UXReviewDecision(StrEnum):
    APPROVE_UX = "APPROVE_UX"
    REVISE_UX = "REVISE_UX"


class UXFinding(BaseModel):
    """Single deterministic DOM/layout/console or visual UX finding."""

    code: str
    severity: Literal["critical", "warning"]
    viewport: Literal["desktop", "mobile", "both"] = "both"
    location: str
    message: str


class UXReviewArtifact(BaseModel):
    """Output contract of Agent 7 (UXVisualReviewerAgent)."""

    project_slug: str
    target_platform: Literal["hf_spaces", "vercel"]
    audited_url: str
    decision: UXReviewDecision
    ux_score: float = Field(ge=0.0, le=10.0)
    deterministic_ux_passed: bool
    console_error_count: int = Field(default=0, ge=0)
    failed_request_count: int = Field(default=0, ge=0)
    overlap_count: int = Field(default=0, ge=0)
    horizontal_overflow_viewports: list[str] = Field(default_factory=list)
    raw_identifier_leaks: list[str] = Field(default_factory=list)
    findings: list[UXFinding] = Field(default_factory=list)
    visual_strengths: list[str] = Field(default_factory=list)
    fix_instructions: str | None = None
    screenshot_paths: list[str] = Field(default_factory=list)
    used_vision_model: bool = False


# =============================================================================
# Phase 6c / Agent 8: 08_ci_guardian.json
# =============================================================================


class CIGuardianDecision(StrEnum):
    PASS_CI = "PASS_CI"
    FIX_APPLIED_PASS = "FIX_APPLIED_PASS"
    FAIL_CI = "FAIL_CI"
    NO_WORKFLOW_RUNS = "NO_WORKFLOW_RUNS"


class CIFailedStepInfo(BaseModel):
    """Failed GitHub Actions job/step extracted from a workflow run."""

    job_name: str
    step_name: str
    conclusion: str


class CIGuardianArtifact(BaseModel):
    """Output contract of Agent 8 (CIGuardianAgent — GitHub Actions monitor & auto-fixer)."""

    project_slug: str
    repo_full_name: str
    final_commit_sha: str
    decision: CIGuardianDecision
    ci_passed: bool
    workflow_run_id: int | None = None
    workflow_run_url: str | None = None
    conclusion: str = "unknown"
    attempts: int = Field(default=1, ge=1)
    fixes_applied: list[str] = Field(default_factory=list)
    failed_steps: list[CIFailedStepInfo] = Field(default_factory=list)
    failure_summary: str | None = None


# =============================================================================
# Phase 5.5 / Agent 5.5: 05b_peer_review.json
# =============================================================================


class ResidualDiagnostics(BaseModel):
    """Deterministic diagnostic metrics computed on `data/processed/predictions.csv` and `dataset_clean.csv`."""

    n_oof: int = Field(default=0, ge=0)
    residual_mean: float | None = None
    residual_std: float | None = None
    residual_lag1_autocorr: float | None = None
    outlier_share_3iqr: float = Field(default=0.0, ge=0.0, le=1.0)
    worst_slice_summary: str | None = None
    non_stationary_features: list[str] = Field(default_factory=list)


class PeerReviewHypothesis(BaseModel):
    """One falsifiable domain-agnostic improvement hypothesis proposed by Agent 5.5."""

    id: str = Field(min_length=2, max_length=24)
    axis: Literal["add_open_data", "feature_engineering", "model_benchmark", "framing_ux"]
    diagnosis: str = Field(min_length=10)
    hypothesis: str = Field(min_length=10)
    extra_data_queries: dict[str, list[str]] = Field(default_factory=dict)
    modeling_hints: dict[str, object] = Field(default_factory=dict)
    framing_adjustments: str | None = None
    expected_metric_direction: str = Field(min_length=3)


class PeerReviewRoundRecord(BaseModel):
    """Execution record for a single Peer Review iteration round."""

    round_number: int = Field(ge=1)
    triggered_by: list[str] = Field(default_factory=list)
    human_instruction: str | None = None
    hypotheses: list[PeerReviewHypothesis] = Field(default_factory=list, max_length=3)
    added_data_files: list[str] = Field(default_factory=list)
    before_metric_name: str
    before_baseline_value: float
    before_best_model_name: str
    before_best_metric_value: float
    before_beats_baseline: bool
    after_best_model_name: str | None = None
    after_best_metric_value: float | None = None
    after_beats_baseline: bool | None = None
    leakage_audit_passed: bool = False
    ux_audit_passed: bool = False
    outcome: Literal["IMPROVED_AND_KEPT", "HONEST_NULL_DOCUMENTED", "REVERTED"]
    decision_rationale: str = Field(min_length=5)
    commit_sha: str | None = None


class PeerReviewReportArtifact(BaseModel):
    """Output contract of Agent 5.5 (PeerReviewRefinementAgent): `05b_peer_review.json`."""

    project_slug: str
    rounds: list[PeerReviewRoundRecord] = Field(default_factory=list)
    final_beats_baseline: bool = False
    total_rounds_executed: int = Field(default=0, ge=0)
    promoted_rounds: int = Field(default=0, ge=0)
    experiments_doc_path: str = "docs/EXPERIMENTS.md"
