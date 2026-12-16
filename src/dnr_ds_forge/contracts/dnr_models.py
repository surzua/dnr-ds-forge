"""Compatible Pydantic models for reading DNR (v0.2 / v0.3) history entries."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DNRDataSource(BaseModel):
    """Data source entry attached to a DNR opportunity (v0.2 and v0.3 compatible)."""

    model_config = ConfigDict(extra="allow")

    name: str
    type: str | None = None
    potential_url_or_query: str | None = None
    friction_level: str | None = None
    verification_status: str | None = None
    verification_checked_at: str | None = None
    verification_url: str | None = None
    verification_http_status: int | None = None
    verification_content_type: str | None = None
    verification_error: str | None = None
    editorial_status: str | None = None
    supports_claims: list[str] = Field(default_factory=list)
    source_validity_note: str | None = None


class DNRMetrics(BaseModel):
    """Post-publication metrics tracked by DNR."""

    model_config = ConfigDict(extra="allow")

    visits: int = 0
    task_completions: int = 0
    share_clicks: int = 0
    corrections: int = 0
    hours_invested: float = 0.0
    measured_at: str | None = None


class DNRHistoryEntry(BaseModel):
    """Opportunity entry stored in DNR/data/history.json."""

    model_config = ConfigDict(extra="allow")

    id: str
    timestamp: datetime
    topic: str
    market_scope: str | None = None
    category: str | None = None
    viral_hook_type: str | None = None
    analytical_angle: str | None = None
    data_sources: list[DNRDataSource] = Field(default_factory=list)
    feasibility_score: float | None = None
    virality_score: float | None = None
    recommended_deliverable: str | None = None
    fast_execution_strategy: str | None = None
    trigger_article_title: str | None = None
    trigger_article_url: str | None = None

    status: str | None = None
    evaluation_status: str | None = None
    rejection_reason: str | None = None
    delivery_status: str | None = None
    publication_status: str | None = None
    published_at: str | None = None
    product_url: str | None = None
    publication_notes: str | None = None

    metrics: DNRMetrics | None = None

    # v0.3 enrichment fields
    audience: str | None = None
    user_need: str | None = None
    user_action: str | None = None
    product_type: str | None = None
    product_inputs: str | None = None
    product_output: str | None = None
    share_reason: str | None = None
    delivery_format: str | None = None
    differentiator: str | None = None
    known_facts: list[str] = Field(default_factory=list)
    hypotheses_to_test: list[str] = Field(default_factory=list)
    verification_plan: list[str] = Field(default_factory=list)
    reported_facts: list[str] = Field(default_factory=list)
    corroborated_facts: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    user_money_impact: str | None = None
    selection_scores: dict[str, Any] = Field(default_factory=dict)
    priority_score: float | None = None

    @field_validator("timestamp", mode="before")
    @classmethod
    def _ensure_utc_datetime(cls, value: Any) -> datetime:
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=UTC)
        if isinstance(value, str):
            normalized = value.strip()
            if normalized.endswith("Z"):
                normalized = normalized[:-1] + "+00:00"
            parsed = datetime.fromisoformat(normalized)
            return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
        raise ValueError(f"Unsupported timestamp value: {value!r}")

    def compact_summary(self) -> dict[str, Any]:
        """Return a token-efficient summary dict suitable for LLM triage prompts."""
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat(),
            "topic": self.topic,
            "market_scope": self.market_scope,
            "category": self.category,
            "analytical_angle": self.analytical_angle,
            "recommended_deliverable": self.recommended_deliverable,
            "product_type": self.product_type,
            "audience": self.audience,
            "user_need": self.user_need,
            "fast_execution_strategy": self.fast_execution_strategy,
            "trigger_article_title": self.trigger_article_title,
            "trigger_article_url": self.trigger_article_url,
            "feasibility_score": self.feasibility_score,
            "virality_score": self.virality_score,
            "priority_score": self.priority_score,
            "known_facts": self.known_facts[:5],
            "hypotheses_to_test": self.hypotheses_to_test[:5],
            "data_sources": [
                {
                    "name": ds.name,
                    "type": ds.type,
                    "url": ds.potential_url_or_query,
                    "verification_url": ds.verification_url,
                    "verification_http_status": ds.verification_http_status,
                    "friction": ds.friction_level,
                    "verification_status": ds.verification_status,
                }
                for ds in self.data_sources[:5]
            ],
        }
