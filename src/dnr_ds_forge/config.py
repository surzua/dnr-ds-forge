"""Typed configuration loader combining .env and YAML configs."""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class CapabilityTier(StrEnum):
    """LLM routing tiers matching task complexity and latency needs."""

    REASONING = "reasoning"
    CODING = "coding"
    STRUCTURED_FAST = "structured_fast"


class TriageWeightsConfig(BaseModel):
    community_impact: float = 0.40
    ds_rigor: float = 0.35
    open_data_viability: float = 0.25


class TriageConfig(BaseModel):
    weights: TriageWeightsConfig = Field(default_factory=TriageWeightsConfig)
    min_composite_score: float = 6.5
    fallback_queue_size: int = 3


class IntakeConfig(BaseModel):
    default_window_days: int = 7
    require_evaluation_status: str = "accepted"
    require_publication_status: str = "unpublished"
    max_candidates_for_llm: int = 25


class BudgetConfig(BaseModel):
    max_tokens_per_run: int = 600_000
    max_llm_calls_per_phase: int = 15
    max_json_repair_attempts: int = 3


class LLMRuntimeConfig(BaseModel):
    discovery_cache_ttl_hours: int = 24
    request_timeout_seconds: int = 90
    rpm_cooldown_seconds: int = 65
    cache_path: str = "state/active_models_cache.json"
    health_state_path: str = "state/llm_health.json"


class SandboxConfig(BaseModel):
    command_timeout_seconds: int = 180
    max_self_heal_attempts: int = 3
    min_verified_rows: int = 30
    max_single_file_mb: int = 25
    max_repo_size_mb: int = 45


class ModelingConfig(BaseModel):
    max_review_retries: int = 2
    suspicious_r2_threshold: float = 0.995
    suspicious_auc_threshold: float = 0.995
    min_relative_improvement: float = 0.005
    install_optional_packages: bool = True


class PeerReviewConfig(BaseModel):
    """Configuration for Agent 5.5 (Post-v1 Peer Review & Iterative Refinement)."""

    enabled: bool = True
    min_rounds: int = Field(default=1, ge=0, le=3)
    max_rounds: int = Field(default=3, ge=1, le=5)
    stop_when_baseline_beaten: bool = True
    allow_new_data_fetch: bool = True
    require_ux_audit_each_round: bool = True
    forbid_internal_jargon_in_ui: bool = True
    min_improvement_to_promote: float = 0.005
    max_extra_tokens_per_round: int = 45_000


class PathsConfig(BaseModel):
    runs_dir: str = "runs"
    workspaces_dir: str = "workspaces"
    state_dir: str = "state"


class ProjectConfig(BaseModel):
    name: str = "dnr-ds-forge"
    timezone: str = "America/Santiago"


class ForgeYamlConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    intake: IntakeConfig = Field(default_factory=IntakeConfig)
    triage: TriageConfig = Field(default_factory=TriageConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    llm: LLMRuntimeConfig = Field(default_factory=LLMRuntimeConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    modeling: ModelingConfig = Field(default_factory=ModelingConfig)
    peer_review: PeerReviewConfig = Field(default_factory=PeerReviewConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)


class ProviderSpec(BaseModel):
    """Static metadata and anti-deprecation filters for one LLM provider."""

    name: str = ""
    enabled: bool = True
    optional: bool = False
    kind: Literal["google_genai", "openai_compatible"]
    base_url: str | None = None
    env_keys: list[str] = Field(default_factory=list)
    discovery_mode: Literal[
        "google_genai_list", "openai_models", "openrouter_free_models"
    ] = "openai_models"
    require_free_pricing: bool = False
    excluded_prefixes: list[str] = Field(default_factory=list)
    excluded_substrings: list[str] = Field(default_factory=list)
    preferred_models: dict[str, list[str]] = Field(default_factory=dict)


class ProvidersCatalog(BaseModel):
    providers: dict[str, ProviderSpec] = Field(default_factory=dict)
    tier_provider_order: dict[str, list[str]] = Field(default_factory=dict)


class ForgeSettings(BaseModel):
    """Unified runtime settings for dnr-ds-forge."""

    root_dir: Path
    forge: ForgeYamlConfig
    providers_catalog: ProvidersCatalog
    provider_api_keys: dict[str, list[str]] = Field(default_factory=dict)

    dnr_local_history_path: Path | None = None
    dnr_local_repo_path: Path | None = None
    dnr_github_repo: str = "surzua/DNR"

    github_owner: str = "surzua"
    github_pat: str | None = None
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    hf_username: str | None = None
    hf_token: str | None = None
    vercel_token: str | None = None

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        path = Path(rel_or_abs)
        return path if path.is_absolute() else (self.root_dir / path)

    @property
    def runs_dir(self) -> Path:
        return self.resolve_path(self.forge.paths.runs_dir)

    @property
    def workspaces_dir(self) -> Path:
        return self.resolve_path(self.forge.paths.workspaces_dir)

    @property
    def state_dir(self) -> Path:
        return self.resolve_path(self.forge.paths.state_dir)

    @property
    def models_cache_path(self) -> Path:
        return self.resolve_path(self.forge.llm.cache_path)

    @property
    def llm_health_path(self) -> Path:
        return self.resolve_path(self.forge.llm.health_state_path)

    def configured_providers(self) -> list[str]:
        return [
            name
            for name, spec in self.providers_catalog.providers.items()
            if spec.enabled and bool(self.provider_api_keys.get(name))
        ]


def parse_env_key_list(env_vars: list[str], environ: dict[str, str] | None = None) -> list[str]:
    """Parse comma-separated API keys across plural and singular env var names."""
    source = environ if environ is not None else os.environ
    keys: list[str] = []
    seen: set[str] = set()
    for var_name in env_vars:
        raw = source.get(var_name, "")
        if not raw:
            continue
        for token in raw.split(","):
            cleaned = token.strip().strip('"').strip("'")
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                keys.append(cleaned)
    return keys


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root containing pyproject.toml and config/forge.yaml."""
    candidates = [
        (start or Path.cwd()).resolve(),
        Path(__file__).resolve().parents[2],
    ]
    for base in candidates:
        for current in [base, *base.parents]:
            if (current / "config" / "forge.yaml").exists():
                return current
    return (start or Path.cwd()).resolve()


def load_settings(
    root_dir: Path | None = None,
    env_file: Path | None = None,
    override_env: bool = False,
) -> ForgeSettings:
    """Load .env, config/forge.yaml, and config/llm_providers.yaml into ForgeSettings."""
    resolved_root = (root_dir or find_project_root()).resolve()
    dotenv_path = env_file or (resolved_root / ".env")
    if dotenv_path.exists():
        load_dotenv(dotenv_path=dotenv_path, override=override_env)

    forge_yaml_path = resolved_root / "config" / "forge.yaml"
    forge_data = (
        yaml.safe_load(forge_yaml_path.read_text(encoding="utf-8"))
        if forge_yaml_path.exists()
        else {}
    ) or {}
    forge_cfg = ForgeYamlConfig.model_validate(forge_data)

    providers_yaml_path = resolved_root / "config" / "llm_providers.yaml"
    providers_data = (
        yaml.safe_load(providers_yaml_path.read_text(encoding="utf-8"))
        if providers_yaml_path.exists()
        else {}
    ) or {}
    catalog = ProvidersCatalog.model_validate(providers_data)
    for provider_name, spec in catalog.providers.items():
        spec.name = provider_name

    provider_keys: dict[str, list[str]] = {}
    for provider_name, spec in catalog.providers.items():
        keys = parse_env_key_list(spec.env_keys)
        if keys:
            provider_keys[provider_name] = keys

    dnr_history_raw = os.getenv("DNR_LOCAL_HISTORY_PATH", "").strip()
    dnr_repo_raw = os.getenv("DNR_LOCAL_REPO_PATH", "").strip()

    return ForgeSettings(
        root_dir=resolved_root,
        forge=forge_cfg,
        providers_catalog=catalog,
        provider_api_keys=provider_keys,
        dnr_local_history_path=Path(dnr_history_raw) if dnr_history_raw else None,
        dnr_local_repo_path=Path(dnr_repo_raw) if dnr_repo_raw else None,
        dnr_github_repo=os.getenv("DNR_GITHUB_REPO", "surzua/DNR").strip() or "surzua/DNR",
        github_owner=os.getenv("GITHUB_OWNER", "surzua").strip() or "surzua",
        github_pat=os.getenv("GITHUB_PAT", "").strip() or None,
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip() or None,
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip() or None,
        hf_username=os.getenv("HF_USERNAME", "").strip() or None,
        hf_token=os.getenv("HF_TOKEN", "").strip() or None,
        vercel_token=os.getenv("VERCEL_TOKEN", "").strip() or None,
    )
