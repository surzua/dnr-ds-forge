"""Base class for pipeline agents with structured logging and artifact persistence."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from dnr_ds_forge.config import CapabilityTier, ForgeSettings
from dnr_ds_forge.contracts.run_state import RunCheckpoint
from dnr_ds_forge.llm.providers import LLMResponse
from dnr_ds_forge.llm.router import FreeLLMRouter

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass
class AgentContext:
    """Shared execution context passed into every pipeline agent."""

    run_id: str
    run_dir: Path
    artifacts_dir: Path
    settings: ForgeSettings
    router: FreeLLMRouter
    checkpoint: RunCheckpoint


class BaseAgent:
    """Shared helpers for artifact I/O, structured LLM calls, and token accounting."""

    name: str = "BaseAgent"
    phase_name: str = "generic"

    def __init__(self, context: AgentContext) -> None:
        self.ctx = context
        self.logger = logging.getLogger(f"dnr_ds_forge.agents.{self.name}")

    def save_artifact(self, filename: str, artifact: BaseModel) -> Path:
        self.ctx.artifacts_dir.mkdir(parents=True, exist_ok=True)
        path = self.ctx.artifacts_dir / filename
        path.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")
        self.logger.info("[%s] Saved artifact %s", self.name, path)
        return path

    def load_artifact(self, filename: str, model_cls: type[TModel]) -> TModel:
        path = self.ctx.artifacts_dir / filename
        return model_cls.model_validate_json(path.read_text(encoding="utf-8"))

    def call_structured(
        self,
        *,
        tier: CapabilityTier,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        temperature: float = 0.15,
        max_tokens: int = 4096,
        image_paths: list[Path] | None = None,
    ) -> tuple[TModel, LLMResponse]:
        kwargs: dict[str, object] = {
            "tier": tier,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response_model": response_model,
            "phase": self.phase_name,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if image_paths:
            kwargs["image_paths"] = image_paths
        parsed, response = self.ctx.router.complete_structured(**kwargs)  # type: ignore[arg-type]
        self.ctx.checkpoint.tokens_used = self.ctx.router.budget_guard.total_tokens
        self.ctx.checkpoint.llm_calls_by_phase = dict(self.ctx.router.budget_guard.calls_by_phase)
        self.logger.info(
            "[%s] LLM %s/%s completed in %dms (tokens=%d)",
            self.name,
            response.provider,
            response.model,
            response.latency_ms,
            response.total_tokens,
        )
        return parsed, response
