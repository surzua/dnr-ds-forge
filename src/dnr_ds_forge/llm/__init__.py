"""Multi-LLM free-tier pool with live anti-deprecation discovery and JSON auto-repair."""

from dnr_ds_forge.llm.discovery import ModelDiscoveryService, ProviderDiscoveryResult
from dnr_ds_forge.llm.health_tracker import (
    BudgetExceededError,
    KeyHealthTracker,
    TokenBudgetGuard,
)
from dnr_ds_forge.llm.providers import (
    LLMAuthError,
    LLMModelUnavailableError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
)
from dnr_ds_forge.llm.router import AllProvidersFailedError, FreeLLMRouter, extract_json_payload

__all__ = [
    "AllProvidersFailedError",
    "BudgetExceededError",
    "FreeLLMRouter",
    "KeyHealthTracker",
    "LLMAuthError",
    "LLMModelUnavailableError",
    "LLMProviderError",
    "LLMRateLimitError",
    "LLMResponse",
    "ModelDiscoveryService",
    "ProviderDiscoveryResult",
    "TokenBudgetGuard",
    "extract_json_payload",
]
