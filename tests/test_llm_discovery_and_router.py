"""Unit tests for anti-deprecation model discovery, key health tracking, and FreeLLMRouter."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

from dnr_ds_forge.config import (
    CapabilityTier,
    ForgeSettings,
    ForgeYamlConfig,
    ProvidersCatalog,
    ProviderSpec,
)
from dnr_ds_forge.llm.discovery import (
    ModelDiscoveryService,
    ProviderDiscoveryResult,
    filter_and_rank_models,
)
from dnr_ds_forge.llm.health_tracker import (
    BudgetExceededError,
    KeyHealthTracker,
    TokenBudgetGuard,
)
from dnr_ds_forge.llm.providers import (
    LLMRateLimitError,
    LLMResponse,
)
from dnr_ds_forge.llm.router import FreeLLMRouter, extract_json_payload


def _build_test_settings(tmp_path: Path, keys: dict[str, list[str]] | None = None) -> ForgeSettings:
    catalog = ProvidersCatalog(
        providers={
            "gemini": ProviderSpec(
                name="gemini",
                kind="google_genai",
                env_keys=["GEMINI_API_KEYS"],
                discovery_mode="google_genai_list",
                excluded_prefixes=["gemini-1.0", "gemini-1.5", "gemini-2.0", "gemini-2.5"],
                excluded_substrings=["embedding", "tts", "imagen"],
                preferred_models={
                    "reasoning": ["gemini-4-hydrogen", "gemini-3.8-flash"],
                    "coding": ["gemini-3.8-flash", "gemini-3.5-flash-lite"],
                    "structured_fast": ["gemini-3.5-flash-lite"],
                },
            ),
            "groq": ProviderSpec(
                name="groq",
                kind="openai_compatible",
                base_url="https://api.groq.com/openai/v1",
                env_keys=["GROQ_API_KEYS"],
                discovery_mode="openai_models",
                excluded_substrings=["whisper", "guard", "tts"],
                preferred_models={
                    "reasoning": ["openai/gpt-oss-120b"],
                    "coding": ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"],
                    "structured_fast": ["openai/gpt-oss-20b"],
                },
            ),
            "openrouter": ProviderSpec(
                name="openrouter",
                kind="openai_compatible",
                base_url="https://openrouter.ai/api/v1",
                env_keys=["OPENROUTER_API_KEYS"],
                discovery_mode="openrouter_free_models",
                require_free_pricing=True,
                excluded_substrings=["embed", "guard"],
                preferred_models={
                    "reasoning": ["deepseek/deepseek-r1"],
                    "coding": ["qwen/qwen4"],
                    "structured_fast": ["nvidia/nemotron"],
                },
            ),
        },
        tier_provider_order={
            "reasoning": ["gemini", "groq", "openrouter"],
            "coding": ["groq", "gemini", "openrouter"],
            "structured_fast": ["groq", "gemini", "openrouter"],
        },
    )
    return ForgeSettings(
        root_dir=tmp_path,
        forge=ForgeYamlConfig(),
        providers_catalog=catalog,
        provider_api_keys=keys
        or {
            "gemini": ["gem-key-1", "gem-key-2"],
            "groq": ["groq-key-1"],
            "openrouter": ["or-key-1"],
        },
    )


def test_filter_and_rank_models_excludes_deprecated_gemini_families() -> None:
    spec = ProviderSpec(
        name="gemini",
        kind="google_genai",
        excluded_prefixes=["gemini-1.0", "gemini-1.5", "gemini-2.0", "gemini-2.5"],
        excluded_substrings=["embedding", "tts", "imagen"],
        preferred_models={
            "reasoning": ["gemini-4-hydrogen", "gemini-3.8-flash"],
            "coding": ["gemini-3.8-flash"],
            "structured_fast": ["gemini-3.5-flash-lite"],
        },
    )
    raw = [
        "models/gemini-1.5-pro",
        "models/gemini-2.0-flash",
        "models/gemini-2.5-pro",
        "models/text-embedding-004",
        "models/gemini-3.5-flash-lite",
        "models/gemini-3.8-flash",
        "models/gemini-4-hydrogen",
        "models/imagen-4.0",
    ]
    active, ranked = filter_and_rank_models(raw, spec)
    assert active == ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]
    assert ranked["reasoning"][0] == "gemini-4-hydrogen"
    assert ranked["reasoning"][1] == "gemini-3.8-flash"
    assert ranked["structured_fast"][0] == "gemini-3.5-flash-lite"


def test_openrouter_discovery_selects_only_zero_price_text_models(tmp_path: Path) -> None:
    settings = _build_test_settings(tmp_path, keys={"openrouter": ["or-key-1"]})

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models")
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "openai/gpt-5",
                        "pricing": {"prompt": "0.00001", "completion": "0.00003"},
                        "architecture": {"output_modalities": ["text"]},
                    },
                    {
                        "id": "nvidia/nemotron-3.5-lightning:free",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "architecture": {"output_modalities": ["text"]},
                    },
                    {
                        "id": "deepseek/deepseek-r1:free",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "architecture": {"output_modalities": ["text"]},
                    },
                    {
                        "id": "some/image-gen:free",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "architecture": {"output_modalities": ["image"]},
                    },
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    service = ModelDiscoveryService(settings, http_client=client)
    results = service.discover_all(force_refresh=True)
    or_res = results["openrouter"]
    assert or_res.error is None
    assert set(or_res.active_models) == {
        "nvidia/nemotron-3.5-lightning:free",
        "deepseek/deepseek-r1:free",
    }
    assert or_res.ranked_by_tier["reasoning"][0] == "deepseek/deepseek-r1:free"
    assert or_res.ranked_by_tier["structured_fast"][0] == "nvidia/nemotron-3.5-lightning:free"

    # Subsequent call without force_refresh reads cache cleanly
    cached = service.discover_all(force_refresh=False)
    assert cached["openrouter"].from_cache is True


def test_health_tracker_rpm_vs_rpd_cooldowns() -> None:
    tracker = KeyHealthTracker(rpm_cooldown_seconds=65)
    t0 = datetime(2026, 12, 15, 10, 0, 0, tzinfo=UTC)

    # RPM limit puts key 0 on 65s cooldown
    until_rpm = tracker.mark_rate_limited("gemini", 0, error_message="429 too many requests", now=t0)
    assert until_rpm == t0 + timedelta(seconds=65)
    assert tracker.is_key_available("gemini", 0, now=t0 + timedelta(seconds=30)) is False
    assert tracker.is_key_available("gemini", 0, now=t0 + timedelta(seconds=66)) is True

    # RPD daily limit on Gemini resets at 00:05 America/Los_Angeles (08:05 UTC in Dec PST)
    until_rpd = tracker.mark_rate_limited(
        "gemini", 1, error_message="Quota exceeded: requests per day (RPD)", now=t0
    )
    assert until_rpd == datetime(2026, 12, 16, 8, 5, 0, tzinfo=UTC)
    assert tracker.is_key_available("gemini", 1, now=t0 + timedelta(hours=5)) is False
    assert tracker.is_key_available("gemini", 1, now=datetime(2026, 12, 16, 8, 6, 0, tzinfo=UTC)) is True

    # Non-Gemini provider resets at 00:05 UTC next day
    until_groq = tracker.mark_rate_limited(
        "groq", 0, error_message="Quota exceeded: requests per day (RPD)", now=t0
    )
    assert until_groq == datetime(2026, 12, 16, 0, 5, 0, tzinfo=UTC)


def test_token_budget_guard_enforces_limits() -> None:
    guard = TokenBudgetGuard(max_tokens_per_run=1000, max_llm_calls_per_phase=2)
    guard.check_can_call("triage")
    guard.record_usage("triage", prompt_tokens=200, completion_tokens=100)
    guard.check_can_call("triage")
    guard.record_usage("triage", prompt_tokens=200, completion_tokens=100)

    with pytest.raises(BudgetExceededError, match="max LLM calls"):
        guard.check_can_call("triage")

    guard.record_usage("framing", total_tokens=500)
    with pytest.raises(BudgetExceededError, match="Token budget exhausted"):
        guard.check_can_call("framing")


def test_extract_json_payload_handles_think_tags_and_fences() -> None:
    raw = '<think>Analyzing schema...</think>\n```json\n{"score": 8.5, "ok": true}\n```'
    parsed = extract_json_payload(raw)
    assert parsed == {"score": 8.5, "ok": True}


class _DummyStructuredOutput(BaseModel):
    project_slug: str
    score: float


class _StubDiscovery:
    def __init__(self, mapping: dict[str, ProviderDiscoveryResult]) -> None:
        self.mapping = mapping

    def discover_all(self, force_refresh: bool = False, only_configured: bool = True):
        return self.mapping


class _FakeGoogleClient:
    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[int, str]] = []

    def generate(self, *, api_key, key_index, model, **kwargs) -> LLMResponse:
        self.calls.append((key_index, model))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeOpenAIClient:
    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, int, str]] = []

    def generate(self, *, spec, api_key, key_index, model, **kwargs) -> LLMResponse:
        self.calls.append((spec.name, key_index, model))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_router_rotates_keys_on_429_and_repairs_invalid_json(tmp_path: Path) -> None:
    settings = _build_test_settings(
        tmp_path,
        keys={"gemini": ["g1", "g2"], "groq": ["q1"]},
    )
    discovery = _StubDiscovery(
        {
            "gemini": ProviderDiscoveryResult(
                provider="gemini",
                configured_keys=2,
                active_models=["gemini-4-hydrogen"],
                ranked_by_tier={
                    "reasoning": ["gemini-4-hydrogen"],
                    "structured_fast": ["gemini-4-hydrogen"],
                },
            ),
            "groq": ProviderDiscoveryResult(
                provider="groq",
                configured_keys=1,
                active_models=["openai/gpt-oss-20b"],
                ranked_by_tier={
                    "reasoning": ["openai/gpt-oss-20b"],
                    "structured_fast": ["openai/gpt-oss-20b"],
                },
            ),
        }
    )

    # First Gemini key returns 429; second Gemini key returns broken JSON; same REASONING tier repairs it!
    google_stub = _FakeGoogleClient(
        [
            LLMRateLimitError("429 RPM limit"),
            LLMResponse(
                provider="gemini",
                model="gemini-4-hydrogen",
                content='{"project_slug": "cortes-luz-chile", "score": "not-a-float"}',
                total_tokens=150,
                key_index=1,
            ),
            LLMResponse(
                provider="gemini",
                model="gemini-4-hydrogen",
                content='{"project_slug": "cortes-luz-chile", "score": 8.75}',
                total_tokens=80,
                key_index=1,
            ),
        ]
    )
    openai_stub = _FakeOpenAIClient([])

    router = FreeLLMRouter(
        settings=settings,
        discovery=discovery,  # type: ignore[arg-type]
        google_client=google_stub,  # type: ignore[arg-type]
        openai_client=openai_stub,  # type: ignore[arg-type]
    )

    parsed, final_resp = router.complete_structured(
        tier=CapabilityTier.REASONING,
        system_prompt="Return structured result.",
        user_prompt="Evaluate.",
        response_model=_DummyStructuredOutput,
        phase="triage",
    )

    assert parsed.project_slug == "cortes-luz-chile"
    assert parsed.score == 8.75
    assert final_resp.provider == "gemini"
    # Key 0 got 429, immediately rotated to key 1; repair stayed in same REASONING tier (no 8B downgrade)
    assert google_stub.calls == [
        (0, "gemini-4-hydrogen"),
        (1, "gemini-4-hydrogen"),
        (1, "gemini-4-hydrogen"),
    ]
    assert openai_stub.calls == []
    assert router.budget_guard.total_tokens == 230
    assert router.budget_guard.calls_by_phase["triage"] == 1  # repair didn't burn phase call cap
    assert router.health_tracker.is_key_available("gemini", 0) is False
    assert router.health_tracker.is_key_available("gemini", 1) is True
