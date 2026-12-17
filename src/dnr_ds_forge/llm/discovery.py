"""Live model discovery with anti-deprecation filtering and 24h caching."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel, Field

from dnr_ds_forge.config import CapabilityTier, ForgeSettings, ProviderSpec

logger = logging.getLogger(__name__)


class ProviderDiscoveryResult(BaseModel):
    """Discovered active models for a single provider."""

    provider: str
    configured_keys: int = 0
    discovered_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    raw_model_count: int = 0
    active_models: list[str] = Field(default_factory=list)
    ranked_by_tier: dict[str, list[str]] = Field(default_factory=dict)
    error: str | None = None
    from_cache: bool = False


class DiscoveryCachePayload(BaseModel):
    """On-disk cache stored at state/active_models_cache.json."""

    updated_at_utc: datetime
    catalog_sha256: str | None = None
    providers: dict[str, ProviderDiscoveryResult] = Field(default_factory=dict)


def filter_and_rank_models(
    raw_models: list[str],
    spec: ProviderSpec,
) -> tuple[list[str], dict[str, list[str]]]:
    """Filter out deprecated/non-text models and rank surviving models per capability tier."""
    cleaned: list[str] = []
    seen: set[str] = set()

    excluded_prefixes = tuple(p.lower() for p in spec.excluded_prefixes)
    excluded_substrings = tuple(s.lower() for s in spec.excluded_substrings)

    for raw in raw_models:
        model_id = raw.strip()
        if model_id.startswith("models/"):
            model_id = model_id[len("models/") :]
        if not model_id or model_id in seen:
            continue
        lowered = model_id.lower()
        if excluded_prefixes and any(lowered.startswith(prefix) for prefix in excluded_prefixes):
            continue
        if excluded_substrings and any(sub in lowered for sub in excluded_substrings):
            continue
        seen.add(model_id)
        cleaned.append(model_id)

    ranked_by_tier: dict[str, list[str]] = {}
    for tier in CapabilityTier:
        preferences = [p.lower() for p in spec.preferred_models.get(tier.value, [])]
        tier_ranked: list[str] = []
        used: set[str] = set()

        for pref in preferences:
            # First exact match, then prefix match, then substring match
            exact_matches = [m for m in cleaned if m.lower() == pref and m not in used]
            prefix_matches = [
                m
                for m in cleaned
                if m.lower().startswith(pref) and m not in used and m not in exact_matches
            ]
            sub_matches = [
                m
                for m in cleaned
                if pref in m.lower()
                and m not in used
                and m not in exact_matches
                and m not in prefix_matches
            ]
            for match in (*exact_matches, *prefix_matches, *sub_matches):
                tier_ranked.append(match)
                used.add(match)

        # For REASONING & CODING tiers, do NOT append an open tail of tiny/weak unpreferred models
        # when preferred_models already matched >= 1 active model.
        strict_preferred_only = tier in {CapabilityTier.REASONING, CapabilityTier.CODING} and bool(
            preferences
        ) and bool(tier_ranked)
        if not strict_preferred_only:
            for model_id in cleaned:
                if model_id not in used:
                    tier_ranked.append(model_id)
                    used.add(model_id)

        ranked_by_tier[tier.value] = tier_ranked

    return cleaned, ranked_by_tier


def _is_zero_price(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return float(value) == 0.0
    text = str(value).strip()
    if not text:
        return False
    try:
        return float(text) == 0.0
    except ValueError:
        return False


class ModelDiscoveryService:
    """Queries live provider /models endpoints and caches non-deprecated models."""

    def __init__(
        self,
        settings: ForgeSettings,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self._external_http_client = http_client

    def discover_all(
        self,
        force_refresh: bool = False,
        only_configured: bool = True,
    ) -> dict[str, ProviderDiscoveryResult]:
        """Return active discovered models per provider, using 24h cache when valid."""
        cached = None if force_refresh else self._load_valid_cache()
        results: dict[str, ProviderDiscoveryResult] = {}

        for provider_name, spec in self.settings.providers_catalog.providers.items():
            if not spec.enabled:
                continue
            keys = self.settings.provider_api_keys.get(provider_name, [])
            if only_configured and not keys:
                continue

            if cached and provider_name in cached.providers:
                entry = cached.providers[provider_name]
                if entry.active_models and entry.error is None:
                    entry.configured_keys = len(keys)
                    entry.from_cache = True
                    results[provider_name] = entry
                    continue

            results[provider_name] = self._discover_single(provider_name, spec, keys)

        if results:
            self._save_cache(results)
        return results

    def _discover_single(
        self,
        provider_name: str,
        spec: ProviderSpec,
        keys: list[str],
    ) -> ProviderDiscoveryResult:
        if not keys:
            return ProviderDiscoveryResult(
                provider=provider_name,
                configured_keys=0,
                error="No API key configured",
            )

        last_error: str | None = None
        for key in keys:
            try:
                if spec.discovery_mode == "google_genai_list":
                    raw_models = self._list_google_genai_models(key)
                elif spec.discovery_mode == "openrouter_free_models":
                    raw_models = self._list_openrouter_free_models(spec, key)
                else:
                    raw_models = self._list_openai_compatible_models(spec, key)

                active_models, ranked_by_tier = filter_and_rank_models(raw_models, spec)
                return ProviderDiscoveryResult(
                    provider=provider_name,
                    configured_keys=len(keys),
                    raw_model_count=len(raw_models),
                    active_models=active_models,
                    ranked_by_tier=ranked_by_tier,
                    error=None if active_models else "No active text models passed filters",
                    from_cache=False,
                )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Discovery failed for %s with one key: %s", provider_name, last_error)

        return ProviderDiscoveryResult(
            provider=provider_name,
            configured_keys=len(keys),
            error=last_error or "Unknown discovery failure",
            from_cache=False,
        )

    def _list_google_genai_models(self, api_key: str) -> list[str]:
        client = genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(
                timeout=25_000,
                retry_options=genai_types.HttpRetryOptions(attempts=1),
            ),
        )
        discovered: list[str] = []
        for model in client.models.list():
            name = getattr(model, "name", None) or ""
            if not name:
                continue
            supported = (
                getattr(model, "supported_actions", None)
                or getattr(model, "supported_generation_methods", None)
                or []
            )
            if supported:
                supported_lower = {str(item).lower() for item in supported}
                if "generatecontent" not in supported_lower:
                    continue
            discovered.append(name)
        return discovered

    def _list_openai_compatible_models(self, spec: ProviderSpec, api_key: str) -> list[str]:
        if not spec.base_url:
            raise ValueError(f"Provider {spec.name} is missing base_url")
        url = f"{spec.base_url.rstrip('/')}/models"
        headers = {"Authorization": f"Bearer {api_key}"}
        payload = self._http_get_json(url, headers=headers)
        items = payload.get("data", []) if isinstance(payload, dict) else []
        models: list[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("active") is False:
                continue
            model_id = item.get("id")
            if isinstance(model_id, str) and model_id.strip():
                models.append(model_id.strip())
        return models

    def _list_openrouter_free_models(self, spec: ProviderSpec, api_key: str) -> list[str]:
        if not spec.base_url:
            raise ValueError("OpenRouter provider is missing base_url")
        url = f"{spec.base_url.rstrip('/')}/models"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://github.com/surzua/dnr-ds-forge",
            "X-Title": "dnr-ds-forge",
        }
        payload = self._http_get_json(url, headers=headers)
        items = payload.get("data", []) if isinstance(payload, dict) else []
        models: list[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            model_id = item.get("id")
            if not isinstance(model_id, str) or not model_id.strip():
                continue
            pricing = item.get("pricing") or {}
            prompt_free = _is_zero_price(pricing.get("prompt"))
            completion_free = _is_zero_price(pricing.get("completion"))
            if spec.require_free_pricing and not (prompt_free and completion_free):
                continue
            # Also skip non-text output modalities when reported by OpenRouter
            arch = item.get("architecture") or {}
            output_modalities = arch.get("output_modalities")
            if isinstance(output_modalities, list) and "text" not in output_modalities:
                continue
            models.append(model_id.strip())
        return models

    def _http_get_json(self, url: str, headers: dict[str, str]) -> Any:
        timeout = min(30, self.settings.forge.llm.request_timeout_seconds)
        if self._external_http_client is not None:
            response = self._external_http_client.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            return response.json()
        with httpx.Client(timeout=timeout) as client:
            response = client.get(url, headers=headers)
            response.raise_for_status()
            return response.json()

    def _catalog_fingerprint(self) -> str:
        raw = self.settings.providers_catalog.model_dump_json()
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _load_valid_cache(self) -> DiscoveryCachePayload | None:
        cache_path = self.settings.models_cache_path
        if not cache_path.exists():
            return None
        try:
            payload = DiscoveryCachePayload.model_validate_json(
                cache_path.read_text(encoding="utf-8")
            )
        except Exception:
            return None
        if payload.catalog_sha256 and payload.catalog_sha256 != self._catalog_fingerprint():
            return None
        ttl = timedelta(hours=self.settings.forge.llm.discovery_cache_ttl_hours)
        if datetime.now(UTC) - payload.updated_at_utc.astimezone(UTC) > ttl:
            return None
        return payload

    def _save_cache(self, results: dict[str, ProviderDiscoveryResult]) -> None:
        cache_path = self.settings.models_cache_path
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = DiscoveryCachePayload(
                updated_at_utc=datetime.now(UTC),
                catalog_sha256=self._catalog_fingerprint(),
                providers=results,
            )
            cache_path.write_text(
                json.dumps(payload.model_dump(mode="json"), indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.debug("Could not write model discovery cache: %s", exc)
