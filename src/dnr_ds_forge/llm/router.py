"""FreeLLMRouter: multi-provider routing, failover, and Pydantic JSON auto-repair."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from dnr_ds_forge.config import CapabilityTier, ForgeSettings, ProviderSpec
from dnr_ds_forge.llm.discovery import ModelDiscoveryService, ProviderDiscoveryResult
from dnr_ds_forge.llm.health_tracker import KeyHealthTracker, TokenBudgetGuard
from dnr_ds_forge.llm.providers import (
    GoogleGenAIProviderClient,
    LLMAuthError,
    LLMModelUnavailableError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    OpenAICompatibleProviderClient,
)

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

# Match both closed `<think>...</think>` AND truncated unclosed `<think>...` tails
THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", flags=re.DOTALL | re.IGNORECASE)
FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def _looks_like_echoed_schema(parsed: Any, response_model: type[BaseModel]) -> bool:
    """Detect when a weak/confused LLM echoed back the JSON Schema instead of a data instance."""
    if not isinstance(parsed, dict) or not parsed:
        return False
    schema_meta_keys = {"$defs", "properties", "required", "$schema"}
    has_schema_markers = bool(schema_meta_keys.intersection(parsed.keys())) or (
        parsed.get("type") == "object" and "title" in parsed and "properties" in parsed
    )
    if not has_schema_markers:
        return False
    model_fields = set(response_model.model_fields.keys())
    # Exclude coincidental overlap on "title" / "type" which are also common schema keywords
    distinctive_fields = model_fields - {"title", "type", "description", "properties", "required"}
    matched_distinctive = distinctive_fields.intersection(parsed.keys())
    return len(matched_distinctive) == 0


_GROQ_LARGE_PROMPT_TOKEN_THRESHOLD = 5500
_SMALL_CODING_MODEL_TOKENS = ("flash-lite", "8b-instant", "gpt-oss-20b")


def _estimate_prompt_tokens(system_prompt: str, user_prompt: str) -> int:
    """Conservative input token estimate (~3 chars/token for code/JSON/Spanish)."""
    return (len(system_prompt) + len(user_prompt)) // 3


def _reorder_route_for_prompt_size(
    route: list[tuple[str, str]],
    *,
    tier: CapabilityTier,
    estimated_input_tokens: int,
) -> list[tuple[str, str]]:
    """Defer low-TPM Groq and tiny models when prompts exceed free-tier TPM caps (~8k TPM)."""
    if estimated_input_tokens <= _GROQ_LARGE_PROMPT_TOKEN_THRESHOLD or len(route) <= 1:
        return route

    primary: list[tuple[str, str]] = []
    deferred_small: list[tuple[str, str]] = []
    deferred_groq: list[tuple[str, str]] = []
    for prov, model in route:
        low_model = model.lower()
        if prov == "groq":
            deferred_groq.append((prov, model))
        elif tier == CapabilityTier.CODING and any(tok in low_model for tok in _SMALL_CODING_MODEL_TOKENS):
            deferred_small.append((prov, model))
        else:
            primary.append((prov, model))
    return [*primary, *deferred_small, *deferred_groq]


def _provider_error_cooldown_seconds(exc: LLMProviderError) -> int:
    """Choose cooldown duration based on failure class (longer for 503/504/timeout outages)."""
    msg_lower = str(exc).lower()
    if exc.status_code in {502, 503, 504} or any(
        tok in msg_lower
        for tok in ("503", "504", "unavailable", "deadline_exceeded", "timed out", "overloaded")
    ):
        return 300
    return 60


class AllProvidersFailedError(RuntimeError):
    """Raised when every configured provider/key/model in the pool failed."""

    def __init__(self, message: str, attempts: list[str] | None = None) -> None:
        super().__init__(message)
        self.attempts = attempts or []


_UNCLOSED_FENCE_RE = re.compile(r"```(?:json)?\s*", flags=re.IGNORECASE)


def extract_json_payload(raw_text: str, *, expect_object: bool = False) -> Any:
    """Robustly parse JSON from model output (strips <think>, code fences, and surrounding prose).

    When ``expect_object=True`` (the default for Pydantic BaseModel parsing), only JSON objects
    (``dict``) are accepted and truncated top-level objects raise ``JSONDecodeError`` instead of
    accidentally extracting inner literals such as ``{}`` or ``[2]`` from embedded Python code.
    """
    cleaned = THINK_BLOCK_RE.sub("", raw_text).strip()
    if not cleaned:
        raise json.JSONDecodeError("Empty model output", raw_text, 0)

    # 1. Direct parse
    try:
        parsed_direct = json.loads(cleaned)
        if expect_object:
            if isinstance(parsed_direct, dict):
                return parsed_direct
            raise json.JSONDecodeError(
                f"Expected top-level JSON object, got {type(parsed_direct).__name__}",
                cleaned,
                0,
            )
        return parsed_direct
    except json.JSONDecodeError:
        pass

    # 2. Markdown fenced block(s)
    best_fenced: tuple[int, Any] | None = None
    for match in FENCED_JSON_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        try:
            parsed_block = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if expect_object and not isinstance(parsed_block, dict):
            continue
        if not isinstance(parsed_block, (dict, list)):
            continue
        span = len(candidate)
        if best_fenced is None or span > best_fenced[0]:
            best_fenced = (span, parsed_block)
    if best_fenced is not None:
        return best_fenced[1]

    # 3. Guard against truncated/malformed top-level JSON object (bare or inside an unclosed fence)
    # Never descend into string literals of a broken top-level object to extract inner `{}` or `[2]`.
    candidate_top = cleaned
    if candidate_top.startswith("```"):
        candidate_top = _UNCLOSED_FENCE_RE.sub("", candidate_top, count=1).strip()

    decoder = json.JSONDecoder()
    if candidate_top.startswith("{"):
        try:
            parsed_top, _ = decoder.raw_decode(candidate_top, 0)
            if isinstance(parsed_top, dict):
                return parsed_top
        except json.JSONDecodeError as exc:
            raise json.JSONDecodeError(
                f"Truncated or malformed top-level JSON object: {exc.msg}",
                candidate_top,
                exc.pos,
            ) from exc

    # 4. Prose-prefixed output: scan for the largest valid JSON object (or array when allowed)
    start_chars = ("{",) if expect_object else ("{", "[")
    best_scan: tuple[int, Any] | None = None
    for start_char in start_chars:
        idx = 0
        while True:
            pos = candidate_top.find(start_char, idx)
            if pos == -1:
                break
            try:
                parsed, end_pos = decoder.raw_decode(candidate_top, pos)
                if expect_object and not isinstance(parsed, dict):
                    idx = pos + 1
                    continue
                if isinstance(parsed, (dict, list)):
                    span = end_pos - pos
                    # Avoid treating a tiny `{}` snippet inside broken code/prose as a real payload
                    if isinstance(parsed, dict) and not parsed and len(candidate_top) > 20:
                        idx = end_pos
                        continue
                    if best_scan is None or span > best_scan[0]:
                        best_scan = (span, parsed)
                    idx = end_pos
                    continue
            except json.JSONDecodeError:
                pass
            idx = pos + 1

    if best_scan is not None:
        return best_scan[1]

    raise json.JSONDecodeError("Could not locate valid JSON in model output", cleaned, 0)


class FreeLLMRouter:
    """Routes prompts across configured free LLM providers with automatic failover."""

    def __init__(
        self,
        settings: ForgeSettings,
        discovery: ModelDiscoveryService | None = None,
        health_tracker: KeyHealthTracker | None = None,
        budget_guard: TokenBudgetGuard | None = None,
        google_client: GoogleGenAIProviderClient | None = None,
        openai_client: OpenAICompatibleProviderClient | None = None,
        max_models_per_provider: int = 5,
    ) -> None:
        self.settings = settings
        self.discovery = discovery or ModelDiscoveryService(settings)
        self.health_tracker = health_tracker or KeyHealthTracker(
            rpm_cooldown_seconds=settings.forge.llm.rpm_cooldown_seconds,
            state_path=settings.llm_health_path,
        )
        self.budget_guard = budget_guard or TokenBudgetGuard(
            max_tokens_per_run=settings.forge.budget.max_tokens_per_run,
            max_llm_calls_per_phase=settings.forge.budget.max_llm_calls_per_phase,
        )
        self.google_client = google_client or GoogleGenAIProviderClient(
            timeout_seconds=settings.forge.llm.request_timeout_seconds
        )
        self.openai_client = openai_client or OpenAICompatibleProviderClient(
            timeout_seconds=settings.forge.llm.request_timeout_seconds
        )
        self.max_models_per_provider = max_models_per_provider
        self._discovered: dict[str, ProviderDiscoveryResult] | None = None

    def get_discovered_models(
        self, force_refresh: bool = False
    ) -> dict[str, ProviderDiscoveryResult]:
        if self._discovered is None or force_refresh:
            self._discovered = self.discovery.discover_all(force_refresh=force_refresh)
        return self._discovered

    def build_route_plan(self, tier: CapabilityTier) -> list[tuple[str, str]]:
        """Build ordered (provider, model) candidates for a given capability tier."""
        discovered = self.get_discovered_models()
        provider_order = self.settings.providers_catalog.tier_provider_order.get(
            tier.value, list(discovered.keys())
        )
        route: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()

        for provider_name in provider_order:
            result = discovered.get(provider_name)
            if not result or not result.active_models:
                continue
            tier_models = result.ranked_by_tier.get(tier.value) or result.active_models
            for model in tier_models[: self.max_models_per_provider]:
                pair = (provider_name, model)
                if pair not in seen and self.health_tracker.is_model_available(provider_name, model):
                    seen.add(pair)
                    route.append(pair)
        return route

    def complete_text(
        self,
        *,
        tier: CapabilityTier,
        system_prompt: str,
        user_prompt: str,
        phase: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
        image_paths: list[Path] | None = None,
        count_toward_phase_limit: bool = True,
    ) -> LLMResponse:
        """Execute a completion across the multi-provider pool with key rotation & failover."""
        if count_toward_phase_limit:
            self.budget_guard.check_can_call(phase)
        route = self.build_route_plan(tier)
        if not route:
            raise AllProvidersFailedError(
                f"No active LLM providers/models available for tier '{tier.value}'. "
                "Run `ds-forge llm check` to diagnose API keys and discovery."
            )
        est_tokens = _estimate_prompt_tokens(system_prompt, user_prompt)
        route = _reorder_route_for_prompt_size(
            route, tier=tier, estimated_input_tokens=est_tokens
        )

        attempts: list[str] = []
        provider_outage_counts: dict[str, int] = {}
        skipped_outage_providers: set[str] = set()
        for provider_name, model in route:
            if provider_name in skipped_outage_providers:
                continue
            spec = self.settings.providers_catalog.providers[provider_name]
            keys = self.settings.provider_api_keys.get(provider_name, [])
            key_indices = self.health_tracker.select_available_keys(provider_name, len(keys))
            if not key_indices:
                attempts.append(f"{provider_name}/{model}: all keys in cooldown")
                continue

            for key_index in key_indices:
                api_key = keys[key_index]
                try:
                    response = self._invoke_provider(
                        spec=spec,
                        api_key=api_key,
                        key_index=key_index,
                        model=model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        json_mode=json_mode,
                        image_paths=image_paths,
                    )
                    self.health_tracker.mark_success(provider_name, key_index)
                    self.budget_guard.record_usage(
                        phase=phase,
                        prompt_tokens=response.prompt_tokens,
                        completion_tokens=response.completion_tokens,
                        total_tokens=response.total_tokens,
                        count_call=count_toward_phase_limit,
                    )
                    return response
                except LLMRateLimitError as exc:
                    err_lower = str(exc).lower()
                    is_model_token_cap = (
                        "request too large for model" in err_lower
                        or "reduce max_tokens" in err_lower
                        or "output tokens per minute" in err_lower
                    )
                    if is_model_token_cap:
                        self.health_tracker.mark_model_unavailable(
                            provider_name, model, cooldown_seconds=120
                        )
                        attempts.append(f"{provider_name}/{model}: model token cap ({exc})")
                        logger.warning(
                            "Model token cap on %s/%s; trying next model on provider.",
                            provider_name,
                            model,
                        )
                        break
                    # Groq enforces RPM/TPM buckets per model; with a single available key,
                    # cool down just this model so sibling Groq models remain immediately usable.
                    if (
                        provider_name == "groq"
                        and not exc.is_daily_limit
                        and len(key_indices) == 1
                    ):
                        model_cd = int(
                            max(
                                float(self.settings.forge.llm.rpm_cooldown_seconds),
                                float(exc.retry_after_seconds or 0.0),
                            )
                        )
                        self.health_tracker.mark_model_unavailable(
                            provider_name, model, cooldown_seconds=model_cd
                        )
                        attempts.append(f"{provider_name}[k{key_index}]/{model}: model 429 ({exc})")
                        logger.warning(
                            "Rate limited on %s/%s (cooldown=%ds); trying next model on provider.",
                            provider_name,
                            model,
                            model_cd,
                        )
                        break
                    self.health_tracker.mark_rate_limited(
                        provider=provider_name,
                        key_index=key_index,
                        error_message=str(exc),
                        retry_after_seconds=exc.retry_after_seconds,
                        is_daily_limit=exc.is_daily_limit,
                    )
                    attempts.append(f"{provider_name}[k{key_index}]/{model}: 429 ({exc})")
                    logger.warning("Rate limited on %s[k%d]/%s; rotating.", provider_name, key_index, model)
                    continue
                except LLMAuthError as exc:
                    self.health_tracker.mark_auth_error(
                        provider_name,
                        key_index,
                        reason=str(exc),
                        status_code=exc.status_code,
                    )
                    attempts.append(f"{provider_name}[k{key_index}]/{model}: auth error ({exc})")
                    logger.warning("Auth error on %s[k%d] (HTTP %s).", provider_name, key_index, exc.status_code)
                    continue
                except LLMModelUnavailableError as exc:
                    self.health_tracker.mark_model_unavailable(provider_name, model)
                    attempts.append(f"{provider_name}/{model}: unavailable ({exc})")
                    logger.warning("Model unavailable %s/%s; skipping model.", provider_name, model)
                    break
                except LLMProviderError as exc:
                    # Scope transient 503/504/empty-content/timeout failures to this model so sibling
                    # healthy models on the same provider can still be tried immediately, while
                    # circuit-breaking provider-wide 503/504/timeout outages after 2 consecutive hits.
                    cooldown = _provider_error_cooldown_seconds(exc)
                    self.health_tracker.mark_model_unavailable(
                        provider_name, model, cooldown_seconds=cooldown
                    )
                    attempts.append(f"{provider_name}[k{key_index}]/{model}: {exc}")
                    logger.warning(
                        "Provider error on %s/%s (cooldown=%ds): %s",
                        provider_name,
                        model,
                        cooldown,
                        exc,
                    )
                    if cooldown >= 300:
                        provider_outage_counts[provider_name] = (
                            provider_outage_counts.get(provider_name, 0) + 1
                        )
                        if provider_outage_counts[provider_name] >= 2:
                            skipped_outage_providers.add(provider_name)
                            for sib_prov, sib_model in route:
                                if sib_prov == provider_name and sib_model != model:
                                    self.health_tracker.mark_model_unavailable(
                                        sib_prov, sib_model, cooldown_seconds=cooldown
                                    )
                            logger.warning(
                                "Provider %s hit %d consecutive outage/timeout errors; "
                                "circuit-breaking remaining models for %ds.",
                                provider_name,
                                provider_outage_counts[provider_name],
                                cooldown,
                            )
                    break

        raise AllProvidersFailedError(
            f"All LLM attempts failed for tier '{tier.value}' in phase '{phase}'. "
            f"Summary: {' | '.join(attempts[:6])}",
            attempts=attempts,
        )

    def complete_structured(
        self,
        *,
        tier: CapabilityTier,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        phase: str,
        temperature: float = 0.15,
        max_tokens: int = 8192,
        image_paths: list[Path] | None = None,
    ) -> tuple[TModel, LLMResponse]:
        """Request JSON conforming to a Pydantic model with automatic schema repair retries."""
        schema_json = json.dumps(response_model.model_json_schema(), indent=2, ensure_ascii=False)
        enriched_system = (
            f"{system_prompt}\n\n"
            "CRITICAL OUTPUT REQUIREMENT:\n"
            "Respond ONLY with a single valid JSON DATA INSTANCE matching the JSON Schema below.\n"
            "Do NOT echo, copy, or return the JSON Schema definition itself (`$defs`, `properties`, `type: object`).\n"
            "Do NOT wrap the response in prose. Ensure all required fields and types match exactly.\n"
            f"JSON Schema:\n{schema_json}"
        )

        response = self.complete_text(
            tier=tier,
            system_prompt=enriched_system,
            user_prompt=user_prompt,
            phase=phase,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            image_paths=image_paths,
        )

        max_repairs = self.settings.forge.budget.max_json_repair_attempts
        last_raw = response.content
        last_error = ""

        for attempt in range(max_repairs + 1):
            parsed_json: Any = None
            try:
                parsed_json = extract_json_payload(last_raw, expect_object=True)
                validated = response_model.model_validate(parsed_json)
                return validated, response
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = str(exc)
                if attempt >= max_repairs:
                    break
                is_parse_or_truncation = isinstance(exc, json.JSONDecodeError)
                schema_echoed = _looks_like_echoed_schema(parsed_json, response_model)
                logger.warning(
                    "Structured output validation failed (attempt %d/%d, schema_echo=%s, parse_err=%s) for %s via %s/%s: %s",
                    attempt + 1,
                    max_repairs,
                    schema_echoed,
                    is_parse_or_truncation,
                    response_model.__name__,
                    response.provider,
                    response.model,
                    last_error[:300],
                )

                if schema_echoed:
                    # Cool down the schema-echoing model and re-run from the ORIGINAL task prompts
                    # so a different model generates real domain content instead of hallucinating from an empty schema.
                    self.health_tracker.mark_model_unavailable(
                        response.provider, response.model, cooldown_seconds=600
                    )
                    retry_user_prompt = (
                        f"{user_prompt}\n\n"
                        "CRITICAL CORRECTION: A previous attempt erroneously returned the JSON Schema "
                        "(`$defs`/`properties`) instead of a populated JSON instance. "
                        "Generate a REAL JSON object populated with concrete values for the task above."
                    )
                    response = self.complete_text(
                        tier=tier,
                        system_prompt=enriched_system,
                        user_prompt=retry_user_prompt,
                        phase=phase,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        json_mode=True,
                        image_paths=image_paths,
                        count_toward_phase_limit=False,
                    )
                    last_raw = response.content
                    continue

                if attempt >= 1 or is_parse_or_truncation:
                    # Rotate away if a model truncates/breaks JSON or repeatedly fails validation
                    self.health_tracker.mark_model_unavailable(
                        response.provider, response.model, cooldown_seconds=180
                    )

                if is_parse_or_truncation:
                    # Avoid bloating the prompt with 12 KB of broken/truncated JSON (which triggers timeouts);
                    # regenerate cleanly from the original task prompt with a slightly larger token ceiling.
                    retry_max_tokens = min(12288, max(max_tokens, int(max_tokens * 1.5)))
                    clean_retry_prompt = (
                        f"{user_prompt}\n\n"
                        "CRITICAL CORRECTION: The previous response was truncated or syntactically invalid JSON. "
                        "Keep values concise and return ONLY a single complete, valid JSON object matching the schema."
                    )
                    response = self.complete_text(
                        tier=tier,
                        system_prompt=enriched_system,
                        user_prompt=clean_retry_prompt,
                        phase=phase,
                        temperature=0.0,
                        max_tokens=retry_max_tokens,
                        json_mode=True,
                        image_paths=image_paths,
                        count_toward_phase_limit=False,
                    )
                    last_raw = response.content
                    continue

                repair_prompt = (
                    "The previous JSON response failed schema validation.\n"
                    f"Validation Error:\n{last_error[:1500]}\n\n"
                    f"Original Task Context (MUST preserve this exact topic, domain, and language):\n"
                    f"{user_prompt[:5000]}\n\n"
                    f"Target JSON Schema:\n{schema_json}\n\n"
                    f"Broken Output:\n{last_raw[:6000]}\n\n"
                    "Return ONLY the corrected, valid JSON DATA INSTANCE matching the schema for the Original Task Context above. "
                    "Preserve all real content verbatim, keep the requested language, and NEVER invent unrelated topics or placeholder text."
                )
                # Repair in the SAME capability tier so CODING/REASONING outputs aren't degraded by tiny 8B models,
                # and don't consume the phase's call budget with JSON repair retries.
                response = self.complete_text(
                    tier=tier,
                    system_prompt=(
                        "You are a strict JSON schema repair engine. Output ONLY a valid JSON DATA INSTANCE "
                        "(never the JSON Schema itself) matching the target schema and grounded strictly in "
                        "the Original Task Context, without any markdown or explanations."
                    ),
                    user_prompt=repair_prompt,
                    phase=phase,
                    temperature=0.0,
                    max_tokens=max_tokens,
                    json_mode=True,
                    count_toward_phase_limit=False,
                )
                last_raw = response.content

        raise ValueError(
            f"Failed to parse/validate {response_model.__name__} after {max_repairs} repair attempts. "
            f"Last error: {last_error}"
        )

    def _invoke_provider(
        self,
        *,
        spec: ProviderSpec,
        api_key: str,
        key_index: int,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        image_paths: list[Path] | None = None,
    ) -> LLMResponse:
        if spec.kind == "google_genai":
            return self.google_client.generate(
                api_key=api_key,
                key_index=key_index,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                image_paths=image_paths,
            )
        return self.openai_client.generate(
            spec=spec,
            api_key=api_key,
            key_index=key_index,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            image_paths=image_paths,
        )
