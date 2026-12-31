"""Provider client wrappers for Google GenAI and OpenAI-compatible free endpoints."""

from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path
from typing import Any

import httpx
from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel

from dnr_ds_forge.config import ProviderSpec
from dnr_ds_forge.llm.health_tracker import is_daily_quota_error


class LLMProviderError(RuntimeError):
    """Base error raised by LLM provider clients."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMRateLimitError(LLMProviderError):
    """Raised on HTTP 429 or explicit quota exhaustion."""

    def __init__(
        self,
        message: str,
        retry_after_seconds: float | None = None,
        is_daily_limit: bool | None = None,
    ) -> None:
        super().__init__(message, status_code=429)
        self.retry_after_seconds = retry_after_seconds
        self.is_daily_limit = (
            is_daily_limit if is_daily_limit is not None else is_daily_quota_error(message)
        )


class LLMAuthError(LLMProviderError):
    """Raised on HTTP 401/403/402 authentication or billing errors."""


class LLMModelUnavailableError(LLMProviderError):
    """Raised on HTTP 404 or deprecated/unsupported model errors."""


class LLMResponse(BaseModel):
    """Normalized LLM completion response."""

    provider: str
    model: str
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    key_index: int = 0
    images_stripped: bool = False


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value.strip()))
    except ValueError:
        return None


def _extract_error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                return str(err.get("message") or data)
            if isinstance(err, str):
                return err
            return str(data)
    except Exception:
        pass
    return response.text[:400]


class GoogleGenAIProviderClient:
    """Thin wrapper over the official google-genai SDK."""

    def __init__(self, timeout_seconds: int = 90) -> None:
        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        *,
        api_key: str,
        key_index: int,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
        image_paths: list[Path] | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        client = genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(
                timeout=max(5, int(self.timeout_seconds)) * 1000,
                retry_options=genai_types.HttpRetryOptions(attempts=1),
            ),
        )
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            "automatic_function_calling": genai_types.AutomaticFunctionCallingConfig(disable=True),
        }
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        contents: Any = user_prompt
        valid_images = [p for p in (image_paths or []) if p.is_file()]
        if valid_images:
            parts: list[Any] = [user_prompt]
            for img_path in valid_images:
                mime = mimetypes.guess_type(str(img_path))[0] or "image/png"
                parts.append(
                    genai_types.Part.from_bytes(
                        data=img_path.read_bytes(),
                        mime_type=mime,
                    )
                )
            contents = parts

        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=genai_types.GenerateContentConfig(**config_kwargs),
            )
        except Exception as exc:
            self._translate_exception(exc)

        try:
            content = (getattr(response, "text", None) or "").strip()
        except Exception as exc:
            raise LLMProviderError(f"Gemini model {model} failed extracting text: {exc}") from exc
        if not content:
            raise LLMProviderError(f"Gemini model {model} returned empty content.")

        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_token_count", 0) or (prompt_tokens + completion_tokens)
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        return LLMResponse(
            provider="gemini",
            model=model,
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=elapsed_ms,
            key_index=key_index,
        )

    @staticmethod
    def _translate_exception(exc: Exception) -> None:
        msg = str(exc)
        lowered = msg.lower()
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code == 429 or "429" in lowered or "resource_exhausted" in lowered or "quota" in lowered:
            raise LLMRateLimitError(msg) from exc
        if code in (401, 403) or "api_key_invalid" in lowered or "permission_denied" in lowered:
            raise LLMAuthError(msg, status_code=code if isinstance(code, int) else 401) from exc
        if code == 404 or "not_found" in lowered or "deprecated" in lowered:
            raise LLMModelUnavailableError(msg, status_code=404) from exc
        raise LLMProviderError(msg, status_code=code if isinstance(code, int) else None) from exc


class OpenAICompatibleProviderClient:
    """REST client for OpenAI-compatible chat completion APIs (NVIDIA, Groq, OpenRouter, etc.)."""

    def __init__(
        self,
        timeout_seconds: int = 90,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._external_http_client = http_client

    def generate(
        self,
        *,
        spec: ProviderSpec,
        api_key: str,
        key_index: int,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
        image_paths: list[Path] | None = None,
    ) -> LLMResponse:
        if not spec.base_url:
            raise LLMProviderError(f"Provider {spec.name} is missing base_url.")

        url = f"{spec.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if spec.name == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/surzua/dnr-ds-forge"
            headers["X-Title"] = "dnr-ds-forge"

        valid_images = [p for p in (image_paths or []) if p.is_file()]
        user_content: Any = user_prompt
        if valid_images:
            blocks: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
            for img_path in valid_images:
                mime = mimetypes.guess_type(str(img_path))[0] or "image/png"
                b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                blocks.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    }
                )
            user_content = blocks

        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
            if spec.name == "nvidia":
                # Avoid NVIDIA reasoning models burning max_tokens in reasoning_content and returning null content.
                body["chat_template_kwargs"] = {"enable_thinking": False}

        start = time.perf_counter()
        response = self._post(url, headers=headers, json_body=body)

        images_stripped = False
        # Some free endpoints reject multimodal content, response_format, or chat_template_kwargs with HTTP 400/422; retry cleanly.
        if response.status_code in {400, 422} and (
            valid_images or json_mode or "chat_template_kwargs" in body
        ):
            err_text = _extract_error_message(response).lower()
            retry_clean = False
            if valid_images and (
                "image" in err_text
                or "vision" in err_text
                or "multimodal" in err_text
                or "content" in err_text
                or "string" in err_text
            ):
                body["messages"][1]["content"] = user_prompt
                images_stripped = True
                retry_clean = True
            if "chat_template_kwargs" in body and ("chat_template" in err_text or "thinking" in err_text or "extra" in err_text):
                body.pop("chat_template_kwargs", None)
                retry_clean = True
            # Exclude Groq's `json_validate_failed` from stripping response_format (avoids burning 2x tokens)
            if (
                json_mode
                and "json_validate_failed" not in err_text
                and ("response_format" in err_text or "json_object" in err_text or "json" in err_text)
            ):
                body.pop("response_format", None)
                retry_clean = True
            if retry_clean:
                response = self._post(url, headers=headers, json_body=body)

        self._raise_for_status(response, provider=spec.name, model=model)
        try:
            data = response.json()
        except Exception as exc:
            raise LLMProviderError(
                f"{spec.name}/{model} returned invalid JSON body: {exc}"
            ) from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMProviderError(f"{spec.name}/{model} returned no choices.")
        message = choices[0].get("message") or {}
        content = (message.get("content") or "").strip()
        if not content:
            raise LLMProviderError(f"{spec.name}/{model} returned empty message content.")

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        return LLMResponse(
            provider=spec.name,
            model=model,
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=elapsed_ms,
            key_index=key_index,
            images_stripped=images_stripped,
        )

    def _post(
        self, url: str, headers: dict[str, str], json_body: dict[str, Any]
    ) -> httpx.Response:
        try:
            if self._external_http_client is not None:
                return self._external_http_client.post(
                    url, headers=headers, json=json_body, timeout=self.timeout_seconds
                )
            with httpx.Client(timeout=self.timeout_seconds) as client:
                return client.post(url, headers=headers, json=json_body)
        except httpx.TimeoutException as exc:
            raise LLMProviderError(f"Request timed out after {self.timeout_seconds}s") from exc
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise LLMProviderError(f"HTTP transport error: {exc}") from exc

    @staticmethod
    def _raise_for_status(response: httpx.Response, provider: str, model: str) -> None:
        code = response.status_code
        if 200 <= code < 300:
            return
        detail = _extract_error_message(response)
        msg = f"[{provider}/{model}] HTTP {code}: {detail}"
        if code == 429:
            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            raise LLMRateLimitError(msg, retry_after_seconds=retry_after)
        if code == 402:
            # Payment required on a single model (e.g. OpenRouter free model turned paid): disable model, not key
            raise LLMModelUnavailableError(msg, status_code=402)
        if code in (401, 403):
            raise LLMAuthError(msg, status_code=code)
        if code == 404:
            raise LLMModelUnavailableError(msg, status_code=404)
        detail_lower = detail.lower()
        if code == 400 and any(
            marker in detail_lower
            for marker in (
                "degraded",
                "cannot be invoked",
                "decommissioned",
                "model_not_found",
                "does not exist",
                "not a valid model",
            )
        ):
            raise LLMModelUnavailableError(msg, status_code=400)
        raise LLMProviderError(msg, status_code=code)
