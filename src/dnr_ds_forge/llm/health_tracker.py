"""Multi-key rotation, 429 RPM/RPD cooldowns, and per-run token budget guard."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

DAILY_LIMIT_PATTERNS = (
    "rpd",
    "per day",
    "daily limit",
    "daily quota",
    "day limit",
    "requests per day",
    "tokens per day",
    "free-models-per-day",
    "quota exceeded for day",
)

GEMINI_TZ = ZoneInfo("America/Los_Angeles")


class BudgetExceededError(RuntimeError):
    """Raised when a run exceeds its configured token or per-phase call budget."""


def is_daily_quota_error(error_message: str) -> bool:
    """Heuristically classify whether a 429 message indicates a daily (RPD) limit."""
    lowered = error_message.lower()
    return any(pattern in lowered for pattern in DAILY_LIMIT_PATTERNS)


def next_utc_reset(now: datetime | None = None) -> datetime:
    """Return the next 00:05 UTC reset timestamp."""
    current = (now or datetime.now(UTC)).astimezone(UTC)
    candidate = current.replace(hour=0, minute=5, second=0, microsecond=0)
    if candidate <= current:
        candidate += timedelta(days=1)
    return candidate


def next_rpd_reset(provider: str, now: datetime | None = None) -> datetime:
    """Return provider-accurate daily quota reset (Pacific midnight for Gemini, UTC midnight otherwise)."""
    current = (now or datetime.now(UTC)).astimezone(UTC)
    if provider.strip().lower() == "gemini":
        local_now = current.astimezone(GEMINI_TZ)
        candidate = local_now.replace(hour=0, minute=5, second=0, microsecond=0)
        if candidate <= local_now:
            candidate += timedelta(days=1)
        return candidate.astimezone(UTC)
    return next_utc_reset(current)


@dataclass
class KeyState:
    cooldown_until: datetime | None = None
    reason: str | None = None
    consecutive_failures: int = 0
    permanently_disabled: bool = False


class KeyHealthTracker:
    """Tracks per-key and per-model health/cooldowns with round-robin selection."""

    def __init__(
        self,
        rpm_cooldown_seconds: int = 65,
        state_path: Path | None = None,
    ) -> None:
        self.rpm_cooldown_seconds = rpm_cooldown_seconds
        self.state_path = state_path
        self._key_states: dict[tuple[str, int], KeyState] = {}
        self._model_cooldowns: dict[tuple[str, str], datetime] = {}
        self._rr_cursor: dict[str, int] = {}
        if self.state_path and self.state_path.exists():
            self._load()

    def is_key_available(
        self, provider: str, key_index: int, now: datetime | None = None
    ) -> bool:
        current = (now or datetime.now(UTC)).astimezone(UTC)
        state = self._key_states.get((provider, key_index))
        if state is None:
            return True
        if state.permanently_disabled:
            return False
        return not (state.cooldown_until is not None and current < state.cooldown_until)

    def is_model_available(
        self, provider: str, model: str, now: datetime | None = None
    ) -> bool:
        current = (now or datetime.now(UTC)).astimezone(UTC)
        until = self._model_cooldowns.get((provider, model))
        if until is None:
            return True
        return current >= until

    def select_available_keys(
        self, provider: str, total_keys: int, now: datetime | None = None
    ) -> list[int]:
        """Return healthy key indices in round-robin order."""
        if total_keys <= 0:
            return []
        start = self._rr_cursor.get(provider, 0) % total_keys
        ordered = [(start + offset) % total_keys for offset in range(total_keys)]
        available = [idx for idx in ordered if self.is_key_available(provider, idx, now=now)]
        if available:
            self._rr_cursor[provider] = (available[0] + 1) % total_keys
        return available

    def mark_rate_limited(
        self,
        provider: str,
        key_index: int,
        error_message: str = "",
        retry_after_seconds: float | None = None,
        is_daily_limit: bool | None = None,
        now: datetime | None = None,
    ) -> datetime:
        current = (now or datetime.now(UTC)).astimezone(UTC)
        daily = is_daily_limit if is_daily_limit is not None else is_daily_quota_error(error_message)
        if daily:
            until = next_rpd_reset(provider, current)
            reason = "rpd_daily_limit"
        else:
            wait_seconds = max(float(self.rpm_cooldown_seconds), float(retry_after_seconds or 0.0))
            until = current + timedelta(seconds=wait_seconds)
            reason = "rpm_rate_limit"

        state = self._key_states.setdefault((provider, key_index), KeyState())
        state.cooldown_until = until
        state.reason = reason
        state.consecutive_failures += 1
        self._persist()
        return until

    def mark_auth_error(
        self,
        provider: str,
        key_index: int,
        reason: str = "auth_error",
        *,
        status_code: int | None = None,
        now: datetime | None = None,
    ) -> None:
        """Handle 401/403 without permanently killing valid keys on a single transient WAF 403."""
        current = (now or datetime.now(UTC)).astimezone(UTC)
        state = self._key_states.setdefault((provider, key_index), KeyState())
        state.reason = reason
        state.consecutive_failures += 1
        if status_code == 403:
            state.cooldown_until = current + timedelta(seconds=300)
        elif state.consecutive_failures >= 3:
            state.permanently_disabled = True
        else:
            state.cooldown_until = current + timedelta(seconds=120)
        self._persist()

    def mark_transient_failure(
        self,
        provider: str,
        key_index: int,
        cooldown_seconds: int = 20,
        reason: str = "transient_error",
        now: datetime | None = None,
    ) -> None:
        current = (now or datetime.now(UTC)).astimezone(UTC)
        state = self._key_states.setdefault((provider, key_index), KeyState())
        state.cooldown_until = current + timedelta(seconds=cooldown_seconds)
        state.reason = reason
        state.consecutive_failures += 1
        self._persist()

    def mark_model_unavailable(
        self,
        provider: str,
        model: str,
        cooldown_seconds: int = 3600,
        now: datetime | None = None,
    ) -> None:
        current = (now or datetime.now(UTC)).astimezone(UTC)
        self._model_cooldowns[(provider, model)] = current + timedelta(seconds=cooldown_seconds)
        self._persist()

    def mark_success(self, provider: str, key_index: int) -> None:
        state = self._key_states.setdefault((provider, key_index), KeyState())
        state.cooldown_until = None
        state.reason = None
        state.consecutive_failures = 0
        self._persist()

    def _persist(self) -> None:
        if not self.state_path:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "keys": {
                    f"{prov}:{idx}": {
                        "cooldown_until": st.cooldown_until.isoformat()
                        if st.cooldown_until
                        else None,
                        "reason": st.reason,
                        "consecutive_failures": st.consecutive_failures,
                        "permanently_disabled": st.permanently_disabled,
                    }
                    for (prov, idx), st in self._key_states.items()
                },
                "models": {
                    f"{prov}::{model}": until.isoformat()
                    for (prov, model), until in self._model_cooldowns.items()
                },
            }
            serialized = json.dumps(payload, indent=2)
            lock_path = self.state_path.with_suffix(".lock")
            with lock_path.open("a+", encoding="utf-8") as lock_fh:
                if fcntl is not None:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    fd, tmp_name = tempfile.mkstemp(
                        dir=str(self.state_path.parent),
                        prefix=".llm_health_",
                        suffix=".tmp",
                    )
                    try:
                        with os.fdopen(fd, "w", encoding="utf-8") as handle:
                            handle.write(serialized)
                            handle.flush()
                            os.fsync(handle.fileno())
                        os.replace(tmp_name, self.state_path)
                    except Exception:
                        if os.path.exists(tmp_name):
                            os.unlink(tmp_name)
                        raise
                finally:
                    if fcntl is not None:
                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass

    def _load(self) -> None:
        if not self.state_path or not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        now = datetime.now(UTC)
        for key_id, data in raw.get("keys", {}).items():
            if ":" not in key_id:
                continue
            prov, idx_str = key_id.rsplit(":", 1)
            try:
                idx = int(idx_str)
            except ValueError:
                continue
            until_raw = data.get("cooldown_until")
            until = datetime.fromisoformat(until_raw) if until_raw else None
            if until and until <= now and not data.get("permanently_disabled"):
                until = None
            self._key_states[(prov, idx)] = KeyState(
                cooldown_until=until,
                reason=data.get("reason"),
                consecutive_failures=int(data.get("consecutive_failures", 0)),
                permanently_disabled=bool(data.get("permanently_disabled", False)),
            )
        for model_key, until_raw in raw.get("models", {}).items():
            if "::" not in model_key:
                continue
            prov, model = model_key.split("::", 1)
            try:
                until = datetime.fromisoformat(until_raw)
            except ValueError:
                continue
            if until > now:
                self._model_cooldowns[(prov, model)] = until


@dataclass
class TokenBudgetGuard:
    """Enforces per-run total token cap and per-phase LLM call cap."""

    max_tokens_per_run: int = 600_000
    max_llm_calls_per_phase: int = 15
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls_by_phase: dict[str, int] = field(default_factory=dict)

    def check_can_call(self, phase: str) -> None:
        if self.total_tokens >= self.max_tokens_per_run:
            raise BudgetExceededError(
                f"Token budget exhausted ({self.total_tokens}/{self.max_tokens_per_run})."
            )
        phase_calls = self.calls_by_phase.get(phase, 0)
        if phase_calls >= self.max_llm_calls_per_phase:
            raise BudgetExceededError(
                f"Phase '{phase}' reached max LLM calls ({phase_calls}/{self.max_llm_calls_per_phase})."
            )

    def restore_usage(
        self,
        *,
        total_tokens: int = 0,
        calls_by_phase: dict[str, int] | None = None,
    ) -> None:
        """Restore persisted budget counters when resuming from a checkpoint."""
        self.total_tokens = max(self.total_tokens, int(total_tokens))
        if calls_by_phase:
            for phase, count in calls_by_phase.items():
                self.calls_by_phase[phase] = max(self.calls_by_phase.get(phase, 0), int(count))

    def record_usage(
        self,
        phase: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        *,
        count_call: bool = True,
    ) -> None:
        effective_total = total_tokens or (prompt_tokens + completion_tokens)
        self.prompt_tokens += max(0, prompt_tokens)
        self.completion_tokens += max(0, completion_tokens)
        self.total_tokens += max(0, effective_total)
        if count_call:
            self.calls_by_phase[phase] = self.calls_by_phase.get(phase, 0) + 1
