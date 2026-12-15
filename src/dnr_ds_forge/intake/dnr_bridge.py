"""Bridge between dnr-ds-forge and Data Newsjacking Radar (DNR)."""

from __future__ import annotations

import base64
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from dnr_ds_forge.config import ForgeSettings
from dnr_ds_forge.contracts.dnr_models import DNRHistoryEntry

logger = logging.getLogger(__name__)


class DNRBridgeError(RuntimeError):
    """Raised when DNR history cannot be loaded from local disk or GitHub."""


class DNRBridge:
    """Reads DNR/data/history.json locally with GitHub Contents API fallback."""

    def __init__(
        self,
        settings: ForgeSettings,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self._external_http_client = http_client

    def load_all_entries(self, history_path_override: Path | None = None) -> list[DNRHistoryEntry]:
        """Load and validate all DNR history entries from local file or GitHub fallback."""
        raw_items = self._read_raw_history(history_path_override=history_path_override)
        entries: list[DNRHistoryEntry] = []
        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict):
                continue
            try:
                entries.append(DNRHistoryEntry.model_validate(item))
            except Exception as exc:
                logger.warning("Skipping malformed DNR entry at index %d: %s", idx, exc)
        return entries

    def fetch_candidates(
        self,
        *,
        window_days: int | None = None,
        reference_time_utc: datetime | None = None,
        exclude_ids: set[str] | None = None,
        history_path_override: Path | None = None,
    ) -> tuple[list[DNRHistoryEntry], datetime, datetime]:
        """Return accepted + unpublished DNR entries within the trailing N-day UTC window."""
        days = window_days if window_days is not None else self.settings.forge.intake.default_window_days
        window_end = (reference_time_utc or datetime.now(UTC)).astimezone(UTC)
        window_start = window_end - timedelta(days=days)
        excluded = exclude_ids or set()

        req_eval = self.settings.forge.intake.require_evaluation_status.lower()
        req_pub = self.settings.forge.intake.require_publication_status.lower()

        all_entries = self.load_all_entries(history_path_override=history_path_override)
        matched: list[DNRHistoryEntry] = []
        for entry in all_entries:
            if entry.id in excluded:
                continue
            if not (window_start <= entry.timestamp <= window_end):
                continue
            if (entry.evaluation_status or "").strip().lower() != req_eval:
                continue
            if (entry.publication_status or "").strip().lower() != req_pub:
                continue
            matched.append(entry)

        matched.sort(
            key=lambda e: (
                e.priority_score if e.priority_score is not None else -1.0,
                e.virality_score if e.virality_score is not None else -1.0,
                e.feasibility_score if e.feasibility_score is not None else -1.0,
                e.timestamp.timestamp(),
            ),
            reverse=True,
        )

        limit = self.settings.forge.intake.max_candidates_for_llm
        return matched[:limit], window_start, window_end

    def get_entry_by_id(
        self, dnr_id: str, history_path_override: Path | None = None
    ) -> DNRHistoryEntry | None:
        for entry in self.load_all_entries(history_path_override=history_path_override):
            if entry.id == dnr_id:
                return entry
        return None

    def _read_raw_history(self, history_path_override: Path | None = None) -> list[Any]:
        local_path = history_path_override or self.settings.dnr_local_history_path
        if local_path and local_path.exists():
            logger.info("Loading DNR history from local path: %s", local_path)
            data = json.loads(local_path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                raise DNRBridgeError(f"Expected JSON list in {local_path}, got {type(data).__name__}")
            return data

        logger.info(
            "Local DNR history not found (%s); falling back to GitHub repo %s",
            local_path,
            self.settings.dnr_github_repo,
        )
        return self._fetch_history_from_github()

    def _fetch_history_from_github(self) -> list[Any]:
        repo = self.settings.dnr_github_repo
        url = f"https://api.github.com/repos/{repo}/contents/data/history.json"
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.settings.github_pat:
            headers["Authorization"] = f"Bearer {self.settings.github_pat}"

        try:
            if self._external_http_client is not None:
                response = self._external_http_client.get(url, headers=headers, timeout=30)
            else:
                with httpx.Client(timeout=30) as client:
                    response = client.get(url, headers=headers)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise DNRBridgeError(
                f"Failed to load DNR history from GitHub ({repo}): {exc}"
            ) from exc

        payload = response.json()
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and payload.get("encoding") == "base64" and payload.get("content"):
            decoded = base64.b64decode(payload["content"]).decode("utf-8")
            parsed = json.loads(decoded)
            if isinstance(parsed, list):
                return parsed
        if isinstance(payload, dict) and payload.get("download_url"):
            download_url = str(payload["download_url"])
            if self._external_http_client is not None:
                raw_resp = self._external_http_client.get(download_url, headers=headers, timeout=30)
            else:
                with httpx.Client(timeout=30) as client:
                    raw_resp = client.get(download_url, headers=headers)
            raw_resp.raise_for_status()
            parsed = raw_resp.json()
            if isinstance(parsed, list):
                return parsed

        raise DNRBridgeError(f"Unexpected GitHub Contents API response for {repo}/data/history.json")
