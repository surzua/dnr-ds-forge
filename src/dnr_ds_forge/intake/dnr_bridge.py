"""Bridge between dnr-ds-forge and Data Newsjacking Radar (DNR)."""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from dnr_ds_forge.config import ForgeSettings
from dnr_ds_forge.contracts.dnr_models import DNRHistoryEntry

logger = logging.getLogger(__name__)


class DNRBridgeError(RuntimeError):
    """Raised when DNR history cannot be loaded or updated locally or via GitHub."""


@dataclass
class DNRPublishSyncResult:
    """Summary of closing the publication lifecycle loop back into DNR."""

    dnr_id: str
    product_url: str
    local_updated: bool = False
    local_method: str | None = None
    github_updated: bool = False
    github_commit_sha: str | None = None
    already_published: bool = False
    warnings: list[str] | None = None

    def summary_text(self) -> str:
        parts: list[str] = []
        if self.local_updated:
            parts.append(f"local ({self.local_method or 'ok'})")
        if self.github_updated:
            sha = f"@{self.github_commit_sha[:7]}" if self.github_commit_sha else ""
            parts.append(f"GitHub{sha}")
        if self.already_published and not parts:
            parts.append("ya estaba marcado como published")
        base = " + ".join(parts) if parts else "sin actualización aplicada"
        if self.warnings:
            return f"{base} (avisos: {'; '.join(self.warnings)})"
        return base


def _validate_http_url(url: str) -> str:
    cleaned = url.strip()
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"product_url must not contain whitespace, got: {url!r}")
    try:
        parsed_httpx = httpx.URL(cleaned)
    except (httpx.InvalidURL, ValueError) as exc:
        raise ValueError(f"product_url must be a valid HTTP(S) URL, got: {url!r}") from exc
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or not parsed_httpx.host:
        raise ValueError(f"product_url must be a valid HTTP(S) URL, got: {url!r}")
    return cleaned


def _apply_mark_published_to_raw_list(
    raw_items: list[Any],
    *,
    dnr_id: str,
    product_url: str,
    notes: str | None = None,
    published_at_utc: datetime | None = None,
) -> tuple[bool, bool]:
    """Mutate matching DNR dict in-place using DNR's exact `HistoryEntry.mark_published()` schema.

    Returns ``(changed, already_published_same_url)``.
    """
    timestamp_iso = (published_at_utc or datetime.now(UTC)).astimezone(UTC).isoformat().replace("+00:00", "Z")
    for item in raw_items:
        if not isinstance(item, dict) or str(item.get("id", "")) != dnr_id:
            continue
        eval_status = str(item.get("evaluation_status") or "").strip().lower()
        if eval_status and eval_status != "accepted":
            raise DNRBridgeError(
                f"DNR entry '{dnr_id}' has evaluation_status={eval_status!r} and cannot be marked published."
            )
        if (
            str(item.get("publication_status") or "").strip().lower() == "published"
            and str(item.get("product_url") or "").strip() == product_url
            and (notes is None or str(item.get("publication_notes") or "").strip() == notes.strip())
        ):
            return False, True

        if not item.get("selected_at"):
            item["selected_at"] = timestamp_iso
        item["publication_status"] = "published"
        item["published_at"] = timestamp_iso
        item["archived_at"] = None
        item["product_url"] = product_url
        if notes is not None:
            item["publication_notes"] = notes.strip() or None
        return True, False

    raise DNRBridgeError(f"DNR entry '{dnr_id}' not found in data/history.json.")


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
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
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
        # Git Blobs API supports files > 1 MB without stale CDN caching on raw.githubusercontent.com
        if isinstance(payload, dict) and payload.get("sha"):
            blob_url = f"https://api.github.com/repos/{repo}/git/blobs/{payload['sha']}"
            try:
                if self._external_http_client is not None:
                    blob_resp = self._external_http_client.get(blob_url, headers=headers, timeout=30)
                else:
                    with httpx.Client(timeout=30) as client:
                        blob_resp = client.get(blob_url, headers=headers)
                if blob_resp.status_code == 200:
                    blob_data = blob_resp.json()
                    if blob_data.get("encoding") == "base64" and blob_data.get("content"):
                        decoded = base64.b64decode(blob_data["content"]).decode("utf-8")
                        parsed = json.loads(decoded)
                        if isinstance(parsed, list):
                            return parsed
            except Exception as exc:
                logger.warning("Git Blobs API fallback failed for %s: %s", repo, exc)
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

    def mark_published(
        self,
        *,
        dnr_id: str,
        product_url: str,
        notes: str | None = None,
        history_path_override: Path | None = None,
        sync_github: bool = True,
        timeout_seconds: int = 45,
    ) -> DNRPublishSyncResult:
        """Mark a DNR opportunity as published locally (`--mark-published`) and/or via GitHub API."""
        clean_url = _validate_http_url(product_url)
        warnings: list[str] = []
        result = DNRPublishSyncResult(dnr_id=dnr_id, product_url=clean_url, warnings=warnings)

        # 1. Local update (either explicit history override or DNR repo CLI)
        if history_path_override is not None:
            changed, already = self._mark_published_local_file(
                history_path_override,
                dnr_id=dnr_id,
                product_url=clean_url,
                notes=notes,
            )
            result.local_updated = changed
            result.local_method = "json_override"
            result.already_published = already
        else:
            local_repo = self.settings.dnr_local_repo_path
            local_history = self.settings.dnr_local_history_path
            if local_repo and (local_repo / "main.py").is_file():
                try:
                    self._mark_published_via_local_cli(
                        local_repo,
                        dnr_id=dnr_id,
                        product_url=clean_url,
                        notes=notes,
                        timeout_seconds=timeout_seconds,
                    )
                    result.local_updated = True
                    result.local_method = "dnr_cli"
                except DNRBridgeError as exc:
                    warnings.append(f"CLI local DNR falló ({exc})")
                    if local_history and local_history.is_file():
                        changed, already = self._mark_published_local_file(
                            local_history,
                            dnr_id=dnr_id,
                            product_url=clean_url,
                            notes=notes,
                        )
                        result.local_updated = changed
                        result.local_method = "local_json_fallback"
                        result.already_published = already
            elif local_history and local_history.is_file():
                changed, already = self._mark_published_local_file(
                    local_history,
                    dnr_id=dnr_id,
                    product_url=clean_url,
                    notes=notes,
                )
                result.local_updated = changed
                result.local_method = "local_json"
                result.already_published = already

        # 2. GitHub Contents API synchronization (surzua/DNR)
        if sync_github and self.settings.github_pat:
            try:
                gh_changed, gh_already, commit_sha = self._mark_published_via_github(
                    dnr_id=dnr_id,
                    product_url=clean_url,
                    notes=notes,
                )
                result.github_updated = gh_changed
                result.github_commit_sha = commit_sha
                if gh_already:
                    result.already_published = True
            except DNRBridgeError as exc:
                if not result.local_updated and not result.already_published:
                    raise
                warnings.append(f"sync GitHub DNR omitido ({exc})")
        elif sync_github and not result.local_updated and not result.already_published:
            raise DNRBridgeError(
                "Cannot mark DNR entry published: neither local DNR repo/history nor GITHUB_PAT is available."
            )

        if not warnings:
            result.warnings = None
        return result

    def _mark_published_via_local_cli(
        self,
        dnr_repo_path: Path,
        *,
        dnr_id: str,
        product_url: str,
        notes: str | None = None,
        timeout_seconds: int = 45,
    ) -> None:
        """Invoke `python main.py --mark-published <id> --product-url <url>` inside DNR."""
        venv_python = dnr_repo_path / ".venv" / "bin" / "python"
        python_bin = str(venv_python) if venv_python.is_file() else sys.executable
        cmd = [
            python_bin,
            "main.py",
            "--mark-published",
            dnr_id,
            "--product-url",
            product_url,
        ]
        if notes:
            cmd.extend(["--publication-notes", notes.strip()])

        proc = subprocess.run(
            cmd,
            cwd=str(dnr_repo_path),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            err = f"{proc.stdout}\n{proc.stderr}".strip()[:400]
            raise DNRBridgeError(
                f"DNR CLI --mark-published failed (rc={proc.returncode}): {err}"
            )
        logger.info("Marked DNR entry '%s' published via local CLI (%s).", dnr_id, dnr_repo_path)

    def _mark_published_local_file(
        self,
        history_path: Path,
        *,
        dnr_id: str,
        product_url: str,
        notes: str | None = None,
    ) -> tuple[bool, bool]:
        if not history_path.is_file():
            raise DNRBridgeError(f"Local DNR history file not found: {history_path}")
        raw_items = json.loads(history_path.read_text(encoding="utf-8"))
        if not isinstance(raw_items, list):
            raise DNRBridgeError(f"Expected JSON list in {history_path}")
        changed, already = _apply_mark_published_to_raw_list(
            raw_items,
            dnr_id=dnr_id,
            product_url=product_url,
            notes=notes,
        )
        if changed:
            self._write_json_atomic(history_path, raw_items)
            logger.info("Marked DNR entry '%s' published in %s.", dnr_id, history_path)
        return changed, already

    def _mark_published_via_github(
        self,
        *,
        dnr_id: str,
        product_url: str,
        notes: str | None = None,
    ) -> tuple[bool, bool, str | None]:
        repo = self.settings.dnr_github_repo
        pat = self.settings.github_pat
        if not pat:
            raise DNRBridgeError("GITHUB_PAT is required to update DNR history on GitHub.")

        url = f"https://api.github.com/repos/{repo}/contents/data/history.json"
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Authorization": f"Bearer {pat}",
            "User-Agent": "dnr-ds-forge/0.1",
        }

        def _req(method: str, req_url: str, **kwargs: Any) -> httpx.Response:
            if self._external_http_client is not None:
                return self._external_http_client.request(method, req_url, headers=headers, timeout=30, **kwargs)
            with httpx.Client(timeout=30) as client:
                return client.request(method, req_url, headers=headers, **kwargs)

        for attempt in range(3):
            try:
                resp = _req("GET", url)
                resp.raise_for_status()
            except (httpx.HTTPError, httpx.InvalidURL) as exc:
                raise DNRBridgeError(
                    f"Failed to fetch DNR history metadata from GitHub ({repo}): {exc}"
                ) from exc

            payload = resp.json()
            file_sha = str(payload.get("sha", "")).strip()
            if not file_sha:
                raise DNRBridgeError(
                    f"Missing blob sha in GitHub response for {repo}/data/history.json"
                )

            raw_items: list[Any]
            if payload.get("encoding") == "base64" and payload.get("content"):
                decoded = base64.b64decode(payload["content"]).decode("utf-8")
                raw_items = json.loads(decoded)
            else:
                # Prefer Git Blobs API for > 1 MB files to avoid 5-min stale CDN cache
                blob_resp = _req("GET", f"https://api.github.com/repos/{repo}/git/blobs/{file_sha}")
                if blob_resp.status_code == 200 and blob_resp.json().get("content"):
                    decoded = base64.b64decode(blob_resp.json()["content"]).decode("utf-8")
                    raw_items = json.loads(decoded)
                elif payload.get("download_url"):
                    dl_resp = _req("GET", str(payload["download_url"]))
                    dl_resp.raise_for_status()
                    raw_items = dl_resp.json()
                else:
                    raise DNRBridgeError(f"Could not decode data/history.json content from {repo}.")

            if not isinstance(raw_items, list):
                raise DNRBridgeError(f"Expected JSON list in {repo}/data/history.json")

            changed, already = _apply_mark_published_to_raw_list(
                raw_items,
                dnr_id=dnr_id,
                product_url=product_url,
                notes=notes,
            )
            if not changed:
                return False, already, None

            serialized = json.dumps(raw_items, indent=2, ensure_ascii=False) + "\n"
            encoded = base64.b64encode(serialized.encode("utf-8")).decode("ascii")
            put_body = {
                "message": f"chore(ds-forge): mark {dnr_id} published [skip ci]",
                "content": encoded,
                "sha": file_sha,
            }
            try:
                put_resp = _req("PUT", url, json=put_body)
            except (httpx.HTTPError, httpx.InvalidURL) as exc:
                raise DNRBridgeError(
                    f"Failed to commit updated DNR history to GitHub ({repo}): {exc}"
                ) from exc

            if put_resp.status_code == 409 and attempt < 2:
                logger.warning(
                    "GitHub PUT %s/data/history.json hit 409 Conflict (attempt %d/3); re-fetching latest SHA.",
                    repo,
                    attempt + 1,
                )
                continue

            if put_resp.status_code not in {200, 201}:
                safe_msg = put_resp.text.replace(pat, "***REDACTED***")[:400]
                raise DNRBridgeError(
                    f"GitHub PUT {repo}/data/history.json failed (HTTP {put_resp.status_code}): {safe_msg}"
                )

            commit_obj = put_resp.json().get("commit") or {}
            commit_sha = str(commit_obj.get("sha", "")) or None
            logger.info("Marked DNR entry '%s' published on GitHub (%s).", dnr_id, repo)
            return True, False, commit_sha

        raise DNRBridgeError(f"GitHub PUT {repo}/data/history.json failed after retries.")

    @staticmethod
    def _write_json_atomic(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=str(path.parent),
            prefix=".history_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
