"""Vercel REST API v13 deployer for fast precomputed static web apps."""

from __future__ import annotations

import base64
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

logger = logging.getLogger(__name__)

VERCEL_API_BASE = "https://api.vercel.com"


class VercelPublishError(RuntimeError):
    """Raised when a Vercel API v13 deployment fails."""


@dataclass
class VercelDeploymentInfo:
    """Metadata returned by a Vercel preview or production deployment."""

    deployment_id: str
    project_name: str
    url: str
    inspector_url: str | None = None
    ready_state: str = "QUEUED"
    target: Literal["preview", "production"] = "preview"


def _select_canonical_alias(aliases: list[str], project_name: str) -> str | None:
    """Pick the cleanest canonical production domain (prefer `<project_name>.vercel.app`)."""
    cleaned = [str(a).strip() for a in aliases if str(a).strip()]
    if not cleaned:
        return None
    exact_host = f"{project_name.lower()}.vercel.app"
    for alias in cleaned:
        host = alias.removeprefix("https://").removeprefix("http://").rstrip("/").lower()
        if host == exact_host:
            return alias
    # Otherwise prefer shortest non-hash alias (avoids user/team-scoped `-surzuab.vercel.app`)
    cleaned.sort(key=len)
    return cleaned[0]


def _collect_vercel_files(
    app_dir: Path,
    *,
    noindex: bool = False,
) -> list[dict[str, str]]:
    """Collect and base64-encode all static files inside `app/` for Vercel v13 API.

    When `noindex=True` (ephemeral pre-approval previews), injects
    `X-Robots-Tag: noindex, nofollow` into `vercel.json` in memory so crawlers
    cannot index unapproved previews without mutating the workspace file.
    """
    root = app_dir.resolve()
    if not root.exists():
        raise VercelPublishError(f"Vercel app directory does not exist: {root}")

    entries: list[dict[str, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.name.startswith(".") or "__pycache__" in path.parts:
            continue
        rel = path.relative_to(root).as_posix()
        raw_bytes = path.read_bytes()
        if noindex and rel == "vercel.json":
            try:
                cfg = json.loads(raw_bytes.decode("utf-8"))
                if isinstance(cfg, dict):
                    headers_list = list(cfg.get("headers") or [])
                    headers_list.append(
                        {
                            "source": "/(.*)",
                            "headers": [
                                {"key": "X-Robots-Tag", "value": "noindex, nofollow"}
                            ],
                        }
                    )
                    cfg["headers"] = headers_list
                    raw_bytes = json.dumps(cfg, indent=2).encode("utf-8")
            except Exception:
                pass
        entries.append(
            {
                "file": rel,
                "data": base64.b64encode(raw_bytes).decode("ascii"),
                "encoding": "base64",
            }
        )
    if not entries:
        raise VercelPublishError(f"No deployable static files found inside {root}")
    return entries


class VercelDeployer:
    """Deploys precomputed static web apps to Vercel via REST API v13."""

    def __init__(
        self,
        *,
        token: str,
        api_base: str = VERCEL_API_BASE,
        team_id: str | None = None,
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not token.strip():
            raise ValueError("Vercel API token (VERCEL_TOKEN) is required.")
        self._token = token.strip()
        self.api_base = api_base.rstrip("/")
        self.team_id = team_id.strip() if team_id and team_id.strip() else None
        self.timeout_seconds = timeout_seconds
        self._external_client = client

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "User-Agent": "dnr-ds-forge/0.1",
        }

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, object] | None = None,
    ) -> httpx.Response:
        query = f"?teamId={self.team_id}" if self.team_id else ""
        url = f"{self.api_base}{path}{query}"
        if self._external_client is not None:
            return self._external_client.request(
                method, url, headers=self._headers(), json=json_body
            )
        with httpx.Client(timeout=self.timeout_seconds) as client:
            return client.request(method, url, headers=self._headers(), json=json_body)

    def _redact(self, text: str) -> str:
        return text.replace(self._token, "***REDACTED***")

    def deploy_directory(
        self,
        app_dir: Path,
        *,
        project_name: str,
        target: Literal["preview", "production"] = "preview",
        poll_timeout_seconds: int = 90,
        poll_interval_seconds: float = 2.0,
    ) -> VercelDeploymentInfo:
        """Upload `app_dir` via Vercel v13 deployments API and wait until READY."""
        files = _collect_vercel_files(app_dir, noindex=(target == "preview"))
        payload: dict[str, object] = {
            "name": project_name,
            "files": files,
            "projectSettings": {"framework": None},
        }
        if target == "production":
            payload["target"] = "production"

        resp = self._request("POST", "/v13/deployments", json_body=payload)
        if resp.status_code not in {200, 201}:
            raise VercelPublishError(
                f"Vercel POST /v13/deployments failed (HTTP {resp.status_code}): "
                f"{self._redact(resp.text[:600])}"
            )

        data = resp.json()
        deployment_id = str(data.get("id", ""))
        raw_url = str(data.get("url", ""))
        full_url = raw_url if raw_url.startswith("http") else f"https://{raw_url}"
        ready_state = str(data.get("readyState", data.get("status", "QUEUED"))).upper()
        inspector_url = str(data.get("inspectorUrl", "")) or None
        aliases = data.get("alias") or []

        if deployment_id and ready_state not in {"READY", "ERROR", "CANCELED"}:
            ready_state, full_url, polled_aliases = self._poll_until_ready(
                deployment_id=deployment_id,
                fallback_url=full_url,
                timeout_seconds=poll_timeout_seconds,
                interval_seconds=poll_interval_seconds,
            )
            if polled_aliases:
                aliases = polled_aliases

        if target == "production" and isinstance(aliases, list) and aliases:
            canonical = _select_canonical_alias([str(a) for a in aliases], project_name)
            if canonical:
                full_url = canonical if canonical.startswith("http") else f"https://{canonical}"

        if ready_state in {"ERROR", "CANCELED"}:
            raise VercelPublishError(
                f"Vercel deployment {deployment_id} ended with state={ready_state} ({full_url})."
            )

        info = VercelDeploymentInfo(
            deployment_id=deployment_id,
            project_name=project_name,
            url=full_url,
            inspector_url=inspector_url,
            ready_state=ready_state,
            target=target,
        )
        logger.info(
            "Deployed %d file(s) to Vercel (%s, state=%s): %s",
            len(files),
            target,
            ready_state,
            full_url,
        )
        return info

    def promote_to_production(
        self,
        app_dir: Path,
        *,
        project_name: str,
        poll_timeout_seconds: int = 90,
    ) -> VercelDeploymentInfo:
        """Promote the validated static app to Vercel production."""
        return self.deploy_directory(
            app_dir,
            project_name=project_name,
            target="production",
            poll_timeout_seconds=poll_timeout_seconds,
        )

    def delete_project(self, project_name_or_id: str) -> None:
        """Delete a Vercel project (used to remove ephemeral previews on `/approve` or `/discard`)."""
        clean_id = project_name_or_id.strip()
        if not clean_id:
            return
        resp = self._request("DELETE", f"/v9/projects/{clean_id}")
        if resp.status_code not in {200, 204, 404}:
            raise VercelPublishError(
                f"Vercel DELETE /v9/projects/{clean_id} failed (HTTP {resp.status_code}): "
                f"{self._redact(resp.text[:400])}"
            )

    def _poll_until_ready(
        self,
        *,
        deployment_id: str,
        fallback_url: str,
        timeout_seconds: int,
        interval_seconds: float,
    ) -> tuple[str, str, list[str]]:
        deadline = time.monotonic() + timeout_seconds
        state = "QUEUED"
        current_url = fallback_url
        aliases: list[str] = []

        while time.monotonic() < deadline:
            resp = self._request("GET", f"/v13/deployments/{deployment_id}")
            if resp.status_code == 200:
                payload = resp.json()
                state = str(payload.get("readyState", payload.get("status", state))).upper()
                raw_url = str(payload.get("url", ""))
                if raw_url:
                    current_url = raw_url if raw_url.startswith("http") else f"https://{raw_url}"
                raw_aliases = payload.get("alias")
                if isinstance(raw_aliases, list) and raw_aliases:
                    aliases = [str(a) for a in raw_aliases if a]
                if state in {"READY", "ERROR", "CANCELED"}:
                    return state, current_url, aliases
            time.sleep(interval_seconds)

        return state, current_url, aliases
