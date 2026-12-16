"""Hugging Face Spaces REST API deployer (private preview -> public promotion)."""

from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import httpx

from dnr_ds_forge.sandbox.quality_gates import ALLOWED_ENV_FILENAMES, IGNORED_DIR_NAMES

logger = logging.getLogger(__name__)

HF_API_BASE = "https://huggingface.co"

# Binary extensions typically forced to git-lfs on HF Hub; excluded from plain NDJSON commits.
# Exception: trained models under `models/*.joblib` <= MAX_HF_MODEL_JOBLIB_BYTES are included
# so Streamlit Docker Spaces can load `models/best_model.joblib` without FileNotFoundError.
HF_NON_TEXT_LFS_EXTENSIONS: frozenset[str] = frozenset(
    {".pkl", ".pickle", ".bin", ".pt", ".pth", ".onnx", ".h5", ".parquet", ".zip", ".gz"}
)
MAX_HF_INLINE_FILE_BYTES = 5 * 1024 * 1024  # 5 MB safety limit per NDJSON commit entry
MAX_HF_MODEL_JOBLIB_BYTES = 10 * 1024 * 1024  # 10 MB limit for serialized models/*.joblib


class HFSpacePublishError(RuntimeError):
    """Raised when a Hugging Face Spaces API operation fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class HFSpaceInfo:
    """Metadata for a deployed Hugging Face Space."""

    owner: str
    slug: str
    repo_id: str
    space_url: str
    direct_app_url: str
    private: bool
    sdk: str = "docker"
    runtime_stage: str = "UNKNOWN"
    commit_url: str | None = None


def build_hf_space_readme(
    *,
    title: str,
    existing_readme: str,
    sdk: str = "docker",
    app_port: int = 7860,
    emoji: str = "📊",
    color_from: str = "indigo",
    color_to: str = "green",
) -> str:
    """Prepend valid Hugging Face Spaces YAML frontmatter to the project README."""
    clean_title = title.replace("\n", " ").replace('"', "'").strip()[:60]
    body = existing_readme.lstrip()
    if body.startswith("---"):
        # Strip any pre-existing frontmatter block to avoid duplicate YAML headers
        parts = body.split("---", 2)
        if len(parts) == 3:
            body = parts[2].lstrip()

    frontmatter = (
        "---\n"
        f'title: "{clean_title}"\n'
        f"emoji: {emoji}\n"
        f"colorFrom: {color_from}\n"
        f"colorTo: {color_to}\n"
        f"sdk: {sdk}\n"
        f"app_port: {app_port}\n"
        "pinned: false\n"
        "license: mit\n"
        "---\n\n"
    )
    return frontmatter + body


def _direct_space_host(owner: str, slug: str) -> str:
    clean_owner = re.sub(r"[^a-z0-9-]+", "-", owner.lower()).strip("-")
    clean_slug = re.sub(r"[^a-z0-9-]+", "-", slug.lower()).strip("-")
    return f"https://{clean_owner}-{clean_slug}.hf.space"


def _collect_space_files(workspace_dir: Path, *, title: str) -> dict[str, bytes]:
    """Collect workspace files suitable for a Docker-based Streamlit Space commit."""
    root = workspace_dir.resolve()
    files: dict[str, bytes] = {}

    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in IGNORED_DIR_NAMES or part.endswith(".egg-info") for part in rel.parts):
            continue
        if not path.is_file():
            continue
        lower_name = path.name.lower()
        if (
            lower_name == ".env" or lower_name.startswith(".env.")
        ) and lower_name not in ALLOWED_ENV_FILENAMES:
            continue
        suffix_lower = path.suffix.lower()
        if suffix_lower in HF_NON_TEXT_LFS_EXTENSIONS:
            continue
        # Skip raw source files if processed data exists to keep Space lean and fast
        if len(rel.parts) >= 2 and rel.parts[0] == "data" and rel.parts[1] == "raw":
            continue
        file_size = path.stat().st_size
        if suffix_lower == ".joblib":
            if not (len(rel.parts) >= 2 and rel.parts[0] == "models"):
                continue
            if file_size > MAX_HF_MODEL_JOBLIB_BYTES:
                logger.warning("Skipping oversized model joblib for HF Space commit: %s", rel)
                continue
        elif file_size > MAX_HF_INLINE_FILE_BYTES:
            logger.warning("Skipping oversized file for HF Space commit: %s", rel)
            continue

        posix_rel = rel.as_posix()
        files[posix_rel] = path.read_bytes()

    # HF Docker Spaces expect Dockerfile at repository root
    app_dockerfile = root / "app" / "Dockerfile"
    if app_dockerfile.is_file():
        files["Dockerfile"] = app_dockerfile.read_bytes()

    # Prepend required HF Spaces YAML frontmatter to root README.md
    existing_readme = (
        files["README.md"].decode("utf-8", errors="replace")
        if "README.md" in files
        else f"# {title}\n"
    )
    files["README.md"] = build_hf_space_readme(
        title=title,
        existing_readme=existing_readme,
    ).encode("utf-8")

    return files


class HFSpacesDeployer:
    """Deploys and promotes Streamlit apps to Hugging Face Spaces via the HF Hub HTTP API."""

    def __init__(
        self,
        *,
        token: str,
        username: str | None = None,
        api_base: str = HF_API_BASE,
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not token.strip():
            raise ValueError("Hugging Face write token (HF_TOKEN) is required.")
        self._token = token.strip()
        self._username = username.strip() if username and username.strip() else None
        self.api_base = api_base.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._external_client = client

    def _headers(self, content_type: str | None = None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "User-Agent": "dnr-ds-forge/0.1",
        }
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, object] | None = None,
        content: bytes | str | None = None,
        content_type: str | None = None,
    ) -> httpx.Response:
        url = f"{self.api_base}{path}"
        headers = self._headers(content_type=content_type)
        if self._external_client is not None:
            return self._external_client.request(
                method, url, headers=headers, json=json_body, content=content
            )
        with httpx.Client(timeout=self.timeout_seconds) as client:
            return client.request(
                method, url, headers=headers, json=json_body, content=content
            )

    def _redact(self, text: str) -> str:
        return text.replace(self._token, "***REDACTED***")

    def resolve_username(self) -> str:
        """Return configured HF username or query `/api/whoami-v2`."""
        if self._username:
            return self._username
        resp = self._request("GET", "/api/whoami-v2")
        if resp.status_code != 200:
            raise HFSpacePublishError(
                f"HF whoami-v2 failed (HTTP {resp.status_code}): {self._redact(resp.text[:400])}"
            )
        name = str(resp.json().get("name", "")).strip()
        if not name:
            raise HFSpacePublishError("HF whoami-v2 did not return a username.")
        self._username = name
        return name

    def create_or_get_space(
        self,
        slug: str,
        *,
        private: bool = True,
        sdk: str = "docker",
    ) -> HFSpaceInfo:
        """Create a Hugging Face Space (private by default) or reuse if it already exists."""
        owner = self.resolve_username()
        repo_id = f"{owner}/{slug}"
        payload: dict[str, object] = {
            "type": "space",
            "name": slug,
            "sdk": sdk,
            "private": private,
        }
        resp = self._request("POST", "/api/repos/create", json_body=payload)
        if resp.status_code not in {200, 201, 409}:
            raise HFSpacePublishError(
                f"HF create Space '{repo_id}' failed (HTTP {resp.status_code}): "
                f"{self._redact(resp.text[:500])}",
                status_code=resp.status_code,
            )
        return HFSpaceInfo(
            owner=owner,
            slug=slug,
            repo_id=repo_id,
            space_url=f"{self.api_base}/spaces/{repo_id}",
            direct_app_url=_direct_space_host(owner, slug),
            private=private,
            sdk=sdk,
        )

    def deploy_workspace(
        self,
        workspace_dir: Path,
        *,
        slug: str,
        title: str,
        private: bool = True,
        commit_message: str = "Deploy Streamlit preview via dnr-ds-forge",
    ) -> HFSpaceInfo:
        """Create/reuse Space and commit all required app files via HF NDJSON Commit API."""
        space = self.create_or_get_space(slug, private=private, sdk="docker")
        files = _collect_space_files(workspace_dir, title=title)
        if "Dockerfile" not in files or "app/main.py" not in files:
            raise HFSpacePublishError(
                "Workspace missing required `app/Dockerfile` or `app/main.py` for HF Spaces."
            )

        lines: list[str] = [
            json.dumps(
                {
                    "key": "header",
                    "value": {
                        "summary": commit_message,
                        "description": f"Automated portfolio deployment for {slug}",
                    },
                }
            )
        ]
        for rel_path, raw in sorted(files.items()):
            lines.append(
                json.dumps(
                    {
                        "key": "file",
                        "value": {
                            "content": base64.b64encode(raw).decode("ascii"),
                            "path": rel_path,
                            "encoding": "base64",
                        },
                    }
                )
            )

        ndjson_body = "\n".join(lines).encode("utf-8")
        resp = self._request(
            "POST",
            f"/api/spaces/{space.repo_id}/commit/main",
            content=ndjson_body,
            content_type="application/x-ndjson",
        )
        if resp.status_code not in {200, 201}:
            raise HFSpacePublishError(
                f"HF Space commit to '{space.repo_id}' failed (HTTP {resp.status_code}): "
                f"{self._redact(resp.text[:600])}"
            )

        data = resp.json() if resp.content else {}
        space.commit_url = str(data.get("commitUrl", "")) or None
        space.runtime_stage = self.get_runtime_stage(space.repo_id)
        logger.info(
            "Deployed %d file(s) to HF Space %s (private=%s, stage=%s)",
            len(files),
            space.repo_id,
            space.private,
            space.runtime_stage,
        )
        return space

    def get_runtime_stage(self, repo_id: str) -> str:
        """Query the current runtime build/run stage of a Hugging Face Space."""
        try:
            resp = self._request("GET", f"/api/spaces/{repo_id}/runtime")
            if resp.status_code == 200:
                return str(resp.json().get("stage", "UNKNOWN"))
        except httpx.HTTPError:
            pass
        return "UNKNOWN"

    def set_space_public(self, slug: str) -> HFSpaceInfo:
        """Promote a private Hugging Face Space to public visibility."""
        owner = self.resolve_username()
        repo_id = f"{owner}/{slug}"
        resp = self._request(
            "PUT",
            f"/api/spaces/{repo_id}/settings",
            json_body={"private": False},
        )
        if resp.status_code not in {200, 204}:
            raise HFSpacePublishError(
                f"HF Space visibility update for '{repo_id}' failed (HTTP {resp.status_code}): "
                f"{self._redact(resp.text[:400])}"
            )
        return HFSpaceInfo(
            owner=owner,
            slug=slug,
            repo_id=repo_id,
            space_url=f"{self.api_base}/spaces/{repo_id}",
            direct_app_url=_direct_space_host(owner, slug),
            private=False,
            sdk="docker",
            runtime_stage=self.get_runtime_stage(repo_id),
        )

    def delete_space(self, slug: str) -> None:
        """Delete a Hugging Face Space (used on `/discard` cleanup)."""
        owner = self.resolve_username()
        resp = self._request(
            "DELETE",
            "/api/repos/delete",
            json_body={"type": "space", "name": slug, "organization": owner},
        )
        if resp.status_code not in {200, 204, 404}:
            raise HFSpacePublishError(
                f"HF Space delete for '{owner}/{slug}' failed (HTTP {resp.status_code}): "
                f"{self._redact(resp.text[:400])}",
                status_code=resp.status_code,
            )
