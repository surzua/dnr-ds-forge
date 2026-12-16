"""GitHub REST API + clean git push manager for private-first weekly portfolio repos."""

from __future__ import annotations

import base64
import logging
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import httpx

from dnr_ds_forge.sandbox.quality_gates import ALLOWED_ENV_FILENAMES, IGNORED_DIR_NAMES

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"
TOPIC_CLEAN_RE = re.compile(r"[^a-z0-9-]+")


class GitHubPublishError(RuntimeError):
    """Raised when a GitHub API or git push operation fails."""


@dataclass
class GitHubRepoInfo:
    """Metadata for a created or updated GitHub repository."""

    owner: str
    name: str
    full_name: str
    html_url: str
    clone_url: str
    private: bool
    default_branch: str = "main"
    homepage: str | None = None
    commit_sha: str | None = None


def normalize_github_topics(topics: list[str]) -> list[str]:
    """Normalize topics to GitHub's strict lowercase `[a-z0-9-]` format (max 20)."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in topics:
        slug = TOPIC_CLEAN_RE.sub("-", raw.strip().lower().replace("_", "-")).strip("-")
        slug = re.sub(r"-{2,}", "-", slug)[:50].rstrip("-")
        if slug and slug not in seen:
            seen.add(slug)
            cleaned.append(slug)
        if len(cleaned) >= 20:
            break
    return cleaned


def _copy_clean_workspace(
    workspace_dir: Path,
    staging_dir: Path,
    *,
    exclude_workflows: bool = False,
) -> int:
    """Copy only tracked-eligible workspace files into a clean temporary staging directory."""
    root = workspace_dir.resolve()
    copied = 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in IGNORED_DIR_NAMES or part.endswith(".egg-info") for part in rel.parts):
            continue
        if (
            exclude_workflows
            and len(rel.parts) >= 2
            and rel.parts[0] == ".github"
            and rel.parts[1] == "workflows"
        ):
            continue
        if not path.is_file():
            continue
        lower_name = path.name.lower()
        if (
            lower_name == ".env" or lower_name.startswith(".env.")
        ) and lower_name not in ALLOWED_ENV_FILENAMES:
            continue
        dest = staging_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        copied += 1
    return copied


class GitHubRepoManager:
    """Manages private creation, secret-safe git push, and public promotion on GitHub."""

    def __init__(
        self,
        *,
        owner: str,
        token: str,
        api_base: str = GITHUB_API_BASE,
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not owner.strip():
            raise ValueError("GitHub owner is required.")
        if not token.strip():
            raise ValueError("GitHub PAT token is required.")
        self.owner = owner.strip()
        self._token = token.strip()
        self.api_base = api_base.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._external_client = client

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "dnr-ds-forge/0.1",
        }

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, object] | None = None,
    ) -> httpx.Response:
        url = f"{self.api_base}{path}"
        if self._external_client is not None:
            return self._external_client.request(
                method, url, headers=self._headers(), json=json_body
            )
        with httpx.Client(timeout=self.timeout_seconds) as client:
            return client.request(method, url, headers=self._headers(), json=json_body)

    def _redact(self, text: str) -> str:
        return text.replace(self._token, "***REDACTED***")

    def create_or_get_repo(
        self,
        slug: str,
        *,
        description: str,
        private: bool = True,
        homepage: str | None = None,
        topics: list[str] | None = None,
    ) -> GitHubRepoInfo:
        """Create a GitHub repository (private by default) or reuse it if it already exists."""
        existing = self._request("GET", f"/repos/{self.owner}/{slug}")
        if existing.status_code == 200:
            data = existing.json()
            info = self._parse_repo(data)
            if description or homepage:
                info = self.update_repo_metadata(
                    slug,
                    description=description,
                    homepage=homepage,
                    topics=topics,
                )
            elif topics:
                self.set_topics(slug, topics)
            return info

        if existing.status_code != 404:
            raise GitHubPublishError(
                f"GitHub GET /repos/{self.owner}/{slug} failed "
                f"(HTTP {existing.status_code}): {self._redact(existing.text[:400])}"
            )

        payload: dict[str, object] = {
            "name": slug,
            "description": description.strip()[:350],
            "private": private,
            "auto_init": False,
            "has_issues": True,
            "has_wiki": False,
        }
        if homepage:
            payload["homepage"] = homepage

        created = self._request("POST", "/user/repos", json_body=payload)
        if created.status_code not in {200, 201}:
            raise GitHubPublishError(
                f"GitHub POST /user/repos failed (HTTP {created.status_code}): "
                f"{self._redact(created.text[:500])}"
            )

        info = self._parse_repo(created.json())
        if topics:
            self.set_topics(slug, topics)
        logger.info("Created GitHub repository %s (private=%s)", info.full_name, info.private)
        return info

    def update_repo_metadata(
        self,
        slug: str,
        *,
        description: str | None = None,
        homepage: str | None = None,
        private: bool | None = None,
        topics: list[str] | None = None,
    ) -> GitHubRepoInfo:
        """Update repository description, homepage, visibility, and optional topics."""
        payload: dict[str, object] = {}
        if description is not None:
            payload["description"] = description.strip()[:350]
        if homepage is not None:
            payload["homepage"] = homepage
        if private is not None:
            payload["private"] = private

        resp = self._request("PATCH", f"/repos/{self.owner}/{slug}", json_body=payload)
        if resp.status_code != 200:
            raise GitHubPublishError(
                f"GitHub PATCH /repos/{self.owner}/{slug} failed "
                f"(HTTP {resp.status_code}): {self._redact(resp.text[:500])}"
            )
        info = self._parse_repo(resp.json())
        if topics:
            self.set_topics(slug, topics)
        return info

    def set_topics(self, slug: str, topics: list[str]) -> list[str]:
        """Set normalized GitHub topics on a repository."""
        normalized = normalize_github_topics(topics)
        if not normalized:
            return []
        resp = self._request(
            "PUT",
            f"/repos/{self.owner}/{slug}/topics",
            json_body={"names": normalized},
        )
        if resp.status_code != 200:
            raise GitHubPublishError(
                f"GitHub PUT /repos/{self.owner}/{slug}/topics failed "
                f"(HTTP {resp.status_code}): {self._redact(resp.text[:400])}"
            )
        return list(resp.json().get("names", normalized))

    def set_repo_public(
        self,
        slug: str,
        *,
        homepage: str | None = None,
        topics: list[str] | None = None,
    ) -> GitHubRepoInfo:
        """Promote a private repository to public with homepage and topics."""
        return self.update_repo_metadata(
            slug,
            private=False,
            homepage=homepage,
            topics=topics,
        )

    def delete_repo(self, slug: str) -> None:
        """Delete a repository (e.g., for cleanup or discard)."""
        resp = self._request("DELETE", f"/repos/{self.owner}/{slug}")
        if resp.status_code not in {204, 404}:
            raise GitHubPublishError(
                f"GitHub DELETE /repos/{self.owner}/{slug} failed "
                f"(HTTP {resp.status_code}): {self._redact(resp.text[:400])}"
            )

    def push_workspace(
        self,
        workspace_dir: Path,
        *,
        repo_info: GitHubRepoInfo,
        commit_message: str = "feat: initial reproducible DS portfolio release",
        branch: str = "main",
        author_name: str = "Sebastian Urzua",
        author_email: str = "surzua@users.noreply.github.com",
        timeout_seconds: int = 120,
    ) -> str:
        """Stage clean workspace files in an isolated temp dir and push using transient HTTP header auth.

        The GitHub PAT is NEVER embedded in `.git/config` or remote URLs.
        """
        ws = workspace_dir.resolve()
        if not ws.exists():
            raise GitHubPublishError(f"Workspace does not exist: {ws}")

        basic_token = base64.b64encode(f"x-access-token:{self._token}".encode()).decode("ascii")
        auth_header = f"AUTHORIZATION: basic {basic_token}"

        try:
            return self._stage_and_push(
                ws=ws,
                repo_info=repo_info,
                commit_message=commit_message,
                branch=branch,
                author_name=author_name,
                author_email=author_email,
                auth_header=auth_header,
                timeout_seconds=timeout_seconds,
                exclude_workflows=False,
            )
        except GitHubPublishError as exc:
            msg_lower = str(exc).lower()
            if "workflow" in msg_lower and "scope" in msg_lower:
                logger.warning(
                    "GITHUB_PAT lacks `workflow` scope; retrying push to %s without "
                    "`.github/workflows/`. Add the `workflow` scope to your PAT to push CI files.",
                    repo_info.full_name,
                )
                return self._stage_and_push(
                    ws=ws,
                    repo_info=repo_info,
                    commit_message=commit_message,
                    branch=branch,
                    author_name=author_name,
                    author_email=author_email,
                    auth_header=auth_header,
                    timeout_seconds=timeout_seconds,
                    exclude_workflows=True,
                )
            raise

    def _stage_and_push(
        self,
        *,
        ws: Path,
        repo_info: GitHubRepoInfo,
        commit_message: str,
        branch: str,
        author_name: str,
        author_email: str,
        auth_header: str,
        timeout_seconds: int,
        exclude_workflows: bool,
    ) -> str:
        with tempfile.TemporaryDirectory(prefix="dnr_forge_git_") as tmp:
            staging = Path(tmp)
            copied = _copy_clean_workspace(ws, staging, exclude_workflows=exclude_workflows)
            if copied == 0:
                raise GitHubPublishError(f"No publishable files found in workspace: {ws}")

            self._run_git(["init", "-b", branch], cwd=staging, timeout_seconds=timeout_seconds)
            self._run_git(
                ["config", "user.name", author_name], cwd=staging, timeout_seconds=timeout_seconds
            )
            self._run_git(
                ["config", "user.email", author_email],
                cwd=staging,
                timeout_seconds=timeout_seconds,
            )
            self._run_git(["add", "-A"], cwd=staging, timeout_seconds=timeout_seconds)
            self._run_git(
                ["commit", "-m", commit_message], cwd=staging, timeout_seconds=timeout_seconds
            )
            sha = self._run_git(
                ["rev-parse", "HEAD"], cwd=staging, timeout_seconds=timeout_seconds
            ).strip()

            clean_remote = f"https://github.com/{repo_info.full_name}.git"
            self._run_git(
                ["remote", "add", "origin", clean_remote],
                cwd=staging,
                timeout_seconds=timeout_seconds,
            )
            self._run_git(
                [
                    "-c",
                    f"http.https://github.com/.extraheader={auth_header}",
                    "push",
                    "--force",
                    "-u",
                    "origin",
                    branch,
                ],
                cwd=staging,
                timeout_seconds=timeout_seconds,
            )
            logger.info("Pushed %d file(s) to %s@%s (%s)", copied, repo_info.full_name, branch, sha[:8])
            return sha

    def _run_git(self, args: list[str], *, cwd: Path, timeout_seconds: int) -> str:
        git_bin = shutil.which("git")
        git_path = str(Path(git_bin).parent) if git_bin else "/usr/bin:/bin"
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
            env={"PATH": git_path, "GIT_TERMINAL_PROMPT": "0"},
        )
        if proc.returncode != 0:
            safe_err = self._redact(f"{proc.stdout}\n{proc.stderr}".strip())
            raise GitHubPublishError(f"git {args[0]} failed (rc={proc.returncode}): {safe_err[:500]}")
        return proc.stdout

    @staticmethod
    def _parse_repo(data: dict[str, object]) -> GitHubRepoInfo:
        owner_obj = data.get("owner") or {}
        owner_login = (
            str(owner_obj.get("login", ""))
            if isinstance(owner_obj, dict)
            else str(data.get("full_name", "")).split("/")[0]
        )
        return GitHubRepoInfo(
            owner=owner_login,
            name=str(data.get("name", "")),
            full_name=str(data.get("full_name", "")),
            html_url=str(data.get("html_url", "")),
            clone_url=str(data.get("clone_url", "")),
            private=bool(data.get("private", True)),
            default_branch=str(data.get("default_branch", "main")),
            homepage=str(data["homepage"]) if data.get("homepage") else None,
        )
