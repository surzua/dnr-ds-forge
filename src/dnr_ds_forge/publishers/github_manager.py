"""GitHub REST API + clean git push manager for private-first weekly portfolio repos."""

from __future__ import annotations

import base64
import logging
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from dnr_ds_forge.sandbox.quality_gates import ALLOWED_ENV_FILENAMES, IGNORED_DIR_NAMES

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"
TOPIC_CLEAN_RE = re.compile(r"[^a-z0-9-]+")
GHA_TIMESTAMP_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\s?")


def extract_ci_failure_excerpt(raw_log: str, *, max_lines: int = 120) -> str:
    """Strip GitHub Actions ISO timestamps and extract the most diagnostic failure excerpt."""
    cleaned = [GHA_TIMESTAMP_PREFIX_RE.sub("", line) for line in raw_log.splitlines()]
    # Prefer starting from explicit failure markers if present
    marker_idx: int | None = None
    for idx, line in enumerate(cleaned):
        if (
            "=== FAILURES ===" in line
            or "=== ERRORS ===" in line
            or "Traceback (most recent call last):" in line
            or "##[error]" in line
        ):
            marker_idx = max(0, idx - 5)
            break

    if marker_idx is not None:
        excerpt = cleaned[marker_idx : marker_idx + max_lines]
    else:
        excerpt = cleaned[-max_lines:]
    return "\n".join(excerpt).strip()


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

    def repo_exists(self, slug: str) -> bool:
        """Return True if `{owner}/{slug}` already exists on GitHub."""
        resp = self._request("GET", f"/repos/{self.owner}/{slug}")
        if resp.status_code == 200:
            return True
        if resp.status_code == 404:
            return False
        raise GitHubPublishError(
            f"GitHub GET /repos/{self.owner}/{slug} failed "
            f"(HTTP {resp.status_code}): {self._redact(resp.text[:400])}"
        )

    def resolve_unique_slug(
        self,
        slug: str,
        *,
        owned_slug: str | None = None,
        run_id: str | None = None,
    ) -> str:
        """Prevent destructive `git push --force` over an unrelated pre-existing GitHub repo.

        If `slug == owned_slug` (e.g. `/revise` updating a repo already created by this run),
        reuses `slug`. Otherwise checks GitHub and disambiguates with ISO week/run suffix if taken.
        """
        if owned_slug and slug == owned_slug:
            return slug
        if not self.repo_exists(slug):
            return slug

        now_iso = time.gmtime()
        week_suffix = time.strftime("%Y-w%W", now_iso)
        candidates = [f"{slug[:48]}-{week_suffix}"]
        if run_id:
            short_id = re.sub(r"[^a-z0-9]+", "", run_id.lower())[-6:]
            if short_id:
                candidates.append(f"{slug[:44]}-{week_suffix}-{short_id}")
        for idx in range(2, 6):
            candidates.append(f"{slug[:48]}-{week_suffix}-{idx}")

        for cand in candidates:
            clean_cand = cand.strip("-")
            if not self.repo_exists(clean_cand):
                logger.warning(
                    "GitHub repo %s/%s already exists and is not owned by this run; "
                    "disambiguating slug to '%s' to protect existing history.",
                    self.owner,
                    slug,
                    clean_cand,
                )
                return clean_cand
        raise GitHubPublishError(
            f"Could not find a free GitHub repository slug for '{slug}' under '{self.owner}'."
        )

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

    def clone_repo(
        self,
        slug: str,
        dest_dir: Path,
        *,
        branch: str = "main",
        timeout_seconds: int = 120,
    ) -> Path:
        """Shallow-clone a private or public repository into `dest_dir` using transient HTTP header auth.

        Removes `.git` after cloning so no auth metadata remains and `dest_dir` acts as a clean workspace.
        """
        target = dest_dir.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        basic_token = base64.b64encode(f"x-access-token:{self._token}".encode()).decode("ascii")
        auth_header = f"AUTHORIZATION: basic {basic_token}"
        clone_url = f"https://github.com/{self.owner}/{slug}.git"

        with tempfile.TemporaryDirectory(prefix="dnr_forge_clone_") as tmp:
            tmp_checkout = Path(tmp) / "repo"
            self._run_git(
                [
                    "-c",
                    f"http.https://github.com/.extraheader={auth_header}",
                    "clone",
                    "--depth",
                    "1",
                    "--branch",
                    branch,
                    clone_url,
                    str(tmp_checkout),
                ],
                cwd=Path(tmp),
                timeout_seconds=timeout_seconds,
            )
            git_dir = tmp_checkout / ".git"
            if git_dir.exists():
                shutil.rmtree(git_dir, ignore_errors=True)
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(tmp_checkout, target)
        logger.info("Rehydrated workspace from GitHub repository %s/%s into %s", self.owner, slug, target)
        return target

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

    # =========================================================================
    # GitHub Actions Inspection API (used by Agent 8: CIGuardianAgent)
    # =========================================================================

    def list_workflow_runs(
        self,
        slug: str,
        *,
        head_sha: str | None = None,
        per_page: int = 10,
    ) -> list[dict[str, Any]]:
        """List recent GitHub Actions workflow runs, optionally filtered by `head_sha`."""
        query = f"?per_page={max(1, min(100, int(per_page)))}"
        if head_sha:
            query += f"&head_sha={head_sha.strip()}"
        resp = self._request("GET", f"/repos/{self.owner}/{slug}/actions/runs{query}")
        if resp.status_code != 200:
            raise GitHubPublishError(
                f"GitHub GET /repos/{self.owner}/{slug}/actions/runs failed "
                f"(HTTP {resp.status_code}): {self._redact(resp.text[:400])}"
            )
        runs = resp.json().get("workflow_runs")
        return list(runs) if isinstance(runs, list) else []

    def wait_for_ci_run(
        self,
        slug: str,
        head_sha: str,
        *,
        appear_timeout_seconds: int = 45,
        completion_timeout_seconds: int = 300,
        poll_interval_seconds: float = 5.0,
    ) -> dict[str, Any] | None:
        """Wait for a GitHub Actions workflow run for `head_sha` to appear and complete.

        Returns the final workflow run dict, or ``None`` if no workflow run was triggered
        within ``appear_timeout_seconds``.
        """
        start = time.monotonic()
        appear_deadline = start + appear_timeout_seconds
        complete_deadline = start + completion_timeout_seconds
        latest_run: dict[str, Any] | None = None

        while time.monotonic() < complete_deadline:
            runs = self.list_workflow_runs(slug, head_sha=head_sha, per_page=5)
            if runs:
                latest_run = runs[0]
                status = str(latest_run.get("status", "")).lower()
                if status == "completed":
                    return latest_run
            elif time.monotonic() >= appear_deadline:
                return None

            if poll_interval_seconds > 0:
                time.sleep(poll_interval_seconds)

        return latest_run

    def get_workflow_run_jobs(self, slug: str, run_id: int) -> list[dict[str, Any]]:
        """Fetch all jobs and step conclusions for a specific GitHub Actions run."""
        resp = self._request("GET", f"/repos/{self.owner}/{slug}/actions/runs/{run_id}/jobs")
        if resp.status_code != 200:
            raise GitHubPublishError(
                f"GitHub GET jobs for run {run_id} failed "
                f"(HTTP {resp.status_code}): {self._redact(resp.text[:400])}"
            )
        jobs = resp.json().get("jobs")
        return list(jobs) if isinstance(jobs, list) else []

    def get_job_logs(self, slug: str, job_id: int) -> str:
        """Download raw plain-text logs for a GitHub Actions job (following Azure redirect)."""
        url = f"{self.api_base}/repos/{self.owner}/{slug}/actions/jobs/{job_id}/logs"
        if self._external_client is not None:
            resp = self._external_client.get(
                url, headers=self._headers(), follow_redirects=True
            )
        else:
            with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
                resp = client.get(url, headers=self._headers())

        if resp.status_code != 200:
            raise GitHubPublishError(
                f"GitHub GET logs for job {job_id} failed "
                f"(HTTP {resp.status_code}): {self._redact(resp.text[:400])}"
            )
        return resp.text

    def get_failed_jobs_and_logs(
        self,
        slug: str,
        run_id: int,
        *,
        max_log_lines: int = 120,
    ) -> tuple[list[dict[str, Any]], str]:
        """Return failed job dicts and a compact concatenated failure log excerpt."""
        jobs = self.get_workflow_run_jobs(slug, run_id)
        failed_jobs = [
            j
            for j in jobs
            if str(j.get("conclusion", "")).lower() not in {"success", "skipped", "neutral", ""}
        ]
        if not failed_jobs:
            failed_jobs = jobs[:1]

        excerpts: list[str] = []
        for job in failed_jobs[:3]:
            job_name = str(job.get("name", "ci-job"))
            job_id = job.get("id")
            if job_id is None:
                continue
            try:
                raw_log = self.get_job_logs(slug, int(job_id))
                excerpt = extract_ci_failure_excerpt(raw_log, max_lines=max_log_lines)
                excerpts.append(f"=== Job: {job_name} (conclusion={job.get('conclusion')}) ===\n{excerpt}")
            except Exception as exc:
                excerpts.append(f"=== Job: {job_name} (logs unavailable: {exc}) ===")

        return failed_jobs, "\n\n".join(excerpts).strip()
