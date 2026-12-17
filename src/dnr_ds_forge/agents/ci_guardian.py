"""Agent 8: CIGuardianAgent — Remote GitHub Actions CI monitor, root-cause diagnoser & auto-fixer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from dnr_ds_forge.agents.base import BaseAgent
from dnr_ds_forge.config import CapabilityTier
from dnr_ds_forge.contracts.pipeline_contracts import (
    CIFailedStepInfo,
    CIGuardianArtifact,
    CIGuardianDecision,
)
from dnr_ds_forge.publishers.github_manager import GitHubRepoInfo, GitHubRepoManager
from dnr_ds_forge.sandbox.code_runner import SandboxCodeRunner
from dnr_ds_forge.sandbox.quality_gates import _find_ruff_executable, run_all_quality_gates

HOST_ABS_PATH_RE = re.compile(r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|C:\\\\Users\\\\)")


class CIGuardianFailureError(RuntimeError):
    """Raised when remote GitHub Actions CI still fails after bounded auto-fix attempts."""

    def __init__(self, artifact: CIGuardianArtifact) -> None:
        self.artifact = artifact
        super().__init__(
            f"GitHub Actions CI failed for {artifact.repo_full_name}@{artifact.final_commit_sha[:8]} "
            f"(conclusion={artifact.conclusion}, attempts={artifact.attempts}, "
            f"url={artifact.workflow_run_url or 'N/A'}): {artifact.failure_summary or 'see logs'}"
        )


CI_FIX_SYSTEM_PROMPT = """\
Eres un Staff DevOps & Senior Python Data Engineer (Agente 8 — CI Guardian) encargado de diagnosticar y corregir fallos REALES de GitHub Actions (Ubuntu Linux, Python 3.11) en repositorios de portafolio de Data Science.

TU MISIÓN:
1. Analizar los logs reales del job fallido en GitHub Actions y los archivos del repositorio.
2. Identificar la causa raíz exacta (p. ej. rutas absolutas del host local en vez de rutas relativas portables, dependencias faltantes en `pyproject.toml`, diferencias macOS vs Linux, versiones de librerías, imports faltantes, reglas de `ruff` en Ubuntu, fixtures/datos).
3. Devolver `files_to_patch` con el contenido COMPLETO y corregido únicamente de los archivos necesarios.

REGLAS INQUEBRANTABLES:
- JAMÁS borres tests reales ni los debilites con `assert True`, `pytest.skip(...)` o `pass`.
- JAMÁS desactives `ruff` ni `pytest` en `.github/workflows/ci.yml` ni agregues `|| true` / `continue-on-error: true`.
- JAMÁS fabriques datos sintéticos ni modifiques hashes SHA-256 reales para esconder un error; arregla las rutas o el código de carga de forma portable.
- JAMÁS introduzcas credenciales, tokens ni rutas absolutas del host (`/Users/...`, `/home/...`).
- Si necesitas una dependencia en `pyproject.toml`, agrégala limpiamente a `dependencies` o `optional-dependencies.dev`.
"""


class CIFixPatchResponse(BaseModel):
    """Structured patch proposed by Agent 8 to fix a failing GitHub Actions workflow."""

    root_cause_diagnosis: str = Field(min_length=10, max_length=600)
    fix_summary: str = Field(min_length=8, max_length=140)
    files_to_patch: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of workspace-relative path -> full corrected file contents.",
    )


def _extract_failed_steps(failed_jobs: list[dict[str, object]]) -> list[CIFailedStepInfo]:
    items: list[CIFailedStepInfo] = []
    for job in failed_jobs:
        job_name = str(job.get("name", "ci-job"))
        steps = job.get("steps")
        if isinstance(steps, list):
            for st in steps:
                if not isinstance(st, dict):
                    continue
                conc = str(st.get("conclusion", "")).lower()
                if conc not in {"success", "skipped", "neutral", ""}:
                    items.append(
                        CIFailedStepInfo(
                            job_name=job_name,
                            step_name=str(st.get("name", "unknown-step")),
                            conclusion=conc,
                        )
                    )
        if not any(i.job_name == job_name for i in items):
            items.append(
                CIFailedStepInfo(
                    job_name=job_name,
                    step_name="(job-level)",
                    conclusion=str(job.get("conclusion", "failure")).lower(),
                )
            )
    return items


def _try_deterministic_manifest_path_fix(workspace_dir: Path, failure_log: str) -> str | None:
    """Fix the classic non-portable host absolute path bug in `data/02_data_manifest.json` deterministically."""
    ws = workspace_dir.resolve()
    manifest_path = ws / "data" / "02_data_manifest.json"
    if not manifest_path.is_file():
        return None
    if not (
        "02_data_manifest.json" in failure_log
        or "test_manifest_sha256" in failure_log
        or HOST_ABS_PATH_RE.search(failure_log)
    ):
        return None

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    changed = False
    for item in data.get("verified_files", []):
        raw_lp = str(item.get("local_path", ""))
        if not raw_lp:
            continue
        if Path(raw_lp).is_absolute() or HOST_ABS_PATH_RE.search(raw_lp):
            try:
                rel = Path(raw_lp).resolve().relative_to(ws).as_posix()
            except ValueError:
                rel = f"data/raw/{Path(raw_lp).name}"
            item["local_path"] = rel
            changed = True

    if not changed:
        return None

    manifest_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return "Convert absolute host paths in data/02_data_manifest.json to portable relative paths"


def _validate_ci_patch_guardrails(files_to_patch: dict[str, str]) -> list[str]:
    """Reject unsafe or test-weakening patches proposed by the LLM."""
    violations: list[str] = []
    for rel_path, content in files_to_patch.items():
        norm = rel_path.strip().lstrip("/")
        low = norm.lower()
        if low == ".env" or (low.startswith(".env.") and low != ".env.example"):
            violations.append(f"Refusing to patch forbidden env file: {norm}")
        if norm.startswith(".github/workflows/"):
            violations.append(f"Refusing LLM edits to immutable CI workflow `{norm}`.")
        if norm.startswith("tests/"):
            violations.append(
                f"Refusing LLM edits to immutable test suite `{norm}` (fix production code instead)."
            )
        if HOST_ABS_PATH_RE.search(content):
            violations.append(f"Refusing patch containing non-portable host absolute path in `{norm}`.")
    return violations


def _collect_ci_editable_context(
    workspace_dir: Path,
    *,
    failure_log: str,
    max_total_chars: int = 20_000,
) -> dict[str, str]:
    """Collect the most relevant repository files for diagnosing a GitHub Actions failure."""
    ws = workspace_dir.resolve()
    priority_candidates = [
        ".github/workflows/ci.yml",
        "pyproject.toml",
        "data/02_data_manifest.json",
        "tests/test_data_schema.py",
        "tests/test_features_and_model.py",
        "tests/test_app_logic.py",
        "src/data/fetch.py",
        "src/data/clean.py",
        "src/features/build_features.py",
        "src/models/train.py",
        "src/models/evaluate.py",
        "src/models/inference.py",
        "app/main.py",
        "app/vercel.json",
    ]

    # Also capture any workspace-relative `.py` / `.json` / `.yml` files explicitly named in logs
    discovered_from_log: list[str] = []
    for match in re.findall(r"((?:src|tests|app|data|\.github)/[A-Za-z0-9_./-]+\.(?:py|json|yml|yaml|toml))", failure_log):
        if match not in discovered_from_log and (ws / match).is_file():
            discovered_from_log.append(match)

    mentioned = [
        rel
        for rel in [*discovered_from_log, *priority_candidates]
        if (rel in failure_log or Path(rel).name in failure_log) and (ws / rel).is_file()
    ]
    ordered = list(dict.fromkeys([*mentioned, *priority_candidates]))

    snapshot: dict[str, str] = {}
    used_chars = 0
    for rel in ordered:
        path = ws / rel
        if not path.is_file() or path.stat().st_size > 40_000:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if snapshot and used_chars + len(text) > max_total_chars:
            if rel not in mentioned:
                continue
            text = text[: max(1000, max_total_chars - used_chars)]
        snapshot[rel] = text
        used_chars += len(text)
        if used_chars >= max_total_chars:
            break
    return snapshot


class CIGuardianAgent(BaseAgent):
    """Agent 8: Monitors remote GitHub Actions CI after push and applies verified auto-fixes on failure."""

    name = "CIGuardianAgent"
    phase_name = "ci_guardian"

    def run(
        self,
        *,
        workspace_dir: Path,
        repo_info: GitHubRepoInfo,
        commit_sha: str,
        target_platform: Literal["hf_spaces", "vercel"],
        github_manager: GitHubRepoManager,
        code_runner: SandboxCodeRunner | None = None,
        max_fix_attempts: int = 2,
        appear_timeout_seconds: int = 45,
        completion_timeout_seconds: int = 300,
        poll_interval_seconds: float = 5.0,
        require_green: bool = True,
    ) -> tuple[CIGuardianArtifact, Path]:
        ws = workspace_dir.resolve()
        runner = code_runner or SandboxCodeRunner(
            ws,
            default_timeout_seconds=self.ctx.settings.forge.sandbox.command_timeout_seconds,
        )
        sandbox_cfg = self.ctx.settings.forge.sandbox

        current_sha = commit_sha
        fixes_applied: list[str] = []
        last_run_id: int | None = None
        last_run_url: str | None = None
        last_conclusion = "unknown"
        last_failed_steps: list[CIFailedStepInfo] = []
        last_failure_summary: str | None = None
        attempts_used = 0

        for attempt in range(1, max_fix_attempts + 2):
            attempts_used = attempt
            self.logger.info(
                "[%s] Monitoring GitHub Actions CI for %s@%s (attempt %d/%d)...",
                self.name,
                repo_info.full_name,
                current_sha[:8],
                attempt,
                max_fix_attempts + 1,
            )

            wf_run = github_manager.wait_for_ci_run(
                repo_info.name,
                head_sha=current_sha,
                appear_timeout_seconds=appear_timeout_seconds,
                completion_timeout_seconds=completion_timeout_seconds,
                poll_interval_seconds=poll_interval_seconds,
            )

            if wf_run is None:
                self.logger.warning(
                    "[%s] No GitHub Actions workflow run appeared for %s@%s within %ds.",
                    self.name,
                    repo_info.full_name,
                    current_sha[:8],
                    appear_timeout_seconds,
                )
                artifact = CIGuardianArtifact(
                    project_slug=repo_info.name,
                    repo_full_name=repo_info.full_name,
                    final_commit_sha=current_sha,
                    decision=CIGuardianDecision.NO_WORKFLOW_RUNS,
                    ci_passed=False,
                    conclusion="no_workflow_runs",
                    attempts=attempts_used,
                    fixes_applied=fixes_applied,
                    failure_summary=(
                        "No GitHub Actions workflow run was triggered (check if `.github/workflows/ci.yml` "
                        "was pushed with `workflow` PAT scope and Actions are enabled)."
                    ),
                )
                path = self.save_artifact("08_ci_guardian.json", artifact)
                if require_green:
                    raise CIGuardianFailureError(artifact)
                return artifact, path

            last_run_id = int(wf_run["id"]) if wf_run.get("id") is not None else None
            last_run_url = str(wf_run.get("html_url", "")) or None
            status = str(wf_run.get("status", "")).lower()
            last_conclusion = str(wf_run.get("conclusion") or status or "unknown").lower()

            # If workflow is still running/queued, extend wait instead of asking LLM to patch blindly
            if status in {"in_progress", "queued", "requested", "waiting", "pending"}:
                self.logger.info(
                    "[%s] CI run %s still `%s`; extending wait before diagnosing...",
                    self.name,
                    last_run_id,
                    status,
                )
                extended_run = github_manager.wait_for_ci_run(
                    repo_info.name,
                    head_sha=current_sha,
                    appear_timeout_seconds=10,
                    completion_timeout_seconds=completion_timeout_seconds,
                    poll_interval_seconds=poll_interval_seconds,
                )
                if extended_run is not None:
                    wf_run = extended_run
                    status = str(wf_run.get("status", "")).lower()
                    last_conclusion = str(wf_run.get("conclusion") or status or "unknown").lower()
                if status != "completed":
                    last_failure_summary = (
                        f"GitHub Actions run {last_run_id} did not complete (status={status})."
                    )
                    break

            if status == "completed" and last_conclusion == "success":
                decision = (
                    CIGuardianDecision.FIX_APPLIED_PASS
                    if fixes_applied
                    else CIGuardianDecision.PASS_CI
                )
                self.logger.info(
                    "[%s] GitHub Actions CI PASSED for %s@%s (%s) after %d fix(es).",
                    self.name,
                    repo_info.full_name,
                    current_sha[:8],
                    last_run_url or "N/A",
                    len(fixes_applied),
                )
                artifact = CIGuardianArtifact(
                    project_slug=repo_info.name,
                    repo_full_name=repo_info.full_name,
                    final_commit_sha=current_sha,
                    decision=decision,
                    ci_passed=True,
                    workflow_run_id=last_run_id,
                    workflow_run_url=last_run_url,
                    conclusion="success",
                    attempts=attempts_used,
                    fixes_applied=fixes_applied,
                )
                path = self.save_artifact("08_ci_guardian.json", artifact)
                return artifact, path

            # Fetch failing jobs & failure logs
            failed_jobs: list[dict[str, object]] = []
            failure_log = f"Workflow ended with status={status}, conclusion={last_conclusion}."
            if last_run_id is not None:
                try:
                    failed_jobs, failure_log = github_manager.get_failed_jobs_and_logs(
                        repo_info.name,
                        last_run_id,
                        max_log_lines=120,
                    )
                except Exception as exc:
                    self.logger.warning("[%s] Could not fetch CI failure logs: %s", self.name, exc)

            last_failed_steps = _extract_failed_steps(failed_jobs)
            last_failure_summary = failure_log[:700]

            if attempt > max_fix_attempts:
                break

            # Try deterministic zero-token fix first (e.g., host absolute path in manifest)
            backup_before_patch: dict[str, str | None] = {}
            patched_rel_paths: list[str] = []
            fix_summary = _try_deterministic_manifest_path_fix(ws, failure_log)
            if fix_summary is None:
                # Fall back to LLM-powered root-cause diagnosis & patch
                editable_context = _collect_ci_editable_context(ws, failure_log=failure_log)
                user_prompt = (
                    f"Repositorio: `{repo_info.full_name}` (commit `{current_sha[:8]}`)\n"
                    f"Intento de reparación CI: {attempt}/{max_fix_attempts}\n"
                    f"Pasos fallidos: {[s.model_dump() for s in last_failed_steps]}\n\n"
                    f"=== LOGS DE FALLO DE GITHUB ACTIONS ===\n{failure_log[:8000]}\n\n"
                    f"=== ARCHIVOS RELEVANTES DEL REPOSITORIO ===\n"
                    f"{json.dumps(editable_context, ensure_ascii=False, indent=2)}\n\n"
                    "REGLA CRÍTICA: `tests/` y `.github/workflows/` son INMUTABLES; corrige el código de producción (`src/`, `app/`, `pyproject.toml`, `data/02_data_manifest.json`).\n"
                    "Devuelve `root_cause_diagnosis`, `fix_summary` y `files_to_patch` con la solución exacta."
                )
                patch_resp, _ = self.call_structured(
                    tier=CapabilityTier.CODING,
                    system_prompt=CI_FIX_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    response_model=CIFixPatchResponse,
                    temperature=0.1,
                    max_tokens=12288,
                )
                if not patch_resp.files_to_patch:
                    self.logger.warning(
                        "[%s] LLM returned empty files_to_patch for CI failure: %s",
                        self.name,
                        patch_resp.root_cause_diagnosis,
                    )
                    break

                guardrail_errors = _validate_ci_patch_guardrails(patch_resp.files_to_patch)
                if guardrail_errors:
                    self.logger.error(
                        "[%s] Rejected unsafe CI fix patch: %s",
                        self.name,
                        "; ".join(guardrail_errors),
                    )
                    last_failure_summary = f"Unsafe CI patch rejected: {'; '.join(guardrail_errors)}"
                    break

                # Snapshot existing files for clean rollback if local gates fail
                for rel in patch_resp.files_to_patch:
                    target = runner.safe_resolve(rel)
                    backup_before_patch[rel] = (
                        target.read_text(encoding="utf-8", errors="replace")
                        if target.is_file()
                        else None
                    )
                patched_rel_paths = [p.lstrip("./") for p in patch_resp.files_to_patch]
                runner.write_files(patch_resp.files_to_patch)
                fix_summary = patch_resp.fix_summary

            # Rebuild Vercel bundle if data/features/models changed
            if (
                target_platform == "vercel"
                and (ws / "src" / "app" / "build_bundle.py").is_file()
                and any(
                    p.startswith(("src/data/", "src/features/", "src/models/"))
                    for p in patched_rel_paths
                )
            ):
                runner.run_python_module("src.app.build_bundle", timeout_seconds=120)

            # Auto-format/lint Python edits if ruff is available
            ruff_bin = _find_ruff_executable(runner)
            if ruff_bin:
                fix_targets = [
                    d
                    for d in ("src", "app", "tests")
                    if (ws / d).exists() and any((ws / d).rglob("*.py"))
                ]
                if fix_targets:
                    runner.run_command([ruff_bin, "check", "--fix", *fix_targets], timeout_seconds=60)

            # Re-verify all 4 local Quality Gates before pushing the fix to GitHub
            local_gates = run_all_quality_gates(
                ws,
                target_platform=target_platform,
                code_runner=runner,
                max_single_file_mb=float(sandbox_cfg.max_single_file_mb),
                max_repo_size_mb=float(sandbox_cfg.max_repo_size_mb),
            )
            if not local_gates.all_passed:
                # Roll back workspace to pre-patch state so failed LLM edits don't pollute repo
                for rel, prev_content in backup_before_patch.items():
                    target = runner.safe_resolve(rel)
                    if prev_content is None:
                        target.unlink(missing_ok=True)
                    else:
                        target.write_text(prev_content, encoding="utf-8")
                self.logger.error(
                    "[%s] Proposed CI fix failed local 4 Quality Gates — rolled back & aborted push:\n%s",
                    self.name,
                    local_gates.summary_text(),
                )
                last_failure_summary = (
                    f"Proposed CI fix failed local Quality Gates: {local_gates.summary_text()}"
                )
                break

            # Push verified CI fix and loop to re-check remote GitHub Actions
            current_sha = github_manager.push_workspace(
                ws,
                repo_info=repo_info,
                commit_message=f"fix(ci): {fix_summary[:68]}",
            )
            fixes_applied.append(fix_summary)
            self.logger.info(
                "[%s] Pushed verified CI fix (%s) -> commit %s; awaiting remote GitHub Actions...",
                self.name,
                fix_summary,
                current_sha[:8],
            )

        artifact = CIGuardianArtifact(
            project_slug=repo_info.name,
            repo_full_name=repo_info.full_name,
            final_commit_sha=current_sha,
            decision=CIGuardianDecision.FAIL_CI,
            ci_passed=False,
            workflow_run_id=last_run_id,
            workflow_run_url=last_run_url,
            conclusion=last_conclusion,
            attempts=attempts_used,
            fixes_applied=fixes_applied,
            failed_steps=last_failed_steps,
            failure_summary=last_failure_summary,
        )
        path = self.save_artifact("08_ci_guardian.json", artifact)
        if require_green:
            raise CIGuardianFailureError(artifact)
        return artifact, path
