"""Tests for Agent 8 (CIGuardianAgent), GitHub Actions REST API inspection, and portable-path guardrails."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
import respx

from dnr_ds_forge.agents.base import AgentContext
from dnr_ds_forge.agents.ci_guardian import (
    CIGuardianAgent,
    CIGuardianFailureError,
    _validate_ci_patch_guardrails,
)
from dnr_ds_forge.config import (
    ForgeSettings,
    ForgeYamlConfig,
    ProvidersCatalog,
    ProviderSpec,
)
from dnr_ds_forge.contracts.pipeline_contracts import CIGuardianDecision, QualityGateResult
from dnr_ds_forge.contracts.run_state import RunCheckpoint
from dnr_ds_forge.llm.discovery import ModelDiscoveryService, ProviderDiscoveryResult
from dnr_ds_forge.llm.providers import LLMResponse
from dnr_ds_forge.llm.router import FreeLLMRouter
from dnr_ds_forge.publishers.github_manager import (
    GitHubRepoInfo,
    GitHubRepoManager,
    extract_ci_failure_excerpt,
)
from dnr_ds_forge.sandbox.code_runner import SandboxCodeRunner
from dnr_ds_forge.sandbox.quality_gates import QualityGatesReport, run_gate_security_and_size
from dnr_ds_forge.sandbox.venv_manager import WorkspaceVenvManager


class _HostVenvManager(WorkspaceVenvManager):
    @property
    def python_executable(self) -> Path:
        return Path(sys.executable)

    @property
    def bin_dir(self) -> Path:
        return Path(sys.executable).parent

    def ensure_venv(self, timeout_seconds: int = 180) -> Path:
        return Path(sys.executable)


class _ScriptedRouter(FreeLLMRouter):
    def __init__(self, settings: ForgeSettings, responses: list[dict[str, Any]]) -> None:
        super().__init__(settings, discovery=ModelDiscoveryService(settings))
        self._responses = list(responses)
        self._idx = 0

    def get_discovered_models(self, force_refresh: bool = False):
        return {
            "gemini": ProviderDiscoveryResult(
                provider="gemini",
                active_models=["gemini-3.8-flash"],
                ranked_by_tier={
                    "reasoning": ["gemini-3.8-flash"],
                    "coding": ["gemini-3.8-flash"],
                    "structured_fast": ["gemini-3.8-flash"],
                },
            )
        }

    def complete_text(self, **kwargs: Any) -> LLMResponse:
        payload = self._responses[self._idx]
        self._idx += 1
        return LLMResponse(
            provider="gemini",
            model="gemini-3.8-flash",
            content=json.dumps(payload, ensure_ascii=False),
            prompt_tokens=80,
            completion_tokens=100,
            total_tokens=180,
        )


def _settings(tmp_path: Path) -> ForgeSettings:
    catalog = ProvidersCatalog(
        providers={
            "gemini": ProviderSpec(
                name="gemini",
                kind="google_genai",
                env_keys=["GEMINI_API_KEYS"],
                discovery_mode="google_genai_list",
            )
        },
        tier_provider_order={"reasoning": ["gemini"], "coding": ["gemini"], "structured_fast": ["gemini"]},
    )
    return ForgeSettings(
        root_dir=tmp_path,
        forge=ForgeYamlConfig(),
        providers_catalog=catalog,
        provider_api_keys={"gemini": ["test-key"]},
        github_owner="surzua",
        github_pat="ghp_testtoken123",
    )


def _seed_workspace_with_abs_manifest(tmp_path: Path) -> Path:
    ws = tmp_path / "workspaces" / "demo-ci-repo"
    (ws / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (ws / "src").mkdir(parents=True, exist_ok=True)
    (ws / "tests").mkdir(parents=True, exist_ok=True)
    (ws / "app").mkdir(parents=True, exist_ok=True)

    raw_csv = ws / "data" / "raw" / "sample.csv"
    raw_csv.write_text("entity,year,val\nChile,2024,1.2\n", encoding="utf-8")
    (ws / "data" / "02_data_manifest.json").write_text(
        json.dumps(
            {
                "verified_files": [
                    {
                        "local_path": f"/Users/someone/Proyectos/dnr-ds-forge/workspaces/demo-ci-repo/data/raw/{raw_csv.name}",
                        "sha256": "a" * 64,
                    }
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (ws / "src" / "helper.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (ws / "tests" / "test_basic.py").write_text(
        "from src.helper import add\n\ndef test_add() -> None:\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )
    return ws


def test_gate3_catches_non_portable_host_absolute_paths(tmp_path: Path) -> None:
    ws = _seed_workspace_with_abs_manifest(tmp_path)
    res = run_gate_security_and_size(ws)
    assert res.passed is False
    assert "Non-portable host absolute path" in res.details
    assert "data/02_data_manifest.json" in res.details


def test_extract_ci_failure_excerpt_strips_timestamps_and_focuses_failures() -> None:
    raw = "\n".join(
        [
            "2026-12-16T18:13:42.449Z Downloading pytest...",
            "2026-12-16T18:13:56.314Z ....F....",
            "2026-12-16T18:13:56.315Z =================================== FAILURES ===================================",
            "2026-12-16T18:13:56.316Z FAILED tests/test_data_schema.py::test_manifest_sha256",
            "2026-12-16T18:13:56.317Z AssertionError: Missing file /Users/seb/data/raw/a.csv",
        ]
    )
    excerpt = extract_ci_failure_excerpt(raw, max_lines=50)
    assert "2026-12-16T" not in excerpt
    assert "=== FAILURES ===" in excerpt
    assert "AssertionError: Missing file /Users/seb/data/raw/a.csv" in excerpt


def test_ci_patch_guardrails_block_weakening_and_secrets() -> None:
    bad = _validate_ci_patch_guardrails(
        {
            ".github/workflows/ci.yml": "run: pytest -q || true\n",
            "tests/test_a.py": "import pytest\ndef test_x():\n    pytest.skip('later')\n",
            ".env": "SECRET=123",
        }
    )
    assert len(bad) >= 3


@respx.mock
def test_ci_guardian_fixes_manifest_path_deterministically_and_verifies_green(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    ws = _seed_workspace_with_abs_manifest(tmp_path)
    run_dir = settings.runs_dir / "run_ci_det"
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    cp = RunCheckpoint(run_id="run_ci_det")

    ctx = AgentContext(
        run_id="run_ci_det",
        run_dir=run_dir,
        artifacts_dir=artifacts_dir,
        settings=settings,
        router=_ScriptedRouter(settings, responses=[]),  # 0 LLM calls needed!
        checkpoint=cp,
    )

    repo_info = GitHubRepoInfo(
        owner="surzua",
        name="demo-ci-repo",
        full_name="surzua/demo-ci-repo",
        html_url="https://github.com/surzua/demo-ci-repo",
        clone_url="https://github.com/surzua/demo-ci-repo.git",
        private=True,
    )

    # First SHA fails with missing /Users/... path; second SHA succeeds!
    respx.get("https://api.github.com/repos/surzua/demo-ci-repo/actions/runs?per_page=5&head_sha=sha_fail_1").mock(
        return_value=httpx.Response(
            200,
            json={
                "workflow_runs": [
                    {
                        "id": 1001,
                        "status": "completed",
                        "conclusion": "failure",
                        "html_url": "https://github.com/surzua/demo-ci-repo/actions/runs/1001",
                    }
                ]
            },
        )
    )
    respx.get("https://api.github.com/repos/surzua/demo-ci-repo/actions/runs/1001/jobs").mock(
        return_value=httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "id": 2001,
                        "name": "quality",
                        "conclusion": "failure",
                        "steps": [{"name": "Run Pytest suite", "conclusion": "failure"}],
                    }
                ]
            },
        )
    )
    respx.get("https://api.github.com/repos/surzua/demo-ci-repo/actions/jobs/2001/logs").mock(
        return_value=httpx.Response(
            200,
            text=(
                "2026-12-16T18:13:56Z === FAILURES ===\n"
                "2026-12-16T18:13:56Z FAILED tests/test_data_schema.py::test_manifest_sha256\n"
                "2026-12-16T18:13:56Z AssertionError: Missing file /Users/someone/Proyectos/dnr-ds-forge/workspaces/demo-ci-repo/data/raw/sample.csv\n"
            ),
        )
    )
    respx.get("https://api.github.com/repos/surzua/demo-ci-repo/actions/runs?per_page=5&head_sha=sha_pass_2").mock(
        return_value=httpx.Response(
            200,
            json={
                "workflow_runs": [
                    {
                        "id": 1002,
                        "status": "completed",
                        "conclusion": "success",
                        "html_url": "https://github.com/surzua/demo-ci-repo/actions/runs/1002",
                    }
                ]
            },
        )
    )

    fake_green_gates = QualityGatesReport(
        workspace_dir=str(ws),
        target_platform="vercel",
        gates=[
            QualityGateResult(gate_name="gate_1_ruff_lint", passed=True, details="ok"),
            QualityGateResult(gate_name="gate_2_pytest_non_trivial", passed=True, details="ok"),
            QualityGateResult(gate_name="gate_3_security_and_size", passed=True, details="ok"),
            QualityGateResult(gate_name="gate_4_ui_smoke_test", passed=True, details="ok"),
        ],
    )

    with httpx.Client() as client:
        gh = GitHubRepoManager(owner="surzua", token="ghp_testtoken123", client=client)
        runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))
        with (
            patch("dnr_ds_forge.agents.ci_guardian.run_all_quality_gates", return_value=fake_green_gates),
            patch.object(gh, "push_workspace", return_value="sha_pass_2") as mock_push,
        ):
            artifact, art_path = CIGuardianAgent(ctx).run(
                workspace_dir=ws,
                repo_info=repo_info,
                commit_sha="sha_fail_1",
                target_platform="vercel",
                github_manager=gh,
                code_runner=runner,
                poll_interval_seconds=0.0,
            )

    assert mock_push.called
    assert art_path.is_file()
    assert artifact.ci_passed is True
    assert artifact.decision == CIGuardianDecision.FIX_APPLIED_PASS
    assert artifact.final_commit_sha == "sha_pass_2"
    assert artifact.workflow_run_id == 1002
    assert len(artifact.fixes_applied) == 1

    # Verify manifest on disk now uses relative portable path
    updated_manifest = json.loads((ws / "data" / "02_data_manifest.json").read_text(encoding="utf-8"))
    assert updated_manifest["verified_files"][0]["local_path"] == "data/raw/sample.csv"


@respx.mock
def test_ci_guardian_llm_patch_and_failure_raises_when_still_red(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    ws = _seed_workspace_with_abs_manifest(tmp_path)
    # Fix manifest first so deterministic fix doesn't trigger; test LLM patch flow
    (ws / "data" / "02_data_manifest.json").write_text(
        json.dumps({"verified_files": [{"local_path": "data/raw/sample.csv", "sha256": "a" * 64}]}),
        encoding="utf-8",
    )

    run_dir = settings.runs_dir / "run_ci_llm"
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    cp = RunCheckpoint(run_id="run_ci_llm")

    router = _ScriptedRouter(
        settings,
        responses=[
            {
                "root_cause_diagnosis": "add() returned wrong value on Linux test case.",
                "fix_summary": "Fix add() implementation in src/helper.py",
                "files_to_patch": {
                    "src/helper.py": "def add(a: int, b: int) -> int:\n    return int(a) + int(b)\n"
                },
            }
        ],
    )
    ctx = AgentContext(
        run_id="run_ci_llm",
        run_dir=run_dir,
        artifacts_dir=artifacts_dir,
        settings=settings,
        router=router,
        checkpoint=cp,
    )
    repo_info = GitHubRepoInfo(
        owner="surzua",
        name="demo-ci-repo",
        full_name="surzua/demo-ci-repo",
        html_url="https://github.com/surzua/demo-ci-repo",
        clone_url="https://github.com/surzua/demo-ci-repo.git",
        private=True,
    )

    # Both SHA1 and SHA2 fail -> should raise CIGuardianFailureError after max_fix_attempts=1
    for sha, rid, jid in [("sha_1", 3001, 4001), ("sha_2", 3002, 4002)]:
        respx.get(f"https://api.github.com/repos/surzua/demo-ci-repo/actions/runs?per_page=5&head_sha={sha}").mock(
            return_value=httpx.Response(
                200,
                json={
                    "workflow_runs": [
                        {
                            "id": rid,
                            "status": "completed",
                            "conclusion": "failure",
                            "html_url": f"https://github.com/surzua/demo-ci-repo/actions/runs/{rid}",
                        }
                    ]
                },
            )
        )
        respx.get(f"https://api.github.com/repos/surzua/demo-ci-repo/actions/runs/{rid}/jobs").mock(
            return_value=httpx.Response(
                200,
                json={"jobs": [{"id": jid, "name": "quality", "conclusion": "failure", "steps": []}]},
            )
        )
        respx.get(f"https://api.github.com/repos/surzua/demo-ci-repo/actions/jobs/{jid}/logs").mock(
            return_value=httpx.Response(200, text="=== FAILURES ===\nAssertionError in tests/test_basic.py")
        )

    fake_green_gates = QualityGatesReport(
        workspace_dir=str(ws),
        target_platform="vercel",
        gates=[QualityGateResult(gate_name="gate_1_ruff_lint", passed=True, details="ok")],
    )

    with httpx.Client() as client:
        gh = GitHubRepoManager(owner="surzua", token="ghp_testtoken123", client=client)
        runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))
        with (
            patch("dnr_ds_forge.agents.ci_guardian.run_all_quality_gates", return_value=fake_green_gates),
            patch.object(gh, "push_workspace", return_value="sha_2"),
            pytest.raises(CIGuardianFailureError) as exc_info,
        ):
            CIGuardianAgent(ctx).run(
                workspace_dir=ws,
                repo_info=repo_info,
                commit_sha="sha_1",
                target_platform="vercel",
                github_manager=gh,
                code_runner=runner,
                max_fix_attempts=1,
                poll_interval_seconds=0.0,
                require_green=True,
            )

    assert exc_info.value.artifact.ci_passed is False
    assert exc_info.value.artifact.decision == CIGuardianDecision.FAIL_CI
    assert len(exc_info.value.artifact.fixes_applied) == 1
    assert "int(a) + int(b)" in (ws / "src" / "helper.py").read_text(encoding="utf-8")
