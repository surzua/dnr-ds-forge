"""Tests for P3 audit fixes: Multi-LLM resilience, CI Guardian immutability, Telegram HTML, HITL /key, flock/GC, and DNR Git Blobs."""

from __future__ import annotations

import base64
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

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
from dnr_ds_forge.contracts.pipeline_contracts import (
    DataManifestArtifact,
    DataManifestStatus,
    HumanInputRequest,
)
from dnr_ds_forge.contracts.run_state import RunCheckpoint, RunStatus
from dnr_ds_forge.hitl.telegram_gateway import _split_html_message
from dnr_ds_forge.intake.dnr_bridge import DNRBridge
from dnr_ds_forge.llm.discovery import filter_and_rank_models
from dnr_ds_forge.llm.health_tracker import (
    KeyHealthTracker,
    TokenBudgetGuard,
    is_daily_quota_error,
)
from dnr_ds_forge.llm.providers import (
    LLMModelUnavailableError,
    OpenAICompatibleProviderClient,
)
from dnr_ds_forge.llm.router import extract_json_payload
from dnr_ds_forge.orchestrator.engine import ForgeEngine, _upsert_dotenv_secret
from dnr_ds_forge.publishers.github_manager import GitHubRepoInfo, GitHubRepoManager

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _minimal_settings(tmp_path: Path) -> ForgeSettings:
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
        provider_api_keys={"gemini": ["fake-key"]},
        dnr_github_repo="surzua/DNR",
        github_owner="surzua",
        github_pat="ghp_testtoken1234567890",
    )


def test_extract_json_handles_unclosed_think_and_stray_braces() -> None:
    # Closed think + prose with stray braces before valid JSON
    text = '<think>reasoning {foo}</think> Here is result {invalid}: {"ok": true, "n": 42}'
    assert extract_json_payload(text) == {"ok": True, "n": 42}

    # Unclosed think block after valid JSON
    text2 = '{"status": "ready"}\n<think>truncated thought {broken'
    assert extract_json_payload(text2) == {"status": "ready"}


def test_402_disables_only_model_and_auth_requires_repeated_401() -> None:
    resp_402 = httpx.Response(402, json={"error": {"message": "Payment required for model"}})
    with pytest.raises(LLMModelUnavailableError):
        OpenAICompatibleProviderClient._raise_for_status(resp_402, "openrouter", "model:free")

    tracker = KeyHealthTracker()
    t0 = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
    # Single 403 WAF does NOT permanently disable key
    tracker.mark_auth_error("groq", 0, reason="waf 403", status_code=403, now=t0)
    assert tracker.is_key_available("groq", 0, now=t0 + timedelta(seconds=60)) is False
    assert tracker.is_key_available("groq", 0, now=t0 + timedelta(seconds=310)) is True

    # Pure 401 requires 3 consecutive failures before permanent disable
    tracker.mark_auth_error("gemini", 0, reason="401 #1", status_code=401, now=t0)
    tracker.mark_auth_error("gemini", 0, reason="401 #2", status_code=401, now=t0)
    assert tracker.is_key_available("gemini", 0, now=t0 + timedelta(seconds=130)) is True
    tracker.mark_auth_error("gemini", 0, reason="401 #3", status_code=401, now=t0)
    assert tracker.is_key_available("gemini", 0, now=t0 + timedelta(days=30)) is False

    # Bare "daily" must not trigger 24h RPD lockout
    assert not is_daily_quota_error("Check your daily dashboard for rate limit info")
    assert is_daily_quota_error("Quota exceeded: requests per day (RPD)")


def test_discovery_blocks_weak_model_tail_in_reasoning_and_coding() -> None:
    spec = ProviderSpec(
        name="openrouter",
        kind="openai_compatible",
        preferred_models={
            "reasoning": ["deepseek/deepseek-r1"],
            "coding": ["qwen/qwen3-coder"],
            "structured_fast": ["small/fast-8b"],
        },
    )
    raw = [
        "deepseek/deepseek-r1:free",
        "qwen/qwen3-coder:free",
        "small/fast-8b:free",
        "tiny/random-1b:free",
    ]
    _, ranked = filter_and_rank_models(raw, spec)
    assert ranked["reasoning"] == ["deepseek/deepseek-r1:free"]
    assert ranked["coding"] == ["qwen/qwen3-coder:free"]
    assert "tiny/random-1b:free" not in ranked["reasoning"]
    assert "tiny/random-1b:free" not in ranked["coding"]


def test_budget_guard_restore_and_repair_not_counted_as_phase_call() -> None:
    guard = TokenBudgetGuard(max_tokens_per_run=5000, max_llm_calls_per_phase=2)
    guard.restore_usage(total_tokens=1200, calls_by_phase={"packaging": 1})
    assert guard.total_tokens == 1200
    assert guard.calls_by_phase["packaging"] == 1
    guard.record_usage("packaging", prompt_tokens=100, completion_tokens=50, count_call=False)
    assert guard.total_tokens == 1350
    assert guard.calls_by_phase["packaging"] == 1


@respx.mock
def test_ci_guardian_immutable_tests_and_no_workflow_runs_raises(tmp_path: Path) -> None:
    assert CIGuardianAgent.phase_name == "ci_guardian"
    violations = _validate_ci_patch_guardrails(
        {
            "tests/test_anything.py": "def test_ok():\n    assert 1 == 1\n",
            ".github/workflows/ci.yml": "name: CI\n",
        }
    )
    assert len(violations) == 2
    assert any("immutable test suite" in v for v in violations)
    assert any("immutable CI workflow" in v for v in violations)

    settings = _minimal_settings(tmp_path)
    run_dir = settings.runs_dir / "r_nowf"
    (run_dir / "artifacts").mkdir(parents=True)
    ws = tmp_path / "ws_nowf"
    ws.mkdir()
    ctx = AgentContext(
        run_id="r_nowf",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        settings=settings,
        router=ForgeEngine(settings).router,
        checkpoint=RunCheckpoint(run_id="r_nowf"),
    )
    repo_info = GitHubRepoInfo(
        owner="surzua",
        name="demo",
        full_name="surzua/demo",
        html_url="https://github.com/surzua/demo",
        clone_url="https://github.com/surzua/demo.git",
        private=True,
    )
    respx.get("https://api.github.com/repos/surzua/demo/actions/runs?per_page=5&head_sha=abc123").mock(
        return_value=httpx.Response(200, json={"workflow_runs": []})
    )
    gh = GitHubRepoManager(owner="surzua", token="ghp_test123")
    with pytest.raises(CIGuardianFailureError):
        CIGuardianAgent(ctx).run(
            workspace_dir=ws,
            repo_info=repo_info,
            commit_sha="abc123",
            target_platform="vercel",
            github_manager=gh,
            appear_timeout_seconds=1,
            poll_interval_seconds=0.05,
            require_green=True,
        )


def test_split_html_message_balances_pre_tags() -> None:
    body = "<b>Header</b>\n<pre>" + ("line of text\n" * 80) + "</pre>"
    chunks = _split_html_message(body, max_chars=400)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.count("<pre>") == chunk.count("</pre>")
        assert len(chunk) <= 400


def test_engine_key_validation_running_guard_flock_and_venv_gc(tmp_path: Path) -> None:
    settings = _minimal_settings(tmp_path)
    engine = ForgeEngine(settings)

    # 1. /key rejects unauthorized key name (blocks overwriting GITHUB_PAT)
    run_wait = settings.runs_dir / "run_wait_key"
    (run_wait / "artifacts").mkdir(parents=True)
    RunCheckpoint(run_id="run_wait_key", status=RunStatus.WAITING_HUMAN_INPUT).save_atomic(
        run_wait / "checkpoint.json"
    )
    manifest = DataManifestArtifact(
        dnr_id="2026-12-12-001",
        project_slug="sec-test",
        status=DataManifestStatus.WAITING_HUMAN_INPUT,
        human_input_request=HumanInputRequest(
            credential_env_var="SEC_OPEN_API_KEY",
            provider_name="SEC",
            reason="401",
            instructions="Reply /key SEC_OPEN_API_KEY=val",
        ),
    )
    (run_wait / "artifacts" / "02_data_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SEC_OPEN_API_KEY"):
        engine.inject_key_and_resume(
            run_dir=run_wait, key_name="GITHUB_PAT", key_value="pwned"
        )

    # Quoted .env write
    env_file = tmp_path / ".env"
    _upsert_dotenv_secret(env_file, "SEC_OPEN_API_KEY", "abc def=123")
    assert 'SEC_OPEN_API_KEY="abc def=123"' in env_file.read_text(encoding="utf-8")

    # 2. resolve_run_dir refuses to silently act on old run while latest run is RUNNING
    run_old = settings.runs_dir / "run_old_approval"
    RunCheckpoint(
        run_id="run_old_approval",
        status=RunStatus.WAITING_HUMAN_APPROVAL,
        updated_at_utc=datetime(2026, 12, 10, tzinfo=UTC),
    ).save_atomic(run_old / "checkpoint.json")
    run_active = settings.runs_dir / "run_active_now"
    RunCheckpoint(
        run_id="run_active_now",
        status=RunStatus.RUNNING,
        updated_at_utc=datetime(2026, 12, 16, tzinfo=UTC),
    ).save_atomic(run_active / "checkpoint.json")
    with pytest.raises(RuntimeError, match="currently RUNNING"):
        engine.resolve_run_dir(preferred_statuses={RunStatus.WAITING_HUMAN_APPROVAL})

    # 3. flock & stale .venv garbage collection
    with engine.acquire_forge_lock():
        assert (settings.runs_dir / ".forge.lock").exists()

    old_venv = settings.workspaces_dir / "old_run" / "proj" / ".venv"
    old_venv.mkdir(parents=True)
    old_ts = (datetime.now(UTC) - timedelta(days=20)).timestamp()
    os.utime(old_venv, (old_ts, old_ts))
    removed = engine.cleanup_stale_workspace_venvs(max_age_days=14)
    assert old_venv in removed
    assert not old_venv.exists()


@respx.mock
def test_dnr_bridge_uses_git_blobs_over_1mb_and_retries_409(tmp_path: Path) -> None:
    settings = _minimal_settings(tmp_path)
    history_items = [
        {
            "id": "2026-12-15-001",
            "timestamp": "2026-12-15T12:00:00Z",
            "topic": "Test",
            "status": "accepted",
        }
    ]
    b64_blob = base64.b64encode(json.dumps(history_items).encode("utf-8")).decode("ascii")

    # Contents API omits content (> 1 MB), returns sha; Git Blobs API returns content
    respx.get("https://api.github.com/repos/surzua/DNR/contents/data/history.json").mock(
        side_effect=[
            httpx.Response(200, json={"sha": "blobsha1", "encoding": "none", "content": ""}),
            httpx.Response(200, json={"sha": "blobsha2", "encoding": "base64", "content": b64_blob}),
        ]
    )
    blob_route = respx.get("https://api.github.com/repos/surzua/DNR/git/blobs/blobsha1").mock(
        return_value=httpx.Response(200, json={"encoding": "base64", "content": b64_blob})
    )
    put_route = respx.put("https://api.github.com/repos/surzua/DNR/contents/data/history.json").mock(
        side_effect=[
            httpx.Response(409, json={"message": "sha mismatch"}),
            httpx.Response(200, json={"commit": {"sha": "commit999"}}),
        ]
    )

    bridge = DNRBridge(settings)
    changed, already, sha = bridge._mark_published_via_github(
        dnr_id="2026-12-15-001",
        product_url="https://example.vercel.app",
        notes="published",
    )
    assert blob_route.called
    assert put_route.call_count == 2
    assert changed is True and already is False and sha == "commit999"


def test_cloudflare_worker_and_github_workflow_ops_guardrails() -> None:
    worker_js = (PROJECT_ROOT / "deploy" / "cloudflare" / "telegram_resume_worker.js").read_text(
        encoding="utf-8"
    )
    assert 'action: "poll_telegram"' not in worker_js
    assert "const inputs = { action: cmd };" in worker_js

    wf_yml = (PROJECT_ROOT / ".github" / "workflows" / "weekly_ds_forge.yml").read_text(
        encoding="utf-8"
    )
    assert "~/.cache/uv" in wf_yml
    assert "inputs.action == 'revise'" in wf_yml
    # Must NOT cache workspaces/*/.venv
    assert "\n            workspaces\n" not in wf_yml
