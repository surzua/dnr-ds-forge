"""Layer 5 tests: Telegram bidirectional HITL, DNR mark-published sync, and Engine checkpoint/resume."""

from __future__ import annotations

import base64
import json
import os
import plistlib
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
import yaml

from dnr_ds_forge.config import (
    ForgeSettings,
    ForgeYamlConfig,
    ProvidersCatalog,
    ProviderSpec,
)
from dnr_ds_forge.contracts.pipeline_contracts import (
    BaselineDefinition,
    DataManifestArtifact,
    DataManifestStatus,
    DeploymentCardArtifact,
    DSTaskFamily,
    EDAReportArtifact,
    HumanInputRequest,
    HypothesisItem,
    ModelComparisonRow,
    ModelingResultArtifact,
    ProblemSpecArtifact,
    QualityGateResult,
    ReviewerDecision,
    ValidationCardArtifact,
    VerifiedDataFile,
)
from dnr_ds_forge.contracts.run_state import PipelinePhase, RunCheckpoint, RunStatus
from dnr_ds_forge.hitl.telegram_gateway import (
    TelegramCommandType,
    TelegramGateway,
    format_approval_card,
    format_published_card,
    format_status_card,
    format_waiting_input_card,
    parse_telegram_command,
)
from dnr_ds_forge.intake.dnr_bridge import DNRBridge, DNRBridgeError
from dnr_ds_forge.orchestrator.engine import ForgeEngine
from dnr_ds_forge.publishers.github_manager import GitHubRepoInfo, GitHubRepoManager
from dnr_ds_forge.publishers.hf_spaces_deployer import HFSpaceInfo, HFSpacesDeployer
from dnr_ds_forge.publishers.vercel_deployer import VercelDeployer, VercelDeploymentInfo

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_settings(tmp_path: Path, **overrides: Any) -> ForgeSettings:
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
    defaults: dict[str, Any] = {
        "root_dir": tmp_path,
        "forge": ForgeYamlConfig(),
        "providers_catalog": catalog,
        "provider_api_keys": {"gemini": ["test-gemini-key"]},
        "dnr_github_repo": "surzua/DNR",
        "github_owner": "surzua",
        "github_pat": "ghp_testtoken123456",
        "telegram_bot_token": "123456:TEST_BOT_TOKEN",
        "telegram_chat_id": "777000111",
        "hf_username": "surzua",
        "hf_token": "hf_testtoken123456",
        "vercel_token": "vc_testtoken123456",
    }
    defaults.update(overrides)
    return ForgeSettings(**defaults)


def _sample_problem_spec(slug: str = "cortes-luz-test", dnr_id: str = "2026-12-12-001") -> ProblemSpecArtifact:
    return ProblemSpecArtifact(
        dnr_id=dnr_id,
        project_slug=slug,
        title="Benchmark de Cortes de Luz en Sistemas Frontales",
        executive_question="¿Cómo se comparan los cortes eléctricos entre regiones?",
        ds_task_family=DSTaskFamily.STATISTICAL_OR_ECONOMETRIC_INFERENCE,
        target_audience="Ciudadanos y analistas energéticos",
        community_value_proposition="Transparencia reproducible con datos abiertos verificados.",
        hypotheses=[
            HypothesisItem(
                id="H1",
                statement="Existen diferencias estructurales persistentes entre entidades.",
                testable_signal="Reducción de MAE por entidad vs media global",
                expected_direction="menor MAE",
            ),
            HypothesisItem(
                id="H2",
                statement="La tendencia temporal varía por nivel de acceso eléctrico.",
                testable_signal="Correlación negativa entre acceso y cortes",
                expected_direction="negativa",
            ),
        ],
        primary_ds_metric="MAE",
        secondary_ds_metrics=["RMSE"],
        baseline_definition=BaselineDefinition(
            name="Media Global",
            description="Predice el promedio histórico global para todas las entidades.",
            why_honest_benchmark="Es el punto de partida más simple sin memorizar entidades.",
        ),
        business_or_citizen_metric="Horas equivalentes de interrupción estimadas por empresa al mes.",
        recommended_split_strategy="grouped",
        data_requirements=["Series históricas de cortes eléctricos abiertas"],
        candidate_data_queries=["power outages owid"],
        explicit_non_goals=["No es un sistema oficial de reclamos SEC", "No predice cortes minuto a minuto"],
        preferred_deployment_platform="vercel",
        deployment_rationale="Resultados precomputables para carga ultrarrápida en móvil.",
    )


def _sample_deployment_card(
    slug: str = "cortes-luz-test",
    dnr_id: str = "2026-12-12-001",
    platform: str = "vercel",
) -> DeploymentCardArtifact:
    preview_url = (
        f"https://{slug}-preview123.vercel.app"
        if platform == "vercel"
        else f"https://huggingface.co/spaces/surzua/{slug}"
    )
    return DeploymentCardArtifact(
        project_slug=slug,
        dnr_id=dnr_id,
        target_platform=platform,  # type: ignore[arg-type]
        private_github_url=f"https://github.com/surzua/{slug}",
        preview_app_url=preview_url,
        quality_gates=[
            QualityGateResult(gate_name="gate_1_ruff_lint", passed=True, details="0 errors"),
            QualityGateResult(gate_name="gate_2_pytest_non_trivial", passed=True, details="10 tests"),
            QualityGateResult(gate_name="gate_3_security_and_size", passed=True, details="0 secrets"),
            QualityGateResult(gate_name="gate_4_ui_smoke_test", passed=True, details="HTTP 200"),
        ],
        ux_review_passed=True,
        ux_score=8.8,
        launch_kit_path="docs/LAUNCH_KIT.md",
        linkedin_draft=f"Hallazgo real verificado. App: {preview_url} | Repo: https://github.com/surzua/{slug}",
        reddit_draft=f"Post transparente. Explora: {preview_url}",
        x_draft=f"1/3 Hilo breve {preview_url}",
    )


def _seed_waiting_approval_run(
    settings: ForgeSettings,
    *,
    run_id: str = "run_20261216_010000_abc123",
    slug: str = "cortes-luz-test",
    dnr_id: str = "2026-12-12-001",
    platform: str = "vercel",
) -> tuple[Path, Path]:
    run_dir = settings.runs_dir / run_id
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    spec = _sample_problem_spec(slug=slug, dnr_id=dnr_id)
    dep = _sample_deployment_card(slug=slug, dnr_id=dnr_id, platform=platform)
    manifest = DataManifestArtifact(
        dnr_id=dnr_id,
        project_slug=slug,
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path="data/raw/sample.csv",
                source_name="OWID",
                source_url="https://example.org/sample.csv",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                sha256="a" * 64,
                size_bytes=1024,
                row_count=120,
                column_names=["entity", "year", "outages"],
            )
        ],
    )
    eda = EDAReportArtifact(
        project_slug=slug,
        fetch_script_path="src/data/fetch.py",
        clean_script_path="src/data/clean.py",
        processed_dataset_path="data/processed/clean.csv",
        data_dictionary_path="docs/DATA_DICTIONARY.md",
        row_count_clean=120,
        column_count=3,
        temporal_coverage="2010-2024",
        preliminary_findings=["Cobertura estable en 20 entidades."],
        data_schema_tests_passed=True,
    )
    modeling = ModelingResultArtifact(
        project_slug=slug,
        split_strategy="grouped",
        baseline_metric_value=6.5,
        best_model_name="Entity-Level Benchmark",
        best_model_metric_value=2.1,
        beats_baseline=True,
        comparisons=[
            ModelComparisonRow(
                model_name="Media Global",
                is_baseline=True,
                primary_metric_name="MAE",
                primary_metric_value=6.5,
            ),
            ModelComparisonRow(
                model_name="Entity-Level Benchmark",
                is_baseline=False,
                primary_metric_name="MAE",
                primary_metric_value=2.1,
            ),
        ],
        reproducibility_verified=True,
    )
    validation = ValidationCardArtifact(
        project_slug=slug,
        decision=ReviewerDecision.APPROVE_MODEL,
        leakage_audit_passed=True,
        baseline_comparison_summary="Reduce MAE de 6.5 a 2.1.",
        citizen_impact_translation="Permite comparar el desempeño eléctrico frente a pares globales.",
        limitations=["Datos agregados a nivel país/región."],
        model_card_path="docs/MODEL_CARD.md",
    )

    (artifacts_dir / "01_problem_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    (artifacts_dir / "02_data_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (artifacts_dir / "03_eda_report.json").write_text(eda.model_dump_json(indent=2), encoding="utf-8")
    (artifacts_dir / "04_modeling_result.json").write_text(modeling.model_dump_json(indent=2), encoding="utf-8")
    (artifacts_dir / "05_validation_card.json").write_text(validation.model_dump_json(indent=2), encoding="utf-8")
    dep_path = artifacts_dir / "06_deployment_card.json"
    dep_path.write_text(dep.model_dump_json(indent=2), encoding="utf-8")

    ws_dir = settings.workspaces_dir / slug
    (ws_dir / "app").mkdir(parents=True, exist_ok=True)
    (ws_dir / "docs").mkdir(parents=True, exist_ok=True)
    (ws_dir / "app" / "index.html").write_text("<html><body>OK</body></html>", encoding="utf-8")
    (ws_dir / "README.md").write_text(f"# {slug}\nLive: {dep.preview_app_url}\n", encoding="utf-8")
    (ws_dir / "docs" / "LAUNCH_KIT.md").write_text(f"App: {dep.preview_app_url}\n", encoding="utf-8")

    cp = RunCheckpoint(
        run_id=run_id,
        dry_run=False,
        status=RunStatus.WAITING_HUMAN_APPROVAL,
        current_phase=PipelinePhase.PUBLISHED,
        completed_phases=[
            PipelinePhase.INTAKE,
            PipelinePhase.TRIAGE,
            PipelinePhase.FRAMING,
            PipelinePhase.DATA_SCOUT,
            PipelinePhase.DATA_PREP,
            PipelinePhase.MODELING,
            PipelinePhase.VALIDATION,
            PipelinePhase.PACKAGING,
        ],
        active_dnr_id=dnr_id,
        project_slug=slug,
        artifact_paths={"packaging": str(dep_path)},
        tokens_used=12345,
        pending_human_prompt="Reply /approve, /revise <instruction>, or /discard.",
    )
    cp.save_atomic(run_dir / "checkpoint.json")
    return run_dir, ws_dir


def _write_sample_dnr_history(path: Path, dnr_id: str = "2026-12-12-001") -> None:
    payload = [
        {
            "id": dnr_id,
            "timestamp": "2026-12-12T12:00:00Z",
            "topic": "Cortes de luz por sistemas frontales",
            "evaluation_status": "accepted",
            "publication_status": "unpublished",
            "selected_at": None,
            "published_at": None,
            "archived_at": None,
            "product_url": None,
            "publication_notes": None,
        }
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# =============================================================================
# 1. Telegram Command Parser & HTML Cards
# =============================================================================


def test_telegram_command_parser_all_commands_and_validation() -> None:
    c_status = parse_telegram_command("/status", update_id=1, chat_id="777")
    assert c_status is not None and c_status.command == TelegramCommandType.STATUS
    assert c_status.run_id is None

    c_approve = parse_telegram_command("/APPROVE@dnr_forge_bot run_20261216_010000_abc", update_id=2, chat_id="777")
    assert c_approve is not None
    assert c_approve.command == TelegramCommandType.APPROVE
    assert c_approve.run_id == "run_20261216_010000_abc"

    c_key = parse_telegram_command('/key cm_api_key="super-secret-value"', update_id=3, chat_id="777")
    assert c_key is not None
    assert c_key.command == TelegramCommandType.KEY
    assert c_key.key_name == "CM_API_KEY"
    assert c_key.key_value == "super-secret-value"
    assert "super-secret-value" not in c_key.safe_repr()
    assert "***REDACTED***" in c_key.safe_repr()

    c_revise = parse_telegram_command(
        "/revise run_20261216_010000_abc destaca las 5 comunas principales",
        update_id=4,
        chat_id="777",
    )
    assert c_revise is not None
    assert c_revise.command == TelegramCommandType.REVISE
    assert c_revise.run_id == "run_20261216_010000_abc"
    assert c_revise.instruction == "destaca las 5 comunas principales"

    c_revise_plain = parse_telegram_command("/revise mejora el contraste del gráfico", update_id=5, chat_id="777")
    assert c_revise_plain is not None and c_revise_plain.run_id is None
    assert c_revise_plain.instruction == "mejora el contraste del gráfico"

    assert parse_telegram_command("hola, comentario cualquiera", update_id=6, chat_id="777") is None
    assert parse_telegram_command("/unknowncmd", update_id=7, chat_id="777") is None

    with pytest.raises(ValueError, match="Formato inválido"):
        parse_telegram_command("/key MISSING_EQUALS", update_id=8, chat_id="777")

    with pytest.raises(ValueError, match="Nombre de variable inválido"):
        parse_telegram_command("/key 123-BAD=val", update_id=9, chat_id="777")

    with pytest.raises(ValueError, match="Uso:"):
        parse_telegram_command("/revise   ", update_id=10, chat_id="777")


def test_telegram_html_cards_escape_special_chars(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    run_dir, _ = _seed_waiting_approval_run(settings)
    cp = RunCheckpoint.load(run_dir / "checkpoint.json")
    spec = _sample_problem_spec()
    dep = _sample_deployment_card()
    manifest = DataManifestArtifact(
        dnr_id=spec.dnr_id,
        project_slug=spec.project_slug,
        status=DataManifestStatus.WAITING_HUMAN_INPUT,
        human_input_request=HumanInputRequest(
            credential_env_var="SEC_API_KEY",
            provider_name="SEC <Chile> & Datos",
            reason="HTTP 401",
            instructions="Crea token en portal & responde /key SEC_API_KEY=VALOR",
        ),
    )

    waiting_html = format_waiting_input_card(cp, spec, manifest)
    assert "SEC &lt;Chile&gt; &amp; Datos" in waiting_html
    assert "/key SEC_API_KEY=TU_VALOR" in waiting_html

    approval_html = format_approval_card(cp, spec, None, None, dep)
    assert "/approve" in approval_html
    assert dep.preview_app_url and dep.preview_app_url in approval_html

    published_html = format_published_card(cp, dep, "local (dnr_cli) + GitHub@abc1234")
    assert "Proyecto Publicado Oficialmente" in published_html
    assert "local (dnr_cli) + GitHub@abc1234" in published_html

    status_html = format_status_card(cp, dep)
    assert cp.run_id in status_html


# =============================================================================
# 2. TelegramGateway: Strict Chat-ID Security, Offset Persistence & Splitting
# =============================================================================


@respx.mock
def test_telegram_gateway_chat_id_allowlist_and_offset_persistence(tmp_path: Path) -> None:
    token = "999999:SECRET_TOKEN"
    offset_file = tmp_path / "state" / "telegram_offset.json"

    respx.post(f"https://api.telegram.org/bot{token}/getUpdates").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "ok": True,
                    "result": [
                        {
                            "update_id": 100,
                            "message": {
                                "chat": {"id": 999999999},  # UNAUTHORIZED!
                                "text": "/approve",
                            },
                        },
                        {
                            "update_id": 101,
                            "message": {
                                "chat": {"id": 777000111},  # AUTHORIZED
                                "text": "/status",
                            },
                        },
                        {
                            "update_id": 102,
                            "message": {
                                "chat": {"id": 777000111},  # AUTHORIZED malformed
                                "text": "/key BADFORMAT",
                            },
                        },
                    ],
                },
            ),
            httpx.Response(200, json={"ok": True, "result": []}),
        ]
    )

    send_route = respx.post(f"https://api.telegram.org/bot{token}/sendMessage").mock(
        return_value=httpx.Response(200, json={"ok": True, "result": {"message_id": 42}})
    )

    with httpx.Client() as client:
        gw = TelegramGateway(
            bot_token=token,
            allowed_chat_id="777000111",
            offset_path=offset_file,
            client=client,
        )
        cmds, errs = gw.poll_commands(timeout=0)
        assert len(cmds) == 1
        assert cmds[0].command == TelegramCommandType.STATUS
        assert cmds[0].update_id == 101
        assert len(errs) == 1
        assert offset_file.exists()
        assert json.loads(offset_file.read_text(encoding="utf-8"))["last_update_id"] == 102

        # Second poll must request offset=103
        cmds2, errs2 = gw.poll_commands(timeout=0)
        assert cmds2 == [] and errs2 == []
        second_req_body = json.loads(respx.calls[1].request.content.decode("utf-8"))
        assert second_req_body["offset"] == 103

        # Message splitting (> 4000 chars)
        long_msg = ("Línea de prueba\n" * 400).strip()
        msg_ids = gw.send_message(long_msg)
        assert len(msg_ids) >= 2
        assert send_route.call_count == len(msg_ids)


# =============================================================================
# 3. DNRBridge.mark_published (Local CLI, Local JSON & GitHub Contents API)
# =============================================================================


def test_dnr_bridge_mark_published_local_json_and_idempotency(tmp_path: Path) -> None:
    history_path = tmp_path / "history.json"
    _write_sample_dnr_history(history_path, dnr_id="2026-12-12-001")

    settings = _make_settings(tmp_path, github_pat=None)
    bridge = DNRBridge(settings)

    res = bridge.mark_published(
        dnr_id="2026-12-12-001",
        product_url="https://cortes-luz.vercel.app",
        notes="Lanzado vía dnr-ds-forge",
        history_path_override=history_path,
        sync_github=False,
    )
    assert res.local_updated is True
    assert res.already_published is False

    updated = json.loads(history_path.read_text(encoding="utf-8"))[0]
    assert updated["publication_status"] == "published"
    assert updated["product_url"] == "https://cortes-luz.vercel.app"
    assert updated["publication_notes"] == "Lanzado vía dnr-ds-forge"
    assert updated["published_at"] is not None
    assert updated["selected_at"] is not None
    assert updated["archived_at"] is None

    # Idempotent second call
    res2 = bridge.mark_published(
        dnr_id="2026-12-12-001",
        product_url="https://cortes-luz.vercel.app",
        notes="Lanzado vía dnr-ds-forge",
        history_path_override=history_path,
        sync_github=False,
    )
    assert res2.local_updated is False
    assert res2.already_published is True


def test_dnr_bridge_mark_published_local_cli(tmp_path: Path) -> None:
    dnr_repo = tmp_path / "DNR"
    dnr_repo.mkdir()
    capture_file = dnr_repo / "captured_args.json"
    (dnr_repo / "main.py").write_text(
        "import json, sys\n"
        f"open({str(capture_file)!r}, 'w').write(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )

    settings = _make_settings(tmp_path, dnr_local_repo_path=dnr_repo, github_pat=None)
    bridge = DNRBridge(settings)
    res = bridge.mark_published(
        dnr_id="2026-12-12-001",
        product_url="https://cortes-luz.vercel.app",
        notes="Nota de lanzamiento",
        sync_github=False,
    )
    assert res.local_updated is True
    assert res.local_method == "dnr_cli"
    argv = json.loads(capture_file.read_text(encoding="utf-8"))
    assert argv == [
        "--mark-published",
        "2026-12-12-001",
        "--product-url",
        "https://cortes-luz.vercel.app",
        "--publication-notes",
        "Nota de lanzamiento",
    ]


@respx.mock
def test_dnr_bridge_mark_published_github_api(tmp_path: Path) -> None:
    raw_history = [
        {
            "id": "2026-12-12-001",
            "timestamp": "2026-12-12T12:00:00Z",
            "topic": "Cortes de luz",
            "evaluation_status": "accepted",
            "publication_status": "unpublished",
        }
    ]
    encoded = base64.b64encode(json.dumps(raw_history).encode("utf-8")).decode("ascii")
    api_url = "https://api.github.com/repos/surzua/DNR/contents/data/history.json"

    respx.get(api_url).mock(
        return_value=httpx.Response(
            200,
            json={"sha": "blobsha111", "encoding": "base64", "content": encoded},
        )
    )
    put_route = respx.put(api_url).mock(
        return_value=httpx.Response(
            200,
            json={"commit": {"sha": "commitsha999888777"}},
        )
    )

    settings = _make_settings(tmp_path, dnr_local_repo_path=None, dnr_local_history_path=None)
    with httpx.Client() as client:
        bridge = DNRBridge(settings, http_client=client)
        res = bridge.mark_published(
            dnr_id="2026-12-12-001",
            product_url="https://cortes-luz.vercel.app",
            notes="Publicado desde CI",
            sync_github=True,
        )

    assert res.github_updated is True
    assert res.github_commit_sha == "commitsha999888777"
    assert put_route.call_count == 1
    sent_body = json.loads(put_route.calls[0].request.content.decode("utf-8"))
    assert sent_body["sha"] == "blobsha111"
    pushed_history = json.loads(base64.b64decode(sent_body["content"]).decode("utf-8"))
    assert pushed_history[0]["publication_status"] == "published"
    assert pushed_history[0]["product_url"] == "https://cortes-luz.vercel.app"

    # Missing ID raises DNRBridgeError
    with httpx.Client() as client:
        bridge = DNRBridge(settings, http_client=client)
        with pytest.raises(DNRBridgeError, match="not found"):
            bridge.mark_published(
                dnr_id="9999-01-01-999",
                product_url="https://cortes-luz.vercel.app",
                sync_github=True,
            )


# =============================================================================
# 4. ForgeEngine: approve_run, discard_run, revise_run, inject_key_and_resume & poll_telegram_once
# =============================================================================


def test_approve_run_vercel_promotes_public_updates_docs_and_closes_dnr(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    run_dir, ws_dir = _seed_waiting_approval_run(settings, platform="vercel")
    history_path = tmp_path / "dnr_history.json"
    _write_sample_dnr_history(history_path, dnr_id="2026-12-12-001")

    mock_gh = MagicMock(spec=GitHubRepoManager)
    mock_gh.set_repo_public.return_value = GitHubRepoInfo(
        owner="surzua",
        name="cortes-luz-test",
        full_name="surzua/cortes-luz-test",
        html_url="https://github.com/surzua/cortes-luz-test",
        clone_url="https://github.com/surzua/cortes-luz-test.git",
        private=False,
        homepage="https://cortes-luz-test.vercel.app",
    )
    mock_gh.push_workspace.return_value = "deadbeef1234"

    mock_vc = MagicMock(spec=VercelDeployer)
    mock_vc.promote_to_production.return_value = VercelDeploymentInfo(
        deployment_id="dpl_prod_1",
        project_name="cortes-luz-test",
        url="https://cortes-luz-test.vercel.app",
        ready_state="READY",
        target="production",
    )

    mock_tg = MagicMock(spec=TelegramGateway)
    mock_tg.send_message.return_value = [101]

    engine = ForgeEngine(
        settings,
        github_manager=mock_gh,
        vercel_deployer=mock_vc,
        telegram_gateway=mock_tg,
        notify_telegram=True,
    )

    res, dnr_sync = engine.approve_run(run_dir=run_dir, history_path_override=history_path)

    assert res.checkpoint.status == RunStatus.COMPLETED
    assert PipelinePhase.PUBLISHED in res.checkpoint.completed_phases
    assert res.checkpoint.pending_human_prompt is None
    assert res.deployment_card is not None
    assert res.deployment_card.public_github_url == "https://github.com/surzua/cortes-luz-test"
    assert res.deployment_card.public_app_url == "https://cortes-luz-test.vercel.app"
    # Preview URL replaced with production URL in drafts & LAUNCH_KIT.md
    assert "https://cortes-luz-test.vercel.app" in res.deployment_card.linkedin_draft
    assert "https://cortes-luz-test.vercel.app" in (ws_dir / "docs" / "LAUNCH_KIT.md").read_text(encoding="utf-8")
    mock_gh.set_repo_public.assert_called_once()
    mock_gh.push_workspace.assert_called_once()
    mock_vc.promote_to_production.assert_called_once()
    mock_tg.send_message.assert_called_once()

    assert dnr_sync is not None and dnr_sync.local_updated is True
    dnr_entry = json.loads(history_path.read_text(encoding="utf-8"))[0]
    assert dnr_entry["publication_status"] == "published"
    assert dnr_entry["product_url"] == "https://cortes-luz-test.vercel.app"

    # Idempotency check: second approve_run does not re-trigger GitHub/Vercel
    res_again, dnr_again = engine.approve_run(run_dir=run_dir, history_path_override=history_path)
    assert res_again.checkpoint.status == RunStatus.COMPLETED
    assert dnr_again is None
    assert mock_gh.set_repo_public.call_count == 1
    assert mock_vc.promote_to_production.call_count == 1


def test_approve_run_hf_spaces_promotes_space_public(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    run_dir, _ = _seed_waiting_approval_run(settings, slug="inflacion-chile", platform="hf_spaces")
    history_path = tmp_path / "dnr_history.json"
    _write_sample_dnr_history(history_path, dnr_id="2026-12-12-001")

    mock_gh = MagicMock(spec=GitHubRepoManager)
    mock_gh.set_repo_public.return_value = GitHubRepoInfo(
        owner="surzua",
        name="inflacion-chile",
        full_name="surzua/inflacion-chile",
        html_url="https://github.com/surzua/inflacion-chile",
        clone_url="https://github.com/surzua/inflacion-chile.git",
        private=False,
    )
    mock_hf = MagicMock(spec=HFSpacesDeployer)
    mock_hf.set_space_public.return_value = HFSpaceInfo(
        owner="surzua",
        slug="inflacion-chile",
        repo_id="surzua/inflacion-chile",
        space_url="https://huggingface.co/spaces/surzua/inflacion-chile",
        direct_app_url="https://surzua-inflacion-chile.hf.space",
        private=False,
    )

    engine = ForgeEngine(settings, github_manager=mock_gh, hf_deployer=mock_hf)
    res, dnr_sync = engine.approve_run(run_dir=run_dir, history_path_override=history_path)

    assert res.checkpoint.status == RunStatus.COMPLETED
    assert res.deployment_card is not None
    assert res.deployment_card.public_app_url == "https://huggingface.co/spaces/surzua/inflacion-chile"
    mock_hf.set_space_public.assert_called_once_with("inflacion-chile")
    mock_gh.set_repo_public.assert_called_once()
    assert dnr_sync is not None and dnr_sync.local_updated is True


def test_discard_run_keeps_private_and_updates_checkpoint(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    run_dir, _ = _seed_waiting_approval_run(settings)
    mock_gh = MagicMock(spec=GitHubRepoManager)
    engine = ForgeEngine(settings, github_manager=mock_gh)

    cp = engine.discard_run(run_dir=run_dir, delete_private_repo=False)
    assert cp.status == RunStatus.DISCARDED
    assert cp.pending_human_prompt is None
    mock_gh.delete_repo.assert_not_called()
    mock_gh.set_repo_public.assert_not_called()

    reloaded = RunCheckpoint.load(run_dir / "checkpoint.json")
    assert reloaded.status == RunStatus.DISCARDED


@respx.mock
def test_poll_telegram_once_dispatches_status_and_approve(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    run_dir, _ = _seed_waiting_approval_run(settings)
    history_path = tmp_path / "dnr_history.json"
    _write_sample_dnr_history(history_path, dnr_id="2026-12-12-001")

    token = settings.telegram_bot_token
    assert token is not None
    respx.post(f"https://api.telegram.org/bot{token}/getUpdates").mock(
        return_value=httpx.Response(
            200,
            json={
                "ok": True,
                "result": [
                    {
                        "update_id": 500,
                        "message": {"chat": {"id": 111}, "text": "/discard"},  # unauthorized!
                    },
                    {
                        "update_id": 501,
                        "message": {"chat": {"id": 777000111}, "text": "/status"},
                    },
                    {
                        "update_id": 502,
                        "message": {"chat": {"id": 777000111}, "text": "/approve"},
                    },
                ],
            },
        )
    )
    sent_texts: list[str] = []

    def _capture_send(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_texts.append(body["text"])
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(sent_texts)}})

    respx.post(f"https://api.telegram.org/bot{token}/sendMessage").mock(side_effect=_capture_send)

    mock_gh = MagicMock(spec=GitHubRepoManager)
    mock_gh.set_repo_public.return_value = GitHubRepoInfo(
        owner="surzua",
        name="cortes-luz-test",
        full_name="surzua/cortes-luz-test",
        html_url="https://github.com/surzua/cortes-luz-test",
        clone_url="https://github.com/surzua/cortes-luz-test.git",
        private=False,
    )
    mock_vc = MagicMock(spec=VercelDeployer)
    mock_vc.promote_to_production.return_value = VercelDeploymentInfo(
        deployment_id="dpl_2",
        project_name="cortes-luz-test",
        url="https://cortes-luz-test.vercel.app",
        ready_state="READY",
        target="production",
    )

    with httpx.Client() as client:
        gw = TelegramGateway(
            bot_token=token,
            allowed_chat_id="777000111",
            offset_path=settings.state_dir / "telegram_offset.json",
            client=client,
        )
        engine = ForgeEngine(
            settings,
            github_manager=mock_gh,
            vercel_deployer=mock_vc,
            telegram_gateway=gw,
            notify_telegram=True,
        )
        outcomes = engine.poll_telegram_once(timeout=0, history_path_override=history_path)

    assert len(outcomes) == 2
    assert outcomes[0][0].command == TelegramCommandType.STATUS
    assert outcomes[1][0].command == TelegramCommandType.APPROVE
    assert len(sent_texts) == 2
    assert "Estado de Corrida" in sent_texts[0]
    assert "Proyecto Publicado Oficialmente" in sent_texts[1]
    # Unauthorized /discard was ignored so run completed cleanly
    assert RunCheckpoint.load(run_dir / "checkpoint.json").status == RunStatus.COMPLETED


def test_inject_key_and_resume_persists_secret_and_resumes_data_scout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TEST_CUSTOM_DATA_KEY", raising=False)
    settings = _make_settings(tmp_path)
    run_id = "run_20261216_020000_key001"
    run_dir = settings.runs_dir / run_id
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    spec = _sample_problem_spec(slug="energia-api-test", dnr_id="2026-12-12-001")
    (artifacts_dir / "01_problem_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    history_path = tmp_path / "dnr_history.json"
    _write_sample_dnr_history(history_path, dnr_id="2026-12-12-001")

    cp = RunCheckpoint(
        run_id=run_id,
        dry_run=True,
        status=RunStatus.WAITING_HUMAN_INPUT,
        current_phase=PipelinePhase.DATA_SCOUT,
        completed_phases=[PipelinePhase.INTAKE, PipelinePhase.TRIAGE, PipelinePhase.FRAMING],
        active_dnr_id="2026-12-12-001",
        project_slug="energia-api-test",
        pending_human_prompt="Provide TEST_CUSTOM_DATA_KEY",
    )
    cp.save_atomic(run_dir / "checkpoint.json")

    ready_manifest = DataManifestArtifact(
        dnr_id="2026-12-12-001",
        project_slug="energia-api-test",
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path="data/raw/api.csv",
                source_name="Official API",
                source_url="https://api.example.cl/data.csv",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                sha256="b" * 64,
                size_bytes=512,
                row_count=50,
                column_names=["region", "valor"],
            )
        ],
    )
    manifest_out = artifacts_dir / "02_data_manifest.json"
    manifest_out.write_text(ready_manifest.model_dump_json(indent=2), encoding="utf-8")

    engine = ForgeEngine(settings)
    with patch(
        "dnr_ds_forge.orchestrator.engine.OpenDataScoutAgent.run",
        return_value=(ready_manifest, manifest_out),
    ) as mock_scout:
        res = engine.inject_key_and_resume(
            run_dir=run_dir,
            key_name="TEST_CUSTOM_DATA_KEY",
            key_value="s3cr3t-token-xyz",
            stop_after=PipelinePhase.DATA_SCOUT,
            dry_run=True,
            history_path_override=history_path,
        )

    mock_scout.assert_called_once()
    assert os.environ.get("TEST_CUSTOM_DATA_KEY") == "s3cr3t-token-xyz"
    env_file = tmp_path / ".env"
    assert env_file.is_file()
    assert 'TEST_CUSTOM_DATA_KEY="s3cr3t-token-xyz"' in env_file.read_text(encoding="utf-8")
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert PipelinePhase.DATA_SCOUT in res.checkpoint.completed_phases
    assert res.checkpoint.status == RunStatus.STOPPED_EARLY


def test_revise_run_forwards_instruction_to_packaging(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    run_dir, _ = _seed_waiting_approval_run(settings)
    updated_card = _sample_deployment_card()
    updated_card.preview_app_url = "https://cortes-luz-test-rev2.vercel.app"

    engine = ForgeEngine(settings)

    def _fake_packaging(**kwargs: Any) -> DeploymentCardArtifact:
        assert kwargs["revision_instruction"] == "destaca las 5 regiones principales"
        cp = kwargs["checkpoint"]
        cp.status = RunStatus.WAITING_HUMAN_APPROVAL
        cp.save_atomic(kwargs["checkpoint_path"])
        return updated_card

    with patch.object(engine, "_run_packaging", side_effect=_fake_packaging) as mock_pkg:
        res = engine.revise_run(
            run_dir=run_dir,
            instruction="destaca las 5 regiones principales",
            dry_run=False,
        )

    mock_pkg.assert_called_once()
    assert res.deployment_card is not None
    assert res.deployment_card.preview_app_url == "https://cortes-luz-test-rev2.vercel.app"


# =============================================================================
# 5. Deployment Artifacts Integrity (CI, Weekly Workflow, LaunchAgents, Worker)
# =============================================================================


def test_deploy_artifacts_and_workflows_exist_and_parse_cleanly() -> None:
    ci_path = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
    weekly_path = PROJECT_ROOT / ".github" / "workflows" / "weekly_ds_forge.yml"
    plist_weekly = PROJECT_ROOT / "deploy" / "macos" / "com.surzua.dnr-ds-forge.plist"
    plist_tg = PROJECT_ROOT / "deploy" / "macos" / "com.surzua.dnr-ds-forge-telegram.plist"
    cf_worker = PROJECT_ROOT / "deploy" / "cloudflare" / "telegram_resume_worker.js"

    for p in (ci_path, weekly_path, plist_weekly, plist_tg, cf_worker):
        assert p.is_file(), f"Missing Layer 5 deploy file: {p}"

    ci_yaml = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert "jobs" in ci_yaml and "lint-and-test" in ci_yaml["jobs"]

    weekly_yaml = yaml.safe_load(weekly_path.read_text(encoding="utf-8"))
    # PyYAML parses `on:` key as True in YAML 1.1
    triggers = weekly_yaml.get("on") or weekly_yaml.get(True)
    assert "workflow_dispatch" in triggers
    assert "action" in triggers["workflow_dispatch"]["inputs"]

    weekly_plist_data = plistlib.loads(plist_weekly.read_bytes())
    assert weekly_plist_data["Label"] == "com.surzua.dnr-ds-forge"
    assert weekly_plist_data["StartCalendarInterval"] == {"Weekday": 1, "Hour": 1, "Minute": 0}
    assert weekly_plist_data["EnvironmentVariables"]["TZ"] == "America/Santiago"

    tg_plist_data = plistlib.loads(plist_tg.read_bytes())
    assert tg_plist_data["Label"] == "com.surzua.dnr-ds-forge.telegram"
    assert tg_plist_data["StartInterval"] == 120

    worker_js = cf_worker.read_text(encoding="utf-8")
    assert "TELEGRAM_CHAT_ID" in worker_js
    assert "weekly_ds_forge.yml" in worker_js
