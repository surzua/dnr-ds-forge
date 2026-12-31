"""Tests for Agent 5.5 (PeerReviewRefinementAgent), multi-round orchestration, /iterate, and zero-jargon UX gate."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from dnr_ds_forge.agents.peer_reviewer import (
    PeerReviewProposal,
    cleanup_workspace_snapshot,
    compute_residual_diagnostics,
    evaluate_peer_review_outcome,
    render_experiments_markdown,
    restore_workspace_snapshot,
    snapshot_workspace,
)
from dnr_ds_forge.agents.ux_reviewer import (
    _serve_local_app,
    audit_url_with_browser,
    extract_internal_jargon_leaks,
)
from dnr_ds_forge.config import load_settings
from dnr_ds_forge.contracts.pipeline_contracts import (
    BaselineDefinition,
    DataManifestArtifact,
    DataManifestStatus,
    DeploymentCardArtifact,
    DSTaskFamily,
    EDAReportArtifact,
    HypothesisItem,
    ModelComparisonRow,
    ModelingResultArtifact,
    PeerReviewHypothesis,
    PeerReviewReportArtifact,
    PeerReviewRoundRecord,
    ProblemSpecArtifact,
    ReviewerDecision,
    ValidationCardArtifact,
    VerifiedDataFile,
)
from dnr_ds_forge.contracts.run_state import RunCheckpoint, RunStatus
from dnr_ds_forge.hitl.telegram_gateway import (
    TelegramCommandType,
    format_approval_card,
    format_help_message,
    parse_telegram_command,
)
from dnr_ds_forge.orchestrator.engine import ForgeEngine


def _sample_spec(slug: str = "macro-inflation-demo") -> ProblemSpecArtifact:
    return ProblemSpecArtifact(
        dnr_id="dnr-001",
        project_slug=slug,
        title="Forecasting de Inflación Mensual en Chile",
        executive_question="¿Qué tan bien pueden variables macroeconómicas anticipar el IPC mensual?",
        ds_task_family=DSTaskFamily.TIME_SERIES_FORECASTING,
        target_audience="Analistas y ciudadanía",
        community_value_proposition="Benchmark abierto y reproducible sobre inflación mensual.",
        hypotheses=[
            HypothesisItem(
                id="H1",
                statement="Variables estacionarias rezagadas reducen el error MAE.",
                testable_signal="MAE out-of-sample",
                expected_direction="menor MAE",
            ),
            HypothesisItem(
                id="H2",
                statement="Modelos regularizados superan a la persistencia ingenua.",
                testable_signal="RMSE out-of-sample",
                expected_direction="menor RMSE",
            ),
        ],
        primary_ds_metric="MAE",
        secondary_ds_metrics=["RMSE", "R2"],
        baseline_definition=BaselineDefinition(
            name="NullMeanBenchmark",
            description="Media histórica expansiva en train.",
            why_honest_benchmark="Benchmark clásico sin leakage.",
        ),
        business_or_citizen_metric="Error absoluto medio en puntos porcentuales",
        recommended_split_strategy="temporal",
        data_requirements=["IPC mensual oficial y variables macroeconómicas"],
        explicit_non_goals=[
            "No constituye asesoría financiera personal.",
            "No reemplaza las proyecciones oficiales del IPoM.",
        ],
        preferred_deployment_platform="vercel",
        deployment_rationale="App estática precomputada de rápida carga.",
    )


def _sample_modeling(
    *,
    best_model: str = "Ridge_L2",
    best_val: float = 0.39,
    baseline_val: float = 0.31,
    beats: bool = False,
) -> ModelingResultArtifact:
    return ModelingResultArtifact(
        project_slug="macro-inflation-demo",
        split_strategy="temporal",
        baseline_metric_value=baseline_val,
        best_model_name=best_model,
        best_model_metric_value=best_val,
        beats_baseline=beats,
        comparisons=[
            ModelComparisonRow(
                model_name="NullMeanBenchmark",
                is_baseline=True,
                primary_metric_name="MAE",
                primary_metric_value=baseline_val,
                secondary_metrics={"RMSE": baseline_val + 0.1, "R2": -0.05},
            ),
            ModelComparisonRow(
                model_name=best_model,
                is_baseline=False,
                primary_metric_name="MAE",
                primary_metric_value=best_val,
                secondary_metrics={"RMSE": best_val + 0.1, "R2": 0.05 if beats else -0.50},
            ),
        ],
        top_features_or_shap=[{"feature": "dolar", "importance": 0.01, "method": "permutation"}],
        exported_artifacts=["models/best_model.joblib"],
        reproducibility_verified=True,
    )


def test_peer_review_config_loaded_with_expected_defaults() -> None:
    settings = load_settings()
    pr = settings.forge.peer_review
    assert pr.enabled is True
    assert pr.min_rounds == 1
    assert pr.max_rounds == 3
    assert pr.stop_when_baseline_beaten is True
    assert pr.allow_new_data_fetch is True
    assert pr.require_ux_audit_each_round is True
    assert pr.forbid_internal_jargon_in_ui is True


def test_extract_internal_jargon_leaks_catches_process_terms_and_allows_clean_copy() -> None:
    dirty = [
        "Forecasting de Inflación en Chile (v2)",
        "Enfoque: Series Temporales · Peer Review v2",
        "Random Forest (v2 Macro-ARX)",
        "Iteración v2 mejora v1 gracias al Agente 5.5 de dnr-ds-forge",
        "Ronda 2 completada",
    ]
    leaks = extract_internal_jargon_leaks(dirty)
    lowered = {x.lower() for x in leaks}
    assert "v2" in lowered
    assert "v1" in lowered
    assert "peer review" in lowered
    assert any("agente 5.5" in x for x in lowered)
    assert any("ronda 2" in x for x in lowered)

    clean = [
        "Forecasting de Inflación Mensual en Chile: Modelos Temporales Macro-ARX",
        "Random Forest (Macro-ARX) · R² = +0,044 (-4,3% MAE)",
        "Baseline: Estacional (t-12) y Regresión Ridge (L2)",
        "Observaciones verificadas con SHA-256 (2012-2025)",
    ]
    assert extract_internal_jargon_leaks(clean) == []


def test_browser_ux_audit_blocks_internal_jargon_in_public_dashboard(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir(parents=True)

    dirty_html = """<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><link rel="icon" href="data:,"><title>Dashboard Inflación (v2)</title></head>
    <body>
      <h1>Pronóstico IPC (Peer Review v2)</h1>
      <p id="headline-finding">La iteración v2 del Agente 5.5 mejoró el error.</p>
      <table id="comparisons-table"><tbody><tr><td>Random Forest (v2)</td></tr></tbody></table>
      <table id="records-table"><tbody><tr><td>2025-01</td></tr></tbody></table>
      <div id="features-chart" style="height:40px;">Traspaso cambiario</div>
    </body></html>"""
    (app_dir / "index.html").write_text(dirty_html, encoding="utf-8")

    with _serve_local_app(tmp_path, "vercel") as url:
        audit_dirty = audit_url_with_browser(url, wait_after_load_ms=200)
    assert not audit_dirty.deterministic_passed
    assert any(
        f.code == "INTERNAL_PROCESS_JARGON" and f.severity == "critical"
        for f in audit_dirty.findings
    )

    clean_html = """<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><link rel="icon" href="data:,"><title>Forecasting de Inflación en Chile</title></head>
    <body>
      <h1>Forecasting de Inflación Mensual en Chile</h1>
      <p id="headline-finding">Random Forest (Macro-ARX) reduce el MAE en 4,3% frente a la media histórica.</p>
      <table id="comparisons-table"><tbody><tr><td>Random Forest (Macro-ARX)</td></tr></tbody></table>
      <table id="records-table"><tbody><tr><td>2025-01</td></tr></tbody></table>
      <div id="features-chart" style="height:40px;">Traspaso cambiario</div>
    </body></html>"""
    (app_dir / "index.html").write_text(clean_html, encoding="utf-8")

    with _serve_local_app(tmp_path, "vercel") as url:
        audit_clean = audit_url_with_browser(url, wait_after_load_ms=200)
    assert audit_clean.deterministic_passed
    assert not any(f.code == "INTERNAL_PROCESS_JARGON" for f in audit_clean.findings)


def test_compute_residual_diagnostics_detects_autocorr_and_non_stationary_features(
    tmp_path: Path,
) -> None:
    proc = tmp_path / "data" / "processed"
    models = tmp_path / "models"
    proc.mkdir(parents=True)
    models.mkdir(parents=True)
    (models / "modeling_metrics.json").write_text(
        json.dumps({"target_column": "ipc"}), encoding="utf-8"
    )

    # Clean dataset with monotonic trend in `dolar` (non-stationary) and stationary `noise`
    with (proc / "dataset_clean.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "ipc", "dolar", "stationary_signal"])
        for i in range(40):
            w.writerow([f"2022-{(i % 12) + 1:02d}-01", 0.3 + (i % 3) * 0.1, 500.0 + i * 12.0, (-1) ** i])

    # Autocorrelated residuals + 1 strong outlier in 2022
    with (proc / "predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "y_true", "y_pred"])
        err = 0.0
        for i in range(30):
            year = "2022" if i < 15 else "2024"
            err = 0.85 * err + (0.2 if i < 15 else -0.05)
            y_true = 0.5 + err + (6.0 if i == 5 else 0.0)
            w.writerow([f"{year}-{(i % 12) + 1:02d}-01", round(y_true, 4), 0.5])

    diag = compute_residual_diagnostics(tmp_path, modeling_result=_sample_modeling())
    assert diag.n_oof == 30
    assert diag.residual_lag1_autocorr is not None
    assert diag.outlier_share_3iqr > 0.0
    assert diag.worst_slice_summary is not None and "2022" in diag.worst_slice_summary
    assert "dolar" in diag.non_stationary_features
    assert "stationary_signal" not in diag.non_stationary_features


def test_evaluate_peer_review_outcome_enforces_leakage_ux_and_promotion_rules() -> None:
    v1_bad = _sample_modeling(best_model="Ridge", best_val=0.39, baseline_val=0.31, beats=False)
    v2_good = _sample_modeling(best_model="RandomForest", best_val=0.295, baseline_val=0.31, beats=True)

    # Leakage failure -> REVERTED
    out, _ = evaluate_peer_review_outcome(
        before=v1_bad, after=v2_good, leakage_audit_passed=False, ux_audit_passed=True, added_data_files=[]
    )
    assert out == "REVERTED"

    # UX failure -> REVERTED (mandatory UX check on every iteration)
    out, _ = evaluate_peer_review_outcome(
        before=v1_bad, after=v2_good, leakage_audit_passed=True, ux_audit_passed=False, added_data_files=[]
    )
    assert out == "REVERTED"

    # Beats baseline flip -> IMPROVED_AND_KEPT
    out, _ = evaluate_peer_review_outcome(
        before=v1_bad, after=v2_good, leakage_audit_passed=True, ux_audit_passed=True, added_data_files=[]
    )
    assert out == "IMPROVED_AND_KEPT"

    # No improvement and no new data -> HONEST_NULL_DOCUMENTED
    v2_flat = _sample_modeling(best_model="ElasticNet", best_val=0.392, baseline_val=0.31, beats=False)
    out, _ = evaluate_peer_review_outcome(
        before=v1_bad, after=v2_flat, leakage_audit_passed=True, ux_audit_passed=True, added_data_files=[]
    )
    assert out == "HONEST_NULL_DOCUMENTED"

    # Enriched with verified open data while preserving metric -> IMPROVED_AND_KEPT
    out, _ = evaluate_peer_review_outcome(
        before=v2_good,
        after=_sample_modeling(best_model="RandomForest", best_val=0.296, baseline_val=0.31, beats=True),
        leakage_audit_passed=True,
        ux_audit_passed=True,
        added_data_files=["tpm_2010_2025.csv"],
    )
    assert out == "IMPROVED_AND_KEPT"


def test_workspace_snapshot_and_restore_preserves_venv_and_git(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / ".venv" / "bin").mkdir(parents=True)
    (ws / ".git").mkdir(parents=True)
    (ws / "src").mkdir(parents=True)
    (ws / ".venv" / "bin" / "python").write_text("venv_marker", encoding="utf-8")
    (ws / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (ws / "src" / "train.py").write_text("v1_code", encoding="utf-8")

    snap = snapshot_workspace(ws)
    try:
        (ws / "src" / "train.py").write_text("broken_v2_code", encoding="utf-8")
        (ws / "src" / "extra.py").write_text("junk", encoding="utf-8")
        restore_workspace_snapshot(ws, snap)
    finally:
        cleanup_workspace_snapshot(snap)

    assert (ws / "src" / "train.py").read_text(encoding="utf-8") == "v1_code"
    assert not (ws / "src" / "extra.py").exists()
    assert (ws / ".venv" / "bin" / "python").read_text(encoding="utf-8") == "venv_marker"
    assert (ws / ".git" / "HEAD").read_text(encoding="utf-8") == "ref: refs/heads/main\n"


def test_telegram_iterate_command_parsing_and_approval_card() -> None:
    cmd = parse_telegram_command(
        "/iterate agrega TPM e IMACEC y prueba lags estacionales",
        update_id=101,
        chat_id="12345",
    )
    assert cmd is not None
    assert cmd.command == TelegramCommandType.ITERATE
    assert cmd.run_id is None
    assert cmd.instruction == "agrega TPM e IMACEC y prueba lags estacionales"

    cmd_with_run = parse_telegram_command(
        "/iterate run_20261231_120000_abc123 prueba Random Forest con lags",
        update_id=102,
        chat_id="12345",
    )
    assert cmd_with_run is not None
    assert cmd_with_run.command == TelegramCommandType.ITERATE
    assert cmd_with_run.run_id == "run_20261231_120000_abc123"
    assert cmd_with_run.instruction == "prueba Random Forest con lags"

    with pytest.raises(ValueError, match="/iterate"):
        parse_telegram_command("/iterate", update_id=103, chat_id="12345")

    assert "/iterate" in format_help_message()

    cp = RunCheckpoint(run_id="run_test_1", status=RunStatus.WAITING_HUMAN_APPROVAL)
    dep = DeploymentCardArtifact(
        project_slug="macro-inflation-demo",
        dnr_id="dnr-001",
        target_platform="vercel",
        private_github_url="https://github.com/surzua/macro-inflation-demo",
        preview_app_url="https://prv.vercel.app",
        peer_review_rounds=2,
        peer_review_improved=True,
        launch_kit_path="docs/LAUNCH_KIT.md",
    )
    card_html = format_approval_card(cp, _sample_spec(), _sample_modeling(beats=True), None, dep)
    assert "Peer Review DS (Agente 5.5)" in card_html
    assert "2 ronda(s)" in card_html
    assert "/iterate" in card_html


def test_peer_review_multi_round_adaptive_escalation_up_to_3_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify: min_rounds=1 runs always; escalates to round 2/3 if baseline not beaten; stops when beaten."""
    settings = load_settings()
    settings.forge.paths.runs_dir = str(tmp_path / "runs")
    settings.forge.paths.workspaces_dir = str(tmp_path / "workspaces")
    settings.forge.peer_review.min_rounds = 1
    settings.forge.peer_review.max_rounds = 3
    settings.forge.peer_review.stop_when_baseline_beaten = True

    ws = tmp_path / "workspaces" / "run_pr" / "macro-inflation-demo"
    (ws / "data" / "processed").mkdir(parents=True)
    (ws / "models").mkdir(parents=True)
    (ws / "docs").mkdir(parents=True)
    run_dir = tmp_path / "runs" / "run_pr"
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True)
    cp_path = run_dir / "checkpoint.json"
    cp = RunCheckpoint(run_id="run_pr", project_slug="macro-inflation-demo", workspace_dir=str(ws), dry_run=True)
    cp.save_atomic(cp_path)

    spec = _sample_spec()
    manifest = DataManifestArtifact(
        dnr_id="dnr-001",
        project_slug=spec.project_slug,
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path="data/raw/ipc.csv",
                source_name="mindicador",
                source_url="https://mindicador.cl/api/ipc",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                sha256="a" * 64,
                size_bytes=1024,
                row_count=120,
                column_names=["date", "ipc"],
            )
        ],
    )
    eda = EDAReportArtifact(
        project_slug=spec.project_slug,
        fetch_script_path="src/data/fetch.py",
        clean_script_path="src/data/clean.py",
        processed_dataset_path="data/processed/dataset_clean.csv",
        data_dictionary_path="docs/DATA_DICTIONARY.md",
        row_count_clean=120,
        column_count=3,
        preliminary_findings=["IPC mensual real verificado."],
        data_schema_tests_passed=True,
    )
    v1_modeling = _sample_modeling(best_model="Ridge", best_val=0.39, baseline_val=0.31, beats=False)
    v1_val = ValidationCardArtifact(
        project_slug=spec.project_slug,
        decision=ReviewerDecision.APPROVE_MODEL,
        leakage_audit_passed=True,
        baseline_comparison_summary="Ridge no supera baseline.",
        citizen_impact_translation="Sin señal usable aún.",
        limitations=["Faltan variables macroeconómicas."],
        model_card_path="docs/MODEL_CARD.md",
    )
    v1_dep = DeploymentCardArtifact(
        project_slug=spec.project_slug,
        dnr_id="dnr-001",
        target_platform="vercel",
        ux_review_passed=True,
        ux_score=8.5,
        launch_kit_path="docs/LAUNCH_KIT.md",
    )

    # Round 1: still does NOT beat baseline (null result) -> triggers Round 2 automatically
    # Round 2: beats baseline (0.29 < 0.31) -> promoted AND stops before Round 3!
    round_call_counter = {"n": 0}

    def fake_propose_round(self: Any, **kwargs: Any) -> PeerReviewProposal:
        r = kwargs["round_number"]
        return PeerReviewProposal(
            hypotheses=[
                PeerReviewHypothesis(
                    id=f"R{r}-H1",
                    axis="feature_engineering" if r == 1 else "model_benchmark",
                    diagnosis=f"Diagnostico ronda {r}",
                    hypothesis=f"Hipotesis falsable ronda {r}",
                    expected_metric_direction="lower MAE",
                )
            ],
            extra_data_plan=None,
            modeling_hints={"candidate_models": ["ridge", "random_forest"]},
            commit_summary=f"round {r} hypothesis",
        )

    def fake_modeler_run(self: Any, **kwargs: Any) -> tuple[ModelingResultArtifact, Path]:
        round_call_counter["n"] += 1
        n = round_call_counter["n"]
        out_path = artifacts_dir / "04_modeling_result.json"
        if n == 1:
            res = _sample_modeling(best_model="ElasticNet", best_val=0.391, baseline_val=0.31, beats=False)
        else:
            res = _sample_modeling(best_model="RandomForest", best_val=0.292, baseline_val=0.31, beats=True)
        out_path.write_text(res.model_dump_json(), encoding="utf-8")
        return res, out_path

    def fake_reviewer_run(self: Any, **kwargs: Any) -> tuple[ValidationCardArtifact, Path]:
        out_path = artifacts_dir / "05_validation_card.json"
        out_path.write_text(v1_val.model_dump_json(), encoding="utf-8")
        return v1_val, out_path

    def fake_publisher_run(self: Any, **kwargs: Any) -> tuple[DeploymentCardArtifact, Path]:
        out_path = artifacts_dir / "06_deployment_card.json"
        out_path.write_text(v1_dep.model_dump_json(), encoding="utf-8")
        return v1_dep, out_path

    monkeypatch.setattr(
        "dnr_ds_forge.agents.peer_reviewer.PeerReviewRefinementAgent.propose_round",
        fake_propose_round,
    )
    monkeypatch.setattr(
        "dnr_ds_forge.agents.feature_modeler.FeatureAndModelingAgent.run",
        fake_modeler_run,
    )
    monkeypatch.setattr(
        "dnr_ds_forge.agents.skeptical_reviewer.SkepticalSeniorReviewerAgent.run",
        fake_reviewer_run,
    )
    monkeypatch.setattr(
        "dnr_ds_forge.agents.craft_publisher.SoftwareCraftAndPublisherAgent.run",
        fake_publisher_run,
    )

    from dnr_ds_forge.agents.base import AgentContext

    engine = ForgeEngine(settings, enable_ux_review=True, enable_ci_guardian=False)
    ctx = AgentContext(
        run_id="run_pr",
        run_dir=run_dir,
        artifacts_dir=artifacts_dir,
        settings=settings,
        router=engine.router,
        checkpoint=cp,
    )

    _, _, final_mod, _, final_dep, report = engine._run_peer_review_rounds(
        ctx=ctx,
        checkpoint=cp,
        checkpoint_path=cp_path,
        problem_spec=spec,
        data_manifest=manifest,
        eda_report=eda,
        modeling_result=v1_modeling,
        validation_card=v1_val,
        deployment_card=v1_dep,
        workspace_dir=ws,
        dry_run=True,
    )

    assert report.total_rounds_executed == 2
    assert report.promoted_rounds == 1
    assert report.rounds[0].outcome == "HONEST_NULL_DOCUMENTED"
    assert report.rounds[1].outcome == "IMPROVED_AND_KEPT"
    assert final_mod.beats_baseline is True
    assert final_mod.best_model_name == "RandomForest"
    assert final_dep.peer_review_rounds == 2
    assert final_dep.peer_review_improved is True
    assert (ws / "docs" / "EXPERIMENTS.md").is_file()
    exp_text = (ws / "docs" / "EXPERIMENTS.md").read_text(encoding="utf-8")
    assert "HONEST_NULL_DOCUMENTED" in exp_text
    assert "IMPROVED_AND_KEPT" in exp_text

    # Also validate render_experiments_markdown directly
    rendered = render_experiments_markdown(
        problem_spec=spec,
        report=PeerReviewReportArtifact(
            project_slug=spec.project_slug,
            rounds=[
                PeerReviewRoundRecord(
                    round_number=1,
                    triggered_by=["mandatory_round_1"],
                    before_metric_name="MAE",
                    before_baseline_value=0.31,
                    before_best_model_name="Ridge",
                    before_best_metric_value=0.39,
                    before_beats_baseline=False,
                    after_best_model_name="RandomForest",
                    after_best_metric_value=0.29,
                    after_beats_baseline=True,
                    leakage_audit_passed=True,
                    ux_audit_passed=True,
                    outcome="IMPROVED_AND_KEPT",
                    decision_rationale="Promoted.",
                )
            ],
            final_beats_baseline=True,
            total_rounds_executed=1,
            promoted_rounds=1,
        ),
    )
    assert "Ronda 1" in rendered
