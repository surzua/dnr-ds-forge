"""Regression tests for frontend UX fixes, Agent 7 checks, Gate 2.5 macro guard, and Agent 5 rigor."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import respx

from dnr_ds_forge.agents.craft_publisher import (
    EditorialCraftOutput,
    _detect_category_column,
    _humanize_model_name,
    _texts_substantially_duplicate,
)
from dnr_ds_forge.agents.data_alignment import evaluate_data_question_alignment
from dnr_ds_forge.agents.skeptical_reviewer import audit_modeling_workspace
from dnr_ds_forge.agents.ux_reviewer import (
    _serve_local_app,
    audit_url_with_browser,
    extract_raw_identifier_leaks,
    load_expected_categories,
    load_expected_negative_feature_count,
)
from dnr_ds_forge.contracts.pipeline_contracts import (
    BaselineDefinition,
    DataAlignmentDecision,
    DataManifestArtifact,
    DataManifestStatus,
    DSTaskFamily,
    EDAReportArtifact,
    HypothesisItem,
    ModelComparisonRow,
    ModelingResultArtifact,
    ProblemSpecArtifact,
    VerifiedDataFile,
)
from dnr_ds_forge.tools.economic_chile import MindicadorChileConnector

ROOT = Path(__file__).resolve().parents[1]
TPL = ROOT / "templates" / "ds_repo_blueprint" / "app_vercel"


def _make_housing_iva_spec() -> ProblemSpecArtifact:
    return ProblemSpecArtifact(
        dnr_id="2026-12-29-003",
        project_slug="exencion-iva-vivienda-chile",
        title="Simulación Nacional del Ahorro por Exención de IVA en Vivienda 2027",
        executive_question=(
            "¿Cuál sería el ahorro estimado en UF y pesos para compradores de vivienda "
            "al activarse la exención del IVA en 2027 según rango de precio y plazo del crédito hipotecario?"
        ),
        target_audience="Compradores de vivienda y analistas de política pública en Chile",
        community_value_proposition="Evaluar el ahorro real en vivienda nueva para compradores en Chile.",
        ds_task_family=DSTaskFamily.EMPIRICAL_SIMULATION_OR_OPTIMIZATION,
        hypotheses=[
            HypothesisItem(
                id="H1",
                statement="La exención del 19% de IVA reduce el dividendo hipotecario mensual.",
                testable_signal="Diferencia en dividendo en UF con y sin IVA 19%",
                expected_direction="negativo",
            ),
            HypothesisItem(
                id="H2",
                statement="El ahorro absoluto aumenta proporcionalmente con el valor de la vivienda en UF.",
                testable_signal="Correlación positiva entre precio de vivienda y ahorro tributario",
                expected_direction="positivo",
            ),
        ],
        primary_ds_metric="RMSE",
        business_or_citizen_metric="Ahorro estimado en UF y pesos chilenos",
        baseline_definition=BaselineDefinition(
            name="NullMeanBenchmark",
            description="Media histórica de la serie macroeconómica.",
            why_honest_benchmark="Referencia trivial sin variables explicativas.",
        ),
        recommended_split_strategy="descriptive_inference",
        data_requirements=["Precios de vivienda nueva por comuna", "UF, TPM e IPC"],
        explicit_non_goals=[
            "No recomendar inversiones inmobiliarias",
            "No reemplazar simulaciones bancarias oficiales",
        ],
        preferred_deployment_platform="vercel",
        deployment_rationale="App estática liviana y reproducible en Vercel.",
    )


def _make_pure_macro_spec() -> ProblemSpecArtifact:
    return ProblemSpecArtifact(
        dnr_id="2026-12-29-004",
        project_slug="ipc-tpm-chile",
        title="Relación Histórica entre Inflación (IPC) y Tasa de Política Monetaria (TPM) en Chile",
        executive_question="¿Cómo se asocia la trayectoria mensual del IPC con los cambios de la TPM en Chile entre 2020 y 2025?",
        target_audience="Ciudadanía y analistas macroeconómicos en Chile",
        community_value_proposition="Transparentar el ciclo inflacionario y de tasas del Banco Central.",
        ds_task_family=DSTaskFamily.TIME_SERIES_FORECASTING,
        hypotheses=[
            HypothesisItem(
                id="H1",
                statement="Aumentos en la TPM siguen a alzas sostenidas del IPC mensual.",
                testable_signal="Correlación entre IPC rezagado y nivel de TPM",
                expected_direction="positivo",
            ),
            HypothesisItem(
                id="H2",
                statement="La desaceleración del IPC precede recortes graduales de la TPM.",
                testable_signal="Cambio negativo de TPM tras caídas del promedio móvil del IPC",
                expected_direction="positivo",
            ),
        ],
        primary_ds_metric="RMSE",
        business_or_citizen_metric="Puntos porcentuales de inflación mensual",
        baseline_definition=BaselineDefinition(
            name="NullMeanBenchmark",
            description="Media histórica de la serie mensual.",
            why_honest_benchmark="Benchmark nulo sin variables exógenas.",
        ),
        recommended_split_strategy="descriptive_inference",
        data_requirements=["Series mensuales de IPC y TPM de mindicador.cl"],
        explicit_non_goals=[
            "No proyectar decisiones futuras del Banco Central",
            "No entregar asesoría financiera",
        ],
        preferred_deployment_platform="vercel",
        deployment_rationale="Visualización estática rápida en Vercel.",
    )


def test_detect_category_column_rejects_dates_and_prefers_entities() -> None:
    ts_records = [
        {"fecha": f"2024-{m:02d}-01", "ipc": 0.4, "tpm": 5.5, "uf": 37000 + m * 100}
        for m in range(1, 13)
    ]
    assert _detect_category_column(["fecha", "ipc", "tpm", "uf"], ts_records) == ""

    panel_records = [
        {"fecha": "2024-01-01", "comuna": "Santiago", "valor": 10.0},
        {"fecha": "2024-02-01", "comuna": "Valparaíso", "valor": 12.0},
    ]
    assert _detect_category_column(["fecha", "comuna", "valor"], panel_records) == "comuna"

    url_only = [
        {"fuente_url": "https://a.cl/1", "valor": 1.0},
        {"fuente_url": "https://a.cl/2", "valor": 2.0},
    ]
    assert _detect_category_column(["fuente_url", "valor"], url_only) == ""


def test_humanize_model_name_and_duplicate_text_detection() -> None:
    assert _humanize_model_name("OLS_Statistical_Inference") == "Inferencia Estadística (OLS)"
    assert _humanize_model_name("NullMeanBenchmark") == "Baseline: Media Histórica"
    assert _humanize_model_name("Ridge_Econometric_L2") == "Regresión Ridge (L2)"
    assert "_" not in _humanize_model_name("Custom_Model_V2")

    p1 = (
        "La exención del IVA en vivienda representa un ahorro sustancial para compradores en Chile, "
        "pero con 72 meses de datos macroeconómicos ningún modelo supera la media como predictor."
    )
    p2 = (
        "El análisis confirma que la exención del IVA en vivienda representa un ahorro sustancial "
        "para compradores en Chile, pero con 72 meses de datos macroeconómicos ningún modelo supera la media."
    )
    p3 = "Las tasas hipotecarias efectivas dependen de los spreads bancarios y del plazo del crédito."
    assert _texts_substantially_duplicate(p1, p2) is True
    assert _texts_substantially_duplicate(p1, p3) is False

    # Verbose LLM tagline > 220 chars must be clamped cleanly instead of crashing Phase 6
    long_tagline = (
        "Serie histórica reproducible de indicadores macroeconómicos de Chile basada en datos oficiales "
        "de mindicador.cl con validación temporal estricta, auditoría anti-leakage completa y comparación "
        "honesta frente a un Random Walk con Drift para transparencia ciudadana."
    )
    assert len(long_tagline) > 220
    craft = EditorialCraftOutput(
        executive_tagline=long_tagline,
        headline_finding="Hallazgo cuantificado real con métricas verificadas y honestidad estadística.",
        github_topics=["data-science", "chile", "open-data"],
        column_labels={"uf": "Valor UF (CLP)"},
        linkedin_draft="Borrador completo para LinkedIn con métricas reales y enlace {APP_URL} más código {GITHUB_URL}.",
        reddit_draft="Borrador transparente para Reddit detallando metodología, fuentes abiertas y límites {APP_URL} {GITHUB_URL}.",
        x_draft="1/3 Hilo breve con cifras verificadas {APP_URL} {GITHUB_URL}",
    )
    assert len(craft.executive_tagline) <= 220
    assert craft.executive_tagline.endswith(".")


def test_vercel_template_fixes_signs_hides_date_ranking_and_shows_secondary_metrics() -> None:
    html = (TPL / "index.html.j2").read_text(encoding="utf-8")
    js = (TPL / "app.js.j2").read_text(encoding="utf-8")

    assert "Buscar por país" not in html
    assert 'id="serie-temporal"' in html
    assert "Métricas Secundarias" in html
    assert "standardized_beta" in js
    assert "setupTemporalChart" in js
    assert "formatSecondaryMetrics" in js
    assert "showObsPill" in js
    assert "hideRanking" in js
    assert "Observado (Actual)" not in js


def test_ux_reviewer_catches_raw_model_names_and_handles_pure_time_series(tmp_path: Path) -> None:
    leaks = extract_raw_identifier_leaks(
        [
            "Inferencia Estadística (OLS)",
            "OLS_Statistical_Inference",
            "NullMeanBenchmark",
            "Ridge_Econometric_L2",
        ]
    )
    assert "OLS_Statistical_Inference" in leaks
    assert "NullMeanBenchmark" in leaks
    assert "Ridge_Econometric_L2" in leaks

    ws = tmp_path / "ts_ws"
    (ws / "data" / "processed").mkdir(parents=True)
    (ws / "app" / "data").mkdir(parents=True)
    (ws / "data" / "processed" / "dataset_clean.csv").write_text(
        "fecha,ipc,tpm,uf\n2024-01-01,0.5,5.0,36800\n2024-02-01,0.4,5.0,36900\n",
        encoding="utf-8",
    )
    (ws / "app" / "data" / "bundle.json").write_text(
        json.dumps(
            {
                "category_column": "",
                "top_features": [
                    {"feature": "tpm", "importance": 1.6, "standardized_beta": 1.6},
                    {"feature": "tpm_lag_1", "importance": 0.9, "standardized_beta": -0.9},
                    {"feature": "ipc", "importance": 0.1, "standardized_beta": -0.1},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert load_expected_categories(ws) == set()
    assert load_expected_negative_feature_count(ws) == 2


def test_gate_25_rejects_macro_only_data_for_sectoral_housing_iva_question(tmp_path: Path) -> None:
    ws = tmp_path / "ws_iva"
    raw = ws / "data" / "raw"
    raw.mkdir(parents=True)

    uf_csv = raw / "mindicador_uf_2020_2026.csv"
    rows = ["fecha,indicador,valor,unidad_medida,fuente_url"]
    rows.extend(
        f"2024-{m:02d}-01,uf,{37000 + m * 80},Pesos,https://mindicador.cl/api/uf"
        for m in range(1, 13)
    )
    rows.extend(
        f"2025-{m:02d}-01,uf,{38000 + m * 80},Pesos,https://mindicador.cl/api/uf"
        for m in range(1, 13)
    )
    uf_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    manifest = DataManifestArtifact(
        dnr_id="2026-12-29-003",
        project_slug="exencion-iva-vivienda-chile",
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path="data/raw/mindicador_uf_2020_2026.csv",
                source_name="mindicador.cl — Unidad de Fomento (UF) (2020-2026)",
                source_url="https://mindicador.cl/api/uf",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                sha256="a" * 64,
                size_bytes=uf_csv.stat().st_size,
                row_count=24,
                column_names=["fecha", "indicador", "valor", "unidad_medida", "fuente_url"],
            )
        ],
    )

    housing_report = evaluate_data_question_alignment(
        workspace_dir=ws,
        problem_spec=_make_housing_iva_spec(),
        data_manifest=manifest,
        reference_year=2026,
    )
    assert housing_report.decision == DataAlignmentDecision.UNVIABLE_DOMAIN_MISMATCH
    assert any("mindicador.cl" in r for r in housing_report.reasons)

    # Sectoral social-benefit topic (e.g. Bono Marzo) with ONLY mindicador.cl MUST also be rejected
    bono_spec = _make_housing_iva_spec().model_copy(
        update={
            "project_slug": "bono-marzo-cobertura-exclusion",
            "title": "Brecha de Cobertura y Exclusión del Bono Marzo 2027 en Chile",
            "executive_question": "¿Cuál es la brecha de cobertura y exclusión de hogares en el Bono Marzo?",
        }
    )
    bono_report = evaluate_data_question_alignment(
        workspace_dir=ws,
        problem_spec=bono_spec,
        data_manifest=manifest,
        reference_year=2026,
    )
    assert bono_report.decision == DataAlignmentDecision.UNVIABLE_DOMAIN_MISMATCH

    # Pure macro topic with the same mindicador.cl series MUST remain ALIGNED
    macro_report = evaluate_data_question_alignment(
        workspace_dir=ws,
        problem_spec=_make_pure_macro_spec(),
        data_manifest=manifest,
        reference_year=2026,
    )
    assert macro_report.decision == DataAlignmentDecision.ALIGNED


def test_skeptical_reviewer_flags_negative_r2_and_circular_uf_ipc_target(tmp_path: Path) -> None:
    ws = tmp_path / "ws_audit"
    (ws / "models").mkdir(parents=True)
    (ws / "src" / "features").mkdir(parents=True)
    (ws / "src" / "models").mkdir(parents=True)
    (ws / "src" / "features" / "build_features.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "src" / "models" / "train.py").write_text("y = 1\n", encoding="utf-8")
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps({"target_column": "uf", "higher_is_better": False}),
        encoding="utf-8",
    )

    mod = ModelingResultArtifact(
        project_slug="exencion-iva-vivienda-chile",
        train_script_module="src.models.train",
        split_strategy="descriptive_inference",
        comparisons=[
            ModelComparisonRow(
                model_name="NullMeanBenchmark",
                is_baseline=True,
                primary_metric_name="RMSE",
                primary_metric_value=5121.04,
                secondary_metrics={"MAE": 4790.75, "RMSE": 5121.04, "R2": -1.6765},
            ),
            ModelComparisonRow(
                model_name="OLS_Statistical_Inference",
                is_baseline=False,
                primary_metric_name="RMSE",
                primary_metric_value=4450.42,
                secondary_metrics={"MAE": 3975.28, "RMSE": 4450.42, "R2": -1.0214},
            ),
        ],
        best_model_name="OLS_Statistical_Inference",
        baseline_metric_value=5121.04,
        best_model_metric_value=4450.42,
        beats_baseline=True,
        top_features_or_shap=[
            {"feature": "tpm", "importance": 1.66, "standardized_beta": 1.66},
            {"feature": "ipc", "importance": 0.11, "standardized_beta": -0.11},
        ],
        reproducibility_verified=True,
    )

    audit = audit_modeling_workspace(
        workspace_dir=ws,
        problem_spec=_make_housing_iva_spec(),
        modeling_result=mod,
    )
    codes = {f.code for f in audit.findings}
    assert "NEGATIVE_OOS_R2" in codes
    assert "CIRCULAR_MACRO_TARGET" in codes


@respx.mock
def test_mindicador_connector_exposes_official_endpoint_and_year_range(tmp_path: Path) -> None:
    for yr in (2024, 2025):
        respx.get(f"https://mindicador.cl/api/ipc/{yr}").mock(
            return_value=httpx.Response(
                200,
                json={
                    "codigo": "ipc",
                    "unidad_medida": "Porcentaje",
                    "serie": [
                        {"fecha": f"{yr}-{m:02d}-01T03:00:00.000Z", "valor": 0.2 + m * 0.02}
                        for m in range(1, 13)
                    ],
                },
            )
        )
    vf = MindicadorChileConnector().fetch_multi_year_csv(
        "ipc", years=[2024, 2025], dest_dir=tmp_path, min_rows=20
    )
    assert vf.source_url == "https://mindicador.cl/api/ipc"
    assert "2024-2025" in vf.source_name


def test_pure_time_series_vercel_app_renders_cleanly_in_headless_chrome(tmp_path: Path) -> None:
    """End-to-end Playwright check on a 72-row monthly time series mirroring exencion-iva-vivienda-chile."""
    from jinja2 import Environment, FileSystemLoader
    from playwright.sync_api import sync_playwright

    from dnr_ds_forge.agents.craft_publisher import (
        _build_precomputed_vercel_bundle,
        _humanize_model_name,
    )
    from dnr_ds_forge.agents.ux_reviewer import find_browser_executable
    from dnr_ds_forge.contracts.pipeline_contracts import ReviewerDecision, ValidationCardArtifact

    ws = tmp_path / "ts_e2e"
    (ws / "data" / "processed").mkdir(parents=True)
    (ws / "models").mkdir(parents=True)
    (ws / "app" / "data").mkdir(parents=True)

    rows = ["fecha,ipc,tpm,uf"]
    for yr in range(2020, 2026):
        for mo in range(1, 13):
            idx = (yr - 2020) * 12 + mo
            rows.append(f"{yr}-{mo:02d}-01,{0.3 + (mo % 4) * 0.2:.2f},{2.0 + (idx % 10) * 0.5:.2f},{28000 + idx * 160:.2f}")
    (ws / "data" / "processed" / "dataset_clean.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    pred_rows = ["row_index,actual,prediction,is_out_of_fold"]
    for idx in range(72):
        actual = 28000 + (idx + 1) * 160
        pred = 31000 + (idx % 12) * 100
        pred_rows.append(f"{idx},{actual:.2f},{pred:.2f},{'False' if idx < 16 else 'True'}")
    (ws / "data" / "processed" / "predictions.csv").write_text("\n".join(pred_rows) + "\n", encoding="utf-8")
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps({"target_column": "uf", "higher_is_better": False}), encoding="utf-8"
    )

    spec = _make_pure_macro_spec()
    manifest = DataManifestArtifact(
        dnr_id=spec.dnr_id,
        project_slug=spec.project_slug,
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path="data/raw/mindicador_uf.csv",
                source_name="mindicador.cl — Unidad de Fomento (UF) (2020-2025)",
                source_url="https://mindicador.cl/api/uf",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                sha256="a" * 64,
                size_bytes=5000,
                row_count=2190,
                column_names=["fecha", "indicador", "valor"],
            )
        ],
    )
    eda = EDAReportArtifact(
        project_slug=spec.project_slug,
        fetch_script_path="src/data/fetch.py",
        clean_script_path="src/data/clean.py",
        processed_dataset_path="data/processed/dataset_clean.csv",
        row_count_clean=72,
        column_count=4,
        temporal_coverage="2020-01-01 to 2025-12-01",
        data_dictionary_path="docs/DATA_DICTIONARY.md",
        missingness_summary={},
        outlier_notes=[],
        preliminary_findings=["Serie mensual consolidada"],
    )
    modeling = ModelingResultArtifact(
        project_slug=spec.project_slug,
        train_script_module="src.models.train",
        split_strategy="descriptive_inference",
        comparisons=[
            ModelComparisonRow(
                model_name="NullMeanBenchmark",
                is_baseline=True,
                primary_metric_name="RMSE",
                primary_metric_value=5121.04,
                secondary_metrics={"MAE": 4790.75, "RMSE": 5121.04, "R2": -1.6765},
            ),
            ModelComparisonRow(
                model_name="OLS_Statistical_Inference",
                is_baseline=False,
                primary_metric_name="RMSE",
                primary_metric_value=4450.42,
                secondary_metrics={"MAE": 3975.28, "RMSE": 4450.42, "R2": -1.0214},
            ),
        ],
        best_model_name="OLS_Statistical_Inference",
        baseline_metric_value=5121.04,
        best_model_metric_value=4450.42,
        beats_baseline=True,
        top_features_or_shap=[
            {"feature": "tpm", "importance": 1.66, "standardized_beta": 1.66, "p_value": 0.0603, "method": "standardized_ols_coef"},
            {"feature": "tpm_lag_1", "importance": 0.96, "standardized_beta": -0.96, "p_value": 0.2763, "method": "standardized_ols_coef"},
            {"feature": "ipc", "importance": 0.11, "standardized_beta": -0.11, "p_value": 0.2821, "method": "standardized_ols_coef"},
        ],
        reproducibility_verified=True,
    )
    validation = ValidationCardArtifact(
        project_slug=spec.project_slug,
        decision=ReviewerDecision.APPROVE_MODEL,
        leakage_audit_passed=True,
        baseline_comparison_summary="OLS reduce RMSE en 13,1%, pero con R² negativo (-1,02).",
        citizen_impact_translation="Evidencia descriptiva sin proyecciones puntuales confiables.",
        limitations=["Solo 72 observaciones mensuales."],
        model_card_path="docs/MODEL_CARD.md",
    )

    col_labels = {
        "fecha": "Fecha (mensual)",
        "ipc": "IPC (%)",
        "tpm": "TPM (%)",
        "uf": "Valor UF (CLP)",
        "tpm_lag_1": "TPM rezago 1 mes",
    }
    bundle = _build_precomputed_vercel_bundle(
        workspace_dir=ws,
        problem_spec=spec,
        data_manifest=manifest,
        eda_report=eda,
        modeling_result=modeling,
        validation_card=validation,
        column_labels=col_labels,
    )
    assert bundle["category_column"] == ""
    assert bundle["precomputed_rankings"] == {}

    (ws / "app" / "data" / "bundle.json").write_text(
        json.dumps(bundle, ensure_ascii=False), encoding="utf-8"
    )
    (ws / "app" / "data" / "app_spec.json").write_text(
        json.dumps({"primary_view": "time_series", "default_metric": "uf"}), encoding="utf-8"
    )
    env = Environment(loader=FileSystemLoader(str(TPL)), autoescape=False)
    tpl_ctx = {
        "project_slug": spec.project_slug,
        "title": spec.title,
        "executive_tagline": "Análisis reproducible de series macroeconómicas chilenas.",
        "executive_question": spec.executive_question,
        "split_strategy_label": "Inferencia Estadística / Benchmark Agrupado",
        "row_count_clean": 72,
        "temporal_coverage": "2020-01-01 - 2025-12-01",
        "primary_metric_name": "RMSE",
        "baseline_metric_value": 5121.04,
        "baseline_metric_display": "5.121,04",
        "best_model_name": "OLS_Statistical_Inference",
        "best_model_display_name": _humanize_model_name("OLS_Statistical_Inference"),
        "best_model_metric_value": 4450.42,
        "best_model_metric_display": "4.450,42",
        "best_model_r2": -1.0214,
        "best_model_r2_display": "-1,02",
        "target_label": "Valor UF (CLP)",
        "verified_files": manifest.verified_files,
        "headline_finding": "Resultados auditados en CLP con R² negativo.",
        "citizen_impact_translation": "Evidencia descriptiva sin proyecciones puntuales confiables.",
        "show_citizen_impact": True,
        "baseline_comparison_summary": validation.baseline_comparison_summary,
        "sources_aggregated_note": "Las 2.190 filas crudas se agregaron en 72 observaciones mensuales.",
        "author_name": "Sebastian Urzua",
        "github_url": "https://github.com/surzua/ipc-tpm-chile",
    }
    (ws / "app" / "index.html").write_text(
        env.get_template("index.html.j2").render(**tpl_ctx), encoding="utf-8"
    )
    (ws / "app" / "app.js").write_text(
        env.get_template("app.js.j2").render(**tpl_ctx), encoding="utf-8"
    )

    with _serve_local_app(ws, "vercel") as url:
        audit = audit_url_with_browser(
            url,
            expected_categories=load_expected_categories(ws) or None,
            expected_negative_feature_count=load_expected_negative_feature_count(ws),
        )
        assert audit.deterministic_passed, [f.model_dump() for f in audit.findings]

        # Also assert concrete DOM improvements directly in headless Chrome
        exe = find_browser_executable()
        launch_kw = {"headless": True, **({"executable_path": exe} if exe else {})}
        with sync_playwright() as pw:
            browser = pw.chromium.launch(**launch_kw)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(url, wait_until="networkidle")
            page.wait_for_timeout(500)
            assert not page.locator("#ranking").is_visible()
            assert not page.locator("#category-filter").is_visible()
            assert page.locator("#serie-temporal").is_visible()
            assert page.locator("#features-chart .bar-fill.neg").count() == 2
            assert page.locator("#features-chart .pval-pill").count() == 3
            assert page.locator("#records-table tbody tr").count() == 72
            assert "R²" in page.locator("#comparisons-table").inner_text()
            assert "Ver Código en GitHub" in page.locator("nav").inner_text()
            browser.close()


def test_no_viable_data_status_and_telegram_card() -> None:
    from dnr_ds_forge.contracts.run_state import RunCheckpoint, RunStatus
    from dnr_ds_forge.hitl.telegram_gateway import format_no_viable_data_card

    cp = RunCheckpoint(
        run_id="run_20261231_test",
        window_days=30,
        status=RunStatus.NO_VIABLE_DATA,
        skipped_dnr_ids=["2026-12-29-001", "2026-12-29-003"],
        tokens_used=18400,
    )
    msg = format_no_viable_data_card(
        cp,
        attempted_dnr_ids=cp.skipped_dnr_ids,
        reason="Todos los candidatos solo tenían series macro genéricas de mindicador.cl.",
    )
    assert "Sin Publicación Esta Semana" in msg
    assert "2026-12-29-001" in msg
    assert "2026-12-29-003" in msg
    assert "Cero datos sintéticos" in msg


def test_triage_prefilter_caps_30d_candidates_and_demotes_devtools() -> None:
    from dnr_ds_forge.agents.triage_editor import _prefilter_candidates_for_triage
    from dnr_ds_forge.contracts.dnr_models import DNRDataSource, DNRHistoryEntry

    entries: list[DNRHistoryEntry] = []
    for i in range(25):
        entries.append(
            DNRHistoryEntry(
                id=f"2026-12-{i + 1:02d}-dev",
                timestamp=datetime.now(UTC),
                topic=f"Solana Wallet Rent Reclaimer Utility {i}",
                category="Tecnología & IA",
                status="accepted",
                published=False,
                trigger_article_url="https://example.com/dev",
                data_sources=[DNRDataSource(name="Solana JSON-RPC")],
            )
        )
    entries.append(
        DNRHistoryEntry(
            id="2026-12-10-open",
            timestamp=datetime.now(UTC),
            topic="Anomalías Térmicas y Demanda Eléctrica en Chile",
            category="Energía & Clima",
            status="accepted",
            published=False,
            trigger_article_url="https://example.com/energy",
            data_sources=[DNRDataSource(name="Open-Meteo ERA5 Chile + CNE")],
        )
    )
    shortlisted = _prefilter_candidates_for_triage(entries, max_candidates=12)
    assert len(shortlisted) == 12
    assert shortlisted[0].id == "2026-12-10-open"


def test_ranking_excludes_geographic_and_id_codes_everywhere(tmp_path: Path) -> None:
    """Geographic/territorial codes (codigo_region, cod_comuna, cut_comuna, etc.) must NEVER appear in Ranking."""
    from jinja2 import Environment, FileSystemLoader
    from playwright.sync_api import sync_playwright

    from dnr_ds_forge.agents.craft_publisher import (
        _build_precomputed_vercel_bundle,
        _compute_full_entity_rankings,
        _is_non_ranking_metric_column,
        _render_build_bundle_py,
    )
    from dnr_ds_forge.agents.ux_reviewer import (
        find_browser_executable,
        is_geo_or_id_code_column,
    )
    from dnr_ds_forge.contracts.pipeline_contracts import ReviewerDecision, ValidationCardArtifact

    # 1. Unit assertions on Python code classifier (zero false positives on analytical metrics)
    for blocked in (
        "codigo_region",
        "cod_region",
        "cod_reg",
        "region_id",
        "id_region",
        "num_region",
        "codigo_comuna",
        "cod_comuna",
        "cut_comuna",
        "cut",
        "codigo_provincia",
        "cod_prov",
        "codigo_ine",
        "codigo_pais",
        "geoid",
        "fips",
        "zip_code",
        "latitud",
        "longitud",
        "anio",
        "year",
    ):
        assert _is_non_ranking_metric_column(blocked) is True, f"Expected {blocked} excluded"

    for allowed in (
        "total_beneficiarios",
        "monto_promedio",
        "tasa_cobertura",
        "numero_hogares",
        "poblacion_regional",
        "cobertura_comunal",
        "eg_elc_accs_zs_without_number_region",
    ):
        assert _is_non_ranking_metric_column(allowed) is False, f"False positive on {allowed}"

    assert is_geo_or_id_code_column("codigo_region") is True
    assert is_geo_or_id_code_column("cod_comuna") is True
    assert is_geo_or_id_code_column("cut_comuna") is True
    assert is_geo_or_id_code_column("total_beneficiarios") is False

    # 2. Panel records with Chilean territorial codes (both int and leading-zero string)
    panel_records = [
        {
            "anio": 2024,
            "codigo_region": 13,
            "codigo_comuna": "05101",
            "cod_provincia": 51,
            "cut_comuna": 13101,
            "region": "Metropolitana",
            "total_beneficiarios": 420000.0,
            "monto_promedio": 61793.0,
        },
        {
            "anio": 2024,
            "codigo_region": 5,
            "codigo_comuna": "05102",
            "cod_provincia": 51,
            "cut_comuna": 5101,
            "region": "Valparaíso",
            "total_beneficiarios": 190000.0,
            "monto_promedio": 61793.0,
        },
        {
            "anio": 2025,
            "codigo_region": 8,
            "codigo_comuna": "08101",
            "cod_provincia": 81,
            "cut_comuna": 8101,
            "region": "Biobío",
            "total_beneficiarios": 165000.0,
            "monto_promedio": 64574.0,
        },
    ]
    cols = list(panel_records[0].keys())
    assert _detect_category_column(cols, panel_records) == "region"
    rankings = _compute_full_entity_rankings(panel_records, columns=cols, category_column="region")
    assert set(rankings.keys()) == {"total_beneficiarios", "monto_promedio"}

    # 3. Standalone generated `src/app/build_bundle.py` must also exclude geographic codes
    ws = tmp_path / "bono_ranking_e2e"
    (ws / "data" / "processed").mkdir(parents=True)
    (ws / "models").mkdir(parents=True)
    (ws / "app" / "data").mkdir(parents=True)
    (ws / "src" / "app").mkdir(parents=True)

    csv_lines = [
        "anio,codigo_region,cod_comuna,cut_comuna,region,total_beneficiarios,monto_promedio",
        "2024,13,13101,13101,Metropolitana,420000,61793",
        "2024,5,05101,5101,Valparaíso,190000,61793",
        "2025,8,08101,8101,Biobío,165000,64574",
        "2025,13,13102,13102,Metropolitana,435000,64574",
    ]
    (ws / "data" / "processed" / "dataset_clean.csv").write_text(
        "\n".join(csv_lines) + "\n", encoding="utf-8"
    )
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps({"target_column": "total_beneficiarios", "higher_is_better": False}),
        encoding="utf-8",
    )

    spec = _make_pure_macro_spec().model_copy(
        update={
            "project_slug": "cobertura-regional-chile",
            "title": "Cobertura Regional de Beneficios Sociales en Chile",
        }
    )
    manifest = DataManifestArtifact(
        dnr_id=spec.dnr_id,
        project_slug=spec.project_slug,
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path="data/raw/ips.csv",
                source_name="IPS Chile — Beneficiarios Regionales",
                source_url="https://datos.gob.cl/dataset/ips",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                sha256="b" * 64,
                size_bytes=500,
                row_count=4,
                column_names=[
                    "anio",
                    "codigo_region",
                    "cod_comuna",
                    "cut_comuna",
                    "region",
                    "total_beneficiarios",
                    "monto_promedio",
                ],
            )
        ],
    )
    eda = EDAReportArtifact(
        project_slug=spec.project_slug,
        fetch_script_path="src/data/fetch.py",
        clean_script_path="src/data/clean.py",
        processed_dataset_path="data/processed/dataset_clean.csv",
        row_count_clean=4,
        column_count=7,
        temporal_coverage="2024 to 2025",
        data_dictionary_path="docs/DATA_DICTIONARY.md",
        missingness_summary={},
        outlier_notes=[],
        preliminary_findings=["Cobertura regional verificada."],
    )
    modeling = ModelingResultArtifact(
        project_slug=spec.project_slug,
        train_script_module="src.models.train",
        split_strategy="descriptive_inference",
        comparisons=[
            ModelComparisonRow(
                model_name="NullMeanBenchmark",
                is_baseline=True,
                primary_metric_name="MAE",
                primary_metric_value=95000.0,
                secondary_metrics={"R2": 0.0},
            ),
            ModelComparisonRow(
                model_name="Ridge_Econometric_L2",
                is_baseline=False,
                primary_metric_name="MAE",
                primary_metric_value=48000.0,
                secondary_metrics={"R2": 0.62},
            ),
        ],
        best_model_name="Ridge_Econometric_L2",
        baseline_metric_value=95000.0,
        best_model_metric_value=48000.0,
        beats_baseline=True,
        top_features_or_shap=[
            {"feature": "monto_promedio", "importance": 0.55, "standardized_beta": 0.55, "method": "standardized_ols_coef"}
        ],
        reproducibility_verified=True,
    )
    validation = ValidationCardArtifact(
        project_slug=spec.project_slug,
        decision=ReviewerDecision.APPROVE_MODEL,
        leakage_audit_passed=True,
        baseline_comparison_summary="Ridge reduce el MAE frente a la media histórica.",
        citizen_impact_translation="Permite comparar cobertura regional con datos abiertos verificados.",
        limitations=["Serie acotada a 2 años."],
        model_card_path="docs/MODEL_CARD.md",
    )
    col_labels = {
        "anio": "Año",
        "codigo_region": "Código Región",
        "cod_comuna": "Código Comuna",
        "cut_comuna": "Código CUT Comuna",
        "region": "Región",
        "total_beneficiarios": "Total Beneficiarios",
        "monto_promedio": "Monto Promedio (CLP)",
    }

    bundle = _build_precomputed_vercel_bundle(
        workspace_dir=ws,
        problem_spec=spec,
        data_manifest=manifest,
        eda_report=eda,
        modeling_result=modeling,
        validation_card=validation,
        column_labels=col_labels,
    )
    assert bundle["category_column"] == "region"
    assert set(bundle["precomputed_rankings"].keys()) == {"total_beneficiarios", "monto_promedio"}

    # Verify standalone build_bundle.py produces the exact same clean ranking keys
    (ws / "app" / "data" / "bundle_meta.json").write_text(
        json.dumps({"metadata": bundle["metadata"], "column_labels": col_labels}),
        encoding="utf-8",
    )
    build_bundle_path = ws / "src" / "app" / "build_bundle.py"
    build_bundle_path.write_text(_render_build_bundle_py(), encoding="utf-8")
    ns: dict[str, object] = {"__file__": str(build_bundle_path)}
    exec(compile(build_bundle_path.read_text(encoding="utf-8"), str(build_bundle_path), "exec"), ns)
    rebuilt = ns["build_bundle"](ws)  # type: ignore[operator]
    assert set(rebuilt["precomputed_rankings"].keys()) == {"total_beneficiarios", "monto_promedio"}

    # 4. End-to-end Playwright check: #ranking-metric-select never exposes geographic codes
    (ws / "app" / "data" / "bundle.json").write_text(
        json.dumps(bundle, ensure_ascii=False), encoding="utf-8"
    )
    (ws / "app" / "data" / "app_spec.json").write_text(
        json.dumps({"primary_view": "ranking", "default_metric": "total_beneficiarios"}),
        encoding="utf-8",
    )
    env = Environment(loader=FileSystemLoader(str(TPL)), autoescape=False)
    tpl_ctx = {
        "project_slug": spec.project_slug,
        "title": spec.title,
        "executive_tagline": "Análisis regional reproducible de cobertura social.",
        "executive_question": spec.executive_question,
        "split_strategy_label": "Inferencia Estadística / Benchmark Agrupado",
        "row_count_clean": 4,
        "temporal_coverage": "2024-2025",
        "primary_metric_name": "MAE",
        "baseline_metric_value": 95000.0,
        "baseline_metric_display": "95,0 K",
        "best_model_name": "Ridge_Econometric_L2",
        "best_model_display_name": "Regresión Ridge (L2)",
        "best_model_metric_value": 48000.0,
        "best_model_metric_display": "48,0 K",
        "best_model_r2": 0.62,
        "best_model_r2_display": "0,62",
        "target_label": "Total Beneficiarios",
        "verified_files": manifest.verified_files,
        "headline_finding": "Cobertura concentrada en la Región Metropolitana.",
        "citizen_impact_translation": validation.citizen_impact_translation,
        "show_citizen_impact": True,
        "baseline_comparison_summary": validation.baseline_comparison_summary,
        "sources_aggregated_note": None,
        "author_name": "Sebastian Urzua",
        "github_url": "https://github.com/surzua/cobertura-regional-chile",
    }
    (ws / "app" / "index.html").write_text(
        env.get_template("index.html.j2").render(**tpl_ctx), encoding="utf-8"
    )
    (ws / "app" / "app.js").write_text(
        env.get_template("app.js.j2").render(**tpl_ctx), encoding="utf-8"
    )

    with _serve_local_app(ws, "vercel") as url:
        audit = audit_url_with_browser(
            url,
            expected_categories=load_expected_categories(ws) or None,
        )
        assert audit.deterministic_passed, [f.model_dump() for f in audit.findings]
        assert not any(f.code == "GEO_CODE_IN_RANKING" for f in audit.findings)

        exe = find_browser_executable()
        launch_kw = {"headless": True, **({"executable_path": exe} if exe else {})}
        with sync_playwright() as pw:
            browser = pw.chromium.launch(**launch_kw)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(url, wait_until="networkidle")
            page.wait_for_timeout(400)
            assert page.locator("#ranking").is_visible()
            opt_vals = page.locator("#ranking-metric-select option").evaluate_all(
                "els => els.map(e => e.value)"
            )
            assert set(opt_vals) == {"total_beneficiarios", "monto_promedio"}
            browser.close()


def test_numeric_region_excluded_from_ranking_and_personal_verifier_triggers_reframe(
    tmp_path: Path,
) -> None:
    """Reproduces bono-marzo-2027-verificador-cargas: numeric `region` (1..16) + personal verifier framing."""
    from dnr_ds_forge.agents.craft_publisher import (
        _compute_full_entity_rankings,
        _is_non_ranking_metric_column,
        _render_build_bundle_py,
    )
    from dnr_ds_forge.agents.ux_reviewer import is_geo_or_id_code_column

    assert _is_non_ranking_metric_column("region") is True
    assert _is_non_ranking_metric_column("comuna") is True
    assert _is_non_ranking_metric_column("provincia") is True
    assert is_geo_or_id_code_column("region") is True

    # IPS-style records where `region` is numeric (1..16) and `comuna` is the entity name
    ips_records = [
        {"region": 15.0, "codigo_comuna": 15101.0, "comuna": "ARICA", "monto_por_beneficiario": 126.76},
        {"region": 13.0, "codigo_comuna": 13101.0, "comuna": "SANTIAGO", "monto_por_beneficiario": 124.10},
        {"region": 5.0, "codigo_comuna": 5101.0, "comuna": "VALPARAISO", "monto_por_beneficiario": 125.40},
    ]
    cols = list(ips_records[0].keys())
    assert _detect_category_column(cols, ips_records) == "comuna"
    rankings = _compute_full_entity_rankings(ips_records, columns=cols, category_column="comuna")
    assert set(rankings.keys()) == {"monto_por_beneficiario"}

    # Verify standalone build_bundle.py also preserves model_display_name & excludes numeric `region`
    ws = tmp_path / "ips_ws"
    (ws / "data" / "processed").mkdir(parents=True)
    (ws / "models").mkdir(parents=True)
    (ws / "app" / "data").mkdir(parents=True)
    (ws / "src" / "app").mkdir(parents=True)
    (ws / "data" / "processed" / "dataset_clean.csv").write_text(
        "region,codigo_comuna,comuna,monto_por_beneficiario\n"
        "15,15101,ARICA,126.76\n13,13101,SANTIAGO,124.10\n5,5101,VALPARAISO,125.40\n",
        encoding="utf-8",
    )
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps(
            {
                "comparisons": [
                    {"model_name": "NullMeanBenchmark", "is_baseline": True, "primary_metric_name": "MAE", "primary_metric_value": 6.49},
                    {"model_name": "Ridge_Econometric_L2", "is_baseline": False, "primary_metric_name": "MAE", "primary_metric_value": 6.55},
                ]
            }
        ),
        encoding="utf-8",
    )
    (ws / "app" / "data" / "bundle_meta.json").write_text(
        json.dumps(
            {
                "metadata": {"project_slug": "bono-marzo-territorial"},
                "comparisons": [
                    {"model_name": "NullMeanBenchmark", "model_display_name": "Baseline: Media Histórica"},
                    {"model_name": "Ridge_Econometric_L2", "model_display_name": "Regresión Ridge (L2)"},
                ],
            }
        ),
        encoding="utf-8",
    )
    bb_path = ws / "src" / "app" / "build_bundle.py"
    bb_path.write_text(_render_build_bundle_py(), encoding="utf-8")
    ns: dict[str, object] = {"__file__": str(bb_path)}
    exec(compile(bb_path.read_text(encoding="utf-8"), str(bb_path), "exec"), ns)
    rebuilt = ns["build_bundle"](ws)  # type: ignore[operator]
    assert set(rebuilt["precomputed_rankings"].keys()) == {"monto_por_beneficiario"}
    assert rebuilt["comparisons"][1]["model_display_name"] == "Regresión Ridge (L2)"

    # Gate 2.5 MUST trigger REFRAME_AS_BENCHMARK when title promises a personal verifier over communal data
    raw_dir = ws / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw_csv = raw_dir / "ips_bono_2024.csv"
    raw_csv.write_text(
        "region;cod_comuna;comuna;n_beneficiarios;monto_m\n"
        + "\n".join(f"{(i % 16) + 1};{1101 + i};COMUNA_{i};{100 + i * 10};{6179 + i * 50}" for i in range(25))
        + "\n",
        encoding="utf-8",
    )
    manifest = DataManifestArtifact(
        dnr_id="2026-12-30-001",
        project_slug="bono-marzo-2027-verificador-cargas",
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path="data/raw/ips_bono_2024.csv",
                source_name="datos_gob_cl: IPS Bono Marzo 2024",
                source_url="https://datos.gob.cl/dataset/ips",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                sha256="c" * 64,
                size_bytes=raw_csv.stat().st_size,
                row_count=25,
                column_names=["region", "cod_comuna", "comuna", "n_beneficiarios", "monto_m"],
            )
        ],
    )
    verifier_spec = _make_housing_iva_spec().model_copy(
        update={
            "project_slug": "bono-marzo-2027-verificador-cargas",
            "title": "Verificador de Cargas y Simulador del Bono Marzo 2027",
            "executive_question": "¿Cómo garantizar que las familias verifiquen a tiempo si sus cargas cumplen el requisito de vigencia al 31-dic-2026?",
        }
    )
    report = evaluate_data_question_alignment(
        workspace_dir=ws,
        problem_spec=verifier_spec,
        data_manifest=manifest,
        reference_year=2026,
    )
    assert report.decision == DataAlignmentDecision.REFRAME_AS_BENCHMARK
    assert any("verificador" in r.lower() for r in report.reasons)


def test_clean_py_column_locale_prevents_1000x_float_corruption_and_preserves_cut_codes(
    tmp_path: Path,
) -> None:
    """Verify English 3-decimal floats (0.125, 1.234) are NOT corrupted by 1000x and CUT leading zeros survive."""
    from dnr_ds_forge.agents.data_prep_eda import CleaningPlan, _render_plan_clean_py

    ws = tmp_path / "locale_ws"
    (ws / "data" / "raw").mkdir(parents=True)
    (ws / "data" / "processed").mkdir(parents=True)
    (ws / "src" / "data").mkdir(parents=True)

    raw_csv = ws / "data" / "raw" / "mixed_locale.csv"
    lines = ["cod_comuna;tasa_eng;monto_chile"]
    for i in range(20):
        # English floats with 1, 2, 3, and 4 decimals including 0.125 and 1.250!
        eng_val = ["0.125", "1.250", "0.45", "0.5125", "2.100"][i % 5]
        # Chilean dot-thousands integers including > 1 million
        cl_val = f"{1 + (i % 3)}.{100 + i * 10:03d}.{200 + i * 5:03d}" if i % 2 == 0 else f"{7 + i}.{834 + i:03d}"
        lines.append(f"051{i:02d};{eng_val};{cl_val}")
    raw_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    raw_previews = [
        {
            "relative_path": "data/raw/mixed_locale.csv",
            "file_format": "csv",
            "encoding": "utf-8",
            "delimiter": ";",
            "header_row_index": 0,
            "row_count": 20,
        }
    ]
    plan = CleaningPlan(primary_file="data/raw/mixed_locale.csv", combine_strategy="single_primary")
    clean_path = ws / "src" / "data" / "clean.py"
    clean_path.write_text(
        _render_plan_clean_py(raw_previews, plan=plan, min_clean_rows=15),
        encoding="utf-8",
    )
    ns: dict[str, object] = {"__file__": str(clean_path)}
    exec(compile(clean_path.read_text(encoding="utf-8"), str(clean_path), "exec"), ns)
    ns["run_cleaning_pipeline"]()  # type: ignore[operator]

    import csv

    with (ws / "data" / "processed" / "dataset_clean.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 20
    # Leading-zero CUT code preserved!
    assert rows[0]["cod_comuna"] == "05100"
    # English 3-decimal floats NOT multiplied by 1000!
    assert float(rows[0]["tasa_eng"]) == 0.125
    assert float(rows[1]["tasa_eng"]) == 1.25
    # Chilean thousands-dot integers parsed cleanly!
    assert float(rows[0]["monto_chile"]) == 1100200.0
    assert float(rows[1]["monto_chile"]) == 8835.0


def test_p0_clean_py_handles_geojson_ckan_json_and_multisheet_xlsx(tmp_path: Path) -> None:
    """P0-4: Verify clean.py matches http_data_inspector on GeoJSON, CKAN JSON, and multi-sheet XLSX."""
    import csv

    import openpyxl

    from dnr_ds_forge.agents.data_prep_eda import CleaningPlan, _render_plan_clean_py
    from dnr_ds_forge.tools.http_data_inspector import inspect_tabular_file

    # 1. GeoJSON FeatureCollection
    ws_geo = tmp_path / "geo_ws"
    (ws_geo / "data" / "raw").mkdir(parents=True)
    (ws_geo / "data" / "processed").mkdir(parents=True)
    (ws_geo / "src" / "data").mkdir(parents=True)
    geo_path = ws_geo / "data" / "raw" / "stations.geojson"
    geo_payload = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"estacion": f"Est_{i}", "pm25": 15.0 + i * 1.5}}
            for i in range(20)
        ],
    }
    geo_path.write_text(json.dumps(geo_payload), encoding="utf-8")
    insp_geo = inspect_tabular_file(geo_path)
    assert insp_geo.row_count == 20

    clean_geo = ws_geo / "src" / "data" / "clean.py"
    clean_geo.write_text(
        _render_plan_clean_py(
            [
                {
                    "relative_path": "data/raw/stations.geojson",
                    "file_format": insp_geo.file_format,
                    "encoding": "utf-8",
                    "delimiter": None,
                    "header_row_index": 0,
                    "row_count": 20,
                }
            ],
            plan=CleaningPlan(primary_file="data/raw/stations.geojson"),
            min_clean_rows=15,
        ),
        encoding="utf-8",
    )
    ns_geo: dict[str, object] = {"__file__": str(clean_geo)}
    exec(compile(clean_geo.read_text(encoding="utf-8"), str(clean_geo), "exec"), ns_geo)
    ns_geo["run_cleaning_pipeline"]()  # type: ignore[operator]
    with (ws_geo / "data" / "processed" / "dataset_clean.csv").open("r", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 20

    # 2. Multi-sheet XLSX with cover sheet + banner rows on densest sheet
    ws_xl = tmp_path / "xlsx_ws"
    (ws_xl / "data" / "raw").mkdir(parents=True)
    (ws_xl / "data" / "processed").mkdir(parents=True)
    (ws_xl / "src" / "data").mkdir(parents=True)
    xl_path = ws_xl / "data" / "raw" / "ministry_report.xlsx"
    wb = openpyxl.Workbook()
    cover = wb.active
    assert cover is not None
    cover.title = "Portada"
    cover.append(["Ministerio de Energía — Reporte Oficial 2026"])
    data_sheet = wb.create_sheet("Datos_Comunales")
    data_sheet.append(["Cifras en miles de CLP"])
    data_sheet.append(["comuna", "beneficiarios", "monto_miles"])
    for i in range(20):
        data_sheet.append([f"Comuna_{i}", 100 + i * 25, 5000 + i * 300])
    wb.save(xl_path)

    insp_xl = inspect_tabular_file(xl_path)
    assert insp_xl.sheet_name == "Datos_Comunales"
    assert insp_xl.header_row_index == 1
    assert insp_xl.row_count == 20
    assert any("miles de CLP" in line for line in insp_xl.preamble_lines)

    clean_xl = ws_xl / "src" / "data" / "clean.py"
    clean_xl.write_text(
        _render_plan_clean_py(
            [
                {
                    "relative_path": "data/raw/ministry_report.xlsx",
                    "file_format": "xlsx",
                    "encoding": "binary",
                    "delimiter": None,
                    "header_row_index": insp_xl.header_row_index,
                    "sheet_name": insp_xl.sheet_name,
                    "preamble_lines": insp_xl.preamble_lines,
                    "row_count": insp_xl.row_count,
                }
            ],
            plan=CleaningPlan(primary_file="data/raw/ministry_report.xlsx"),
            min_clean_rows=15,
        ),
        encoding="utf-8",
    )
    ns_xl: dict[str, object] = {"__file__": str(clean_xl)}
    exec(compile(clean_xl.read_text(encoding="utf-8"), str(clean_xl), "exec"), ns_xl)
    ns_xl["run_cleaning_pipeline"]()  # type: ignore[operator]
    with (ws_xl / "data" / "processed" / "dataset_clean.csv").open("r", encoding="utf-8") as fh:
        xl_rows = list(csv.DictReader(fh))
    assert len(xl_rows) == 20
    assert xl_rows[0]["comuna"] == "Comuna_0"


def test_p0_approve_run_rehydrates_missing_workspace_from_github_before_vercel_promote(
    tmp_path: Path,
) -> None:
    """P0-1: In GitHub Actions, workspaces/ is ephemeral; approve_run must clone private repo before Vercel promote."""
    from dnr_ds_forge.config import ForgeSettings, ForgeYamlConfig, ProvidersCatalog
    from dnr_ds_forge.contracts.pipeline_contracts import (
        DeploymentCardArtifact,
        ReviewerDecision,
        ValidationCardArtifact,
    )
    from dnr_ds_forge.contracts.run_state import PipelinePhase, RunCheckpoint, RunStatus
    from dnr_ds_forge.orchestrator.engine import ForgeEngine
    from dnr_ds_forge.publishers.github_manager import GitHubRepoInfo
    from dnr_ds_forge.publishers.vercel_deployer import VercelDeploymentInfo

    settings = ForgeSettings(
        root_dir=tmp_path,
        forge=ForgeYamlConfig(),
        providers_catalog=ProvidersCatalog(),
        github_owner="surzua",
        github_pat="ghp_test_token",
        vercel_token="vc_test_token",
    )
    run_id = "run_20261231_rehydrate"
    slug = "ipc-tpm-chile"
    run_dir = settings.runs_dir / run_id
    art_dir = run_dir / "artifacts"
    art_dir.mkdir(parents=True)

    # Deliberately do NOT create `workspaces/<run_id>/<slug>/` (simulating fresh GHA job)
    missing_ws = settings.workspaces_dir / run_id / slug
    cp = RunCheckpoint(
        run_id=run_id,
        status=RunStatus.WAITING_HUMAN_APPROVAL,
        current_phase=PipelinePhase.PACKAGING,
        project_slug=slug,
        owned_github_slug=slug,
        workspace_dir=str(missing_ws),
        active_dnr_id="2026-12-29-004",
    )
    cp.save_atomic(run_dir / "checkpoint.json")

    spec = _make_pure_macro_spec()
    (art_dir / "01_problem_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    dep = DeploymentCardArtifact(
        project_slug=slug,
        dnr_id=spec.dnr_id,
        target_platform="vercel",
        private_github_url=f"https://github.com/surzua/{slug}",
        preview_app_url="https://prv-ipc-tpm-chile-abc123.vercel.app",
        preview_vercel_project="prv-ipc-tpm-chile-abc123",
        launch_kit_path="docs/LAUNCH_KIT.md",
        linkedin_draft="Ver app: https://prv-ipc-tpm-chile-abc123.vercel.app",
    )
    (art_dir / "06_deployment_card.json").write_text(dep.model_dump_json(indent=2), encoding="utf-8")
    val = ValidationCardArtifact(
        project_slug=slug,
        decision=ReviewerDecision.APPROVE_MODEL,
        leakage_audit_passed=True,
        baseline_comparison_summary="OK",
        citizen_impact_translation="OK",
        limitations=["L1"],
        model_card_path="docs/MODEL_CARD.md",
    )
    (art_dir / "05_validation_card.json").write_text(val.model_dump_json(indent=2), encoding="utf-8")

    cloned_slugs: list[str] = []
    promoted_dirs: list[Path] = []
    deleted_previews: list[str] = []
    pushed_docs: list[str] = []

    class _FakeGH:
        owner = "surzua"

        def clone_repo(self, repo_slug: str, dest_dir: Path) -> Path:
            cloned_slugs.append(repo_slug)
            (dest_dir / "app").mkdir(parents=True, exist_ok=True)
            (dest_dir / "app" / "index.html").write_text("<html>ok</html>", encoding="utf-8")
            (dest_dir / "docs").mkdir(parents=True, exist_ok=True)
            (dest_dir / "README.md").write_text(
                "Preview: https://prv-ipc-tpm-chile-abc123.vercel.app\n", encoding="utf-8"
            )
            return dest_dir

        def set_repo_public(self, repo_slug: str, **kwargs: object) -> GitHubRepoInfo:
            return GitHubRepoInfo(
                owner="surzua",
                name=repo_slug,
                full_name=f"surzua/{repo_slug}",
                html_url=f"https://github.com/surzua/{repo_slug}",
                clone_url=f"https://github.com/surzua/{repo_slug}.git",
                private=False,
            )

        def push_workspace(self, ws: Path, **kwargs: object) -> str:
            pushed_docs.append((ws / "README.md").read_text(encoding="utf-8"))
            return "abc12345"

    class _FakeVC:
        def promote_to_production(self, app_dir: Path, *, project_name: str) -> VercelDeploymentInfo:
            promoted_dirs.append(app_dir)
            return VercelDeploymentInfo(
                deployment_id="dpl_prod",
                project_name=project_name,
                url=f"https://{project_name}.vercel.app",
                ready_state="READY",
                target="production",
            )

        def delete_project(self, project_name: str) -> None:
            deleted_previews.append(project_name)

    engine = ForgeEngine(
        settings,
        github_manager=_FakeGH(),  # type: ignore[arg-type]
        vercel_deployer=_FakeVC(),  # type: ignore[arg-type]
    )
    res, _ = engine.approve_run(run_dir=run_dir, sync_dnr=False)
    assert cloned_slugs == [slug]
    assert len(promoted_dirs) == 1 and promoted_dirs[0].is_dir()
    assert deleted_previews == ["prv-ipc-tpm-chile-abc123"]
    assert res.deployment_card is not None
    assert res.deployment_card.public_app_url == f"https://{slug}.vercel.app"
    assert f"https://{slug}.vercel.app" in res.deployment_card.linkedin_draft
    assert pushed_docs and f"https://{slug}.vercel.app" in pushed_docs[0]






