"""Tests for P1 audit fixes: DataPrep statistical hygiene, AST audit bypass closures, and build_bundle.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import httpx
import respx
from jinja2 import Environment, FileSystemLoader

from dnr_ds_forge.agents.craft_publisher import _render_build_bundle_py
from dnr_ds_forge.agents.data_prep_eda import (
    _format_column_stats_human,
    validate_clean_dataset_hygiene,
)
from dnr_ds_forge.agents.feature_modeler import (
    _render_deterministic_inference_py,
    compute_beats_baseline,
)
from dnr_ds_forge.agents.skeptical_reviewer import audit_modeling_workspace
from dnr_ds_forge.contracts.pipeline_contracts import (
    BaselineDefinition,
    DSTaskFamily,
    HypothesisItem,
    ModelComparisonRow,
    ModelingResultArtifact,
    ProblemSpecArtifact,
)
from dnr_ds_forge.tools.global_open_data import (
    DEFAULT_LATAM_OECD_COUNTRIES,
    GlobalOpenDataConnector,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_spec(split: str = "temporal") -> ProblemSpecArtifact:
    return ProblemSpecArtifact(
        dnr_id="2026-12-12-001",
        project_slug="test-p1-proj",
        title="Proyecto P1 Rigor Estadístico",
        executive_question="¿Qué factores explican la variación en el indicador objetivo?",
        ds_task_family=DSTaskFamily.STATISTICAL_OR_ECONOMETRIC_INFERENCE,
        target_audience="Analistas de datos",
        community_value_proposition="Evidencia reproducible y auditable.",
        hypotheses=[
            HypothesisItem(id="H1", statement="Existe relación con X1.", testable_signal="Coeficiente", expected_direction="Positivo"),
            HypothesisItem(id="H2", statement="Existe brecha territorial.", testable_signal="Diferencia", expected_direction="Heterogénea"),
        ],
        primary_ds_metric="MAE",
        baseline_definition=BaselineDefinition(
            name="Media Global",
            description="Promedio histórico",
            why_honest_benchmark="Benchmark nulo",
        ),
        business_or_citizen_metric="Diferencia promedio en unidades reales",
        recommended_split_strategy=split,  # type: ignore[arg-type]
        data_requirements=["Series abiertas oficiales"],
        candidate_data_queries=["datos abiertos chile"],
        explicit_non_goals=["No es causal", "No predice en tiempo real"],
        preferred_deployment_platform="vercel",
        deployment_rationale="Precomputable",
    )


def _make_modeling_result(
    *,
    split: str = "descriptive_inference",
    baseline: float = 6.5,
    best: float = 2.1,
    metric: str = "MAE",
    top_features: list[dict] | None = None,
) -> ModelingResultArtifact:
    return ModelingResultArtifact(
        project_slug="test-p1-proj",
        split_strategy=split,  # type: ignore[arg-type]
        baseline_metric_value=baseline,
        best_model_name="RidgeCV",
        best_model_metric_value=best,
        beats_baseline=True,
        comparisons=[
            ModelComparisonRow(
                model_name="Media Global",
                is_baseline=True,
                primary_metric_name=metric,
                primary_metric_value=baseline,
            ),
            ModelComparisonRow(
                model_name="RidgeCV",
                is_baseline=False,
                primary_metric_name=metric,
                primary_metric_value=best,
            ),
        ],
        top_features_or_shap=top_features or [{"feature": "x1", "importance": 0.4, "method": "standardized_coef"}],
        reproducibility_verified=True,
    )


def test_data_hygiene_blocks_aggregates_missing_target_and_collinearity(tmp_path: Path) -> None:
    # 1. Macro-aggregate contamination (World + OWID_WRL)
    agg_csv = tmp_path / "agg.csv"
    rows = ["entity,code,year,outages", "World,OWID_WRL,2020,10.5"]
    rows.extend(f"Country{i},C{i:02d},2020,{i * 0.4:.2f}" for i in range(25))
    agg_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    ok, issues, _ = validate_clean_dataset_hygiene(agg_csv)
    assert not ok
    assert any("aggregate" in i.lower() for i in issues)

    # 2. Inflated outer merge (>50% missing in target metric)
    sparse_csv = tmp_path / "sparse.csv"
    rows = ["entity,year,ic_elc_outg,other_val"]
    for i in range(40):
        target_v = f"{i * 0.5:.2f}" if i < 5 else ""
        rows.append(f"Country{i},2020,{target_v},{100 + i}")
    sparse_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    ok, issues, meta = validate_clean_dataset_hygiene(sparse_csv)
    assert not ok
    assert any("missing values" in i.lower() for i in issues)
    assert meta["effective_target_rows"] == 5

    # 3. Exact duplicate / near-collinear features (|r| > 0.995)
    collinear_csv = tmp_path / "collinear.csv"
    rows = ["entity,year,metric_a,metric_b"]
    rows.extend(f"Country{i},2020,{10.0 + i * 2.5:.2f},{10.0 + i * 2.5:.2f}" for i in range(25))
    collinear_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    ok, issues, _ = validate_clean_dataset_hygiene(collinear_csv)
    assert not ok
    assert any("collinear" in i.lower() or "duplicate" in i.lower() for i in issues)

    # 4. Clean dataset passes
    clean_csv = tmp_path / "clean.csv"
    rows = ["comuna,year,wind_kmh,outage_hours"]
    rows.extend(f"Comuna_{i % 5},2024,{30 + (i * 7) % 45},{1.5 + (i % 6) * 0.9:.2f}" for i in range(30))
    clean_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    ok, issues, meta = validate_clean_dataset_hygiene(clean_csv)
    assert ok, f"Unexpected issues: {issues}"
    assert meta["effective_target_rows"] == 30


def test_data_dictionary_stats_format_and_100x_template_fix() -> None:
    year_fmt = _format_column_stats_human("year", {"min": 1990.0, "max": 2024.0, "mean": 2008.5419})
    assert year_fmt == "1990-2024"
    metric_fmt = _format_column_stats_human("ic_elc_outg", {"min": 0.0, "median": 2.4, "max": 100.7})
    assert "mín=0.0000" in metric_fmt and "máx=100.70" in metric_fmt

    env = Environment(loader=FileSystemLoader(str(PROJECT_ROOT / "templates" / "ds_repo_blueprint")))
    rendered = env.get_template("docs/DATA_DICTIONARY.md.j2").render(
        title="Test",
        project_slug="test",
        processed_dataset_path="data/processed/dataset_clean.csv",
        row_count_clean=100,
        column_count=3,
        temporal_coverage="2020-2024",
        preliminary_findings=["OK"],
        missingness_summary={"col_a": 0.15, "col_b": 0.0},
        outlier_notes=[],
    )
    assert "15.00%" in rendered
    assert "| `col_a` | 0.15% |" not in rendered


@respx.mock
def test_global_open_data_no_macro_aggregates_and_owid_metadata() -> None:
    assert "OED" not in DEFAULT_LATAM_OECD_COUNTRIES
    assert "WLD" not in DEFAULT_LATAM_OECD_COUNTRIES

    respx.get(
        "https://ourworldindata.org/grapher/power-outages.metadata.json"
        "?v=1&csvType=full&useColumnShortNames=true"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "columns": {
                    "ic_elc_outg": {
                        "titleShort": "Power outages in firms",
                        "unit": "outages per month",
                        "descriptionShort": "Average number of power outages in a typical month.",
                        "citationShort": "World Bank Enterprise Surveys",
                    }
                }
            },
        )
    )
    conn = GlobalOpenDataConnector()
    meta = conn.fetch_owid_metadata("power-outages")
    assert "ic_elc_outg" in meta
    assert meta["ic_elc_outg"]["unit"] == "outages per month"


def test_skeptical_reviewer_closes_all_7_ast_and_statistical_bypasses(tmp_path: Path) -> None:
    ws = tmp_path / "ws_audit"
    for sub in ("src/features", "src/models", "models", "data/processed", "tests"):
        (ws / sub).mkdir(parents=True)

    # Plant: build_preprocessor(feature_df) + fit_transform(feature_df), groupby().transform("mean"),
    # .bfill(), .rolling(center=True)
    (ws / "src" / "models" / "train.py").write_text(
        "\n".join(
            [
                "import pandas as pd",
                "from scipy.stats import ttest_1samp",
                "def run(df, feature_df, y, groups):",
                "    preprocessor = build_preprocessor(feature_df)",
                "    X = preprocessor.fit_transform(feature_df)",
                "    entity_means = y.groupby(groups).transform('mean')",
                "    s1 = df['v'].bfill()",
                "    s2 = df['v'].rolling(3, center=True).mean()",
                "    t_res = ttest_1samp(y, 0.0)",
                "    return X, entity_means, s1, s2, t_res",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps(
            {
                "target_column": "target_y",
                "statistical_tests": {
                    "kruskal_wallis": {"statistic": 0.0, "p_value": 1.0},
                },
            }
        ),
        encoding="utf-8",
    )
    # Plant univariate proxy feature with r = 1.0 against target_y
    rows = ["target_y,proxy_x,clean_x"]
    rows.extend(f"{10.0 + i * 1.5:.2f},{20.0 + i * 3.0:.2f},{(i * 7) % 11}" for i in range(25))
    (ws / "data" / "processed" / "dataset_clean.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    spec = _make_spec(split="temporal")
    modeling = _make_modeling_result(
        split="temporal",
        top_features=[
            {"feature": "num__target_y", "importance": 0.9, "method": "standardized_coef"},
            {"feature": "num__proxy_x", "importance": 0.8, "method": "standardized_coef"},
        ],
    )
    audit = audit_modeling_workspace(
        workspace_dir=ws,
        problem_spec=spec,
        modeling_result=modeling,
    )
    codes = {f.code for f in audit.findings}
    assert not audit.leakage_audit_passed
    assert "PREPROCESSING_FIT_BEFORE_SPLIT" in codes
    assert "IN_SAMPLE_GROUP_MEAN_LEAKAGE" in codes
    assert "TEMPORAL_BACKFILL_LEAK" in codes
    assert "TEMPORAL_CENTERED_ROLLING_LEAK" in codes
    assert "DEGENERATE_STATISTICAL_TEST" in codes
    assert "TARGET_IN_TOP_FEATURES" in codes
    assert "NEAR_PERFECT_PROXY_FEATURE" in codes


def test_compute_beats_baseline_safe_on_zero_and_negative_r2() -> None:
    # Negative R2 candidate must NEVER beat a more negative baseline
    assert not compute_beats_baseline(
        baseline_value=-0.20,
        best_value=-0.05,
        metric_name="R2",
        min_relative_improvement=0.005,
    )
    # Tiny gain over 0.0 baseline (< 0.02 absolute) must not pass via 1e-9 division
    assert not compute_beats_baseline(
        baseline_value=0.0,
        best_value=0.005,
        metric_name="R2",
        min_relative_improvement=0.005,
    )
    # Solid positive R2 gain passes
    assert compute_beats_baseline(
        baseline_value=0.0,
        best_value=0.25,
        metric_name="R2",
        min_relative_improvement=0.005,
    )


def test_build_bundle_py_reproduces_bundle_with_predictions_and_cut_codes(tmp_path: Path) -> None:
    ws = tmp_path / "ws_bundle"
    for sub in ("data/processed", "models", "app/data", "src/app"):
        (ws / sub).mkdir(parents=True)

    (ws / "data" / "processed" / "dataset_clean.csv").write_text(
        "cut_comuna,comuna,duracion_horas\n05101,Valparaiso,4.2\n13101,Santiago,2.1\n",
        encoding="utf-8",
    )
    (ws / "data" / "processed" / "predictions.csv").write_text(
        "comuna,actual,predicted\nValparaiso,4.2,4.0\nSantiago,2.1,2.3\n",
        encoding="utf-8",
    )
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps(
            {
                "comparisons": [
                    {"model_name": "Baseline", "is_baseline": True, "primary_metric_name": "MAE", "primary_metric_value": 1.2}
                ],
                "top_features_or_shap": [{"feature": "wind_kmh", "importance": 0.7}],
            }
        ),
        encoding="utf-8",
    )
    (ws / "app" / "data" / "bundle_meta.json").write_text(
        json.dumps(
            {
                "metadata": {"project_slug": "test-bundle", "title": "Test"},
                "column_labels": {"cut_comuna": "Código CUT"},
                "limitations": ["Demo"],
            }
        ),
        encoding="utf-8",
    )
    (ws / "src" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "src" / "app" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "src" / "app" / "build_bundle.py").write_text(_render_build_bundle_py(), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "src.app.build_bundle"],
        cwd=str(ws),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    bundle = json.loads((ws / "app" / "data" / "bundle.json").read_text(encoding="utf-8"))
    assert bundle["records"][0]["cut_comuna"] == "05101"  # Leading zero preserved!
    assert len(bundle["predictions"]) == 2
    assert bundle["metadata"]["predictions_exported"] == 2

    # Also verify deterministic inference.py supports string classes and predict_proba
    inf_src = _render_deterministic_inference_py()
    assert "predict_proba" in inf_src
    assert "isinstance(val, (str, bool))" in inf_src
