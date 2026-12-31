"""Tests for Layer 3: FeatureAndModelingAgent, AST+numerical leakage auditor, SkepticalSeniorReviewerAgent, and ForgeEngine retry/pivot loop."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import respx

from dnr_ds_forge.agents.base import AgentContext
from dnr_ds_forge.agents.feature_modeler import (
    FeatureAndModelingAgent,
    compute_beats_baseline,
    is_higher_better_metric,
)
from dnr_ds_forge.agents.skeptical_reviewer import (
    SkepticalSeniorReviewerAgent,
    audit_modeling_workspace,
)
from dnr_ds_forge.config import (
    ForgeSettings,
    ForgeYamlConfig,
    ProvidersCatalog,
    ProviderSpec,
)
from dnr_ds_forge.contracts.pipeline_contracts import (
    BaselineDefinition,
    DSTaskFamily,
    EDAReportArtifact,
    HypothesisItem,
    ModelComparisonRow,
    ModelingResultArtifact,
    ProblemSpecArtifact,
    ReviewerDecision,
)
from dnr_ds_forge.contracts.run_state import PipelinePhase, RunCheckpoint, RunStatus
from dnr_ds_forge.intake.dnr_bridge import DNRBridge
from dnr_ds_forge.llm.discovery import ModelDiscoveryService, ProviderDiscoveryResult
from dnr_ds_forge.llm.providers import LLMResponse
from dnr_ds_forge.llm.router import FreeLLMRouter
from dnr_ds_forge.orchestrator.engine import ForgeEngine
from dnr_ds_forge.sandbox.code_runner import SandboxCodeRunner
from dnr_ds_forge.sandbox.venv_manager import WorkspaceVenvManager
from dnr_ds_forge.tools.global_open_data import OpenDataCandidate, OpenDataToolkit

FIXTURE_HISTORY = Path(__file__).parent / "fixtures" / "sample_dnr_history.json"


class _ScriptedRouter(FreeLLMRouter):
    """Deterministic fake router returning pre-scripted JSON payloads."""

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
        if self._idx >= len(self._responses):
            raise AssertionError(
                f"ScriptedRouter exhausted at call #{self._idx + 1} (phase={kwargs.get('phase')})"
            )
        payload = self._responses[self._idx]
        self._idx += 1
        self.budget_guard.record_usage(
            phase=kwargs.get("phase", "test"),
            prompt_tokens=100,
            completion_tokens=150,
            total_tokens=250,
        )
        return LLMResponse(
            provider="gemini",
            model="gemini-3.8-flash",
            content=json.dumps(payload, ensure_ascii=False),
            prompt_tokens=100,
            completion_tokens=150,
            total_tokens=250,
            latency_ms=10,
            key_index=0,
        )


class _HostVenvManager(WorkspaceVenvManager):
    """Lightweight venv manager reusing host Python+pytest for fast deterministic tests."""

    @property
    def python_executable(self) -> Path:
        return Path(sys.executable)

    @property
    def bin_dir(self) -> Path:
        return Path(sys.executable).parent

    def ensure_venv(self, timeout_seconds: int = 180) -> Path:
        return Path(sys.executable)


class _StubToolkit(OpenDataToolkit):
    def __init__(self, candidates: list[OpenDataCandidate]) -> None:
        super().__init__()
        self._candidates = list(candidates)

    def discover_candidates(self, **kwargs: Any) -> list[OpenDataCandidate]:
        return list(self._candidates)


def _test_settings(tmp_path: Path, *, max_review_retries: int = 2) -> ForgeSettings:
    forge_cfg = ForgeYamlConfig()
    forge_cfg.sandbox.min_verified_rows = 15
    forge_cfg.sandbox.max_self_heal_attempts = 3
    forge_cfg.modeling.max_review_retries = max_review_retries
    forge_cfg.modeling.install_optional_packages = False
    catalog = ProvidersCatalog(
        providers={
            "gemini": ProviderSpec(
                name="gemini",
                kind="google_genai",
                env_keys=["GEMINI_API_KEYS"],
                discovery_mode="google_genai_list",
            )
        },
        tier_provider_order={
            "reasoning": ["gemini"],
            "coding": ["gemini"],
            "structured_fast": ["gemini"],
        },
    )
    return ForgeSettings(
        root_dir=tmp_path,
        forge=forge_cfg,
        providers_catalog=catalog,
        provider_api_keys={"gemini": ["fake-key"]},
        dnr_local_history_path=FIXTURE_HISTORY,
    )


def _sample_spec(
    *,
    split: str = "temporal",
    task_family: DSTaskFamily = DSTaskFamily.TIME_SERIES_FORECASTING,
) -> ProblemSpecArtifact:
    return ProblemSpecArtifact(
        dnr_id="2026-12-12-001",
        project_slug="cortes-frontales-chile",
        title="Cortes Eléctricos y Frentes de Mal Tiempo en Chile",
        executive_question="¿Cuánto aumenta la duración de cortes eléctricos ante sistemas frontales por comuna?",
        ds_task_family=task_family,
        target_audience="Ciudadanía y analistas de infraestructura",
        community_value_proposition="Entrega evidencia auditable sobre vulnerabilidad eléctrica comunal.",
        hypotheses=[
            HypothesisItem(
                id="H1",
                statement="Los cortes meteorológicos superan ampliamente la mediana operativa.",
                testable_signal="Diferencia de MAE y mediana de duración por causa",
                expected_direction="Mayor duración en eventos meteorológicos",
            ),
            HypothesisItem(
                id="H2",
                statement="Mayor número de clientes afectados predice mayor tiempo de reposición.",
                testable_signal="Correlación positiva entre clientes y duración",
                expected_direction="Positiva",
            ),
        ],
        primary_ds_metric="MAE",
        secondary_ds_metrics=["RMSE", "R2"],
        baseline_definition=BaselineDefinition(
            name="Mediana histórica (Dummy)",
            description="Predice la mediana histórica de duración del periodo de entrenamiento.",
            why_honest_benchmark="Cualquier persona puede calcularlo en segundos sin ML.",
        ),
        business_or_citizen_metric="Horas esperadas sin electricidad por hogar afectado",
        recommended_split_strategy=split,  # type: ignore[arg-type]
        data_requirements=["Registros oficiales SEC por comuna y fecha"],
        candidate_data_queries=["interrupciones electricas SEC"],
        explicit_non_goals=["No emitir alertas en tiempo real", "No fabricar datos faltantes"],
        preferred_deployment_platform="hf_spaces",
        deployment_rationale="Simulador interactivo en Streamlit.",
    )


def _sample_eda_report(ws_dir: Path, rows: int = 30) -> EDAReportArtifact:
    csv_path = ws_dir / "data" / "processed" / "dataset_clean.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["fecha,comuna,causa,clientes_afectados,duracion_horas"]
    for i in range(rows):
        causa = "meteorologica" if i % 2 == 0 else "operativa"
        clientes = 100 + i * 15
        dur = round((5.5 if causa == "meteorologica" else 1.8) + 0.005 * clientes + (i % 3) * 0.25, 3)
        lines.append(f"2025-06-{(i % 28) + 1:02d},Comuna_{i % 5},{causa},{clientes},{dur}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    eda_summary = {
        "row_count_clean": rows,
        "column_count": 5,
        "temporal_coverage": "2025-06-01 to 2025-06-28",
        "missingness_summary": {
            "fecha": 0.0,
            "comuna": 0.0,
            "causa": 0.0,
            "clientes_afectados": 0.0,
            "duracion_horas": 0.0,
        },
        "outlier_notes": ["Sin outliers imposibles."],
        "preliminary_findings": [
            f"Se analizaron {rows} cortes reales.",
            "Eventos meteorológicos promedian más horas que los operativos.",
        ],
        "columns": [
            {"name": "fecha", "dtype": "object", "missing_pct": 0.0, "n_unique": 28, "stats": "date"},
            {"name": "comuna", "dtype": "object", "missing_pct": 0.0, "n_unique": 5, "stats": "categorical"},
            {"name": "causa", "dtype": "object", "missing_pct": 0.0, "n_unique": 2, "stats": "categorical"},
            {"name": "clientes_afectados", "dtype": "int64", "missing_pct": 0.0, "n_unique": rows, "stats": "100..535"},
            {"name": "duracion_horas", "dtype": "float64", "missing_pct": 0.0, "n_unique": rows, "stats": "1.8..8.5"},
        ],
    }
    (ws_dir / "data" / "processed" / "eda_summary.json").write_text(
        json.dumps(eda_summary, indent=2), encoding="utf-8"
    )
    return EDAReportArtifact(
        project_slug="cortes-frontales-chile",
        fetch_script_path="src/data/fetch.py",
        clean_script_path="src/data/clean.py",
        processed_dataset_path="data/processed/dataset_clean.csv",
        data_dictionary_path="docs/DATA_DICTIONARY.md",
        row_count_clean=rows,
        column_count=5,
        temporal_coverage="2025-06-01 to 2025-06-28",
        missingness_summary=eda_summary["missingness_summary"],
        outlier_notes=eda_summary["outlier_notes"],
        preliminary_findings=eda_summary["preliminary_findings"],
        data_schema_tests_passed=True,
    )


def _sample_modeling_result(
    *,
    split_strategy: str = "temporal",
    baseline_mae: float = 2.10,
    best_mae: float = 0.85,
    best_r2: float = 0.78,
    repro: bool = True,
    top_features: list[dict[str, float | str]] | None = None,
) -> ModelingResultArtifact:
    return ModelingResultArtifact(
        project_slug="cortes-frontales-chile",
        split_strategy=split_strategy,  # type: ignore[arg-type]
        train_script_module="src.models.train",
        baseline_metric_value=baseline_mae,
        best_model_name="RidgeLinear",
        best_model_metric_value=best_mae,
        beats_baseline=best_mae < baseline_mae,
        comparisons=[
            ModelComparisonRow(
                model_name="Baseline_Median",
                is_baseline=True,
                primary_metric_name="MAE",
                primary_metric_value=baseline_mae,
                secondary_metrics={"rmse": baseline_mae * 1.2, "r2": 0.0},
            ),
            ModelComparisonRow(
                model_name="RidgeLinear",
                is_baseline=False,
                primary_metric_name="MAE",
                primary_metric_value=best_mae,
                secondary_metrics={"rmse": best_mae * 1.15, "r2": best_r2},
            ),
        ],
        top_features_or_shap=top_features
        or [
            {"feature": "is_meteorologica", "importance": 0.72, "method": "permutation_importance"},
            {"feature": "clientes_afectados", "importance": 0.28, "method": "permutation_importance"},
        ],
        exported_artifacts=[
            "models/best_model.joblib",
            "models/modeling_metrics.json",
            "data/processed/predictions.csv",
        ],
        reproducibility_verified=repro,
    )


def _pure_stdlib_modeling_bundle(
    *,
    split_strategy: str = "temporal",
    beat_baseline: bool = True,
    inject_leakage: bool = False,
    buggy_train: bool = False,
) -> dict[str, Any]:
    """Build a fast stdlib-only ModelingCodeBundle that runs in <0.2s in tests."""
    leak_line = "    _future_peek = [r['clientes_afectados'] for r in rows]\n    # leak marker\n" if inject_leakage else ""
    shift_leak = "class _DummySeries:\n    def shift(self, n): return n\n_s = _DummySeries().shift(-1)\n" if inject_leakage else ""

    build_features_py = f"""\
from __future__ import annotations
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
{shift_leak}

def load_feature_rows() -> tuple[list[dict[str, float]], list[float], list[str]]:
    csv_path = PROJECT_ROOT / "data" / "processed" / "dataset_clean.csv"
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rows.sort(key=lambda r: r["fecha"])
{leak_line}
    X_rows: list[dict[str, float]] = []
    y_vals: list[float] = []
    groups: list[str] = []
    for row in rows:
        X_rows.append({{
            "is_meteorologica": 1.0 if row["causa"] == "meteorologica" else 0.0,
            "clientes_afectados": float(row["clientes_afectados"]),
        }})
        y_vals.append(float(row["duracion_horas"]))
        groups.append(row["comuna"])
    return X_rows, y_vals, groups
"""

    if buggy_train:
        train_py = (
            "def run_training_pipeline():\n"
            "    raise KeyError('nonexistent_column')\n"
            "if __name__ == '__main__':\n"
            "    run_training_pipeline()\n"
            + ("# padding " * 12)
        )
    else:
        r2_override = 0.9996 if inject_leakage else (0.81 if beat_baseline else -0.05)
        best_mae_expr = "0.001" if inject_leakage else ("round(mae_model, 6)" if beat_baseline else "round(mae_base * 1.25, 6)")
        train_py = f"""\
from __future__ import annotations
import csv
import json
import statistics
from pathlib import Path
from src.features.build_features import load_feature_rows

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_training_pipeline() -> dict:
    X_rows, y_vals, _groups = load_feature_rows()
    cutoff = max(5, int(len(y_vals) * 0.7))
    X_train, X_test = X_rows[:cutoff], X_rows[cutoff:]
    y_train, y_test = y_vals[:cutoff], y_vals[cutoff:]

    # Honest baseline: training median
    med = statistics.median(y_train)
    base_preds = [med for _ in y_test]
    mae_base = sum(abs(a - b) for a, b in zip(y_test, base_preds)) / len(y_test)

    # Candidate: group mean by causa (meteorologica vs operativa) fit ONLY on train split
    met_vals = [y for x, y in zip(X_train, y_train) if x["is_meteorologica"] > 0.5]
    op_vals = [y for x, y in zip(X_train, y_train) if x["is_meteorologica"] <= 0.5]
    mean_met = sum(met_vals) / max(len(met_vals), 1)
    mean_op = sum(op_vals) / max(len(op_vals), 1)

    model_preds = [mean_met if x["is_meteorologica"] > 0.5 else mean_op for x in X_test]
    mae_model = sum(abs(a - b) for a, b in zip(y_test, model_preds)) / len(y_test)

    best_mae = {best_mae_expr}
    beats = best_mae < mae_base

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_blob = {{"mean_met": mean_met, "mean_op": mean_op, "median_baseline": med}}
    (models_dir / "best_model.joblib").write_text(json.dumps(artifact_blob, indent=2), encoding="utf-8")

    preds_path = PROJECT_ROOT / "data" / "processed" / "predictions.csv"
    with preds_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["y_true", "y_pred_baseline", "y_pred_model"])
        w.writeheader()
        for yt, yb, ym in zip(y_test, base_preds, model_preds):
            w.writerow({{"y_true": round(yt, 4), "y_pred_baseline": round(yb, 4), "y_pred_model": round(ym, 4)}})

    metrics = {{
        "split_strategy": "{split_strategy}",
        "primary_metric_name": "MAE",
        "higher_is_better": False,
        "baseline_metric_value": round(mae_base, 6),
        "best_model_name": "CauseStratifiedEstimator",
        "best_model_metric_value": best_mae,
        "beats_baseline": beats,
        "target_column": "duracion_horas",
        "sample_size": len(y_vals),
        "n_features": 2,
        "comparisons": [
            {{
                "model_name": "Baseline_TrainMedian",
                "is_baseline": True,
                "primary_metric_name": "MAE",
                "primary_metric_value": round(mae_base, 6),
                "secondary_metrics": {{"r2": 0.0}},
            }},
            {{
                "model_name": "CauseStratifiedEstimator",
                "is_baseline": False,
                "primary_metric_name": "MAE",
                "primary_metric_value": best_mae,
                "secondary_metrics": {{"r2": {r2_override}}},
            }},
        ],
        "top_features_or_shap": [
            {{"feature": "is_meteorologica", "importance": 0.78, "method": "permutation_importance"}},
            {{"feature": "clientes_afectados", "importance": 0.22, "method": "permutation_importance"}},
        ],
        "exported_artifacts": [
            "models/best_model.joblib",
            "models/modeling_metrics.json",
            "data/processed/predictions.csv",
        ],
    }}
    (models_dir / "modeling_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    run_training_pipeline()
"""

    inference_py = """\
from __future__ import annotations
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_model_artifact() -> dict[str, float]:
    return json.loads((PROJECT_ROOT / "models" / "best_model.joblib").read_text(encoding="utf-8"))


def predict_records(records: list[dict[str, float]]) -> list[dict[str, float]]:
    model = load_model_artifact()
    out: list[dict[str, float]] = []
    for rec in records:
        pred = model["mean_met"] if float(rec.get("is_meteorologica", 0.0)) > 0.5 else model["mean_op"]
        out.append({"predicted_duracion_horas": round(pred, 4)})
    return out
"""

    test_py = """\
from __future__ import annotations
import json
import math
from pathlib import Path
from src.features.build_features import load_feature_rows
from src.models.inference import load_model_artifact, predict_records

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_features_exclude_target_and_are_finite():
    X_rows, y_vals, _ = load_feature_rows()
    assert len(X_rows) == len(y_vals) >= 15
    assert all("duracion_horas" not in row for row in X_rows)
    assert all(math.isfinite(v) for row in X_rows for v in row.values())


def test_metrics_json_has_baseline_and_candidate():
    m = json.loads((PROJECT_ROOT / "models" / "modeling_metrics.json").read_text(encoding="utf-8"))
    assert any(row["is_baseline"] for row in m["comparisons"])
    assert any(not row["is_baseline"] for row in m["comparisons"])
    assert math.isfinite(m["baseline_metric_value"])
    assert math.isfinite(m["best_model_metric_value"])


def test_exported_artifacts_exist():
    m = json.loads((PROJECT_ROOT / "models" / "modeling_metrics.json").read_text(encoding="utf-8"))
    for rel in m["exported_artifacts"]:
        assert (PROJECT_ROOT / rel).exists()


def test_inference_roundtrip():
    model = load_model_artifact()
    assert "mean_met" in model
    preds = predict_records([{"is_meteorologica": 1.0, "clientes_afectados": 200.0}])
    assert len(preds) == 1 and preds[0]["predicted_duracion_horas"] > 0


def test_top_features_non_empty_and_no_target():
    m = json.loads((PROJECT_ROOT / "models" / "modeling_metrics.json").read_text(encoding="utf-8"))
    feats = m["top_features_or_shap"]
    assert len(feats) >= 2
    assert all(item["feature"] != "duracion_horas" for item in feats)
"""

    return {
        "build_features_py": build_features_py,
        "train_py": train_py,
        "inference_py": inference_py,
        "test_features_and_model_py": test_py,
        "evaluate_py": "",
        "extra_packages": [],
    }


def _review_narrative_payload(decision: str = "APPROVE_MODEL") -> dict[str, Any]:
    return {
        "decision": decision,
        "additional_leakage_findings": [],
        "baseline_comparison_summary": "Se comparó el modelo candidato contra el baseline de mediana histórica usando el mismo split.",
        "citizen_impact_translation": "Los eventos meteorológicos triplican la duración esperada de reposición eléctrica frente a fallas operativas.",
        "methodology_overview": "Se aplicó validación respetando el orden temporal sin ajuste previo de transformadores sobre el conjunto completo.",
        "limitations": [
            "Muestra acotada a registros públicos disponibles en la ventana analizada.",
            "No incorpora variables de topología interna de redes de distribución.",
        ],
        "ethical_and_data_caveats": [
            "Resultados descriptivos/estimados de apoyo informativo, no reemplazan reportes oficiales SEC."
        ],
        "retry_instructions": (
            "Elimina cualquier shift negativo y ajusta preprocesadores dentro de Pipeline."
            if decision != "APPROVE_MODEL"
            else None
        ),
    }


# =============================================================================
# 1. Metric Direction & AST Anti-Leakage Detector Tests
# =============================================================================


def test_metric_direction_and_beats_baseline_helpers() -> None:
    assert is_higher_better_metric("MAE") is False
    assert is_higher_better_metric("RMSE") is False
    assert is_higher_better_metric("R2") is True
    assert is_higher_better_metric("ROC_AUC") is True

    assert compute_beats_baseline(baseline_value=2.0, best_value=1.5, metric_name="MAE") is True
    assert compute_beats_baseline(baseline_value=2.0, best_value=2.1, metric_name="MAE") is False
    assert compute_beats_baseline(baseline_value=0.65, best_value=0.78, metric_name="ROC_AUC") is True
    assert (
        compute_beats_baseline(
            baseline_value=2.0,
            best_value=1.999,
            metric_name="MAE",
            min_relative_improvement=0.005,
        )
        is False
    )


def test_ast_audit_catches_preprocessing_leakage_negative_shift_and_random_temporal_split(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "leaky_ws"
    (ws / "src" / "features").mkdir(parents=True)
    (ws / "src" / "models").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)

    (ws / "src" / "features" / "build_features.py").write_text(
        """\
from sklearn.datasets import make_regression

def build(df):
    df["future_val"] = df["duracion_horas"].shift(-1)
    X_syn, _ = make_regression(n_samples=50, n_features=3)
    return df, X_syn
""",
        encoding="utf-8",
    )
    (ws / "src" / "models" / "train.py").write_text(
        """\
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def train(X, y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)
    return X_train, X_test
""",
        encoding="utf-8",
    )
    (ws / "tests" / "test_features_and_model.py").write_text(
        "def test_dummy():\n    assert True\n",
        encoding="utf-8",
    )

    spec = _sample_spec(split="temporal")
    mod_res = _sample_modeling_result(split_strategy="temporal")

    report = audit_modeling_workspace(
        workspace_dir=ws,
        problem_spec=spec,
        modeling_result=mod_res,
    )
    codes = {f.code for f in report.findings}
    assert report.leakage_audit_passed is False
    assert "SYNTHETIC_DATA_API" in codes
    assert "NEGATIVE_SHIFT_FUTURE_LEAK" in codes
    assert "PREPROCESSING_FIT_BEFORE_SPLIT" in codes
    assert "TEMPORAL_RANDOM_SPLIT" in codes
    assert "TRIVIAL_ASSERT_TRUE" in codes


def test_ast_audit_catches_missing_group_split_and_passes_clean_pipeline(tmp_path: Path) -> None:
    # Case A: Grouped task using plain KFold without GroupKFold -> flagged
    ws_bad = tmp_path / "bad_group"
    (ws_bad / "src" / "models").mkdir(parents=True)
    (ws_bad / "src" / "models" / "train.py").write_text(
        """\
from sklearn.model_selection import KFold
def run(X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    return list(kf.split(X, y))
""",
        encoding="utf-8",
    )
    rep_bad = audit_modeling_workspace(
        workspace_dir=ws_bad,
        problem_spec=_sample_spec(split="grouped", task_family=DSTaskFamily.SUPERVISED_TABULAR),
        modeling_result=_sample_modeling_result(split_strategy="grouped"),
    )
    assert rep_bad.leakage_audit_passed is False
    assert any(f.code == "MISSING_GROUP_SPLIT" for f in rep_bad.findings)

    # Case B: Clean Pipeline + GroupKFold -> passes cleanly!
    ws_ok = tmp_path / "clean_group"
    (ws_ok / "src" / "features").mkdir(parents=True)
    (ws_ok / "src" / "models").mkdir(parents=True)
    (ws_ok / "tests").mkdir(parents=True)
    (ws_ok / "src" / "features" / "build_features.py").write_text(
        """\
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def make_model_pipeline():
    return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
""",
        encoding="utf-8",
    )
    (ws_ok / "src" / "models" / "train.py").write_text(
        """\
from sklearn.model_selection import GroupKFold
from src.features.build_features import make_model_pipeline

def run(X, y, groups):
    splitter = GroupKFold(n_splits=3)
    pipe = make_model_pipeline()
    for tr, te in splitter.split(X, y, groups):
        pipe.fit(X[tr], y[tr])
""",
        encoding="utf-8",
    )
    (ws_ok / "tests" / "test_features_and_model.py").write_text(
        "def test_metric_positive():\n    assert 2 > 1\n",
        encoding="utf-8",
    )
    rep_ok = audit_modeling_workspace(
        workspace_dir=ws_ok,
        problem_spec=_sample_spec(split="grouped", task_family=DSTaskFamily.SUPERVISED_TABULAR),
        modeling_result=_sample_modeling_result(split_strategy="grouped"),
    )
    assert rep_ok.leakage_audit_passed is True
    assert rep_ok.baseline_gate_passed is True
    assert rep_ok.findings == []


# =============================================================================
# 2. Numerical Audit & Hard Policy Overrides in SkepticalSeniorReviewerAgent
# =============================================================================


def test_reviewer_overrides_optimistic_llm_on_suspicious_r2_and_target_leak(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path, max_review_retries=2)
    spec = _sample_spec(split="temporal")
    ws = settings.workspaces_dir / spec.project_slug
    eda = _sample_eda_report(ws)
    (ws / "models").mkdir(parents=True, exist_ok=True)
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps({"target_column": "duracion_horas", "higher_is_better": False}),
        encoding="utf-8",
    )

    # Suspicious R2 = 0.9992 AND target column appears in top_features_or_shap!
    suspicious_res = _sample_modeling_result(
        best_r2=0.9992,
        top_features=[
            {"feature": "duracion_horas", "importance": 0.99, "method": "permutation_importance"},
            {"feature": "clientes_afectados", "importance": 0.01, "method": "permutation_importance"},
        ],
    )

    # Scripted LLM mistakenly tries to APPROVE_MODEL -> deterministic policy MUST override!
    router = _ScriptedRouter(settings, responses=[_review_narrative_payload("APPROVE_MODEL")])
    run_dir = tmp_path / "runs" / "r_rev_leak"
    ctx = AgentContext(
        run_id="r_rev_leak",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        settings=settings,
        router=router,
        checkpoint=RunCheckpoint(run_id="r_rev_leak"),
    )

    card, card_path = SkepticalSeniorReviewerAgent(ctx).run(
        problem_spec=spec,
        eda_report=eda,
        modeling_result=suspicious_res,
        workspace_dir=ws,
        modeling_attempt=1,
    )
    assert card_path.exists()
    assert card.leakage_audit_passed is False
    assert card.decision == ReviewerDecision.RETRY_MODELING
    assert any("SUSPICIOUS_PERFECT_METRIC" in f for f in card.leakage_findings)
    assert any("TARGET_IN_TOP_FEATURES" in f for f in card.leakage_findings)
    assert (ws / "docs" / "MODEL_CARD.md").exists()


def test_reviewer_enforces_pivot_when_baseline_not_beaten_and_retries_exhausted(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path, max_review_retries=2)
    spec = _sample_spec(split="temporal")
    ws = settings.workspaces_dir / spec.project_slug
    eda = _sample_eda_report(ws)

    # Candidate MAE (2.40) is WORSE than baseline MAE (2.10), no leakage
    weak_res = _sample_modeling_result(baseline_mae=2.10, best_mae=2.40, best_r2=-0.05)

    # Attempt 1 -> RETRY_MODELING; Attempt 3 (retries exhausted) -> PIVOT_TO_STATISTICAL_INSIGHT
    router = _ScriptedRouter(
        settings,
        responses=[
            _review_narrative_payload("APPROVE_MODEL"),
            _review_narrative_payload("APPROVE_MODEL"),
        ],
    )
    run_dir = tmp_path / "runs" / "r_rev_base"
    ctx = AgentContext(
        run_id="r_rev_base",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        settings=settings,
        router=router,
        checkpoint=RunCheckpoint(run_id="r_rev_base"),
    )
    reviewer = SkepticalSeniorReviewerAgent(ctx)

    card_1, _ = reviewer.run(
        problem_spec=spec,
        eda_report=eda,
        modeling_result=weak_res,
        workspace_dir=ws,
        modeling_attempt=1,
    )
    assert card_1.leakage_audit_passed is True
    assert card_1.decision == ReviewerDecision.RETRY_MODELING

    card_3, _ = reviewer.run(
        problem_spec=spec,
        eda_report=eda,
        modeling_result=weak_res,
        workspace_dir=ws,
        modeling_attempt=3,
    )
    assert card_3.leakage_audit_passed is True
    assert card_3.decision == ReviewerDecision.PIVOT_TO_STATISTICAL_INSIGHT


def test_reviewer_honors_explicit_pivot_with_llm_caveats_on_first_attempt(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path, max_review_retries=2)
    spec = _sample_spec(split="temporal")
    ws = settings.workspaces_dir / spec.project_slug
    eda = _sample_eda_report(ws)
    weak_res = _sample_modeling_result(baseline_mae=2.10, best_mae=3.50, best_r2=-0.20)

    pivot_payload = _review_narrative_payload("PIVOT_TO_STATISTICAL_INSIGHT")
    pivot_payload["additional_leakage_findings"] = [
        "La variable anual contemporánea impide predicción operativa real; conviene pivote descriptivo."
    ]
    pivot_payload["retry_instructions"] = None

    router = _ScriptedRouter(settings, responses=[pivot_payload])
    run_dir = tmp_path / "runs" / "r_rev_pivot_honor"
    ctx = AgentContext(
        run_id="r_rev_pivot_honor",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        settings=settings,
        router=router,
        checkpoint=RunCheckpoint(run_id="r_rev_pivot_honor"),
    )
    card, _ = SkepticalSeniorReviewerAgent(ctx).run(
        problem_spec=spec,
        eda_report=eda,
        modeling_result=weak_res,
        workspace_dir=ws,
        modeling_attempt=1,
    )
    assert card.decision == ReviewerDecision.PIVOT_TO_STATISTICAL_INSIGHT
    assert card.retry_instructions is not None and len(card.retry_instructions) > 20

    # Once already_pivoted=True with clean descriptive_inference and leakage_audit_passed=True,
    # a repeated PIVOT verdict normalizes cleanly to APPROVE_MODEL
    pivot_repeat = _review_narrative_payload("PIVOT_TO_STATISTICAL_INSIGHT")
    router_repeat = _ScriptedRouter(settings, responses=[pivot_repeat])
    ctx_repeat = AgentContext(
        run_id="r_rev_pivot_approve",
        run_dir=tmp_path / "runs" / "r_rev_pivot_approve",
        artifacts_dir=tmp_path / "runs" / "r_rev_pivot_approve" / "artifacts",
        settings=settings,
        router=router_repeat,
        checkpoint=RunCheckpoint(run_id="r_rev_pivot_approve"),
    )
    desc_res = _sample_modeling_result(
        split_strategy="descriptive_inference",
        baseline_mae=6.56,
        best_mae=5.40,
        best_r2=0.23,
    )
    card_done, _ = SkepticalSeniorReviewerAgent(ctx_repeat).run(
        problem_spec=spec,
        eda_report=eda,
        modeling_result=desc_res,
        workspace_dir=ws,
        modeling_attempt=2,
        already_pivoted=True,
    )
    assert card_done.decision == ReviewerDecision.APPROVE_MODEL
    assert card_done.leakage_audit_passed is True
    assert card_done.retry_instructions is None


# =============================================================================
# 3. Agent 4 (FeatureAndModelingAgent): self-heal + reproducibility verification
# =============================================================================


def test_feature_and_modeling_agent_self_heals_and_verifies_reproducibility(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    spec = _sample_spec(split="temporal")
    ws = settings.workspaces_dir / spec.project_slug
    eda = _sample_eda_report(ws, rows=30)

    # First call fails with invalid ModelingPlan schema; agent degrades cleanly to deterministic ModelingPlan
    # and verifies reproducibility across two clean subprocess runs.
    router = _ScriptedRouter(
        settings,
        responses=[
            {
                "target_column": "duracion_horas",
                "date_column": "fecha",
                "group_column": "comuna",
                "feature_columns": ["comuna", "causa", "clientes_afectados"],
                "task_type": "regression",
                "split_strategy": "temporal",
                "primary_metric": "MAE",
                "use_target_lags": False,
                "candidate_models": ["ridge", "random_forest"],
                "rationale": "Modelar duración de cortes con variables operativas reales.",
            }
        ],
    )
    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))
    run_dir = tmp_path / "runs" / "r_model"
    ctx = AgentContext(
        run_id="r_model",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        settings=settings,
        router=router,
        checkpoint=RunCheckpoint(run_id="r_model"),
    )

    result, artifact_path = FeatureAndModelingAgent(ctx).run(
        problem_spec=spec,
        eda_report=eda,
        workspace_dir=ws,
        code_runner=runner,
        install_deps=False,
    )
    assert artifact_path.exists()
    assert result.reproducibility_verified is True
    assert result.beats_baseline is True
    assert result.best_model_metric_value < result.baseline_metric_value
    assert len(result.comparisons) >= 2
    assert len(result.top_features_or_shap) >= 2
    assert (ws / "models" / "best_model.joblib").exists()
    assert (ws / "models" / "04_modeling_plan.json").exists()
    assert (ws / "data" / "processed" / "predictions.csv").exists()


# =============================================================================
# 4. Orchestrator Layer 3 Integration: Retry on Leakage & Pivot on Weak Baseline
# =============================================================================


def _prep_bundle_and_narrative(csv_filename: str = "cortes.csv") -> tuple[dict[str, Any], dict[str, Any]]:
    cleaning_plan = {
        "primary_file": f"data/raw/{csv_filename}",
        "combine_strategy": "single_primary",
        "secondary_files": [],
        "rename_columns": {},
        "drop_columns": [],
        "derived_columns": [],
        "rationale": "Limpieza determinista del archivo oficial SEC.",
    }
    dict_narrative = {
        "dataset_overview": "Dataset limpio de interrupciones eléctricas reales.",
        "cleaning_decisions": ["Parseo determinista en snake_case."],
        "column_docs": [
            {
                "name": "duracion_horas",
                "description": "Duración del corte en horas.",
                "unit_or_format": "horas",
                "source_and_transformation": "Fuente pública SEC.",
            }
        ],
        "preliminary_findings": [
            "Los eventos meteorológicos superan la mediana operativa.",
            "Cobertura sin valores faltantes en columnas clave.",
        ],
        "outlier_notes": ["Sin anomalías extremas."],
    }
    return cleaning_plan, dict_narrative


def _sample_semicolon_csv(rows: int = 30) -> bytes:
    lines = ["fecha;comuna;causa;clientes_afectados;duracion_horas"]
    for i in range(rows):
        causa = "meteorologica" if i % 2 == 0 else "operativa"
        clientes = 100 + i * 15
        dur = round((5.5 if causa == "meteorologica" else 1.8) + 0.005 * clientes + (i % 3) * 0.2, 2)
        lines.append(f"2025-06-{(i % 28) + 1:02d};Comuna_{i % 5};{causa};{clientes};{dur}")
    return "\n".join(lines).encode("utf-8")


@respx.mock
def test_engine_layer3_retries_on_leakage_then_approves_with_model_card(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path, max_review_retries=2)
    csv_url = "https://datos.gob.cl/sec/cortes.csv"
    respx.get(csv_url).mock(
        return_value=httpx.Response(
            200,
            content=_sample_semicolon_csv(30),
            headers={"content-type": "text/csv"},
        )
    )

    triage_payload = {
        "selected_primary_dnr_id": "2026-12-12-001",
        "ranked_candidates": [
            {
                "dnr_id": "2026-12-12-001",
                "topic": "Cortes de luz",
                "scores": {"community_impact": 9.0, "ds_rigor": 8.5, "open_data_viability": 8.5},
                "is_pure_rule_calculator": False,
                "proposed_ds_angle": "Modelar severidad comunal de cortes eléctricos ante frentes.",
                "candidate_open_data_sources": ["datos.gob.cl"],
                "rationale": "Alto impacto ciudadano y datos públicos verificables.",
                "risks": [],
            }
        ],
        "editorial_summary": "Oportunidad principal seleccionada con alto rigor DS.",
    }
    spec = _sample_spec(split="temporal")
    prep_bundle, dict_narrative = _prep_bundle_and_narrative("ckan_sec_cortes.csv")

    clean_modeling_plan = {
        "target_column": "duracion_horas",
        "date_column": "fecha",
        "group_column": "comuna",
        "feature_columns": ["comuna", "causa", "clientes_afectados"],
        "task_type": "regression",
        "split_strategy": "temporal",
        "primary_metric": "MAE",
        "use_target_lags": False,
        "candidate_models": ["ridge", "random_forest"],
        "rationale": "Modelar duración de cortes con variables reales sin leakage.",
    }
    router = _ScriptedRouter(
        settings,
        responses=[
            triage_payload,
            spec.model_dump(mode="json"),
            {
                "ckan_queries": ["cortes electricos"],
                "mindicador_indicators": [],
                "owid_queries": [],
                "world_bank_codes": [],
                "hf_queries": [],
                "search_rationale": "Buscar cortes SEC.",
            },
            {
                "selected_candidate_ids": ["ckan:sec:cortes"],
                "selection_notes": "Dataset oficial SEC.",
            },
            prep_bundle,
            dict_narrative,
            # Modeling attempt 1 (we inject a leaky train.py on attempt 1 below to exercise the retry gate)
            clean_modeling_plan,
            # Reviewer attempt 1 is 100% deterministic (0 LLM calls) -> forces RETRY_MODELING!
            # Modeling attempt 2: clean spec-driven pipeline beating baseline
            clean_modeling_plan,
            # Reviewer attempt 2 (terminal approval): calls LLM once for MODEL_CARD.md prose
            _review_narrative_payload("APPROVE_MODEL"),
        ],
    )
    toolkit = _StubToolkit(
        [
            OpenDataCandidate(
                candidate_id="ckan:sec:cortes",
                source_portal="datos_gob_cl",
                title="Cortes SEC",
                download_url=csv_url,
                format_hint="CSV",
                organization="SEC",
            )
        ]
    )

    # Inject a leaky AST artifact on iteration 1 to prove ForgeEngine + SkepticalSeniorReviewerAgent retry cleanly
    orig_modeler_run = FeatureAndModelingAgent.run

    def _inject_leak_on_iter1(self_agent, *args, **kwargs):
        res_art, art_path = orig_modeler_run(self_agent, *args, **kwargs)
        if kwargs.get("iteration", 1) == 1:
            ws_dir = kwargs["workspace_dir"]
            train_fp = ws_dir / "src" / "models" / "train.py"
            train_fp.write_text(
                train_fp.read_text(encoding="utf-8") + "\n# simulated leak\n_future = df['duracion_horas'].shift(-1)\n",
                encoding="utf-8",
            )
        return res_art, art_path

    FeatureAndModelingAgent.run = _inject_leak_on_iter1  # type: ignore[method-assign]
    try:
        engine = ForgeEngine(
            settings,
            router=router,
            dnr_bridge=DNRBridge(settings),
            open_data_toolkit=toolkit,
            install_sandbox_deps=False,
            code_runner_factory=lambda ws: SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws)),
        )
        res = engine.run(
            window_days=7,
            stop_after=PipelinePhase.VALIDATION,
            dry_run=True,
            reference_time_utc=datetime(2026, 12, 15, 4, 0, tzinfo=UTC),
        )
    finally:
        FeatureAndModelingAgent.run = orig_modeler_run  # type: ignore[method-assign]

    assert res.checkpoint.status == RunStatus.STOPPED_EARLY
    assert res.checkpoint.modeling_iterations == 2
    assert res.checkpoint.pivoted_to_statistical_insight is False
    assert PipelinePhase.MODELING in res.checkpoint.completed_phases
    assert PipelinePhase.VALIDATION in res.checkpoint.completed_phases
    assert res.modeling_result is not None and res.modeling_result.reproducibility_verified is True
    assert res.validation_card is not None
    assert res.validation_card.decision == ReviewerDecision.APPROVE_MODEL
    assert res.validation_card.leakage_audit_passed is True
    assert res.workspace_dir is not None
    model_card = res.workspace_dir / "docs" / "MODEL_CARD.md"
    assert model_card.exists()
    card_text = model_card.read_text(encoding="utf-8")
    assert "Baseline Honesto" in card_text
    assert "APPROVE_MODEL" in card_text


@respx.mock
def test_engine_layer3_pivots_to_statistical_insight_when_ml_cannot_beat_baseline(
    tmp_path: Path,
) -> None:
    # max_review_retries=0 so weak baseline triggers immediate PIVOT_TO_STATISTICAL_INSIGHT
    settings = _test_settings(tmp_path, max_review_retries=0)
    csv_url = "https://datos.gob.cl/sec/cortes.csv"
    respx.get(csv_url).mock(
        return_value=httpx.Response(
            200,
            content=_sample_semicolon_csv(30),
            headers={"content-type": "text/csv"},
        )
    )

    triage_payload = {
        "selected_primary_dnr_id": "2026-12-12-001",
        "ranked_candidates": [
            {
                "dnr_id": "2026-12-12-001",
                "topic": "Cortes de luz",
                "scores": {"community_impact": 9.0, "ds_rigor": 8.5, "open_data_viability": 8.5},
                "is_pure_rule_calculator": False,
                "proposed_ds_angle": "Analizar severidad comunal de cortes eléctricos.",
                "candidate_open_data_sources": ["datos.gob.cl"],
                "rationale": "Alto impacto ciudadano.",
                "risks": [],
            }
        ],
        "editorial_summary": "Oportunidad principal seleccionada.",
    }
    spec = _sample_spec(split="temporal")
    prep_bundle, dict_narrative = _prep_bundle_and_narrative("ckan_sec_cortes.csv")

    weak_plan = {
        "target_column": "duracion_horas",
        "date_column": "fecha",
        "feature_columns": ["comuna"],
        "task_type": "regression",
        "split_strategy": "temporal",
        "primary_metric": "MAE",
        "use_target_lags": False,
        "candidate_models": ["ridge"],
        "rationale": "Intento predictivo inicial.",
    }
    pivot_plan = {
        "target_column": "duracion_horas",
        "date_column": "fecha",
        "feature_columns": ["comuna", "causa", "clientes_afectados"],
        "task_type": "descriptive_inference",
        "split_strategy": "descriptive_inference",
        "primary_metric": "MAE",
        "use_target_lags": False,
        "candidate_models": ["ols_inference", "ridge"],
        "rationale": "Análisis descriptivo/econométrico transparente tras pivote.",
    }
    router = _ScriptedRouter(
        settings,
        responses=[
            triage_payload,
            spec.model_dump(mode="json"),
            {
                "ckan_queries": ["cortes electricos"],
                "mindicador_indicators": [],
                "owid_queries": [],
                "world_bank_codes": [],
                "hf_queries": [],
                "search_rationale": "Buscar cortes SEC.",
            },
            {
                "selected_candidate_ids": ["ckan:sec:cortes"],
                "selection_notes": "Dataset oficial SEC.",
            },
            prep_bundle,
            dict_narrative,
            # Attempt 1: Clean predictive model (we mark weak baseline on iter 1 to test deterministic pivot)
            weak_plan,
            # Reviewer 1 is 100% deterministic (0 LLM calls) -> enforces PIVOT_TO_STATISTICAL_INSIGHT
            # Attempt 2 (Pivot mode): Honest descriptive_inference analysis
            pivot_plan,
            # Reviewer 2 (terminal approval): calls LLM once for MODEL_CARD.md prose
            _review_narrative_payload("APPROVE_MODEL"),
        ],
    )
    toolkit = _StubToolkit(
        [
            OpenDataCandidate(
                candidate_id="ckan:sec:cortes",
                source_portal="datos_gob_cl",
                title="Cortes SEC",
                download_url=csv_url,
                format_hint="CSV",
                organization="SEC",
            )
        ]
    )

    orig_modeler_run = FeatureAndModelingAgent.run

    def _force_weak_baseline_iter1(self_agent, *args, **kwargs):
        res_art, art_path = orig_modeler_run(self_agent, *args, **kwargs)
        if kwargs.get("iteration", 1) == 1:
            weak_art = res_art.model_copy(
                update={
                    "beats_baseline": False,
                    "best_model_metric_value": round(res_art.baseline_metric_value * 1.15, 6),
                }
            )
            return weak_art, art_path
        return res_art, art_path

    FeatureAndModelingAgent.run = _force_weak_baseline_iter1  # type: ignore[method-assign]
    try:
        engine = ForgeEngine(
            settings,
            router=router,
            dnr_bridge=DNRBridge(settings),
            open_data_toolkit=toolkit,
            install_sandbox_deps=False,
            code_runner_factory=lambda ws: SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws)),
        )
        res = engine.run(
            window_days=7,
            stop_after=PipelinePhase.VALIDATION,
            dry_run=True,
            reference_time_utc=datetime(2026, 12, 15, 4, 0, tzinfo=UTC),
        )
    finally:
        FeatureAndModelingAgent.run = orig_modeler_run  # type: ignore[method-assign]

    assert res.checkpoint.status == RunStatus.STOPPED_EARLY
    assert res.checkpoint.pivoted_to_statistical_insight is True
    assert res.checkpoint.modeling_iterations == 2
    assert res.modeling_result is not None
    assert res.modeling_result.split_strategy == "descriptive_inference"
    assert res.validation_card is not None
    assert res.validation_card.decision == ReviewerDecision.APPROVE_MODEL
    assert res.validation_card.leakage_audit_passed is True
    assert res.workspace_dir is not None
    card_text = (res.workspace_dir / "docs" / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "Pivote honesto a Inferencia Estadística / Descriptiva" in card_text


# =============================================================================
# 5. Target-Component Leakage Blocking (Deterministic + LLM Semantic Policy)
# =============================================================================


def test_audit_blocks_bono_marzo_target_component_leakage_n_hombres_plus_proporcion_mujeres(
    tmp_path: Path,
) -> None:
    """Reproduces bono-marzo-2027-forecast-cobertura: n_hombres + proporcion_mujeres -> total_beneficiarios."""
    ws = tmp_path / "bono_marzo_leak"
    (ws / "data" / "processed").mkdir(parents=True)
    (ws / "models").mkdir(parents=True)
    (ws / "src" / "features").mkdir(parents=True)
    (ws / "src" / "models").mkdir(parents=True)
    (ws / "src" / "features" / "build_features.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "src" / "models" / "train.py").write_text("y = 1\n", encoding="utf-8")

    # Varying gender shares (0.28..0.76) so univariate r(n_hombres, total) < 0.90 (passes univariate check!)
    # yet total_beneficiarios = n_hombres / (1 - proporcion_mujeres) and n_mujeres = total - n_hombres.
    rows = ["anio,codigo_region,region,poblacion_objetivo,n_hombres,n_mujeres,proporcion_mujeres,total_beneficiarios"]
    for i in range(40):
        total = 1000 + (i % 10) * 450 + (i // 10) * 300
        prop_m = round(0.28 + ((i * 7) % 13) * 0.04, 4)
        n_m = round(total * prop_m, 2)
        n_h = round(total - n_m, 2)
        pob_obj = round(total * (1.4 + (i % 5) * 0.25) + 500, 1)
        rows.append(f"{2020 + (i % 5)},{(i % 16) + 1},Region_{i % 16},{pob_obj},{n_h},{n_m},{prop_m},{total}")
    (ws / "data" / "processed" / "dataset_clean.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    spec = _sample_spec(split="grouped", task_family=DSTaskFamily.SUPERVISED_TABULAR)

    # Case A: n_hombres + proporcion_mujeres -> total_beneficiarios (proportion-complement identity)
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps(
            {
                "target_column": "total_beneficiarios",
                "higher_is_better": False,
                "feature_names": ["poblacion_objetivo", "n_hombres", "proporcion_mujeres"],
            }
        ),
        encoding="utf-8",
    )
    mod_prop = _sample_modeling_result(
        split_strategy="grouped",
        baseline_mae=850.0,
        best_mae=120.0,
        best_r2=0.94,
        top_features=[
            {"feature": "n_hombres", "importance": 0.78, "method": "permutation_importance"},
            {"feature": "proporcion_mujeres", "importance": 0.19, "method": "permutation_importance"},
            {"feature": "poblacion_objetivo", "importance": 0.03, "method": "permutation_importance"},
        ],
    )
    audit_prop = audit_modeling_workspace(
        workspace_dir=ws,
        problem_spec=spec,
        modeling_result=mod_prop,
    )
    assert audit_prop.leakage_audit_passed is False
    comp_findings = [f for f in audit_prop.critical_findings if f.code == "TARGET_COMPONENT_LEAKAGE"]
    assert comp_findings, audit_prop.findings
    assert any("n_hombres" in f.message and "proporcion_mujeres" in f.message for f in comp_findings)

    # Case B: n_hombres + n_mujeres -> total_beneficiarios (exact additive decomposition)
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps(
            {
                "target_column": "total_beneficiarios",
                "higher_is_better": False,
                "feature_names": ["n_hombres", "n_mujeres"],
            }
        ),
        encoding="utf-8",
    )
    mod_add = _sample_modeling_result(
        split_strategy="grouped",
        baseline_mae=850.0,
        best_mae=15.0,
        best_r2=0.99,
        top_features=[
            {"feature": "n_hombres", "importance": 0.52, "method": "permutation_importance"},
            {"feature": "n_mujeres", "importance": 0.48, "method": "permutation_importance"},
        ],
    )
    audit_add = audit_modeling_workspace(
        workspace_dir=ws,
        problem_spec=spec,
        modeling_result=mod_add,
    )
    assert audit_add.leakage_audit_passed is False
    assert any(f.code == "TARGET_COMPONENT_LEAKAGE" for f in audit_add.critical_findings)

    # Case C: n_hombres + proporcion_mujeres -> n_mujeres (proportion odds identity)
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps(
            {
                "target_column": "n_mujeres",
                "higher_is_better": False,
                "feature_names": ["n_hombres", "proporcion_mujeres"],
            }
        ),
        encoding="utf-8",
    )
    audit_odds = audit_modeling_workspace(
        workspace_dir=ws,
        problem_spec=spec,
        modeling_result=mod_prop,
    )
    assert audit_odds.leakage_audit_passed is False
    assert any(f.code == "TARGET_COMPONENT_LEAKAGE" for f in audit_odds.critical_findings)

    # Case D: Clean exogenous-only model (poblacion_objetivo + anio) -> NO false positive!
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps(
            {
                "target_column": "total_beneficiarios",
                "higher_is_better": False,
                "feature_names": ["anio", "poblacion_objetivo"],
            }
        ),
        encoding="utf-8",
    )
    mod_clean = _sample_modeling_result(
        split_strategy="grouped",
        baseline_mae=850.0,
        best_mae=420.0,
        best_r2=0.72,
        top_features=[
            {"feature": "poblacion_objetivo", "importance": 0.85, "method": "permutation_importance"},
            {"feature": "anio", "importance": 0.15, "method": "permutation_importance"},
        ],
    )
    audit_clean = audit_modeling_workspace(
        workspace_dir=ws,
        problem_spec=spec,
        modeling_result=mod_clean,
    )
    assert audit_clean.leakage_audit_passed is True
    assert not any(f.code == "TARGET_COMPONENT_LEAKAGE" for f in audit_clean.findings)


def test_reviewer_enforces_llm_semantic_leakage_block_even_when_deterministic_passes(
    tmp_path: Path,
) -> None:
    """When deterministic checks pass, LLM-detected semantic target-component leakage MUST block approval."""
    settings = _test_settings(tmp_path, max_review_retries=2)
    spec = _sample_spec(split="temporal")
    ws = settings.workspaces_dir / spec.project_slug
    eda = _sample_eda_report(ws)
    (ws / "models").mkdir(parents=True, exist_ok=True)
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps({"target_column": "duracion_horas", "higher_is_better": False}),
        encoding="utf-8",
    )
    good_res = _sample_modeling_result(baseline_mae=2.10, best_mae=0.85, best_r2=0.78)

    # Even if LLM mistakenly leaves decision=APPROVE_MODEL while listing concrete leakage in
    # additional_leakage_findings, Agent 5 MUST block and return RETRY_MODELING with leakage_audit_passed=False.
    leaky_llm_payload = _review_narrative_payload("APPROVE_MODEL")
    leaky_llm_payload["additional_leakage_findings"] = [
        "Las columnas `n_hombres` y `proporcion_mujeres` son componentes contemporáneos del target y causan data leakage."
    ]
    leaky_llm_payload["retry_instructions"] = (
        "Excluye `n_hombres` y `proporcion_mujeres` en `exclude_columns` y reentrena con variables exógenas."
    )

    # Test 1: Predictive mode, attempt 1 -> RETRY_MODELING + leakage_audit_passed=False
    router1 = _ScriptedRouter(settings, responses=[leaky_llm_payload])
    run_dir1 = tmp_path / "runs" / "r_sem_leak_1"
    ctx1 = AgentContext(
        run_id="r_sem_leak_1",
        run_dir=run_dir1,
        artifacts_dir=run_dir1 / "artifacts",
        settings=settings,
        router=router1,
        checkpoint=RunCheckpoint(run_id="r_sem_leak_1"),
    )
    card1, _ = SkepticalSeniorReviewerAgent(ctx1).run(
        problem_spec=spec,
        eda_report=eda,
        modeling_result=good_res,
        workspace_dir=ws,
        modeling_attempt=1,
    )
    assert card1.decision == ReviewerDecision.RETRY_MODELING
    assert card1.leakage_audit_passed is False
    assert card1.retry_instructions is not None and "n_hombres" in card1.retry_instructions

    # Test 2: Already pivoted (descriptive_inference) + retries exhausted -> STILL blocked (RETRY_MODELING, False)
    desc_res = _sample_modeling_result(
        split_strategy="descriptive_inference",
        baseline_mae=2.10,
        best_mae=0.85,
        best_r2=0.78,
    )
    router2 = _ScriptedRouter(settings, responses=[leaky_llm_payload])
    run_dir2 = tmp_path / "runs" / "r_sem_leak_2"
    ctx2 = AgentContext(
        run_id="r_sem_leak_2",
        run_dir=run_dir2,
        artifacts_dir=run_dir2 / "artifacts",
        settings=settings,
        router=router2,
        checkpoint=RunCheckpoint(run_id="r_sem_leak_2"),
    )
    card2, _ = SkepticalSeniorReviewerAgent(ctx2).run(
        problem_spec=spec,
        eda_report=eda,
        modeling_result=desc_res,
        workspace_dir=ws,
        modeling_attempt=3,
        already_pivoted=True,
    )
    assert card2.decision == ReviewerDecision.RETRY_MODELING
    assert card2.leakage_audit_passed is False


def test_audit_blocks_high_cardinality_geo_id_code_feature_and_modeler_drops_it(
    tmp_path: Path,
) -> None:
    """High-cardinality row-unique geo code `codigo_comuna` must be flagged by Agent 5 and dropped by Agent 4."""
    from dnr_ds_forge.agents.feature_modeler import ModelingPlan, _sanitize_modeling_plan

    ws = tmp_path / "geo_id_ws"
    (ws / "data" / "processed").mkdir(parents=True)
    (ws / "models").mkdir(parents=True)
    (ws / "src" / "features").mkdir(parents=True)
    (ws / "src" / "models").mkdir(parents=True)
    (ws / "src" / "features" / "build_features.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "src" / "models" / "train.py").write_text("y = 1\n", encoding="utf-8")

    rows = ["region,codigo_comuna,monto_por_beneficiario"]
    for i in range(40):
        rows.append(f"{(i % 16) + 1},{1101 + i},{110.0 + (i % 7) * 4.5}")
    (ws / "data" / "processed" / "dataset_clean.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps(
            {
                "target_column": "monto_por_beneficiario",
                "higher_is_better": False,
                "feature_names": ["region", "codigo_comuna"],
            }
        ),
        encoding="utf-8",
    )

    spec = _sample_spec(split="descriptive_inference", task_family=DSTaskFamily.STATISTICAL_OR_ECONOMETRIC_INFERENCE)
    mod_res = _sample_modeling_result(
        split_strategy="descriptive_inference",
        baseline_mae=6.49,
        best_mae=6.55,
        best_r2=0.0001,
        top_features=[
            {"feature": "codigo_comuna", "importance": 1.40, "method": "standardized_ols_coef"},
            {"feature": "region", "importance": 1.32, "method": "standardized_ols_coef"},
        ],
    )
    audit = audit_modeling_workspace(workspace_dir=ws, problem_spec=spec, modeling_result=mod_res)
    assert audit.leakage_audit_passed is False
    assert any(f.code == "HIGH_CARDINALITY_ID_CODE_FEATURE" for f in audit.critical_findings)

    # Verify Agent 4's _sanitize_modeling_plan drops high-cardinality `codigo_comuna` while keeping `region`
    preview = {
        "row_count": 40,
        "column_names": ["region", "codigo_comuna", "monto_por_beneficiario"],
        "columns_stats": [
            {"name": "region", "dtype": "float64", "n_unique": 16},
            {"name": "codigo_comuna", "dtype": "float64", "n_unique": 40},
            {"name": "monto_por_beneficiario", "dtype": "float64", "n_unique": 7},
        ],
        "sample_rows": [{"region": "1", "codigo_comuna": "1101", "monto_por_beneficiario": "110.0"}],
    }
    raw_plan = ModelingPlan(
        target_column="monto_por_beneficiario",
        feature_columns=["region", "codigo_comuna"],
        task_type="descriptive_inference",
        split_strategy="descriptive_inference",
    )
    sanitized = _sanitize_modeling_plan(
        plan=raw_plan,
        problem_spec=spec,
        dataset_preview=preview,
        effective_split="descriptive_inference",
        pivot_to_statistical_insight=True,
    )
    assert "codigo_comuna" not in sanitized.feature_columns
    assert "codigo_comuna" in sanitized.exclude_columns
    assert "region" in sanitized.feature_columns


def test_p0_signal_gate_blocks_zero_signal_descriptive_and_synthetic_index_features(
    tmp_path: Path,
) -> None:
    """P0-2 & P0-3: Block zero-signal descriptive_inference, row_order_index-only models, and fix classification inference."""
    from dnr_ds_forge.agents.feature_modeler import _infer_default_modeling_plan

    ws = tmp_path / "zero_signal_ws"
    (ws / "data" / "processed").mkdir(parents=True)
    (ws / "models").mkdir(parents=True)
    (ws / "src" / "features").mkdir(parents=True)
    (ws / "src" / "models").mkdir(parents=True)
    (ws / "src" / "features" / "build_features.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "src" / "models" / "train.py").write_text("y = 1\n", encoding="utf-8")
    (ws / "data" / "processed" / "dataset_clean.csv").write_text(
        "region,monto_por_beneficiario\n"
        + "\n".join(f"{(i % 16) + 1},{120.0 + (i % 5)}" for i in range(30))
        + "\n",
        encoding="utf-8",
    )

    # Case 1: Vacuous descriptive_inference (beats_baseline=False, OOS R²=0.0001, in_sample_r2=0.009, p=0.32)
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps(
            {
                "target_column": "monto_por_beneficiario",
                "higher_is_better": False,
                "feature_names": ["region"],
                "statistical_inference": {
                    "method": "standardized_ols_inference",
                    "in_sample_r2": 0.0094,
                    "n_obs": 344,
                    "coefficients": [{"feature": "region", "standardized_beta": 0.1, "p_value": 0.32}],
                },
            }
        ),
        encoding="utf-8",
    )
    spec = _sample_spec(split="descriptive_inference", task_family=DSTaskFamily.STATISTICAL_OR_ECONOMETRIC_INFERENCE)
    vacuous_res = _sample_modeling_result(
        split_strategy="descriptive_inference",
        baseline_mae=6.49,
        best_mae=6.55,
        best_r2=0.0001,
        top_features=[{"feature": "region", "importance": 0.1, "method": "standardized_ols_coef"}],
    )
    audit_sig = audit_modeling_workspace(workspace_dir=ws, problem_spec=spec, modeling_result=vacuous_res)
    assert audit_sig.leakage_audit_passed is False
    assert any(f.code == "NO_STATISTICAL_SIGNAL" for f in audit_sig.critical_findings)

    # Case 2: Synthetic index-only features (`row_order_index`)
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps(
            {
                "target_column": "monto_por_beneficiario",
                "higher_is_better": False,
                "feature_names": ["row_order_index"],
            }
        ),
        encoding="utf-8",
    )
    idx_res = _sample_modeling_result(
        split_strategy="descriptive_inference",
        baseline_mae=6.49,
        best_mae=6.20,
        best_r2=0.10,
        top_features=[{"feature": "row_order_index", "importance": 0.2, "method": "standardized_ols_coef"}],
    )
    audit_idx = audit_modeling_workspace(workspace_dir=ws, problem_spec=spec, modeling_result=idx_res)
    assert audit_idx.leakage_audit_passed is False
    assert any(f.code == "NO_SUBSTANTIVE_FEATURES" for f in audit_idx.critical_findings)

    # Case 3 (P0-3): SUPERVISED_TABULAR with F1_macro infers classification cleanly (fixed dead enum check)
    cls_spec = _sample_spec(split="stratified", task_family=DSTaskFamily.SUPERVISED_TABULAR).model_copy(
        update={
            "primary_ds_metric": "F1_macro",
            "title": "Clasificación de Riesgo Operativo por Comuna",
            "executive_question": "¿Qué comunas caen en categoría de riesgo alto o bajo?",
        }
    )
    cls_preview = {
        "row_count": 50,
        "column_names": ["clientes_afectados", "riesgo_categoria"],
        "columns_stats": [
            {"name": "clientes_afectados", "dtype": "float64", "n_unique": 45},
            {"name": "riesgo_categoria", "dtype": "object", "n_unique": 2},
        ],
        "sample_rows": [{"clientes_afectados": "300", "riesgo_categoria": "alto"}],
    }
    cls_plan = _infer_default_modeling_plan(
        problem_spec=cls_spec,
        dataset_preview=cls_preview,
        effective_split="stratified",
        pivot_to_statistical_insight=False,
    )
    assert cls_plan.target_column == "riesgo_categoria"
    assert cls_plan.task_type == "classification"
    assert cls_plan.primary_metric == "F1_macro"
