"""Agent 4: FeatureAndModelingAgent — leak-free features, honest baseline vs models, SHAP/importance, reproducibility."""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from dnr_ds_forge.agents.base import BaseAgent
from dnr_ds_forge.config import CapabilityTier
from dnr_ds_forge.contracts.column_semantics import is_categorical_or_identifier_code
from dnr_ds_forge.contracts.pipeline_contracts import (
    EDAReportArtifact,
    ModelComparisonRow,
    ModelingResultArtifact,
    ProblemSpecArtifact,
    ValidationCardArtifact,
)
from dnr_ds_forge.llm.router import AllProvidersFailedError
from dnr_ds_forge.sandbox.code_runner import CommandResult, SandboxCodeRunner
from dnr_ds_forge.tools.http_data_inspector import inspect_tabular_file

LOWER_IS_BETTER_TOKENS = (
    "mae",
    "rmse",
    "mse",
    "mape",
    "smape",
    "wape",
    "medae",
    "log_loss",
    "logloss",
    "brier",
    "pinball",
    "aic",
    "bic",
    "error",
    "loss",
    "devianza",
    "deviance",
)

HIGHER_IS_BETTER_TOKENS = (
    "r2",
    "r^2",
    "r²",
    "auc",
    "roc",
    "pr_auc",
    "f1",
    "accuracy",
    "precision",
    "recall",
    "silhouette",
    "balanced_accuracy",
    "explained_variance",
    "spearman",
    "pearson",
    "kappa",
    "mcc",
    "c_index",
    "concordance",
    "score",
)


def is_higher_better_metric(metric_name: str, explicit_flag: bool | None = None) -> bool:
    """Infer metric optimization direction deterministically from metric name."""
    if explicit_flag is not None:
        return bool(explicit_flag)
    lowered = metric_name.strip().lower().replace("-", "_").replace(" ", "_")
    if any(tok in lowered for tok in LOWER_IS_BETTER_TOKENS):
        return False
    # Default conservatively to lower-is-better for unspecified error metrics unless clearly a score
    return any(tok in lowered for tok in HIGHER_IS_BETTER_TOKENS)


def compute_beats_baseline(
    *,
    baseline_value: float,
    best_value: float,
    metric_name: str,
    higher_is_better: bool | None = None,
    min_relative_improvement: float = 0.0,
) -> bool:
    """Deterministically check whether `best_value` improves over `baseline_value`.

    Safely handles zero/negative baselines (e.g. R² <= 0): uses absolute gain instead
    of dividing by `1e-9` and requires R²_best > 0 so a negative R² never beats baseline.
    """
    if not (math.isfinite(baseline_value) and math.isfinite(best_value)):
        return False
    higher = is_higher_better_metric(metric_name, explicit_flag=higher_is_better)
    norm_metric = metric_name.strip().lower().replace("-", "_").replace(" ", "_")
    is_r2_like = any(tok in norm_metric for tok in ("r2", "r^2", "r²"))
    if higher and is_r2_like and best_value <= 0.0:
        return False

    improvement = best_value - baseline_value if higher else baseline_value - best_value
    if improvement <= 0.0:
        return False
    if min_relative_improvement > 0.0:
        if abs(baseline_value) < 0.05:
            # Avoid astronomical division-by-zero percentages; require meaningful absolute gain
            return improvement >= max(min_relative_improvement, 0.02)
        return (improvement / abs(baseline_value)) >= min_relative_improvement
    return True


CODEGEN_SYSTEM_PROMPT = """\
Eres un Staff Data Scientist & ML Engineer escribiendo código Python modular, tipado, 100% reproducible y libre de data leakage para la fase de Feature Engineering y Modelamiento de un proyecto público de portafolio.

GUARDARRAÍLES INQUEBRANTABLES:
1. **CERO DATOS SINTÉTICOS O INVENTADOS:** Lee EXCLUSIVAMENTE `data/processed/dataset_clean.csv` usando las columnas reales entregadas en `dataset_preview`. Está ESTRICTAMENTE PROHIBIDO usar `make_regression`, `make_classification`, `make_blobs`, `Faker` o `np.random` para fabricar filas u objetivos.
2. **CERO DATA LEAKAGE (CRÍTICO — SERÁS AUDITADO POR AST Y MÉTRICAS):**
   - TODO preprocesamiento (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`, `PCA`, etc.) DEBE ir encapsulado dentro de `sklearn.pipeline.Pipeline` / `ColumnTransformer` ajustado SOLO sobre el fold/split de entrenamiento. JAMÁS llames `.fit_transform(X)` sobre el dataset completo antes del split.
   - **IMPUTACIÓN ANTI-NaN OBLIGATORIA:** primero filtra `df = df.dropna(subset=[TARGET_COL])` (JAMÁS descartes `TARGET_COL` por porcentaje de nulos en la tabla sin filtrar!); SOLO después separa `X` y descarta columnas de *features* (`X`) con >80% nulos o varianza cero. Antes de cualquier modelo lineal/árbol (`Ridge`, `LogisticRegression`, `RandomForest`, etc.), usa SIEMPRE `Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])` para columnas numéricas y `Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])` para categóricas dentro de `ColumnTransformer` para que nunca ocurra `ValueError: Input X contains NaN`.
   - JAMÁS incluyas la columna target (ni transformaciones directas o proxies post-evento del target) dentro de `X` ni en `top_features_or_shap`.
   - **Respeto estricto de `split_strategy`:**
     * `temporal`: ordena cronológicamente y usa `TimeSeriesSplit` o corte cronológico estricto (`shuffle=False`). PROHIBIDO `shift(-k)` (mirar el futuro) y PROHIBIDO `train_test_split` con `shuffle=True`.
     * `grouped`: usa `GroupKFold` o `GroupShuffleSplit` sobre la columna de entidad/estación/comuna para que ningún grupo esté a la vez en train y test.
     * `stratified`: usa `StratifiedKFold` (clasificación) o `KFold` (regresión) con `random_state=42`.
     * `descriptive_inference`: si el problema es inferencia estadística/econométrica/clustering/anomalías o si estás en modo `pivot_to_statistical_insight=True`, construye un análisis estadístico/econométrico riguroso (`statsmodels`, `scipy.stats`, `scikit-learn` clustering/anomalías) comparado frente a un benchmark nulo/baseline honesto (p. ej. promedio global / hipótesis nula / modelo constante), con intervalos de confianza, tamaños de efecto o perfiles verificables. REGLAS ESTRICTAS PARA `descriptive_inference`:
       - PROHIBIDO evaluar medias por entidad in-sample (`y.groupby(groups).transform("mean")`) sin validación cruzada out-of-fold / Leave-One-Out ni penalización por grados de libertad (Empirical Bayes / shrinkage hacia la media global cuando un grupo tiene <5 observaciones).
       - PROHIBIDO ejecutar pruebas degeneradas o vacuas (ej. `ttest_1samp(y, 0.0)` sobre una variable no negativa, o reportar `kruskal_wallis` con `statistic=0.0, p_value=1.0` por falta de grupos suficientes).
       - `top_features_or_shap` debe corresponder al mismo estimador declarado en `best_model_name` (o a un modelo regularizado Ridge/OLS con VIF verificado y sin columnas colineales). NO fuerces ML predictivo si la señal no existe.
3. **BASELINE HONESTO OBLIGATORIO Y MÉTRICAS VÁLIDAS:**
   - Evalúa SIEMPRE al menos 1 baseline honesto (`is_baseline: true`, p. ej. `DummyRegressor`/`DummyClassifier`, persistencia `t-1`, mediana grupal o modelo nulo) y al menos 2 modelos candidatos (p. ej. `Ridge`/`LogisticRegression` + `HistGradientBoostingRegressor`/`RandomForestRegressor` o `LightGBM` SOLO si está en `available_packages`), usando el MISMO split y la MISMA métrica primaria.
   - **PROHIBIDO `MAPE` EN TARGETS CON CEROS O NEGATIVOS:** JAMÁS uses `mean_absolute_percentage_error` / `MAPE` cuando el target puede tomar valores `0`, cercanos a `0` (`|y| < 1e-3`) o negativos (ej. `IPC %`, `IMACEC %`, variaciones porcentuales, tasas): divide por `~1e-16` y explota a `1e14`. Usa SIEMPRE `MAE`, `RMSE` o `sMAPE` en esos casos.
   - Fija `random_state=42` en todos los modelos, splits y `permutation_importance` para reproducibilidad determinista exacta.
4. **ARCHIVOS A GENERAR (`ModelingCodeBundle` — `evaluate.py`, `inference.py` y `tests/test_features_and_model.py` se generan determinísticamente):**
   - `build_features_py` (`src/features/build_features.py`, máx ~85 líneas):
     * Define `PROJECT_ROOT = Path(__file__).resolve().parents[2]` (JAMÁS `parents[3]` ni `parents[1]`).
     * Expone funciones puras y deterministas para cargar `data/processed/dataset_clean.csv`, filtrar primero filas con target nulo (`dropna(subset=[target])`), derivar features seguras (sin leakage), descartar columnas de `X` (NUNCA el target) con >80% nulos, y construir el `ColumnTransformer` con `SimpleImputer` (sin ajustarlo aún) + separar `X, y` (y `groups` si aplica).
   - `train_py` (`src/models/train.py`, máx ~130 líneas):
     * Define `PROJECT_ROOT = Path(__file__).resolve().parents[2]`.
     * Ejecutable con `python -m src.models.train` y función `run_training_pipeline() -> dict`. DEBE incluir al final `if __name__ == "__main__": run_training_pipeline()` y JAMÁS silenciar excepciones con `try/except` que salgan con código 0 sin escribir `models/modeling_metrics.json`.
     * **DATASETS PEQUEÑOS O SERIES UNIVARIADAS (`< 100` filas o solo fecha + 1 columna numérica + columnas constantes):** descarta columnas constantes, deriva features estrictamente causales del pasado (`lag_1 = s.shift(1)`, `lag_2 = s.shift(2)`, `lag_3 = s.shift(3)`, `rolling_mean_3 = s.shift(1).rolling(3).mean()`, `month_sin`, `month_cos`, `time_idx` — JAMÁS `shift(-k)` ni `bfill`), usa `n_splits = min(3, max(2, len(X) // 8))`, y prefiere modelos livianos regularizados (`Ridge`, `HuberRegressor`, `RandomForestRegressor(max_depth=4, random_state=42)`) en lugar de `LightGBM`.
     * Crea `models/` y guarda:
       1. `models/best_model.joblib` (modelo/pipeline `sklearn` ajustado con `joblib.dump`, o dict estadístico si `descriptive_inference`).
       2. `data/processed/predictions.csv` (predicciones out-of-fold / test o tabla de hallazgos reales por fila).
       3. `models/modeling_metrics.json` con EXACTAMENTE estas claves:
          - `split_strategy`: `"temporal" | "grouped" | "stratified" | "descriptive_inference"`
          - `primary_metric_name`: str (ej. `"MAE"`, `"RMSE"`, `"F1"`, `"ROC_AUC"`, `"R2"`, `"Effect_Size_R2"`)
          - `higher_is_better`: bool
          - `baseline_metric_value`: float finito
          - `best_model_name`: str
          - `best_model_metric_value`: float finito
          - `beats_baseline`: bool
          - `target_column`: str (nombre real de la variable objetivo o analizada)
          - `sample_size`: int (> 0)
          - `n_features`: int (>= 1)
          - `comparisons`: list[dict] con al menos 2 entradas (al menos una con `is_baseline: true` y una con `is_baseline: false`), cada una con `model_name`, `is_baseline`, `primary_metric_name`, `primary_metric_value`, `secondary_metrics` (dict[str, float]).
          - `top_features_or_shap`: list[dict] con al menos 3 items (o tantos como features existan si <3), cada uno con `{"feature": "<nombre>", "importance": <float>, "method": "permutation_importance|shap|standardized_coef|statistical_effect"}`.
          - `exported_artifacts`: list[str] de rutas relativas que REALMENTE existen en disco (`["models/best_model.joblib", "models/modeling_metrics.json", "data/processed/predictions.csv"]`).
   - Deja `test_features_and_model_py`, `inference_py` y `evaluate_py` como `""` (se generan determinísticamente).
5. Usa EXCLUSIVAMENTE paquetes presentes en `available_packages` más la librería estándar (`pandas`, `numpy`, `scikit-learn`, `scipy`, `statsmodels`, `joblib`, `pytest`). Mantén el código conciso, limpio ante `ruff` y compatible con Python 3.11.
"""

HEAL_SYSTEM_PROMPT = """\
Eres un Staff Python & ML Debugger reparando SOLO `src/features/build_features.py` y/o `src/models/train.py` que fallaron en la fase 4.

REGLAS ESTRICTAS:
- Analiza el traceback real y corrige la causa raíz (NaNs -> `SimpleImputer` en `Pipeline`, categorías no vistas -> `handle_unknown="ignore"`, cardinalidad, tamaños de fold, datasets pequeños/univariados, ausencia de `if __name__ == "__main__": run_training_pipeline()`, `MAPE` explosivo por ceros en el target -> reemplazar por `MAE`/`RMSE`, o rutas `parents[2]`).
- RUTAS EXACTAS: `src/features/*.py` y `src/models/*.py` usan SIEMPRE `Path(__file__).resolve().parents[2]`.
- `src/models/train.py` DEBE terminar con `if __name__ == "__main__": run_training_pipeline()` y crear realmente `models/modeling_metrics.json`, `models/best_model.joblib` y `data/processed/predictions.csv`.
- JAMÁS inventes datos sintéticos ni introduzcas data leakage.
- En `ModelingHealPatch`, devuelve el código COMPLETO (no truncado) SOLO para los archivos que necesites cambiar; deja `""` en los demás.
"""


PLAN_SYSTEM_PROMPT = """\
Eres un Staff Data Scientist diseñando un plan declarativo de Feature Engineering y Modelamiento (`ModelingPlan`) que será compilado por un motor Python determinista, reproducible y libre de data leakage.

NO escribas código Python. Devuelve EXCLUSIVAMENTE un objeto JSON `ModelingPlan` compacto usando los nombres EXACTOS de columnas observados en `dataset_preview.column_names`.

REGLAS ESTRICTAS:
1. `target_column`: debe ser una columna real y no constante presente en `dataset_preview.column_names` que responda directamente a `executive_question`.
2. `date_column` / `group_column`: usa nombres reales si existen (o `null` si no aplica). Jamás iguales a `target_column`.
3. `feature_columns`: lista de columnas reales explicativas (JAMÁS incluyas `target_column`, `date_column`, URLs, **identificadores únicos por fila o códigos territoriales de alta cardinalidad** como `codigo_comuna`/`cut_comuna`/`id_*`, proxies casi idénticos al target ni **componentes contemporáneos o desagregaciones del propio target** como subtotales `n_hombres`/`n_mujeres`, montos parciales o proporciones derivadas como `proporcion_mujeres` que permitan reconstruir algebraicamente el target; coloca esas columnas explícitamente en `exclude_columns`). Las columnas territoriales discretas de baja cardinalidad (ej. `region` 1..16) se codifican como categóricas, nunca como magnitud continua.
4. `task_type` y `split_strategy`:
   - Si `pivot_to_statistical_insight` es `true` o `required_split_strategy == "descriptive_inference"`: usa `task_type="descriptive_inference"`, `split_strategy="descriptive_inference"`, `use_target_lags=false` (prioriza variables exógenas reales) y `candidate_models=["ols_inference", "ridge"]`.
   - Para predicción numérica usa `task_type="regression"`; para categorías discretas (2..10 clases) usa `task_type="classification"`.
5. `primary_metric`: usa `"MAE"`, `"RMSE"` o `"sMAPE"` para regresión/inferencia descriptiva (JAMÁS MAPE crudo), y `"F1_macro"`, `"ROC_AUC"` o `"Accuracy"` para clasificación.
6. `derived_features` (opcional, máx 6): solo transformaciones causales y seguras (`lag`, `rolling_mean`, `rolling_std`, `diff`, `pct_change`, `ratio`, `log1p`) sobre columnas reales. Para `ratio` o `diff` entre dos columnas indica `source_column` y `secondary_column`. Nunca apliques transformaciones contemporáneas sobre `target_column`.
7. `use_target_lags`: pon `true` solo en forecasting temporal predictivo cuando el historial del target sea legítimo; pon `false` en inferencia econométrica/descriptiva con variables exógenas.
"""


class DerivedFeatureSpec(BaseModel):
    """Safe, leak-free declarative feature transformation compiled by the deterministic engine."""

    name: str = Field(min_length=2, max_length=64)
    op: Literal["lag", "rolling_mean", "rolling_std", "diff", "pct_change", "ratio", "log1p"]
    source_column: str = Field(min_length=1)
    secondary_column: str | None = None
    window: int = Field(default=1, ge=1, le=24)


class ModelingPlan(BaseModel):
    """Compact declarative modeling specification (~300-500 tokens) compiled into deterministic code."""

    target_column: str = Field(min_length=1)
    date_column: str | None = None
    group_column: str | None = None
    feature_columns: list[str] = Field(default_factory=list, max_length=40)
    exclude_columns: list[str] = Field(default_factory=list, max_length=30)
    task_type: Literal["regression", "classification", "descriptive_inference"] = "regression"
    split_strategy: Literal["temporal", "grouped", "stratified", "descriptive_inference"] = "temporal"
    primary_metric: Literal["MAE", "RMSE", "sMAPE", "R2", "F1_macro", "ROC_AUC", "Accuracy"] = "MAE"
    use_target_lags: bool = False
    derived_features: list[DerivedFeatureSpec] = Field(default_factory=list, max_length=10)
    candidate_models: list[
        Literal[
            "ridge",
            "lasso",
            "hist_gb",
            "random_forest",
            "logistic_regression",
            "rf_classifier",
            "hist_gb_classifier",
            "ols_inference",
        ]
    ] = Field(default_factory=lambda: ["ridge", "random_forest", "hist_gb"])
    rationale: str = ""


class ModelingCodeBundle(BaseModel):
    """Generated Python files for Phase 4 (features & training; evaluate/inference/tests have deterministic defaults)."""

    build_features_py: str = Field(min_length=80)
    train_py: str = Field(min_length=100)
    test_features_and_model_py: str = ""
    inference_py: str = ""
    evaluate_py: str = ""
    extra_packages: list[str] = Field(default_factory=list, max_length=4)


class ModelingHealPatch(BaseModel):
    """Targeted patch returned during self-healing; empty string keeps the existing file unchanged."""

    build_features_py: str = ""
    train_py: str = ""
    test_features_and_model_py: str = ""
    inference_py: str = ""
    evaluate_py: str = ""


def _has_main_guard(source: str) -> bool:
    """Return True if a Python module contains a top-level `if __name__ == '__main__':` block."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1
        ):
            left, right = test.left, test.comparators[0]
            pair = (left, right)
            if any(isinstance(x, ast.Name) and x.id == "__name__" for x in pair) and any(
                isinstance(x, ast.Constant) and x.value == "__main__" for x in pair
            ):
                return True
    return False


def _ensure_module_main_guard(source: str, entrypoint_fn: str) -> str:
    """Append `if __name__ == '__main__': <entrypoint_fn>()` if missing from a valid module."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    has_entrypoint = any(
        isinstance(node, ast.FunctionDef) and node.name == entrypoint_fn for node in tree.body
    )
    if not has_entrypoint or _has_main_guard(source):
        return source
    return source.rstrip() + f'\n\n\nif __name__ == "__main__":\n    {entrypoint_fn}()\n'


def _render_deterministic_fallback_features_py(
    *,
    processed_dataset_path: str,
    effective_split: str,
) -> str:
    """Render a leak-free, zero-synthetic-data deterministic `src/features/build_features.py`."""
    return f'''"""Deterministic leak-free feature engineering module (real open data only)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / {processed_dataset_path!r}
DEFAULT_SPLIT_STRATEGY = {effective_split!r}

_DATE_HINTS = ("fecha", "date", "period", "periodo", "timestamp", "time", "mes", "year", "anio", "ano")
_ID_HINTS = ("id", "code", "codigo", "iso", "url", "fuente", "source", "indicador", "unidad")
_GROUP_HINTS = ("comuna", "region", "country", "pais", "entity", "estacion", "station", "empresa")


def _detect_date_column(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        low = col.lower()
        if any(tok in low for tok in _DATE_HINTS):
            parsed = pd.to_datetime(df[col], errors="coerce", utc=True)
            if (
                pd.api.types.is_datetime64_any_dtype(parsed)
                and parsed.notna().mean() >= 0.7
                and parsed.nunique(dropna=True) >= 4
            ):
                return col
    return None


def _select_target_column(df: pd.DataFrame, date_col: str | None) -> str:
    candidates: list[tuple[int, int, str]] = []
    for col in df.columns:
        if col == date_col or col.startswith("_"):
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        valid_ratio = float(series.notna().mean())
        n_unique = int(series.nunique(dropna=True))
        if valid_ratio < 0.5 or n_unique < 2:
            continue
        low = col.lower()
        is_id_or_date = any(tok == low or low.endswith(f"_{{tok}}") for tok in (*_ID_HINTS, *_DATE_HINTS))
        priority = 0 if is_id_or_date else 1
        candidates.append((priority, n_unique, col))
    if not candidates:
        raise ValueError("No non-constant numeric target column found in processed dataset.")
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def _detect_group_column(df: pd.DataFrame, exclude: set[str]) -> str | None:
    for col in df.columns:
        if col in exclude:
            continue
        low = col.lower()
        if any(tok in low for tok in _GROUP_HINTS):
            n_groups = int(df[col].dropna().nunique())
            if 2 <= n_groups < len(df):
                return col
    return None


def load_and_prepare_features(
    data_path: Path = DATA_PATH,
    split_strategy: str = DEFAULT_SPLIT_STRATEGY,
) -> tuple[pd.DataFrame, pd.Series, pd.Series | None, dict[str, Any]]:
    """Load clean CSV, derive causal features without leakage, and return X, y, groups, metadata."""
    df = pd.read_csv(data_path)
    if df.empty:
        raise ValueError(f"Processed dataset is empty: {{data_path}}")

    date_col = _detect_date_column(df)
    if date_col is not None:
        df["_parsed_date"] = pd.to_datetime(df[date_col], errors="coerce", utc=True)
        df = df.sort_values("_parsed_date", kind="mergesort").reset_index(drop=True)

    target_col = _select_target_column(df, date_col)
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    if len(df) < 8:
        raise ValueError(f"Insufficient non-null target rows ({{len(df)}}) for modeling.")

    group_col = _detect_group_column(df, exclude={{target_col, date_col or "", "_parsed_date"}})
    groups = df[group_col].astype(str) if (split_strategy == "grouped" and group_col) else None

    feature_df = pd.DataFrame(index=df.index)

    # 1. Include non-constant, non-URL, non-target original features
    for col in df.columns:
        if col in {{target_col, date_col, "_parsed_date"}}:
            continue
        low = col.lower()
        if "url" in low or "fuente" in low:
            continue
        if df[col].isna().mean() > 0.80 or df[col].nunique(dropna=True) < 2:
            continue
        num_s = pd.to_numeric(df[col], errors="coerce")
        if num_s.notna().mean() >= 0.80:
            # Exclude near-perfect univariate proxy features (|r| > 0.98)
            valid_mask = num_s.notna() & df[target_col].notna()
            if valid_mask.sum() >= 10:
                corr = float(num_s[valid_mask].corr(df.loc[valid_mask, target_col]))
                if math.isfinite(corr) and abs(corr) > 0.98:
                    continue
            feature_df[col] = num_s
        elif df[col].nunique(dropna=True) <= 30:
            feature_df[col] = df[col].astype(str)

    # 2. Derive strictly causal temporal / lag features when a date column exists
    if date_col is not None:
        dt = pd.to_datetime(df["_parsed_date"], errors="coerce", utc=True)
        feature_df["time_index"] = np.arange(len(df), dtype=float)
        if pd.api.types.is_datetime64_any_dtype(dt):
            if dt.dt.month.nunique(dropna=True) >= 2:
                months = dt.dt.month.fillna(1).astype(float)
                feature_df["month_sin"] = np.sin(2.0 * np.pi * months / 12.0)
                feature_df["month_cos"] = np.cos(2.0 * np.pi * months / 12.0)
            if dt.dt.year.nunique(dropna=True) >= 2:
                feature_df["year_num"] = dt.dt.year.astype(float)

        y_series = df[target_col].astype(float)
        feature_df["target_lag_1"] = y_series.shift(1)
        feature_df["target_lag_2"] = y_series.shift(2)
        if len(df) >= 15:
            feature_df["target_lag_3"] = y_series.shift(3)
            feature_df["target_roll_mean_3"] = y_series.shift(1).rolling(3, min_periods=2).mean()
            feature_df["target_roll_std_3"] = y_series.shift(1).rolling(3, min_periods=2).std()

        valid_rows = feature_df["target_lag_2"].notna()
        if valid_rows.sum() >= 8:
            feature_df = feature_df.loc[valid_rows].reset_index(drop=True)
            df = df.loc[valid_rows].reset_index(drop=True)
            if groups is not None:
                groups = groups.loc[valid_rows].reset_index(drop=True)

    # Ensure at least one usable feature column remains
    keep_cols = [
        c for c in feature_df.columns
        if feature_df[c].isna().mean() <= 0.80 and feature_df[c].nunique(dropna=True) >= 2
    ]
    feature_df = feature_df[keep_cols].copy()
    if feature_df.shape[1] == 0:
        feature_df["row_order_index"] = np.arange(len(df), dtype=float)

    y = df[target_col].astype(float).reset_index(drop=True)
    meta = {{
        "target_column": target_col,
        "date_column": date_col,
        "group_column": group_col,
        "row_count": len(df),
        "feature_names": list(feature_df.columns),
    }}
    return feature_df, y, groups, meta


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Return an unfitted ColumnTransformer with median/most-frequent imputation."""
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")
'''


def _render_deterministic_fallback_train_py(
    *,
    effective_split: str,
) -> str:
    """Render a leak-free, ruff-clean, reproducible deterministic `src/models/train.py`."""
    if effective_split == "grouped":
        splitter_import = "from sklearn.model_selection import GroupKFold"
        splitter_body = '''    n_samples = len(X)
    if groups is not None and groups.nunique() >= 2:
        effective_groups = groups
    else:
        block_size = max(1, n_samples // 4)
        effective_groups = pd.Series(np.arange(n_samples) // block_size)
    n_splits = min(5, max(2, int(effective_groups.nunique())))
    splitter = GroupKFold(n_splits=n_splits)
    return list(splitter.split(X, groups=effective_groups)), "grouped"'''
    elif effective_split == "stratified":
        splitter_import = "from sklearn.model_selection import KFold"
        splitter_body = '''    n_splits = min(5, max(2, len(X) // 6))
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    return list(splitter.split(X)), "stratified"'''
    else:
        splitter_import = "from sklearn.model_selection import TimeSeriesSplit"
        splitter_body = f'''    n_splits = min(4, max(2, len(X) // 8))
    splitter = TimeSeriesSplit(n_splits=n_splits)
    return list(splitter.split(X)), {effective_split!r}'''

    return f'''"""Deterministic leak-free training & evaluation pipeline (real open data only)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
{splitter_import}
from sklearn.pipeline import Pipeline

from src.features.build_features import build_preprocessor, load_and_prepare_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLIT_STRATEGY = {effective_split!r}


def _build_splits(
    X: pd.DataFrame,
    groups: pd.Series | None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
{splitter_body}


def _evaluate_candidate(
    name: str,
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    is_baseline: bool,
) -> tuple[dict[str, Any], np.ndarray]:
    oof_preds = np.full(len(y), np.nan, dtype=float)
    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []

    for train_idx, test_idx in splits:
        pipe = Pipeline([("prep", build_preprocessor(X)), ("model", estimator)])
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = np.asarray(pipe.predict(X.iloc[test_idx]), dtype=float)
        oof_preds[test_idx] = preds
        y_true_parts.append(y.iloc[test_idx].to_numpy(dtype=float))
        y_pred_parts.append(preds)

    y_eval = np.concatenate(y_true_parts)
    p_eval = np.concatenate(y_pred_parts)
    mae = float(mean_absolute_error(y_eval, p_eval))
    rmse = float(root_mean_squared_error(y_eval, p_eval))
    r2 = float(r2_score(y_eval, p_eval)) if len(y_eval) >= 2 and np.std(y_eval) > 0 else 0.0
    if not math.isfinite(r2):
        r2 = 0.0

    row = {{
        "model_name": name,
        "is_baseline": is_baseline,
        "primary_metric_name": "MAE",
        "primary_metric_value": round(mae, 6),
        "secondary_metrics": {{
            "RMSE": round(rmse, 6),
            "R2": round(r2, 6),
        }},
    }}
    return row, oof_preds


def run_training_pipeline() -> dict[str, Any]:
    """Train honest baseline + candidate models, export joblib/predictions/metrics."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    X, y, groups, meta = load_and_prepare_features(split_strategy=SPLIT_STRATEGY)
    splits, effective_split = _build_splits(X, groups)

    candidates: list[tuple[str, Any, bool]] = [
        ("DummyMeanBaseline", DummyRegressor(strategy="mean"), True),
        ("Ridge_L2_alpha1", Ridge(alpha=1.0), False),
        ("Ridge_L2_alpha10", Ridge(alpha=10.0), False),
        (
            "RandomForestRegressor",
            RandomForestRegressor(
                n_estimators=80,
                max_depth=4,
                min_samples_leaf=2,
                random_state=42,
            ),
            False,
        ),
    ]

    comparisons: list[dict[str, Any]] = []
    oof_map: dict[str, np.ndarray] = {{}}
    estimator_map: dict[str, Any] = {{}}

    for name, est, is_base in candidates:
        row, oof = _evaluate_candidate(name, est, X, y, splits, is_base)
        comparisons.append(row)
        oof_map[name] = oof
        estimator_map[name] = est

    baseline_row = next(r for r in comparisons if r["is_baseline"])
    candidate_rows = [r for r in comparisons if not r["is_baseline"]]
    best_row = min(candidate_rows, key=lambda r: r["primary_metric_value"])
    best_name = str(best_row["model_name"])
    baseline_val = float(baseline_row["primary_metric_value"])
    best_val = float(best_row["primary_metric_value"])
    beats_baseline = bool(best_val < baseline_val)

    last_train_idx, last_test_idx = splits[-1]
    eval_pipe = Pipeline([("prep", build_preprocessor(X)), ("model", estimator_map[best_name])])
    eval_pipe.fit(X.iloc[last_train_idx], y.iloc[last_train_idx])

    perm = permutation_importance(
        eval_pipe,
        X.iloc[last_test_idx],
        y.iloc[last_test_idx],
        n_repeats=5,
        random_state=42,
        scoring="neg_mean_absolute_error",
    )
    top_features: list[dict[str, Any]] = []
    for fname, imp in sorted(
        zip(X.columns, perm.importances_mean, strict=False),
        key=lambda kv: abs(float(kv[1])),
        reverse=True,
    )[:10]:
        val = float(imp)
        if not math.isfinite(val):
            val = 0.0
        top_features.append(
            {{
                "feature": str(fname),
                "importance": round(abs(val), 6),
                "method": "permutation_importance",
            }}
        )

    final_pipe = Pipeline([("prep", build_preprocessor(X)), ("model", estimator_map[best_name])])
    final_pipe.fit(X, y)

    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(final_pipe, model_path)

    best_oof = oof_map[best_name]
    full_preds = np.asarray(final_pipe.predict(X), dtype=float)
    pred_df = pd.DataFrame(
        {{
            "row_index": np.arange(len(y)),
            "actual": y.to_numpy(dtype=float),
            "prediction": np.where(np.isfinite(best_oof), best_oof, full_preds),
            "is_out_of_fold": np.isfinite(best_oof),
        }}
    )
    pred_path = PROCESSED_DIR / "predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    metrics_payload: dict[str, Any] = {{
        "split_strategy": effective_split,
        "primary_metric_name": "MAE",
        "higher_is_better": False,
        "baseline_metric_value": round(baseline_val, 6),
        "best_model_name": best_name,
        "best_model_metric_value": round(best_val, 6),
        "beats_baseline": beats_baseline,
        "target_column": str(meta["target_column"]),
        "sample_size": len(y),
        "n_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "comparisons": comparisons,
        "top_features_or_shap": top_features,
        "exported_artifacts": [
            "models/best_model.joblib",
            "models/modeling_metrics.json",
            "data/processed/predictions.csv",
        ],
    }}
    metrics_path = MODELS_DIR / "modeling_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metrics_payload


if __name__ == "__main__":
    summary = run_training_pipeline()
    print(
        f"Trained {{summary['best_model_name']}} | MAE={{summary['best_model_metric_value']:.4f}} "
        f"vs baseline={{summary['baseline_metric_value']:.4f}}"
    )
'''


def _render_deterministic_inference_py() -> str:
    """Return a clean, deterministic `src/models/inference.py` compatible with sklearn pipelines and statistical artifacts."""
    return '''"""Deterministic inference entrypoint loading the persisted model or statistical artifact."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

try:
    import joblib
except ImportError:  # pragma: no cover - stdlib fallback for minimal environments
    joblib = None

try:
    import pandas as pd
except ImportError:  # pragma: no cover - stdlib fallback for minimal environments
    pd = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "modeling_metrics.json"


def load_model_artifact(model_path: Path = MODEL_PATH) -> Any:
    """Load the persisted joblib/pickle/JSON model pipeline or statistical summary artifact."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found at {model_path}")
    if joblib is not None:
        try:
            return joblib.load(model_path)
        except Exception:
            pass
    raw = model_path.read_bytes()
    try:
        return pickle.loads(raw)
    except Exception:
        return json.loads(raw.decode("utf-8"))


def load_modeling_metrics(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    """Load saved modeling metrics metadata."""
    if not metrics_path.exists():
        raise FileNotFoundError(f"Modeling metrics not found at {metrics_path}")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def predict_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run batch inference for a list of feature dicts using the persisted model artifact."""
    if not records:
        return []
    artifact = load_model_artifact()
    if hasattr(artifact, "predict"):
        inputs: Any = pd.DataFrame(records) if pd is not None else records
        preds = artifact.predict(inputs)
        probas = artifact.predict_proba(inputs) if hasattr(artifact, "predict_proba") else None
        classes = list(getattr(artifact, "classes_", []))
        results: list[dict[str, Any]] = []
        for idx, val in enumerate(preds):
            item: dict[str, Any] = {}
            try:
                item["prediction"] = float(val) if not isinstance(val, (str, bool)) else val
            except (TypeError, ValueError):
                item["prediction"] = str(val)
            if probas is not None and idx < len(probas):
                row_p = [round(float(p), 6) for p in probas[idx]]
                if classes and len(classes) == len(row_p):
                    item["probabilities"] = {str(c): p for c, p in zip(classes, row_p, strict=False)}
                else:
                    item["probabilities"] = row_p
            results.append(item)
        return results
    if isinstance(artifact, dict):
        return [{"summary": artifact} for _ in records]
    raise TypeError(f"Unsupported model artifact type for inference: {type(artifact).__name__}")
'''


def _render_deterministic_model_tests_py() -> str:
    """Return a non-trivial, deterministic `tests/test_features_and_model.py` suite."""
    return '''"""Deterministic non-trivial verification tests for features, modeling metrics, and inference artifacts."""

from __future__ import annotations

import csv
import importlib
import json
import math
from pathlib import Path

from src.models.inference import load_model_artifact, load_modeling_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "models" / "modeling_metrics.json"
PREDICTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "predictions.csv"


def test_feature_and_train_modules_importable() -> None:
    feat_mod = importlib.import_module("src.features.build_features")
    train_mod = importlib.import_module("src.models.train")
    assert hasattr(train_mod, "run_training_pipeline")
    assert feat_mod is not None


def test_modeling_metrics_schema_baseline_and_finiteness() -> None:
    metrics = load_modeling_metrics(METRICS_PATH)
    assert metrics["split_strategy"] in {
        "temporal",
        "grouped",
        "stratified",
        "descriptive_inference",
    }
    assert math.isfinite(float(metrics["baseline_metric_value"]))
    assert math.isfinite(float(metrics["best_model_metric_value"]))
    comparisons = metrics["comparisons"]
    assert len(comparisons) >= 2
    assert any(bool(row.get("is_baseline")) for row in comparisons)
    assert any(not bool(row.get("is_baseline")) for row in comparisons)
    for row in comparisons:
        assert math.isfinite(float(row["primary_metric_value"]))


def test_exported_artifacts_exist_and_nonempty() -> None:
    metrics = load_modeling_metrics(METRICS_PATH)
    exported = metrics["exported_artifacts"]
    assert len(exported) >= 2
    for rel_path in exported:
        art = PROJECT_ROOT / str(rel_path)
        assert art.exists(), f"Missing exported artifact: {art}"
        assert art.stat().st_size > 0, f"Empty exported artifact: {art}"


def test_model_artifact_loads_via_inference_module() -> None:
    artifact = load_model_artifact()
    assert artifact is not None
    assert hasattr(artifact, "predict") or isinstance(artifact, dict)


def test_predictions_csv_nonempty_and_finite() -> None:
    assert PREDICTIONS_PATH.exists()
    with PREDICTIONS_PATH.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 1
    for row in rows[:200]:
        for val in row.values():
            if val is None or val == "":
                continue
            try:
                fval = float(val)
                assert not math.isinf(fval)
            except ValueError:
                continue


def test_top_features_nonempty_finite_and_exclude_target() -> None:
    metrics = load_modeling_metrics(METRICS_PATH)
    target_col = str(metrics.get("target_column") or "").strip().lower()
    feats = metrics.get("top_features_or_shap") or []
    assert len(feats) >= 1
    for item in feats:
        fname = str(item.get("feature") or item.get("name") or "").strip().lower()
        assert fname != ""
        if target_col:
            assert fname != target_col, f"Target column {target_col!r} leaked into top_features_or_shap"
        imp = float(item.get("importance", item.get("value", 0.0)))
        assert math.isfinite(imp)
'''


def _render_deterministic_evaluate_py() -> str:
    """Return a clean, deterministic `src/models/evaluate.py` verifier module."""
    return '''"""Deterministic evaluation verifier for saved modeling metrics and artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = PROJECT_ROOT / "models" / "modeling_metrics.json"


def load_and_validate_metrics(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    """Load `models/modeling_metrics.json` and assert schema, finiteness, and artifact integrity."""
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing modeling metrics file: {metrics_path}")

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    required = [
        "split_strategy",
        "primary_metric_name",
        "baseline_metric_value",
        "best_model_name",
        "best_model_metric_value",
        "beats_baseline",
        "comparisons",
        "exported_artifacts",
    ]
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"modeling_metrics.json missing required keys: {missing}")

    primary_metric_norm = str(payload.get("primary_metric_name") or "").strip().lower()
    is_raw_mape = "mape" in primary_metric_norm and "smape" not in primary_metric_norm

    for num_key in ("baseline_metric_value", "best_model_metric_value"):
        val = float(payload[num_key])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite metric value for {num_key}: {val}")
        if is_raw_mape and abs(val) > 1e6:
            raise ValueError(
                f"Explosive MAPE detected for {num_key} ({val:.3e}): target contains zero or near-zero "
                "values. Replace MAPE with MAE, RMSE, or sMAPE in src/models/train.py."
            )

    comparisons = payload["comparisons"]
    if not isinstance(comparisons, list) or len(comparisons) < 2:
        raise ValueError("comparisons must include at least one baseline and one candidate model.")

    has_baseline = any(bool(row.get("is_baseline")) for row in comparisons)
    if not has_baseline:
        raise ValueError("comparisons must contain at least one row with is_baseline=True.")

    for row in comparisons:
        val = float(row["primary_metric_value"])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite primary_metric_value for {row.get('model_name')}")
        row_metric_norm = str(row.get("primary_metric_name") or primary_metric_norm).strip().lower()
        if "mape" in row_metric_norm and "smape" not in row_metric_norm and abs(val) > 1e6:
            raise ValueError(
                f"Explosive MAPE detected for {row.get('model_name')} ({val:.3e}): target contains zero "
                "or near-zero values. Replace MAPE with MAE, RMSE, or sMAPE in src/models/train.py."
            )
        for sec_k, sec_v in (row.get("secondary_metrics") or {}).items():
            if sec_v is None:
                continue
            if not math.isfinite(float(sec_v)):
                raise ValueError(f"Non-finite secondary metric {sec_k} for {row.get('model_name')}")

    for rel_art in payload["exported_artifacts"]:
        art_path = PROJECT_ROOT / str(rel_art)
        if not art_path.exists() or art_path.stat().st_size == 0:
            raise FileNotFoundError(f"Exported artifact missing or empty: {art_path}")

    return payload


if __name__ == "__main__":
    summary = load_and_validate_metrics()
    print(
        f"Evaluated {len(summary['comparisons'])} models | "
        f"split={summary['split_strategy']} | "
        f"baseline({summary['primary_metric_name']})={summary['baseline_metric_value']:.4f} | "
        f"best={summary['best_model_name']}({summary['best_model_metric_value']:.4f}) | "
        f"beats_baseline={summary['beats_baseline']}"
    )
'''


def _inspect_processed_dataset(
    workspace_dir: Path,
    eda_report: EDAReportArtifact,
) -> dict[str, Any]:
    """Read ground-truth schema, sample rows, and eda_summary from disk."""
    processed_path = workspace_dir / eda_report.processed_dataset_path
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {processed_path}. Run DataPrepEDAAgent first."
        )

    inspection = inspect_tabular_file(processed_path, content_type="text/csv", max_sample_rows=5)
    eda_summary_path = workspace_dir / "data" / "processed" / "eda_summary.json"
    eda_summary: dict[str, Any] = {}
    if eda_summary_path.exists():
        try:
            eda_summary = json.loads(eda_summary_path.read_text(encoding="utf-8"))
        except Exception:
            eda_summary = {}

    compact_samples = [
        {k: str(v)[:50] for k, v in list(row.items())[:10]}
        for row in inspection.sample_rows[:2]
    ]
    compact_col_stats = [
        {
            "name": c.get("name"),
            "dtype": c.get("dtype"),
            "missing_pct": c.get("missing_pct"),
            "n_unique": c.get("n_unique"),
        }
        for c in (eda_summary.get("columns") or [])[:25]
        if isinstance(c, dict)
    ]
    return {
        "processed_dataset_path": eda_report.processed_dataset_path,
        "row_count": inspection.row_count,
        "column_count": len(inspection.column_names),
        "column_names": inspection.column_names[:40],
        "temporal_coverage": eda_report.temporal_coverage,
        "missingness_summary": dict(list(eda_report.missingness_summary.items())[:25]),
        "columns_stats": compact_col_stats,
        "preliminary_findings": eda_report.preliminary_findings[:3],
        "outlier_notes": eda_report.outlier_notes[:3],
        "sample_rows": compact_samples,
    }


_PLAN_DATE_HINTS = ("fecha", "date", "period", "periodo", "timestamp", "time", "mes", "year", "anio", "ano")
_PLAN_ID_HINTS = ("id", "code", "codigo", "iso", "url", "fuente", "source", "indicador", "unidad")
_PLAN_GROUP_HINTS = ("comuna", "region", "country", "pais", "entity", "estacion", "station", "empresa")
_SNAKE_SAFE_RE = re.compile(r"[^a-z0-9_]+")

_REGRESSION_METRICS = {"MAE", "RMSE", "sMAPE", "R2"}
_CLASSIFICATION_METRICS = {"F1_macro", "ROC_AUC", "Accuracy"}
_REGRESSION_MODELS = ("ridge", "lasso", "random_forest", "hist_gb")
_CLASSIFICATION_MODELS = ("logistic_regression", "rf_classifier", "hist_gb_classifier")
_DESCRIPTIVE_MODELS = ("ols_inference", "ridge")


def _safe_feature_name(raw: str, fallback: str) -> str:
    cleaned = _SNAKE_SAFE_RE.sub("_", raw.strip().lower()).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"feat_{cleaned or fallback}"
    return cleaned[:56]


def _col_is_numeric_from_stats(col_stat: dict[str, Any] | None, sample_rows: list[dict[str, Any]], col: str) -> bool:
    if col_stat:
        dtype = str(col_stat.get("dtype") or "").lower()
        if any(tok in dtype for tok in ("int", "float", "double", "decimal", "num")):
            return True
    parsed_ok = 0
    non_empty = 0
    for row in sample_rows:
        val = row.get(col)
        if val is None or str(val).strip() == "":
            continue
        non_empty += 1
        try:
            float(str(val).strip())
            parsed_ok += 1
        except ValueError:
            pass
    return non_empty > 0 and parsed_ok == non_empty


def _infer_default_modeling_plan(
    *,
    problem_spec: ProblemSpecArtifact,
    dataset_preview: dict[str, Any],
    effective_split: Literal["temporal", "grouped", "stratified", "descriptive_inference"],
    pivot_to_statistical_insight: bool,
) -> ModelingPlan:
    """Deterministically infer a leak-free ModelingPlan from dataset schema and problem spec."""
    columns = [str(c) for c in (dataset_preview.get("column_names") or []) if str(c).strip()]
    stats_by_col = {
        str(c.get("name")): c
        for c in (dataset_preview.get("columns_stats") or [])
        if isinstance(c, dict) and c.get("name")
    }
    sample_rows = list(dataset_preview.get("sample_rows") or [])
    row_count = int(dataset_preview.get("row_count") or 0)

    # 1. Detect date column
    date_col: str | None = None
    for col in columns:
        low = col.lower()
        if any(tok in low for tok in _PLAN_DATE_HINTS):
            stat = stats_by_col.get(col) or {}
            n_u = stat.get("n_unique")
            if n_u is None or int(n_u) >= 4:
                date_col = col
                break

    # 2. Score target candidates using problem spec text overlap + numeric non-ID preference
    spec_text = (
        f"{problem_spec.title} {problem_spec.executive_question} "
        f"{problem_spec.business_or_citizen_metric}"
    ).lower()
    spec_tokens = {tok for tok in re.findall(r"[a-z0-9]{3,}", spec_text)}
    req_metric_low = (problem_spec.primary_ds_metric or "").strip().lower()
    wants_classification = (
        not pivot_to_statistical_insight
        and effective_split != "descriptive_inference"
        and problem_spec.ds_task_family.value == "supervised_tabular"
        and any(tok in req_metric_low for tok in ("f1", "auc", "roc", "accuracy", "precision", "recall", "log_loss"))
    )

    target_candidates: list[tuple[int, int, int, str]] = []
    for col in columns:
        if col == date_col:
            continue
        low = col.lower()
        if "url" in low or "fuente" in low:
            continue
        stat = stats_by_col.get(col)
        n_unique = int(stat.get("n_unique") or 10) if stat and stat.get("n_unique") is not None else 10
        if n_unique < 2:
            continue
        is_num = _col_is_numeric_from_stats(stat, sample_rows, col)
        is_id = any(tok == low or low.endswith(f"_{tok}") for tok in (*_PLAN_ID_HINTS, *_PLAN_DATE_HINTS))
        col_tokens = {tok for tok in re.findall(r"[a-z0-9]{3,}", low)}
        overlap = len(col_tokens & spec_tokens)
        if (wants_classification and 2 <= n_unique <= 10) or (is_num and not is_id):
            type_score = 2
        elif is_num:
            type_score = 1
        else:
            type_score = 0
        target_candidates.append((type_score, overlap, n_unique, col))

    target_candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    target_col = target_candidates[0][3] if target_candidates else (columns[-1] if columns else "target")

    # 3. Detect group column
    group_col: str | None = None
    for col in columns:
        if col in {target_col, date_col}:
            continue
        low = col.lower()
        if any(tok in low for tok in _PLAN_GROUP_HINTS):
            stat = stats_by_col.get(col) or {}
            n_u = stat.get("n_unique")
            if n_u is None or (2 <= int(n_u) < max(3, row_count)):
                group_col = col
                break

    # 4. Determine task_type, split_strategy, primary_metric, candidate_models
    target_stat = stats_by_col.get(target_col)
    target_unique = int(target_stat.get("n_unique") or 10) if target_stat and target_stat.get("n_unique") is not None else 10
    target_is_num = _col_is_numeric_from_stats(target_stat, sample_rows, target_col)

    if pivot_to_statistical_insight or effective_split == "descriptive_inference":
        task_type: Literal["regression", "classification", "descriptive_inference"] = "descriptive_inference"
        split_strategy: Literal["temporal", "grouped", "stratified", "descriptive_inference"] = "descriptive_inference"
    elif (wants_classification or not target_is_num) and 2 <= target_unique <= 10:
        task_type = "classification"
        split_strategy = effective_split
    else:
        task_type = "regression"
        split_strategy = effective_split

    feature_cols = [
        c
        for c in columns
        if c not in {target_col, date_col}
        and "url" not in c.lower()
        and "fuente" not in c.lower()
    ]

    req_metric = problem_spec.primary_ds_metric.strip().lower()
    if task_type == "classification":
        if "auc" in req_metric and target_unique == 2:
            primary_metric: Literal["MAE", "RMSE", "sMAPE", "R2", "F1_macro", "ROC_AUC", "Accuracy"] = "ROC_AUC"
        elif "acc" in req_metric:
            primary_metric = "Accuracy"
        else:
            primary_metric = "F1_macro"
        candidates: list[Any] = ["logistic_regression", "rf_classifier", "hist_gb_classifier"]
        use_target_lags = False
    elif task_type == "descriptive_inference":
        primary_metric = "MAE"
        candidates = ["ols_inference", "ridge"]
        use_target_lags = False
    else:
        if "rmse" in req_metric:
            primary_metric = "RMSE"
        elif "smape" in req_metric:
            primary_metric = "sMAPE"
        else:
            primary_metric = "MAE"
        candidates = ["ridge", "random_forest", "hist_gb"]
        use_target_lags = bool(date_col is not None and split_strategy == "temporal" and len(feature_cols) <= 1)

    return ModelingPlan(
        target_column=target_col,
        date_column=date_col,
        group_column=group_col,
        feature_columns=feature_cols,
        exclude_columns=[],
        task_type=task_type,
        split_strategy=split_strategy,
        primary_metric=primary_metric,
        use_target_lags=use_target_lags,
        derived_features=[],
        candidate_models=candidates,
        rationale="Plan determinista inferido desde el esquema real del dataset y ProblemSpec.",
    )


def _sanitize_modeling_plan(
    *,
    plan: ModelingPlan,
    problem_spec: ProblemSpecArtifact,
    dataset_preview: dict[str, Any],
    effective_split: Literal["temporal", "grouped", "stratified", "descriptive_inference"],
    pivot_to_statistical_insight: bool,
) -> ModelingPlan:
    """Validate and repair an LLM-proposed ModelingPlan against the ground-truth CSV schema."""
    default_plan = _infer_default_modeling_plan(
        problem_spec=problem_spec,
        dataset_preview=dataset_preview,
        effective_split=effective_split,
        pivot_to_statistical_insight=pivot_to_statistical_insight,
    )
    columns = [str(c) for c in (dataset_preview.get("column_names") or []) if str(c).strip()]
    col_lookup = {c.lower(): c for c in columns}
    stats_by_col = {
        str(c.get("name")): c
        for c in (dataset_preview.get("columns_stats") or [])
        if isinstance(c, dict) and c.get("name")
    }
    sample_rows = list(dataset_preview.get("sample_rows") or [])

    def _resolve_col(name: str | None) -> str | None:
        if not name:
            return None
        return col_lookup.get(name.strip().lower())

    target_col = _resolve_col(plan.target_column) or default_plan.target_column
    date_col = _resolve_col(plan.date_column) or default_plan.date_column
    if date_col == target_col:
        date_col = None

    group_col = _resolve_col(plan.group_column) or default_plan.group_column
    if group_col in {target_col, date_col}:
        group_col = None

    excluded = {
        resolved
        for raw in plan.exclude_columns
        if (resolved := _resolve_col(raw)) is not None
    }
    excluded.update({target_col})
    if date_col:
        excluded.add(date_col)

    row_count_total = int(dataset_preview.get("row_count") or 0)
    sanitized_features: list[str] = []
    seen_f: set[str] = set()
    for raw in plan.feature_columns:
        resolved = _resolve_col(raw)
        if not resolved or resolved in excluded or resolved in seen_f:
            continue
        if "url" in resolved.lower() or "fuente" in resolved.lower():
            continue
        # Drop high-cardinality / row-unique geo or ID codes (e.g. codigo_comuna with 344/344 unique rows)
        if is_categorical_or_identifier_code(resolved):
            c_stat = stats_by_col.get(resolved) or {}
            c_unique = c_stat.get("n_unique")
            if c_unique is not None:
                n_u = int(c_unique)
                if n_u > 30 or (row_count_total >= 15 and n_u >= int(0.85 * row_count_total)):
                    excluded.add(resolved)
                    continue
        sanitized_features.append(resolved)
        seen_f.add(resolved)
    if not sanitized_features:
        sanitized_features = [c for c in default_plan.feature_columns if c not in excluded]

    # Enforce task_type / split_strategy consistency with target data type & pivot mode
    target_stat = stats_by_col.get(target_col)
    target_unique = int(target_stat.get("n_unique") or 10) if target_stat and target_stat.get("n_unique") is not None else 10
    target_is_num = _col_is_numeric_from_stats(target_stat, sample_rows, target_col)

    if pivot_to_statistical_insight or effective_split == "descriptive_inference":
        task_type: Literal["regression", "classification", "descriptive_inference"] = "descriptive_inference"
        split_strategy: Literal["temporal", "grouped", "stratified", "descriptive_inference"] = "descriptive_inference"
    else:
        task_type = plan.task_type
        split_strategy = _normalize_split_strategy(plan.split_strategy, fallback=effective_split, pivot_mode=False)
        if task_type == "classification" and (target_unique < 2 or (target_is_num and target_unique > 12)):
            task_type = "regression"
        elif task_type != "classification" and not target_is_num and 2 <= target_unique <= 12:
            task_type = "classification"
        if task_type == "descriptive_inference":
            split_strategy = "descriptive_inference"

    # Never enable target lags in descriptive/econometric inference when exogenous features exist
    use_target_lags = bool(plan.use_target_lags)
    if task_type in {"descriptive_inference", "classification"} or date_col is None:
        use_target_lags = False

    # Sanitize derived_features (strictly causal, no contemporaneous target leakage!)
    safe_derived: list[DerivedFeatureSpec] = []
    used_names = set(columns)
    for idx, feat in enumerate(plan.derived_features[:8]):
        src = _resolve_col(feat.source_column)
        if not src:
            continue
        sec = _resolve_col(feat.secondary_column) if feat.secondary_column else None
        if feat.op in {"ratio", "diff"} and feat.secondary_column and not sec:
            continue
        # Block any target-derived feature except strictly causal past lags/rollings when opted-in
        is_allowed_target_lag = (
            use_target_lags
            and src == target_col
            and sec is None
            and feat.op in {"lag", "rolling_mean", "rolling_std"}
        )
        if (src == target_col or sec == target_col) and not is_allowed_target_lag:
            continue
        if feat.op in {"lag", "rolling_mean", "rolling_std"} and date_col is None:
            continue
        clean_name = _safe_feature_name(feat.name, f"d{idx}")
        if clean_name in used_names:
            clean_name = f"{clean_name}_{idx}"
        used_names.add(clean_name)
        safe_derived.append(
            DerivedFeatureSpec(
                name=clean_name,
                op=feat.op,
                source_column=src,
                secondary_column=sec,
                window=max(1, min(24, int(feat.window))),
            )
        )

    # Enforce metric & candidate model compatibility
    if task_type == "classification":
        primary_metric: Literal["MAE", "RMSE", "sMAPE", "R2", "F1_macro", "ROC_AUC", "Accuracy"] = (
            plan.primary_metric if plan.primary_metric in _CLASSIFICATION_METRICS else default_plan.primary_metric
        )
        if primary_metric == "ROC_AUC" and target_unique != 2:
            primary_metric = "F1_macro"
        candidates = [m for m in plan.candidate_models if m in _CLASSIFICATION_MODELS]
        if len(candidates) < 2:
            candidates = list(_CLASSIFICATION_MODELS)
    elif task_type == "descriptive_inference":
        primary_metric = plan.primary_metric if plan.primary_metric in {"MAE", "RMSE", "sMAPE"} else "MAE"
        candidates = [m for m in plan.candidate_models if m in _DESCRIPTIVE_MODELS]
        if not candidates or "ols_inference" not in candidates:
            candidates = ["ols_inference", "ridge"]
        elif len(candidates) < 2:
            candidates.append("ridge")
    else:
        primary_metric = plan.primary_metric if plan.primary_metric in _REGRESSION_METRICS else default_plan.primary_metric
        candidates = [m for m in plan.candidate_models if m in _REGRESSION_MODELS]
        if len(candidates) < 2:
            candidates = ["ridge", "random_forest", "hist_gb"]

    return ModelingPlan(
        target_column=target_col,
        date_column=date_col,
        group_column=group_col,
        feature_columns=sanitized_features,
        exclude_columns=sorted(excluded),
        task_type=task_type,
        split_strategy=split_strategy,
        primary_metric=primary_metric,
        use_target_lags=use_target_lags,
        derived_features=safe_derived,
        candidate_models=candidates,  # type: ignore[arg-type]
        rationale=plan.rationale or default_plan.rationale,
    )


def _render_plan_features_py(
    *,
    plan: ModelingPlan,
    processed_dataset_path: str,
) -> str:
    """Compile a sanitized ModelingPlan into a clean, ruff-valid, leak-free `src/features/build_features.py`."""
    plan_json = json.dumps(plan.model_dump(mode="json"), indent=2, ensure_ascii=False)
    return f'''"""Spec-driven leak-free feature engineering module (compiled deterministically)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / {processed_dataset_path!r}
MODELING_PLAN: dict[str, Any] = json.loads({plan_json!r})

_GEO_OR_ID_EXACT = frozenset(
    {{
        "region", "región", "provincia", "comuna", "distrito", "pais", "país",
        "country", "estado", "state", "municipio", "localidad", "zona",
        "circunscripcion", "territorio", "id", "row_id", "record_id", "uuid",
        "cut", "codigo", "código", "code", "cod", "fips", "geoid", "geo_id",
        "zip", "zipcode", "zip_code", "postal_code", "codigo_postal", "iso",
        "iso2", "iso3", "iso_code", "ubigeo", "ine_code", "codigo_ine",
    }}
)
_CODE_PREFIXES = ("cod_", "codigo_", "código_", "code_", "cut_", "id_", "geo_", "ine_", "zip_", "fips_", "iso_")
_CODE_SUFFIXES = ("_cod", "_codigo", "_código", "_code", "_cut", "_id", "_geo", "_ine", "_fips", "_iso", "_zip", "_postal")


def _is_categorical_or_id_code(col: str) -> bool:
    low = re.sub(r"[-\\s]+", "_", str(col or "").strip().lower()).strip("_")
    if not low:
        return False
    return low in _GEO_OR_ID_EXACT or low.startswith(_CODE_PREFIXES) or low.endswith(_CODE_SUFFIXES)


def _format_discrete_code_series(series: pd.Series) -> pd.Series:
    def _fmt(v: Any) -> str:
        if pd.isna(v):
            return "missing"
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        text = str(v).strip()
        if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
            return text[:-2]
        return text

    return series.map(_fmt)


def _apply_derived_feature(df: pd.DataFrame, spec: dict[str, Any]) -> pd.Series | None:
    """Apply a single declarative, strictly causal derived feature transformation."""
    op = str(spec["op"])
    src = str(spec["source_column"])
    sec = spec.get("secondary_column")
    window = max(1, int(spec.get("window") or 1))
    if src not in df.columns:
        return None
    s = pd.to_numeric(df[src], errors="coerce")
    if s.notna().sum() < 4:
        return None

    if op == "lag":
        return s.shift(window)
    if op == "rolling_mean":
        return s.shift(1).rolling(window=max(2, window), min_periods=2).mean()
    if op == "rolling_std":
        return s.shift(1).rolling(window=max(2, window), min_periods=2).std()
    if op == "diff":
        if sec and sec in df.columns:
            s2 = pd.to_numeric(df[sec], errors="coerce")
            return s - s2
        return s.diff(window)
    if op == "pct_change":
        out = s.pct_change(periods=window).replace([np.inf, -np.inf], np.nan)
        return out
    if op == "ratio":
        if not sec or sec not in df.columns:
            return None
        s2 = pd.to_numeric(df[sec], errors="coerce").replace(0.0, np.nan)
        return (s / s2).replace([np.inf, -np.inf], np.nan)
    if op == "log1p":
        return np.log1p(np.clip(s, a_min=0.0, a_max=None))
    return None


def load_and_prepare_features(
    data_path: Path = DATA_PATH,
    split_strategy: str | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series | None, dict[str, Any]]:
    """Load processed CSV and compile strictly causal, leak-free features from MODELING_PLAN."""
    df = pd.read_csv(data_path)
    if df.empty:
        raise ValueError(f"Processed dataset is empty: {{data_path}}")

    effective_split = split_strategy or str(MODELING_PLAN["split_strategy"])
    task_type = str(MODELING_PLAN["task_type"])
    target_col = str(MODELING_PLAN["target_column"])
    date_col = MODELING_PLAN.get("date_column")
    group_col = MODELING_PLAN.get("group_column")

    if target_col not in df.columns:
        raise ValueError(f"Target column '{{target_col}}' not found in {{list(df.columns)}}")

    if date_col and date_col in df.columns:
        df["_parsed_date"] = pd.to_datetime(df[date_col], errors="coerce", utc=True)
        df = df.sort_values("_parsed_date", kind="mergesort").reset_index(drop=True)
    else:
        date_col = None

    class_labels: list[str] = []
    if task_type == "classification":
        df = df.dropna(subset=[target_col]).reset_index(drop=True)
        codes, uniques = pd.factorize(df[target_col].astype(str), sort=True)
        df["_target_encoded"] = codes.astype(int)
        class_labels = [str(u) for u in uniques]
        target_series_full = df["_target_encoded"]
    else:
        df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
        df = df.dropna(subset=[target_col]).reset_index(drop=True)
        target_series_full = df[target_col].astype(float)

    if len(df) < 8:
        raise ValueError(f"Insufficient non-null target rows ({{len(df)}}) for modeling.")

    groups = (
        df[group_col].astype(str)
        if (effective_split == "grouped" and group_col and group_col in df.columns)
        else None
    )

    feature_df = pd.DataFrame(index=df.index)
    planned_features = [c for c in MODELING_PLAN.get("feature_columns", []) if c in df.columns]

    # 1. Include validated exogenous features (never treat geo/ID codes as continuous numbers!)
    for col in planned_features:
        if col in {{target_col, date_col, "_parsed_date", "_target_encoded"}}:
            continue
        n_uniq = int(df[col].nunique(dropna=True))
        if df[col].isna().mean() > 0.80 or n_uniq < 2:
            continue
        if _is_categorical_or_id_code(col):
            # Drop row-unique / high-cardinality territorial or ID codes (e.g. codigo_comuna)
            if n_uniq > 30 or (len(df) >= 15 and n_uniq >= int(0.85 * len(df))):
                continue
            # Keep low-cardinality discrete geo codes (e.g. region 1..16) strictly as categorical
            feature_df[col] = _format_discrete_code_series(df[col])
            continue
        num_s = pd.to_numeric(df[col], errors="coerce")
        if num_s.notna().mean() >= 0.80:
            if task_type != "classification":
                valid_mask = num_s.notna() & target_series_full.notna()
                if valid_mask.sum() >= 10:
                    corr = float(num_s[valid_mask].corr(target_series_full[valid_mask]))
                    if math.isfinite(corr) and abs(corr) > 0.985:
                        continue
            feature_df[col] = num_s
        elif n_uniq <= 30:
            feature_df[col] = df[col].astype(str)

    # 2. Apply declarative derived features (strictly causal)
    for feat_spec in MODELING_PLAN.get("derived_features", []):
        derived = _apply_derived_feature(df, feat_spec)
        if derived is None:
            continue
        if derived.isna().mean() <= 0.80 and derived.nunique(dropna=True) >= 2:
            if task_type != "classification":
                valid_mask = derived.notna() & target_series_full.notna()
                if valid_mask.sum() >= 10:
                    corr = float(derived[valid_mask].corr(target_series_full[valid_mask]))
                    if math.isfinite(corr) and abs(corr) > 0.985:
                        continue
            feature_df[str(feat_spec["name"])] = derived

    # 3. Optional calendar features & strictly causal target lags (when opted-in or univariate)
    if date_col is not None:
        dt = pd.to_datetime(df["_parsed_date"], errors="coerce", utc=True)
        if feature_df.shape[1] == 0 or bool(MODELING_PLAN.get("use_target_lags")):
            feature_df["time_index"] = np.arange(len(df), dtype=float)
        if pd.api.types.is_datetime64_any_dtype(dt):
            if dt.dt.month.nunique(dropna=True) >= 2 and (
                feature_df.shape[1] <= 2 or bool(MODELING_PLAN.get("use_target_lags"))
            ):
                months = dt.dt.month.fillna(1).astype(float)
                feature_df["month_sin"] = np.sin(2.0 * np.pi * months / 12.0)
                feature_df["month_cos"] = np.cos(2.0 * np.pi * months / 12.0)
            if dt.dt.year.nunique(dropna=True) >= 2 and feature_df.shape[1] <= 2:
                feature_df["year_num"] = dt.dt.year.astype(float)

        need_target_lags = bool(MODELING_PLAN.get("use_target_lags")) or (
            feature_df.shape[1] == 0 and task_type == "regression"
        )
        if need_target_lags and task_type != "classification":
            y_num = target_series_full.astype(float)
            feature_df["target_lag_1"] = y_num.shift(1)
            feature_df["target_lag_2"] = y_num.shift(2)
            if len(df) >= 15:
                feature_df["target_lag_3"] = y_num.shift(3)
                feature_df["target_roll_mean_3"] = y_num.shift(1).rolling(3, min_periods=2).mean()
            valid_rows = feature_df["target_lag_2"].notna()
            if valid_rows.sum() >= 8:
                feature_df = feature_df.loc[valid_rows].reset_index(drop=True)
                df = df.loc[valid_rows].reset_index(drop=True)
                target_series_full = target_series_full.loc[valid_rows].reset_index(drop=True)
                if groups is not None:
                    groups = groups.loc[valid_rows].reset_index(drop=True)

    keep_cols = [
        c
        for c in feature_df.columns
        if feature_df[c].isna().mean() <= 0.80 and feature_df[c].nunique(dropna=True) >= 2
    ]
    feature_df = feature_df[keep_cols].copy()
    if feature_df.shape[1] == 0:
        feature_df["row_order_index"] = np.arange(len(df), dtype=float)

    y = (
        target_series_full.astype(int).reset_index(drop=True)
        if task_type == "classification"
        else target_series_full.astype(float).reset_index(drop=True)
    )
    meta: dict[str, Any] = {{
        "target_column": target_col,
        "date_column": date_col,
        "group_column": group_col,
        "task_type": task_type,
        "split_strategy": effective_split,
        "primary_metric": str(MODELING_PLAN["primary_metric"]),
        "class_labels": class_labels,
        "row_count": len(df),
        "feature_names": list(feature_df.columns),
    }}
    return feature_df, y, groups, meta


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Return an unfitted ColumnTransformer with leak-free median/most-frequent imputation."""
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")
'''


def _render_plan_train_py(*, plan: ModelingPlan) -> str:
    """Compile a sanitized ModelingPlan into a leak-free, ruff-clean `src/models/train.py`."""
    split = plan.split_strategy
    task_type = plan.task_type
    primary_metric = plan.primary_metric

    if split == "grouped":
        splitter_import = "from sklearn.model_selection import GroupKFold"
        splitter_body = '''    n_samples = len(X)
    if groups is not None and groups.nunique() >= 2:
        effective_groups = groups
    else:
        block_size = max(1, n_samples // 4)
        effective_groups = pd.Series(np.arange(n_samples) // block_size)
    n_splits = min(5, max(2, int(effective_groups.nunique())))
    splitter = GroupKFold(n_splits=n_splits)
    return list(splitter.split(X, groups=effective_groups)), "grouped"'''
    elif split == "temporal" or (split == "descriptive_inference" and plan.date_column is not None):
        splitter_import = "from sklearn.model_selection import TimeSeriesSplit"
        splitter_body = f'''    n_splits = min(4, max(2, len(X) // 8))
    splitter = TimeSeriesSplit(n_splits=n_splits)
    return list(splitter.split(X)), {split!r}'''
    elif task_type == "classification":
        splitter_import = "from sklearn.model_selection import StratifiedKFold"
        splitter_body = '''    min_class_count = int(y.value_counts().min())
    n_splits = min(5, max(2, min_class_count))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    return list(splitter.split(X, y)), "stratified"'''
    else:
        splitter_import = "from sklearn.model_selection import KFold"
        splitter_body = f'''    n_splits = min(5, max(2, len(X) // 6))
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    return list(splitter.split(X)), {split!r}'''

    if task_type == "classification":
        return f'''"""Spec-driven leak-free classification pipeline (compiled deterministically)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
{splitter_import}
from sklearn.pipeline import Pipeline

from src.features.build_features import build_preprocessor, load_and_prepare_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLIT_STRATEGY = {split!r}
PRIMARY_METRIC = {primary_metric!r}
CANDIDATE_KEYS = {list(plan.candidate_models)!r}


def _build_splits(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series | None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
{splitter_body}


def _make_candidates() -> list[tuple[str, Any, bool]]:
    registry: dict[str, tuple[str, Any]] = {{
        "logistic_regression": ("LogisticRegression_L2", LogisticRegression(max_iter=500, random_state=42)),
        "rf_classifier": (
            "RandomForestClassifier",
            RandomForestClassifier(n_estimators=80, max_depth=5, min_samples_leaf=2, random_state=42),
        ),
        "hist_gb_classifier": (
            "HistGradientBoostingClassifier",
            HistGradientBoostingClassifier(max_depth=4, max_iter=80, random_state=42),
        ),
    }}
    items: list[tuple[str, Any, bool]] = [
        ("DummyMostFrequentBaseline", DummyClassifier(strategy="most_frequent"), True)
    ]
    for key in CANDIDATE_KEYS:
        if key in registry:
            cname, est = registry[key]
            items.append((cname, est, False))
    if len(items) < 2:
        items.append(registry["logistic_regression"] + (False,))
    return items


def _evaluate_candidate(
    name: str,
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    is_baseline: bool,
) -> tuple[dict[str, Any], np.ndarray]:
    oof_preds = np.full(len(y), np.nan, dtype=float)
    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []
    y_prob_parts: list[np.ndarray] = []

    for train_idx, test_idx in splits:
        if y.iloc[train_idx].nunique() < 2:
            continue
        pipe = Pipeline([("prep", build_preprocessor(X)), ("model", estimator)])
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = np.asarray(pipe.predict(X.iloc[test_idx]), dtype=int)
        oof_preds[test_idx] = preds.astype(float)
        y_true_parts.append(y.iloc[test_idx].to_numpy(dtype=int))
        y_pred_parts.append(preds)
        if hasattr(pipe, "predict_proba") and y.nunique() == 2:
            proba = np.asarray(pipe.predict_proba(X.iloc[test_idx]), dtype=float)
            if proba.ndim == 2 and proba.shape[1] >= 2:
                y_prob_parts.append(proba[:, 1])

    y_eval = np.concatenate(y_true_parts)
    p_eval = np.concatenate(y_pred_parts)
    f1 = float(f1_score(y_eval, p_eval, average="macro", zero_division=0))
    acc = float(accuracy_score(y_eval, p_eval))
    sec: dict[str, float] = {{"Accuracy": round(acc, 6), "F1_macro": round(f1, 6)}}
    roc = f1
    if y_prob_parts and len(np.unique(y_eval)) == 2:
        probs = np.concatenate(y_prob_parts)
        roc_val = float(roc_auc_score(y_eval, probs))
        if math.isfinite(roc_val):
            roc = roc_val
            sec["ROC_AUC"] = round(roc_val, 6)

    metric_lookup = {{"F1_macro": f1, "Accuracy": acc, "ROC_AUC": roc}}
    primary_val = float(metric_lookup.get(PRIMARY_METRIC, f1))
    row = {{
        "model_name": name,
        "is_baseline": is_baseline,
        "primary_metric_name": PRIMARY_METRIC,
        "primary_metric_value": round(primary_val, 6),
        "secondary_metrics": sec,
    }}
    return row, oof_preds


def run_training_pipeline() -> dict[str, Any]:
    """Train honest baseline + classification candidates, export joblib/predictions/metrics."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    X, y, groups, meta = load_and_prepare_features(split_strategy=SPLIT_STRATEGY)
    splits, effective_split = _build_splits(X, y, groups)
    candidates = _make_candidates()

    comparisons: list[dict[str, Any]] = []
    oof_map: dict[str, np.ndarray] = {{}}
    estimator_map: dict[str, Any] = {{}}
    for name, est, is_base in candidates:
        row, oof = _evaluate_candidate(name, est, X, y, splits, is_base)
        comparisons.append(row)
        oof_map[name] = oof
        estimator_map[name] = est

    baseline_row = next(r for r in comparisons if r["is_baseline"])
    candidate_rows = [r for r in comparisons if not r["is_baseline"]]
    best_row = max(candidate_rows, key=lambda r: r["primary_metric_value"])
    best_name = str(best_row["model_name"])
    baseline_val = float(baseline_row["primary_metric_value"])
    best_val = float(best_row["primary_metric_value"])
    beats_baseline = bool(best_val > baseline_val)

    last_train_idx, last_test_idx = splits[-1]
    eval_pipe = Pipeline([("prep", build_preprocessor(X)), ("model", estimator_map[best_name])])
    eval_pipe.fit(X.iloc[last_train_idx], y.iloc[last_train_idx])
    perm = permutation_importance(
        eval_pipe,
        X.iloc[last_test_idx],
        y.iloc[last_test_idx],
        n_repeats=5,
        random_state=42,
        scoring="f1_macro",
    )
    top_features = [
        {{
            "feature": str(fname),
            "importance": round(abs(float(imp)) if math.isfinite(float(imp)) else 0.0, 6),
            "method": "permutation_importance",
        }}
        for fname, imp in sorted(
            zip(X.columns, perm.importances_mean, strict=False),
            key=lambda kv: abs(float(kv[1])),
            reverse=True,
        )[:10]
    ]

    final_pipe = Pipeline([("prep", build_preprocessor(X)), ("model", estimator_map[best_name])])
    final_pipe.fit(X, y)
    joblib.dump(final_pipe, MODELS_DIR / "best_model.joblib")

    best_oof = oof_map[best_name]
    full_preds = np.asarray(final_pipe.predict(X), dtype=float)
    pred_df = pd.DataFrame(
        {{
            "row_index": np.arange(len(y)),
            "actual": y.to_numpy(dtype=int),
            "prediction": np.where(np.isfinite(best_oof), best_oof, full_preds),
            "is_out_of_fold": np.isfinite(best_oof),
        }}
    )
    pred_df.to_csv(PROCESSED_DIR / "predictions.csv", index=False)

    metrics_payload: dict[str, Any] = {{
        "split_strategy": effective_split,
        "primary_metric_name": PRIMARY_METRIC,
        "higher_is_better": True,
        "baseline_metric_value": round(baseline_val, 6),
        "best_model_name": best_name,
        "best_model_metric_value": round(best_val, 6),
        "beats_baseline": beats_baseline,
        "target_column": str(meta["target_column"]),
        "sample_size": len(y),
        "n_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "comparisons": comparisons,
        "top_features_or_shap": top_features,
        "exported_artifacts": [
            "models/best_model.joblib",
            "models/modeling_metrics.json",
            "data/processed/predictions.csv",
        ],
    }}
    (MODELS_DIR / "modeling_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metrics_payload


if __name__ == "__main__":
    summary = run_training_pipeline()
    print(
        f"Trained {{summary['best_model_name']}} | {{summary['primary_metric_name']}}="
        f"{{summary['best_model_metric_value']:.4f}} vs baseline={{summary['baseline_metric_value']:.4f}}"
    )
'''

    if task_type == "descriptive_inference":
        return f'''"""Spec-driven econometric & statistical inference pipeline (compiled deterministically)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
{splitter_import}
from sklearn.pipeline import Pipeline

from src.features.build_features import build_preprocessor, load_and_prepare_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLIT_STRATEGY = "descriptive_inference"
PRIMARY_METRIC = {primary_metric!r}


def _build_splits(
    X: pd.DataFrame,
    groups: pd.Series | None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
{splitter_body}


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 1e-9
    if not np.any(mask):
        return 0.0
    return float(np.mean(200.0 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]))


def _evaluate_candidate(
    name: str,
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    is_baseline: bool,
) -> tuple[dict[str, Any], np.ndarray]:
    oof_preds = np.full(len(y), np.nan, dtype=float)
    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []

    for train_idx, test_idx in splits:
        pipe = Pipeline([("prep", build_preprocessor(X)), ("model", estimator)])
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = np.asarray(pipe.predict(X.iloc[test_idx]), dtype=float)
        oof_preds[test_idx] = preds
        y_true_parts.append(y.iloc[test_idx].to_numpy(dtype=float))
        y_pred_parts.append(preds)

    y_eval = np.concatenate(y_true_parts)
    p_eval = np.concatenate(y_pred_parts)
    mae = float(mean_absolute_error(y_eval, p_eval))
    rmse = float(root_mean_squared_error(y_eval, p_eval))
    smape = _smape(y_eval, p_eval)
    r2 = float(r2_score(y_eval, p_eval)) if len(y_eval) >= 2 and np.std(y_eval) > 0 else 0.0
    if not math.isfinite(r2):
        r2 = 0.0

    metric_lookup = {{"MAE": mae, "RMSE": rmse, "sMAPE": smape}}
    primary_val = float(metric_lookup.get(PRIMARY_METRIC, mae))
    row = {{
        "model_name": name,
        "is_baseline": is_baseline,
        "primary_metric_name": PRIMARY_METRIC,
        "primary_metric_value": round(primary_val, 6),
        "secondary_metrics": {{
            "MAE": round(mae, 6),
            "RMSE": round(rmse, 6),
            "R2": round(r2, 6),
        }},
    }}
    return row, oof_preds


def _compute_statistical_effects(X: pd.DataFrame, y: pd.Series) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute standardized OLS (with 95% CI & p-values when valid) or Ridge effect sizes."""
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    inference_summary: dict[str, Any] = {{"method": "ridge_standardized_coef", "coefficients": []}}

    design_parts: list[pd.DataFrame] = []
    if num_cols:
        x_num_raw = X[num_cols].apply(pd.to_numeric, errors="coerce")
        design_parts.append(x_num_raw.fillna(x_num_raw.median(numeric_only=True)).fillna(0.0))
    if cat_cols:
        # Encode low-cardinality discrete categories (e.g. region) as clean indicator dummies
        cat_frame = X[cat_cols].fillna("missing").astype(str)
        dummies = pd.get_dummies(cat_frame, drop_first=True, dtype=float)
        if dummies.shape[1] > 20:
            top_dummy_cols = list(dummies.sum().sort_values(ascending=False).head(20).index)
            dummies = dummies[top_dummy_cols]
        if dummies.shape[1] > 0:
            design_parts.append(dummies)

    if not design_parts:
        return [
            {{"feature": str(c), "importance": 0.0, "method": "descriptive_profile"}}
            for c in X.columns[:10]
        ], inference_summary

    x_num = pd.concat(design_parts, axis=1)
    stds = x_num.std(ddof=0).replace(0.0, np.nan)
    valid_cols = [c for c in x_num.columns if pd.notna(stds.get(c))]
    if not valid_cols:
        return [
            {{"feature": str(c), "importance": 0.0, "method": "descriptive_profile"}}
            for c in X.columns[:10]
        ], inference_summary

    x_std = (x_num[valid_cols] - x_num[valid_cols].mean()) / stds[valid_cols]
    y_num = y.astype(float)
    y_std_val = float(y_num.std(ddof=0))
    y_std = (y_num - float(y_num.mean())) / (y_std_val if y_std_val > 1e-12 else 1.0)

    effects: list[dict[str, Any]] = []
    if len(y_std) > len(valid_cols) + 4:
        try:
            import statsmodels.api as sm  # type: ignore[import-untyped]

            design = sm.add_constant(x_std, has_constant="add")
            ols_fit = sm.OLS(y_std, design).fit()
            ci = ols_fit.conf_int()
            coef_rows: list[dict[str, Any]] = []
            for col in valid_cols:
                beta = float(ols_fit.params.get(col, 0.0))
                pval = float(ols_fit.pvalues.get(col, 1.0))
                lo = float(ci.loc[col, 0]) if col in ci.index else beta
                hi = float(ci.loc[col, 1]) if col in ci.index else beta
                if not math.isfinite(beta):
                    beta = 0.0
                if not math.isfinite(pval):
                    pval = 1.0
                coef_rows.append(
                    {{
                        "feature": str(col),
                        "standardized_beta": round(beta, 6),
                        "p_value": round(pval, 6),
                        "ci_95_low": round(lo if math.isfinite(lo) else beta, 6),
                        "ci_95_high": round(hi if math.isfinite(hi) else beta, 6),
                    }}
                )
                effects.append(
                    {{
                        "feature": str(col),
                        "importance": round(abs(beta), 6),
                        "standardized_beta": round(beta, 6),
                        "p_value": round(pval, 6),
                        "method": "standardized_ols_coef",
                    }}
                )
            r2_in = float(ols_fit.rsquared) if math.isfinite(float(ols_fit.rsquared)) else 0.0
            inference_summary = {{
                "method": "standardized_ols_inference",
                "in_sample_r2": round(r2_in, 6),
                "n_obs": int(len(y_std)),
                "coefficients": coef_rows,
            }}
        except Exception:
            effects = []

    if not effects:
        reg = Ridge(alpha=1.0)
        reg.fit(x_std, y_std)
        coef_rows = []
        for col, coef in zip(valid_cols, reg.coef_, strict=False):
            beta = float(coef) if math.isfinite(float(coef)) else 0.0
            coef_rows.append({{"feature": str(col), "standardized_beta": round(beta, 6)}})
            effects.append(
                {{
                    "feature": str(col),
                    "importance": round(abs(beta), 6),
                    "standardized_beta": round(beta, 6),
                    "method": "ridge_standardized_coef",
                }}
            )
        inference_summary = {{
            "method": "ridge_standardized_coef",
            "n_obs": int(len(y_std)),
            "coefficients": coef_rows,
        }}

    effects.sort(key=lambda item: float(item["importance"]), reverse=True)
    return effects[:12], inference_summary


def run_training_pipeline() -> dict[str, Any]:
    """Run honest econometric/descriptive inference against a null benchmark and export artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    X, y, groups, meta = load_and_prepare_features(split_strategy=SPLIT_STRATEGY)
    splits, effective_split = _build_splits(X, groups)

    candidates: list[tuple[str, Any, bool]] = [
        ("NullMeanBenchmark", DummyRegressor(strategy="mean"), True),
        ("OLS_Statistical_Inference", Ridge(alpha=1e-3), False),
        ("Ridge_Econometric_L2", Ridge(alpha=1.0), False),
    ]

    comparisons: list[dict[str, Any]] = []
    oof_map: dict[str, np.ndarray] = {{}}
    estimator_map: dict[str, Any] = {{}}
    for name, est, is_base in candidates:
        row, oof = _evaluate_candidate(name, est, X, y, splits, is_base)
        comparisons.append(row)
        oof_map[name] = oof
        estimator_map[name] = est

    baseline_row = next(r for r in comparisons if r["is_baseline"])
    candidate_rows = [r for r in comparisons if not r["is_baseline"]]
    best_row = min(candidate_rows, key=lambda r: r["primary_metric_value"])
    best_name = str(best_row["model_name"])
    baseline_val = float(baseline_row["primary_metric_value"])
    best_val = float(best_row["primary_metric_value"])
    beats_baseline = bool(best_val < baseline_val)

    top_features, inference_summary = _compute_statistical_effects(X, y)

    final_pipe = Pipeline([("prep", build_preprocessor(X)), ("model", estimator_map[best_name])])
    final_pipe.fit(X, y)
    joblib.dump(final_pipe, MODELS_DIR / "best_model.joblib")

    best_oof = oof_map[best_name]
    full_preds = np.asarray(final_pipe.predict(X), dtype=float)
    pred_df = pd.DataFrame(
        {{
            "row_index": np.arange(len(y)),
            "actual": y.to_numpy(dtype=float),
            "prediction": np.where(np.isfinite(best_oof), best_oof, full_preds),
            "is_out_of_fold": np.isfinite(best_oof),
        }}
    )
    pred_df.to_csv(PROCESSED_DIR / "predictions.csv", index=False)

    metrics_payload: dict[str, Any] = {{
        "split_strategy": effective_split,
        "primary_metric_name": PRIMARY_METRIC,
        "higher_is_better": False,
        "baseline_metric_value": round(baseline_val, 6),
        "best_model_name": best_name,
        "best_model_metric_value": round(best_val, 6),
        "beats_baseline": beats_baseline,
        "target_column": str(meta["target_column"]),
        "sample_size": len(y),
        "n_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "comparisons": comparisons,
        "top_features_or_shap": top_features,
        "statistical_inference": inference_summary,
        "exported_artifacts": [
            "models/best_model.joblib",
            "models/modeling_metrics.json",
            "data/processed/predictions.csv",
        ],
    }}
    (MODELS_DIR / "modeling_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metrics_payload


if __name__ == "__main__":
    summary = run_training_pipeline()
    print(
        f"Inference {{summary['best_model_name']}} | {{summary['primary_metric_name']}}="
        f"{{summary['best_model_metric_value']:.4f}} vs null={{summary['baseline_metric_value']:.4f}}"
    )
'''

    # Default: regression
    higher_is_better = primary_metric == "R2"
    return f'''"""Spec-driven leak-free regression pipeline (compiled deterministically)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
{splitter_import}
from sklearn.pipeline import Pipeline

from src.features.build_features import build_preprocessor, load_and_prepare_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLIT_STRATEGY = {split!r}
PRIMARY_METRIC = {primary_metric!r}
HIGHER_IS_BETTER = {higher_is_better!r}
CANDIDATE_KEYS = {list(plan.candidate_models)!r}


def _build_splits(
    X: pd.DataFrame,
    groups: pd.Series | None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
{splitter_body}


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 1e-9
    if not np.any(mask):
        return 0.0
    return float(np.mean(200.0 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]))


def _make_candidates() -> list[tuple[str, Any, bool]]:
    registry: dict[str, tuple[str, Any]] = {{
        "ridge": ("Ridge_L2_alpha1", Ridge(alpha=1.0)),
        "lasso": ("Lasso_L1_alpha0.1", Lasso(alpha=0.1, max_iter=2000, random_state=42)),
        "random_forest": (
            "RandomForestRegressor",
            RandomForestRegressor(n_estimators=80, max_depth=4, min_samples_leaf=2, random_state=42),
        ),
        "hist_gb": (
            "HistGradientBoostingRegressor",
            HistGradientBoostingRegressor(max_depth=4, max_iter=80, random_state=42),
        ),
    }}
    items: list[tuple[str, Any, bool]] = [
        ("DummyMedianBaseline", DummyRegressor(strategy="median"), True),
    ]
    for key in CANDIDATE_KEYS:
        if key in registry:
            cname, est = registry[key]
            items.append((cname, est, False))
    if not any(name == "Ridge_L2_alpha10" for name, _, _ in items):
        items.append(("Ridge_L2_alpha10", Ridge(alpha=10.0), False))
    return items


def _evaluate_candidate(
    name: str,
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    is_baseline: bool,
) -> tuple[dict[str, Any], np.ndarray]:
    oof_preds = np.full(len(y), np.nan, dtype=float)
    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []

    for train_idx, test_idx in splits:
        pipe = Pipeline([("prep", build_preprocessor(X)), ("model", estimator)])
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = np.asarray(pipe.predict(X.iloc[test_idx]), dtype=float)
        oof_preds[test_idx] = preds
        y_true_parts.append(y.iloc[test_idx].to_numpy(dtype=float))
        y_pred_parts.append(preds)

    y_eval = np.concatenate(y_true_parts)
    p_eval = np.concatenate(y_pred_parts)
    mae = float(mean_absolute_error(y_eval, p_eval))
    rmse = float(root_mean_squared_error(y_eval, p_eval))
    smape = _smape(y_eval, p_eval)
    r2 = float(r2_score(y_eval, p_eval)) if len(y_eval) >= 2 and np.std(y_eval) > 0 else 0.0
    if not math.isfinite(r2):
        r2 = 0.0

    metric_lookup = {{"MAE": mae, "RMSE": rmse, "sMAPE": smape, "R2": r2}}
    primary_val = float(metric_lookup.get(PRIMARY_METRIC, mae))
    row = {{
        "model_name": name,
        "is_baseline": is_baseline,
        "primary_metric_name": PRIMARY_METRIC,
        "primary_metric_value": round(primary_val, 6),
        "secondary_metrics": {{
            "MAE": round(mae, 6),
            "RMSE": round(rmse, 6),
            "R2": round(r2, 6),
        }},
    }}
    return row, oof_preds


def run_training_pipeline() -> dict[str, Any]:
    """Train honest baseline + candidate models, export joblib/predictions/metrics."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    X, y, groups, meta = load_and_prepare_features(split_strategy=SPLIT_STRATEGY)
    splits, effective_split = _build_splits(X, groups)
    candidates = _make_candidates()

    comparisons: list[dict[str, Any]] = []
    oof_map: dict[str, np.ndarray] = {{}}
    estimator_map: dict[str, Any] = {{}}
    for name, est, is_base in candidates:
        row, oof = _evaluate_candidate(name, est, X, y, splits, is_base)
        comparisons.append(row)
        oof_map[name] = oof
        estimator_map[name] = est

    baseline_row = next(r for r in comparisons if r["is_baseline"])
    candidate_rows = [r for r in comparisons if not r["is_baseline"]]
    best_row = (
        max(candidate_rows, key=lambda r: r["primary_metric_value"])
        if HIGHER_IS_BETTER
        else min(candidate_rows, key=lambda r: r["primary_metric_value"])
    )
    best_name = str(best_row["model_name"])
    baseline_val = float(baseline_row["primary_metric_value"])
    best_val = float(best_row["primary_metric_value"])
    beats_baseline = bool(best_val > baseline_val if HIGHER_IS_BETTER else best_val < baseline_val)

    last_train_idx, last_test_idx = splits[-1]
    eval_pipe = Pipeline([("prep", build_preprocessor(X)), ("model", estimator_map[best_name])])
    eval_pipe.fit(X.iloc[last_train_idx], y.iloc[last_train_idx])

    perm = permutation_importance(
        eval_pipe,
        X.iloc[last_test_idx],
        y.iloc[last_test_idx],
        n_repeats=5,
        random_state=42,
        scoring="neg_mean_absolute_error",
    )
    top_features = [
        {{
            "feature": str(fname),
            "importance": round(abs(float(imp)) if math.isfinite(float(imp)) else 0.0, 6),
            "method": "permutation_importance",
        }}
        for fname, imp in sorted(
            zip(X.columns, perm.importances_mean, strict=False),
            key=lambda kv: abs(float(kv[1])),
            reverse=True,
        )[:10]
    ]

    final_pipe = Pipeline([("prep", build_preprocessor(X)), ("model", estimator_map[best_name])])
    final_pipe.fit(X, y)
    joblib.dump(final_pipe, MODELS_DIR / "best_model.joblib")

    best_oof = oof_map[best_name]
    full_preds = np.asarray(final_pipe.predict(X), dtype=float)
    pred_df = pd.DataFrame(
        {{
            "row_index": np.arange(len(y)),
            "actual": y.to_numpy(dtype=float),
            "prediction": np.where(np.isfinite(best_oof), best_oof, full_preds),
            "is_out_of_fold": np.isfinite(best_oof),
        }}
    )
    pred_df.to_csv(PROCESSED_DIR / "predictions.csv", index=False)

    metrics_payload: dict[str, Any] = {{
        "split_strategy": effective_split,
        "primary_metric_name": PRIMARY_METRIC,
        "higher_is_better": HIGHER_IS_BETTER,
        "baseline_metric_value": round(baseline_val, 6),
        "best_model_name": best_name,
        "best_model_metric_value": round(best_val, 6),
        "beats_baseline": beats_baseline,
        "target_column": str(meta["target_column"]),
        "sample_size": len(y),
        "n_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "comparisons": comparisons,
        "top_features_or_shap": top_features,
        "exported_artifacts": [
            "models/best_model.joblib",
            "models/modeling_metrics.json",
            "data/processed/predictions.csv",
        ],
    }}
    (MODELS_DIR / "modeling_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metrics_payload


if __name__ == "__main__":
    summary = run_training_pipeline()
    print(
        f"Trained {{summary['best_model_name']}} | {{summary['primary_metric_name']}}="
        f"{{summary['best_model_metric_value']:.4f}} vs baseline={{summary['baseline_metric_value']:.4f}}"
    )
'''


def _venv_supports_sklearn(runner: SandboxCodeRunner) -> bool:
    """Return True if the workspace venv has pandas, numpy, scikit-learn, and joblib installed."""
    res = runner.run_command(
        [
            str(runner.venv_manager.python_executable),
            "-c",
            "import pandas, numpy, sklearn, joblib",
        ],
        timeout_seconds=15,
    )
    return res.succeeded


def _render_plan_stdlib_features_py(
    *,
    plan: ModelingPlan,
    processed_dataset_path: str,
) -> str:
    """Pure-stdlib leak-free feature compiler used when pandas/sklearn are unavailable."""
    plan_json = json.dumps(plan.model_dump(mode="json"), indent=2, ensure_ascii=False)
    return f'''"""Spec-driven leak-free feature engineering module (stdlib deterministic engine)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / {processed_dataset_path!r}
MODELING_PLAN: dict[str, Any] = json.loads({plan_json!r})


def _to_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {{"nan", "na", "n/a", "null", "none", "inf", "-inf"}}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 10:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=False))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return num / (dx * dy)


def load_and_prepare_features(
    data_path: Path = DATA_PATH,
    split_strategy: str | None = None,
) -> tuple[list[dict[str, Any]], list[float], list[str] | None, dict[str, Any]]:
    """Load clean CSV and prepare strictly causal numeric/categorical feature rows."""
    with data_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    if not raw_rows:
        raise ValueError(f"Processed dataset is empty: {{data_path}}")

    effective_split = split_strategy or str(MODELING_PLAN["split_strategy"])
    task_type = str(MODELING_PLAN["task_type"])
    target_col = str(MODELING_PLAN["target_column"])
    date_col = MODELING_PLAN.get("date_column")
    group_col = MODELING_PLAN.get("group_column")

    if date_col and date_col in raw_rows[0]:
        raw_rows.sort(key=lambda r: str(r.get(date_col) or ""))
    else:
        date_col = None

    filtered_rows: list[dict[str, Any]] = []
    targets: list[float] = []
    class_labels: list[str] = []
    if task_type == "classification":
        raw_labels = sorted(
            {{str(r.get(target_col) or "").strip() for r in raw_rows if str(r.get(target_col) or "").strip()}}
        )
        label_to_idx = {{lbl: float(i) for i, lbl in enumerate(raw_labels)}}
        class_labels = raw_labels
        for row in raw_rows:
            lbl = str(row.get(target_col) or "").strip()
            if lbl in label_to_idx:
                filtered_rows.append(row)
                targets.append(label_to_idx[lbl])
    else:
        for row in raw_rows:
            y_val = _to_float(row.get(target_col))
            if y_val is not None:
                filtered_rows.append(row)
                targets.append(y_val)

    if len(filtered_rows) < 8:
        raise ValueError(f"Insufficient non-null target rows ({{len(filtered_rows)}}) for modeling.")

    groups = (
        [str(r.get(group_col) or "") for r in filtered_rows]
        if (effective_split == "grouped" and group_col and group_col in filtered_rows[0])
        else None
    )

    planned = [c for c in MODELING_PLAN.get("feature_columns", []) if c in filtered_rows[0]]
    numeric_cols: list[str] = []
    cat_cols: list[str] = []
    _geo_or_id_exact = {{
        "region", "región", "provincia", "comuna", "distrito", "pais", "país",
        "country", "estado", "state", "municipio", "localidad", "zona",
        "circunscripcion", "territorio", "id", "row_id", "record_id", "uuid",
        "cut", "codigo", "código", "code", "cod", "fips", "geoid", "geo_id",
        "zip", "zipcode", "zip_code", "postal_code", "codigo_postal", "iso",
        "iso2", "iso3", "iso_code", "ubigeo", "ine_code", "codigo_ine",
    }}
    _code_prefixes = ("cod_", "codigo_", "código_", "code_", "cut_", "id_", "geo_", "ine_", "zip_", "fips_", "iso_")
    _code_suffixes = ("_cod", "_codigo", "_código", "_code", "_cut", "_id", "_geo", "_ine", "_fips", "_iso", "_zip", "_postal")
    for col in planned:
        if col in {{target_col, date_col}}:
            continue
        low_c = col.strip().lower()
        is_geo_id = low_c in _geo_or_id_exact or low_c.startswith(_code_prefixes) or low_c.endswith(_code_suffixes)
        if is_geo_id:
            uniques = {{str(r.get(col) or "").strip() for r in filtered_rows if str(r.get(col) or "").strip()}}
            if len(uniques) > 30 or (len(filtered_rows) >= 15 and len(uniques) >= int(0.85 * len(filtered_rows))):
                continue
            if len(uniques) >= 2:
                cat_cols.append(col)
            continue
        parsed = [_to_float(r.get(col)) for r in filtered_rows]
        non_null = [v for v in parsed if v is not None]
        if len(non_null) >= max(4, int(0.5 * len(filtered_rows))) and len(set(non_null)) >= 2:
            if task_type != "classification":
                px = [v for v, _ in zip(parsed, targets, strict=False) if v is not None]
                py = [t for v, t in zip(parsed, targets, strict=False) if v is not None]
                corr = _pearson(px, py)
                if corr is not None and abs(corr) > 0.985:
                    continue
            numeric_cols.append(col)
        else:
            uniques = {{str(r.get(col) or "").strip() for r in filtered_rows if str(r.get(col) or "").strip()}}
            if 2 <= len(uniques) <= 20:
                cat_cols.append(col)

    feature_rows: list[dict[str, Any]] = [{{}} for _ in filtered_rows]
    for col in numeric_cols:
        for i, row in enumerate(filtered_rows):
            feature_rows[i][col] = _to_float(row.get(col))
    for col in cat_cols:
        for i, row in enumerate(filtered_rows):
            feature_rows[i][col] = str(row.get(col) or "").strip()

    if date_col is not None and (not numeric_cols and not cat_cols or bool(MODELING_PLAN.get("use_target_lags"))):
        for i in range(len(filtered_rows)):
            feature_rows[i]["time_index"] = float(i)
        if bool(MODELING_PLAN.get("use_target_lags")) or (not numeric_cols and not cat_cols and task_type == "regression"):
            for i in range(len(filtered_rows)):
                feature_rows[i]["target_lag_1"] = targets[i - 1] if i >= 1 else None
                feature_rows[i]["target_lag_2"] = targets[i - 2] if i >= 2 else None
            if len(filtered_rows) >= 10:
                feature_rows = feature_rows[2:]
                targets = targets[2:]
                if groups is not None:
                    groups = groups[2:]

    if not feature_rows[0]:
        for i in range(len(feature_rows)):
            feature_rows[i]["row_order_index"] = float(i)

    meta: dict[str, Any] = {{
        "target_column": target_col,
        "date_column": date_col,
        "group_column": group_col,
        "task_type": task_type,
        "split_strategy": effective_split,
        "primary_metric": str(MODELING_PLAN["primary_metric"]),
        "class_labels": class_labels,
        "row_count": len(targets),
        "feature_names": list(feature_rows[0].keys()),
    }}
    return feature_rows, targets, groups, meta
'''


def _render_plan_stdlib_train_py(*, plan: ModelingPlan) -> str:
    """Pure-stdlib leak-free Ridge/OLS/Baseline training pipeline used when sklearn is unavailable."""
    split = plan.split_strategy
    task_type = plan.task_type
    primary_metric = plan.primary_metric
    higher_is_better = primary_metric in {"R2", "F1_macro", "ROC_AUC", "Accuracy"}

    return f'''"""Spec-driven leak-free training pipeline (stdlib deterministic engine)."""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

from src.features.build_features import load_and_prepare_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLIT_STRATEGY = {split!r}
TASK_TYPE = {task_type!r}
PRIMARY_METRIC = {primary_metric!r}
HIGHER_IS_BETTER = {higher_is_better!r}


def _build_splits(
    n_samples: int,
    groups: list[str] | None,
) -> list[tuple[list[int], list[int]]]:
    if SPLIT_STRATEGY == "grouped" and groups is not None:
        unique_groups = sorted(set(groups))
        if len(unique_groups) >= 2:
            n_folds = min(5, len(unique_groups))
            folds: list[tuple[list[int], list[int]]] = []
            for f_idx in range(n_folds):
                test_g = set(unique_groups[f_idx::n_folds])
                tr = [i for i, g in enumerate(groups) if g not in test_g]
                te = [i for i, g in enumerate(groups) if g in test_g]
                if tr and te:
                    folds.append((tr, te))
            if folds:
                return folds

    if SPLIT_STRATEGY in {{"temporal", "descriptive_inference"}}:
        n_splits = min(4, max(2, n_samples // 8))
        fold_size = max(2, n_samples // (n_splits + 1))
        splits: list[tuple[list[int], list[int]]] = []
        for k in range(1, n_splits + 1):
            tr_end = min(n_samples - 2, fold_size * k)
            te_end = min(n_samples, tr_end + fold_size)
            if tr_end >= 4 and te_end > tr_end:
                splits.append((list(range(0, tr_end)), list(range(tr_end, te_end))))
        if splits:
            return splits

    n_folds = min(5, max(2, n_samples // 6))
    indices = list(range(n_samples))
    folds = []
    for f_idx in range(n_folds):
        te = [i for i in indices if i % n_folds == f_idx]
        tr = [i for i in indices if i % n_folds != f_idx]
        if tr and te:
            folds.append((tr, te))
    return folds


def _fit_encoder_and_matrix(
    rows: list[dict[str, Any]],
    train_idx: list[int],
) -> tuple[list[str], dict[str, tuple[float, float]], list[tuple[str, str]]]:
    cols = list(rows[0].keys())
    num_stats: dict[str, tuple[float, float]] = {{}}
    cat_pairs: list[tuple[str, str]] = []
    for col in cols:
        tr_vals = [rows[i].get(col) for i in train_idx]
        nums = [float(v) for v in tr_vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
        if nums and len(nums) >= max(1, len([v for v in tr_vals if v is not None]) // 2):
            med = statistics.median(nums)
            mean = sum(nums) / len(nums)
            var = sum((x - mean) ** 2 for x in nums) / max(1, len(nums))
            std = math.sqrt(var) if var > 1e-12 else 1.0
            num_stats[col] = (med, std)
        else:
            cats = sorted({{str(v) for v in tr_vals if v is not None and str(v).strip()}})[:12]
            for cat in cats:
                cat_pairs.append((col, cat))
    expanded_names = list(num_stats.keys()) + [f"{{c}}={{v}}" for c, v in cat_pairs]
    return expanded_names, num_stats, cat_pairs


def _transform_rows(
    rows: list[dict[str, Any]],
    indices: list[int],
    num_stats: dict[str, tuple[float, float]],
    cat_pairs: list[tuple[str, str]],
) -> list[list[float]]:
    matrix: list[list[float]] = []
    for i in indices:
        row = rows[i]
        vec: list[float] = [1.0]  # intercept
        for col, (med, std) in num_stats.items():
            raw = row.get(col)
            val = float(raw) if isinstance(raw, (int, float)) and math.isfinite(float(raw)) else med
            vec.append((val - med) / std)
        for col, cat in cat_pairs:
            vec.append(1.0 if str(row.get(col) or "") == cat else 0.0)
        matrix.append(vec)
    return matrix


def _solve_ridge(x_mat: list[list[float]], y_vec: list[float], alpha: float) -> list[float]:
    p = len(x_mat[0])
    a_mat = [[0.0] * p for _ in range(p)]
    b_vec = [0.0] * p
    for row, y_val in zip(x_mat, y_vec, strict=False):
        for r in range(p):
            xr = row[r]
            b_vec[r] += xr * y_val
            for c in range(p):
                a_mat[r][c] += xr * row[c]
    for d in range(1, p):
        a_mat[d][d] += alpha
    a_mat[0][0] += 1e-6

    # Gaussian elimination with partial pivoting
    aug = [a_mat[r] + [b_vec[r]] for r in range(p)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        denom = aug[col][col]
        if abs(denom) < 1e-12:
            continue
        for c in range(col, p + 1):
            aug[col][c] /= denom
        for r in range(p):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for c in range(col, p + 1):
                aug[r][c] -= factor * aug[col][c]
    return [aug[r][p] if math.isfinite(aug[r][p]) else 0.0 for r in range(p)]


def _predict_linear(x_mat: list[list[float]], weights: list[float]) -> list[float]:
    return [sum(w * x for w, x in zip(weights, row, strict=False)) for row in x_mat]


def _compute_metrics(y_true: list[float], y_pred: list[float]) -> tuple[float, dict[str, float]]:
    if TASK_TYPE == "classification":
        preds_cls = [round(p) for p in y_pred]
        trues_cls = [round(t) for t in y_true]
        acc = sum(1 for a, b in zip(trues_cls, preds_cls, strict=False) if a == b) / max(1, len(trues_cls))
        classes = sorted(set(trues_cls))
        f1s: list[float] = []
        for cls in classes:
            tp = sum(1 for a, b in zip(trues_cls, preds_cls, strict=False) if a == cls and b == cls)
            fp = sum(1 for a, b in zip(trues_cls, preds_cls, strict=False) if a != cls and b == cls)
            fn = sum(1 for a, b in zip(trues_cls, preds_cls, strict=False) if a == cls and b != cls)
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom > 0 else 0.0)
        f1_macro = sum(f1s) / max(1, len(f1s))
        sec = {{"Accuracy": round(acc, 6), "F1_macro": round(f1_macro, 6)}}
        primary = acc if PRIMARY_METRIC == "Accuracy" else f1_macro
        return primary, sec

    n = max(1, len(y_true))
    mae = sum(abs(a - b) for a, b in zip(y_true, y_pred, strict=False)) / n
    rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred, strict=False)) / n)
    mean_y = sum(y_true) / n
    ss_tot = sum((a - mean_y) ** 2 for a in y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred, strict=False))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    smape_terms = [
        200.0 * abs(a - b) / (abs(a) + abs(b))
        for a, b in zip(y_true, y_pred, strict=False)
        if (abs(a) + abs(b)) > 1e-9
    ]
    smape = sum(smape_terms) / max(1, len(smape_terms)) if smape_terms else 0.0
    sec = {{"MAE": round(mae, 6), "RMSE": round(rmse, 6), "R2": round(r2, 6)}}
    lookup = {{"MAE": mae, "RMSE": rmse, "sMAPE": smape, "R2": r2}}
    return float(lookup.get(PRIMARY_METRIC, mae)), sec


def run_training_pipeline() -> dict[str, Any]:
    """Run leak-free baseline + Ridge candidates and export reproducible artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    rows, y, groups, meta = load_and_prepare_features(split_strategy=SPLIT_STRATEGY)
    splits = _build_splits(len(y), groups)

    if TASK_TYPE == "descriptive_inference":
        model_specs: list[tuple[str, float | None, bool]] = [
            ("NullMeanBenchmark", None, True),
            ("OLS_Statistical_Inference", 1e-3, False),
            ("Ridge_Econometric_L2", 1.0, False),
        ]
    elif TASK_TYPE == "classification":
        model_specs = [
            ("DummyMostFrequentBaseline", None, True),
            ("RidgeLinearClassifier_a1", 1.0, False),
            ("RidgeLinearClassifier_a10", 10.0, False),
        ]
    else:
        model_specs = [
            ("DummyMedianBaseline", None, True),
            ("Ridge_L2_alpha1", 1.0, False),
            ("Ridge_L2_alpha10", 10.0, False),
        ]

    comparisons: list[dict[str, Any]] = []
    oof_map: dict[str, list[float | None]] = {{}}
    alpha_map: dict[str, float] = {{}}

    for name, alpha, is_base in model_specs:
        oof: list[float | None] = [None] * len(y)
        y_eval: list[float] = []
        p_eval: list[float] = []
        for tr_idx, te_idx in splits:
            y_tr = [y[i] for i in tr_idx]
            if is_base:
                const_pred = (
                    statistics.mode(y_tr)
                    if TASK_TYPE == "classification"
                    else (sum(y_tr) / len(y_tr) if TASK_TYPE == "descriptive_inference" else statistics.median(y_tr))
                )
                preds = [float(const_pred) for _ in te_idx]
            else:
                _, num_stats, cat_pairs = _fit_encoder_and_matrix(rows, tr_idx)
                x_tr = _transform_rows(rows, tr_idx, num_stats, cat_pairs)
                x_te = _transform_rows(rows, te_idx, num_stats, cat_pairs)
                weights = _solve_ridge(x_tr, y_tr, alpha=float(alpha or 1.0))
                preds = _predict_linear(x_te, weights)
            for idx_pos, pred_val in zip(te_idx, preds, strict=False):
                oof[idx_pos] = pred_val
                y_eval.append(y[idx_pos])
                p_eval.append(pred_val)
        primary_val, sec = _compute_metrics(y_eval, p_eval)
        comparisons.append(
            {{
                "model_name": name,
                "is_baseline": is_base,
                "primary_metric_name": PRIMARY_METRIC,
                "primary_metric_value": round(primary_val, 6),
                "secondary_metrics": sec,
            }}
        )
        oof_map[name] = oof
        if alpha is not None:
            alpha_map[name] = alpha

    baseline_row = next(r for r in comparisons if r["is_baseline"])
    candidate_rows = [r for r in comparisons if not r["is_baseline"]]
    best_row = (
        max(candidate_rows, key=lambda r: r["primary_metric_value"])
        if HIGHER_IS_BETTER
        else min(candidate_rows, key=lambda r: r["primary_metric_value"])
    )
    best_name = str(best_row["model_name"])
    baseline_val = float(baseline_row["primary_metric_value"])
    best_val = float(best_row["primary_metric_value"])
    beats_baseline = bool(best_val > baseline_val if HIGHER_IS_BETTER else best_val < baseline_val)

    all_idx = list(range(len(y)))
    expanded_names, num_stats, cat_pairs = _fit_encoder_and_matrix(rows, all_idx)
    x_all = _transform_rows(rows, all_idx, num_stats, cat_pairs)
    final_weights = _solve_ridge(x_all, y, alpha=alpha_map.get(best_name, 1.0))
    full_preds = _predict_linear(x_all, final_weights)

    method_name = "standardized_ols_coef" if TASK_TYPE == "descriptive_inference" else "ridge_standardized_coef"
    top_features = [
        {{
            "feature": fname,
            "importance": round(abs(w), 6),
            "method": method_name,
        }}
        for fname, w in sorted(
            zip(expanded_names, final_weights[1:], strict=False),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )[:10]
    ]
    if not top_features:
        top_features = [{{"feature": "row_order_index", "importance": 0.0, "method": method_name}}]

    model_artifact = {{
        "model_name": best_name,
        "split_strategy": SPLIT_STRATEGY,
        "target_column": str(meta["target_column"]),
        "feature_names": expanded_names,
        "intercept": round(final_weights[0], 6),
        "weights": [round(w, 6) for w in final_weights[1:]],
    }}
    (MODELS_DIR / "best_model.joblib").write_text(
        json.dumps(model_artifact, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    best_oof = oof_map[best_name]
    with (PROCESSED_DIR / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row_index", "actual", "prediction", "is_out_of_fold"])
        writer.writeheader()
        for i in range(len(y)):
            oof_val = best_oof[i]
            writer.writerow(
                {{
                    "row_index": i,
                    "actual": round(y[i], 6),
                    "prediction": round(oof_val if oof_val is not None else full_preds[i], 6),
                    "is_out_of_fold": oof_val is not None,
                }}
            )

    metrics_payload: dict[str, Any] = {{
        "split_strategy": SPLIT_STRATEGY,
        "primary_metric_name": PRIMARY_METRIC,
        "higher_is_better": HIGHER_IS_BETTER,
        "baseline_metric_value": round(baseline_val, 6),
        "best_model_name": best_name,
        "best_model_metric_value": round(best_val, 6),
        "beats_baseline": beats_baseline,
        "target_column": str(meta["target_column"]),
        "sample_size": len(y),
        "n_features": max(1, len(expanded_names)),
        "feature_names": list(meta.get("feature_names") or []),
        "comparisons": comparisons,
        "top_features_or_shap": top_features,
        "exported_artifacts": [
            "models/best_model.joblib",
            "models/modeling_metrics.json",
            "data/processed/predictions.csv",
        ],
    }}
    (MODELS_DIR / "modeling_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metrics_payload


if __name__ == "__main__":
    summary = run_training_pipeline()
    print(
        f"Trained {{summary['best_model_name']}} | {{summary['primary_metric_name']}}="
        f"{{summary['best_model_metric_value']:.4f}} vs baseline={{summary['baseline_metric_value']:.4f}}"
    )
'''


def _normalize_split_strategy(
    raw_value: str | None,
    fallback: Literal["temporal", "grouped", "stratified", "descriptive_inference"],
    pivot_mode: bool,
) -> Literal["temporal", "grouped", "stratified", "descriptive_inference"]:
    if pivot_mode:
        return "descriptive_inference"
    allowed = {"temporal", "grouped", "stratified", "descriptive_inference"}
    cleaned = (raw_value or "").strip().lower()
    if cleaned in allowed:
        return cleaned  # type: ignore[return-value]
    return fallback


def _parse_metrics_to_artifact(
    *,
    project_slug: str,
    metrics_payload: dict[str, Any],
    problem_spec: ProblemSpecArtifact,
    reproducibility_verified: bool,
    pivot_mode: bool,
) -> ModelingResultArtifact:
    """Convert validated `models/modeling_metrics.json` into a strict ModelingResultArtifact."""
    primary_metric_name = str(
        metrics_payload.get("primary_metric_name") or problem_spec.primary_ds_metric
    ).strip()
    explicit_higher = metrics_payload.get("higher_is_better")
    higher_is_better = (
        bool(explicit_higher)
        if isinstance(explicit_higher, bool)
        else is_higher_better_metric(primary_metric_name)
    )

    comparisons: list[ModelComparisonRow] = []
    for raw_row in metrics_payload.get("comparisons") or []:
        sec_clean: dict[str, float] = {}
        for k, v in (raw_row.get("secondary_metrics") or {}).items():
            try:
                fv = float(v)
                if math.isfinite(fv):
                    sec_clean[str(k)] = round(fv, 6)
            except (TypeError, ValueError):
                continue
        comparisons.append(
            ModelComparisonRow(
                model_name=str(raw_row["model_name"]),
                is_baseline=bool(raw_row.get("is_baseline", False)),
                primary_metric_name=str(raw_row.get("primary_metric_name") or primary_metric_name),
                primary_metric_value=round(float(raw_row["primary_metric_value"]), 6),
                secondary_metrics=sec_clean,
            )
        )

    baseline_rows = [row for row in comparisons if row.is_baseline]
    candidate_rows = [row for row in comparisons if not row.is_baseline]
    if baseline_rows:
        baseline_val = baseline_rows[0].primary_metric_value
    else:
        baseline_val = round(float(metrics_payload["baseline_metric_value"]), 6)

    if candidate_rows:
        best_candidate = (
            max(candidate_rows, key=lambda r: r.primary_metric_value)
            if higher_is_better
            else min(candidate_rows, key=lambda r: r.primary_metric_value)
        )
        best_model_name = best_candidate.model_name
        best_model_val = best_candidate.primary_metric_value
    else:
        best_model_name = str(metrics_payload["best_model_name"])
        best_model_val = round(float(metrics_payload["best_model_metric_value"]), 6)

    beats_baseline = compute_beats_baseline(
        baseline_value=baseline_val,
        best_value=best_model_val,
        metric_name=primary_metric_name,
        higher_is_better=higher_is_better,
    )

    top_features: list[dict[str, float | str]] = []
    for item in (metrics_payload.get("top_features_or_shap") or [])[:15]:
        if not isinstance(item, dict):
            continue
        clean_item: dict[str, float | str] = {}
        for k, v in item.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if math.isfinite(fv):
                    clean_item[str(k)] = round(fv, 6)
            elif v is not None:
                clean_item[str(k)] = str(v)
        if clean_item:
            top_features.append(clean_item)

    exported = [str(p) for p in (metrics_payload.get("exported_artifacts") or []) if p]
    split_strategy = _normalize_split_strategy(
        metrics_payload.get("split_strategy"),
        fallback=problem_spec.recommended_split_strategy,
        pivot_mode=pivot_mode,
    )

    return ModelingResultArtifact(
        project_slug=project_slug,
        split_strategy=split_strategy,
        train_script_module="src.models.train",
        baseline_metric_value=baseline_val,
        best_model_name=best_model_name,
        best_model_metric_value=best_model_val,
        beats_baseline=beats_baseline,
        comparisons=comparisons,
        top_features_or_shap=top_features,
        exported_artifacts=exported,
        reproducibility_verified=reproducibility_verified,
    )


class FeatureAndModelingAgent(BaseAgent):
    """Agent 4: builds leak-free features, trains baseline + candidate models, verifies reproducibility."""

    name = "FeatureAndModelingAgent"
    phase_name = "modeling"

    def run(
        self,
        *,
        problem_spec: ProblemSpecArtifact,
        eda_report: EDAReportArtifact,
        workspace_dir: Path | None = None,
        code_runner: SandboxCodeRunner | None = None,
        install_deps: bool = True,
        reviewer_feedback: ValidationCardArtifact | None = None,
        peer_review_guidance: dict[str, Any] | None = None,
        pivot_to_statistical_insight: bool = False,
        iteration: int = 1,
    ) -> tuple[ModelingResultArtifact, Path]:
        resolved_workspace = (
            workspace_dir or (self.ctx.settings.workspaces_dir / problem_spec.project_slug)
        ).resolve()
        (resolved_workspace / "models").mkdir(parents=True, exist_ok=True)
        (resolved_workspace / "data" / "processed").mkdir(parents=True, exist_ok=True)

        runner = code_runner or SandboxCodeRunner(
            resolved_workspace,
            default_timeout_seconds=self.ctx.settings.forge.sandbox.command_timeout_seconds,
        )

        # 1. Inspect ground-truth processed dataset on disk
        dataset_preview = _inspect_processed_dataset(resolved_workspace, eda_report)

        # 2. Provision core deterministic modeling packages in isolated .venv
        if install_deps:
            runner.venv_manager.ensure_modeling_packages(install_optional=False)
        else:
            runner.venv_manager.ensure_venv()

        effective_split = (
            "descriptive_inference"
            if pivot_to_statistical_insight
            else problem_spec.recommended_split_strategy
        )

        # 3. Spec-Driven Modeling: ask LLM for a compact declarative ModelingPlan (~300-500 tokens),
        # sanitize against real disk schema, and compile into leak-free deterministic Python modules.
        plan_payload: dict[str, Any] = {
            "iteration": iteration,
            "pivot_to_statistical_insight": pivot_to_statistical_insight,
            "required_split_strategy": effective_split,
            "problem_spec": {
                "project_slug": problem_spec.project_slug,
                "title": problem_spec.title,
                "executive_question": problem_spec.executive_question,
                "ds_task_family": problem_spec.ds_task_family.value,
                "hypotheses": [h.model_dump(mode="json") for h in problem_spec.hypotheses[:4]],
                "primary_ds_metric": problem_spec.primary_ds_metric,
                "secondary_ds_metrics": problem_spec.secondary_ds_metrics[:4],
                "baseline_definition": problem_spec.baseline_definition.model_dump(mode="json"),
                "business_or_citizen_metric": problem_spec.business_or_citizen_metric,
                "explicit_non_goals": problem_spec.explicit_non_goals[:4],
            },
            "dataset_preview": dataset_preview,
        }

        if reviewer_feedback is not None:
            plan_payload["skeptical_reviewer_feedback"] = {
                "previous_decision": reviewer_feedback.decision.value,
                "leakage_audit_passed": reviewer_feedback.leakage_audit_passed,
                "leakage_findings": [f[:260] for f in reviewer_feedback.leakage_findings[:5]],
                "baseline_comparison_summary": reviewer_feedback.baseline_comparison_summary[:450],
                "retry_instructions": (reviewer_feedback.retry_instructions or "")[:450],
            }

        if peer_review_guidance:
            plan_payload["peer_review_refinement_guidance"] = peer_review_guidance

        mode_instruction = (
            "MODO PIVOTE ESTADÍSTICO HONESTO ACTIVO: diseña un `ModelingPlan` con "
            "`task_type='descriptive_inference'`, `split_strategy='descriptive_inference'`, "
            "`use_target_lags=false` y `candidate_models=['ols_inference', 'ridge']` para estimar "
            "efectos estadísticos reales con variables exógenas frente a un benchmark nulo honesto."
            if pivot_to_statistical_insight
            else (
                "ATENCIÓN — ITERACIÓN DE PEER REVIEW SENIOR: aplica las hipótesis y sugerencias de "
                "`peer_review_refinement_guidance` (nuevas columnas reales, transformaciones estacionarias "
                "causales `diff`/`pct_change`/`lag`/`rolling_mean`, lags legítimos y nuevas familias de modelos "
                "en `candidate_models`) manteniendo CERO data leakage y protocolo de split estricto."
                if peer_review_guidance and reviewer_feedback is None
                else (
                    "ATENCIÓN — ITERACIÓN DE CORRECCIÓN TRAS REVISOR ESCÉPTICO: ajusta target, features, "
                    "split o candidatos en `ModelingPlan` para resolver `skeptical_reviewer_feedback`."
                    if reviewer_feedback is not None
                    else "Diseña un `ModelingPlan` declarativo y libre de leakage para este dataset real."
                )
            )
        )

        user_prompt = (
            f"{mode_instruction}\n\n"
            "Devuelve SOLO el JSON `ModelingPlan` (sin código Python) usando columnas reales de `dataset_preview`:\n\n"
            f"{json.dumps(plan_payload, indent=2, ensure_ascii=False)}"
        )

        proposed_plan: ModelingPlan | None = None
        try:
            proposed_plan, _ = self.call_structured(
                tier=CapabilityTier.REASONING,
                system_prompt=PLAN_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_model=ModelingPlan,
                temperature=0.1,
                max_tokens=1536,
            )
        except (ValueError, AllProvidersFailedError) as exc:
            self.logger.warning(
                "[%s] LLM ModelingPlan failed (%s); inferring deterministic ModelingPlan from dataset schema.",
                self.name,
                exc,
            )

        if proposed_plan is not None:
            active_plan = _sanitize_modeling_plan(
                plan=proposed_plan,
                problem_spec=problem_spec,
                dataset_preview=dataset_preview,
                effective_split=effective_split,
                pivot_to_statistical_insight=pivot_to_statistical_insight,
            )
        else:
            active_plan = _infer_default_modeling_plan(
                problem_spec=problem_spec,
                dataset_preview=dataset_preview,
                effective_split=effective_split,
                pivot_to_statistical_insight=pivot_to_statistical_insight,
            )

        # Immutable deterministic verifiers + compiled feature/training modules
        evaluate_source = _render_deterministic_evaluate_py()
        inference_source = _render_deterministic_inference_py()
        tests_source = _render_deterministic_model_tests_py()
        use_sklearn_engine = _venv_supports_sklearn(runner)

        def _compile_files(
            plan_to_compile: ModelingPlan,
            *,
            prefer_sklearn: bool = use_sklearn_engine,
        ) -> dict[str, str]:
            if prefer_sklearn:
                features_src = _render_plan_features_py(
                    plan=plan_to_compile,
                    processed_dataset_path=eda_report.processed_dataset_path,
                )
                train_src = _render_plan_train_py(plan=plan_to_compile)
            else:
                features_src = _render_plan_stdlib_features_py(
                    plan=plan_to_compile,
                    processed_dataset_path=eda_report.processed_dataset_path,
                )
                train_src = _render_plan_stdlib_train_py(plan=plan_to_compile)
            return {
                "src/__init__.py": "",
                "src/features/__init__.py": "",
                "src/features/build_features.py": features_src,
                "src/models/__init__.py": "",
                "src/models/train.py": train_src,
                "src/models/evaluate.py": evaluate_source,
                "src/models/inference.py": inference_source,
                "tests/test_features_and_model.py": tests_source,
            }

        metrics_path = resolved_workspace / "models" / "modeling_metrics.json"
        best_model_path = resolved_workspace / "models" / "best_model.joblib"
        predictions_path = resolved_workspace / "data" / "processed" / "predictions.csv"

        def _verify_modeling() -> CommandResult:
            train_res = runner.run_python_module("src.models.train")
            if not train_res.succeeded:
                return CommandResult(
                    command=train_res.command,
                    returncode=train_res.returncode,
                    stdout=train_res.stdout,
                    stderr=f"[src.models.train failed]\n{train_res.stderr}",
                    timed_out=train_res.timed_out,
                    duration_seconds=train_res.duration_seconds,
                )

            missing_artifacts = [
                rel
                for rel, path in (
                    ("models/modeling_metrics.json", metrics_path),
                    ("models/best_model.joblib", best_model_path),
                    ("data/processed/predictions.csv", predictions_path),
                )
                if not path.exists() or path.stat().st_size == 0
            ]
            if missing_artifacts:
                train_py_path = resolved_workspace / "src" / "models" / "train.py"
                train_src = train_py_path.read_text(encoding="utf-8", errors="replace") if train_py_path.exists() else ""
                models_listing = sorted(p.name for p in (resolved_workspace / "models").glob("*"))
                diag_lines = [
                    "[src.models.train exited 0 WITHOUT creating required artifacts]",
                    f"Missing or empty: {missing_artifacts}",
                    f"Files currently in models/: {models_listing}",
                    f"train.py has `if __name__ == '__main__'`: {_has_main_guard(train_src)}",
                ]
                if train_res.stderr.strip():
                    diag_lines.append(f"train.py stderr:\n{train_res.stderr.strip()}")
                return CommandResult(
                    command=train_res.command,
                    returncode=1,
                    stdout=train_res.stdout,
                    stderr="\n".join(diag_lines),
                    timed_out=False,
                    duration_seconds=train_res.duration_seconds,
                )

            eval_res = runner.run_python_module("src.models.evaluate")
            if not eval_res.succeeded:
                extra_train_out = (
                    f"\n--- src.models.train stdout ---\n{train_res.stdout.strip()[:800]}"
                    if train_res.stdout.strip()
                    else ""
                )
                return CommandResult(
                    command=eval_res.command,
                    returncode=eval_res.returncode,
                    stdout=eval_res.stdout,
                    stderr=f"[src.models.evaluate failed]\n{eval_res.stderr}{extra_train_out}",
                    timed_out=eval_res.timed_out,
                    duration_seconds=eval_res.duration_seconds,
                )

            test_res = runner.run_pytest(["tests/test_features_and_model.py"])
            if not test_res.succeeded:
                return CommandResult(
                    command=test_res.command,
                    returncode=test_res.returncode,
                    stdout=test_res.stdout,
                    stderr=f"[pytest tests/test_features_and_model.py failed]\n{test_res.stderr}",
                    timed_out=test_res.timed_out,
                    duration_seconds=test_res.duration_seconds,
                )
            return test_res

        runner.write_files(_compile_files(active_plan))
        verify_res = _verify_modeling()

        if not verify_res.succeeded:
            self.logger.warning(
                "[%s] Compiled ModelingPlan failed verification (%s); falling back to minimal deterministic plan.",
                self.name,
                verify_res.combined_output(max_chars=500),
            )
            preserved_excludes = set(active_plan.exclude_columns)
            active_plan = _infer_default_modeling_plan(
                problem_spec=problem_spec,
                dataset_preview=dataset_preview,
                effective_split=effective_split,
                pivot_to_statistical_insight=pivot_to_statistical_insight,
            )
            if preserved_excludes:
                active_plan = active_plan.model_copy(
                    update={
                        "feature_columns": [
                            c for c in active_plan.feature_columns if c not in preserved_excludes
                        ],
                        "exclude_columns": sorted(preserved_excludes | set(active_plan.exclude_columns)),
                    }
                )
            runner.write_files(_compile_files(active_plan))
            verify_res = _verify_modeling()

            if not verify_res.succeeded:
                self.logger.warning(
                    "[%s] Default ModelingPlan failed verification (%s); activating universal deterministic fallback.",
                    self.name,
                    verify_res.combined_output(max_chars=500),
                )
                fallback_files = (
                    {
                        "src/features/build_features.py": _render_deterministic_fallback_features_py(
                            processed_dataset_path=eda_report.processed_dataset_path,
                            effective_split=effective_split,
                        ),
                        "src/models/train.py": _render_deterministic_fallback_train_py(
                            effective_split=effective_split,
                        ),
                    }
                    if use_sklearn_engine
                    else _compile_files(active_plan, prefer_sklearn=False)
                )
                runner.write_files(fallback_files)
                verify_res = _verify_modeling()
                if not verify_res.succeeded:
                    raise RuntimeError(
                        "FeatureAndModelingAgent failed verification even after deterministic fallback: "
                        f"{verify_res.combined_output(max_chars=1500)}"
                    )
            self.logger.info(
                "[%s] Deterministic modeling pipeline succeeded on %s (target=%s, task=%s, split=%s).",
                self.name,
                problem_spec.project_slug,
                active_plan.target_column,
                active_plan.task_type,
                active_plan.split_strategy,
            )

        (resolved_workspace / "models" / "04_modeling_plan.json").write_text(
            active_plan.model_dump_json(indent=2),
            encoding="utf-8",
        )

        first_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        first_best = float(first_metrics["best_model_metric_value"])

        # 4. Verify reproducibility by executing `python -m src.models.train` in a clean subprocess
        repro_res = runner.run_python_module("src.models.train")
        reproducibility_verified = False
        final_metrics = first_metrics
        if repro_res.succeeded and metrics_path.exists():
            second_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            second_best = float(second_metrics["best_model_metric_value"])
            if math.isfinite(first_best) and math.isfinite(second_best):
                tol = max(1e-4, abs(first_best) * 1e-3)
                if abs(first_best - second_best) <= tol:
                    reproducibility_verified = True
                    final_metrics = second_metrics
                else:
                    self.logger.warning(
                        "[%s] Reproducibility drift detected: run1=%.6f vs run2=%.6f",
                        self.name,
                        first_best,
                        second_best,
                    )

        artifact = _parse_metrics_to_artifact(
            project_slug=problem_spec.project_slug,
            metrics_payload=final_metrics,
            problem_spec=problem_spec,
            reproducibility_verified=reproducibility_verified,
            pivot_mode=pivot_to_statistical_insight,
        )

        # Save both in runs/<run_id>/artifacts/ and a workspace snapshot
        artifact_path = self.save_artifact("04_modeling_result.json", artifact)
        (resolved_workspace / "models" / "04_modeling_result.json").write_text(
            artifact.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return artifact, artifact_path
