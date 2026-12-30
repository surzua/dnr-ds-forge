"""Agent 4: FeatureAndModelingAgent — leak-free features, honest baseline vs models, SHAP/importance, reproducibility."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from dnr_ds_forge.agents.base import BaseAgent
from dnr_ds_forge.config import CapabilityTier
from dnr_ds_forge.contracts.pipeline_contracts import (
    EDAReportArtifact,
    ModelComparisonRow,
    ModelingResultArtifact,
    ProblemSpecArtifact,
    ValidationCardArtifact,
)
from dnr_ds_forge.sandbox.code_runner import CommandResult, SandboxCodeRunner
from dnr_ds_forge.sandbox.venv_manager import sanitize_extra_packages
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

        # 2. Provision modeling packages in isolated .venv (core guaranteed + optional probed)
        available_packages = ["pandas", "numpy", "pytest", "sklearn", "scipy", "statsmodels", "joblib"]
        if install_deps:
            probed = runner.venv_manager.ensure_modeling_packages(
                install_optional=self.ctx.settings.forge.modeling.install_optional_packages,
            )
            available_packages = sorted(set(["pandas", "numpy", "pytest", *probed]))
        else:
            runner.venv_manager.ensure_venv()

        effective_split = (
            "descriptive_inference"
            if pivot_to_statistical_insight
            else problem_spec.recommended_split_strategy
        )

        # 3. Generate modeling & feature engineering code bundle
        gen_payload: dict[str, Any] = {
            "iteration": iteration,
            "pivot_to_statistical_insight": pivot_to_statistical_insight,
            "required_split_strategy": effective_split,
            "available_packages": available_packages,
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
            gen_payload["skeptical_reviewer_feedback"] = {
                "previous_decision": reviewer_feedback.decision.value,
                "leakage_audit_passed": reviewer_feedback.leakage_audit_passed,
                "leakage_findings": [f[:260] for f in reviewer_feedback.leakage_findings[:5]],
                "baseline_comparison_summary": reviewer_feedback.baseline_comparison_summary[:450],
                "retry_instructions": (reviewer_feedback.retry_instructions or "")[:450],
            }

        mode_instruction = (
            "MODO PIVOTE ESTADÍSTICO HONESTO ACTIVO: el Revisor Escéptico determinó que ML predictivo "
            "no agrega valor o presenta riesgo de sobreajuste en estos datos. Construye un análisis "
            "estadístico/econométrico/descriptivo riguroso (`split_strategy='descriptive_inference'`) "
            "con pruebas de hipótesis, tamaños de efecto, intervalos de confianza y comparación contra "
            "un benchmark nulo honesto."
            if pivot_to_statistical_insight
            else (
                "ATENCIÓN — ITERACIÓN DE CORRECCIÓN TRAS REVISOR ESCÉPTICO: corrige OBLIGATORIAMENTE "
                "todos los hallazgos de `skeptical_reviewer_feedback` antes de re-entrenar."
                if reviewer_feedback is not None
                else "Genera el pipeline de Feature Engineering, Baseline, Modelamiento e Inferencia libre de leakage."
            )
        )

        user_prompt = (
            f"{mode_instruction}\n\n"
            "Genera `ModelingCodeBundle` (`build_features_py` y `train_py`; "
            "deja `test_features_and_model_py`, `inference_py` y `evaluate_py` como `\"\"`) "
            "para este proyecto y dataset real:\n\n"
            f"{json.dumps(gen_payload, indent=2, ensure_ascii=False)}"
        )

        bundle, _ = self.call_structured(
            tier=CapabilityTier.CODING,
            system_prompt=CODEGEN_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=ModelingCodeBundle,
            temperature=0.1,
            max_tokens=5120,
        )

        if install_deps and bundle.extra_packages:
            safe_extras = sanitize_extra_packages(bundle.extra_packages)
            if safe_extras:
                runner.venv_manager.install_packages(safe_extras)

        # Immutable deterministic verifiers: never let LLM overwrite evaluate.py, inference.py, or tests
        evaluate_source = _render_deterministic_evaluate_py()
        inference_source = _render_deterministic_inference_py()
        tests_source = _render_deterministic_model_tests_py()
        initial_files: dict[str, str] = {
            "src/__init__.py": "",
            "src/features/__init__.py": "",
            "src/features/build_features.py": bundle.build_features_py,
            "src/models/__init__.py": "",
            "src/models/train.py": _ensure_module_main_guard(
                bundle.train_py, "run_training_pipeline"
            ),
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
                    "Ensure `PROJECT_ROOT = Path(__file__).resolve().parents[2]`, "
                    "`if __name__ == '__main__': run_training_pipeline()` executes without silent early return, "
                    "and all three artifacts are written to disk.",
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

        def _heal_modeling(
            attempt_num: int,
            current_files: dict[str, str],
            failed_result: CommandResult,
        ) -> dict[str, str]:
            heal_prompt = (
                f"Intento fallido #{attempt_num}. Comando: {' '.join(failed_result.command)}\n"
                f"Exit code: {failed_result.returncode} | Timed out: {failed_result.timed_out}\n\n"
                f"Salida de error:\n{failed_result.combined_output(max_chars=2400)}\n\n"
                f"Filas del dataset limpio: {dataset_preview['row_count']}\n"
                f"Columnas reales del dataset: {dataset_preview['column_names']}\n"
                f"Estadísticas de columnas: {json.dumps(dataset_preview['columns_stats'], ensure_ascii=False)}\n"
                f"Muestra de filas: {json.dumps(dataset_preview['sample_rows'], ensure_ascii=False)}\n"
                f"Split requerido: {effective_split}\n\n"
                "Archivos actuales:\n"
                f"--- src/features/build_features.py ---\n{current_files['src/features/build_features.py']}\n\n"
                f"--- src/models/train.py ---\n{current_files['src/models/train.py']}\n\n"
                "Devuelve `ModelingHealPatch` modificando SOLO `build_features_py` y/o `train_py` (deja `\"\"` en los demás)."
            )
            patch, _ = self.call_structured(
                tier=CapabilityTier.CODING,
                system_prompt=HEAL_SYSTEM_PROMPT,
                user_prompt=heal_prompt,
                response_model=ModelingHealPatch,
                temperature=0.1,
                max_tokens=5120,
            )
            # Enforce immutability of deterministic verifiers: only build_features.py and train.py are patchable
            updated: dict[str, str] = {}
            if len(patch.build_features_py.strip()) >= 60:
                updated["src/features/build_features.py"] = patch.build_features_py
            if len(patch.train_py.strip()) >= 80:
                updated["src/models/train.py"] = _ensure_module_main_guard(
                    patch.train_py, "run_training_pipeline"
                )
            return updated

        heal_result = runner.write_run_self_heal(
            initial_files=initial_files,
            verify_fn=_verify_modeling,
            heal_callback=_heal_modeling,
            max_attempts=self.ctx.settings.forge.sandbox.max_self_heal_attempts,
        )

        if not heal_result.succeeded:
            self.logger.warning(
                "[%s] LLM modeling failed after %d attempt(s); activating deterministic leak-free fallback pipeline. Last error: %s",
                self.name,
                heal_result.attempts,
                heal_result.last_result.combined_output(max_chars=500),
            )
            fallback_files = {
                "src/features/build_features.py": _render_deterministic_fallback_features_py(
                    processed_dataset_path=eda_report.processed_dataset_path,
                    effective_split=effective_split,
                ),
                "src/models/train.py": _render_deterministic_fallback_train_py(
                    effective_split=effective_split,
                ),
            }
            runner.write_files(fallback_files)
            fallback_res = _verify_modeling()
            if not fallback_res.succeeded:
                raise RuntimeError(
                    f"FeatureAndModelingAgent failed after {heal_result.attempts} sandbox attempt(s) "
                    f"and deterministic fallback also failed: "
                    f"{fallback_res.combined_output(max_chars=1500)}"
                )
            self.logger.info(
                "[%s] Deterministic leak-free fallback pipeline succeeded on %s.",
                self.name,
                problem_spec.project_slug,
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
