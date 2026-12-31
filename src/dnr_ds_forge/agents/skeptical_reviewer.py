"""Agent 5: SkepticalSeniorReviewerAgent — AST + numerical anti-leakage audit, verdict, and MODEL_CARD.md."""

from __future__ import annotations

import ast
import csv
import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from dnr_ds_forge.agents.base import BaseAgent
from dnr_ds_forge.agents.feature_modeler import compute_beats_baseline, is_higher_better_metric
from dnr_ds_forge.config import CapabilityTier
from dnr_ds_forge.contracts.column_semantics import (
    is_categorical_or_identifier_code,
    is_geo_or_id_code_column,
)
from dnr_ds_forge.contracts.pipeline_contracts import (
    DSTaskFamily,
    EDAReportArtifact,
    ModelingResultArtifact,
    ProblemSpecArtifact,
    ReviewerDecision,
    ValidationCardArtifact,
)
from dnr_ds_forge.llm.router import AllProvidersFailedError

SYNTHETIC_GENERATORS = {
    "make_regression",
    "make_classification",
    "make_blobs",
    "make_moons",
    "make_circles",
    "Faker",
}

PREPROCESSOR_CLASSES = {
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "MaxAbsScaler",
    "QuantileTransformer",
    "PowerTransformer",
    "SimpleImputer",
    "KNNImputer",
    "IterativeImputer",
    "OneHotEncoder",
    "OrdinalEncoder",
    "TargetEncoder",
    "CountVectorizer",
    "TfidfVectorizer",
    "PCA",
    "SelectKBest",
    "PolynomialFeatures",
    "ColumnTransformer",
    "make_column_transformer",
    "FeatureUnion",
    "FunctionTransformer",
    "Binarizer",
    "KBinsDiscretizer",
    "LabelEncoder",
    "MultiLabelBinarizer",
}

PREPROCESSOR_FACTORY_HINTS = (
    "preproc",
    "scaler",
    "encoder",
    "imputer",
    "transformer",
    "vectorizer",
)

SPLIT_SYMBOLS = {
    "train_test_split",
    "TimeSeriesSplit",
    "GroupKFold",
    "GroupShuffleSplit",
    "StratifiedGroupKFold",
    "LeaveOneGroupOut",
    "LeavePGroupsOut",
    "StratifiedKFold",
    "KFold",
    "cross_val_score",
    "cross_validate",
}

GROUP_SPLIT_SYMBOLS = {
    "GroupKFold",
    "GroupShuffleSplit",
    "StratifiedGroupKFold",
    "LeaveOneGroupOut",
    "LeavePGroupsOut",
}

FULL_DATA_VAR_NAMES = {
    "x",
    "x_all",
    "x_full",
    "df",
    "data",
    "features",
    "x_df",
    "feature_df",
    "features_df",
    "df_clean",
    "df_features",
    "df_all",
    "full_df",
    "raw_df",
    "dataset",
    "frame",
    "matrix",
    "x_matrix",
    "x_raw",
}
TRAIN_DATA_VAR_HINTS = ("train", "_tr", "tr_", "fit_", "fold_tr")


class AuditFinding(BaseModel):
    """Single deterministic AST or numerical audit finding."""

    code: str
    severity: Literal["critical", "warning"]
    location: str
    message: str


class DeterministicAuditReport(BaseModel):
    """Aggregate deterministic anti-leakage and honesty check outcome."""

    findings: list[AuditFinding] = Field(default_factory=list)
    leakage_audit_passed: bool = True
    baseline_gate_passed: bool = True
    deterministic_beats_baseline: bool = False
    relative_improvement_pct: float | None = None
    audited_files: list[str] = Field(default_factory=list)

    @property
    def critical_findings(self) -> list[AuditFinding]:
        return [f for f in self.findings if f.severity == "critical"]

    @property
    def warning_findings(self) -> list[AuditFinding]:
        return [f for f in self.findings if f.severity == "warning"]


def _get_call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _get_keyword_value(node: ast.Call, kw_name: str) -> ast.expr | None:
    for kw in node.keywords:
        if kw.arg == kw_name:
            return kw.value
    return None


def _extract_negative_numeric_literal(expr: ast.expr | None) -> float | None:
    if (
        isinstance(expr, ast.UnaryOp)
        and isinstance(expr.op, ast.USub)
        and isinstance(expr.operand, ast.Constant)
        and isinstance(expr.operand.value, (int, float))
    ):
        return -float(expr.operand.value)
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float)) and expr.value < 0:
        return float(expr.value)
    return None


def _is_inside_cv_loop(node: ast.AST, parent_map: dict[ast.AST, ast.AST]) -> bool:
    """Return True if AST node sits inside a `for ... in ...split(...)` CV loop."""
    cur = parent_map.get(node)
    while cur is not None:
        if isinstance(cur, ast.For) and isinstance(cur.iter, ast.Call):
            iter_name = _get_call_name(cur.iter)
            if iter_name == "split" or iter_name in SPLIT_SYMBOLS:
                return True
        cur = parent_map.get(cur)
    return False


def _chain_contains_groupby(expr: ast.expr) -> bool:
    cur: ast.AST | None = expr
    while cur is not None:
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
            if cur.func.attr == "groupby":
                return True
            cur = cur.func.value
        elif isinstance(cur, (ast.Subscript, ast.Attribute)):
            cur = cur.value
        else:
            break
    return False


def _compute_proxy_feature_correlations(
    dataset_csv: Path,
    target_col: str,
    *,
    threshold: float = 0.985,
) -> list[tuple[str, float]]:
    """Detect univariate feature proxies with |r(x_j, y)| > threshold on dataset_clean.csv."""
    if not dataset_csv.is_file() or not target_col:
        return []
    try:
        with dataset_csv.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            cols = list(reader.fieldnames or [])
            rows = list(reader)
    except OSError:
        return []

    target_actual = next((c for c in cols if c.lower() == target_col.lower()), None)
    if target_actual is None or len(rows) < 15:
        return []

    def _f(v: Any) -> float | None:
        try:
            x = float(str(v).strip())
            return x if math.isfinite(x) else None
        except (TypeError, ValueError):
            return None

    y_vals = [_f(r.get(target_actual)) for r in rows]
    flagged: list[tuple[str, float]] = []
    for col in cols:
        if col == target_actual:
            continue
        xs: list[float] = []
        ys: list[float] = []
        for r, yv in zip(rows, y_vals, strict=False):
            if yv is None:
                continue
            xv = _f(r.get(col))
            if xv is not None:
                xs.append(xv)
                ys.append(yv)
        if len(xs) < 15:
            continue
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
        den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
        if den_x == 0.0 or den_y == 0.0:
            continue
        r_val = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=False)) / (den_x * den_y)
        if abs(r_val) > threshold:
            flagged.append((col, r_val))
    return flagged
_CALENDAR_OR_INDEX_COLS: frozenset[str] = frozenset(
    {
        "year",
        "anio",
        "ano",
        "año",
        "month",
        "mes",
        "quarter",
        "trimestre",
        "day",
        "dia",
        "día",
        "week",
        "semana",
        "time_index",
        "row_order_index",
        "index",
        "idx",
    }
)
_LAG_OR_ROLLING_HINTS: tuple[str, ...] = (
    "_lag",
    "lag_",
    "rezago",
    "_prev",
    "prev_",
    "_roll",
    "roll_",
    "_t_1",
    "_t_2",
    "_shifted",
)
_NON_LEAKAGE_PHRASES: frozenset[str] = frozenset(
    {
        "ninguno",
        "ninguna",
        "none",
        "n/a",
        "na",
        "sin hallazgos",
        "sin hallazgos adicionales",
        "sin leakage",
        "no leakage",
        "no se detectó leakage",
        "no se detecto leakage",
        "no se detectaron fugas",
        "cero leakage",
    }
)


def _is_calendar_or_lag_column(col: str) -> bool:
    low = col.strip().lower()
    if low in _CALENDAR_OR_INDEX_COLS:
        return True
    return any(tok in low for tok in _LAG_OR_ROLLING_HINTS)


def _pearson_r(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 15 or len(xs) != len(ys):
        return None
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
    if den_x == 0.0 or den_y == 0.0:
        return None
    r_val = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=False)) / (den_x * den_y)
    return r_val if math.isfinite(r_val) else None


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Solve Ax = b via Gaussian elimination with partial pivoting (pure stdlib)."""
    n = len(b)
    mat = [[*row, b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-12:
            return None
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
        piv_val = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= piv_val
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                mat[r][j] -= factor * mat[col][j]
    sol = [mat[i][n] for i in range(n)]
    return sol if all(math.isfinite(v) for v in sol) else None


def _standardized_ols_r2(
    cols_x: list[list[float]], ys: list[float]
) -> tuple[float, list[float]] | None:
    """Fit standardized OLS y ~ X (pure stdlib) and return (R², [|beta_j|, ...])."""
    k = len(cols_x)
    n = len(ys)
    if k == 0 or n < max(15, k + 5):
        return None
    my = sum(ys) / n
    sy = math.sqrt(sum((y - my) ** 2 for y in ys) / n)
    if sy <= 1e-12:
        return None
    y_std = [(y - my) / sy for y in ys]

    x_std: list[list[float]] = []
    for col in cols_x:
        mx = sum(col) / n
        sx = math.sqrt(sum((v - mx) ** 2 for v in col) / n)
        if sx <= 1e-12:
            return None
        x_std.append([(v - mx) / sx for v in col])

    xtx: list[list[float]] = [[0.0] * k for _ in range(k)]
    xty: list[float] = [0.0] * k
    for i in range(k):
        xi = x_std[i]
        xty[i] = sum(xi[t] * y_std[t] for t in range(n))
        for j in range(i, k):
            xj = x_std[j]
            dot = sum(xi[t] * xj[t] for t in range(n))
            xtx[i][j] = dot
            xtx[j][i] = dot
        xtx[i][i] += 1e-8  # tiny ridge for numerical stability on exact collinearity

    betas = _solve_linear_system(xtx, xty)
    if betas is None:
        return None

    ss_res = 0.0
    for t in range(n):
        pred = sum(betas[j] * x_std[j][t] for j in range(k))
        err = y_std[t] - pred
        ss_res += err * err
    r2 = 1.0 - (ss_res / float(n))
    if not math.isfinite(r2):
        return None
    return r2, [abs(b) for b in betas]


def _normalize_proportion_series(vals: list[float]) -> list[float] | None:
    """Return values normalized to [0, 1] when a series represents proportions or percentages."""
    if not vals:
        return None
    lo = min(vals)
    hi = max(vals)
    if lo < -1e-6 or hi <= 0.0:
        return None
    if hi <= 1.001:
        return vals
    if hi <= 100.01:
        return [v / 100.0 for v in vals]
    return None


def _detect_target_component_leakage(
    dataset_csv: Path,
    target_col: str,
    *,
    active_features: set[str] | None = None,
    pair_r_threshold: float = 0.988,
    linear_r2_threshold: float = 0.992,
) -> list[tuple[list[str], str, float]]:
    """Detect multivariate/algebraic target-component reconstructions (e.g. n_hombres + prop_mujeres -> total)."""
    if not dataset_csv.is_file() or not target_col:
        return []
    try:
        with dataset_csv.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            cols = list(reader.fieldnames or [])
            rows = list(reader)
    except OSError:
        return []

    target_actual = next((c for c in cols if c.lower() == target_col.lower()), None)
    if target_actual is None or len(rows) < 15:
        return []

    def _f(v: Any) -> float | None:
        try:
            x = float(str(v).strip())
            return x if math.isfinite(x) else None
        except (TypeError, ValueError):
            return None

    y_all = [_f(r.get(target_actual)) for r in rows]

    # Collect numeric, non-calendar, non-lag candidate columns actually used by the model
    candidates: list[str] = []
    col_vals: dict[str, list[float | None]] = {}
    uni_abs_r: dict[str, float] = {}
    for col in cols:
        if col == target_actual or _is_calendar_or_lag_column(col):
            continue
        if active_features and col.lower() not in active_features:
            continue
        parsed = [_f(r.get(col)) for r in rows]
        xs: list[float] = []
        ys: list[float] = []
        for xv, yv in zip(parsed, y_all, strict=False):
            if xv is not None and yv is not None:
                xs.append(xv)
                ys.append(yv)
        r_uni = _pearson_r(xs, ys)
        if r_uni is None:
            continue
        candidates.append(col)
        col_vals[col] = parsed
        uni_abs_r[col] = abs(r_uni)
        if len(candidates) >= 25:
            break

    if len(candidates) < 2:
        return []

    hits: list[tuple[list[str], str, float]] = []

    # 1. Pairwise additive, multiplicative, ratio, share, and proportion-complement identities
    for idx_a in range(len(candidates)):
        col_a = candidates[idx_a]
        va_all = col_vals[col_a]
        for idx_b in range(idx_a + 1, len(candidates)):
            col_b = candidates[idx_b]
            vb_all = col_vals[col_b]

            ys: list[float] = []
            xa: list[float] = []
            xb: list[float] = []
            for yv, av, bv in zip(y_all, va_all, vb_all, strict=False):
                if yv is not None and av is not None and bv is not None:
                    ys.append(yv)
                    xa.append(av)
                    xb.append(bv)
            if len(ys) < 15:
                continue

            base_r = max(uni_abs_r[col_a], uni_abs_r[col_b])
            best_score = 0.0
            best_desc = ""

            # 1a. Linear combination: y ~ 1 + a + b (e.g. total = n_hombres + n_mujeres)
            lin = _standardized_ols_r2([xa, xb], ys)
            if lin is not None:
                r2_lin, betas_lin = lin
                r_lin = math.sqrt(max(0.0, r2_lin))
                both_contribute = min(betas_lin) >= 0.04
                if r2_lin >= linear_r2_threshold and (
                    r_lin > base_r + 0.004 or (r2_lin >= 0.998 and both_contribute)
                ):
                    best_score = r_lin
                    best_desc = f"linear combination R²={r2_lin:.4f}"

            # 1b. Zero-free-parameter algebraic identities
            formulas: list[tuple[str, list[float], list[float]]] = []
            formulas.append(("product (a * b)", [a * b for a, b in zip(xa, xb, strict=False)], ys))

            div_ab_x, div_ab_y = [], []
            div_ba_x, div_ba_y = [], []
            sh_a_x, sh_a_y = [], []
            sh_b_x, sh_b_y = [], []
            for a, b, y in zip(xa, xb, ys, strict=False):
                if abs(b) > 1e-9:
                    div_ab_x.append(a / b)
                    div_ab_y.append(y)
                if abs(a) > 1e-9:
                    div_ba_x.append(b / a)
                    div_ba_y.append(y)
                if abs(a + b) > 1e-9:
                    sh_a_x.append(a / (a + b))
                    sh_a_y.append(y)
                    sh_b_x.append(b / (a + b))
                    sh_b_y.append(y)
            formulas.extend(
                [
                    ("ratio (a / b)", div_ab_x, div_ab_y),
                    ("ratio (b / a)", div_ba_x, div_ba_y),
                    ("share (a / (a + b))", sh_a_x, sh_a_y),
                    ("share (b / (a + b))", sh_b_x, sh_b_y),
                ]
            )

            # Proportion-complement identities (catches n_hombres + proporcion_mujeres -> total or n_mujeres)
            for num_name, num_vals, prop_vals in (
                (col_a, xa, _normalize_proportion_series(xb)),
                (col_b, xb, _normalize_proportion_series(xa)),
            ):
                if prop_vals is None:
                    continue
                c_inv_x, c_inv_y = [], []
                c_mul_x, c_mul_y = [], []
                c_odds_x, c_odds_y = [], []
                c_iodds_x, c_iodds_y = [], []
                for nv, pv, y in zip(num_vals, prop_vals, ys, strict=False):
                    c_mul_x.append(nv * (1.0 - pv))
                    c_mul_y.append(y)
                    if (1.0 - pv) > 1e-6:
                        c_inv_x.append(nv / (1.0 - pv))
                        c_inv_y.append(y)
                        c_odds_x.append(nv * pv / (1.0 - pv))
                        c_odds_y.append(y)
                    if pv > 1e-6:
                        c_iodds_x.append(nv * (1.0 - pv) / pv)
                        c_iodds_y.append(y)
                formulas.extend(
                    [
                        (f"proportion complement ({num_name} / (1 - p))", c_inv_x, c_inv_y),
                        (f"complement product ({num_name} * (1 - p))", c_mul_x, c_mul_y),
                        (f"proportion odds ({num_name} * p / (1 - p))", c_odds_x, c_odds_y),
                        (f"inverse proportion odds ({num_name} * (1 - p) / p)", c_iodds_x, c_iodds_y),
                    ]
                )

            for desc, fx, fy in formulas:
                r_f = _pearson_r(fx, fy)
                if r_f is None:
                    continue
                abs_rf = abs(r_f)
                if (
                    abs_rf >= pair_r_threshold
                    and (abs_rf > base_r + 0.004 or (abs_rf >= 0.999 and abs_rf > base_r + 0.0005))
                    and abs_rf > best_score
                ):
                    best_score = abs_rf
                    best_desc = f"{desc}, |r|={abs_rf:.4f}"

            # 1c. Log-linear identity: log(y) ~ log(a) + log(b) for positive variables
            if not best_desc and min(ys) > 0.0 and min(xa) > 0.0 and min(xb) > 0.0:
                log_ols = _standardized_ols_r2(
                    [[math.log(v) for v in xa], [math.log(v) for v in xb]],
                    [math.log(v) for v in ys],
                )
                if log_ols is not None:
                    r2_log, betas_log = log_ols
                    r_log = math.sqrt(max(0.0, r2_log))
                    if (
                        r2_log >= linear_r2_threshold
                        and r_log > base_r + 0.005
                        and min(betas_log) >= 0.05
                    ):
                        best_score = r_log
                        best_desc = f"log-linear multiplicative identity R²={r2_log:.4f}"

            if best_desc:
                hits.append(([col_a, col_b], best_desc, best_score))

    # 2. Multi-feature linear decomposition (e.g. total = part_1 + part_2 + part_3)
    if not hits and 3 <= len(candidates) <= 12:
        aligned_idx = [
            i
            for i in range(len(rows))
            if y_all[i] is not None and all(col_vals[c][i] is not None for c in candidates)
        ]
        if len(aligned_idx) >= max(20, 3 * len(candidates)):
            ys_m = [float(y_all[i]) for i in aligned_idx if y_all[i] is not None]
            xs_m = [[float(col_vals[c][i]) for i in aligned_idx] for c in candidates]  # type: ignore[arg-type]
            multi = _standardized_ols_r2(xs_m, ys_m)
            if multi is not None:
                r2_m, betas_m = multi
                max_uni_r2 = max(uni_abs_r[c] ** 2 for c in candidates)
                if r2_m >= 0.995 and r2_m > max_uni_r2 + 0.01:
                    contrib_cols = [
                        c for c, b in zip(candidates, betas_m, strict=False) if b >= 0.05
                    ] or candidates[:4]
                    hits.append(
                        (
                            contrib_cols,
                            f"multivariate linear decomposition R²={r2_m:.4f}",
                            math.sqrt(max(0.0, r2_m)),
                        )
                    )

    return hits


def _has_substantive_llm_leakage_finding(findings: list[str]) -> bool:
    """Return True when the LLM reviewer reported at least one concrete leakage finding."""
    for item in findings:
        cleaned = " ".join((item or "").strip().lower().split()).rstrip(".")
        if not cleaned or cleaned in _NON_LEAKAGE_PHRASES:
            continue
        if cleaned.startswith(("sin hallazgo", "no se detect", "ningun", "none", "no leakage")):
            continue
        return True
    return False


def _is_inside_pipeline_call(node: ast.AST, parent_map: dict[ast.AST, ast.AST]) -> bool:
    cur = parent_map.get(node)
    while cur is not None:
        if isinstance(cur, ast.Call):
            cname = _get_call_name(cur)
            if cname in {"Pipeline", "make_pipeline", "ColumnTransformer", "make_column_transformer"}:
                return True
        cur = parent_map.get(cur)
    return False


def _audit_single_python_file(
    *,
    rel_path: str,
    source: str,
    effective_split: str,
    is_temporal_task: bool,
    is_test_file: bool,
) -> list[AuditFinding]:
    """Run deterministic AST checks on one Python source file."""
    findings: list[AuditFinding] = []
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        findings.append(
            AuditFinding(
                code="SYNTAX_ERROR",
                severity="critical",
                location=f"{rel_path}:{exc.lineno or 1}",
                message=f"SyntaxError prevents static audit: {exc.msg}",
            )
        )
        return findings

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    # Test-file check: detect trivial `assert True`
    if is_test_file:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert) and isinstance(node.test, ast.Constant) and node.test.value is True:
                findings.append(
                    AuditFinding(
                        code="TRIVIAL_ASSERT_TRUE",
                        severity="critical",
                        location=f"{rel_path}:{node.lineno}",
                        message="Trivial `assert True` detected in model test suite.",
                    )
                )
        return findings

    # First pass: collect splitters used in this file (order-independent)
    used_time_series_split = any(
        isinstance(n, ast.Call) and _get_call_name(n) == "TimeSeriesSplit"
        for n in ast.walk(tree)
    )
    used_group_split = any(
        isinstance(n, ast.Call) and _get_call_name(n) in GROUP_SPLIT_SYMBOLS
        for n in ast.walk(tree)
    )

    # Track preprocessor bindings (e.g. `scaler = StandardScaler()`), split line numbers, and symbols used
    preprocessor_vars: dict[str, str] = {}
    split_lines: list[int] = []
    used_non_group_split_lines: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        # 1. Synthetic data imports / calls
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in SYNTHETIC_GENERATORS:
                    findings.append(
                        AuditFinding(
                            code="SYNTHETIC_DATA_API",
                            severity="critical",
                            location=f"{rel_path}:{node.lineno}",
                            message=f"Prohibited synthetic data generator imported: `{alias.name}`.",
                        )
                    )
        if isinstance(node, ast.Call):
            cname = _get_call_name(node)
            if cname in SYNTHETIC_GENERATORS:
                findings.append(
                    AuditFinding(
                        code="SYNTHETIC_DATA_API",
                        severity="critical",
                        location=f"{rel_path}:{node.lineno}",
                        message=f"Prohibited synthetic data generator called: `{cname}()`.",
                    )
                )

            if cname in SPLIT_SYMBOLS:
                split_lines.append(node.lineno)
            if cname in {"train_test_split", "KFold", "StratifiedKFold"}:
                used_non_group_split_lines.append((node.lineno, cname))

            # 2. Negative shift look-ahead leakage: `.shift(-k)`
            if isinstance(node.func, ast.Attribute) and node.func.attr == "shift":
                shift_arg = node.args[0] if node.args else _get_keyword_value(node, "periods")
                neg_val = _extract_negative_numeric_literal(shift_arg)
                if neg_val is not None:
                    findings.append(
                        AuditFinding(
                            code="NEGATIVE_SHIFT_FUTURE_LEAK",
                            severity="critical",
                            location=f"{rel_path}:{node.lineno}",
                            message=(
                                f"Look-ahead leakage detected: `.shift({int(neg_val)})` peeks at future rows."
                            ),
                        )
                    )

            # 2b. Temporal look-ahead via `.bfill()`, `fillna(method='bfill'|'backfill')`, or `.rolling(center=True)`
            if is_temporal_task and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in {"bfill", "backfill"}:
                    findings.append(
                        AuditFinding(
                            code="TEMPORAL_BACKFILL_LEAK",
                            severity="critical",
                            location=f"{rel_path}:{node.lineno}",
                            message="Look-ahead leakage in temporal task: `.bfill()` propagates future values backwards.",
                        )
                    )
                elif attr == "fillna":
                    method_kw = _get_keyword_value(node, "method")
                    if isinstance(method_kw, ast.Constant) and str(method_kw.value).lower() in {
                        "bfill",
                        "backfill",
                    }:
                        findings.append(
                            AuditFinding(
                                code="TEMPORAL_BACKFILL_LEAK",
                                severity="critical",
                                location=f"{rel_path}:{node.lineno}",
                                message="Look-ahead leakage in temporal task: `fillna(method='bfill')` uses future observations.",
                            )
                        )
                elif attr == "rolling":
                    center_kw = _get_keyword_value(node, "center")
                    if isinstance(center_kw, ast.Constant) and center_kw.value is True:
                        findings.append(
                            AuditFinding(
                                code="TEMPORAL_CENTERED_ROLLING_LEAK",
                                severity="critical",
                                location=f"{rel_path}:{node.lineno}",
                                message="Look-ahead leakage in temporal task: `.rolling(..., center=True)` uses future timestamps.",
                            )
                        )

            # 2c. In-sample target memorization via `groupby(...).transform("mean"|"median")` outside CV loop
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "transform"
                and _chain_contains_groupby(node.func.value)
                and not _is_inside_cv_loop(node, parent_map)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and str(node.args[0].value).strip().lower() in {"mean", "median"}
            ):
                findings.append(
                    AuditFinding(
                        code="IN_SAMPLE_GROUP_MEAN_LEAKAGE",
                        severity="critical",
                        location=f"{rel_path}:{node.lineno}",
                        message=(
                            "In-sample group-mean memorization detected: `.groupby(...).transform('mean'|'median')` "
                            "computed outside a CV/LOO fold causes zero-error overfitting on small groups."
                        ),
                    )
                )

            # 2d. Degenerate `ttest_1samp(y, 0.0)` check on descriptive inference
            if cname == "ttest_1samp" and len(node.args) >= 2:
                popmean_arg = node.args[1]
                if (
                    isinstance(popmean_arg, ast.Constant)
                    and isinstance(popmean_arg.value, (int, float))
                    and float(popmean_arg.value) == 0.0
                ):
                    findings.append(
                        AuditFinding(
                            code="DEGENERATE_STATISTICAL_TEST",
                            severity="warning",
                            location=f"{rel_path}:{node.lineno}",
                            message=(
                                "Vacuous `ttest_1samp(..., 0.0)` detected; testing whether a non-negative metric "
                                "differs from zero is uninformative."
                            ),
                        )
                    )

            # 3. Temporal split violations
            if is_temporal_task:
                if cname == "train_test_split":
                    shuffle_kw = _get_keyword_value(node, "shuffle")
                    is_explicit_false = (
                        isinstance(shuffle_kw, ast.Constant) and shuffle_kw.value is False
                    )
                    if not is_explicit_false:
                        findings.append(
                            AuditFinding(
                                code="TEMPORAL_RANDOM_SPLIT",
                                severity="critical",
                                location=f"{rel_path}:{node.lineno}",
                                message=(
                                    "Temporal task calls `train_test_split` without `shuffle=False`; "
                                    "use `TimeSeriesSplit` or chronological cutoff."
                                ),
                            )
                        )
                elif cname in {"KFold", "StratifiedKFold"}:
                    shuffle_kw = _get_keyword_value(node, "shuffle")
                    is_shuffle_true = (
                        isinstance(shuffle_kw, ast.Constant) and shuffle_kw.value is True
                    )
                    if is_shuffle_true or not used_time_series_split:
                        findings.append(
                            AuditFinding(
                                code="TEMPORAL_RANDOM_SPLIT",
                                severity="critical",
                                location=f"{rel_path}:{node.lineno}",
                                message=(
                                    f"Temporal task uses `{cname}` instead of `TimeSeriesSplit` / chronological split."
                                ),
                            )
                        )

        # Record assignments binding a preprocessor/ColumnTransformer or factory helper to a variable
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            rhs_name = _get_call_name(node.value)
            is_preproc_factory = any(h in rhs_name.lower() for h in PREPROCESSOR_FACTORY_HINTS)
            if (rhs_name in PREPROCESSOR_CLASSES or is_preproc_factory) and not _is_inside_pipeline_call(
                node.value, parent_map
            ):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        preprocessor_vars[target.id] = rhs_name

    earliest_split_line = min(split_lines) if split_lines else None

    # 4. Preprocessing fit() / fit_transform() before split (or directly on full X/df/feature_df)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr not in {"fit_transform", "fit"}:
            continue
        if _is_inside_pipeline_call(node, parent_map) or _is_inside_cv_loop(node, parent_map):
            continue

        # Identify whether receiver is a known preprocessor instance or inline Preprocessor().fit_transform(...)
        receiver = node.func.value
        preproc_name: str | None = None
        if isinstance(receiver, ast.Name) and receiver.id in preprocessor_vars:
            preproc_name = preprocessor_vars[receiver.id]
        elif isinstance(receiver, ast.Call) and _get_call_name(receiver) in PREPROCESSOR_CLASSES:
            preproc_name = _get_call_name(receiver)

        if preproc_name is None:
            continue

        first_arg_name = (
            node.args[0].id.lower()
            if node.args and isinstance(node.args[0], ast.Name)
            else ""
        )
        looks_like_train_slice = any(hint in first_arg_name for hint in TRAIN_DATA_VAR_HINTS)
        looks_like_full_data = first_arg_name in FULL_DATA_VAR_NAMES

        called_before_split = earliest_split_line is not None and node.lineno < earliest_split_line
        if (called_before_split and not looks_like_train_slice) or (
            looks_like_full_data and not looks_like_train_slice
        ):
            findings.append(
                AuditFinding(
                    code="PREPROCESSING_FIT_BEFORE_SPLIT",
                    severity="critical",
                    location=f"{rel_path}:{node.lineno}",
                    message=(
                        f"Data leakage: `{preproc_name}.{node.func.attr}({first_arg_name or '...'})` "
                        "invoked outside a Pipeline/CV loop before train/test split or on full feature matrix."
                    ),
                )
            )

    # 5. Group split check on train.py
    if (
        effective_split == "grouped"
        and rel_path.endswith("train.py")
        and used_non_group_split_lines
        and not used_group_split
    ):
        line_no, sym = used_non_group_split_lines[0]
        findings.append(
            AuditFinding(
                code="MISSING_GROUP_SPLIT",
                severity="critical",
                location=f"{rel_path}:{line_no}",
                message=(
                    f"Grouped task uses `{sym}` without `GroupKFold` / `GroupShuffleSplit` "
                    "/ `StratifiedGroupKFold`, risking entity leakage across folds."
                ),
            )
        )

    return findings


def audit_modeling_workspace(
    *,
    workspace_dir: Path,
    problem_spec: ProblemSpecArtifact,
    modeling_result: ModelingResultArtifact,
    suspicious_r2_threshold: float = 0.995,
    suspicious_auc_threshold: float = 0.995,
    min_relative_improvement: float = 0.005,
) -> DeterministicAuditReport:
    """Run full deterministic AST + numerical anti-leakage and baseline-honesty audit."""
    findings: list[AuditFinding] = []
    audited_files: list[str] = []

    effective_split = modeling_result.split_strategy
    is_descriptive = effective_split == "descriptive_inference"
    is_temporal_task = (
        not is_descriptive
        and (
            effective_split == "temporal"
            or problem_spec.recommended_split_strategy == "temporal"
            or problem_spec.ds_task_family == DSTaskFamily.TIME_SERIES_FORECASTING
        )
    )

    candidate_files = [
        ("src/features/build_features.py", False),
        ("src/models/train.py", False),
        ("src/models/evaluate.py", False),
        ("src/models/inference.py", False),
        ("tests/test_features_and_model.py", True),
    ]
    for rel_path, is_test in candidate_files:
        full_path = workspace_dir / rel_path
        if not full_path.exists():
            continue
        audited_files.append(rel_path)
        source = full_path.read_text(encoding="utf-8")
        findings.extend(
            _audit_single_python_file(
                rel_path=rel_path,
                source=source,
                effective_split=effective_split,
                is_temporal_task=is_temporal_task,
                is_test_file=is_test,
            )
        )

    # Load raw modeling_metrics.json if available for target_column & higher_is_better metadata
    metrics_json_path = workspace_dir / "models" / "modeling_metrics.json"
    metrics_raw: dict[str, Any] = {}
    if metrics_json_path.exists():
        try:
            metrics_raw = json.loads(metrics_json_path.read_text(encoding="utf-8"))
        except Exception:
            metrics_raw = {}

    # Numerical Check 1: Reproducibility
    if not modeling_result.reproducibility_verified:
        findings.append(
            AuditFinding(
                code="REPRODUCIBILITY_UNVERIFIED",
                severity="critical",
                location="04_modeling_result.json",
                message="Clean subprocess reproducibility check (`python -m src.models.train`) did not pass.",
            )
        )

    # Numerical Check 2: Baseline presence & finite metrics
    baseline_rows = [row for row in modeling_result.comparisons if row.is_baseline]
    candidate_rows = [row for row in modeling_result.comparisons if not row.is_baseline]
    if not baseline_rows:
        findings.append(
            AuditFinding(
                code="MISSING_BASELINE_ROW",
                severity="critical",
                location="04_modeling_result.json",
                message="Modeling comparison table lacks an explicit honest baseline row (`is_baseline=True`).",
            )
        )

    for row in modeling_result.comparisons:
        if not math.isfinite(row.primary_metric_value):
            findings.append(
                AuditFinding(
                    code="NON_FINITE_METRIC",
                    severity="critical",
                    location="04_modeling_result.json",
                    message=f"Model `{row.model_name}` has non-finite primary metric.",
                )
            )
        for sk, sv in row.secondary_metrics.items():
            if not math.isfinite(sv):
                findings.append(
                    AuditFinding(
                        code="NON_FINITE_METRIC",
                        severity="critical",
                        location="04_modeling_result.json",
                        message=f"Model `{row.model_name}` has non-finite secondary metric `{sk}`.",
                    )
                )

    # Numerical Check 3: Suspicious near-perfect metrics (applies to predictive AND descriptive modes)
    for row in candidate_rows:
        all_metrics: list[tuple[str, float]] = [
            (row.primary_metric_name, row.primary_metric_value),
            *list(row.secondary_metrics.items()),
        ]
        for m_name, m_val in all_metrics:
            norm = m_name.strip().lower().replace("-", "_").replace(" ", "_")
            if any(tok in norm for tok in ("r2", "r^2", "r²")) and m_val > suspicious_r2_threshold:
                findings.append(
                    AuditFinding(
                        code="SUSPICIOUS_PERFECT_METRIC",
                        severity="critical",
                        location="04_modeling_result.json",
                        message=(
                            f"Suspiciously near-perfect R²={m_val:.5f} (> {suspicious_r2_threshold}) "
                            f"for `{row.model_name}` strongly suggests target leakage."
                        ),
                    )
                )
            elif (
                not is_descriptive
                and any(tok in norm for tok in ("auc", "roc_auc", "accuracy", "f1"))
                and m_val > suspicious_auc_threshold
            ):
                findings.append(
                    AuditFinding(
                        code="SUSPICIOUS_PERFECT_METRIC",
                        severity="critical",
                        location="04_modeling_result.json",
                        message=(
                            f"Suspiciously near-perfect {m_name}={m_val:.5f} (> {suspicious_auc_threshold}) "
                            f"for `{row.model_name}` strongly suggests target leakage."
                        ),
                    )
                )
            elif (
                any(tok in norm for tok in ("mae", "rmse", "mse", "mape"))
                and abs(m_val) <= 1e-9
            ):
                findings.append(
                    AuditFinding(
                        code="SUSPICIOUS_PERFECT_METRIC",
                        severity="critical",
                        location="04_modeling_result.json",
                        message=(
                            f"Exact-zero error ({m_name}={m_val:.6f}) for `{row.model_name}` "
                            "on real-world data strongly suggests target leakage or zero-DoF overfitting."
                        ),
                    )
                )
            elif "mape" in norm and "smape" not in norm and abs(m_val) > 1e6:
                findings.append(
                    AuditFinding(
                        code="EXPLOSIVE_PERCENTAGE_METRIC",
                        severity="critical",
                        location="04_modeling_result.json",
                        message=(
                            f"Explosive {m_name}={m_val:.3e} for `{row.model_name}` indicates "
                            "division by zero/near-zero target values. Replace MAPE with MAE, RMSE, or sMAPE."
                        ),
                    )
                )

    # Numerical Check 3b: Degenerate statistical tests in `modeling_metrics.json` (e.g. Kruskal 0.0 / p=1.0)
    stat_tests = metrics_raw.get("statistical_tests")
    if isinstance(stat_tests, dict):
        for test_name, test_val in stat_tests.items():
            if not isinstance(test_val, dict):
                continue
            stat_num = test_val.get("statistic")
            p_num = test_val.get("p_value")
            if (
                isinstance(stat_num, (int, float))
                and isinstance(p_num, (int, float))
                and abs(float(stat_num)) <= 1e-12
                and abs(float(p_num) - 1.0) <= 1e-12
            ):
                findings.append(
                    AuditFinding(
                        code="DEGENERATE_STATISTICAL_TEST",
                        severity="critical",
                        location="models/modeling_metrics.json",
                        message=(
                            f"Degenerate statistical test `{test_name}` (statistic=0.0, p_value=1.0) "
                            "indicates insufficient group sample sizes."
                        ),
                    )
                )

    # Numerical Check 4: Target name leaking into top_features_or_shap (including ColumnTransformer `num__target` prefixes)
    target_col = str(metrics_raw.get("target_column") or "").strip().lower()
    if target_col:
        for feat_item in modeling_result.top_features_or_shap:
            raw_feat = str(feat_item.get("feature") or feat_item.get("name") or "").strip().lower()
            stripped_feat = raw_feat.split("__")[-1] if "__" in raw_feat else raw_feat
            if stripped_feat and stripped_feat == target_col:
                findings.append(
                    AuditFinding(
                        code="TARGET_IN_TOP_FEATURES",
                        severity="critical",
                        location="04_modeling_result.json",
                        message=(
                            f"Target column `{target_col}` appears inside `top_features_or_shap` as `{raw_feat}`."
                        ),
                    )
                )

        # Numerical Check 4b: Univariate proxy features with |r(x_j, y)| > 0.985 in dataset_clean.csv
        top_feat_stripped = {
            str(item.get("feature") or item.get("name") or "").strip().lower().split("__")[-1]
            for item in modeling_result.top_features_or_shap
        }
        raw_feature_names = metrics_raw.get("feature_names")
        active_feature_names = {
            str(fn).strip().lower().split("__")[-1]
            for fn in (raw_feature_names if isinstance(raw_feature_names, list) else [])
            if str(fn).strip()
        } | {f for f in top_feat_stripped if f}

        clean_csv_path = workspace_dir / "data" / "processed" / "dataset_clean.csv"
        proxy_hits = _compute_proxy_feature_correlations(
            clean_csv_path,
            target_col,
            threshold=0.985,
        )
        for col_name, r_val in proxy_hits:
            if not active_feature_names or col_name.lower() in active_feature_names:
                findings.append(
                    AuditFinding(
                        code="NEAR_PERFECT_PROXY_FEATURE",
                        severity="critical",
                        location="data/processed/dataset_clean.csv",
                        message=(
                            f"Feature `{col_name}` has near-perfect univariate correlation (|r|={abs(r_val):.4f} > 0.985) "
                            f"with target `{target_col}`, strongly suggesting proxy leakage."
                        ),
                    )
                )

        # Numerical Check 4c: Multivariate / algebraic target-component leakage
        # (e.g. n_hombres + proporcion_mujeres reconstructing total_beneficiarios or n_mujeres)
        component_hits = _detect_target_component_leakage(
            clean_csv_path,
            target_col,
            active_features=active_feature_names or None,
        )
        for involved_cols, formula_desc, _score in component_hits:
            cols_str = ", ".join(f"`{c}`" for c in involved_cols)
            findings.append(
                AuditFinding(
                    code="TARGET_COMPONENT_LEAKAGE",
                    severity="critical",
                    location="data/processed/dataset_clean.csv",
                    message=(
                        f"Target-component leakage detected: features {cols_str} reconstruct target "
                        f"`{target_col}` ({formula_desc}). Exclude contemporaneous target components "
                        f"and derived proportions ({cols_str}) via `exclude_columns`."
                    ),
                )
            )

        # Numerical Check 4d: High-cardinality row-unique geo/ID code used as model feature
        # (e.g. codigo_comuna=15101 treated as continuous predictor in a 344-row communal dataset)
        if clean_csv_path.is_file() and active_feature_names:
            try:
                with clean_csv_path.open("r", encoding="utf-8", errors="replace", newline="") as _fh:
                    _reader = csv.DictReader(_fh)
                    _c_rows = list(_reader)
                    _c_cols = list(_reader.fieldnames or [])
                if len(_c_rows) >= 15:
                    for _col in _c_cols:
                        if _col.lower() not in active_feature_names:
                            continue
                        if not is_geo_or_id_code_column(_col):
                            continue
                        _vals = {
                            str(r.get(_col) or "").strip()
                            for r in _c_rows
                            if str(r.get(_col) or "").strip()
                        }
                        if len(_vals) > 30 and len(_vals) / len(_c_rows) >= 0.80:
                            findings.append(
                                AuditFinding(
                                    code="HIGH_CARDINALITY_ID_CODE_FEATURE",
                                    severity="critical",
                                    location="data/processed/dataset_clean.csv",
                                    message=(
                                        f"High-cardinality territorial/ID code `{_col}` "
                                        f"({len(_vals)} unique values in {len(_c_rows)} rows) is used as a "
                                        f"model feature; exclude `{_col}` via `exclude_columns`."
                                    ),
                                )
                            )
            except OSError:
                pass

        # Numerical Check 4e: Synthetic-index-only / zero-substantive-feature model guard
        _synthetic_index_names = {"row_order_index", "time_index", "index", "idx"}
        if active_feature_names and all(
            fn in _synthetic_index_names or is_categorical_or_identifier_code(fn)
            for fn in active_feature_names
        ) and any(fn in _synthetic_index_names for fn in active_feature_names):
            findings.append(
                AuditFinding(
                    code="NO_SUBSTANTIVE_FEATURES",
                    severity="critical",
                    location="models/modeling_metrics.json",
                    message=(
                        "Model relies exclusively on synthetic row/time indices or raw ID/geo codes "
                        f"({', '.join(sorted(active_feature_names))}) with zero substantive domain features."
                    ),
                )
            )
    # Numerical Check 5: Baseline honesty comparison
    primary_metric_name = (
        baseline_rows[0].primary_metric_name
        if baseline_rows
        else (
            modeling_result.comparisons[0].primary_metric_name
            if modeling_result.comparisons
            else problem_spec.primary_ds_metric
        )
    )
    explicit_higher = (
        metrics_raw.get("higher_is_better")
        if isinstance(metrics_raw.get("higher_is_better"), bool)
        else None
    )
    higher_is_better = is_higher_better_metric(primary_metric_name, explicit_flag=explicit_higher)

    baseline_val = modeling_result.baseline_metric_value
    best_val = modeling_result.best_model_metric_value
    raw_improvement = (best_val - baseline_val) if higher_is_better else (baseline_val - best_val)
    if abs(baseline_val) < 0.05:
        rel_improvement_pct = round(raw_improvement * 100.0, 2)
    else:
        rel_improvement_pct = round((raw_improvement / abs(baseline_val)) * 100.0, 2)

    deterministic_beats = compute_beats_baseline(
        baseline_value=baseline_val,
        best_value=best_val,
        metric_name=primary_metric_name,
        higher_is_better=higher_is_better,
        min_relative_improvement=min_relative_improvement,
    )

    # Flag negative out-of-sample R² explicitly so no model worse than the mean is approved silently
    best_row = next(
        (r for r in modeling_result.comparisons if r.model_name == modeling_result.best_model_name),
        None,
    )
    if best_row is not None:
        best_r2_val: float | None = None
        for k, v in (best_row.secondary_metrics or {}).items():
            if k.strip().lower() in {"r2", "r^2", "r²"} and math.isfinite(float(v)):
                best_r2_val = float(v)
                break
        if best_r2_val is not None and best_r2_val < 0.0:
            findings.append(
                AuditFinding(
                    code="NEGATIVE_OOS_R2",
                    severity="warning",
                    location="04_modeling_result.json",
                    message=(
                        f"Best model `{modeling_result.best_model_name}` has negative out-of-sample "
                        f"R² ({best_r2_val:.4f} < 0): it underperforms the mean out-of-sample and must "
                        "not be presented as a reliable predictive or Monte Carlo simulation engine."
                    ),
                )
            )

        # Substantive-Signal Gate for descriptive_inference: block completely vacuous zero-signal runs
        # (beats_baseline=False, OOS R² <= 0.01, in_sample_r2 < 0.05, and zero significant coefficients p < 0.05)
        if is_descriptive and not deterministic_beats and best_r2_val is not None and best_r2_val <= 0.01:
            stat_inf = metrics_raw.get("statistical_inference")
            if isinstance(stat_inf, dict):
                in_r2 = stat_inf.get("in_sample_r2")
                coefs = stat_inf.get("coefficients")
                pvals = [
                    float(c["p_value"])
                    for c in (coefs if isinstance(coefs, list) else [])
                    if isinstance(c, dict)
                    and isinstance(c.get("p_value"), (int, float))
                    and math.isfinite(float(c["p_value"]))
                ]
                if (
                    isinstance(in_r2, (int, float))
                    and float(in_r2) < 0.05
                    and pvals
                    and all(p >= 0.05 for p in pvals)
                ):
                    findings.append(
                        AuditFinding(
                            code="NO_STATISTICAL_SIGNAL",
                            severity="critical",
                            location="models/modeling_metrics.json",
                            message=(
                                f"Zero statistical signal in `descriptive_inference`: best model "
                                f"`{modeling_result.best_model_name}` does not beat baseline "
                                f"(OOS R²={best_r2_val:.4f}, in-sample R²={float(in_r2):.4f} < 0.05) "
                                f"and all {len(pvals)} coefficient(s) have p >= 0.05."
                            ),
                        )
                    )

    # Flag statutory/definitional circularity (e.g. predicting Chilean UF from IPC)
    target_low = str(metrics_raw.get("target_column") or "").strip().lower()
    feature_names_low = {
        str(item.get("feature") or item.get("name") or "").strip().lower()
        for item in modeling_result.top_features_or_shap
    }
    if target_low == "uf" and any(fn == "ipc" or fn.startswith("ipc_") for fn in feature_names_low):
        findings.append(
            AuditFinding(
                code="CIRCULAR_MACRO_TARGET",
                severity="warning",
                location="models/modeling_metrics.json",
                message=(
                    "Target `uf` is legally indexed to lagged `ipc` in Chile; modeling UF level from "
                    "IPC features is partially circular and should be documented as a core caveat."
                ),
            )
        )

    baseline_gate_passed = True
    if not is_descriptive and not deterministic_beats:
        baseline_gate_passed = False
        findings.append(
            AuditFinding(
                code="BASELINE_NOT_BEATEN",
                severity="warning",
                location="04_modeling_result.json",
                message=(
                    f"Best candidate `{modeling_result.best_model_name}` ({best_val:.4f}) does not "
                    f"meaningfully beat honest baseline ({baseline_val:.4f}) on `{primary_metric_name}` "
                    f"(relative change={rel_improvement_pct:+.2f}%, required >= {min_relative_improvement * 100:.2f}%)."
                ),
            )
        )

    leakage_audit_passed = not any(f.severity == "critical" for f in findings)
    return DeterministicAuditReport(
        findings=findings,
        leakage_audit_passed=leakage_audit_passed,
        baseline_gate_passed=baseline_gate_passed,
        deterministic_beats_baseline=deterministic_beats,
        relative_improvement_pct=rel_improvement_pct,
        audited_files=audited_files,
    )


REVIEWER_SYSTEM_PROMPT = """\
Eres un Principal Data Scientist escéptico y guardián de reputación profesional auditando un proyecto de Data Science antes de publicarlo en GitHub.

TU MISIÓN:
1. Revisar con escepticismo técnico tanto el código real (`build_features.py`, `train.py`) como las métricas calculadas (`04_modeling_result.json`) y el reporte determinista `deterministic_audit`.
2. Detectar data leakage sutil (variables post-evento, proxies del target, fugas temporales/grupales) que incluso un análisis AST pueda haber pasado por alto.
3. Evaluar si el modelo realmente supera de forma honesta al baseline o si conviene:
   - `APPROVE_MODEL`: cero leakage, reproducibilidad verificada y valor real claro (ya sea modelo predictivo superior al baseline o hallazgo estadístico/descriptivo riguroso en modo `descriptive_inference`).
   - `RETRY_MODELING`: hay leakage corregible, split inadecuado o margen claro para mejorar features/modelos en un nuevo intento (entregar `retry_instructions` concretas y accionables).
   - `PIVOT_TO_STATISTICAL_INSIGHT`: el problema no tiene señal predictiva real sobre el baseline o los datos son demasiado acotados para ML complejo; pivotar honestamente a un hallazgo estadístico/econométrico/descriptivo transparente.
4. Traducir los números reales a impacto ciudadano comprensible en español (`citizen_impact_translation`) sin exageraciones ni hype.
5. Listar limitaciones metodológicas y de datos 100% honestas (`limitations`).

REGLA ABSOLUTA:
- Jamás inventes métricas ni afirmes que un modelo superó al baseline si los números reales no lo respaldan.
- Audita SIEMPRE fuga estructural/semántica de **componentes del target** (ej. subtotales o particiones contemporáneas como `n_hombres`/`n_mujeres`, proporciones/tasas derivadas del target como `proporcion_mujeres`, o identidades contables que reconstruyan el target). Si existe tal fuga, DEBES devolver `decision="RETRY_MODELING"`, listar las columnas culpables en `additional_leakage_findings` y ordenar excluirlas en `retry_instructions` (`exclude_columns`).
- Verifica estrictamente las UNIDADES reales de la variable objetivo (`target_column`): por ejemplo, si el target es `uf`, su valor y su RMSE/MAE están en **pesos chilenos (CLP)**, nunca en "UF".
- Si `R² < 0` o los `p_value` de las variables son `>= 0.05`, decláralo explícitamente y jamás afirmes causalidad ni que una variable es "el principal determinante" de un resultado que no está en el dataset.
- Si `deterministic_audit.leakage_audit_passed` es `false`, NO puedes aprobar el modelo (`APPROVE_MODEL` está prohibido).
- Sé conciso y preciso (máximo 2 oraciones por ítem en listas y párrafos breves) para que la salida JSON sea completa y nunca se trunque.
"""


class SkepticalReviewNarrative(BaseModel):
    """Structured LLM review output combined with deterministic audit enforcement."""

    decision: ReviewerDecision
    additional_leakage_findings: list[str] = Field(default_factory=list)
    baseline_comparison_summary: str = Field(min_length=20)
    citizen_impact_translation: str = Field(min_length=20)
    methodology_overview: str = Field(min_length=20)
    limitations: list[str] = Field(min_length=2)
    ethical_and_data_caveats: list[str] = Field(default_factory=list)
    retry_instructions: str | None = None


def determine_deterministic_verdict(
    *,
    audit: DeterministicAuditReport,
    modeling_result: ModelingResultArtifact,
    modeling_attempt: int,
    max_review_retries: int,
    already_pivoted: bool,
) -> tuple[ReviewerDecision, bool, list[str], str | None]:
    """Pure deterministic state machine deciding APPROVE / RETRY / PIVOT without LLM dependency."""
    all_findings: list[str] = [
        f"[{f.severity.upper()}][{f.code}] ({f.location}) {f.message}" for f in audit.findings
    ]
    can_retry = modeling_attempt <= max_review_retries

    # 1. Critical AST or numerical leakage NEVER gets APPROVE_MODEL
    if not audit.leakage_audit_passed:
        crit_text = "; ".join(f.message for f in audit.critical_findings)
        fallback_text = crit_text or "; ".join(all_findings[:3]) or "Revisa fugas de datos detectadas."
        if can_retry:
            return (
                ReviewerDecision.RETRY_MODELING,
                False,
                all_findings,
                f"Corrige obligatoriamente los hallazgos críticos de leakage/integridad: {fallback_text}",
            )
        if not already_pivoted:
            return (
                ReviewerDecision.PIVOT_TO_STATISTICAL_INSIGHT,
                False,
                all_findings,
                "Reintentos de ML agotados con hallazgos de leakage. Pivota a análisis estadístico/descriptivo "
                "honesto (`split_strategy='descriptive_inference'`) sin ML predictivo forzado.",
            )
        return (
            ReviewerDecision.RETRY_MODELING,
            False,
            all_findings,
            f"Auditoría anti-leakage fallida incluso tras pivote: {fallback_text}",
        )

    # 2. Honest descriptive/econometric inference with zero leakage is ALWAYS approved
    if already_pivoted or modeling_result.split_strategy == "descriptive_inference":
        return ReviewerDecision.APPROVE_MODEL, True, all_findings, None

    # 3. Predictive ML that fails to beat honest baseline NEVER gets APPROVE_MODEL
    if not audit.baseline_gate_passed:
        best_r2: float | None = None
        for row in modeling_result.comparisons:
            if row.model_name == modeling_result.best_model_name:
                for k, v in row.secondary_metrics.items():
                    if k.strip().lower() in {"r2", "r^2", "r²"} and math.isfinite(float(v)):
                        best_r2 = float(v)
                        break
        severe_overfit = (
            (audit.relative_improvement_pct is not None and audit.relative_improvement_pct < -25.0)
            or (best_r2 is not None and best_r2 < -0.15)
        )
        if not can_retry or severe_overfit:
            return (
                ReviewerDecision.PIVOT_TO_STATISTICAL_INSIGHT,
                True,
                all_findings,
                "El modelo predictivo no supera al baseline honesto (o presenta sobreajuste severo out-of-sample). "
                "Pivota a análisis estadístico/econométrico descriptivo transparente (`split_strategy='descriptive_inference'`) "
                "con tamaños de efecto, intervalos de confianza y comparación contra un benchmark nulo honesto.",
            )
        return (
            ReviewerDecision.RETRY_MODELING,
            True,
            all_findings,
            "El modelo candidato no supera al baseline honesto. Ajusta regularización, selección de variables "
            "exógenas o arquitectura candidata, o pivota a un hallazgo estadístico descriptivo transparente.",
        )

    # 4. Verified leak-free predictive model beating honest baseline -> APPROVE
    return ReviewerDecision.APPROVE_MODEL, True, all_findings, None


def _build_deterministic_review_narrative(
    *,
    problem_spec: ProblemSpecArtifact,
    eda_report: EDAReportArtifact,
    modeling_result: ModelingResultArtifact,
    audit: DeterministicAuditReport,
    decision: ReviewerDecision,
    retry_instructions: str | None,
    pivoted: bool,
) -> SkepticalReviewNarrative:
    """Build a truthful Spanish SkepticalReviewNarrative strictly from deterministic metrics & audit."""
    primary_metric = (
        modeling_result.comparisons[0].primary_metric_name
        if modeling_result.comparisons
        else problem_spec.primary_ds_metric
    )
    rel_text = (
        f" (cambio relativo {audit.relative_improvement_pct:+.2f}%)"
        if audit.relative_improvement_pct is not None
        else ""
    )
    if pivoted or modeling_result.split_strategy == "descriptive_inference":
        baseline_summary = (
            f"En modo inferencia estadística/descriptiva (`descriptive_inference`), el estimador "
            f"`{modeling_result.best_model_name}` registró `{primary_metric}={modeling_result.best_model_metric_value:.4f}` "
            f"frente al benchmark nulo `{modeling_result.baseline_metric_value:.4f}`{rel_text}. "
            "El análisis prioriza transparencia interpretativa y efectos cuantificados sobre predicción forzada."
        )
    elif modeling_result.beats_baseline:
        baseline_summary = (
            f"El mejor candidato `{modeling_result.best_model_name}` superó al baseline honesto con "
            f"`{primary_metric}={modeling_result.best_model_metric_value:.4f}` frente a "
            f"`{modeling_result.baseline_metric_value:.4f}`{rel_text} bajo validación `{modeling_result.split_strategy}`."
        )
    else:
        baseline_summary = (
            f"El mejor candidato `{modeling_result.best_model_name}` (`{primary_metric}={modeling_result.best_model_metric_value:.4f}`) "
            f"no superó el umbral frente al baseline honesto (`{modeling_result.baseline_metric_value:.4f}`{rel_text})."
        )

    methodology = (
        f"Se entrenó y auditó un pipeline reproducible (`python -m {modeling_result.train_script_module}`) "
        f"sobre `{eda_report.row_count_clean:,}` observaciones reales y `{eda_report.column_count}` variables "
        f"con estrategia de validación `{modeling_result.split_strategy}` y auditoría AST/numérica anti-leakage "
        f"({'aprobada' if audit.leakage_audit_passed else 'con hallazgos críticos'})."
    )
    citizen_impact = (
        f"Para responder '{problem_spec.executive_question}', los resultados permiten cuantificar "
        f"evidencia verificable en términos de {problem_spec.business_or_citizen_metric} sin extrapolar "
        "más allá de los datos públicos disponibles."
    )
    limitations = [
        f"Tamaño muestral efectivo limitado a {eda_report.row_count_clean:,} filas reales tras limpieza verificada.",
        "Las relaciones observadas son estadísticas/observacionales y no implican causalidad directa sin diseño experimental.",
    ]
    if eda_report.temporal_coverage:
        limitations.append(
            f"Cobertura temporal acotada a `{eda_report.temporal_coverage}`; cambios estructurales posteriores pueden alterar el patrón."
        )

    return SkepticalReviewNarrative(
        decision=decision,
        additional_leakage_findings=[],
        baseline_comparison_summary=baseline_summary,
        citizen_impact_translation=citizen_impact,
        methodology_overview=methodology,
        limitations=limitations,
        ethical_and_data_caveats=[
            "Basado exclusivamente en fuentes abiertas verificadas por SHA-256 sin datos personales sensibles."
        ],
        retry_instructions=retry_instructions,
    )


def _enforce_deterministic_policy(
    *,
    llm_review: SkepticalReviewNarrative,
    audit: DeterministicAuditReport,
    modeling_result: ModelingResultArtifact,
    modeling_attempt: int,
    max_review_retries: int,
    already_pivoted: bool,
) -> tuple[ReviewerDecision, bool, list[str], str | None]:
    """Enforce non-negotiable anti-leakage and baseline honesty guardrails over LLM judgment."""
    det_decision, det_leakage_passed, all_findings, det_retry = determine_deterministic_verdict(
        audit=audit,
        modeling_result=modeling_result,
        modeling_attempt=modeling_attempt,
        max_review_retries=max_review_retries,
        already_pivoted=already_pivoted,
    )
    for extra in llm_review.additional_leakage_findings:
        cleaned = extra.strip()
        if cleaned and cleaned not in all_findings:
            all_findings.append(f"[LLM_REVIEW] {cleaned}")

    # Deterministic failure (leakage or baseline miss) always wins
    if det_decision != ReviewerDecision.APPROVE_MODEL:
        return det_decision, det_leakage_passed, all_findings, llm_review.retry_instructions or det_retry

    can_retry = modeling_attempt <= max_review_retries
    has_llm_leakage = _has_substantive_llm_leakage_finding(llm_review.additional_leakage_findings)
    llm_blocks_for_leakage = has_llm_leakage and (
        llm_review.decision != ReviewerDecision.PIVOT_TO_STATISTICAL_INSIGHT
    )

    # Hard Guardrail: substantive semantic/target-component leakage flagged by the senior LLM reviewer
    # MUST block approval (even in descriptive_inference or when LLM forgot to flip decision to RETRY_MODELING)
    if llm_blocks_for_leakage:
        leak_summary = "; ".join(llm_review.additional_leakage_findings[:3])
        retry_instr = (
            llm_review.retry_instructions
            or f"Corrige obligatoriamente el leakage de componentes del target detectado por el Revisor Escéptico: {leak_summary}"
        )
        if can_retry:
            return ReviewerDecision.RETRY_MODELING, False, all_findings, retry_instr
        if not already_pivoted:
            return (
                ReviewerDecision.PIVOT_TO_STATISTICAL_INSIGHT,
                False,
                all_findings,
                f"Reintentos agotados con leakage semántico ({leak_summary}). Pivota a inferencia descriptiva excluyendo esas columnas.",
            )
        return ReviewerDecision.RETRY_MODELING, False, all_findings, retry_instr

    # Respect an explicit LLM RETRY_MODELING decision while retry budget remains
    if llm_review.decision == ReviewerDecision.RETRY_MODELING and can_retry:
        retry_instr = (
            llm_review.retry_instructions
            or "Corrige los problemas metodológicos o de selección de variables reportados por el Revisor Escéptico."
        )
        return ReviewerDecision.RETRY_MODELING, det_leakage_passed, all_findings, retry_instr

    # Once already pivoted to descriptive_inference with verified zero leakage, NEVER bounce back to RETRY_MODELING
    if (already_pivoted or modeling_result.split_strategy == "descriptive_inference") and det_leakage_passed:
        return ReviewerDecision.APPROVE_MODEL, True, all_findings, None

    # Deterministic audit approved predictive model; honor an explicit LLM pivot request only if not yet pivoted
    if llm_review.decision == ReviewerDecision.PIVOT_TO_STATISTICAL_INSIGHT and not already_pivoted:
        pivot_instr = llm_review.retry_instructions or (
            "Pivota a análisis estadístico/descriptivo honesto (`split_strategy='descriptive_inference'`) "
            "con pruebas de hipótesis, tamaños de efecto, intervalos de confianza y comparación contra "
            "benchmark nulo, sin forzar ML predictivo."
        )
        return ReviewerDecision.PIVOT_TO_STATISTICAL_INSIGHT, det_leakage_passed, all_findings, pivot_instr

    return ReviewerDecision.APPROVE_MODEL, True, all_findings, None


def _render_model_card_md(
    *,
    problem_spec: ProblemSpecArtifact,
    eda_report: EDAReportArtifact,
    modeling_result: ModelingResultArtifact,
    audit: DeterministicAuditReport,
    narrative: SkepticalReviewNarrative,
    final_decision: ReviewerDecision,
    leakage_passed: bool,
    all_findings: list[str],
    pivoted: bool,
) -> str:
    """Render `docs/MODEL_CARD.md` with ground-truth metrics, audit findings, and honest caveats."""
    pivot_badge = (
        "Pivote honesto a Inferencia Estadística / Descriptiva"
        if (pivoted or modeling_result.split_strategy == "descriptive_inference")
        else "Modelamiento Predictivo Auditado"
    )
    lines = [
        f"# Model Card — {problem_spec.title}",
        "",
        f"- **Proyecto (`slug`):** `{problem_spec.project_slug}`",
        f"- **Familia Data Science:** `{problem_spec.ds_task_family.value}`",
        f"- **Modalidad aprobada:** {pivot_badge}",
        f"- **Veredicto Revisor Escéptico:** `{final_decision.value}`",
        f"- **Auditoría Anti-Leakage:** `{'PASS' if leakage_passed else 'FAIL'}`",
        f"- **Reproducibilidad verificada (`python -m src.models.train`):** `{'YES' if modeling_result.reproducibility_verified else 'NO'}`",
        f"- **Estrategia de Split:** `{modeling_result.split_strategy}`",
        "",
        "## 1. Pregunta Ejecutiva y Traducción a Impacto Ciudadano",
        "",
        f"**Pregunta:** {problem_spec.executive_question}",
        "",
        narrative.citizen_impact_translation,
        "",
        "## 2. Metodología y Diseño Experimental",
        "",
        narrative.methodology_overview,
        "",
        f"- **Dataset procesado:** `{eda_report.processed_dataset_path}` (`{eda_report.row_count_clean:,}` filas x `{eda_report.column_count}` columnas)",
        f"- **Cobertura temporal:** `{eda_report.temporal_coverage or 'No aplica / no temporal'}`",
        f"- **Baseline honesto definido:** **{problem_spec.baseline_definition.name}** — {problem_spec.baseline_definition.description}",
        "",
        "## 3. Comparación Honesta: Baseline vs. Modelos Candidatos",
        "",
        narrative.baseline_comparison_summary,
        "",
        "| Modelo | Rol | Métrica Primaria | Valor | Métricas Secundarias |",
        "|---|---|---|---:|---|",
    ]

    for row in modeling_result.comparisons:
        role = "Baseline Honesto" if row.is_baseline else "Candidato"
        sec_str = (
            ", ".join(f"{k}={v:.4f}" for k, v in row.secondary_metrics.items())
            if row.secondary_metrics
            else "—"
        )
        lines.append(
            f"| `{row.model_name}` | {role} | `{row.primary_metric_name}` | `{row.primary_metric_value:.4f}` | {sec_str} |"
        )

    lines.extend(
        [
            "",
            f"- **Mejor modelo:** `{modeling_result.best_model_name}` (`{modeling_result.best_model_metric_value:.4f}` vs baseline `{modeling_result.baseline_metric_value:.4f}`)",
            f"- **¿Supera al baseline?:** `{'Sí' if modeling_result.beats_baseline else 'No'}`"
            + (
                f" (cambio relativo: `{audit.relative_improvement_pct:+.2f}%`)"
                if audit.relative_improvement_pct is not None
                else ""
            ),
            "",
            "## 4. Interpretabilidad y Variables Más Influyentes",
            "",
        ]
    )

    if modeling_result.top_features_or_shap:
        lines.extend(
            [
                "| Variable / Feature | Importancia / Efecto | Método |",
                "|---|---:|---|",
            ]
        )
        for item in modeling_result.top_features_or_shap[:12]:
            fname = str(item.get("feature") or item.get("name") or "unknown")
            imp = item.get("importance", item.get("value", "N/A"))
            imp_str = f"{imp:.4f}" if isinstance(imp, (int, float)) else str(imp)
            method = str(item.get("method", "feature_importance"))
            lines.append(f"| `{fname}` | `{imp_str}` | `{method}` |")
    else:
        lines.append("_No se reportaron importancias individuales para este análisis._")

    lines.extend(
        [
            "",
            "## 5. Auditoría Anti-Leakage y Calidad (AST + Numérica)",
            "",
            f"- **Archivos auditados:** {', '.join(f'`{p}`' for p in audit.audited_files) or 'Ninguno'}",
            f"- **Hallazgos críticos:** `{len(audit.critical_findings)}` | **Advertencias:** `{len(audit.warning_findings)}`",
        ]
    )
    if all_findings:
        lines.append("")
        for finding in all_findings:
            lines.append(f"- {finding}")
    else:
        lines.append("- Sin hallazgos de data leakage ni anomalías numéricas detectadas.")

    lines.extend(["", "## 6. Limitaciones, Supuestos y No-Objetivos", ""])
    for lim in narrative.limitations:
        lines.append(f"- {lim}")
    if narrative.ethical_and_data_caveats:
        lines.extend(["", "### Consideraciones Éticas y de Cobertura de Datos", ""])
        for caveat in narrative.ethical_and_data_caveats:
            lines.append(f"- {caveat}")

    lines.extend(["", "### No-Objetivos Explícitos", ""])
    for ng in problem_spec.explicit_non_goals:
        lines.append(f"- {ng}")

    lines.extend(
        [
            "",
            "## 7. Artefactos y Trazabilidad",
            "",
            "- Procedencia de datos crudos (`SHA-256`): `data/README.md`",
            f"- Diccionario de datos: `{eda_report.data_dictionary_path}`",
            f"- Módulo de entrenamiento reproducible: `python -m {modeling_result.train_script_module}`",
        ]
    )
    for art in modeling_result.exported_artifacts:
        lines.append(f"- Artefacto exportado: `{art}`")
    lines.append("")
    return "\n".join(lines)


class SkepticalSeniorReviewerAgent(BaseAgent):
    """Agent 5: audits leakage (AST + numerical), enforces baseline honesty, writes docs/MODEL_CARD.md."""

    name = "SkepticalSeniorReviewerAgent"
    phase_name = "validation"

    def run(
        self,
        *,
        problem_spec: ProblemSpecArtifact,
        eda_report: EDAReportArtifact,
        modeling_result: ModelingResultArtifact,
        workspace_dir: Path | None = None,
        modeling_attempt: int = 1,
        already_pivoted: bool = False,
    ) -> tuple[ValidationCardArtifact, Path]:
        resolved_workspace = (
            workspace_dir or (self.ctx.settings.workspaces_dir / problem_spec.project_slug)
        ).resolve()
        (resolved_workspace / "docs").mkdir(parents=True, exist_ok=True)
        (resolved_workspace / "models").mkdir(parents=True, exist_ok=True)

        modeling_cfg = self.ctx.settings.forge.modeling

        # 1. Deterministic AST + numerical leakage & baseline audit
        audit = audit_modeling_workspace(
            workspace_dir=resolved_workspace,
            problem_spec=problem_spec,
            modeling_result=modeling_result,
            suspicious_r2_threshold=modeling_cfg.suspicious_r2_threshold,
            suspicious_auc_threshold=modeling_cfg.suspicious_auc_threshold,
            min_relative_improvement=modeling_cfg.min_relative_improvement,
        )

        # 2. Pure deterministic decision gate (eliminates LLM verdict loops & saves tokens on retries/pivots)
        det_decision, det_leakage_passed, det_findings, det_retry = (
            determine_deterministic_verdict(
                audit=audit,
                modeling_result=modeling_result,
                modeling_attempt=modeling_attempt,
                max_review_retries=modeling_cfg.max_review_retries,
                already_pivoted=already_pivoted,
            )
        )

        # 3. Call LLM ONLY once on terminal approval to craft rich Spanish MODEL_CARD.md prose
        # (with deterministic narrative fallback if providers fail)
        if det_decision != ReviewerDecision.APPROVE_MODEL:
            narrative = _build_deterministic_review_narrative(
                problem_spec=problem_spec,
                eda_report=eda_report,
                modeling_result=modeling_result,
                audit=audit,
                decision=det_decision,
                retry_instructions=det_retry,
                pivoted=already_pivoted,
            )
            final_decision = det_decision
            leakage_passed = det_leakage_passed
            all_findings = det_findings
            retry_instructions = det_retry
        else:
            code_snippets: dict[str, str] = {}
            for rel in ("src/features/build_features.py", "src/models/train.py"):
                fp = resolved_workspace / rel
                if fp.exists():
                    code_snippets[rel] = fp.read_text(encoding="utf-8")[:8000]

            eda_column_units: dict[str, str] = {}
            eda_sum_fp = resolved_workspace / "data" / "processed" / "eda_summary.json"
            if eda_sum_fp.is_file():
                try:
                    raw_units = json.loads(eda_sum_fp.read_text(encoding="utf-8")).get("column_units")
                    if isinstance(raw_units, dict):
                        eda_column_units = {str(k): str(v) for k, v in raw_units.items() if v}
                except Exception:
                    eda_column_units = {}

            review_payload = {
                "modeling_attempt": modeling_attempt,
                "max_review_retries": modeling_cfg.max_review_retries,
                "already_pivoted": already_pivoted,
                "problem_spec": {
                    "project_slug": problem_spec.project_slug,
                    "title": problem_spec.title,
                    "executive_question": problem_spec.executive_question,
                    "ds_task_family": problem_spec.ds_task_family.value,
                    "primary_ds_metric": problem_spec.primary_ds_metric,
                    "business_or_citizen_metric": problem_spec.business_or_citizen_metric,
                    "recommended_split_strategy": problem_spec.recommended_split_strategy,
                    "baseline_definition": problem_spec.baseline_definition.model_dump(mode="json"),
                    "explicit_non_goals": problem_spec.explicit_non_goals[:3],
                },
                "eda_summary": {
                    "row_count_clean": eda_report.row_count_clean,
                    "column_count": eda_report.column_count,
                    "temporal_coverage": eda_report.temporal_coverage,
                    "column_units": eda_column_units,
                    "preliminary_findings": eda_report.preliminary_findings[:3],
                },
                "modeling_result": modeling_result.model_dump(mode="json"),
                "deterministic_audit": audit.model_dump(mode="json"),
                "code_snippets": code_snippets,
            }

            user_prompt = (
                "La auditoría determinista AST + numérica pasó los chequeos automáticos, pero aún debes "
                "auditar rigurosamente cualquier fuga semántica o estructural de componentes del target "
                "(por ejemplo: subtotales contemporáneos como `n_hombres`/`n_mujeres`, proporciones o tasas "
                "derivadas del target como `proporcion_mujeres`, o identidades contables que reconstruyan el target). "
                "Si detectas leakage de componentes del target, devuelve `decision='RETRY_MODELING'`, enumera "
                "las columnas exactas en `additional_leakage_findings` e indica excluirlas en `retry_instructions`. "
                "Si no existe leakage, devuelve `decision='APPROVE_MODEL'` con `additional_leakage_findings=[]` "
                "y redacta los textos honestos y rigurosos para `docs/MODEL_CARD.md` en español."
                + (
                    " NOTA: `already_pivoted=true` (modo inferencia estadística/descriptiva; bloquea solo si persiste leakage)."
                    if already_pivoted
                    else ""
                )
                + "\n\n"
                f"{json.dumps(review_payload, indent=2, ensure_ascii=False)}"
            )

            try:
                narrative, _ = self.call_structured(
                    tier=CapabilityTier.REASONING,
                    system_prompt=REVIEWER_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    response_model=SkepticalReviewNarrative,
                    temperature=0.1,
                    max_tokens=2048,
                )
                final_decision, leakage_passed, all_findings, retry_instructions = (
                    _enforce_deterministic_policy(
                        llm_review=narrative,
                        audit=audit,
                        modeling_result=modeling_result,
                        modeling_attempt=modeling_attempt,
                        max_review_retries=modeling_cfg.max_review_retries,
                        already_pivoted=already_pivoted,
                    )
                )
            except (ValueError, AllProvidersFailedError) as exc:
                self.logger.warning(
                    "[%s] LLM MODEL_CARD narrative failed (%s); using deterministic Spanish fallback.",
                    self.name,
                    exc,
                )
                narrative = _build_deterministic_review_narrative(
                    problem_spec=problem_spec,
                    eda_report=eda_report,
                    modeling_result=modeling_result,
                    audit=audit,
                    decision=det_decision,
                    retry_instructions=det_retry,
                    pivoted=already_pivoted,
                )
                final_decision = det_decision
                leakage_passed = det_leakage_passed
                all_findings = det_findings
                retry_instructions = det_retry

        # 4. Render and write docs/MODEL_CARD.md
        model_card_rel = "docs/MODEL_CARD.md"
        model_card_path = resolved_workspace / model_card_rel
        model_card_content = _render_model_card_md(
            problem_spec=problem_spec,
            eda_report=eda_report,
            modeling_result=modeling_result,
            audit=audit,
            narrative=narrative,
            final_decision=final_decision,
            leakage_passed=leakage_passed,
            all_findings=all_findings,
            pivoted=already_pivoted,
        )
        model_card_path.write_text(model_card_content, encoding="utf-8")

        card = ValidationCardArtifact(
            project_slug=problem_spec.project_slug,
            decision=final_decision,
            leakage_audit_passed=leakage_passed,
            leakage_findings=all_findings,
            baseline_comparison_summary=narrative.baseline_comparison_summary,
            citizen_impact_translation=narrative.citizen_impact_translation,
            limitations=narrative.limitations,
            model_card_path=model_card_rel,
            retry_instructions=retry_instructions,
        )

        artifact_path = self.save_artifact("05_validation_card.json", card)
        (resolved_workspace / "models" / "05_validation_card.json").write_text(
            card.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return card, artifact_path
