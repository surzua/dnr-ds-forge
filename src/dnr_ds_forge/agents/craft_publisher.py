"""Agent 6: SoftwareCraftAndPublisherAgent — Blueprint packaging, 4 Quality Gates, private GitHub + dual preview deploy."""

from __future__ import annotations

import ast
import csv
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

from jinja2 import Environment, FileSystemLoader
from pydantic import BaseModel, Field, field_validator

from dnr_ds_forge.agents.base import BaseAgent
from dnr_ds_forge.agents.ci_guardian import CIGuardianAgent
from dnr_ds_forge.agents.feature_modeler import is_higher_better_metric
from dnr_ds_forge.agents.ux_reviewer import BrowserUXAuditResult, UXVisualReviewerAgent
from dnr_ds_forge.config import CapabilityTier
from dnr_ds_forge.contracts.column_semantics import (
    is_geo_or_id_code_column,
    is_non_ranking_metric_column,
)
from dnr_ds_forge.contracts.pipeline_contracts import (
    CIGuardianArtifact,
    DataManifestArtifact,
    DeploymentCardArtifact,
    EDAReportArtifact,
    ModelingResultArtifact,
    ProblemSpecArtifact,
    ReviewerDecision,
    UXReviewArtifact,
    UXReviewDecision,
    ValidationCardArtifact,
)
from dnr_ds_forge.publishers.github_manager import GitHubRepoManager
from dnr_ds_forge.publishers.hf_spaces_deployer import HFSpacePublishError, HFSpacesDeployer
from dnr_ds_forge.publishers.vercel_deployer import VercelDeployer
from dnr_ds_forge.sandbox.code_runner import SandboxCodeRunner
from dnr_ds_forge.sandbox.quality_gates import (
    QualityGatesReport,
    _find_ruff_executable,
    run_all_quality_gates,
)

IMPORT_TO_PYPI_SPEC: dict[str, str] = {
    "altair": "altair>=5.4.0",
    "bs4": "beautifulsoup4>=4.12.0",
    "catboost": "catboost>=1.2.5",
    "chardet": "chardet>=5.2.0",
    "dateutil": "python-dateutil>=2.9.0",
    "duckdb": "duckdb>=1.1.0",
    "fastparquet": "fastparquet>=2024.5.0",
    "geopandas": "geopandas>=1.0.0",
    "holidays": "holidays>=0.58",
    "httpx": "httpx>=0.27.0",
    "joblib": "joblib>=1.4.0",
    "lightgbm": "lightgbm>=4.5.0",
    "lxml": "lxml>=5.3.0",
    "matplotlib": "matplotlib>=3.9.0",
    "networkx": "networkx>=3.3",
    "numpy": "numpy>=1.26.0",
    "openpyxl": "openpyxl>=3.1.0",
    "optuna": "optuna>=4.0.0",
    "pandas": "pandas>=2.2.0",
    "plotly": "plotly>=5.24.0",
    "pmdarima": "pmdarima>=2.0.4",
    "polars": "polars>=1.7.0",
    "prophet": "prophet>=1.1.6",
    "pyarrow": "pyarrow>=17.0.0",
    "pycountry": "pycountry>=24.6.1",
    "pydantic": "pydantic>=2.9.0",
    "pytz": "pytz>=2024.1",
    "requests": "requests>=2.32.0",
    "scipy": "scipy>=1.13.0",
    "seaborn": "seaborn>=0.13.0",
    "shap": "shap>=0.46.0",
    "shapely": "shapely>=2.0.6",
    "sklearn": "scikit-learn>=1.5.0",
    "skopt": "scikit-optimize>=0.10.2",
    "statsmodels": "statsmodels>=0.14.0",
    "streamlit": "streamlit>=1.39.0",
    "tabulate": "tabulate>=0.9.0",
    "tqdm": "tqdm>=4.66.0",
    "unidecode": "Unidecode>=1.3.8",
    "xgboost": "xgboost>=2.1.0",
    "xlrd": "xlrd>=2.0.1",
    "yaml": "pyyaml>=6.0.0",
}


def _format_compact_kpi_es(value: float) -> str:
    """Format KPI metric value compactly in es-CL style so it never overflows narrow KPI cards."""
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return "—"
    val = float(value)
    abs_val = abs(val)
    if abs_val >= 1e12:
        return f"{val:.2e}".replace(".", ",")
    if abs_val >= 1e9:
        return f"{val / 1e9:.2f} B".replace(".", ",")
    if abs_val >= 1e6:
        return f"{val / 1e6:.2f} M".replace(".", ",")
    if abs_val >= 1e4:
        return f"{val / 1e3:.1f} K".replace(".", ",")
    if abs_val >= 100.0:
        # Spanish thousands dot, comma decimal: e.g. 1.234,56
        us_fmt = f"{val:,.2f}"
        return us_fmt.replace(",", "_").replace(".", ",").replace("_", ".")
    if abs_val == 0.0 or abs_val >= 1e-4:
        return f"{val:.4f}".replace(".", ",")
    return f"{val:.2e}".replace(".", ",")


def _detect_third_party_dependencies(
    workspace_dir: Path | None,
    *,
    target_platform: Literal["hf_spaces", "vercel"],
) -> list[str]:
    """Scan `src/` and `app/` AST imports so generated `pyproject.toml` never misses LightGBM/SHAP/etc."""
    base_deps: list[str] = [
        "pandas>=2.2.0",
        "numpy>=1.26.0",
        "openpyxl>=3.1.0",
        "httpx>=0.27.0",
        "scikit-learn>=1.5.0",
        "scipy>=1.13.0",
        "statsmodels>=0.14.0",
        "joblib>=1.4.0",
    ]
    if target_platform == "hf_spaces":
        base_deps.append("streamlit>=1.39.0")

    if workspace_dir is None or not workspace_dir.exists():
        return base_deps

    existing_pkg_names = {re.split(r"[<>=!~]", d)[0].strip().lower() for d in base_deps}
    stdlib_names = set(sys.stdlib_module_names) | {"src", "app", "tests", "__future__"}
    detected_imports: set[str] = set()

    for subdir in ("src", "app"):
        folder = workspace_dir / subdir
        if not folder.is_dir():
            continue
        for py_file in sorted(folder.rglob("*.py")):
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0].strip()
                        if top and top not in stdlib_names:
                            detected_imports.add(top)
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0].strip()
                    if top and top not in stdlib_names:
                        detected_imports.add(top)

    for mod in sorted(detected_imports):
        spec = IMPORT_TO_PYPI_SPEC.get(mod) or IMPORT_TO_PYPI_SPEC.get(mod.lower())
        if not spec:
            continue
        pkg_name = re.split(r"[<>=!~]", spec)[0].strip().lower()
        if pkg_name not in existing_pkg_names:
            base_deps.append(spec)
            existing_pkg_names.add(pkg_name)

    return base_deps


def _sanitize_toml_single_line(text: str, *, max_len: int = 180) -> str:
    """Collapse newlines/tabs and escape quotes/backslashes for safe TOML double-quoted strings."""
    one_line = " ".join((text or "").split())
    safe = one_line.replace("\\", "\\\\").replace('"', "'")
    return safe[:max_len].strip()


def _ephemeral_vercel_preview_name(project_slug: str, run_id: str) -> str:
    """Create a non-canonical Vercel preview project name so `<slug>.vercel.app` is reserved for /approve."""
    clean_slug = re.sub(r"[^a-z0-9-]+", "-", project_slug.lower()).strip("-")[:36].rstrip("-")
    short_run = re.sub(r"[^a-z0-9]+", "", run_id.lower())[-6:] or "prv"
    return f"prv-{clean_slug}-{short_run}"


class UXReviewBlockedError(RuntimeError):
    """Raised when Agent 7 still reports critical UX findings after exhausting revisions."""

    def __init__(self, review: UXReviewArtifact) -> None:
        self.review = review
        crit = [f.message for f in review.findings if f.severity == "critical"]
        super().__init__(
            "UX review blocked publishing (REVISE_UX with critical findings): " + "; ".join(crit[:4])
        )


class QualityGateFailureError(RuntimeError):
    """Raised when one or more of the 4 deterministic Quality Gates fail prior to publishing."""

    def __init__(self, report: QualityGatesReport) -> None:
        self.report = report
        super().__init__(
            "Pre-GitHub Quality Gates failed (zero AI slop guardrail — nothing published):\n"
            + report.summary_text()
        )


CRAFT_EDITORIAL_SYSTEM_PROMPT = """\
Eres un Staff Data Scientist & Developer Advocate preparando un proyecto real de portafolio senior para GitHub, LinkedIn, Reddit y X.

TU MISIÓN:
1. Redactar un tagline ejecutivo conciso (`executive_tagline`) y un hallazgo principal (`headline_finding`) en español basados ÚNICAMENTE en los números reales entregados.
2. Proponer entre 5 y 8 topics limpios de GitHub en inglés/minúsculas (`github_topics`, formato slug `[a-z0-9-]`, p. ej. `data-science`, `open-data`, `chile`, `python`, `reproducible-research`).
3. Mapear CADA nombre técnico de columna o variable de `raw_columns_and_features` a una etiqueta legible y concisa en español natural en `column_labels` (ej. `entity` -> `País / Región`, `year` -> `Año`, `ic_elc_outg` -> `Interrupciones eléctricas en empresas (mes)`, `eg_elc_accs_zs_without_number_region` -> `Población sin acceso eléctrico (región)`). Jamás dejes nombres `snake_case` crudos en los valores de `column_labels`.
4. Escribir 3 borradores listos para publicar en `LAUNCH_KIT.md`:
   - `linkedin_draft`: post en español con gancho claro, pregunta ciudadana, hallazgo cuantificado real, honestidad metodológica (baseline vs. modelo y limitaciones) y placeholders literales `{APP_URL}` y `{GITHUB_URL}`.
   - `reddit_draft`: post transparente y no promocional para `r/chile` y `r/datascience` detallando fuentes abiertas, hallazgos y limitaciones, incluyendo `{APP_URL}` y `{GITHUB_URL}`.
   - `x_draft`: hilo breve de 3 tweets numerados (1/3, 2/3, 3/3) con los números reales y `{APP_URL}` / `{GITHUB_URL}`.

REGLAS ABSOLUTAS:
- Jamás inventes cifras, fechas ni porcentajes que no estén en el contexto provisto.
- Verifica siempre las UNIDADES reales de la variable objetivo (`target_column`): usa estrictamente `target_unit` / `column_units` (del diccionario de datos verificado) y `target_stats` (min/mediana/max reales). Por ejemplo, si `target_unit` es `Miles de CLP` (valores ~60-160), escribe **miles de CLP** y JAMÁS "CLP"; si el target es `uf` (valor de la UF), sus valores y `RMSE`/`MAE` están en **pesos chilenos (CLP)**, JAMÁS en "UF".
- Nunca prometas un "verificador personal" ni una "calculadora individual de trámites/elegibilidad" que esta app estática exploratoria no implementa; describe fielmente lo que muestran los datos reales y el análisis estadístico.
- No repitas ni parafrasees casi textualmente `citizen_impact_translation` dentro de `headline_finding`: `headline_finding` debe ser una síntesis ejecutiva breve (1-2 frases con cifras exactas y unidades correctas) que complemente, no duplique, el párrafo de impacto ciudadano.
- Si el proyecto pivotó a inferencia estadística/descriptiva (`descriptive_inference`) o tiene `R² < 0`, sé riguroso y honesto con el límite predictivo en lugar de vender ML mágico.
- PROHIBIDA JERGA INTERNA DE PROCESO O VERSIONES EN EL DASHBOARD PÚBLICO: JAMÁS escribas `v1`, `v2`, `v3`, `Peer Review`, `Iteración`, `Ronda 1/2`, `Agente 5/6/7`, `DS Forge` ni `pipeline` en `executive_tagline`, `headline_finding`, `column_labels` ni en nombres visibles de modelos. Para un lector final esas etiquetas internas no tienen sentido; redacta siempre como una publicación final limpia y directa (el historial de iteraciones pertenece únicamente a `docs/EXPERIMENTS.md` y a los commits de Git).
- Sé conciso y directo para que la salida JSON sea siempre válida y completa.
"""

GATE_HEAL_SYSTEM_PROMPT = """\
Eres un Senior Python & Data Engineering Software Craftsman corrigiendo fallas en los Quality Gates de un repositorio de Data Science antes de subirlo a GitHub.

REGLAS:
- Corrige únicamente los archivos necesarios (`files_to_patch`) para que pasen `ruff check`, `pytest -q` (con tests reales, JAMÁS `assert True`), y el smoke test de UI.
- No borres tests reales ni agregues aserciones triviales (`assert True`).
- No introduzcas secretos ni datos sintéticos.
- Devuelve solo los archivos modificados completos con rutas relativas al workspace.
"""


def _trim_editorial_text(value: Any, *, max_len: int) -> Any:
    """Gracefully clamp verbose LLM editorial strings at word boundaries instead of crashing validation."""
    if not isinstance(value, str):
        return value
    cleaned = " ".join(value.split()).strip()
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or cleaned[: max_len - 1]).rstrip(".") + "."


class EditorialCraftOutput(BaseModel):
    """Structured LLM copywriting for README, GitHub metadata, UI labels, and LAUNCH_KIT.md."""

    executive_tagline: str = Field(min_length=15, max_length=220)
    headline_finding: str = Field(min_length=20, max_length=700)
    github_topics: list[str] = Field(min_length=3, max_length=10)
    column_labels: dict[str, str] = Field(default_factory=dict)
    linkedin_draft: str = Field(min_length=60)
    reddit_draft: str = Field(min_length=60)
    x_draft: str = Field(min_length=40)

    @field_validator("executive_tagline", mode="before")
    @classmethod
    def _clamp_tagline(cls, v: Any) -> Any:
        return _trim_editorial_text(v, max_len=220)

    @field_validator("headline_finding", mode="before")
    @classmethod
    def _clamp_headline(cls, v: Any) -> Any:
        return _trim_editorial_text(v, max_len=700)


MODEL_DISPLAY_NAMES: dict[str, str] = {
    "NullMeanBenchmark": "Baseline: Media Histórica",
    "NaivePersistenceBenchmark": "Baseline: Persistencia (Último Valor)",
    "NaivePersistenceBaseline": "Baseline: Persistencia (Último Valor)",
    "SeasonalNaiveBaseline": "Baseline: Estacional (t-12)",
    "PersistenceBaseline": "Baseline: Persistencia (Último Valor)",
    "DummyRegressor": "Baseline Nulo (Media)",
    "DummyClassifier": "Baseline Nulo (Clase Mayoritaria)",
    "OLS_Statistical_Inference": "Inferencia Estadística (OLS)",
    "Ridge_Econometric_L2": "Regresión Ridge (L2)",
    "HuberRegressor": "Regresión Huber (Robusta)",
    "LinearRegression": "Regresión Lineal",
    "Ridge": "Regresión Ridge",
    "Lasso": "Regresión Lasso",
    "ElasticNet": "Regresión ElasticNet",
    "LogisticRegression": "Regresión Logística",
    "RandomForestRegressor": "Random Forest",
    "RandomForestClassifier": "Random Forest",
    "GradientBoostingRegressor": "Gradient Boosting",
    "GradientBoostingClassifier": "Gradient Boosting",
    "HistGradientBoostingRegressor": "HistGradientBoosting",
    "HistGradientBoostingClassifier": "HistGradientBoosting",
    "ExtraTreesRegressor": "Extra Trees",
    "ExtraTreesClassifier": "Extra Trees",
    "LGBMRegressor": "LightGBM",
    "LGBMClassifier": "LightGBM",
    "XGBRegressor": "XGBoost",
    "XGBClassifier": "XGBoost",
}

NON_CATEGORY_COLUMN_NAMES: frozenset[str] = frozenset(
    {
        "fecha",
        "date",
        "datetime",
        "timestamp",
        "periodo",
        "period",
        "year",
        "anio",
        "ano",
        "año",
        "month",
        "mes",
        "quarter",
        "trimestre",
        "semana",
        "week",
        "dia",
        "day",
        "id",
        "row_id",
        "uuid",
        "url",
        "fuente_url",
        "source_url",
        "sha256",
        "hash",
        "cut",
        "codigo",
        "code",
        "cod",
        "codigo_region",
        "cod_region",
        "cod_reg",
        "cut_region",
        "codigo_provincia",
        "cod_provincia",
        "cod_prov",
        "cut_provincia",
        "codigo_comuna",
        "cod_comuna",
        "cod_com",
        "cut_comuna",
        "codigo_pais",
        "cod_pais",
        "iso_code",
        "iso2",
        "iso3",
        "geoid",
        "fips",
        "ubigeo",
    }
)

PREFERRED_CATEGORY_COLUMN_NAMES: tuple[str, ...] = (
    "entity",
    "country",
    "pais",
    "país",
    "region",
    "región",
    "nombre_region",
    "glosa_region",
    "comuna",
    "nombre_comuna",
    "glosa_comuna",
    "provincia",
    "nombre_provincia",
    "distribuidora",
    "empresa",
    "institucion",
    "sector",
    "categoria",
    "categoría",
    "tipo",
    "grupo",
    "rubro",
)


def _is_non_ranking_metric_column(col: str) -> bool:
    """Return True if a column is a calendar index, geographic/territorial code or entity, ID, or coordinate."""
    return is_non_ranking_metric_column(col)

DATE_LIKE_VALUE_RE = re.compile(
    r"^(?:\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?(?:[T\s]\d{2}:\d{2}.*)?|\d{1,2}[-/]\d{1,2}[-/]\d{4}|\d{4}[-\s]?Q[1-4])$",
    re.IGNORECASE,
)


def _humanize_model_name(raw_name: str) -> str:
    """Convert internal technical model identifiers into clean, human-readable Spanish labels."""
    clean = (raw_name or "").strip()
    if not clean:
        return "Modelo"
    if clean in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[clean]
    spaced = re.sub(r"[_-]+", " ", clean)
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", spaced)
    return " ".join(spaced.split())


def _texts_substantially_duplicate(text_a: str, text_b: str, *, threshold: float = 0.55) -> bool:
    """Return True when two prose paragraphs share too many content tokens (redundant copy-paste)."""
    tokens_a = {t for t in re.findall(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ0-9]{4,}", (text_a or "").lower())}
    tokens_b = {t for t in re.findall(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ0-9]{4,}", (text_b or "").lower())}
    if not tokens_a or not tokens_b:
        return False
    overlap = len(tokens_a & tokens_b) / min(len(tokens_a), len(tokens_b))
    return overlap >= threshold


def _detect_category_column(columns: list[str], all_records: list[dict[str, Any]]) -> str:
    """Pick a true categorical/entity column, never a date/timestamp/ID/URL column."""
    if not columns or not all_records:
        return ""
    sample = all_records[:200]
    candidates: list[str] = []
    for col in columns:
        low = col.strip().lower()
        if (
            low in NON_CATEGORY_COLUMN_NAMES
            or low.endswith(("_date", "_fecha", "_id", "_url"))
            or is_geo_or_id_code_column(col)
        ):
            continue
        vals = [r.get(col) for r in sample if r.get(col) is not None and str(r.get(col)).strip() != ""]
        if not vals or not all(isinstance(v, str) for v in vals):
            continue
        date_hits = sum(1 for v in vals if DATE_LIKE_VALUE_RE.match(v.strip()))
        if date_hits / len(vals) >= 0.6:
            continue
        unique_vals = {v.strip() for v in vals}
        if len(unique_vals) < 2:
            continue
        candidates.append(col)

    if not candidates:
        return ""
    # Prefer semantic entity/geography/category columns first
    by_low = {c.strip().lower(): c for c in candidates}
    for pref in PREFERRED_CATEGORY_COLUMN_NAMES:
        if pref in by_low:
            return by_low[pref]
    return candidates[0]


SPLIT_STRATEGY_LABELS: dict[str, str] = {
    "temporal": "Validación Temporal",
    "grouped": "Validación Agrupada por Entidad",
    "stratified": "Validación Estratificada",
    "descriptive_inference": "Inferencia Estadística / Benchmark Agrupado",
}

COMMON_COLUMN_LABELS: dict[str, str] = {
    "entity": "Entidad / País",
    "country": "País",
    "region": "Región",
    "comuna": "Comuna",
    "code": "Código",
    "year": "Año",
    "anio": "Año",
    "fecha": "Fecha",
    "date": "Fecha",
    "month": "Mes",
    "mes": "Mes",
}


def _humanize_column_fallback(raw_name: str) -> str:
    """Deterministically convert a raw snake_case identifier into a clean readable label."""
    low = raw_name.strip().lower()
    if low in COMMON_COLUMN_LABELS:
        return COMMON_COLUMN_LABELS[low]
    # Strip common World Bank / OWID coded prefixes when building a readable fallback
    tokens = [tok for tok in low.replace("-", "_").split("_") if tok]
    while len(tokens) > 2 and tokens[0] in {"ic", "eg", "sp", "ny", "sh", "se", "zs", "elc"}:
        tokens.pop(0)
    cleaned = " ".join(tokens).strip()
    return cleaned.capitalize() if cleaned else "Variable"


def _build_complete_column_labels(
    *,
    raw_names: list[str],
    llm_labels: dict[str, str],
) -> dict[str, str]:
    """Ensure every raw column/feature has a clean human-readable Spanish label (zero snake_case leaks)."""
    resolved: dict[str, str] = {}
    for name in raw_names:
        candidate = (llm_labels.get(name) or "").strip()
        if candidate and "_" not in candidate:
            resolved[name] = candidate
        else:
            resolved[name] = _humanize_column_fallback(name)
    return resolved


def _collect_raw_column_and_feature_names(
    workspace_dir: Path, modeling_result: ModelingResultArtifact
) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    clean_csv = workspace_dir / "data" / "processed" / "dataset_clean.csv"
    if clean_csv.exists():
        with clean_csv.open("r", encoding="utf-8", errors="replace") as fh:
            reader = csv.reader(fh)
            header = next(reader, [])
            for col in header:
                if col and col not in seen:
                    seen.add(col)
                    names.append(col)
    for item in modeling_result.top_features_or_shap:
        feat = str(item.get("feature") or item.get("name") or "").strip()
        if feat and feat not in seen:
            seen.add(feat)
            names.append(feat)
    return names


class QualityGatePatchResponse(BaseModel):
    """Structured self-heal patch returned by LLM when a Quality Gate fails."""

    files_to_patch: dict[str, str] = Field(default_factory=dict)
    rationale: str = ""


def _sample_records_preserving_all_categories(
    all_records: list[dict[str, Any]],
    *,
    category_column: str,
    max_records: int,
) -> list[dict[str, Any]]:
    """Keep 100% of rows up to `max_records`, or stratified latest-per-category rows preserving all entities."""
    if len(all_records) <= max_records:
        return all_records
    if not category_column:
        return all_records[:max_records]

    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in all_records:
        key = str(row.get(category_column) or "")
        by_cat.setdefault(key, []).append(row)

    # Guarantee at least 1 latest row per unique category, then distribute remaining budget round-robin
    selected: list[dict[str, Any]] = []
    # Reverse each group so latest rows (e.g. most recent years) are prioritized first
    queues = {cat: list(reversed(rows)) for cat, rows in by_cat.items()}
    cats = sorted(queues.keys())
    depth = 0
    while len(selected) < max_records:
        added_any = False
        for cat in cats:
            q = queues[cat]
            if depth < len(q):
                selected.append(q[depth])
                added_any = True
                if len(selected) >= max_records:
                    break
        if not added_any:
            break
        depth += 1
    return selected


def _compute_full_entity_rankings(
    all_records: list[dict[str, Any]],
    *,
    columns: list[str],
    category_column: str,
    top_n: int = 15,
) -> dict[str, list[dict[str, Any]]]:
    """Compute exact per-category average rankings over 100% of rows for every numeric column."""
    if not category_column or not all_records:
        return {}
    rankings: dict[str, list[dict[str, Any]]] = {}
    for col in columns:
        if _is_non_ranking_metric_column(col):
            continue
        buckets: dict[str, list[float]] = {}
        for row in all_records:
            cat = row.get(category_column)
            val = row.get(col)
            if cat and isinstance(val, (int, float)) and math.isfinite(val):
                buckets.setdefault(str(cat), []).append(float(val))
        if len(buckets) < 2:
            continue
        ranked = [
            {
                "name": name,
                "avg": round(sum(vals) / len(vals), 4),
                "count": len(vals),
            }
            for name, vals in buckets.items()
        ]
        ranked.sort(key=lambda item: float(item["avg"]), reverse=True)
        rankings[col] = ranked[:top_n]
    return rankings


def _parse_cell_preserving_codes(raw: str | None) -> Any:
    """Parse numeric cells while preserving leading-zero identifier strings (e.g. Chilean CUT '05101')."""
    if raw is None or raw == "":
        return None
    text = raw.strip()
    if not text:
        return None
    if len(text) > 1 and text[0] == "0" and text[1].isdigit():
        return text
    try:
        num = float(text)
        return round(num, 4) if math.isfinite(num) else text
    except ValueError:
        return text


def _load_predictions_preview(workspace_dir: Path, *, max_rows: int = 1000) -> list[dict[str, Any]]:
    """Export real model predictions from `data/processed/predictions.csv` for UI evaluation charts."""
    pred_csv = workspace_dir / "data" / "processed" / "predictions.csv"
    if not pred_csv.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with pred_csv.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            if idx >= max_rows:
                break
            rows.append({k: _parse_cell_preserving_codes(v) for k, v in row.items() if k})
    return rows


def _render_build_bundle_py() -> str:
    """Return a self-contained, zero-dependency `src/app/build_bundle.py` for end-to-end repo reproducibility."""
    return '''"""Reproducible builder for `app/data/bundle.json` from processed data and model artifacts."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "dataset_clean.csv"
PREDICTIONS_CSV = PROJECT_ROOT / "data" / "processed" / "predictions.csv"
METRICS_JSON = PROJECT_ROOT / "models" / "modeling_metrics.json"
MODELING_RESULT_JSON = PROJECT_ROOT / "models" / "04_modeling_result.json"
MANIFEST_JSON = PROJECT_ROOT / "data" / "02_data_manifest.json"
BUNDLE_META_JSON = PROJECT_ROOT / "app" / "data" / "bundle_meta.json"
BUNDLE_OUT_JSON = PROJECT_ROOT / "app" / "data" / "bundle.json"

_NON_CAT_COLS = frozenset(
    {
        "fecha", "date", "datetime", "timestamp", "periodo", "period",
        "year", "anio", "ano", "año", "month", "mes", "quarter", "trimestre",
        "semana", "week", "dia", "day", "id", "row_id", "uuid",
        "url", "fuente_url", "source_url", "sha256", "hash",
        "cut", "codigo", "code", "cod", "codigo_region", "cod_region",
        "cod_reg", "cut_region", "codigo_provincia", "cod_provincia",
        "cod_prov", "cut_provincia", "codigo_comuna", "cod_comuna",
        "cod_com", "cut_comuna", "codigo_pais", "cod_pais", "iso_code",
        "iso2", "iso3", "geoid", "fips", "ubigeo",
    }
)
_PREF_CAT_COLS = (
    "entity", "country", "pais", "país", "region", "región",
    "nombre_region", "glosa_region", "comuna", "nombre_comuna", "glosa_comuna",
    "provincia", "nombre_provincia", "distribuidora", "empresa", "institucion",
    "sector", "categoria", "categoría", "tipo", "grupo", "rubro",
)
_NON_RANKING_EXACT = frozenset(
    {
        "year", "anio", "ano", "año", "month", "mes", "quarter", "trimestre",
        "day", "dia", "día", "week", "semana", "periodo", "period", "fecha",
        "date", "timestamp", "time_index", "row_order_index", "index", "idx",
        "id", "row_id", "record_id", "uuid", "cut", "codigo", "código", "code",
        "cod", "fips", "geoid", "geo_id", "zip", "zipcode", "zip_code",
        "postal_code", "codigo_postal", "iso", "iso2", "iso3", "iso_code",
        "iso_num", "ubigeo", "ine_code", "codigo_ine", "lat", "latitud",
        "latitude", "lon", "lng", "longitud", "longitude",
        "region", "región", "provincia", "comuna", "distrito", "pais", "país",
        "country", "estado", "state", "municipio", "localidad", "zona",
        "circunscripcion", "circunscripción", "territorio",
    }
)
_NON_RANKING_PREFIXES = (
    "cod_", "codigo_", "código_", "code_", "cut_", "id_",
    "geo_", "ine_", "zip_", "fips_", "iso_",
)
_NON_RANKING_SUFFIXES = (
    "_cod", "_codigo", "_código", "_code", "_cut", "_id",
    "_geo", "_ine", "_fips", "_iso", "_zip", "_postal",
)
_GEO_NUM_RE = re.compile(
    r"^(?:(?:num|nro|numero|número)_(?:region|región|reg|comuna|com|provincia|prov|pais|país|distrito|zona|territorio|circunscripcion)"
    r"|(?:region|región|reg|comuna|com|provincia|prov|pais|país|distrito|zona|territorio|circunscripcion)_(?:num|nro|numero|número))$",
    re.IGNORECASE,
)
_GEO_CODE_TOKS = frozenset({"cod", "codigo", "código", "code", "cut", "fips", "geoid", "ubigeo", "postal", "zip", "iso"})
_GEO_ENT_TOKS = frozenset(
    {
        "region", "región", "reg", "comuna", "com", "provincia", "prov",
        "pais", "país", "country", "distrito", "circunscripcion",
        "territorio", "territorial", "geo", "geografico", "geográfico",
        "ine", "municipio", "county", "state", "estado", "ciudad", "city", "localidad",
    }
)
_DATE_VAL_RE = re.compile(
    r"^(?:\\d{4}[-/]\\d{1,2}(?:[-/]\\d{1,2})?(?:[T\\s]\\d{2}:\\d{2}.*)?|\\d{1,2}[-/]\\d{1,2}[-/]\\d{4}|\\d{4}[-\\s]?Q[1-4])$",
    re.IGNORECASE,
)


def _is_non_ranking_metric(col: str) -> bool:
    low = re.sub(r"[-\\s]+", "_", (col or "").strip().lower()).strip("_")
    if not low or low in _NON_RANKING_EXACT:
        return True
    if low.startswith(_NON_RANKING_PREFIXES) or low.endswith(_NON_RANKING_SUFFIXES):
        return True
    if _GEO_NUM_RE.match(low):
        return True
    tokens = set(low.split("_"))
    return bool((tokens & _GEO_CODE_TOKS) and (tokens & _GEO_ENT_TOKS))


def _detect_category_column(columns: list[str], all_records: list[dict[str, Any]]) -> str:
    sample = all_records[:200]
    candidates: list[str] = []
    for col in columns:
        low = col.strip().lower()
        if (
            low in _NON_CAT_COLS
            or low.endswith(("_date", "_fecha", "_id", "_url", "_cod", "_codigo", "_code", "_cut"))
            or low.startswith(("cod_", "codigo_", "código_", "code_", "cut_", "id_"))
        ):
            continue
        vals = [r.get(col) for r in sample if r.get(col) is not None and str(r.get(col)).strip() != ""]
        if not vals or not all(isinstance(v, str) for v in vals):
            continue
        if sum(1 for v in vals if _DATE_VAL_RE.match(v.strip())) / len(vals) >= 0.6:
            continue
        if len({v.strip() for v in vals}) < 2:
            continue
        candidates.append(col)
    if not candidates:
        return ""
    by_low = {c.strip().lower(): c for c in candidates}
    for pref in _PREF_CAT_COLS:
        if pref in by_low:
            return by_low[pref]
    return candidates[0]


def _parse_cell(raw: str | None) -> Any:
    if raw is None or raw == "":
        return None
    text = raw.strip()
    if not text:
        return None
    if len(text) > 1 and text[0] == "0" and text[1].isdigit():
        return text
    try:
        num = float(text)
        return round(num, 4) if math.isfinite(num) else text
    except ValueError:
        return text


def _sample_preserving_categories(
    all_records: list[dict[str, Any]],
    *,
    category_column: str,
    max_records: int = 10_000,
) -> list[dict[str, Any]]:
    if len(all_records) <= max_records or not category_column:
        return all_records[:max_records]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in all_records:
        key = str(row.get(category_column) or "")
        by_cat.setdefault(key, []).append(row)
    queues = {cat: list(reversed(rows)) for cat, rows in by_cat.items()}
    cats = sorted(queues.keys())
    selected: list[dict[str, Any]] = []
    depth = 0
    while len(selected) < max_records:
        added_any = False
        for cat in cats:
            q = queues[cat]
            if depth < len(q):
                selected.append(q[depth])
                added_any = True
                if len(selected) >= max_records:
                    break
        if not added_any:
            break
        depth += 1
    return selected


def _compute_rankings(
    all_records: list[dict[str, Any]],
    *,
    columns: list[str],
    category_column: str,
    top_n: int = 15,
) -> dict[str, list[dict[str, Any]]]:
    if not category_column or not all_records:
        return {}
    rankings: dict[str, list[dict[str, Any]]] = {}
    for col in columns:
        if _is_non_ranking_metric(col):
            continue
        buckets: dict[str, list[float]] = {}
        for row in all_records:
            cat = row.get(category_column)
            val = row.get(col)
            if cat and isinstance(val, (int, float)) and math.isfinite(val):
                buckets.setdefault(str(cat), []).append(float(val))
        if len(buckets) < 2:
            continue
        ranked = [
            {"name": name, "avg": round(sum(vals) / len(vals), 4), "count": len(vals)}
            for name, vals in buckets.items()
        ]
        ranked.sort(key=lambda item: float(item["avg"]), reverse=True)
        rankings[col] = ranked[:top_n]
    return rankings


def build_bundle(
    root: Path = PROJECT_ROOT,
    *,
    max_records: int = 10_000,
    max_predictions: int = 1000,
) -> dict[str, Any]:
    """Deterministically rebuild `app/data/bundle.json` from repo CSV/JSON artifacts."""
    clean_csv = root / "data" / "processed" / "dataset_clean.csv"
    pred_csv = root / "data" / "processed" / "predictions.csv"
    meta_path = root / "app" / "data" / "bundle_meta.json"
    metrics_path = root / "models" / "modeling_metrics.json"
    modeling_path = root / "models" / "04_modeling_result.json"
    manifest_path = root / "data" / "02_data_manifest.json"
    out_path = root / "app" / "data" / "bundle.json"

    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    )
    metrics: dict[str, Any] = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.is_file()
        else (
            json.loads(modeling_path.read_text(encoding="utf-8"))
            if modeling_path.is_file()
            else {}
        )
    )
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )

    all_records: list[dict[str, Any]] = []
    columns: list[str] = []
    category_column = ""
    if clean_csv.is_file():
        with clean_csv.open("r", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            columns = list(reader.fieldnames or [])
            for row in reader:
                all_records.append({k: _parse_cell(v) for k, v in row.items() if k})
        category_column = _detect_category_column(columns, all_records)

    predictions: list[dict[str, Any]] = []
    if pred_csv.is_file():
        with pred_csv.open("r", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                if idx >= max_predictions:
                    break
                predictions.append({k: _parse_cell(v) for k, v in row.items() if k})

    unique_categories = (
        sorted({str(r[category_column]) for r in all_records if r.get(category_column)})
        if category_column
        else []
    )
    rankings = _compute_rankings(all_records, columns=columns, category_column=category_column)
    records = _sample_preserving_categories(
        all_records, category_column=category_column, max_records=max_records
    )

    sources = [
        {
            "source_name": vf.get("source_name", ""),
            "source_url": vf.get("source_url", ""),
            "row_count": vf.get("row_count", 0),
            "license": vf.get("license", "Open Data"),
            "sha256": vf.get("sha256", ""),
        }
        for vf in manifest.get("verified_files", [])
    ] or meta.get("sources", [])

    metadata = dict(meta.get("metadata") or {})
    metadata.update(
        {
            "row_count_clean": len(all_records) or metadata.get("row_count_clean", 0),
            "total_records_exported": len(records),
            "unique_category_count": len(unique_categories),
            "column_count": len(columns) or metadata.get("column_count", 0),
            "predictions_exported": len(predictions),
        }
    )

    meta_display_by_name = {
        str(c.get("model_name") or ""): str(c.get("model_display_name") or "")
        for c in (meta.get("comparisons") or [])
        if isinstance(c, dict) and c.get("model_name") and c.get("model_display_name")
    }
    raw_comparisons = metrics.get("comparisons") or meta.get("comparisons", [])
    comparisons_out: list[dict[str, Any]] = []
    for row in raw_comparisons:
        if not isinstance(row, dict):
            continue
        item = dict(row)
        if not item.get("model_display_name"):
            m_name = str(item.get("model_name") or "")
            item["model_display_name"] = meta_display_by_name.get(m_name) or re.sub(
                r"[_-]+", " ", m_name
            ).strip()
        comparisons_out.append(item)

    bundle = {
        "metadata": metadata,
        "comparisons": comparisons_out,
        "top_features": (metrics.get("top_features_or_shap") or meta.get("top_features", []))[:12],
        "limitations": meta.get("limitations", []),
        "sources": sources,
        "columns": columns,
        "column_labels": meta.get("column_labels", {}),
        "category_column": category_column,
        "categories": unique_categories,
        "precomputed_rankings": rankings,
        "predictions": predictions,
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(bundle, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return bundle


if __name__ == "__main__":
    result = build_bundle()
    print(
        f"Built app/data/bundle.json ({result['metadata']['total_records_exported']} records, "
        f"{result['metadata']['predictions_exported']} predictions)"
    )
'''


def _build_precomputed_vercel_bundle(
    *,
    workspace_dir: Path,
    problem_spec: ProblemSpecArtifact,
    data_manifest: DataManifestArtifact,
    eda_report: EDAReportArtifact,
    modeling_result: ModelingResultArtifact,
    validation_card: ValidationCardArtifact,
    column_labels: dict[str, str] | None = None,
    max_records: int = 10_000,
) -> dict[str, Any]:
    """Export real processed data + verified model metrics with 100% category coverage for Vercel."""
    clean_csv = workspace_dir / "data" / "processed" / "dataset_clean.csv"
    all_records: list[dict[str, Any]] = []
    columns: list[str] = []
    category_column = ""

    if clean_csv.exists():
        with clean_csv.open("r", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            columns = list(reader.fieldnames or [])
            for row in reader:
                cleaned_row = {k: _parse_cell_preserving_codes(v) for k, v in row.items() if k}
                all_records.append(cleaned_row)

        # Pick a true categorical/entity column (never date/timestamp/ID columns)
        category_column = _detect_category_column(columns, all_records)

    predictions = _load_predictions_preview(workspace_dir)
    unique_categories = (
        sorted({str(r[category_column]) for r in all_records if r.get(category_column)})
        if category_column
        else []
    )
    precomputed_rankings = _compute_full_entity_rankings(
        all_records,
        columns=columns,
        category_column=category_column,
        top_n=15,
    )
    records = _sample_records_preserving_all_categories(
        all_records,
        category_column=category_column,
        max_records=max_records,
    )

    metrics_path = workspace_dir / "models" / "modeling_metrics.json"
    target_column = ""
    if metrics_path.is_file():
        try:
            metrics_obj = json.loads(metrics_path.read_text(encoding="utf-8"))
            target_column = str(metrics_obj.get("target_column") or "")
        except Exception:
            target_column = ""

    resolved_labels = _build_complete_column_labels(
        raw_names=list(
            dict.fromkeys(
                [
                    *columns,
                    *(
                        str(item.get("feature") or item.get("name") or "")
                        for item in modeling_result.top_features_or_shap
                    ),
                    *([target_column] if target_column else []),
                ]
            )
        ),
        llm_labels=column_labels or {},
    )
    target_label = resolved_labels.get(target_column, "") if target_column else ""

    best_comp = next(
        (c for c in modeling_result.comparisons if c.model_name == modeling_result.best_model_name),
        None,
    )
    best_r2_raw = (best_comp.secondary_metrics or {}).get("R2") if best_comp else None
    best_r2 = (
        round(float(best_r2_raw), 4)
        if isinstance(best_r2_raw, (int, float)) and math.isfinite(float(best_r2_raw))
        else None
    )
    raw_total_rows = sum(int(vf.row_count or 0) for vf in data_manifest.verified_files)

    comparisons_payload = []
    for row in modeling_result.comparisons:
        dumped = row.model_dump(mode="json")
        dumped["model_display_name"] = _humanize_model_name(row.model_name)
        comparisons_payload.append(dumped)

    return {
        "metadata": {
            "project_slug": problem_spec.project_slug,
            "title": problem_spec.title,
            "executive_question": problem_spec.executive_question,
            "ds_task_family": problem_spec.ds_task_family.value,
            "split_strategy": modeling_result.split_strategy,
            "target_column": target_column,
            "target_label": target_label,
            "best_model_display_name": _humanize_model_name(modeling_result.best_model_name),
            "best_model_r2": best_r2,
            "row_count_clean": eda_report.row_count_clean,
            "raw_total_rows": raw_total_rows,
            "effective_target_rows": eda_report.effective_target_rows or eda_report.row_count_clean,
            "total_records_exported": len(records),
            "unique_category_count": len(unique_categories),
            "column_count": eda_report.column_count,
            "temporal_coverage": eda_report.temporal_coverage,
            "predictions_exported": len(predictions),
        },
        "comparisons": comparisons_payload,
        "top_features": modeling_result.top_features_or_shap[:12],
        "limitations": validation_card.limitations,
        "sources": [
            {
                "source_name": vf.source_name,
                "source_url": vf.source_url,
                "row_count": vf.row_count,
                "license": vf.license,
                "sha256": vf.sha256,
            }
            for vf in data_manifest.verified_files
        ],
        "columns": columns,
        "column_labels": resolved_labels,
        "category_column": category_column,
        "categories": unique_categories,
        "precomputed_rankings": precomputed_rankings,
        "predictions": predictions,
        "records": records,
    }


def _generate_streamlit_app_tests(project_slug: str) -> str:
    """Generate non-trivial unit tests for the Streamlit portfolio app logic."""
    return f'''"""Non-trivial tests for Streamlit portfolio app logic ({project_slug})."""

from __future__ import annotations

from pathlib import Path

from app.main import (
    build_group_summary,
    compute_kpi_summary,
    detect_column_roles,
    filter_records,
    load_project_bundle,
)

ROOT = Path(__file__).resolve().parents[1]


def test_app_loads_verified_project_bundle() -> None:
    bundle = load_project_bundle(ROOT)
    assert len(bundle["records"]) > 0
    assert len(bundle["columns"]) >= 2
    assert isinstance(bundle["modeling"], dict)
    assert "comparisons" in bundle["modeling"]


def test_app_detects_column_roles_and_filters_dataset() -> None:
    bundle = load_project_bundle(ROOT)
    columns = bundle["columns"]
    records = bundle["records"]
    roles = detect_column_roles(columns, records)
    assert len(roles["numeric"]) + len(roles["categorical"]) == len(columns)

    if roles["categorical"]:
        cat_col = roles["categorical"][0]
        first_val = next(str(r[cat_col]) for r in records if r.get(cat_col) is not None)
        sliced = filter_records(records, category_col=cat_col, selected_categories=[first_val])
        assert len(sliced) > 0
        assert all(str(r.get(cat_col)) == first_val for r in sliced)


def test_app_kpi_summary_and_group_ranking() -> None:
    bundle = load_project_bundle(ROOT)
    columns = bundle["columns"]
    records = bundle["records"]
    kpis = compute_kpi_summary(bundle, records)
    assert kpis["rows_filtered"] == len(records)
    assert kpis["rows_total"] == len(records)
    assert kpis["verified_sources"] >= 1

    roles = detect_column_roles(columns, records)
    if roles["categorical"] and roles["numeric"]:
        ranked = build_group_summary(records, roles["categorical"][0], roles["numeric"][0], top_n=5)
        assert 1 <= len(ranked) <= 5
        assert "mean" in ranked[0]
'''


def _generate_vercel_app_tests(project_slug: str) -> str:
    """Generate non-trivial unit tests for the Vercel static web bundle including 100% category coverage."""
    return f'''"""Non-trivial tests for Vercel static web bundle ({project_slug})."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"


def test_vercel_required_static_files_exist() -> None:
    for rel in ("index.html", "app.js", "vercel.json", "data/bundle.json"):
        target = APP_DIR / rel
        assert target.is_file(), f"Missing static asset: {{rel}}"
        assert target.stat().st_size > 20


def test_vercel_config_is_valid_json() -> None:
    cfg = json.loads((APP_DIR / "vercel.json").read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)
    assert cfg.get("cleanUrls") is True


def test_vercel_precomputed_bundle_schema_and_provenance() -> None:
    bundle = json.loads((APP_DIR / "data" / "bundle.json").read_text(encoding="utf-8"))
    assert bundle["metadata"]["project_slug"] == {project_slug!r}
    assert len(bundle["comparisons"]) >= 1
    assert len(bundle["sources"]) >= 1
    assert all(len(src["sha256"]) == 64 for src in bundle["sources"])
    assert len(bundle["records"]) >= 1


def test_vercel_bundle_preserves_full_category_coverage() -> None:
    bundle = json.loads((APP_DIR / "data" / "bundle.json").read_text(encoding="utf-8"))
    cat_col = bundle.get("category_column")
    clean_csv = ROOT / "data" / "processed" / "dataset_clean.csv"
    if not cat_col or not clean_csv.is_file():
        assert len(bundle["records"]) >= 1
        return
    with clean_csv.open("r", encoding="utf-8", errors="replace") as fh:
        expected_cats = {{row[cat_col] for row in csv.DictReader(fh) if row.get(cat_col)}}
    exported_cats = {{str(r[cat_col]) for r in bundle["records"] if r.get(cat_col)}}
    assert exported_cats == expected_cats, (
        f"Category truncation detected: exported {{len(exported_cats)}} of {{len(expected_cats)}} entities."
    )
'''


def _replace_link_placeholders(text: str, *, github_url: str | None, app_url: str | None) -> str:
    gh = github_url or "[URL del repositorio al publicar]"
    app = app_url or "[URL de la app al publicar]"
    return text.replace("{GITHUB_URL}", gh).replace("{APP_URL}", app)


def _apply_safe_ruff_auto_fixes(
    workspace_dir: Path,
    runner: SandboxCodeRunner,
    ruff_bin: str,
) -> None:
    """Apply safe mechanical ruff fixes plus `# noqa: E402` for sys.path-guarded imports."""
    fix_targets = [
        d
        for d in ("src", "app", "tests")
        if (workspace_dir / d).exists() and any((workspace_dir / d).rglob("*.py"))
    ]
    if not fix_targets:
        return
    runner.run_command([ruff_bin, "check", "--fix", *fix_targets], timeout_seconds=60)

    e402_res = runner.run_command(
        [ruff_bin, "check", "--select", "E402", "--output-format", "json", *fix_targets],
        timeout_seconds=60,
    )
    if e402_res.succeeded or not e402_res.stdout.strip():
        return
    try:
        diagnostics = json.loads(e402_res.stdout)
    except json.JSONDecodeError:
        return
    if not isinstance(diagnostics, list):
        return

    lines_by_file: dict[Path, set[int]] = {}
    ws_resolved = workspace_dir.resolve()
    for item in diagnostics:
        if not isinstance(item, dict) or item.get("code") != "E402":
            continue
        filename = item.get("filename")
        loc = item.get("location") or {}
        row = loc.get("row")
        if not filename or not isinstance(row, int) or row < 1:
            continue
        file_path = Path(filename)
        if not file_path.is_absolute():
            file_path = (ws_resolved / file_path).resolve()
        else:
            file_path = file_path.resolve()
        try:
            file_path.relative_to(ws_resolved)
        except ValueError:
            continue
        if file_path.is_file():
            lines_by_file.setdefault(file_path, set()).add(row)

    for file_path, rows in lines_by_file.items():
        text = file_path.read_text(encoding="utf-8")
        lines = text.splitlines(keepends=True)
        changed = False
        for row_num in sorted(rows):
            idx = row_num - 1
            if 0 <= idx < len(lines) and "noqa" not in lines[idx].lower():
                raw_line = lines[idx]
                newline = "\n" if raw_line.endswith("\n") else ""
                stripped = raw_line.rstrip("\r\n")
                lines[idx] = f"{stripped}  # noqa: E402{newline}"
                changed = True
        if changed:
            file_path.write_text("".join(lines), encoding="utf-8")


class SoftwareCraftAndPublisherAgent(BaseAgent):
    """Agent 6: Packages the validated project, enforces 4 Quality Gates, and deploys private previews."""

    name = "SoftwareCraftAndPublisherAgent"
    phase_name = "packaging"

    def run(
        self,
        *,
        problem_spec: ProblemSpecArtifact,
        data_manifest: DataManifestArtifact,
        eda_report: EDAReportArtifact,
        modeling_result: ModelingResultArtifact,
        validation_card: ValidationCardArtifact,
        workspace_dir: Path,
        platform_override: Literal["hf_spaces", "vercel"] | None = None,
        dry_run: bool = False,
        install_deps: bool = True,
        code_runner: SandboxCodeRunner | None = None,
        github_manager: GitHubRepoManager | None = None,
        hf_deployer: HFSpacesDeployer | None = None,
        vercel_deployer: VercelDeployer | None = None,
        revision_instruction: str | None = None,
        commit_message: str | None = None,
        run_ux_review: bool = True,
        ux_browser_audit_override: BrowserUXAuditResult | None = None,
        max_ux_revisions: int = 2,
        run_ci_guardian: bool = True,
        max_ci_fix_attempts: int = 2,
    ) -> tuple[DeploymentCardArtifact, Path]:
        if (
            validation_card.decision != ReviewerDecision.APPROVE_MODEL
            or not validation_card.leakage_audit_passed
        ):
            raise ValueError(
                "Refusing to package unapproved or leaky model: "
                f"decision={validation_card.decision.value}, "
                f"leakage_audit_passed={validation_card.leakage_audit_passed}."
            )

        ws = workspace_dir.resolve()
        ws.mkdir(parents=True, exist_ok=True)
        target_platform: Literal["hf_spaces", "vercel"] = (
            platform_override or problem_spec.preferred_deployment_platform
        )

        # 1. Generate editorial README tagline, headline finding, UI labels, GitHub topics, and LAUNCH_KIT drafts
        raw_columns = _collect_raw_column_and_feature_names(ws, modeling_result)
        editorial = self._generate_editorial_craft(
            problem_spec=problem_spec,
            data_manifest=data_manifest,
            eda_report=eda_report,
            modeling_result=modeling_result,
            validation_card=validation_card,
            target_platform=target_platform,
            raw_columns_and_features=raw_columns,
            revision_instruction=revision_instruction,
            workspace_dir=ws,
        )
        editorial.column_labels = _build_complete_column_labels(
            raw_names=raw_columns,
            llm_labels=editorial.column_labels,
        )

        # 2. Render full portfolio repository blueprint + app + app tests
        prospective_github_url = (
            f"https://github.com/{self.ctx.settings.github_owner}/{problem_spec.project_slug}"
            if not dry_run and self.ctx.settings.github_owner
            else None
        )
        self._render_repository_blueprint(
            workspace_dir=ws,
            problem_spec=problem_spec,
            data_manifest=data_manifest,
            eda_report=eda_report,
            modeling_result=modeling_result,
            validation_card=validation_card,
            editorial=editorial,
            target_platform=target_platform,
            github_url=prospective_github_url,
            app_url=None,
        )

        # 3. Provision app runtime deps in isolated workspace .venv if needed
        runner = code_runner or SandboxCodeRunner(
            ws,
            default_timeout_seconds=self.ctx.settings.forge.sandbox.command_timeout_seconds,
        )
        if install_deps:
            runner.venv_manager.ensure_app_packages(target_platform=target_platform)

        # 4. Run 4 deterministic Quality Gates with bounded self-heal
        report = self._enforce_quality_gates_with_self_heal(
            workspace_dir=ws,
            target_platform=target_platform,
            runner=runner,
        )
        if not report.all_passed:
            raise QualityGateFailureError(report)

        # 4b. Agent 7: Visual & UX Audit (headless Chrome Desktop + Mobile + multimodal review)
        ux_review: UXReviewArtifact | None = None
        if run_ux_review:
            ux_review, report = self._run_ux_review_loop(
                workspace_dir=ws,
                problem_spec=problem_spec,
                target_platform=target_platform,
                runner=runner,
                quality_report=report,
                max_ux_revisions=max_ux_revisions,
                browser_audit_override=ux_browser_audit_override,
            )

        # 5. Private-first publishing (GitHub private repo + HF Spaces / ephemeral noindex Vercel preview)
        private_github_url: str | None = None
        preview_app_url: str | None = None
        preview_vercel_project: str | None = None
        ci_report: CIGuardianArtifact | None = None

        if not dry_run:
            gh_mgr = github_manager or self._build_github_manager()
            unique_slug = gh_mgr.resolve_unique_slug(
                problem_spec.project_slug,
                owned_slug=self.ctx.checkpoint.owned_github_slug,
                run_id=self.ctx.run_id,
            )
            if unique_slug != problem_spec.project_slug:
                problem_spec = problem_spec.model_copy(update={"project_slug": unique_slug})
                self.ctx.checkpoint.project_slug = unique_slug
                updated_github_url = (
                    f"https://github.com/{self.ctx.settings.github_owner}/{unique_slug}"
                    if self.ctx.settings.github_owner
                    else None
                )
                self._render_repository_blueprint(
                    workspace_dir=ws,
                    problem_spec=problem_spec,
                    data_manifest=data_manifest,
                    eda_report=eda_report,
                    modeling_result=modeling_result,
                    validation_card=validation_card,
                    editorial=editorial,
                    target_platform=target_platform,
                    github_url=updated_github_url,
                    app_url=None,
                )

            repo_info = gh_mgr.create_or_get_repo(
                problem_spec.project_slug,
                description=editorial.executive_tagline,
                private=True,
                topics=editorial.github_topics,
            )
            self.ctx.checkpoint.owned_github_slug = problem_spec.project_slug
            private_github_url = repo_info.html_url

            if target_platform == "hf_spaces":
                hf = hf_deployer or self._build_hf_deployer()
                try:
                    space_info = hf.deploy_workspace(
                        ws,
                        slug=problem_spec.project_slug,
                        title=problem_spec.title,
                        private=True,
                    )
                    preview_app_url = space_info.space_url
                except HFSpacePublishError as exc:
                    can_fallback_vercel = exc.status_code == 402 and (
                        vercel_deployer is not None or bool(self.ctx.settings.vercel_token)
                    )
                    if not can_fallback_vercel:
                        raise
                    self.logger.warning(
                        "Hugging Face Docker Space requires PRO (HTTP 402); automatically "
                        "falling back to Vercel static precomputed deployment ($0)."
                    )
                    target_platform = "vercel"
                    self._render_repository_blueprint(
                        workspace_dir=ws,
                        problem_spec=problem_spec,
                        data_manifest=data_manifest,
                        eda_report=eda_report,
                        modeling_result=modeling_result,
                        validation_card=validation_card,
                        editorial=editorial,
                        target_platform="vercel",
                        github_url=private_github_url,
                        app_url=None,
                    )
                    report = self._enforce_quality_gates_with_self_heal(
                        workspace_dir=ws,
                        target_platform="vercel",
                        runner=runner,
                    )
                    if not report.all_passed:
                        raise QualityGateFailureError(report) from exc
                    # Mandatory Agent 7 UX audit on the newly rendered Vercel fallback app
                    if run_ux_review:
                        ux_review, report = self._run_ux_review_loop(
                            workspace_dir=ws,
                            problem_spec=problem_spec,
                            target_platform="vercel",
                            runner=runner,
                            quality_report=report,
                            max_ux_revisions=max_ux_revisions,
                            browser_audit_override=ux_browser_audit_override,
                        )
                    vc = vercel_deployer or self._build_vercel_deployer()
                    preview_vercel_project = _ephemeral_vercel_preview_name(
                        problem_spec.project_slug, self.ctx.run_id
                    )
                    deploy_info = vc.deploy_directory(
                        ws / "app",
                        project_name=preview_vercel_project,
                        target="preview",
                    )
                    preview_app_url = deploy_info.url
            else:
                vc = vercel_deployer or self._build_vercel_deployer()
                preview_vercel_project = _ephemeral_vercel_preview_name(
                    problem_spec.project_slug, self.ctx.run_id
                )
                deploy_info = vc.deploy_directory(
                    ws / "app",
                    project_name=preview_vercel_project,
                    target="preview",
                )
                preview_app_url = deploy_info.url

            # Re-render README.md and docs/LAUNCH_KIT.md with concrete preview/private links
            self._render_docs_with_links(
                workspace_dir=ws,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
                eda_report=eda_report,
                modeling_result=modeling_result,
                validation_card=validation_card,
                editorial=editorial,
                target_platform=target_platform,
                github_url=private_github_url,
                app_url=preview_app_url,
            )

            # Final push to private GitHub repo + attach preview homepage
            resolved_commit_msg = (
                commit_message.strip()
                if commit_message and commit_message.strip()
                else (
                    f"chore: apply review revision ({revision_instruction[:60]})"
                    if revision_instruction
                    else f"feat: reproducible DS portfolio release for {problem_spec.project_slug}"
                )
            )
            commit_sha = gh_mgr.push_workspace(
                ws,
                repo_info=repo_info,
                commit_message=resolved_commit_msg,
            )
            if preview_app_url:
                gh_mgr.update_repo_metadata(
                    problem_spec.project_slug,
                    homepage=preview_app_url,
                )

            # 5b. Agent 8: Monitor remote GitHub Actions CI and auto-fix if red
            if run_ci_guardian:
                ci_agent = CIGuardianAgent(self.ctx)
                ci_report, _ = ci_agent.run(
                    workspace_dir=ws,
                    repo_info=repo_info,
                    commit_sha=commit_sha,
                    target_platform=target_platform,
                    github_manager=gh_mgr,
                    code_runner=runner,
                    max_fix_attempts=max_ci_fix_attempts,
                    require_green=True,
                )
                # Re-sync preview deploy if Agent 8 patched the workspace so preview never drifts behind GitHub
                if ci_report.fixes_applied:
                    if target_platform == "hf_spaces":
                        hf_resync = hf_deployer or self._build_hf_deployer()
                        space_info = hf_resync.deploy_workspace(
                            ws,
                            slug=problem_spec.project_slug,
                            title=problem_spec.title,
                            private=True,
                            commit_message="Sync HF Space preview after Agent 8 CI fix",
                        )
                        preview_app_url = space_info.space_url
                    else:
                        vc_resync = vercel_deployer or self._build_vercel_deployer()
                        prv_name = preview_vercel_project or _ephemeral_vercel_preview_name(
                            problem_spec.project_slug, self.ctx.run_id
                        )
                        deploy_info = vc_resync.deploy_directory(
                            ws / "app",
                            project_name=prv_name,
                            target="preview",
                        )
                        preview_app_url = deploy_info.url

        linkedin_final = _replace_link_placeholders(
            editorial.linkedin_draft,
            github_url=private_github_url,
            app_url=preview_app_url,
        )
        reddit_final = _replace_link_placeholders(
            editorial.reddit_draft,
            github_url=private_github_url,
            app_url=preview_app_url,
        )
        x_final = _replace_link_placeholders(
            editorial.x_draft,
            github_url=private_github_url,
            app_url=preview_app_url,
        )

        card = DeploymentCardArtifact(
            project_slug=problem_spec.project_slug,
            dnr_id=problem_spec.dnr_id,
            target_platform=target_platform,
            private_github_url=private_github_url,
            preview_app_url=preview_app_url,
            preview_vercel_project=preview_vercel_project,
            quality_gates=report.gates,
            ux_review_passed=(
                ux_review.decision == UXReviewDecision.APPROVE_UX if ux_review else None
            ),
            ux_score=ux_review.ux_score if ux_review else None,
            ux_screenshot_paths=ux_review.screenshot_paths if ux_review else [],
            ci_passed=ci_report.ci_passed if ci_report else None,
            ci_conclusion=ci_report.conclusion if ci_report else None,
            ci_run_url=ci_report.workflow_run_url if ci_report else None,
            ci_fix_attempts=len(ci_report.fixes_applied) if ci_report else 0,
            launch_kit_path="docs/LAUNCH_KIT.md",
            linkedin_draft=linkedin_final,
            reddit_draft=reddit_final,
            x_draft=x_final,
        )
        artifact_path = self.save_artifact("06_deployment_card.json", card)
        return card, artifact_path

    def _run_ux_review_loop(
        self,
        *,
        workspace_dir: Path,
        problem_spec: ProblemSpecArtifact,
        target_platform: Literal["hf_spaces", "vercel"],
        runner: SandboxCodeRunner,
        quality_report: QualityGatesReport,
        max_ux_revisions: int = 2,
        browser_audit_override: BrowserUXAuditResult | None = None,
    ) -> tuple[UXReviewArtifact, QualityGatesReport]:
        """Run Agent 7 (UXVisualReviewerAgent) and iteratively patch UI until APPROVE_UX."""
        reviewer = UXVisualReviewerAgent(self.ctx)
        current_report = quality_report
        last_review: UXReviewArtifact | None = None

        for attempt in range(1, max(1, max_ux_revisions) + 2):
            override = browser_audit_override if attempt == 1 else None
            review, _ = reviewer.run(
                problem_spec=problem_spec,
                target_platform=target_platform,
                workspace_dir=workspace_dir,
                code_runner=runner,
                browser_audit_override=override,
            )
            last_review = review
            self.logger.info(
                "UX Visual Review (attempt %d): decision=%s score=%.2f deterministic_ok=%s",
                attempt,
                review.decision.value,
                review.ux_score,
                review.deterministic_ux_passed,
            )
            if review.decision == UXReviewDecision.APPROVE_UX:
                return review, current_report
            if attempt > max_ux_revisions:
                break

            # Ask coding LLM to fix the visual/UX issues identified by Agent 7
            ui_files = self._collect_ui_files_for_ux_patch(workspace_dir, target_platform)
            patch_prompt = (
                f"Revisión UX fallida (intento {attempt}/{max_ux_revisions}, score={review.ux_score}/10).\n"
                f"Instrucciones de corrección de Agent 7:\n{review.fix_instructions}\n\n"
                f"Hallazgos detectados:\n{json.dumps([f.model_dump(mode='json') for f in review.findings], ensure_ascii=False, indent=2)}\n\n"
                f"Archivos UI actuales:\n{json.dumps(ui_files, ensure_ascii=False, indent=2)}\n\n"
                "Devuelve `files_to_patch` con el contenido completo corregido para eliminar todos los "
                "solapamientos, errores de consola, overflow horizontal y nombres técnicos `snake_case`."
            )
            patch, _ = self.call_structured(
                tier=CapabilityTier.CODING,
                system_prompt=GATE_HEAL_SYSTEM_PROMPT,
                user_prompt=patch_prompt,
                response_model=QualityGatePatchResponse,
                temperature=0.1,
                max_tokens=12288,
            )
            if not patch.files_to_patch:
                break
            runner.write_files(patch.files_to_patch)
            current_report = self._enforce_quality_gates_with_self_heal(
                workspace_dir=workspace_dir,
                target_platform=target_platform,
                runner=runner,
            )
            if not current_report.all_passed:
                raise QualityGateFailureError(current_report)

        assert last_review is not None
        if last_review.decision == UXReviewDecision.REVISE_UX and any(
            f.severity == "critical" for f in last_review.findings
        ):
            raise UXReviewBlockedError(last_review)
        return last_review, current_report

    @staticmethod
    def _collect_ui_files_for_ux_patch(
        workspace_dir: Path, target_platform: Literal["hf_spaces", "vercel"]
    ) -> dict[str, str]:
        paths = (
            ["app/index.html", "app/app.js"]
            if target_platform == "vercel"
            else ["app/main.py"]
        )
        snapshot: dict[str, str] = {}
        for rel in paths:
            p = workspace_dir / rel
            if p.is_file() and p.stat().st_size <= 40_000:
                snapshot[rel] = p.read_text(encoding="utf-8", errors="replace")
        return snapshot

    def _generate_editorial_craft(
        self,
        *,
        problem_spec: ProblemSpecArtifact,
        data_manifest: DataManifestArtifact,
        eda_report: EDAReportArtifact,
        modeling_result: ModelingResultArtifact,
        validation_card: ValidationCardArtifact,
        target_platform: Literal["hf_spaces", "vercel"],
        raw_columns_and_features: list[str] | None = None,
        revision_instruction: str | None = None,
        workspace_dir: Path | None = None,
    ) -> EditorialCraftOutput:
        target_column = ""
        column_units: dict[str, str] = {}
        target_stats: str = ""
        if workspace_dir is not None:
            metrics_path = workspace_dir / "models" / "modeling_metrics.json"
            if metrics_path.is_file():
                try:
                    target_column = str(
                        json.loads(metrics_path.read_text(encoding="utf-8")).get("target_column")
                        or ""
                    )
                except Exception:
                    target_column = ""
            eda_sum_path = workspace_dir / "data" / "processed" / "eda_summary.json"
            if eda_sum_path.is_file():
                try:
                    eda_sum_obj = json.loads(eda_sum_path.read_text(encoding="utf-8"))
                    raw_units = eda_sum_obj.get("column_units")
                    if isinstance(raw_units, dict):
                        column_units = {str(k): str(v) for k, v in raw_units.items() if v}
                    if target_column:
                        for cinfo in eda_sum_obj.get("columns") or []:
                            if isinstance(cinfo, dict) and str(cinfo.get("name") or "") == target_column:
                                target_stats = str(cinfo.get("stats") or "")
                                break
                except Exception:
                    pass
        target_unit = column_units.get(target_column, "") if target_column else ""
        context = {
            "project_slug": problem_spec.project_slug,
            "title": problem_spec.title,
            "executive_question": problem_spec.executive_question,
            "community_value_proposition": problem_spec.community_value_proposition,
            "ds_task_family": problem_spec.ds_task_family.value,
            "target_column": target_column,
            "target_unit": target_unit,
            "target_stats": target_stats,
            "column_units": column_units,
            "target_platform": target_platform,
            "raw_columns_and_features": raw_columns_and_features or [],
            "row_count_clean": eda_report.row_count_clean,
            "temporal_coverage": eda_report.temporal_coverage,
            "sources": [
                {"name": vf.source_name, "url": vf.source_url, "rows": vf.row_count}
                for vf in data_manifest.verified_files
            ],
            "split_strategy": modeling_result.split_strategy,
            "baseline_metric_value": modeling_result.baseline_metric_value,
            "baseline_metric_display": _format_compact_kpi_es(modeling_result.baseline_metric_value),
            "best_model_name": modeling_result.best_model_name,
            "best_model_metric_value": modeling_result.best_model_metric_value,
            "best_model_metric_display": _format_compact_kpi_es(modeling_result.best_model_metric_value),
            "beats_baseline": modeling_result.beats_baseline,
            "comparisons": [c.model_dump(mode="json") for c in modeling_result.comparisons],
            "baseline_comparison_summary": validation_card.baseline_comparison_summary,
            "citizen_impact_translation": validation_card.citizen_impact_translation,
            "limitations": validation_card.limitations,
        }
        revision_block = (
            f"\nINSTRUCCIÓN DE REVISIÓN DEL USUARIO (/revise): {revision_instruction}\n"
            if revision_instruction
            else ""
        )
        user_prompt = (
            "Genera el material editorial senior (README tagline, hallazgo principal, GitHub topics "
            "y borradores de LAUNCH_KIT.md) usando exclusivamente los hechos verificados:\n\n"
            f"{json.dumps(context, ensure_ascii=False, indent=2)}"
            f"{revision_block}"
        )
        editorial, _ = self.call_structured(
            tier=CapabilityTier.REASONING,
            system_prompt=CRAFT_EDITORIAL_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=EditorialCraftOutput,
            temperature=0.25,
            max_tokens=4096,
        )
        return editorial

    def _template_env(self) -> Environment:
        templates_dir = self.ctx.settings.root_dir / "templates" / "ds_repo_blueprint"
        if not templates_dir.exists():
            # Fallback relative to installed package root
            templates_dir = Path(__file__).resolve().parents[3] / "templates" / "ds_repo_blueprint"
        return Environment(
            loader=FileSystemLoader(str(templates_dir)),
            autoescape=False,
            keep_trailing_newline=True,
        )

    def _build_template_context(
        self,
        *,
        problem_spec: ProblemSpecArtifact,
        data_manifest: DataManifestArtifact,
        eda_report: EDAReportArtifact,
        modeling_result: ModelingResultArtifact,
        validation_card: ValidationCardArtifact,
        editorial: EditorialCraftOutput,
        target_platform: Literal["hf_spaces", "vercel"],
        github_url: str | None,
        app_url: str | None,
        workspace_dir: Path | None = None,
    ) -> dict[str, Any]:
        primary_metric_name = (
            modeling_result.comparisons[0].primary_metric_name
            if modeling_result.comparisons
            else problem_spec.primary_ds_metric
        )
        comparisons_view = [
            {
                "model_name": row.model_name,
                "is_baseline": row.is_baseline,
                "primary_metric_name": row.primary_metric_name,
                "primary_metric_value": row.primary_metric_value,
                "secondary_display": (
                    ", ".join(f"{k}={v:.4f}" for k, v in row.secondary_metrics.items())
                    if row.secondary_metrics
                    else "—"
                ),
            }
            for row in modeling_result.comparisons
        ]
        verified_view = [
            {
                "source_name": vf.source_name,
                "source_url": vf.source_url,
                "filename": Path(vf.local_path).name,
                "row_count": vf.row_count,
                "column_count": len(vf.column_names),
                "license": vf.license,
                "sha256": vf.sha256,
            }
            for vf in data_manifest.verified_files
        ]
        runtime_deps = _detect_third_party_dependencies(
            workspace_dir,
            target_platform=target_platform,
        )

        ruff_targets = "src app tests" if target_platform == "hf_spaces" else "src tests"
        ruff_src_list = (
            '"src", "app", "tests"' if target_platform == "hf_spaces" else '"src", "tests"'
        )

        best_comp = next(
            (c for c in modeling_result.comparisons if c.model_name == modeling_result.best_model_name),
            None,
        )
        best_r2_raw = (best_comp.secondary_metrics or {}).get("R2") if best_comp else None
        best_model_r2 = (
            round(float(best_r2_raw), 4)
            if isinstance(best_r2_raw, (int, float)) and math.isfinite(float(best_r2_raw))
            else None
        )
        best_model_r2_display = (
            f"{best_model_r2:.2f}".replace(".", ",") if best_model_r2 is not None else None
        )

        target_column = ""
        if workspace_dir is not None:
            metrics_path = workspace_dir / "models" / "modeling_metrics.json"
            if metrics_path.is_file():
                try:
                    target_column = str(
                        json.loads(metrics_path.read_text(encoding="utf-8")).get("target_column")
                        or ""
                    )
                except Exception:
                    target_column = ""
        target_label = (
            editorial.column_labels.get(target_column)
            or (_humanize_column_fallback(target_column) if target_column else "")
        )
        raw_total_rows = sum(int(vf.row_count or 0) for vf in data_manifest.verified_files)
        sources_aggregated_note = (
            f"Las {raw_total_rows:,} filas crudas descargadas se agregaron y alinearon temporalmente en "
            f"{eda_report.row_count_clean:,} observaciones analíticas consolidadas."
            .replace(",", ".")
            if raw_total_rows > max(eda_report.row_count_clean, 1) * 1.5
            else None
        )
        show_citizen_impact = not _texts_substantially_duplicate(
            editorial.headline_finding, validation_card.citizen_impact_translation
        )

        return {
            "project_slug": problem_spec.project_slug,
            "title": problem_spec.title,
            "short_description": _sanitize_toml_single_line(editorial.executive_tagline, max_len=180),
            "executive_tagline": editorial.executive_tagline,
            "executive_question": problem_spec.executive_question,
            "community_value_proposition": problem_spec.community_value_proposition,
            "headline_finding": editorial.headline_finding,
            "show_citizen_impact": show_citizen_impact,
            "ds_task_family": problem_spec.ds_task_family.value,
            "split_strategy": modeling_result.split_strategy,
            "split_strategy_label": SPLIT_STRATEGY_LABELS.get(
                modeling_result.split_strategy, modeling_result.split_strategy
            ),
            "column_labels": editorial.column_labels,
            "target_column": target_column,
            "target_label": target_label,
            "primary_metric_name": primary_metric_name,
            "higher_is_better": is_higher_better_metric(primary_metric_name),
            "baseline_metric_value": modeling_result.baseline_metric_value,
            "baseline_metric_display": _format_compact_kpi_es(modeling_result.baseline_metric_value),
            "best_model_name": modeling_result.best_model_name,
            "best_model_display_name": _humanize_model_name(modeling_result.best_model_name),
            "best_model_metric_value": modeling_result.best_model_metric_value,
            "best_model_metric_display": _format_compact_kpi_es(modeling_result.best_model_metric_value),
            "best_model_r2": best_model_r2,
            "best_model_r2_display": best_model_r2_display,
            "beats_baseline": modeling_result.beats_baseline,
            "sources_aggregated_note": sources_aggregated_note,
            "reproducibility_verified": modeling_result.reproducibility_verified,
            "comparisons": comparisons_view,
            "decision": validation_card.decision.value,
            "leakage_audit_passed": validation_card.leakage_audit_passed,
            "baseline_comparison_summary": validation_card.baseline_comparison_summary,
            "citizen_impact_translation": validation_card.citizen_impact_translation,
            "limitations": validation_card.limitations,
            "explicit_non_goals": problem_spec.explicit_non_goals,
            "verified_files": verified_view,
            "processed_dataset_path": eda_report.processed_dataset_path,
            "row_count_clean": eda_report.row_count_clean,
            "column_count": eda_report.column_count,
            "temporal_coverage": (eda_report.temporal_coverage or "").replace(" to ", "\u2013") or None,
            "missingness_summary": eda_report.missingness_summary,
            "outlier_notes": eda_report.outlier_notes,
            "preliminary_findings": eda_report.preliminary_findings,
            "target_platform": target_platform,
            "runtime_dependencies": runtime_deps,
            "ruff_targets": ruff_targets,
            "ruff_src_list": ruff_src_list,
            "author_name": "Sebastian Urzua",
            "author_email": f"{self.ctx.settings.github_owner}@users.noreply.github.com",
            "github_url": github_url,
            "app_url": app_url,
            "linkedin_draft": _replace_link_placeholders(
                editorial.linkedin_draft, github_url=github_url, app_url=app_url
            ),
            "reddit_draft": _replace_link_placeholders(
                editorial.reddit_draft, github_url=github_url, app_url=app_url
            ),
            "x_draft": _replace_link_placeholders(
                editorial.x_draft, github_url=github_url, app_url=app_url
            ),
        }

    def _render_repository_blueprint(
        self,
        *,
        workspace_dir: Path,
        problem_spec: ProblemSpecArtifact,
        data_manifest: DataManifestArtifact,
        eda_report: EDAReportArtifact,
        modeling_result: ModelingResultArtifact,
        validation_card: ValidationCardArtifact,
        editorial: EditorialCraftOutput,
        target_platform: Literal["hf_spaces", "vercel"],
        github_url: str | None,
        app_url: str | None,
    ) -> None:
        env = self._template_env()
        tpl_ctx = self._build_template_context(
            problem_spec=problem_spec,
            data_manifest=data_manifest,
            eda_report=eda_report,
            modeling_result=modeling_result,
            validation_card=validation_card,
            editorial=editorial,
            target_platform=target_platform,
            github_url=github_url,
            app_url=app_url,
            workspace_dir=workspace_dir,
        )

        # Always normalize data/02_data_manifest.json to portable relative POSIX paths
        ws_manifest = workspace_dir / "data" / "02_data_manifest.json"
        if ws_manifest.is_file():
            try:
                manifest_obj = json.loads(ws_manifest.read_text(encoding="utf-8"))
                ws_res = workspace_dir.resolve()
                changed_manifest = False
                for item in manifest_obj.get("verified_files", []):
                    raw_lp = str(item.get("local_path", ""))
                    if raw_lp and Path(raw_lp).is_absolute():
                        try:
                            rel_lp = Path(raw_lp).resolve().relative_to(ws_res).as_posix()
                        except ValueError:
                            rel_lp = f"data/raw/{Path(raw_lp).name}"
                        item["local_path"] = rel_lp
                        changed_manifest = True
                if changed_manifest:
                    ws_manifest.write_text(
                        json.dumps(manifest_obj, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
            except Exception as exc:
                self.logger.warning("Could not normalize workspace manifest paths: %s", exc)

        # Always-rendered repository infrastructure files
        core_renders = {
            ".github/workflows/ci.yml": ".github/workflows/ci.yml.j2",
            "Makefile": "Makefile.j2",
            "pyproject.toml": "pyproject.toml.j2",
            ".gitignore": ".gitignore.j2",
            "README.md": "README.md.j2",
            "docs/LAUNCH_KIT.md": "docs/LAUNCH_KIT.md.j2",
        }
        for out_rel, tpl_name in core_renders.items():
            dest = workspace_dir / out_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(env.get_template(tpl_name).render(**tpl_ctx), encoding="utf-8")

        # Preserve richer Agent 3 / Agent 5 docs if already present; render fallback if missing
        if not (workspace_dir / "docs" / "DATA_DICTIONARY.md").exists():
            dest = workspace_dir / "docs" / "DATA_DICTIONARY.md"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(
                env.get_template("docs/DATA_DICTIONARY.md.j2").render(**tpl_ctx),
                encoding="utf-8",
            )
        if not (workspace_dir / "docs" / "MODEL_CARD.md").exists():
            dest = workspace_dir / "docs" / "MODEL_CARD.md"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(
                env.get_template("docs/MODEL_CARD.md.j2").render(**tpl_ctx),
                encoding="utf-8",
            )

        # Ensure app/ directory reflects the selected platform cleanly
        app_dir = workspace_dir / "app"
        app_dir.mkdir(parents=True, exist_ok=True)
        tests_dir = workspace_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)

        if target_platform == "hf_spaces":
            for stale in ("index.html", "app.js", "vercel.json"):
                stale_path = app_dir / stale
                if stale_path.exists():
                    stale_path.unlink()
            if (app_dir / "data").exists():
                shutil.rmtree(app_dir / "data")

            (app_dir / "__init__.py").write_text(
                '"""Streamlit portfolio application package."""\n', encoding="utf-8"
            )
            (app_dir / "Dockerfile").write_text(
                env.get_template("app_streamlit/Dockerfile.j2").render(**tpl_ctx),
                encoding="utf-8",
            )
            (app_dir / "main.py").write_text(
                env.get_template("app_streamlit/main.py.j2").render(**tpl_ctx),
                encoding="utf-8",
            )
            (tests_dir / "test_app_logic.py").write_text(
                _generate_streamlit_app_tests(problem_spec.project_slug),
                encoding="utf-8",
            )
        else:
            for stale in ("main.py", "Dockerfile", "__init__.py"):
                stale_path = app_dir / stale
                if stale_path.exists():
                    stale_path.unlink()

            bundle = _build_precomputed_vercel_bundle(
                workspace_dir=workspace_dir,
                problem_spec=problem_spec,
                data_manifest=data_manifest,
                eda_report=eda_report,
                modeling_result=modeling_result,
                validation_card=validation_card,
                column_labels=editorial.column_labels,
            )
            bundle_path = app_dir / "data" / "bundle.json"
            bundle_path.parent.mkdir(parents=True, exist_ok=True)
            # Persist editorial metadata + self-contained src/app/build_bundle.py for 100% repo reproducibility
            bundle_meta = {
                "metadata": bundle["metadata"],
                "comparisons": bundle["comparisons"],
                "top_features": bundle["top_features"],
                "limitations": bundle["limitations"],
                "sources": bundle["sources"],
                "column_labels": bundle["column_labels"],
            }
            (app_dir / "data" / "bundle_meta.json").write_text(
                json.dumps(bundle_meta, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            ranking_keys = list((bundle.get("precomputed_rankings") or {}).keys())
            target_col_bundle = str((bundle.get("metadata") or {}).get("target_column") or "")
            numeric_bundle_cols = [
                c
                for c in (bundle.get("columns") or [])
                if not _is_non_ranking_metric_column(c)
                and any(isinstance(r.get(c), (int, float)) for r in (bundle.get("records") or [])[:50])
            ]
            default_metric = (
                target_col_bundle
                if target_col_bundle and target_col_bundle in numeric_bundle_cols
                else (ranking_keys[0] if ranking_keys else (numeric_bundle_cols[0] if numeric_bundle_cols else ""))
            )
            app_spec = {
                "ds_task_family": problem_spec.ds_task_family.value,
                "primary_view": (
                    "time_series"
                    if eda_report.temporal_coverage and not bundle.get("category_column")
                    else (
                        "predicted_vs_observed"
                        if bundle.get("predictions")
                        else ("time_series" if eda_report.temporal_coverage else "ranking")
                    )
                ),
                "default_metric": default_metric,
                "highlighted_entity": "Chile" if "Chile" in (bundle.get("categories") or []) else "",
            }
            (app_dir / "data" / "app_spec.json").write_text(
                json.dumps(app_spec, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            src_app_dir = workspace_dir / "src" / "app"
            src_app_dir.mkdir(parents=True, exist_ok=True)
            (src_app_dir / "__init__.py").write_text(
                '"""Reproducible web bundle builders."""\n', encoding="utf-8"
            )
            (src_app_dir / "build_bundle.py").write_text(
                _render_build_bundle_py(), encoding="utf-8"
            )
            bundle_path.write_text(
                json.dumps(bundle, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            (app_dir / "vercel.json").write_text(
                env.get_template("app_vercel/vercel.json.j2").render(**tpl_ctx),
                encoding="utf-8",
            )
            (app_dir / "index.html").write_text(
                env.get_template("app_vercel/index.html.j2").render(**tpl_ctx),
                encoding="utf-8",
            )
            (app_dir / "app.js").write_text(
                env.get_template("app_vercel/app.js.j2").render(**tpl_ctx),
                encoding="utf-8",
            )
            (tests_dir / "test_app_logic.py").write_text(
                _generate_vercel_app_tests(problem_spec.project_slug),
                encoding="utf-8",
            )

    def _render_docs_with_links(
        self,
        *,
        workspace_dir: Path,
        problem_spec: ProblemSpecArtifact,
        data_manifest: DataManifestArtifact,
        eda_report: EDAReportArtifact,
        modeling_result: ModelingResultArtifact,
        validation_card: ValidationCardArtifact,
        editorial: EditorialCraftOutput,
        target_platform: Literal["hf_spaces", "vercel"],
        github_url: str | None,
        app_url: str | None,
    ) -> None:
        env = self._template_env()
        tpl_ctx = self._build_template_context(
            problem_spec=problem_spec,
            data_manifest=data_manifest,
            eda_report=eda_report,
            modeling_result=modeling_result,
            validation_card=validation_card,
            editorial=editorial,
            target_platform=target_platform,
            github_url=github_url,
            app_url=app_url,
            workspace_dir=workspace_dir,
        )
        (workspace_dir / "README.md").write_text(
            env.get_template("README.md.j2").render(**tpl_ctx), encoding="utf-8"
        )
        (workspace_dir / "docs" / "LAUNCH_KIT.md").write_text(
            env.get_template("docs/LAUNCH_KIT.md.j2").render(**tpl_ctx), encoding="utf-8"
        )

    def _enforce_quality_gates_with_self_heal(
        self,
        *,
        workspace_dir: Path,
        target_platform: Literal["hf_spaces", "vercel"],
        runner: SandboxCodeRunner,
    ) -> QualityGatesReport:
        sandbox_cfg = self.ctx.settings.forge.sandbox
        max_attempts = max(1, sandbox_cfg.max_self_heal_attempts)

        # Auto-apply safe mechanical ruff fixes (including E402 on sys.path-guarded imports)
        ruff_bin = _find_ruff_executable(runner)
        if ruff_bin:
            _apply_safe_ruff_auto_fixes(workspace_dir, runner, ruff_bin)

        report = run_all_quality_gates(
            workspace_dir,
            target_platform=target_platform,
            code_runner=runner,
            max_single_file_mb=float(sandbox_cfg.max_single_file_mb),
            max_repo_size_mb=float(sandbox_cfg.max_repo_size_mb),
        )
        if report.all_passed:
            return report

        # Bounded LLM self-heal for lint/test/UI issues (never bypasses security/size gate!)
        for attempt in range(1, max_attempts):
            failed_names = {g.gate_name for g in report.failed_gates}
            if "gate_3_security_and_size" in failed_names:
                self.logger.error(
                    "Gate 3 (security/size) failed — refusing LLM auto-patch and halting: %s",
                    report.summary_text(),
                )
                return report

            editable_files = self._collect_editable_context(
                workspace_dir,
                target_platform,
                failure_details=report.summary_text(),
            )
            patch_prompt = (
                f"Intento de reparación {attempt}/{max_attempts - 1}.\n"
                f"Resultados de los 4 Quality Gates:\n{report.summary_text()}\n\n"
                f"Archivos actuales editables:\n{json.dumps(editable_files, ensure_ascii=False, indent=2)}\n\n"
                "Devuelve `files_to_patch` con el contenido completo corregido de los archivos que causan el fallo."
            )
            patch, _ = self.call_structured(
                tier=CapabilityTier.CODING,
                system_prompt=GATE_HEAL_SYSTEM_PROMPT,
                user_prompt=patch_prompt,
                response_model=QualityGatePatchResponse,
                temperature=0.1,
                max_tokens=12288,
            )
            if not patch.files_to_patch:
                break

            runner.write_files(patch.files_to_patch)
            if ruff_bin:
                _apply_safe_ruff_auto_fixes(workspace_dir, runner, ruff_bin)

            report = run_all_quality_gates(
                workspace_dir,
                target_platform=target_platform,
                code_runner=runner,
                max_single_file_mb=float(sandbox_cfg.max_single_file_mb),
                max_repo_size_mb=float(sandbox_cfg.max_repo_size_mb),
            )
            if report.all_passed:
                return report

        return report

    @staticmethod
    def _collect_editable_context(
        workspace_dir: Path,
        target_platform: Literal["hf_spaces", "vercel"],
        *,
        failure_details: str = "",
        max_total_chars: int = 18_000,
    ) -> dict[str, str]:
        candidates = [
            "tests/test_app_logic.py",
            "tests/test_data_schema.py",
            "tests/test_features_and_model.py",
            "src/data/fetch.py",
            "src/data/clean.py",
            "src/features/build_features.py",
            "src/models/train.py",
            "src/models/evaluate.py",
            "src/models/inference.py",
        ]
        if target_platform == "hf_spaces":
            candidates.insert(0, "app/main.py")
        else:
            candidates = ["app/index.html", "app/app.js", "app/vercel.json", *candidates]

        # Prioritize files explicitly referenced in the failing Quality Gate output;
        # when specific files are named, include ONLY those files to stay focused and under LLM TPM caps.
        mentioned = [rel for rel in candidates if rel in failure_details or Path(rel).name in failure_details]
        ordered = mentioned if mentioned else candidates
        effective_budget = min(max_total_chars, 10_000) if mentioned else max_total_chars

        snapshot: dict[str, str] = {}
        used_chars = 0
        for rel in ordered:
            path = workspace_dir / rel
            if not path.is_file() or path.stat().st_size > 40_000:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if snapshot and used_chars + len(text) > effective_budget:
                if rel not in mentioned:
                    continue
                text = text[: max(1000, effective_budget - used_chars)]
            snapshot[rel] = text
            used_chars += len(text)
            if used_chars >= effective_budget:
                break
        return snapshot

    def _build_github_manager(self) -> GitHubRepoManager:
        pat = self.ctx.settings.github_pat
        if not pat:
            raise ValueError("GITHUB_PAT is required to publish private repositories to GitHub.")
        return GitHubRepoManager(owner=self.ctx.settings.github_owner, token=pat)

    def _build_hf_deployer(self) -> HFSpacesDeployer:
        token = self.ctx.settings.hf_token
        if not token:
            raise ValueError("HF_TOKEN is required to deploy previews to Hugging Face Spaces.")
        return HFSpacesDeployer(token=token, username=self.ctx.settings.hf_username)

    def _build_vercel_deployer(self) -> VercelDeployer:
        token = self.ctx.settings.vercel_token
        if not token:
            raise ValueError("VERCEL_TOKEN is required to deploy previews to Vercel.")
        return VercelDeployer(token=token)
