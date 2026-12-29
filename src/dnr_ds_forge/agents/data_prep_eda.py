"""Agent 3: DataPrepEDAAgent — isolated cleaning, honest EDA, DATA_DICTIONARY.md, and schema tests."""

from __future__ import annotations

import ast
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from dnr_ds_forge.agents.base import BaseAgent
from dnr_ds_forge.config import CapabilityTier
from dnr_ds_forge.contracts.pipeline_contracts import (
    DataManifestArtifact,
    DataManifestStatus,
    EDAReportArtifact,
    ProblemSpecArtifact,
)
from dnr_ds_forge.sandbox.code_runner import CommandResult, SandboxCodeRunner
from dnr_ds_forge.sandbox.venv_manager import sanitize_extra_packages
from dnr_ds_forge.tools.http_data_inspector import inspect_tabular_file

CODEGEN_SYSTEM_PROMPT = """\
Eres un Senior Data Scientist & Data Engineer escribiendo código Python limpio, modular, tipado y 100% reproducible para la fase de Data Prep & EDA de un proyecto público de portafolio.

GUARDARRAÍLES INQUEBRANTABLES:
1. **CERO DATOS SINTÉTICOS O INVENTADOS:** Lee EXCLUSIVAMENTE los archivos crudos reales en `data/raw/` listados en `raw_file_previews`. Está ESTRICTAMENTE PROHIBIDO generar datos con `np.random`, `random`, `Faker`, `make_regression` o listas inventadas.
2. **NO IMPUTES CON VALORES FABRICADOS NI OCULTES FALTANTES:** Si una columna tiene nulos, documéntalos honestamente en `missingness_summary` (proporción 0.0 a 1.0) y maneja los nulos explícitamente sin alterar la realidad estadística.
3. **ESQUEMA EXACTO DE `data/02_data_manifest.json`:**
   El archivo JSON tiene la clave `"verified_files"` (una lista de objetos con claves `"local_path"`, `"source_name"`, `"source_url"`, `"sha256"`, `"row_count"`, `"column_names"`). NO uses `"files"` ni `"relative_path"` al leer `02_data_manifest.json`.
4. **DOS ARCHIVOS OBLIGATORIOS (`src/data/fetch.py` ya es generado determinísticamente):**
   - `clean_py` (`src/data/clean.py`): abre los archivos reales directamente por su ruta exacta `PROJECT_ROOT / "<relative_path>"` tomada de `raw_file_previews` usando su `encoding`, `delimiter` y `header_row_index` exactos (CRÍTICO: si `header_row_index > 0`, usa `skiprows=header_row_index` para saltar líneas de título/banner del ministerio; si hay JSON tipo World Bank `[meta, records]`, aplana `country.value` y `countryiso3code`/`date`/`value`).
     * **CERO MERGES DESTRUCTIVOS ENTRE GRANOS INCOMPATIBLES:** si hay varios archivos con granos distintos que NO comparten una llave real (por ejemplo, una tabla transversal por comuna de un solo mes y series temporales nacionales de UF/IPC), JAMÁS hagas un `inner merge` que produzca 0 filas: selecciona el dataset principal más rico y, si aplica, adjunta estadísticas escalares de contexto macro (ej. UF/IPC promedio o del periodo) sin perder filas.
     * Normalizar nombres de columnas a `snake_case` ASCII limpio.
     * **PARSEO NUMÉRICO CHILENO/LATAM Y FILAS PIE DE PÁGINA:** antes de convertir texto a número, limpia separadores de miles con punto (ej. `"7.834"`, `"1.581.397"` -> `"7834"`, `"1581397"`, o formato `"1.234,56"` -> `"1234.56"`) para que `pd.to_numeric(..., errors="coerce")` no convierta millones en `NaN`. Elimina filas resumen/pie de página al final del archivo (ej. `"Total Nacional ..."`, `"Subtotal ..."`, `"Monto Bono ..."`, `"Fuente:"`, `"Nota:"` o filas donde la columna clave de entidad/comuna/fecha esté vacía).
     * **FILTRAR AGREGADOS JERÁRQUICOS:** elimina filas macro-agregadas antes de exportar `dataset_clean.csv` (ej. `Entity`/`country`/`region`/`comuna` en `{"World", "Total", "Total Nacional", "Total País", "OECD", "High-income countries", "Low-income countries", "Upper-middle-income countries", "Lower-middle-income countries", "Sub-Saharan Africa (WB)", "European Union (27)", "Asia", "Africa", "Europe", "North America", "South America", "Oceania"}`, filas que comiencen con `"Total "`/`"Subtotal"`, códigos `Code` que empiecen con `"OWID_"` o estén vacíos cuando se comparan países, o códigos CUT terminados en `"000"`).
     * **COMPLETITUD DEL TARGET (PROHIBIDO `outer merge` INFLADO):** jamás dejes >50% de nulos en la variable objetivo principal producto de un `outer` merge; filtra al universo con cobertura válida del indicador principal (o usa `inner`/`left` merge desde la tabla objetivo).
     * **ANTI-COLINEALIDAD EXTREMA:** elimina columnas numéricas duplicadas o con correlación `|r| > 0.995` entre sí (ej. si dos archivos exportan el mismo indicador bajo nombres distintos).
     * Parsear fechas y columnas numéricas correctamente.
     * Escribir `data/processed/dataset_clean.csv` (con al menos 15 filas reales).
     * Escribir `data/processed/eda_summary.json` con EXACTAMENTE estas claves de nivel superior:
       - `row_count_clean` (int > 0)
       - `column_count` (int > 0)
       - `temporal_coverage` (str como `"2010-01-01 to 2024-12-31"` o `"2000 to 2024"`, o `null` si no hay columna temporal)
       - `missingness_summary` (dict `col_name -> float` en `[0.0, 1.0]`, redondeado a 4 decimales)
       - `outlier_notes` (list[str] basada en cálculo real de IQR o percentiles sobre columnas numéricas)
       - `preliminary_findings` (list[str] con al menos 3 hallazgos cuantitativos reales calculados del dataframe, en español)
       - `columns` (list[dict] donde cada item tiene `name`, `dtype`, `missing_pct`, `n_unique`, `sample_values`, `stats`)
     * Tener función `run_cleaning_pipeline()` e `if __name__ == "__main__":`.
   - `test_data_schema_py` (`tests/test_data_schema.py`): al menos 5 funciones `test_*` NO triviales (prohibido `assert True`) que validen:
     1. Existencia e integridad `SHA-256` de los archivos listados en `data/02_data_manifest.json` (leyendo `manifest["verified_files"]` y `Path(item["local_path"])`).
     2. Existencia y carga limpia de `data/processed/dataset_clean.csv` con filas >= 15 y columnas válidas en `snake_case` ASCII (usa `re.fullmatch(r"[a-z][a-z0-9_]*", col)` — NUNCA exijas `"_" in col`, porque columnas válidas de una sola palabra como `fecha`, `uf`, `ipc`, `tpm` o `valor` no contienen guion bajo).
     3. Tipos y ausencia de columnas clave 100% nulas.
     4. Consistencia exacta entre `data/processed/eda_summary.json` y `dataset_clean.csv` (`row_count_clean`, `column_count`).
     5. Reglas de dominio / rangos válidos reales sin valores infinitos (`np.isinf`).
5. **RUTAS DE PROYECTO (CRÍTICO — NO CONFUNDIR `parents[2]` vs `parents[1]`):**
   - Dentro de `src/data/clean.py` (2 subniveles bajo la raíz): usa `PROJECT_ROOT = Path(__file__).resolve().parents[2]`.
   - Dentro de `tests/test_data_schema.py` (1 subnivel bajo la raíz): usa SIEMPRE `PROJECT_ROOT = Path(__file__).resolve().parents[1]` (NUNCA `parents[2]`). Coloca TODOS los `import` arriba del archivo (`from src.data import clean`) sin manipular `sys.path` antes de importar (evita `ruff` `E402`).
6. Usa únicamente paquetes estándar + `pandas`, `numpy`, `openpyxl`, `httpx`, `pytest`. Mantén el código conciso (<140 líneas por archivo), compatible con Python 3.11 y limpio ante `ruff`.
"""

HEAL_SYSTEM_PROMPT = """\
Eres un Senior Python & Data Science Debugger reparando `src/data/clean.py` y/o `tests/test_data_schema.py` que fallaron en el sandbox aislado.
Analiza el traceback real y corrige el problema raíz.

REGLAS:
- Jamás inventes datos sintéticos para hacer pasar un test.
- Jamás debilites tests a `assert True`, pero SÍ corrige aserciones defectuosas en `tests/test_data_schema.py` (por ejemplo, exigir `"_" in col` para `snake_case` en columnas válidas de una sola palabra: usa `re.fullmatch(r"[a-z][a-z0-9_]*", col)`) junto con cualquier bug real de limpieza o lectura de esquema.
- En `data/02_data_manifest.json` la clave es `"verified_files"` y cada item tiene `"local_path"` y `"sha256"`.
- En `src/data/clean.py` la raíz del proyecto es `Path(__file__).resolve().parents[2]`; en `tests/test_data_schema.py` es `Path(__file__).resolve().parents[1]`.
- En `data/processed/eda_summary.json` deben existir `"row_count_clean"` (int > 0) y `"column_count"` (int > 0).
- Si `row_count_clean` resultó 0: revisa `header_row_index` (`skiprows=...`), separadores de miles chilenos con punto (`7.834`, `1.581.397`) antes de `pd.to_numeric`/`dropna()`, filas pie de página (`Total Nacional ...`) y evita `inner merge` entre archivos de granos incompatibles (comunal vs serie nacional).
- Devuelve `DataPrepCodeBundle` con `clean_py` y `test_data_schema_py` corregidos.
"""

DICTIONARY_SYSTEM_PROMPT = """\
Eres un Principal Data Scientist redactando descripciones claras y honestas en español para el diccionario de datos (`DATA_DICTIONARY.md`) y los hallazgos preliminares del EDA.
Regla absoluta: respeta fielmente los nombres de columnas y las cifras exactas entregadas en `eda_summary`; jamás inventes columnas ni estadísticas.
"""


class DataPrepCodeBundle(BaseModel):
    """Generated Python files for Phase 3 (clean/EDA and schema tests; fetch.py is deterministic)."""

    clean_py: str = Field(min_length=80)
    test_data_schema_py: str = Field(min_length=80)
    fetch_py: str = ""
    extra_packages: list[str] = Field(default_factory=list, max_length=5)


def _inspect_clean_csv_snapshot(processed_csv: Path, max_sample_rows: int = 2) -> dict[str, Any] | None:
    """Inspect an already-generated `dataset_clean.csv` so heal prompts see exact clean columns."""
    if not processed_csv.is_file() or processed_csv.stat().st_size == 0:
        return None
    try:
        with processed_csv.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header:
                return None
            sample_rows: list[dict[str, str]] = []
            row_count = 0
            for row in reader:
                row_count += 1
                if len(sample_rows) < max_sample_rows:
                    sample_rows.append(
                        {
                            col: (row[idx][:80] if idx < len(row) else "")
                            for idx, col in enumerate(header)
                        }
                    )
        return {
            "path": "data/processed/dataset_clean.csv",
            "row_count": row_count,
            "column_count": len(header),
            "column_names": header,
            "sample_rows": sample_rows,
        }
    except Exception:
        return None


def _ensure_clean_main_guard(source: str) -> str:
    """Append `if __name__ == '__main__': run_cleaning_pipeline()` if defined without a main guard."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    has_fn = any(
        isinstance(node, ast.FunctionDef) and node.name == "run_cleaning_pipeline"
        for node in tree.body
    )
    if not has_fn:
        return source
    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and len(node.test.ops) == 1
            and isinstance(node.test.ops[0], ast.Eq)
            and len(node.test.comparators) == 1
        ):
            pair = (node.test.left, node.test.comparators[0])
            if any(isinstance(x, ast.Name) and x.id == "__name__" for x in pair) and any(
                isinstance(x, ast.Constant) and x.value == "__main__" for x in pair
            ):
                return source
    return source.rstrip() + '\n\n\nif __name__ == "__main__":\n    run_cleaning_pipeline()\n'


def _render_deterministic_fetch_py() -> str:
    """Return a clean, deterministic, SHA-256-verifying `src/data/fetch.py` module."""
    return '''"""Reproducible raw-data provenance verifier and fetcher based on 02_data_manifest.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "02_data_manifest.json"
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_raw_path(item: dict[str, object]) -> Path:
    raw_local = Path(str(item["local_path"]))
    if raw_local.exists():
        return raw_local
    return RAW_DIR / raw_local.name


def verify_or_fetch_raw_data(timeout_seconds: float = 30.0) -> list[Path]:
    """Verify existing raw datasets against manifest SHA-256, downloading only if missing."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = manifest.get("verified_files", [])
    if not entries:
        raise RuntimeError(f"No verified_files entries found in {MANIFEST_PATH}")

    verified_paths: list[Path] = []
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for entry in entries:
        expected_sha = str(entry["sha256"]).lower()
        source_url = str(entry["source_url"])
        target = _resolve_raw_path(entry)

        if target.exists():
            actual_sha = compute_sha256(target).lower()
            if actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {target.name}: expected {expected_sha}, got {actual_sha}"
                )
            verified_paths.append(target)
            continue

        if not source_url.startswith(("http://", "https://")):
            raise FileNotFoundError(f"Missing local raw file {target} (source={source_url})")

        resp = httpx.get(source_url, follow_redirects=True, timeout=timeout_seconds)
        resp.raise_for_status()
        target.write_bytes(resp.content)
        actual_sha = compute_sha256(target).lower()
        if actual_sha != expected_sha:
            target.unlink(missing_ok=True)
            raise ValueError(
                f"Downloaded {source_url} failed SHA-256 check: expected {expected_sha}, got {actual_sha}"
            )
        verified_paths.append(target)

    return verified_paths


if __name__ == "__main__":
    paths = verify_or_fetch_raw_data()
    print(f"Verified {len(paths)} raw dataset(s): {[p.name for p in paths]}")
'''


class ColumnDocumentation(BaseModel):
    """Human-readable documentation for one column in the processed dataset."""

    name: str
    description: str = Field(min_length=5)
    unit_or_format: str = "N/A"
    source_and_transformation: str = Field(min_length=5)


class DataDictionaryNarrative(BaseModel):
    """Structured Spanish narrative enriching deterministic EDA stats."""

    dataset_overview: str = Field(min_length=20)
    cleaning_decisions: list[str] = Field(min_length=1)
    column_docs: list[ColumnDocumentation] = Field(min_length=1)
    preliminary_findings: list[str] = Field(min_length=2)
    outlier_notes: list[str] = Field(default_factory=list)


MACRO_AGGREGATE_NAMES: frozenset[str] = frozenset(
    {
        "world",
        "total",
        "total nacional",
        "total pais",
        "total país",
        "oecd",
        "oecd members",
        "high-income countries",
        "low-income countries",
        "upper-middle-income countries",
        "lower-middle-income countries",
        "sub-saharan africa (wb)",
        "european union (27)",
        "latin america and caribbean (wb)",
        "east asia and pacific (wb)",
        "south asia (wb)",
        "middle east and north africa (wb)",
        "north america (wb)",
        "europe and central asia (wb)",
        "africa",
        "asia",
        "europe",
        "north america",
        "south america",
        "oceania",
    }
)

_ID_OR_TIME_COL_RE = re.compile(
    r"(?:^|_)(?:year|anio|ano|fecha|date|id|code|codigo|cut|iso|lat|lon|lng|latitude|longitude|index)(?:$|_)",
    re.IGNORECASE,
)


def _try_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "na", "n/a", "null", "none", "inf", "-inf"}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 10:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=False))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0.0 or den_y == 0.0:
        return None
    return num / (den_x * den_y)


def validate_clean_dataset_hygiene(
    processed_csv: Path,
    *,
    max_metric_missing_ratio: float = 0.50,
    max_feature_corr: float = 0.995,
    min_effective_rows: int = 15,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Deterministic post-cleaning statistical hygiene gate for `dataset_clean.csv`.

    Blocks:
    1. Hierarchical macro-aggregate contamination (`World`, `Total Nacional`, `OWID_*` mixed with countries).
    2. Inflated outer merges leaving >50% missingness in core numeric metric columns or < min_effective_rows.
    3. Duplicate / near-collinear numeric columns (`|r| > 0.995` or exact equality on non-null rows).
    """
    issues: list[str] = []
    if not processed_csv.is_file():
        return False, ["Missing data/processed/dataset_clean.csv"], {"effective_target_rows": 0}

    with processed_csv.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        cols = list(reader.fieldnames or [])
        rows = list(reader)

    n_rows = len(rows)
    if n_rows == 0 or not cols:
        return False, ["dataset_clean.csv is empty or has no header."], {"effective_target_rows": 0}

    # 1. Check hierarchical macro-aggregate contamination
    entity_cols = [
        c
        for c in cols
        if c.lower() in {"entity", "country", "country_name", "pais", "region", "comuna", "glosa_comuna"}
    ]
    code_cols = [c for c in cols if c.lower() in {"code", "iso_code", "countryiso3code", "cut", "cut_comuna"}]
    found_aggregates: set[str] = set()
    for ec in entity_cols:
        for row in rows:
            val = str(row.get(ec) or "").strip()
            val_lower = val.lower()
            if (
                val_lower in MACRO_AGGREGATE_NAMES
                or val_lower.startswith(("total ", "total_", "subtotal"))
                or "total nacional" in val_lower
                or "total país" in val_lower
                or "total pais" in val_lower
            ):
                found_aggregates.add(val)
    if found_aggregates:
        sample_aggs = ", ".join(sorted(found_aggregates)[:5])
        issues.append(
            f"Hierarchical macro-aggregate contamination detected ({sample_aggs}). "
            "Filter out macro aggregates (`World`, `Total Nacional`, income/regional aggregates) before exporting dataset_clean.csv."
        )

    for cc in code_cols:
        vals = [str(row.get(cc) or "").strip() for row in rows if str(row.get(cc) or "").strip()]
        owid_codes = [v for v in vals if v.upper().startswith("OWID_")]
        regular_codes = [v for v in vals if not v.upper().startswith("OWID_")]
        if owid_codes and regular_codes:
            issues.append(
                f"Column `{cc}` mixes OWID macro-aggregate codes ({owid_codes[0]}) with country ISO codes. "
                "Drop rows where code starts with 'OWID_' or is empty."
            )
            break

    # 2. Classify numeric metric columns and compute missingness + effective_target_rows
    numeric_cols: dict[str, list[float | None]] = {}
    for col in cols:
        if _ID_OR_TIME_COL_RE.search(col):
            continue
        parsed = [_try_float(row.get(col)) for row in rows]
        non_null_count = sum(1 for v in parsed if v is not None)
        non_empty_text_count = sum(
            1
            for row in rows
            if str(row.get(col) or "").strip().lower() not in {"", "nan", "na", "n/a", "null", "none"}
        )
        # Treat as numeric metric column if >= 80% of its non-empty cells parse as finite floats
        if non_empty_text_count > 0 and (non_null_count / non_empty_text_count) >= 0.80:
            numeric_cols[col] = parsed

    if numeric_cols:
        missing_ratios = {
            col: 1.0 - (sum(1 for v in vals if v is not None) / n_rows)
            for col, vals in numeric_cols.items()
        }
        # Effective rows = rows where ALL core numeric metric columns with <= 50% missing are present,
        # or if all exceed 50%, the max non-null count among numeric columns.
        excessive_missing = [
            (col, ratio)
            for col, ratio in missing_ratios.items()
            if ratio > max_metric_missing_ratio
        ]
        min_non_null = min(sum(1 for v in vals if v is not None) for vals in numeric_cols.values())
        effective_target_rows = min_non_null
        if excessive_missing:
            worst_col, worst_ratio = max(excessive_missing, key=lambda item: item[1])
            issues.append(
                f"Metric column `{worst_col}` has {worst_ratio * 100:.1f}% missing values "
                f"(> {max_metric_missing_ratio * 100:.0f}% limit, likely from an inflated outer merge). "
                "Filter dataset_clean.csv to rows with valid target/metric coverage or use an inner/left merge."
            )
        if effective_target_rows < min_effective_rows:
            issues.append(
                f"Effective non-null target/metric rows = {effective_target_rows} (< minimum {min_effective_rows})."
            )
    else:
        effective_target_rows = n_rows

    # 3. Duplicate / near-collinear numeric feature detector (|r| > 0.995 or exact equality)
    num_col_names = sorted(numeric_cols.keys())
    collinear_pairs: list[str] = []
    for i in range(len(num_col_names)):
        for j in range(i + 1, len(num_col_names)):
            c1, c2 = num_col_names[i], num_col_names[j]
            v1, v2 = numeric_cols[c1], numeric_cols[c2]
            paired_x: list[float] = []
            paired_y: list[float] = []
            for a, b in zip(v1, v2, strict=False):
                if a is not None and b is not None:
                    paired_x.append(a)
                    paired_y.append(b)
            if len(paired_x) < 10:
                continue
            exact_equal = all(abs(a - b) <= 1e-9 for a, b in zip(paired_x, paired_y, strict=False))
            corr = _pearson_corr(paired_x, paired_y)
            if exact_equal or (corr is not None and abs(corr) > max_feature_corr):
                corr_str = "1.0000 (exact duplicate)" if exact_equal else f"{corr:.4f}"
                collinear_pairs.append(f"`{c1}` vs `{c2}` (r={corr_str})")
    if collinear_pairs:
        issues.append(
            "Duplicate or near-collinear numeric columns detected: "
            + "; ".join(collinear_pairs[:4])
            + ". Deduplicate identical indicators in `src/data/clean.py`."
        )

    return len(issues) == 0, issues, {"effective_target_rows": effective_target_rows}


def _format_column_stats_human(col_name: str, raw_stats: Any) -> str:
    """Format column stats cleanly for DATA_DICTIONARY.md (avoid raw Python dict dumps & mean of years)."""
    if raw_stats is None or raw_stats == "":
        return "N/A"
    if isinstance(raw_stats, dict):
        is_year_or_id = bool(_ID_OR_TIME_COL_RE.search(col_name))
        if is_year_or_id:
            lo = raw_stats.get("min")
            hi = raw_stats.get("max")
            if lo is not None and hi is not None:
                try:
                    if float(lo).is_integer() and float(hi).is_integer():
                        return f"{int(float(lo))}-{int(float(hi))}"
                except (TypeError, ValueError):
                    pass
                return f"{lo}-{hi}"
            return "Identificador / temporal"
        parts: list[str] = []
        for label, key in (("mín", "min"), ("med", "median"), ("prom", "mean"), ("máx", "max")):
            if key in raw_stats and raw_stats[key] is not None:
                try:
                    val = float(raw_stats[key])
                    parts.append(f"{label}={val:,.2f}" if abs(val) >= 10 else f"{label}={val:.4f}")
                except (TypeError, ValueError):
                    parts.append(f"{label}={raw_stats[key]}")
        return ", ".join(parts) if parts else "N/A"
    return str(raw_stats).replace("|", "/")[:100]


def _load_source_metadata_sidecars(
    workspace_dir: Path,
    manifest: DataManifestArtifact,
) -> dict[str, dict[str, Any]]:
    """Load any `.metadata.json` sidecars saved by connectors (e.g. OWID official column units)."""
    combined: dict[str, dict[str, Any]] = {}
    for vf in manifest.verified_files:
        raw_p = Path(vf.local_path)
        file_path = raw_p if raw_p.is_absolute() else (workspace_dir / raw_p)
        meta_path = file_path.with_suffix(".metadata.json")
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    combined[file_path.name] = loaded
            except Exception:
                continue
    return combined


def _build_raw_file_previews(
    workspace_dir: Path,
    manifest: DataManifestArtifact,
) -> list[dict[str, Any]]:
    previews: list[dict[str, Any]] = []
    for vf in manifest.verified_files:
        raw_p = Path(vf.local_path)
        file_path = raw_p if raw_p.is_absolute() else (workspace_dir / raw_p)
        try:
            rel_path = file_path.resolve().relative_to(workspace_dir.resolve()).as_posix()
        except ValueError:
            rel_path = raw_p.as_posix()

        inspection = inspect_tabular_file(
            file_path,
            content_type=vf.content_type,
            max_sample_rows=5,
        )
        compact_samples = [
            {k: str(v)[:80] for k, v in list(row.items())[:12]}
            for row in inspection.sample_rows[:3]
        ]
        preview_entry: dict[str, Any] = {
            "relative_path": rel_path,
            "source_name": vf.source_name,
            "source_url": vf.source_url,
            "sha256": vf.sha256,
            "license": vf.license,
            "file_format": inspection.file_format,
            "encoding": inspection.encoding,
            "delimiter": inspection.delimiter,
            "header_row_index": inspection.header_row_index,
            "row_count": inspection.row_count,
            "column_names": inspection.column_names[:50],
            "sample_rows": compact_samples,
        }
        if inspection.preamble_lines:
            preview_entry["preamble_lines"] = inspection.preamble_lines[:5]
        previews.append(preview_entry)
    return previews


def _render_data_dictionary_md(
    *,
    problem_spec: ProblemSpecArtifact,
    manifest: DataManifestArtifact,
    eda_summary: dict[str, Any],
    narrative: DataDictionaryNarrative,
) -> str:
    """Render `docs/DATA_DICTIONARY.md` combining LLM domain descriptions with deterministic stats."""
    stats_by_col: dict[str, dict[str, Any]] = {
        str(c.get("name")): c
        for c in (eda_summary.get("columns") or [])
        if isinstance(c, dict) and c.get("name")
    }
    docs_by_col: dict[str, ColumnDocumentation] = {doc.name: doc for doc in narrative.column_docs}
    missing_map: dict[str, Any] = eda_summary.get("missingness_summary") or {}

    all_cols: list[str] = list(stats_by_col.keys())
    for col in missing_map:
        if col not in all_cols:
            all_cols.append(col)
    for col in docs_by_col:
        if col not in all_cols:
            all_cols.append(col)

    lines = [
        f"# Diccionario de Datos — {problem_spec.title}",
        "",
        f"- **Proyecto (`slug`):** `{problem_spec.project_slug}`",
        "- **Dataset procesado:** `data/processed/dataset_clean.csv`",
        f"- **Filas limpias:** `{eda_summary.get('row_count_clean', 0):,}`",
        f"- **Columnas:** `{eda_summary.get('column_count', len(all_cols))}`",
        f"- **Cobertura temporal:** `{eda_summary.get('temporal_coverage') or 'No aplica / no temporal'}`",
        "",
        "## Resumen del Dataset",
        "",
        narrative.dataset_overview,
        "",
        "## Decisiones de Limpieza y Reproducibilidad",
        "",
    ]
    for decision in narrative.cleaning_decisions:
        lines.append(f"- {decision}")

    lines.extend(
        [
            "",
            "## Esquema de Variables",
            "",
            "| Variable | Tipo | % Nulos | Únicos | Unidad / Formato | Descripción | Fuente y Transformación | Estadísticas Observadas |",
            "|---|---|---:|---:|---|---|---|---|",
        ]
    )

    for col_name in all_cols:
        st = stats_by_col.get(col_name, {})
        doc = docs_by_col.get(col_name)
        dtype = str(st.get("dtype", "unknown"))
        raw_miss = st.get("missing_pct", missing_map.get(col_name, 0.0))
        try:
            miss_float = float(raw_miss)
            miss_pct_str = f"{miss_float * 100:.1f}%" if miss_float <= 1.0 else f"{miss_float:.1f}%"
        except (TypeError, ValueError):
            miss_pct_str = "N/A"
        n_unique = st.get("n_unique", "N/A")
        stats_str = _format_column_stats_human(col_name, st.get("stats")).replace("|", "/")[:100]
        desc = (doc.description if doc else "Variable derivada del dataset oficial.").replace("|", "/")
        unit = (doc.unit_or_format if doc else "N/A").replace("|", "/")
        src = (doc.source_and_transformation if doc else "Dataset abierto verificado.").replace("|", "/")
        lines.append(
            f"| `{col_name}` | `{dtype}` | {miss_pct_str} | {n_unique} | {unit} | {desc} | {src} | {stats_str} |"
        )

    lines.extend(["", "## Hallazgos Preliminares del EDA", ""])
    for finding in narrative.preliminary_findings:
        lines.append(f"- {finding}")

    if narrative.outlier_notes:
        lines.extend(["", "## Notas sobre Outliers y Calidad de Datos", ""])
        for note in narrative.outlier_notes:
            lines.append(f"- {note}")

    lines.extend(["", "## Fuentes Oficiales Verificadas (`SHA-256`)", ""])
    for vf in manifest.verified_files:
        lines.append(
            f"- **{vf.source_name}** — {vf.source_url} (`{vf.row_count:,}` filas, `SHA-256: {vf.sha256[:16]}...`)"
        )
    lines.append("")
    return "\n".join(lines)


class DataPrepEDAAgent(BaseAgent):
    """Agent 3: generates reproducible fetch/clean/test scripts, executes in sandbox, writes DATA_DICTIONARY.md."""

    name = "DataPrepEDAAgent"
    phase_name = "data_prep"

    def run(
        self,
        *,
        problem_spec: ProblemSpecArtifact,
        data_manifest: DataManifestArtifact,
        workspace_dir: Path | None = None,
        code_runner: SandboxCodeRunner | None = None,
        install_deps: bool = True,
    ) -> tuple[EDAReportArtifact, Path]:
        if data_manifest.status != DataManifestStatus.READY or not data_manifest.verified_files:
            raise ValueError(
                f"DataPrepEDAAgent requires READY manifest with verified files; got status={data_manifest.status.value}"
            )

        resolved_workspace = (
            workspace_dir or (self.ctx.settings.workspaces_dir / problem_spec.project_slug)
        ).resolve()
        (resolved_workspace / "data" / "processed").mkdir(parents=True, exist_ok=True)
        (resolved_workspace / "docs").mkdir(parents=True, exist_ok=True)

        # Ensure manifest copy exists in workspace/data/02_data_manifest.json
        ws_manifest_path = resolved_workspace / "data" / "02_data_manifest.json"
        if not ws_manifest_path.exists():
            ws_manifest_path.write_text(data_manifest.model_dump_json(indent=2), encoding="utf-8")

        runner = code_runner or SandboxCodeRunner(
            resolved_workspace,
            default_timeout_seconds=self.ctx.settings.forge.sandbox.command_timeout_seconds,
        )

        # 1. Inspect ground-truth schemas & sample rows of verified raw files
        raw_previews = _build_raw_file_previews(resolved_workspace, data_manifest)

        # 2. Ask LLM to generate fetch.py, clean.py, and tests/test_data_schema.py
        gen_payload = {
            "problem_spec": {
                "project_slug": problem_spec.project_slug,
                "title": problem_spec.title,
                "executive_question": problem_spec.executive_question,
                "ds_task_family": problem_spec.ds_task_family.value,
                "hypotheses": [h.model_dump(mode="json") for h in problem_spec.hypotheses[:4]],
                "recommended_split_strategy": problem_spec.recommended_split_strategy,
            },
            "raw_file_previews": raw_previews,
            "min_clean_rows": min(15, self.ctx.settings.forge.sandbox.min_verified_rows),
        }
        user_prompt = (
            "Genera `clean_py` (`src/data/clean.py`) y `test_data_schema_py` (`tests/test_data_schema.py`) "
            "para procesar estos archivos crudos reales en el workspace:\n\n"
            f"{json.dumps(gen_payload, indent=2, ensure_ascii=False)}"
        )
        bundle, _ = self.call_structured(
            tier=CapabilityTier.CODING,
            system_prompt=CODEGEN_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=DataPrepCodeBundle,
            temperature=0.1,
            max_tokens=8192,
        )

        # 3. Provision isolated workspace .venv (strict allowlist for LLM extra_packages)
        if install_deps:
            safe_extra = sanitize_extra_packages(bundle.extra_packages)
            runner.venv_manager.ensure_base_ds_packages(extra_packages=safe_extra)
        else:
            runner.venv_manager.ensure_venv()

        initial_files: dict[str, str] = {
            "src/__init__.py": "",
            "src/data/__init__.py": "",
            "src/data/fetch.py": _render_deterministic_fetch_py(),
            "src/data/clean.py": _ensure_clean_main_guard(bundle.clean_py),
            "tests/test_data_schema.py": bundle.test_data_schema_py,
        }

        processed_csv = resolved_workspace / "data" / "processed" / "dataset_clean.csv"
        eda_summary_path = resolved_workspace / "data" / "processed" / "eda_summary.json"

        def _verify_pipeline() -> CommandResult:
            # First run fetch verification (must pass without network when raw files already exist)
            fetch_res = runner.run_python_module("src.data.fetch")
            if not fetch_res.succeeded:
                return CommandResult(
                    command=fetch_res.command,
                    returncode=fetch_res.returncode,
                    stdout=fetch_res.stdout,
                    stderr=f"[src.data.fetch failed]\n{fetch_res.stderr}",
                    timed_out=fetch_res.timed_out,
                    duration_seconds=fetch_res.duration_seconds,
                )

            clean_res = runner.run_python_module("src.data.clean")
            if not clean_res.succeeded:
                return CommandResult(
                    command=clean_res.command,
                    returncode=clean_res.returncode,
                    stdout=clean_res.stdout,
                    stderr=f"[src.data.clean failed]\n{clean_res.stderr}",
                    timed_out=clean_res.timed_out,
                    duration_seconds=clean_res.duration_seconds,
                )

            # Verify expected artifacts exist and eda_summary.json is valid JSON
            if not processed_csv.exists() or processed_csv.stat().st_size == 0:
                existing_proc = sorted(p.name for p in (resolved_workspace / "data" / "processed").glob("*"))
                return CommandResult(
                    command=clean_res.command,
                    returncode=1,
                    stdout=clean_res.stdout,
                    stderr=(
                        "src.data.clean exited 0 but did not create a non-empty data/processed/dataset_clean.csv. "
                        f"Files in data/processed/: {existing_proc}. "
                        f"stderr: {clean_res.stderr.strip()}"
                    ),
                    duration_seconds=clean_res.duration_seconds,
                )
            if not eda_summary_path.exists():
                existing_proc = sorted(p.name for p in (resolved_workspace / "data" / "processed").glob("*"))
                return CommandResult(
                    command=clean_res.command,
                    returncode=1,
                    stdout=clean_res.stdout,
                    stderr=(
                        "src.data.clean exited 0 but did not create data/processed/eda_summary.json. "
                        f"Files in data/processed/: {existing_proc}. "
                        f"stderr: {clean_res.stderr.strip()}"
                    ),
                    duration_seconds=clean_res.duration_seconds,
                )
            try:
                summary_obj = json.loads(eda_summary_path.read_text(encoding="utf-8"))
                if not isinstance(summary_obj, dict):
                    raise ValueError(f"expected JSON object, got {type(summary_obj).__name__}")
                raw_rows = summary_obj.get("row_count_clean")
                raw_cols = summary_obj.get("column_count")
                if raw_rows is None or int(raw_rows) < 1:
                    clean_snap = _inspect_clean_csv_snapshot(processed_csv)
                    csv_rows = clean_snap["row_count"] if clean_snap else 0
                    keys_found = list(summary_obj.keys())[:15]
                    hint = (
                        " dataset_clean.csv produced 0 data rows! Check: (1) avoid inner merges across "
                        "files with incompatible grains/keys (e.g. communal cross-section vs national time series), "
                        "(2) use skiprows=header_row_index for CSVs with title preambles, "
                        "(3) strip Chilean thousands-dot separators (e.g. '7.834', '1.581.397') before pd.to_numeric/dropna()."
                        if csv_rows == 0
                        else f" dataset_clean.csv has {csv_rows} rows — write exact integer key 'row_count_clean': {csv_rows} in eda_summary.json."
                    )
                    raise ValueError(
                        f"eda_summary.json missing valid positive row_count_clean "
                        f"(got row_count_clean={raw_rows!r}, keys={keys_found}).{hint}"
                    )
                if raw_cols is None or int(raw_cols) < 1:
                    raise ValueError(
                        f"eda_summary.json missing valid positive column_count (got {raw_cols!r})."
                    )
            except Exception as exc:
                return CommandResult(
                    command=clean_res.command,
                    returncode=1,
                    stdout=clean_res.stdout,
                    stderr=f"Invalid data/processed/eda_summary.json: {exc}",
                    duration_seconds=clean_res.duration_seconds,
                )

            # Deterministic post-cleaning statistical hygiene gate
            min_eff = min(15, self.ctx.settings.forge.sandbox.min_verified_rows)
            hygiene_ok, hygiene_issues, _ = validate_clean_dataset_hygiene(
                processed_csv,
                min_effective_rows=min_eff,
            )
            if not hygiene_ok:
                return CommandResult(
                    command=clean_res.command,
                    returncode=1,
                    stdout=clean_res.stdout,
                    stderr="[Post-cleaning statistical hygiene gate FAILED]\n- "
                    + "\n- ".join(hygiene_issues),
                    duration_seconds=clean_res.duration_seconds,
                )

            test_res = runner.run_pytest(["tests/test_data_schema.py"])
            if not test_res.succeeded:
                return CommandResult(
                    command=test_res.command,
                    returncode=test_res.returncode,
                    stdout=test_res.stdout,
                    stderr=f"[pytest tests/test_data_schema.py failed]\n{test_res.stderr}",
                    timed_out=test_res.timed_out,
                    duration_seconds=test_res.duration_seconds,
                )
            return test_res

        def _heal_pipeline(
            attempt_num: int,
            current_files: dict[str, str],
            failed_result: CommandResult,
        ) -> dict[str, str]:
            compact_schemas = [
                {
                    "relative_path": p["relative_path"],
                    "file_format": p["file_format"],
                    "encoding": p["encoding"],
                    "delimiter": p["delimiter"],
                    "header_row_index": p.get("header_row_index", 0),
                    **(
                        {"preamble_lines": p["preamble_lines"]}
                        if p.get("preamble_lines")
                        else {}
                    ),
                    "column_names": p["column_names"],
                    "sample_rows": (p.get("sample_rows") or [])[:2],
                }
                for p in raw_previews
            ]
            clean_snapshot = _inspect_clean_csv_snapshot(processed_csv)
            clean_snapshot_block = (
                "Esquema real actual de `data/processed/dataset_clean.csv` generado en este intento:\n"
                f"{json.dumps(clean_snapshot, ensure_ascii=False)}\n\n"
                if clean_snapshot is not None
                else ""
            )
            heal_prompt = (
                f"Intento fallido #{attempt_num}. Comando: {' '.join(failed_result.command)}\n"
                f"Exit code: {failed_result.returncode} | Timed out: {failed_result.timed_out}\n\n"
                f"Salida de error:\n{failed_result.combined_output(max_chars=3000)}\n\n"
                f"Esquema de archivos crudos:\n{json.dumps(compact_schemas, ensure_ascii=False)}\n\n"
                f"{clean_snapshot_block}"
                "Archivos actuales:\n"
                f"--- src/data/clean.py ---\n{current_files['src/data/clean.py']}\n\n"
                f"--- tests/test_data_schema.py ---\n{current_files['tests/test_data_schema.py']}\n\n"
                "Devuelve el DataPrepCodeBundle corregido (`clean_py` y `test_data_schema_py`) para que clean.py y pytest pasen limpiamente."
            )
            repaired, _ = self.call_structured(
                tier=CapabilityTier.CODING,
                system_prompt=HEAL_SYSTEM_PROMPT,
                user_prompt=heal_prompt,
                response_model=DataPrepCodeBundle,
                temperature=0.1,
                max_tokens=8192,
            )
            return {
                "src/data/clean.py": _ensure_clean_main_guard(repaired.clean_py),
                "tests/test_data_schema.py": repaired.test_data_schema_py,
            }

        heal_result = runner.write_run_self_heal(
            initial_files=initial_files,
            verify_fn=_verify_pipeline,
            heal_callback=_heal_pipeline,
            max_attempts=self.ctx.settings.forge.sandbox.max_self_heal_attempts,
        )

        if not heal_result.succeeded:
            raise RuntimeError(
                f"DataPrepEDAAgent failed after {heal_result.attempts} sandbox attempt(s): "
                f"{heal_result.last_result.combined_output(max_chars=1500)}"
            )

        # 4. Read real computed EDA metrics from disk + hygiene effective_target_rows
        eda_summary = json.loads(eda_summary_path.read_text(encoding="utf-8"))
        row_count_clean = int(eda_summary["row_count_clean"])
        column_count = int(eda_summary["column_count"])
        _, _, hygiene_meta = validate_clean_dataset_hygiene(
            processed_csv,
            min_effective_rows=1,
        )
        effective_target_rows = int(hygiene_meta.get("effective_target_rows", row_count_clean))
        temporal_coverage = eda_summary.get("temporal_coverage")
        if temporal_coverage is not None:
            temporal_coverage = str(temporal_coverage)

        raw_missing = eda_summary.get("missingness_summary") or {}
        missingness_summary: dict[str, float] = {}
        for k, v in raw_missing.items():
            try:
                val = float(v)
                missingness_summary[str(k)] = round(val / 100.0 if val > 1.0 else val, 4)
            except (TypeError, ValueError):
                continue

        # 5. Generate Spanish DATA_DICTIONARY.md grounded in real clean.py + source metadata + EDA numbers
        clean_py_code = (resolved_workspace / "src" / "data" / "clean.py").read_text(
            encoding="utf-8", errors="replace"
        )
        source_metadata = _load_source_metadata_sidecars(resolved_workspace, data_manifest)
        dict_prompt = (
            "Redacta la documentación de columnas y hallazgos del EDA en español basándote "
            "EXCLUSIVAMENTE en el código real de `clean.py`, los metadatos oficiales de las fuentes "
            "(si existen) y las métricas calculadas por Python. NO inventes unidades ni afirmes pasos "
            "de limpieza que `clean.py` no ejecute literalmente:\n\n"
            f"Problema: {problem_spec.title} — {problem_spec.executive_question}\n\n"
            f"--- Código real de src/data/clean.py ---\n{clean_py_code[:4500]}\n\n"
            + (
                f"--- Metadatos oficiales de columnas (OWID/fuentes) ---\n"
                f"{json.dumps(source_metadata, indent=2, ensure_ascii=False)[:3500]}\n\n"
                if source_metadata
                else ""
            )
            + f"--- EDA Summary real ---\n{json.dumps(eda_summary, indent=2, ensure_ascii=False)[:8000]}"
        )
        narrative, _ = self.call_structured(
            tier=CapabilityTier.REASONING,
            system_prompt=DICTIONARY_SYSTEM_PROMPT,
            user_prompt=dict_prompt,
            response_model=DataDictionaryNarrative,
            temperature=0.15,
            max_tokens=6000,
        )

        data_dict_path = resolved_workspace / "docs" / "DATA_DICTIONARY.md"
        data_dict_content = _render_data_dictionary_md(
            problem_spec=problem_spec,
            manifest=data_manifest,
            eda_summary=eda_summary,
            narrative=narrative,
        )
        data_dict_path.write_text(data_dict_content, encoding="utf-8")

        # Merge real computed findings/outliers with grounded narrative
        findings = narrative.preliminary_findings or [
            str(item) for item in (eda_summary.get("preliminary_findings") or [])
        ]
        if not findings:
            findings = [f"Dataset limpio generado con {row_count_clean} filas y {column_count} columnas verificadas."]
        outliers = narrative.outlier_notes or [
            str(item) for item in (eda_summary.get("outlier_notes") or [])
        ]

        report = EDAReportArtifact(
            project_slug=problem_spec.project_slug,
            fetch_script_path="src/data/fetch.py",
            clean_script_path="src/data/clean.py",
            processed_dataset_path="data/processed/dataset_clean.csv",
            data_dictionary_path="docs/DATA_DICTIONARY.md",
            row_count_clean=row_count_clean,
            effective_target_rows=effective_target_rows,
            column_count=column_count,
            temporal_coverage=temporal_coverage,
            missingness_summary=missingness_summary,
            outlier_notes=outliers,
            preliminary_findings=findings,
            data_schema_tests_passed=True,
        )
        artifact_path = self.save_artifact("03_eda_report.json", report)
        return report, artifact_path
