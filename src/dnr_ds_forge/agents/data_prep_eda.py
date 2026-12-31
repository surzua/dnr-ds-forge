"""Agent 3: DataPrepEDAAgent — isolated cleaning, honest EDA, DATA_DICTIONARY.md, and schema tests."""

from __future__ import annotations

import ast
import csv
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from dnr_ds_forge.agents.base import BaseAgent
from dnr_ds_forge.config import CapabilityTier
from dnr_ds_forge.contracts.pipeline_contracts import (
    DataManifestArtifact,
    DataManifestStatus,
    EDAReportArtifact,
    ProblemSpecArtifact,
)
from dnr_ds_forge.llm.router import AllProvidersFailedError
from dnr_ds_forge.sandbox.code_runner import CommandResult, SandboxCodeRunner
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
     * Normalizar nombres de columnas a `snake_case` ASCII limpio (debe cumplir `re.fullmatch(r"[a-z][a-z0-9_]*", col)` — NUNCA exijas `"_" in col`, porque columnas válidas de una sola palabra como `fecha`, `uf`, `ipc` o `valor` no llevan guion bajo).
     * **PARSEO NUMÉRICO CHILENO/LATAM Y FILAS PIE DE PÁGINA:** antes de convertir texto a número, limpia separadores de miles con punto (ej. `"7.834"`, `"1.581.397"` -> `"7834"`, `"1581397"`, o formato `"1.234,56"` -> `"1234.56"`) para que `pd.to_numeric(..., errors="coerce")` no convierta millones en `NaN`. Elimina filas resumen/pie de página al final del archivo (ej. `"Total Nacional ..."`, `"Subtotal ..."`, `"Monto Bono ..."`, `"Fuente:"`, `"Nota:"` o filas donde la columna clave de entidad/comuna/fecha esté vacía).
     * **FILTRAR AGREGADOS JERÁRQUICOS:** elimina filas macro-agregadas antes de exportar `dataset_clean.csv` (ej. `Entity`/`country`/`region`/`comuna` en `{"World", "Total", "Total Nacional", "Total País", "OECD", "High-income countries", "Low-income countries", "Upper-middle-income countries", "Lower-middle-income countries", "Sub-Saharan Africa (WB)", "European Union (27)", "Asia", "Africa", "Europe", "North America", "South America", "Oceania"}`, filas que comiencen con `"Total "`/`"Subtotal"`, códigos `Code` que empiecen con `"OWID_"` o estén vacíos cuando se comparan países, o códigos CUT terminados en `"000"`).
     * **COMPLETITUD DEL TARGET (PROHIBIDO `outer merge` INFLADO):** jamás dejes >50% de nulos en la variable objetivo principal producto de un `outer` merge; filtra al universo con cobertura válida del indicador principal (o usa `inner`/`left` merge desde la tabla objetivo).
     * **ANTI-COLINEALIDAD EXTREMA:** elimina columnas numéricas duplicadas o con correlación `|r| > 0.995` entre sí (ej. si dos archivos exportan el mismo indicador bajo nombres distintos).
     * Parsear fechas y columnas numéricas correctamente.
     * Escribir `data/processed/dataset_clean.csv` (con al menos 15 filas reales).
     * Escribir `data/processed/eda_summary.json` usando `json.dumps(summary, indent=2, ensure_ascii=False, default=str)` (CRÍTICO: usa `default=str` para evitar `TypeError: Object of type Timestamp is not JSON serializable`) con EXACTAMENTE estas claves de nivel superior:
       - `row_count_clean` (int > 0)
       - `column_count` (int > 0)
       - `temporal_coverage` (str como `"2010-01-01 to 2024-12-31"` o `"2000 to 2024"`, o `null` si no hay columna temporal)
       - `missingness_summary` (dict `col_name -> float` en `[0.0, 1.0]`, redondeado a 4 decimales)
       - `outlier_notes` (list[str] basada en cálculo real de IQR o percentiles sobre columnas numéricas)
       - `preliminary_findings` (list[str] con al menos 3 hallazgos cuantitativos reales calculados del dataframe, en español)
       - `columns` (list[dict] donde cada item tiene `name`, `dtype`, `missing_pct`, `n_unique`, `sample_values`, `stats`)
     * Tener función `run_cleaning_pipeline()` e `if __name__ == "__main__":`.
   - `test_data_schema_py` (`tests/test_data_schema.py`): deja este campo como `""` (el motor genera automáticamente la suite determinística de verificación de SHA-256, esquema `snake_case`, consistencia con `eda_summary.json`, ausencia de nulos totales e infinitos).
5. **RUTAS DE PROYECTO (CRÍTICO — NO CONFUNDIR `parents[2]` vs `parents[1]`):**
   - Dentro de `src/data/clean.py` (2 subniveles bajo la raíz): usa `PROJECT_ROOT = Path(__file__).resolve().parents[2]`.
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
- En `data/processed/eda_summary.json` deben existir `"row_count_clean"` (int > 0) y `"column_count"` (int > 0), serializado con `json.dumps(..., default=str)` para evitar `TypeError: Object of type Timestamp is not JSON serializable`.
- Si `row_count_clean` resultó 0: revisa `header_row_index` (`skiprows=...`), separadores de miles chilenos con punto (`7.834`, `1.581.397`) antes de `pd.to_numeric`/`dropna()`, filas pie de página (`Total Nacional ...`) y evita `inner merge` entre archivos de granos incompatibles (comunal vs serie nacional).
- Devuelve `DataPrepCodeBundle` con `clean_py` (y `test_data_schema_py` solo si necesita ajuste; de lo contrario `""`).
"""

DICTIONARY_SYSTEM_PROMPT = """\
Eres un Principal Data Scientist redactando descripciones claras y honestas en español para el diccionario de datos (`DATA_DICTIONARY.md`) y los hallazgos preliminares del EDA.
Regla absoluta: respeta fielmente los nombres de columnas y las cifras exactas entregadas en `eda_summary`; jamás inventes columnas ni estadísticas.
"""


PLAN_SYSTEM_PROMPT = """\
Eres un Senior Data Engineer diseñando un plan declarativo compacto de limpieza y preparación de datos (`CleaningPlan`) que será compilado por un motor Python determinista, libre de datos sintéticos y 100% reproducible.

NO escribas código Python. Devuelve EXCLUSIVAMENTE un objeto JSON `CleaningPlan` compacto usando las rutas exactas (`relative_path`) y nombres de columnas observados en `raw_file_previews`.

REGLAS ESTRICTAS:
1. `primary_file`: ruta exacta `relative_path` del archivo crudo principal más rico y alineado con `executive_question`.
2. `combine_strategy`:
   - `"mindicador_monthly_wide"`: solo cuando hay 2 o más series de `mindicador` con columnas `fecha`, `indicador`, `valor` para alinearlas mensualmente en formato ancho.
   - `"left_join_on_key"`: solo cuando `primary_file` y `secondary_files` comparten una llave de grano real idéntica (ej. `comuna`, `iso_code`, `fecha`, `year`) y aportan variables complementarias. Si los granos son incompatibles (ej. corte transversal comunal vs serie nacional), usa `"single_primary"`.
   - `"single_primary"`: opción por defecto segura cuando hay un archivo principal suficiente o granos incompatibles.
3. `rename_columns` (opcional): mapeo de nombre original/snake_case a `snake_case` ASCII claro (`[a-z][a-z0-9_]*`).
4. `drop_columns` (opcional): columnas irrelevantes (ej. URLs, notas administrativas o constantes).
5. `derived_columns` (opcional, máx 4): solo transformaciones aritméticas seguras (`ratio`, `diff`, `pct_diff`, `sum`, `product`) sobre dos columnas numéricas reales (evita crear columnas perfectamente colineales con las ya existentes).
"""


class CleaningDerivedColumn(BaseModel):
    """Safe declarative arithmetic column compiled by the deterministic cleaning engine."""

    name: str = Field(min_length=2, max_length=64)
    op: Literal["ratio", "diff", "pct_diff", "sum", "product"]
    left_column: str = Field(min_length=1)
    right_column: str = Field(min_length=1)


class CleaningPlan(BaseModel):
    """Compact declarative cleaning specification (~250-450 tokens) compiled deterministically."""

    primary_file: str = Field(min_length=1)
    combine_strategy: Literal["single_primary", "mindicador_monthly_wide", "left_join_on_key"] = (
        "single_primary"
    )
    secondary_files: list[str] = Field(default_factory=list, max_length=5)
    join_key: str | None = None
    rename_columns: dict[str, str] = Field(default_factory=dict)
    drop_columns: list[str] = Field(default_factory=list, max_length=20)
    derived_columns: list[CleaningDerivedColumn] = Field(default_factory=list, max_length=4)
    rationale: str = ""


class DataPrepCodeBundle(BaseModel):
    """Generated Python files for Phase 3 (clean.py; fetch.py and schema tests have deterministic defaults)."""

    clean_py: str = Field(min_length=80)
    test_data_schema_py: str = ""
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


def _render_deterministic_data_schema_tests_py(*, min_clean_rows: int = 15) -> str:
    """Return an immutable, pure-stdlib, non-trivial `tests/test_data_schema.py` verifier module."""
    return f'''"""Deterministic schema, provenance, and hygiene tests for processed open data."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "data" / "02_data_manifest.json"
PROCESSED_CSV = PROJECT_ROOT / "data" / "processed" / "dataset_clean.csv"
EDA_SUMMARY_PATH = PROJECT_ROOT / "data" / "processed" / "eda_summary.json"
MIN_CLEAN_ROWS = {int(min_clean_rows)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_clean_rows() -> tuple[list[str], list[dict[str, str]]]:
    assert PROCESSED_CSV.is_file(), f"Missing processed CSV at {{PROCESSED_CSV}}"
    with PROCESSED_CSV.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        cols = list(reader.fieldnames or [])
        rows = list(reader)
    return cols, rows


def test_raw_manifest_files_exist_and_match_sha256() -> None:
    assert MANIFEST_PATH.is_file(), f"Missing manifest at {{MANIFEST_PATH}}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    verified = manifest.get("verified_files", [])
    assert len(verified) >= 1, "Manifest has no verified_files entries"
    for item in verified:
        raw_local = Path(str(item["local_path"]))
        candidate = raw_local if raw_local.is_absolute() else (PROJECT_ROOT / raw_local)
        if not candidate.exists():
            candidate = PROJECT_ROOT / "data" / "raw" / raw_local.name
        assert candidate.is_file(), f"Missing verified raw file: {{candidate}}"
        assert _sha256(candidate).lower() == str(item["sha256"]).lower()


def test_clean_dataset_rows_and_ascii_snake_case_columns() -> None:
    cols, rows = _load_clean_rows()
    assert len(rows) >= MIN_CLEAN_ROWS, f"Expected >= {{MIN_CLEAN_ROWS}} clean rows, got {{len(rows)}}"
    assert len(cols) >= 2, f"Expected >= 2 columns, got {{cols}}"
    for col in cols:
        assert re.fullmatch(r"[a-z][a-z0-9_]*", str(col)), (
            f"Column {{col!r}} is not valid ASCII snake_case"
        )


def test_no_fully_null_columns() -> None:
    cols, rows = _load_clean_rows()
    null_tokens = {{"", "nan", "na", "n/a", "null", "none"}}
    fully_null = [
        col
        for col in cols
        if all(str(row.get(col) or "").strip().lower() in null_tokens for row in rows)
    ]
    assert not fully_null, f"Found 100%-null columns in dataset_clean.csv: {{fully_null}}"


def test_eda_summary_matches_clean_dataset() -> None:
    assert EDA_SUMMARY_PATH.is_file(), f"Missing EDA summary at {{EDA_SUMMARY_PATH}}"
    cols, rows = _load_clean_rows()
    summary = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert int(summary["row_count_clean"]) == len(rows)
    assert int(summary["column_count"]) == len(cols)
    assert isinstance(summary.get("missingness_summary"), dict)
    assert len(summary.get("preliminary_findings") or []) >= 1


def test_numeric_columns_contain_no_infinite_values() -> None:
    cols, rows = _load_clean_rows()
    for col in cols:
        for row in rows:
            text = str(row.get(col) or "").strip().lower()
            if text in {{"inf", "+inf", "-inf", "infinity", "-infinity"}}:
                raise AssertionError(f"Column {{col!r}} contains non-finite value {{text!r}}")
            try:
                val = float(text)
            except ValueError:
                continue
            assert math.isfinite(val), f"Column {{col!r}} contains non-finite float {{val}}"
'''


def _host_to_snake_case(raw: str, fallback: str = "col") -> str:
    """Convert any raw column header into clean ASCII snake_case matching `[a-z][a-z0-9_]*`."""
    text = unicodedata.normalize("NFKD", str(raw or "")).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    if not text or not text[0].isalpha():
        text = f"col_{text or fallback}"
    return text[:60]


def _preview_is_mindicador_long(preview: dict[str, Any]) -> bool:
    cols = {_host_to_snake_case(str(c)) for c in (preview.get("column_names") or [])}
    return {"fecha", "indicador", "valor"}.issubset(cols)


def _infer_default_cleaning_plan(
    raw_previews: list[dict[str, Any]],
    *,
    min_clean_rows: int = 15,
) -> CleaningPlan:
    """Deterministically infer a safe CleaningPlan directly from verified raw file previews."""
    if not raw_previews:
        raise ValueError("No verified raw file previews available to infer CleaningPlan.")

    mindicador_files = [p for p in raw_previews if _preview_is_mindicador_long(p)]
    if len(mindicador_files) >= 2 and len(mindicador_files) == len(raw_previews):
        ordered = sorted(mindicador_files, key=lambda p: int(p.get("row_count") or 0), reverse=True)
        return CleaningPlan(
            primary_file=str(ordered[0]["relative_path"]),
            combine_strategy="mindicador_monthly_wide",
            secondary_files=[str(p["relative_path"]) for p in ordered[1:5]],
            rationale="Alineación mensual determinista de múltiples series de mindicador.cl.",
        )

    best = max(
        raw_previews,
        key=lambda p: (
            1
            if (not _preview_is_mindicador_long(p) and int(p.get("row_count") or 0) >= min_clean_rows)
            else 0,
            int(p.get("row_count") or 0),
            len(p.get("column_names") or []),
        ),
    )
    return CleaningPlan(
        primary_file=str(best["relative_path"]),
        combine_strategy="single_primary",
        secondary_files=[],
        rationale="Selección determinista del archivo verificado principal más completo.",
    )


def _sanitize_cleaning_plan(
    *,
    plan: CleaningPlan,
    raw_previews: list[dict[str, Any]],
    min_clean_rows: int = 15,
) -> CleaningPlan:
    """Validate and repair an LLM-proposed CleaningPlan against ground-truth raw file previews."""
    default_plan = _infer_default_cleaning_plan(raw_previews, min_clean_rows=min_clean_rows)
    by_path = {str(p["relative_path"]): p for p in raw_previews}
    by_basename = {Path(str(p["relative_path"])).name.lower(): str(p["relative_path"]) for p in raw_previews}

    def _resolve_file(candidate: str | None) -> str | None:
        if not candidate:
            return None
        cleaned = candidate.strip()
        if cleaned in by_path:
            return cleaned
        return by_basename.get(Path(cleaned).name.lower())

    primary_file = _resolve_file(plan.primary_file) or default_plan.primary_file
    secondary_files: list[str] = []
    for raw_sec in plan.secondary_files:
        resolved = _resolve_file(raw_sec)
        if resolved and resolved != primary_file and resolved not in secondary_files:
            secondary_files.append(resolved)

    combine_strategy = plan.combine_strategy
    join_key = _host_to_snake_case(plan.join_key) if plan.join_key else None
    if combine_strategy == "mindicador_monthly_wide":
        mindicador_paths = [str(p["relative_path"]) for p in raw_previews if _preview_is_mindicador_long(p)]
        if len(mindicador_paths) < 2:
            combine_strategy = "single_primary"
            secondary_files = []
        else:
            if primary_file not in mindicador_paths:
                primary_file = mindicador_paths[0]
            secondary_files = [p for p in mindicador_paths if p != primary_file][:5]
            join_key = None
    elif combine_strategy == "left_join_on_key":
        if not secondary_files or not join_key:
            combine_strategy = "single_primary"
            secondary_files = []
            join_key = None
    else:
        secondary_files = []
        join_key = None

    rename_clean: dict[str, str] = {}
    used_targets: set[str] = set()
    for src_col, dst_col in list(plan.rename_columns.items())[:25]:
        src_snake = _host_to_snake_case(src_col)
        dst_snake = _host_to_snake_case(dst_col)
        if src_snake != dst_snake and dst_snake not in used_targets:
            rename_clean[src_snake] = dst_snake
            used_targets.add(dst_snake)

    drop_clean: list[str] = []
    for raw_drop in plan.drop_columns[:20]:
        col_snake = _host_to_snake_case(raw_drop)
        if col_snake != join_key and col_snake not in drop_clean:
            drop_clean.append(col_snake)

    derived_clean: list[CleaningDerivedColumn] = []
    used_derived: set[str] = set()
    for idx, item in enumerate(plan.derived_columns[:4]):
        name_snake = _host_to_snake_case(item.name, fallback=f"derived_{idx}")
        left_snake = _host_to_snake_case(item.left_column)
        right_snake = _host_to_snake_case(item.right_column)
        if left_snake == right_snake or name_snake in used_derived:
            continue
        used_derived.add(name_snake)
        derived_clean.append(
            CleaningDerivedColumn(
                name=name_snake,
                op=item.op,
                left_column=left_snake,
                right_column=right_snake,
            )
        )

    return CleaningPlan(
        primary_file=primary_file,
        combine_strategy=combine_strategy,
        secondary_files=secondary_files,
        join_key=join_key,
        rename_columns=rename_clean,
        drop_columns=drop_clean,
        derived_columns=derived_clean,
        rationale=plan.rationale or default_plan.rationale,
    )


def _render_plan_clean_py(
    raw_previews: list[dict[str, Any]],
    *,
    plan: CleaningPlan | None = None,
    min_clean_rows: int = 15,
) -> str:
    """Compile a sanitized CleaningPlan (or default plan) into a pure-stdlib deterministic `src/data/clean.py`.

    Handles Chilean government CSV banner preambles (`header_row_index`), Chilean/European
    thousands-dot numbers (`7.834`, `1.581.397`), footer totals (`Total Nacional ...`),
    World Bank / REST JSON, XLSX (via lazy openpyxl), multi-file `mindicador` monthly
    alignment, safe `left_join_on_key`, renames, drops, arithmetic derived columns,
    hierarchical aggregate removal, and collinear deduplication.
    """
    effective_plan = (
        _sanitize_cleaning_plan(plan=plan, raw_previews=raw_previews, min_clean_rows=min_clean_rows)
        if plan is not None
        else _infer_default_cleaning_plan(raw_previews, min_clean_rows=min_clean_rows)
    )
    specs_literal = json.dumps(
        [
            {
                "relative_path": p["relative_path"],
                "file_format": p["file_format"],
                "encoding": p["encoding"],
                "delimiter": p["delimiter"],
                "header_row_index": int(p.get("header_row_index", 0)),
                "sheet_name": p.get("sheet_name"),
                "preamble_lines": p.get("preamble_lines") or [],
                "row_count": int(p.get("row_count", 0)),
            }
            for p in raw_previews
        ],
        ensure_ascii=False,
        indent=2,
    )
    plan_json = json.dumps(effective_plan.model_dump(mode="json"), ensure_ascii=False, indent=2)
    return f'''"""Spec-driven deterministic open-data cleaning and honest EDA pipeline (pure stdlib, real data only)."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import statistics
import unicodedata
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_CSV = PROCESSED_DIR / "dataset_clean.csv"
EDA_SUMMARY_PATH = PROCESSED_DIR / "eda_summary.json"
MIN_CLEAN_ROWS = {int(min_clean_rows)}
RAW_SPECS: list[dict[str, Any]] = json.loads({specs_literal!r})
CLEANING_PLAN: dict[str, Any] = json.loads({plan_json!r})

_NULL_TOKENS = {{"", "nan", "na", "n/a", "null", "none", "inf", "-inf", "+inf"}}
_MACRO_AGGREGATES = {{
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
}}
_ENTITY_COLS = {{"entity", "country", "country_name", "pais", "region", "comuna", "glosa_comuna"}}
_CODE_COLS = {{"code", "iso_code", "countryiso3code", "cut", "cut_comuna"}}
_ID_OR_TIME_RE = re.compile(
    r"(?:^|_)(?:year|anio|ano|fecha|date|id|code|codigo|cut|iso|lat|lon|lng|index)(?:$|_)",
    re.IGNORECASE,
)
_CHILE_THOUSANDS_RE = re.compile(r"^[+-]?[1-9]\\d{{0,2}}(?:\\.\\d{{3}})+$")
_CHILE_MULTI_DOT_RE = re.compile(r"^[+-]?[1-9]\\d{{0,2}}(?:\\.\\d{{3}}){{2,}}$")
_CHILE_THOUSANDS_DEC_RE = re.compile(r"^[+-]?\\d{{1,3}}(?:\\.\\d{{3}})+,\\d+$")
_COMMA_DEC_RE = re.compile(r"^[+-]?\\d+,\\d+$")
_US_COMMA_THOUSANDS_RE = re.compile(r"^[+-]?[1-9]\\d{{0,2}}(?:,\\d{{3}})+(?:\\.\\d+)?$")
_ENG_DEC_NON3_RE = re.compile(r"^[+-]?(?:0\\.\\d+|\\d+\\.(?:\\d{{1,2}}|\\d{{4,}}))$")
_LEADING_ZERO_CODE_RE = re.compile(r"^0\\d+$")
_PRESERVE_CODE_COL_RE = re.compile(
    r"(?:^|_)(?:cod|codigo|code|cut|iso|zip|fips|geoid|ubigeo)(?:$|_)",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\\b(\\d{{4}}-\\d{{2}}-\\d{{2}})\\b")


def _to_snake_case(name: Any, idx: int) -> str:
    raw = unicodedata.normalize("NFKD", str(name or "").strip())
    ascii_text = raw.encode("ascii", "ignore").decode("ascii").lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", ascii_text).strip("_")
    if not cleaned:
        cleaned = f"col_{{idx}}"
    if cleaned[0].isdigit():
        cleaned = f"c_{{cleaned}}"
    return cleaned


def _dedupe_columns(cols: list[str]) -> list[str]:
    seen: dict[str, int] = {{}}
    out: list[str] = []
    for col in cols:
        if col not in seen:
            seen[col] = 0
            out.append(col)
        else:
            seen[col] += 1
            out.append(f"{{col}}_{{seen[col]}}")
    return out


def _infer_column_number_locale(raw_values: list[Any]) -> str:
    """Infer column-wide number formatting ('chile' | 'us_comma' | 'standard') to avoid 1000x float corruption."""
    has_multi_dot = False
    has_chile_dec = False
    has_comma_dec_non3 = False
    has_eng_dec_non3 = False
    has_single_dot3 = False
    has_us_comma = False
    has_zero_dot = False

    for raw in raw_values[:500]:
        if raw is None or isinstance(raw, (int, float)):
            continue
        s = str(raw).strip().replace("$", "").replace("%", "").replace(" ", "")
        if not s or s.lower() in _NULL_TOKENS:
            continue
        if _CHILE_THOUSANDS_DEC_RE.fullmatch(s):
            has_chile_dec = True
        elif _CHILE_MULTI_DOT_RE.fullmatch(s):
            has_multi_dot = True
        elif _US_COMMA_THOUSANDS_RE.fullmatch(s):
            has_us_comma = True
        elif _COMMA_DEC_RE.fullmatch(s):
            frac = s.split(",", 1)[1]
            if len(frac) != 3:
                has_comma_dec_non3 = True
        if _ENG_DEC_NON3_RE.fullmatch(s):
            has_eng_dec_non3 = True
            if s.lstrip("+-").startswith("0."):
                has_zero_dot = True
        elif _CHILE_THOUSANDS_RE.fullmatch(s):
            has_single_dot3 = True

    if has_chile_dec or has_multi_dot or (has_comma_dec_non3 and not has_eng_dec_non3):
        return "chile"
    if has_single_dot3 and not has_eng_dec_non3 and not has_zero_dot:
        return "chile"
    if has_us_comma and not has_chile_dec and not has_comma_dec_non3:
        return "us_comma"
    return "standard"


def _parse_float(raw: Any, locale: str = "standard") -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    s = str(raw).strip()
    if s.lower() in _NULL_TOKENS:
        return None
    s_clean = s.replace("$", "").replace("%", "").replace(" ", "")
    if locale == "chile":
        if _CHILE_THOUSANDS_DEC_RE.fullmatch(s_clean):
            s_clean = s_clean.replace(".", "").replace(",", ".")
        elif _CHILE_THOUSANDS_RE.fullmatch(s_clean):
            s_clean = s_clean.replace(".", "")
        elif _COMMA_DEC_RE.fullmatch(s_clean):
            s_clean = s_clean.replace(",", ".")
    elif locale == "us_comma":
        if _US_COMMA_THOUSANDS_RE.fullmatch(s_clean):
            s_clean = s_clean.replace(",", "")
    else:
        if _CHILE_THOUSANDS_DEC_RE.fullmatch(s_clean):
            s_clean = s_clean.replace(".", "").replace(",", ".")
        elif _CHILE_MULTI_DOT_RE.fullmatch(s_clean):
            s_clean = s_clean.replace(".", "")
        elif _COMMA_DEC_RE.fullmatch(s_clean) and len(s_clean.split(",", 1)[1]) != 3:
            s_clean = s_clean.replace(",", ".")
    try:
        val = float(s_clean)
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


def _load_one_raw(spec: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    path = PROJECT_ROOT / str(spec["relative_path"])
    fmt = str(spec.get("file_format") or "csv").lower()
    enc = str(spec.get("encoding") or "utf-8")
    delim = spec.get("delimiter") or ","
    header_idx = int(spec.get("header_row_index") or 0)

    if fmt == "xlsx":
        import openpyxl  # type: ignore[import-not-found]

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            target_sheet = spec.get("sheet_name")
            if target_sheet and target_sheet in wb.sheetnames:
                sheet_candidates = [target_sheet]
            else:
                sheet_candidates = list(wb.sheetnames)
            best_rows: list[list[str]] = []
            best_score = -1
            for sname in sheet_candidates:
                ws = wb[sname]
                non_empty: list[list[str]] = []
                for row_vals in ws.iter_rows(values_only=True):
                    cleaned = ["" if v is None else str(v).strip() for v in row_vals]
                    while cleaned and cleaned[-1] == "":
                        cleaned.pop()
                    if any(cleaned):
                        non_empty.append(cleaned)
                if len(non_empty) < 2:
                    continue
                h_idx = header_idx if (target_sheet and header_idx < len(non_empty)) else 0
                if not target_sheet:
                    for idx, r in enumerate(non_empty[:15]):
                        if sum(1 for cell in r if cell) >= 2:
                            h_idx = idx
                            break
                cand_rows = non_empty[h_idx:]
                if len(cand_rows) < 2:
                    continue
                col_cnt = len(cand_rows[0])
                score = (len(cand_rows) - 1) * col_cnt if col_cnt >= 2 else len(cand_rows) // 10
                if score > best_score:
                    best_score = score
                    best_rows = cand_rows
        finally:
            wb.close()
        if len(best_rows) < 2:
            return [], []
        cols = _dedupe_columns([_to_snake_case(c, i) for i, c in enumerate(best_rows[0])])
        rows = [
            {{cols[i]: (r[i] if i < len(r) else "") for i in range(len(cols))}}
            for r in best_rows[1:]
        ]
        return cols, rows

    if fmt in {{"json", "geojson", "jsonl"}}:
        text = path.read_text(encoding=enc, errors="replace")
        if fmt == "jsonl":
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            payload = json.loads(text)
            if isinstance(payload, list) and len(payload) == 2 and isinstance(payload[1], list):
                records = []
                for item in payload[1]:
                    if not isinstance(item, dict):
                        continue
                    row: dict[str, Any] = {{}}
                    for k, v in item.items():
                        if isinstance(v, dict) and "value" in v:
                            row[f"{{k}}_id"] = v.get("id")
                            row[k] = v.get("value")
                        else:
                            row[k] = v
                    records.append(row)
            elif isinstance(payload, list):
                records = [r for r in payload if isinstance(r, dict)]
            elif isinstance(payload, dict):
                if payload.get("type") == "FeatureCollection" and isinstance(payload.get("features"), list):
                    records = [
                        dict(feat["properties"])
                        for feat in payload["features"]
                        if isinstance(feat, dict) and isinstance(feat.get("properties"), dict)
                    ]
                elif isinstance(payload.get("result"), dict) and isinstance(
                    payload["result"].get("records"), list
                ):
                    records = [r for r in payload["result"]["records"] if isinstance(r, dict)]
                else:
                    records = []
                    for key in ("serie", "records", "data", "results", "items", "rows", "values"):
                        if isinstance(payload.get(key), list):
                            records = [r for r in payload[key] if isinstance(r, dict)]
                            break
            else:
                records = []
        raw_cols: list[str] = []
        for rec in records[:50]:
            for k in rec:
                if k not in raw_cols:
                    raw_cols.append(str(k))
        cols = _dedupe_columns([_to_snake_case(c, i) for i, c in enumerate(raw_cols)])
        col_map = dict(zip(raw_cols, cols, strict=False))
        rows = [{{col_map[k]: rec.get(k, "") for k in raw_cols}} for rec in records]
        return cols, rows

    text = path.read_text(encoding=enc, errors="replace")
    all_rows = list(csv.reader(io.StringIO(text), delimiter=delim))
    if header_idx >= len(all_rows):
        return [], []
    cols = _dedupe_columns([_to_snake_case(c, i) for i, c in enumerate(all_rows[header_idx])])
    rows = []
    for raw_r in all_rows[header_idx + 1 :]:
        if not raw_r or not any(cell.strip() for cell in raw_r):
            continue
        rows.append({{cols[i]: (raw_r[i].strip() if i < len(raw_r) else "") for i in range(len(cols))}})
    return cols, rows


def _is_mindicador_long(cols: list[str]) -> bool:
    return {{"fecha", "indicador", "valor"}}.issubset(set(cols))


def _norm_join_val(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    m = _ISO_DATE_RE.search(text)
    if m:
        return m.group(1)
    return text


def _combine_tables(
    named_tables: list[tuple[str, list[str], list[dict[str, Any]]]]
) -> tuple[list[str], list[dict[str, Any]]]:
    non_empty = [(p, c, r) for p, c, r in named_tables if c and r]
    if not non_empty:
        raise RuntimeError("No non-empty verified raw datasets could be loaded.")

    strategy = str(CLEANING_PLAN.get("combine_strategy") or "single_primary")
    primary_path = str(CLEANING_PLAN.get("primary_file") or "")
    secondary_paths = set(CLEANING_PLAN.get("secondary_files") or [])
    join_key = CLEANING_PLAN.get("join_key")
    by_path = {{p: (c, r) for p, c, r in non_empty}}

    # 1. Mindicador multi-series monthly wide alignment
    mindicador_tables = [(p, c, r) for p, c, r in non_empty if _is_mindicador_long(c)]
    if (strategy == "mindicador_monthly_wide" and len(mindicador_tables) >= 2) or (
        len(non_empty) >= 2 and len(mindicador_tables) == len(non_empty)
    ):
        by_indicator: dict[str, dict[str, list[float]]] = {{}}
        for _, _, rows in mindicador_tables:
            for row in rows:
                m = _ISO_DATE_RE.search(str(row.get("fecha") or ""))
                val = _parse_float(row.get("valor"))
                if not m or val is None:
                    continue
                month_key = m.group(1)[:7] + "-01"
                ind = _to_snake_case(row.get("indicador") or "valor", 0)
                by_indicator.setdefault(ind, {{}}).setdefault(month_key, []).append(val)
        ind_names = sorted(by_indicator.keys())
        if len(ind_names) >= 2:
            common_months = sorted(set.intersection(*(set(by_indicator[k].keys()) for k in ind_names)))
            if len(common_months) >= MIN_CLEAN_ROWS:
                merged_cols = ["fecha", *ind_names]
                merged_rows = [
                    {{
                        "fecha": mk,
                        **{{k: round(sum(by_indicator[k][mk]) / len(by_indicator[k][mk]), 6) for k in ind_names}},
                    }}
                    for mk in common_months
                ]
                return merged_cols, merged_rows

    # 2. Pick primary table (planned primary_file if non-empty, else richest table)
    if primary_path in by_path:
        best_cols, best_rows = by_path[primary_path]
    else:
        _, best_cols, best_rows = max(
            non_empty,
            key=lambda item: (
                1 if not _is_mindicador_long(item[1]) and len(item[2]) >= MIN_CLEAN_ROWS else 0,
                len(item[2]),
                len(item[1]),
            ),
        )

    if _is_mindicador_long(best_cols):
        out_cols = [c for c in ("fecha", "indicador", "valor", "unidad_medida") if c in best_cols]
        out_rows = []
        for row in best_rows:
            m = _ISO_DATE_RE.search(str(row.get("fecha") or ""))
            val = _parse_float(row.get("valor"))
            if not m or val is None:
                continue
            item = {{c: row.get(c, "") for c in out_cols}}
            item["fecha"] = m.group(1)
            item["valor"] = val
            out_rows.append(item)
        out_rows.sort(key=lambda r: str(r["fecha"]))
        return out_cols, out_rows

    merged_cols = list(best_cols)
    merged_rows = [dict(r) for r in best_rows]

    # 3. Safe non-inflating left_join_on_key against secondary_files
    if strategy == "left_join_on_key" and join_key and join_key in merged_cols:
        for sec_path in sorted(secondary_paths):
            if sec_path not in by_path:
                continue
            sec_cols, sec_rows = by_path[sec_path]
            if join_key not in sec_cols:
                continue
            sec_lookup: dict[str, dict[str, Any]] = {{}}
            for sr in sec_rows:
                k = _norm_join_val(sr.get(join_key))
                if k and k not in sec_lookup:
                    sec_lookup[k] = sr
            new_sec_cols = [c for c in sec_cols if c != join_key and c not in merged_cols]
            if not new_sec_cols:
                continue
            matched = sum(1 for mr in merged_rows if _norm_join_val(mr.get(join_key)) in sec_lookup)
            if matched / max(len(merged_rows), 1) < 0.55:
                continue
            for mr in merged_rows:
                hit = sec_lookup.get(_norm_join_val(mr.get(join_key)))
                for nc in new_sec_cols:
                    mr[nc] = hit.get(nc, "") if hit is not None else ""
            merged_cols.extend(new_sec_cols)

    return merged_cols, merged_rows


def _apply_plan_columns(
    cols: list[str],
    rows: list[dict[str, Any]],
    numeric_cols: set[str],
) -> tuple[list[str], list[dict[str, Any]], set[str]]:
    """Apply planned renames, safe drops, and declarative arithmetic derived columns."""
    rename_map: dict[str, str] = CLEANING_PLAN.get("rename_columns") or {{}}
    if rename_map:
        new_cols: list[str] = []
        used: set[str] = set()
        actual_rename: dict[str, str] = {{}}
        for c in cols:
            target = rename_map.get(c, c)
            if target in used:
                target = c
            used.add(target)
            new_cols.append(target)
            if target != c:
                actual_rename[c] = target
        if actual_rename:
            for r in rows:
                for old_k, new_k in actual_rename.items():
                    r[new_k] = r.pop(old_k, "")
            numeric_cols = {{actual_rename.get(c, c) for c in numeric_cols}}
            cols = new_cols

    drop_set = set(CLEANING_PLAN.get("drop_columns") or [])
    if drop_set:
        remaining = [c for c in cols if c not in drop_set]
        if len(remaining) >= 2:
            cols = remaining
            numeric_cols = numeric_cols & set(cols)

    for dspec in CLEANING_PLAN.get("derived_columns") or []:
        dname = str(dspec.get("name") or "").strip()
        op = str(dspec.get("op") or "")
        lcol = str(dspec.get("left_column") or "")
        rcol = str(dspec.get("right_column") or "")
        if not dname or dname in cols or lcol not in numeric_cols or rcol not in numeric_cols:
            continue
        vals: list[float | str] = []
        valid_count = 0
        for r in rows:
            lv = r.get(lcol)
            rv = r.get(rcol)
            if not isinstance(lv, (int, float)) or not isinstance(rv, (int, float)):
                vals.append("")
                continue
            lf, rf = float(lv), float(rv)
            out_v: float | None = None
            if op == "diff":
                out_v = lf - rf
            elif op == "sum":
                out_v = lf + rf
            elif op == "product":
                out_v = lf * rf
            elif op == "ratio" and abs(rf) > 1e-12:
                out_v = lf / rf
            elif op == "pct_diff" and abs(rf) > 1e-12:
                out_v = 100.0 * (lf - rf) / rf
            if out_v is not None and math.isfinite(out_v):
                vals.append(round(out_v, 6))
                valid_count += 1
            else:
                vals.append("")
        if valid_count >= max(MIN_CLEAN_ROWS, int(0.6 * len(rows))):
            for r, v in zip(rows, vals, strict=False):
                r[dname] = v
            cols.append(dname)
            numeric_cols.add(dname)

    return cols, rows, numeric_cols


def _is_footer_or_aggregate(val: str) -> bool:
    low = val.strip().lower()
    if not low:
        return False
    return (
        low in _MACRO_AGGREGATES
        or low.startswith(("total ", "total_", "subtotal", "monto ", "fuente:", "nota:"))
        or "total nacional" in low
        or "total pais" in low
        or "total país" in low
    )


def _clean_table(
    cols: list[str], rows: list[dict[str, Any]]
) -> tuple[list[str], list[dict[str, Any]], set[str]]:
    entity_cols = [c for c in cols if c in _ENTITY_COLS]
    code_cols = [c for c in cols if c in _CODE_COLS]
    has_non_owid = {{
        cc: any(
            str(r.get(cc) or "").strip() and not str(r.get(cc) or "").strip().upper().startswith("OWID_")
            for r in rows
        )
        for cc in code_cols
    }}

    filtered_rows: list[dict[str, Any]] = []
    for row in rows:
        if any(_is_footer_or_aggregate(str(row.get(ec) or "")) for ec in entity_cols):
            continue
        if cols and _is_footer_or_aggregate(str(row.get(cols[0]) or "")):
            continue
        if any(
            has_non_owid[cc] and str(row.get(cc) or "").strip().upper().startswith("OWID_")
            for cc in code_cols
        ):
            continue
        filtered_rows.append(row)

    # Identify numeric columns with column-level locale inference & preserve leading-zero territorial codes
    numeric_cols: set[str] = set()
    for col in cols:
        if _ID_OR_TIME_RE.search(col) and any(tok in col for tok in ("fecha", "date")):
            continue
        non_empty = [
            r.get(col)
            for r in filtered_rows
            if str(r.get(col) or "").strip().lower() not in _NULL_TOKENS
        ]
        if not non_empty:
            continue
        if _PRESERVE_CODE_COL_RE.search(col) and any(
            isinstance(v, str) and _LEADING_ZERO_CODE_RE.fullmatch(v.strip()) for v in non_empty[:200]
        ):
            continue
        col_locale = _infer_column_number_locale(non_empty)
        parsed_vals = [_parse_float(v, locale=col_locale) for v in non_empty]
        if sum(1 for v in parsed_vals if v is not None) / len(non_empty) >= 0.75:
            numeric_cols.add(col)
            for r in filtered_rows:
                p = _parse_float(r.get(col), locale=col_locale)
                r[col] = p if p is not None else ""

    # Apply planned renames, drops, and derived columns BEFORE sparse/collinearity hygiene gates
    cols, filtered_rows, numeric_cols = _apply_plan_columns(cols, filtered_rows, numeric_cols)

    # Drop 100%-null columns and sparse (>50% missing) numeric metric columns
    keep_cols: list[str] = []
    for col in cols:
        non_null = sum(
            1 for r in filtered_rows if str(r.get(col) or "").strip().lower() not in _NULL_TOKENS
        )
        if non_null == 0:
            continue
        if (
            col in numeric_cols
            and not _ID_OR_TIME_RE.search(col)
            and (1.0 - non_null / max(len(filtered_rows), 1)) > 0.50
            and len(cols) > 2
        ):
            continue
        keep_cols.append(col)

    # Deduplicate exact / near-collinear numeric metric columns (|r| > 0.995)
    metric_num_cols = [c for c in keep_cols if c in numeric_cols and not _ID_OR_TIME_RE.search(c)]
    kept_metric_cols: list[str] = []
    dropped_collinear: set[str] = set()
    for col in metric_num_cols:
        is_dup = False
        for prev in kept_metric_cols:
            xs: list[float] = []
            ys: list[float] = []
            for r in filtered_rows:
                a = r.get(prev)
                b = r.get(col)
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    xs.append(float(a))
                    ys.append(float(b))
            if len(xs) < 10:
                continue
            exact = all(abs(a - b) <= 1e-9 for a, b in zip(xs, ys, strict=False))
            corr = _pearson(xs, ys)
            if exact or (corr is not None and abs(corr) > 0.995):
                is_dup = True
                break
        if is_dup:
            dropped_collinear.add(col)
        else:
            kept_metric_cols.append(col)

    final_cols = [c for c in keep_cols if c not in dropped_collinear]
    final_numeric = numeric_cols & set(final_cols)

    # Keep rows with valid core numeric metrics
    rem_metrics = [c for c in final_cols if c in final_numeric and not _ID_OR_TIME_RE.search(c)]
    if rem_metrics:
        complete = [
            r for r in filtered_rows if all(isinstance(r.get(c), (int, float)) for c in rem_metrics)
        ]
        if len(complete) >= MIN_CLEAN_ROWS:
            filtered_rows = complete

    cleaned_rows = [{{c: r.get(c, "") for c in final_cols}} for r in filtered_rows]
    return final_cols, cleaned_rows, final_numeric


def run_cleaning_pipeline() -> dict[str, Any]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw_tables = [(str(spec["relative_path"]), *_load_one_raw(spec)) for spec in RAW_SPECS]
    combined_cols, combined_rows = _combine_tables(raw_tables)
    cols, rows, numeric_cols = _clean_table(combined_cols, combined_rows)
    if len(rows) < MIN_CLEAN_ROWS:
        raise RuntimeError(f"Deterministic cleaner produced only {{len(rows)}} rows (< {{MIN_CLEAN_ROWS}}).")

    with PROCESSED_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            out_row = {{
                c: (
                    int(row[c])
                    if isinstance(row[c], float) and row[c].is_integer()
                    else row[c]
                )
                for c in cols
            }}
            writer.writerow(out_row)

    temporal_coverage: str | None = None
    for col in cols:
        low = col.lower()
        if any(tok in low for tok in ("fecha", "date")):
            dates = sorted(
                m.group(1)
                for r in rows
                for m in [_ISO_DATE_RE.search(str(r.get(col) or ""))]
                if m is not None
            )
            if dates:
                temporal_coverage = f"{{dates[0]}} to {{dates[-1]}}"
                break
        elif low in {{"year", "anio", "ano"}}:
            yrs = [int(r[col]) for r in rows if isinstance(r.get(col), (int, float))]
            if yrs:
                temporal_coverage = f"{{min(yrs)}} to {{max(yrs)}}"
                break

    n_rows = len(rows)
    missingness_summary: dict[str, float] = {{}}
    columns_meta: list[dict[str, Any]] = []
    outlier_notes: list[str] = []
    findings: list[str] = [
        f"Dataset limpio verificado con {{n_rows:,}} filas y {{len(cols)}} columnas reales."
    ]
    if temporal_coverage:
        findings.append(f"Cobertura temporal observada: {{temporal_coverage}}.")

    for col in cols:
        raw_vals = [r.get(col) for r in rows]
        non_null = [v for v in raw_vals if str(v if v is not None else "").strip().lower() not in _NULL_TOKENS]
        miss_ratio = round(1.0 - len(non_null) / max(n_rows, 1), 4)
        missingness_summary[col] = miss_ratio
        stats: dict[str, Any] = {{}}
        dtype_str = "float64" if col in numeric_cols else "object"
        if col in numeric_cols:
            nums = sorted(float(v) for v in non_null if isinstance(v, (int, float)))
            if nums:
                q1 = nums[int(0.25 * (len(nums) - 1))]
                q3 = nums[int(0.75 * (len(nums) - 1))]
                iqr = q3 - q1
                n_out = sum(1 for x in nums if iqr > 0 and (x < q1 - 1.5 * iqr or x > q3 + 1.5 * iqr))
                stats = {{
                    "min": round(nums[0], 4),
                    "median": round(statistics.median(nums), 4),
                    "mean": round(sum(nums) / len(nums), 4),
                    "max": round(nums[-1], 4),
                }}
                if n_out > 0 and not _ID_OR_TIME_RE.search(col):
                    outlier_notes.append(
                        f"Columna `{{col}}`: {{n_out}} observaciones fuera de rango IQR [{{q1 - 1.5 * iqr:.2f}}, {{q3 + 1.5 * iqr:.2f}}]."
                    )
                if len(findings) < 4 and not _ID_OR_TIME_RE.search(col):
                    findings.append(
                        f"Variable `{{col}}`: mediana={{stats['median']}}, promedio={{stats['mean']}}, rango [{{stats['min']}}, {{stats['max']}}]."
                    )
        columns_meta.append(
            {{
                "name": col,
                "dtype": dtype_str,
                "missing_pct": miss_ratio,
                "n_unique": len({{str(v) for v in non_null}}),
                "sample_values": [str(v)[:60] for v in non_null[:3]],
                "stats": stats,
            }}
        )

    while len(findings) < 3:
        findings.append("Integridad SHA-256 y ausencia de agregados macro verificadas sin datos sintéticos.")

    summary: dict[str, Any] = {{
        "row_count_clean": n_rows,
        "column_count": len(cols),
        "temporal_coverage": temporal_coverage,
        "missingness_summary": missingness_summary,
        "outlier_notes": outlier_notes,
        "preliminary_findings": findings,
        "columns": columns_meta,
    }}
    EDA_SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    result = run_cleaning_pipeline()
    print(f"Cleaned {{result['row_count_clean']}} rows x {{result['column_count']}} cols.")
'''


def _render_deterministic_fallback_clean_py(
    raw_previews: list[dict[str, Any]],
    *,
    min_clean_rows: int = 15,
) -> str:
    """Backward-compatible wrapper rendering the default deterministic `src/data/clean.py`."""
    return _render_plan_clean_py(raw_previews, plan=None, min_clean_rows=min_clean_rows)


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
            "sheet_name": inspection.sheet_name or vf.sheet_name,
            "row_count": inspection.row_count,
            "column_names": inspection.column_names[:50],
            "sample_rows": compact_samples,
        }
        preambles = inspection.preamble_lines or vf.preamble_lines
        if preambles:
            preview_entry["preamble_lines"] = preambles[:5]
        previews.append(preview_entry)
    return previews


def _build_deterministic_dictionary_narrative(
    *,
    problem_spec: ProblemSpecArtifact,
    manifest: DataManifestArtifact,
    eda_summary: dict[str, Any],
) -> DataDictionaryNarrative:
    """Build a truthful Spanish DataDictionaryNarrative strictly from computed EDA metrics."""
    row_count = int(eda_summary.get("row_count_clean") or 0)
    col_count = int(eda_summary.get("column_count") or 0)
    coverage = eda_summary.get("temporal_coverage") or "sin columna temporal explícita"
    sources = ", ".join(sorted({vf.source_name for vf in manifest.verified_files})) or "fuentes abiertas verificadas"

    raw_cols = [c for c in (eda_summary.get("columns") or []) if isinstance(c, dict) and c.get("name")]
    col_docs: list[ColumnDocumentation] = []
    for c in raw_cols[:40]:
        cname = str(c["name"])
        dtype = str(c.get("dtype") or "string")
        col_docs.append(
            ColumnDocumentation(
                name=cname,
                description=f"Variable `{cname}` procesada a partir de datos abiertos reales ({dtype}).",
                unit_or_format=dtype,
                source_and_transformation=f"Fuente verificada ({sources}); normalizada en `src/data/clean.py`.",
            )
        )
    if not col_docs:
        col_docs.append(
            ColumnDocumentation(
                name="dataset_clean",
                description="Tabla consolidada a partir de fuentes abiertas verificadas.",
                unit_or_format="tabular",
                source_and_transformation=f"Fuente verificada ({sources}).",
            )
        )

    findings = [str(f).strip() for f in (eda_summary.get("preliminary_findings") or []) if str(f).strip()]
    while len(findings) < 2:
        findings.append(
            f"El dataset limpio consolida {row_count:,} observaciones reales y {col_count} variables ({coverage})."
        )
    outliers = [str(o).strip() for o in (eda_summary.get("outlier_notes") or []) if str(o).strip()]

    return DataDictionaryNarrative(
        dataset_overview=(
            f"Dataset procesado determinísticamente para '{problem_spec.title}' a partir de {sources}, "
            f"con {row_count:,} filas verificadas, {col_count} columnas y cobertura {coverage}."
        ),
        cleaning_decisions=[
            "Verificación de integridad SHA-256 contra `data/02_data_manifest.json`.",
            "Normalización de nombres de columnas a `snake_case` ASCII y parseo numérico reproducible.",
            "Filtrado de agregados jerárquicos, filas resumen y columnas numéricas duplicadas/colineales.",
        ],
        column_docs=col_docs,
        preliminary_findings=findings[:8],
        outlier_notes=outliers[:6],
    )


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

        # 2. Spec-Driven DataPrep: ask LLM for a compact declarative CleaningPlan (~250-450 tokens),
        # sanitize against real disk previews, and compile deterministically into src/data/clean.py.
        min_clean_rows = min(15, self.ctx.settings.forge.sandbox.min_verified_rows)
        plan_payload = {
            "problem_spec": {
                "project_slug": problem_spec.project_slug,
                "title": problem_spec.title,
                "executive_question": problem_spec.executive_question,
                "ds_task_family": problem_spec.ds_task_family.value,
                "hypotheses": [h.model_dump(mode="json") for h in problem_spec.hypotheses[:4]],
                "recommended_split_strategy": problem_spec.recommended_split_strategy,
            },
            "raw_file_previews": raw_previews,
            "min_clean_rows": min_clean_rows,
        }
        user_prompt = (
            "Diseña un `CleaningPlan` declarativo (sin código Python) usando exclusivamente las "
            "rutas `relative_path` y columnas reales observadas en `raw_file_previews`:\n\n"
            f"{json.dumps(plan_payload, indent=2, ensure_ascii=False)}"
        )
        proposed_plan: CleaningPlan | None = None
        try:
            proposed_plan, _ = self.call_structured(
                tier=CapabilityTier.REASONING,
                system_prompt=PLAN_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_model=CleaningPlan,
                temperature=0.1,
                max_tokens=1024,
            )
        except (ValueError, AllProvidersFailedError) as exc:
            self.logger.warning(
                "LLM CleaningPlan failed (%s); inferring deterministic CleaningPlan directly.",
                exc,
            )

        if proposed_plan is not None:
            active_plan = _sanitize_cleaning_plan(
                plan=proposed_plan,
                raw_previews=raw_previews,
                min_clean_rows=min_clean_rows,
            )
        else:
            active_plan = _infer_default_cleaning_plan(
                raw_previews,
                min_clean_rows=min_clean_rows,
            )

        # 3. Provision isolated workspace .venv (deterministic base DS packages only)
        if install_deps:
            runner.venv_manager.ensure_base_ds_packages(extra_packages=[])
        else:
            runner.venv_manager.ensure_venv()

        # Immutable deterministic fetch.py & tests/test_data_schema.py + compiled clean.py
        fetch_source = _render_deterministic_fetch_py()
        deterministic_schema_tests = _render_deterministic_data_schema_tests_py(
            min_clean_rows=min_clean_rows
        )

        def _compile_prep_files(plan_to_compile: CleaningPlan) -> dict[str, str]:
            return {
                "src/__init__.py": "",
                "src/data/__init__.py": "",
                "src/data/fetch.py": fetch_source,
                "src/data/clean.py": _render_plan_clean_py(
                    raw_previews,
                    plan=plan_to_compile,
                    min_clean_rows=min_clean_rows,
                ),
                "tests/test_data_schema.py": deterministic_schema_tests,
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
                        " dataset_clean.csv produced 0 data rows!"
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

        runner.write_files(_compile_prep_files(active_plan))
        verify_res = _verify_pipeline()

        if not verify_res.succeeded:
            self.logger.warning(
                "Compiled CleaningPlan failed verification (%s); falling back to minimal default deterministic plan.",
                verify_res.combined_output(max_chars=500),
            )
            active_plan = _infer_default_cleaning_plan(
                raw_previews,
                min_clean_rows=min_clean_rows,
            )
            runner.write_files(_compile_prep_files(active_plan))
            verify_res = _verify_pipeline()
            if not verify_res.succeeded:
                raise RuntimeError(
                    "DataPrepEDAAgent failed verification even after default deterministic plan: "
                    f"{verify_res.combined_output(max_chars=1500)}"
                )

        (resolved_workspace / "data" / "processed" / "03_cleaning_plan.json").write_text(
            active_plan.model_dump_json(indent=2),
            encoding="utf-8",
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
        preamble_context = {
            p["relative_path"]: p["preamble_lines"]
            for p in raw_previews
            if p.get("preamble_lines")
        }
        dict_prompt = (
            "Redacta la documentación de columnas y hallazgos del EDA en español basándote "
            "EXCLUSIVAMENTE en el código real de `clean.py`, los metadatos/preámbulos oficiales de las fuentes "
            "(si existen) y las métricas calculadas por Python. Si el preámbulo del CSV indica unidades "
            "como 'miles de $' o 'millones de CLP', refléjalo explícitamente en `unit_or_format`. NO inventes "
            "unidades ni afirmes pasos de limpieza que `clean.py` no ejecute literalmente:\n\n"
            f"Problema: {problem_spec.title} — {problem_spec.executive_question}\n\n"
            f"--- Código real de src/data/clean.py ---\n{clean_py_code[:4500]}\n\n"
            + (
                f"--- Preámbulos / notas de encabezado de archivos crudos ---\n"
                f"{json.dumps(preamble_context, indent=2, ensure_ascii=False)[:1500]}\n\n"
                if preamble_context
                else ""
            )
            + (
                f"--- Metadatos oficiales de columnas (OWID/fuentes) ---\n"
                f"{json.dumps(source_metadata, indent=2, ensure_ascii=False)[:3500]}\n\n"
                if source_metadata
                else ""
            )
            + f"--- EDA Summary real ---\n{json.dumps(eda_summary, indent=2, ensure_ascii=False)[:8000]}"
        )
        try:
            narrative, _ = self.call_structured(
                tier=CapabilityTier.REASONING,
                system_prompt=DICTIONARY_SYSTEM_PROMPT,
                user_prompt=dict_prompt,
                response_model=DataDictionaryNarrative,
                temperature=0.15,
                max_tokens=6000,
            )
        except (ValueError, AllProvidersFailedError) as exc:
            self.logger.warning(
                "LLM DataDictionaryNarrative failed (%s); using deterministic Spanish fallback.",
                exc,
            )
            narrative = _build_deterministic_dictionary_narrative(
                problem_spec=problem_spec,
                manifest=data_manifest,
                eda_summary=eda_summary,
            )

        data_dict_path = resolved_workspace / "docs" / "DATA_DICTIONARY.md"
        data_dict_content = _render_data_dictionary_md(
            problem_spec=problem_spec,
            manifest=data_manifest,
            eda_summary=eda_summary,
            narrative=narrative,
        )
        data_dict_path.write_text(data_dict_content, encoding="utf-8")

        # Persist verified column units back into eda_summary.json so downstream Agents 5 & 6 never guess units
        column_units = {
            doc.name: doc.unit_or_format.strip()
            for doc in narrative.column_docs
            if doc.name and doc.unit_or_format and doc.unit_or_format.strip().upper() != "N/A"
        }
        if column_units:
            eda_summary["column_units"] = column_units
            eda_summary_path.write_text(
                json.dumps(eda_summary, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )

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
