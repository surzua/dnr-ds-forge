"""Gate 2.5: Deterministic Data-to-Question Semantic Alignment evaluator.

Prevents the "Analytical Frankenstein" failure mode where a problem spec promises
Chilean communal/distributor analysis (e.g. storm power outages by comuna) while
Agent 2 downloads a global country-panel dataset with only 2 outdated Chile rows.
"""

from __future__ import annotations

import csv
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dnr_ds_forge.contracts.dnr_models import DNRHistoryEntry
from dnr_ds_forge.contracts.pipeline_contracts import (
    DataAlignmentDecision,
    DataAlignmentReport,
    DataGrain,
    DataManifestArtifact,
    ProblemSpecArtifact,
    VerifiedDataFile,
)
from dnr_ds_forge.tools.http_data_inspector import (
    detect_csv_header_row,
    sniff_csv_delimiter,
)

CHILE_SCOPE_RE = re.compile(
    r"\b(?:chile|chilen[oa]s?|comuna[ls]?|regi[oó]n(?:es|al)?|santiago|valpara[ií]so|"
    r"biob[ií]o|araucan[ií]a|sec|minsal|sii|sernac|cmf|afp|fonasa|isapre|uf|utm|imacec|"
    r"minvu|mop|ine|deis|subdere|sinim|cne|sinca)\b",
    re.IGNORECASE,
)

SUBNATIONAL_CHILE_PROMISE_RE = re.compile(
    r"\b(?:comuna[ls]?|municipio[s]?|municipal(?:es)?|distribuidora[s]?|barrio[s]?|"
    r"vecino[s]?|regi[oó]n(?:es|al)?|provinci(?:a|as|al))\b",
    re.IGNORECASE,
)

# Sectoral / policy domains that CANNOT be answered using ONLY generic mindicador.cl macro series (UF/TPM/IPC/UTM)
SECTORAL_NON_MACRO_TARGET_RE = re.compile(
    r"\b(?:vivienda[s]?|inmobiliari[oa]s?|arriendo[s]?|hipotecari[oa]s?|dividendo[s]?|"
    r"subsidio[s]?|bono[s]?|aporte\s+familiar|beneficiario[s]?|cobertura|exclusi[oó]n|"
    r"exenci[oó]n|iva|tributari[oa]s?|isapre[s]?|fonasa|hospital(?:es)?|salud|"
    r"colegio[s]?|universidad(?:es)?|educaci[oó]n|delincuencia|homicidio[s]?|seguridad|"
    r"transporte|metro|cortes?\s+de\s+luz|apag[oó]n|apagones|distribuidora[s]?|"
    r"tarifa[s]?\s+el[eé]ctrica[s]?|sequ[ií]a|incendio[s]?|pension(?:es)?|afp)\b",
    re.IGNORECASE,
)

# Topics whose primary analytical target genuinely IS Chilean macroeconomics (allowlist for mindicador-only runs)
PURE_MACRO_TOPIC_RE = re.compile(
    r"\b(?:inflaci[oó]n|ipc|tpm|pol[ií]tica\s+monetaria|banco\s+central|tipo\s+de\s+cambio|"
    r"d[oó]lar(?:\s+observado)?|euro|imacec|desempleo|cesant[ií]a|libra\s+de\s+cobre|cobre|"
    r"recesi[oó]n|actividad\s+econ[oó]mica|unidad\s+de\s+fomento|uf\b|utm\b)\b",
    re.IGNORECASE,
)

# Personal / individual rule-checker promises that CANNOT be fulfilled by an aggregate static data explorer
PERSONAL_TOOL_PROMISE_RE = re.compile(
    r"\b(?:verificador(?:\s+de\s+cargas|\s+personal|\s+de\s+elegibilidad)?|"
    r"verificar\s+(?:a\s+tiempo\s+)?si\s+(?:sus|tus)\s+cargas|"
    r"calculadora\s+(?:personal|individual|de\s+elegibilidad|de\s+bono|de\s+beneficio|manual)|"
    r"simulador\s+(?:personal|individual|de\s+tr[aá]mite)|"
    r"cumplen\s+el\s+requisito\s+de\s+vigencia)\b",
    re.IGNORECASE,
)

CHILE_PORTALS = frozenset(
    {
        "datos_gob_cl",
        "mindicador_cl",
        "open_meteo_chile",
        "sinim_ine_chile",
        "cne_chile",
        "sinca_chile",
    }
)

GLOBAL_PANEL_PORTALS = frozenset({"owid", "world_bank", "hf_datasets"})

COMUNA_COL_TOKENS = ("comuna", "cod_comuna", "cut_comuna", "codigo_comuna", "municipio")
REGION_COL_TOKENS = ("region", "cod_region", "cut_region", "codigo_region", "nom_region")
ENTITY_COL_TOKENS = ("entity", "country", "country_name", "pais", "countryiso3code", "iso_code", "code")
COMPANY_OR_STATION_TOKENS = ("distribuidora", "empresa", "concesionaria", "estacion", "station", "establecimiento")
YEAR_OR_DATE_TOKENS = ("year", "anio", "ano", "fecha", "date", "periodo", "period")
GENERIC_TOKENS = frozenset(
    {
        "data",
        "dataset",
        "datos",
        "chile",
        "entity",
        "code",
        "year",
        "date",
        "fecha",
        "valor",
        "value",
        "id",
        "name",
        "nombre",
        "csv",
        "json",
        "xlsx",
        "raw",
        "table",
        "index",
        "owid",
        "world",
        "bank",
        "number",
        "total",
        "share",
        "rate",
        "para",
        "como",
        "sobre",
        "entre",
        "desde",
        "hasta",
        "cuanto",
        "quien",
        "cada",
        "este",
        "esta",
        "son",
        "con",
        "sin",
        "por",
        "del",
        "las",
        "los",
        "una",
        "uno",
        "que",
    }
)


def _normalize_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower().strip()).strip("_")


def _extract_tokens(text: str) -> set[str]:
    raw_tokens = re.findall(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ0-9]{4,}", text.lower())
    normalized: set[str] = set()
    trans = str.maketrans("áéíóúñ", "aeioun")
    for tok in raw_tokens:
        clean = tok.translate(trans)
        if clean not in GENERIC_TOKENS and not clean.isdigit():
            normalized.add(clean)
    return normalized


def _resolve_file_path(workspace_dir: Path, vf: VerifiedDataFile) -> Path | None:
    candidate = Path(vf.local_path)
    if candidate.is_file():
        return candidate
    rel_candidate = (workspace_dir / vf.local_path).resolve()
    if rel_candidate.is_file():
        return rel_candidate
    by_name = workspace_dir / "data" / "raw" / candidate.name
    if by_name.is_file():
        return by_name
    return None


def _parse_year(raw: Any) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    m = re.search(r"\b(19\d{2}|20\d{2})\b", text)
    if m:
        return int(m.group(1))
    return None


def _is_non_empty_metric(raw: Any) -> bool:
    if raw is None:
        return False
    text = str(raw).strip().lower()
    return text not in {"", "na", "n/a", "nan", "null", "none", "-"}


def _inspect_file_coverage(
    file_path: Path | None,
    vf: VerifiedDataFile,
) -> dict[str, Any]:
    """Deterministically inspect a verified file's grain, Chile rows, and latest year."""
    source_lower = vf.source_name.lower()
    url_lower = vf.source_url.lower()
    portal = source_lower.split(":", 1)[0].strip() if ":" in source_lower else ""

    norm_cols = [_normalize_col(c) for c in vf.column_names]
    has_comuna = any(any(tok == c or tok in c for tok in COMUNA_COL_TOKENS) for c in norm_cols)
    has_region = any(any(tok == c or tok in c for tok in REGION_COL_TOKENS) for c in norm_cols)
    has_company = any(any(tok in c for tok in COMPANY_OR_STATION_TOKENS) for c in norm_cols)
    has_entity = any(c in ENTITY_COL_TOKENS for c in norm_cols)

    is_chile_portal = (
        portal in CHILE_PORTALS
        or ".gob.cl" in url_lower
        or "mindicador.cl" in url_lower
        or "ine.cl" in url_lower
        or "cne.cl" in url_lower
        or "coordinador.cl" in url_lower
        or "sinca.mma.gob.cl" in url_lower
        or has_comuna
    )
    is_global_panel = (portal in GLOBAL_PANEL_PORTALS or has_entity) and not is_chile_portal

    if has_comuna:
        grain = DataGrain.COMUNA
    elif has_company and is_chile_portal:
        grain = DataGrain.EMPRESA_O_ESTACION
    elif has_region and is_chile_portal:
        grain = DataGrain.REGION
    elif portal == "mindicador_cl" or (
        is_chile_portal and any(c in {"fecha", "date"} for c in norm_cols) and any(c in {"valor", "value"} for c in norm_cols)
    ):
        grain = DataGrain.SERIE_MACRO_NACIONAL
    elif is_global_panel:
        grain = DataGrain.PAIS_ANIO
    else:
        grain = DataGrain.OTRO

    chile_rows = 0
    latest_year: int | None = None
    effective_rows = vf.row_count

    if file_path is not None and file_path.is_file():
        suffix = file_path.suffix.lower()
        if suffix in {".csv", ".tsv", ".txt"}:
            chile_rows, latest_year, effective_rows = _scan_csv_coverage(
                file_path,
                encoding=vf.encoding or "utf-8",
                is_chile_portal=is_chile_portal,
                is_global_panel=is_global_panel,
            )
        elif suffix == ".json":
            chile_rows, latest_year, effective_rows = _scan_json_coverage(
                file_path,
                is_chile_portal=is_chile_portal,
                is_global_panel=is_global_panel,
            )
        else:
            chile_rows = vf.row_count if is_chile_portal else 0
    else:
        chile_rows = vf.row_count if is_chile_portal else 0

    return {
        "portal": portal,
        "grain": grain,
        "is_chile_portal": is_chile_portal,
        "is_global_panel": is_global_panel,
        "chile_rows": chile_rows,
        "latest_year": latest_year,
        "effective_rows": effective_rows,
    }


def _scan_csv_coverage(
    file_path: Path,
    *,
    encoding: str,
    is_chile_portal: bool,
    is_global_panel: bool,
) -> tuple[int, int | None, int]:
    try:
        raw_text = file_path.read_text(encoding=encoding, errors="replace")
    except OSError:
        return (0, None, 0)

    sample = raw_text[:16384]
    delimiter = "\t" if file_path.suffix.lower() == ".tsv" else sniff_csv_delimiter(sample)
    all_rows = list(csv.reader(raw_text.splitlines(), delimiter=delimiter))
    if not all_rows:
        return (0, None, 0)
    header_idx = detect_csv_header_row(all_rows)
    if header_idx >= len(all_rows):
        return (0, None, 0)
    headers = [c.strip().lstrip("\ufeff") or f"col_{i}" for i, c in enumerate(all_rows[header_idx])]
    if not headers:
        return (0, None, 0)

    field_map = {f: _normalize_col(f) for f in headers if f}
    entity_cols = [f for f, nf in field_map.items() if nf in {"entity", "country", "country_name", "pais"}]
    code_cols = [f for f, nf in field_map.items() if nf in {"code", "iso_code", "countryiso3code"}]
    year_cols = [f for f, nf in field_map.items() if any(tok in nf for tok in YEAR_OR_DATE_TOKENS)]
    meta_cols = set(entity_cols) | set(code_cols) | set(year_cols)
    metric_cols = [f for f in field_map if f not in meta_cols]

    chile_rows = 0
    total_effective = 0
    latest_year: int | None = None

    for raw_row in all_rows[header_idx + 1 :]:
        if not raw_row or not any(cell.strip() for cell in raw_row):
            continue
        row = {headers[i]: (raw_row[i] if i < len(raw_row) else "") for i in range(len(headers))}
        has_metric = True if not metric_cols else any(_is_non_empty_metric(row.get(c)) for c in metric_cols)
        if not has_metric:
            continue
        total_effective += 1

        row_year: int | None = None
        for yc in year_cols:
            parsed = _parse_year(row.get(yc))
            if parsed is not None:
                row_year = parsed
                break

        if is_chile_portal:
            chile_rows += 1
            if row_year is not None and (latest_year is None or row_year > latest_year):
                latest_year = row_year
        elif is_global_panel:
            is_chl = False
            for ec in entity_cols:
                if str(row.get(ec, "")).strip().lower() == "chile":
                    is_chl = True
                    break
            if not is_chl:
                for cc in code_cols:
                    if str(row.get(cc, "")).strip().upper() == "CHL":
                        is_chl = True
                        break
            if is_chl:
                chile_rows += 1
                if row_year is not None and (latest_year is None or row_year > latest_year):
                    latest_year = row_year

    return chile_rows, latest_year, total_effective


def _scan_json_coverage(
    file_path: Path,
    *,
    is_chile_portal: bool,
    is_global_panel: bool,
) -> tuple[int, int | None, int]:
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return (0, None, 0)

    records: list[dict[str, Any]] = []
    # World Bank API v2 format: [meta, [records...]]
    if isinstance(payload, list) and len(payload) == 2 and isinstance(payload[1], list):
        records = [r for r in payload[1] if isinstance(r, dict)]
    elif isinstance(payload, list):
        records = [r for r in payload if isinstance(r, dict)]
    elif isinstance(payload, dict):
        for key in ("serie", "records", "data", "results"):
            if isinstance(payload.get(key), list):
                records = [r for r in payload[key] if isinstance(r, dict)]
                break

    chile_rows = 0
    total_effective = 0
    latest_year: int | None = None

    for rec in records:
        val = rec.get("value", rec.get("valor"))
        if ("value" in rec or "valor" in rec) and not _is_non_empty_metric(val):
            continue
        total_effective += 1
        row_year = _parse_year(rec.get("date") or rec.get("year") or rec.get("fecha"))

        if is_chile_portal:
            chile_rows += 1
            if row_year is not None and (latest_year is None or row_year > latest_year):
                latest_year = row_year
        elif is_global_panel:
            country_obj = rec.get("country")
            country_name = (
                str(country_obj.get("value", "")).strip().lower()
                if isinstance(country_obj, dict)
                else str(country_obj or rec.get("entity", "")).strip().lower()
            )
            iso_code = str(rec.get("countryiso3code") or rec.get("code") or "").strip().upper()
            if country_name == "chile" or iso_code == "CHL":
                chile_rows += 1
                if row_year is not None and (latest_year is None or row_year > latest_year):
                    latest_year = row_year

    return chile_rows, latest_year, total_effective


def evaluate_data_question_alignment(
    *,
    workspace_dir: Path,
    problem_spec: ProblemSpecArtifact,
    data_manifest: DataManifestArtifact,
    dnr_entry: DNRHistoryEntry | None = None,
    min_chile_rows_global: int = 10,
    min_primary_chile_rows: int = 5,
    max_stale_years: int = 10,
    reference_year: int | None = None,
) -> DataAlignmentReport:
    """Gate 2.5: Verify semantic, geographic, and grain alignment between problem spec and downloaded files."""
    current_year = reference_year or datetime.now(UTC).year

    spec_text = " ".join(
        [
            problem_spec.title,
            problem_spec.executive_question,
            problem_spec.community_value_proposition,
            " ".join(problem_spec.data_requirements),
            " ".join(h.statement for h in problem_spec.hypotheses),
            dnr_entry.topic if dnr_entry else "",
        ]
    )
    market_scope = (dnr_entry.market_scope or "").strip().upper() if dnr_entry else ""
    is_chile_scoped = market_scope == "CL" or bool(CHILE_SCOPE_RE.search(spec_text))
    promises_subnational = bool(SUBNATIONAL_CHILE_PROMISE_RE.search(spec_text))

    if not data_manifest.verified_files:
        return DataAlignmentReport(
            decision=DataAlignmentDecision.UNVIABLE_DOMAIN_MISMATCH,
            detected_grain=DataGrain.OTRO,
            is_chile_scoped_request=is_chile_scoped,
            chile_row_count=0,
            total_effective_rows=0,
            reasons=["No hay archivos verificados en 02_data_manifest.json."],
        )

    file_infos: list[dict[str, Any]] = []
    data_text_parts: list[str] = []
    for vf in data_manifest.verified_files:
        resolved_path = _resolve_file_path(workspace_dir, vf)
        info = _inspect_file_coverage(resolved_path, vf)
        info["vf"] = vf
        file_infos.append(info)
        data_text_parts.extend([vf.source_name, Path(vf.local_path).stem, " ".join(vf.column_names)])

    # Aggregate coverage metrics
    total_effective_rows = sum(int(fi["effective_rows"]) for fi in file_infos)
    chile_rows_per_file = [int(fi["chile_rows"]) for fi in file_infos]
    total_chile_rows = sum(chile_rows_per_file)
    primary_chile_rows = chile_rows_per_file[0] if chile_rows_per_file else 0
    latest_years = [int(fi["latest_year"]) for fi in file_infos if fi["latest_year"] is not None]
    chile_latest_year = max(latest_years) if latest_years else None
    primary_latest_year = file_infos[0]["latest_year"] if file_infos else None

    # Determine dominant detected grain (finest Chilean grain if any Chilean file exists, else global)
    grain_priority = [
        DataGrain.COMUNA,
        DataGrain.EMPRESA_O_ESTACION,
        DataGrain.REGION,
        DataGrain.SERIE_MACRO_NACIONAL,
        DataGrain.PAIS_ANIO,
        DataGrain.OTRO,
    ]
    present_grains = {fi["grain"] for fi in file_infos}
    detected_grain = next((g for g in grain_priority if g in present_grains), DataGrain.OTRO)

    all_global_panels = all(fi["is_global_panel"] for fi in file_infos)
    has_any_chile_portal = any(fi["is_chile_portal"] for fi in file_infos)
    all_mindicador_only = all(
        "mindicador" in (fi["vf"].source_name.lower() + " " + fi["vf"].source_url.lower())
        for fi in file_infos
    )

    spec_tokens = _extract_tokens(spec_text)
    data_tokens = _extract_tokens(" ".join(data_text_parts))
    overlap = sorted(spec_tokens & data_tokens)

    reasons: list[str] = []

    # Rule 2.5: Macro-only allowlist guard — when 100% of verified datasets are generic
    # mindicador.cl series (UF/TPM/IPC/UTM), ONLY allow topics whose primary subject in the title
    # is genuinely macroeconomic (never sectoral social/policy topics like Bono Marzo, IVA vivienda,
    # cortes de luz, isapres, etc., where mindicador.cl alone creates an "Analytical Frankenstein").
    if all_mindicador_only:
        title_text = problem_spec.title or ""
        title_has_macro = bool(PURE_MACRO_TOPIC_RE.search(title_text))
        title_has_sectoral = bool(SECTORAL_NON_MACRO_TARGET_RE.search(title_text))
        question_has_sectoral = bool(
            SECTORAL_NON_MACRO_TARGET_RE.search(problem_spec.executive_question or "")
        )
        if not title_has_macro or title_has_sectoral or question_has_sectoral:
            reasons.append(
                "Todos los archivos verificados provienen exclusivamente de series macro genéricas "
                "de `mindicador.cl` (UF/TPM/IPC/UTM), sin ningún dataset sectorial real para el tema "
                f"'{title_text[:90]}'. Se rechaza para evitar un 'Frankenstein analítico' y saltar "
                "automáticamente al siguiente candidato."
            )
            return DataAlignmentReport(
                decision=DataAlignmentDecision.UNVIABLE_DOMAIN_MISMATCH,
                detected_grain=detected_grain,
                is_chile_scoped_request=is_chile_scoped,
                chile_row_count=total_chile_rows,
                total_effective_rows=total_effective_rows,
                chile_latest_year=chile_latest_year,
                domain_overlap_terms=overlap,
                reasons=reasons,
            )

    # Rule 1: Total effective rows floor
    if total_effective_rows < 15:
        reasons.append(
            f"Cobertura efectiva insuficiente ({total_effective_rows} filas no nulas < 15)."
        )
        return DataAlignmentReport(
            decision=DataAlignmentDecision.UNVIABLE_DOMAIN_MISMATCH,
            detected_grain=detected_grain,
            is_chile_scoped_request=is_chile_scoped,
            chile_row_count=total_chile_rows,
            total_effective_rows=total_effective_rows,
            chile_latest_year=chile_latest_year,
            domain_overlap_terms=overlap,
            reasons=reasons,
        )

    # Rule 2: Chile-scoped request answered ONLY by sparse/outdated global country panels
    # (Exact guard against the `cortes-luz` failure: 2 Chile rows in 2006 & 2010 on OWID!)
    if is_chile_scoped and all_global_panels:
        primary_stale = (
            primary_latest_year is not None
            and (current_year - primary_latest_year) > max_stale_years
        )
        if primary_chile_rows < min_primary_chile_rows:
            reasons.append(
                f"El dataset principal global ({file_infos[0]['vf'].source_name}) solo tiene "
                f"{primary_chile_rows} filas válidas para Chile (< mínimo {min_primary_chile_rows})."
            )
        if total_chile_rows < min_chile_rows_global:
            reasons.append(
                f"Todos los datasets descargados son paneles globales y solo acumulan "
                f"{total_chile_rows} filas válidas para Chile (< mínimo {min_chile_rows_global})."
            )
        if primary_stale:
            reasons.append(
                f"El dato más reciente de Chile en el dataset principal es {primary_latest_year} "
                f"(> {max_stale_years} años de rezago respecto a {current_year})."
            )
        if reasons:
            return DataAlignmentReport(
                decision=DataAlignmentDecision.UNVIABLE_DOMAIN_MISMATCH,
                detected_grain=detected_grain,
                is_chile_scoped_request=is_chile_scoped,
                chile_row_count=total_chile_rows,
                total_effective_rows=total_effective_rows,
                chile_latest_year=primary_latest_year or chile_latest_year,
                domain_overlap_terms=overlap,
                reasons=reasons,
            )

    # Rule 3: Grain mismatch (e.g. spec promises "comunas/distribuidoras" but verified data is
    # global country-year or macro national series — yet Chile has rich, recent coverage -> REFRAME!)
    if is_chile_scoped and promises_subnational and detected_grain in {
        DataGrain.PAIS_ANIO,
        DataGrain.SERIE_MACRO_NACIONAL,
    }:
        reasons.append(
            f"La especificación promete grano subnacional chileno (comunas/regiones/distribuidoras), "
            f"pero los datos verificados tienen grano `{detected_grain.value}` "
            f"(Chile: {total_chile_rows} filas, último año={chile_latest_year}). "
            "Se requiere re-encuadrar `01_problem_spec.json` al grano real antes de modelar."
        )
        return DataAlignmentReport(
            decision=DataAlignmentDecision.REFRAME_AS_BENCHMARK,
            detected_grain=detected_grain,
            is_chile_scoped_request=is_chile_scoped,
            chile_row_count=total_chile_rows,
            total_effective_rows=total_effective_rows,
            chile_latest_year=chile_latest_year,
            domain_overlap_terms=overlap,
            reasons=reasons,
        )

    # Also trigger REFRAME if spec promises comunas specifically, while data is only regional
    promises_comuna = bool(re.search(r"\b(?:comuna[ls]?|municipio[s]?|barrio[s]?)\b", spec_text, re.IGNORECASE))
    if is_chile_scoped and promises_comuna and detected_grain == DataGrain.REGION:
        reasons.append(
            "La especificación promete análisis a nivel comunal, pero los datos verificados "
            "tienen grano regional (`region`). Se requiere re-encuadrar la pregunta y métricas a nivel regional."
        )
        return DataAlignmentReport(
            decision=DataAlignmentDecision.REFRAME_AS_BENCHMARK,
            detected_grain=detected_grain,
            is_chile_scoped_request=is_chile_scoped,
            chile_row_count=total_chile_rows,
            total_effective_rows=total_effective_rows,
            chile_latest_year=chile_latest_year,
            domain_overlap_terms=overlap,
            reasons=reasons,
        )

    # Rule 4: Personal eligibility checker / calculator framing vs aggregate territorial/macro dataset
    # Prevents publishing an aggregate communal explorer under a title promising an individual verifier form
    title_and_q = f"{problem_spec.title} {problem_spec.executive_question}"
    if PERSONAL_TOOL_PROMISE_RE.search(title_and_q) and detected_grain in {
        DataGrain.COMUNA,
        DataGrain.REGION,
        DataGrain.PAIS_ANIO,
        DataGrain.SERIE_MACRO_NACIONAL,
    }:
        reasons.append(
            f"El título o pregunta promete un verificador/calculadora individual de trámites o elegibilidad, "
            f"pero los datos verificados son agregados de grano `{detected_grain.value}` y la app es un "
            "explorador empírico de datos abiertos (no un formulario de acreditación personal). "
            "Se requiere re-encuadrar `01_problem_spec.json` estrictamente como análisis empírico territorial/agregado."
        )
        return DataAlignmentReport(
            decision=DataAlignmentDecision.REFRAME_AS_BENCHMARK,
            detected_grain=detected_grain,
            is_chile_scoped_request=is_chile_scoped,
            chile_row_count=total_chile_rows,
            total_effective_rows=total_effective_rows,
            chile_latest_year=chile_latest_year,
            domain_overlap_terms=overlap,
            reasons=reasons,
        )

    # Otherwise ALIGNED
    aligned_note = (
        f"Alineación verificada: grano `{detected_grain.value}`, "
        f"{total_effective_rows} filas efectivas"
        + (f", {total_chile_rows} filas de Chile" if (is_chile_scoped or has_any_chile_portal) else "")
        + (f" (hasta {chile_latest_year})" if chile_latest_year else "")
        + "."
    )
    return DataAlignmentReport(
        decision=DataAlignmentDecision.ALIGNED,
        detected_grain=detected_grain,
        is_chile_scoped_request=is_chile_scoped,
        chile_row_count=total_chile_rows,
        total_effective_rows=total_effective_rows,
        chile_latest_year=chile_latest_year,
        domain_overlap_terms=overlap,
        reasons=[aligned_note],
    )
