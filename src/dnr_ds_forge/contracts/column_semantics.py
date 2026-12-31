"""Shared deterministic column-semantics classifiers used across DataPrep, Modeling, Reviewer, Craft, and UX."""

from __future__ import annotations

import re

CALENDAR_OR_INDEX_EXACT: frozenset[str] = frozenset(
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
        "periodo",
        "period",
        "fecha",
        "date",
        "datetime",
        "timestamp",
        "time_index",
        "row_order_index",
        "index",
        "idx",
    }
)

GEO_ENTITY_EXACT: frozenset[str] = frozenset(
    {
        "region",
        "región",
        "provincia",
        "comuna",
        "distrito",
        "pais",
        "país",
        "country",
        "estado",
        "state",
        "municipio",
        "localidad",
        "zona",
        "circunscripcion",
        "circunscripción",
        "territorio",
    }
)

COORDINATE_EXACT: frozenset[str] = frozenset(
    {
        "lat",
        "latitud",
        "latitude",
        "lon",
        "lng",
        "longitud",
        "longitude",
    }
)

GEO_OR_ID_CODE_EXACT: frozenset[str] = frozenset(
    {
        "id",
        "row_id",
        "record_id",
        "uuid",
        "cut",
        "codigo",
        "código",
        "code",
        "cod",
        "fips",
        "geoid",
        "geo_id",
        "zip",
        "zipcode",
        "zip_code",
        "postal_code",
        "codigo_postal",
        "iso",
        "iso2",
        "iso3",
        "iso_code",
        "iso_num",
        "ubigeo",
        "ine_code",
        "codigo_ine",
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
    }
)

CODE_PREFIXES: tuple[str, ...] = (
    "cod_",
    "codigo_",
    "código_",
    "code_",
    "cut_",
    "id_",
    "geo_",
    "ine_",
    "zip_",
    "fips_",
    "iso_",
)

CODE_SUFFIXES: tuple[str, ...] = (
    "_cod",
    "_codigo",
    "_código",
    "_code",
    "_cut",
    "_id",
    "_geo",
    "_ine",
    "_fips",
    "_iso",
    "_zip",
    "_postal",
)

GEO_NUMBER_CODE_RE = re.compile(
    r"^(?:(?:num|nro|numero|número)_(?:region|región|reg|comuna|com|provincia|prov|pais|país|distrito|zona|territorio|circunscripcion)"
    r"|(?:region|región|reg|comuna|com|provincia|prov|pais|país|distrito|zona|territorio|circunscripcion)_(?:num|nro|numero|número))$",
    re.IGNORECASE,
)

GEO_CODE_TOKEN_SET: frozenset[str] = frozenset(
    {
        "cod",
        "codigo",
        "código",
        "code",
        "cut",
        "fips",
        "geoid",
        "ubigeo",
        "postal",
        "zip",
        "iso",
    }
)

GEO_ENTITY_TOKEN_SET: frozenset[str] = frozenset(
    {
        "region",
        "región",
        "reg",
        "comuna",
        "com",
        "provincia",
        "prov",
        "pais",
        "país",
        "country",
        "distrito",
        "circunscripcion",
        "territorio",
        "territorial",
        "geo",
        "geografico",
        "geográfico",
        "ine",
        "municipio",
        "county",
        "state",
        "estado",
        "ciudad",
        "city",
        "localidad",
    }
)


def normalize_column_name(col: str) -> str:
    """Normalize a column name to lowercase underscore-separated tokens."""
    return re.sub(r"[-\s]+", "_", (col or "").strip().lower()).strip("_")


def is_calendar_or_index_column(col: str) -> bool:
    """Return True for calendar/date/time/index columns."""
    return normalize_column_name(col) in CALENDAR_OR_INDEX_EXACT


def is_geo_entity_column(col: str) -> bool:
    """Return True for bare geographic entity columns (e.g. `region`, `comuna`, `provincia`)."""
    return normalize_column_name(col) in GEO_ENTITY_EXACT


def is_coordinate_column(col: str) -> bool:
    """Return True for latitude/longitude columns."""
    return normalize_column_name(col) in COORDINATE_EXACT


def is_geo_or_id_code_column(col: str) -> bool:
    """Return True for territorial/geographic/administrative code or identifier columns."""
    low = normalize_column_name(col)
    if not low:
        return False
    if low in GEO_OR_ID_CODE_EXACT:
        return True
    if low.startswith(CODE_PREFIXES) or low.endswith(CODE_SUFFIXES):
        return True
    if GEO_NUMBER_CODE_RE.match(low):
        return True
    tokens = set(low.split("_"))
    return bool((tokens & GEO_CODE_TOKEN_SET) and (tokens & GEO_ENTITY_TOKEN_SET))


def is_non_ranking_metric_column(col: str) -> bool:
    """Return True if a column must be excluded from Ranking & temporal analytical metric selectors.

    Excludes calendar indices, geographic/territorial codes, bare geographic entities when stored
    as numeric codes (e.g. Chilean `region` 1..16), row IDs, and coordinates.
    """
    low = normalize_column_name(col)
    if not low:
        return True
    return (
        low in CALENDAR_OR_INDEX_EXACT
        or low in GEO_ENTITY_EXACT
        or low in COORDINATE_EXACT
        or is_geo_or_id_code_column(low)
    )


def is_categorical_or_identifier_code(col: str) -> bool:
    """Return True when a column (even if integer-coded) represents a discrete category/ID, NOT a continuous number."""
    low = normalize_column_name(col)
    if not low:
        return False
    return low in GEO_ENTITY_EXACT or is_geo_or_id_code_column(low)
