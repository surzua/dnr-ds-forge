"""Deterministic Chilean territorial normalizer (CUT 5-digit codes, 16 regions, centroids & aliases)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class ChileRegion:
    """Canonical Chilean administrative region (2-digit CUT string)."""

    cut_region: str
    name: str
    short_name: str
    capital_comuna: str
    capital_cut: str
    lat: float
    lon: float
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class ChileComuna:
    """Canonical Chilean comuna entry with 5-digit zero-padded CUT code and centroid."""

    cut_comuna: str
    name: str
    cut_region: str
    region_name: str
    lat: float
    lon: float
    aliases: tuple[str, ...] = ()


CHILE_REGIONS: tuple[ChileRegion, ...] = (
    ChileRegion("15", "Arica y Parinacota", "Arica y Parinacota", "Arica", "15101", -18.4783, -70.3126, ("xv", "arica")),
    ChileRegion("01", "Tarapacá", "Tarapacá", "Iquique", "01101", -20.2307, -70.1357, ("i", "tarapaca")),
    ChileRegion("02", "Antofagasta", "Antofagasta", "Antofagasta", "02101", -23.6509, -70.3975, ("ii",)),
    ChileRegion("03", "Atacama", "Atacama", "Copiapó", "03101", -27.3668, -70.3323, ("iii",)),
    ChileRegion("04", "Coquimbo", "Coquimbo", "La Serena", "04101", -29.9027, -71.2519, ("iv",)),
    ChileRegion("05", "Valparaíso", "Valparaíso", "Valparaíso", "05101", -33.0472, -71.6127, ("v", "valparaiso")),
    ChileRegion(
        "13",
        "Metropolitana de Santiago",
        "Metropolitana",
        "Santiago",
        "13101",
        -33.4489,
        -70.6693,
        ("rm", "xiii", "region metropolitana", "santiago", "metropolitana"),
    ),
    ChileRegion(
        "06",
        "Libertador General Bernardo O'Higgins",
        "O'Higgins",
        "Rancagua",
        "06101",
        -34.1708,
        -70.7444,
        ("vi", "ohiggins", "o higgins", "bernardo ohiggins"),
    ),
    ChileRegion("07", "Maule", "Maule", "Talca", "07101", -35.4264, -71.6554, ("vii",)),
    ChileRegion("16", "Ñuble", "Ñuble", "Chillán", "16101", -36.6066, -72.1034, ("xvi", "nuble")),
    ChileRegion("08", "Biobío", "Biobío", "Concepción", "08101", -36.8201, -73.0444, ("viii", "biobio", "bio bio", "bio-bio")),
    ChileRegion("09", "La Araucanía", "La Araucanía", "Temuco", "09101", -38.7359, -72.5904, ("ix", "araucania", "la araucania")),
    ChileRegion("14", "Los Ríos", "Los Ríos", "Valdivia", "14101", -39.8142, -73.2459, ("xiv", "los rios")),
    ChileRegion("10", "Los Lagos", "Los Lagos", "Puerto Montt", "10101", -41.4693, -72.9424, ("x", "los lagos")),
    ChileRegion(
        "11",
        "Aysén del General Carlos Ibáñez del Campo",
        "Aysén",
        "Coyhaique",
        "11101",
        -45.5752,
        -72.0662,
        ("xi", "aysen", "aisen"),
    ),
    ChileRegion(
        "12",
        "Magallanes y de la Antártica Chilena",
        "Magallanes",
        "Punta Arenas",
        "12101",
        -53.1638,
        -70.9171,
        ("xii", "magallanes"),
    ),
)

# Representative canonical Chilean comunas across all 16 regions (capitals + major urban/rural hubs)
CHILE_COMUNAS: tuple[ChileComuna, ...] = (
    ChileComuna("15101", "Arica", "15", "Arica y Parinacota", -18.4783, -70.3126),
    ChileComuna("01101", "Iquique", "01", "Tarapacá", -20.2307, -70.1357),
    ChileComuna("01107", "Alto Hospicio", "01", "Tarapacá", -20.2700, -70.1000),
    ChileComuna("02101", "Antofagasta", "02", "Antofagasta", -23.6509, -70.3975),
    ChileComuna("02201", "Calama", "02", "Antofagasta", -22.4567, -68.9237),
    ChileComuna("03101", "Copiapó", "03", "Atacama", -27.3668, -70.3323, ("copiapo",)),
    ChileComuna("04101", "La Serena", "04", "Coquimbo", -29.9027, -71.2519),
    ChileComuna("04102", "Coquimbo", "04", "Coquimbo", -29.9533, -71.3395),
    ChileComuna("04301", "Ovalle", "04", "Coquimbo", -30.6011, -71.1995),
    ChileComuna("05101", "Valparaíso", "05", "Valparaíso", -33.0472, -71.6127, ("valparaiso",)),
    ChileComuna("05109", "Viña del Mar", "05", "Valparaíso", -33.0245, -71.5518, ("vina del mar",)),
    ChileComuna("05801", "Quilpué", "05", "Valparaíso", -33.0475, -71.4425, ("quilpue",)),
    ChileComuna("05703", "Llaillay", "05", "Valparaíso", -32.8406, -70.9564, ("llay-llay", "llay llay")),
    ChileComuna("05601", "San Antonio", "05", "Valparaíso", -33.5933, -71.6122),
    ChileComuna("13101", "Santiago", "13", "Metropolitana de Santiago", -33.4489, -70.6693, ("santiago centro",)),
    ChileComuna("13114", "Las Condes", "13", "Metropolitana de Santiago", -33.4150, -70.5670),
    ChileComuna("13119", "Maipú", "13", "Metropolitana de Santiago", -33.5106, -70.7573, ("maipu",)),
    ChileComuna("13120", "Ñuñoa", "13", "Metropolitana de Santiago", -33.4569, -70.5975, ("nunoa",)),
    ChileComuna("13123", "Providencia", "13", "Metropolitana de Santiago", -33.4314, -70.6093),
    ChileComuna("13110", "La Florida", "13", "Metropolitana de Santiago", -33.5227, -70.5980),
    ChileComuna("13201", "Puente Alto", "13", "Metropolitana de Santiago", -33.6117, -70.5758),
    ChileComuna("13401", "San Bernardo", "13", "Metropolitana de Santiago", -33.5922, -70.6996),
    ChileComuna("13124", "Pudahuel", "13", "Metropolitana de Santiago", -33.4417, -70.7667),
    ChileComuna("13301", "Colina", "13", "Metropolitana de Santiago", -33.2000, -70.6667),
    ChileComuna("13501", "Melipilla", "13", "Metropolitana de Santiago", -33.6856, -71.2147),
    ChileComuna("06101", "Rancagua", "06", "Libertador General Bernardo O'Higgins", -34.1708, -70.7444),
    ChileComuna("06301", "San Fernando", "06", "Libertador General Bernardo O'Higgins", -34.5839, -70.9891),
    ChileComuna("07101", "Talca", "07", "Maule", -35.4264, -71.6554),
    ChileComuna("07301", "Curicó", "07", "Maule", -34.9854, -71.2394, ("curico",)),
    ChileComuna("07401", "Linares", "07", "Maule", -35.8454, -71.5979),
    ChileComuna("16101", "Chillán", "16", "Ñuble", -36.6066, -72.1034, ("chillan",)),
    ChileComuna("08101", "Concepción", "08", "Biobío", -36.8201, -73.0444, ("concepcion",)),
    ChileComuna("08110", "Talcahuano", "08", "Biobío", -36.7249, -73.1168),
    ChileComuna("08301", "Los Ángeles", "08", "Biobío", -37.4697, -72.3537, ("los angeles",)),
    ChileComuna("09101", "Temuco", "09", "La Araucanía", -38.7359, -72.5904),
    ChileComuna("09112", "Padre Las Casas", "09", "La Araucanía", -38.7667, -72.5961),
    ChileComuna("09201", "Angol", "09", "La Araucanía", -37.7988, -72.7086),
    ChileComuna("14101", "Valdivia", "14", "Los Ríos", -39.8142, -73.2459),
    ChileComuna("10101", "Puerto Montt", "10", "Los Lagos", -41.4693, -72.9424),
    ChileComuna("10301", "Osorno", "10", "Los Lagos", -40.5739, -73.1335),
    ChileComuna("10201", "Castro", "10", "Los Lagos", -42.4801, -73.7621),
    ChileComuna("11101", "Coyhaique", "11", "Aysén del General Carlos Ibáñez del Campo", -45.5752, -72.0662, ("coihaique",)),
    ChileComuna("12101", "Punta Arenas", "12", "Magallanes y de la Antártica Chilena", -53.1638, -70.9171),
)


def strip_accents_and_clean(text: str) -> str:
    """Normalize Spanish diacritics, punctuation, and whitespace for robust territorial matching."""
    nfkd = unicodedata.normalize("NFKD", text.strip().lower())
    ascii_only = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-z0-9]+", " ", ascii_only).strip()
    return re.sub(r"\s+", " ", cleaned)


def normalize_cut_code(raw: str | int | float | None, *, digits: int = 5) -> str | None:
    """Normalize a Chilean CUT code to a zero-padded string (e.g. `5101.0` -> `'05101'`)."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if re.match(r"^\d+\.0+$", text):
        text = text.split(".", 1)[0]
    only_digits = re.sub(r"\D+", "", text)
    if not only_digits or len(only_digits) > digits:
        return None
    return only_digits.zfill(digits)


_REGION_BY_CODE: dict[str, ChileRegion] = {r.cut_region: r for r in CHILE_REGIONS}
_REGION_BY_KEY: dict[str, ChileRegion] = {}
for _reg in CHILE_REGIONS:
    for _alias in (_reg.name, _reg.short_name, f"region de {_reg.short_name}", f"region {_reg.short_name}", *_reg.aliases):
        _REGION_BY_KEY[strip_accents_and_clean(_alias)] = _reg

_COMUNA_BY_CODE: dict[str, ChileComuna] = {c.cut_comuna: c for c in CHILE_COMUNAS}
_COMUNA_BY_KEY: dict[str, ChileComuna] = {}
for _com in CHILE_COMUNAS:
    for _alias in (_com.name, *_com.aliases):
        _COMUNA_BY_KEY[strip_accents_and_clean(_alias)] = _com


def resolve_chile_region(query: str | int | None) -> ChileRegion | None:
    """Resolve a region name, alias, Roman numeral, or 2-digit CUT code to canonical `ChileRegion`."""
    if query is None:
        return None
    code = normalize_cut_code(query, digits=2)
    if code and code in _REGION_BY_CODE:
        return _REGION_BY_CODE[code]
    key = strip_accents_and_clean(str(query))
    if key in _REGION_BY_KEY:
        return _REGION_BY_KEY[key]
    for alias_key, reg in _REGION_BY_KEY.items():
        if len(alias_key) >= 4 and alias_key in key:
            return reg
    return None


def resolve_chile_comuna(query: str | int | None) -> ChileComuna | None:
    """Resolve a comuna name, alias (e.g. 'Ñuñoa', 'Llay-Llay', 'Coihaique'), or CUT code."""
    if query is None:
        return None
    code = normalize_cut_code(query, digits=5)
    if code and code in _COMUNA_BY_CODE:
        return _COMUNA_BY_CODE[code]
    key = strip_accents_and_clean(str(query))
    return _COMUNA_BY_KEY.get(key)


def regional_capital_comunas() -> list[ChileComuna]:
    """Return the 16 regional capitals (one per region) with exact CUT codes and centroids."""
    return [_COMUNA_BY_CODE[r.capital_cut] for r in CHILE_REGIONS if r.capital_cut in _COMUNA_BY_CODE]
