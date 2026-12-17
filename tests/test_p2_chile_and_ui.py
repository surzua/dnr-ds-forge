"""Tests for P2: Chile geo normalizer, connectors, CKAN ordering, mobile-card UI and UX audit rules."""

from __future__ import annotations

import re
from pathlib import Path

import httpx
import respx

from dnr_ds_forge.agents.ux_reviewer import RAW_SNAKE_ID_RE
from dnr_ds_forge.tools.chile_geo import (
    CHILE_REGIONS,
    normalize_cut_code,
    regional_capital_comunas,
    resolve_chile_comuna,
    resolve_chile_region,
)
from dnr_ds_forge.tools.chile_open_data import OpenMeteoChileConnector
from dnr_ds_forge.tools.ckan_chile import CKANChileConnector
from dnr_ds_forge.tools.economic_chile import MindicadorChileConnector, default_mindicador_years

ROOT = Path(__file__).resolve().parents[1]
TPL = ROOT / "templates" / "ds_repo_blueprint"


def test_cut_normalization_and_aliases() -> None:
    assert normalize_cut_code(5101.0) == "05101"
    assert normalize_cut_code("5101") == "05101"
    assert normalize_cut_code("abc") is None
    assert resolve_chile_comuna("Ñuñoa").cut_comuna == "13120"
    assert resolve_chile_comuna("nunoa").cut_comuna == "13120"
    assert resolve_chile_comuna("Llay-Llay").cut_comuna == "05703"
    assert resolve_chile_comuna("05101").name == "Valparaíso"
    assert resolve_chile_region("RM").cut_region == "13"
    assert resolve_chile_region("Biobio").cut_region == "08"
    assert len(CHILE_REGIONS) == 16
    assert len(regional_capital_comunas()) == 16


def test_mindicador_word_boundaries_and_dynamic_years() -> None:
    conn = MindicadorChileConnector()
    assert "uf" not in conn.match_indicators("quien sufre cortes de luz")
    assert "uf" in conn.match_indicators("valor de la uf hoy")
    years = default_mindicador_years(span=5)
    assert len(years) == 5 and years == sorted(years)


@respx.mock
def test_ckan_prefers_newest_resource_and_datastore_fallback(tmp_path: Path) -> None:
    respx.get("https://datos.gob.cl/api/3/action/package_search").mock(
        return_value=httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "results": [
                        {
                            "id": "1",
                            "name": "sec",
                            "title": "SEC",
                            "resources": [
                                {"id": "old", "name": "Cortes 2012", "format": "CSV", "url": "https://x.cl/a.csv"},
                                {"id": "new", "name": "Cortes 2025", "format": "CSV", "url": "https://x.cl/b.csv"},
                            ],
                        }
                    ]
                },
            },
        )
    )
    ds = CKANChileConnector().search_datasets("cortes")
    assert ds[0].resources[0].id == "new"

    records = [{"_id": i, "comuna": f"C{i}", "horas": i * 1.5} for i in range(40)]
    respx.get("https://datos.gob.cl/api/3/action/datastore_search").mock(
        return_value=httpx.Response(200, json={"success": True, "result": {"records": records}})
    )
    vf = CKANChileConnector().fetch_datastore_csv("rid-1", dest_dir=tmp_path, source_name="SEC DS")
    assert vf.row_count == 40
    assert "_id" not in vf.column_names


@respx.mock
def test_open_meteo_chile_builds_verified_csv_with_cut(tmp_path: Path) -> None:
    from dnr_ds_forge.tools.chile_geo import regional_capital_comunas

    comunas = regional_capital_comunas()[:2]
    days = [f"2026-01-{d:02d}" for d in range(1, 21)]
    daily = {"time": days}
    for var in (
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max",
        "wind_gusts_10m_max",
    ):
        daily[var] = [1.0] * len(days)
    respx.get("https://archive-api.open-meteo.com/v1/archive").mock(
        return_value=httpx.Response(200, json=[{"daily": daily}, {"daily": daily}])
    )
    vf = OpenMeteoChileConnector().fetch_chile_daily_weather_csv(
        dest_dir=tmp_path, comunas=comunas, end_date_iso="2026-01-20", days_back=30
    )
    assert vf.row_count == 40
    assert "cut_comuna" in vf.column_names
    text = Path(vf.local_path).read_text(encoding="utf-8")
    assert comunas[0].cut_comuna in text


def test_vercel_template_has_mobile_cards_and_scroll_margin() -> None:
    html = (TPL / "app_vercel" / "index.html.j2").read_text(encoding="utf-8")
    js = (TPL / "app_vercel" / "app.js.j2").read_text(encoding="utf-8")
    assert "scroll-margin-top" in html
    assert "attr(data-label)" in html
    assert "overflow-x: clip" not in html
    assert js.count("labelCells(") >= 4
    assert "Importancia relativa" in js


def test_ux_rules_flag_two_segment_snake_case() -> None:
    assert RAW_SNAKE_ID_RE.search("columna ic_elc visible")
    assert not RAW_SNAKE_ID_RE.search("Texto normal sin identificadores")
    assert re.search("TABLE_CLIPPED_ON_MOBILE", (ROOT / "src/dnr_ds_forge/agents/ux_reviewer.py").read_text())
