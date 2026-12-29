"""Unit tests for HTTP data verification, anti-HTML/WAF checks, and open-data connectors."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import httpx
import pytest
import respx

from dnr_ds_forge.tools.ckan_chile import CKANChileConnector
from dnr_ds_forge.tools.economic_chile import MindicadorChileConnector
from dnr_ds_forge.tools.global_open_data import GlobalOpenDataConnector
from dnr_ds_forge.tools.http_data_inspector import (
    DataDownloadError,
    compute_sha256,
    detect_csv_header_row,
    detect_encoding,
    detect_fake_html_or_waf,
    download_and_verify_dataset,
    inspect_tabular_file,
    sniff_csv_delimiter,
)


def _make_csv_bytes(rows: int = 35, delimiter: str = ";", encoding: str = "latin-1") -> bytes:
    lines = [f"comuna{delimiter}region{delimiter}clientes_afectados{delimiter}duracion_horas"]
    for i in range(rows):
        lines.append(f"Ñuñoa_{i}{delimiter}Región Metropolitana{delimiter}{100 + i}{delimiter}{2.5 + i * 0.1:.2f}")
    return "\n".join(lines).encode(encoding)


def test_detect_fake_html_waf_and_auth_walls() -> None:
    cf_html = b"<!DOCTYPE html><html><title>Just a moment...</title><body>cf-browser-verification</body></html>"
    reason, req_auth, is_waf = detect_fake_html_or_waf(cf_html, "text/html", "https://example.cl/data.csv")
    assert reason is not None
    assert is_waf is True
    assert req_auth is False

    login_html = b"<html><body><h1>Iniciar sesi\xc3\xb3n con Clave\xc3\x9anica</h1></body></html>"
    reason, req_auth, is_waf = detect_fake_html_or_waf(login_html, "text/html", "https://portal.gob.cl/export")
    assert reason is not None
    assert req_auth is True
    assert is_waf is False

    pdf_bytes = b"%PDF-1.7\n1 0 obj << /Type /Catalog >> endobj"
    reason, _, _ = detect_fake_html_or_waf(pdf_bytes, "application/pdf", "https://example.cl/report.pdf")
    assert reason is not None and "PDF" in reason

    valid_csv = b"col_a,col_b\n1,2\n3,4\n"
    reason, req_auth, is_waf = detect_fake_html_or_waf(valid_csv, "text/csv", "https://example.cl/ok.csv")
    assert reason is None
    assert req_auth is False
    assert is_waf is False


def test_encoding_and_delimiter_sniffing_for_chilean_csv() -> None:
    raw = _make_csv_bytes(rows=10, delimiter=";", encoding="cp1252")
    assert detect_encoding(raw) == "cp1252"
    text = raw.decode("cp1252")
    assert sniff_csv_delimiter(text) == ";"

    bom_utf8 = b"\xef\xbb\xbfcomuna,valor\nProvidencia,10\nLas Condes,20\n"
    assert detect_encoding(bom_utf8) == "utf-8-sig"
    assert sniff_csv_delimiter(bom_utf8.decode("utf-8-sig")) == ","


@respx.mock
def test_download_and_verify_chilean_csv_computes_exact_sha256(tmp_path: Path) -> None:
    url = "https://datos.gob.cl/dataset/cortes/cortes_electricos.csv"
    payload = _make_csv_bytes(rows=40, delimiter=";", encoding="cp1252")
    expected_sha = hashlib.sha256(payload).hexdigest()

    respx.get(url).mock(
        return_value=httpx.Response(
            200,
            content=payload,
            headers={"content-type": "text/csv; charset=iso-8859-1"},
        )
    )

    verified = download_and_verify_dataset(
        url=url,
        dest_dir=tmp_path,
        source_name="datos.gob.cl SEC",
        min_rows=30,
    )
    assert verified.sha256 == expected_sha
    assert verified.row_count == 40
    assert verified.column_names == ["comuna", "region", "clientes_afectados", "duracion_horas"]
    assert verified.encoding == "cp1252"
    assert Path(verified.local_path).exists()


@respx.mock
def test_download_and_verify_world_bank_json_and_zip_extraction(tmp_path: Path) -> None:
    wb_url = "https://api.worldbank.org/v2/country/CHL;ARG/indicator/EG.ELC.ACCS.ZS?format=json"
    wb_records = [
        {
            "indicator": {"id": "EG.ELC.ACCS.ZS", "value": "Access to electricity"},
            "country": {"id": "CL", "value": "Chile"},
            "countryiso3code": "CHL",
            "date": str(1990 + i),
            "value": 95.0 + (i % 5),
        }
        for i in range(35)
    ]
    wb_payload = [{"page": 1, "pages": 1, "total": 35}, wb_records]
    respx.get(wb_url).mock(return_value=httpx.Response(200, json=wb_payload))

    vf_wb = download_and_verify_dataset(
        url=wb_url,
        dest_dir=tmp_path / "wb",
        source_name="World Bank",
        min_rows=30,
        filename_hint="wb_electricity.json",
    )
    assert vf_wb.row_count == 35
    assert "countryiso3code" in vf_wb.column_names
    assert "value" in vf_wb.column_names

    # ZIP containing CSV
    zip_url = "https://datos.gob.cl/files/archive.zip"
    buf = io.BytesIO()
    inner_csv = _make_csv_bytes(rows=32, delimiter=",", encoding="utf-8")
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("cortes_2025.csv", inner_csv)
    respx.get(zip_url).mock(
        return_value=httpx.Response(200, content=buf.getvalue(), headers={"content-type": "application/zip"})
    )

    vf_zip = download_and_verify_dataset(
        url=zip_url,
        dest_dir=tmp_path / "zip",
        source_name="datos.gob.cl ZIP",
        min_rows=30,
    )
    assert vf_zip.row_count == 32
    assert vf_zip.sha256 == hashlib.sha256(inner_csv).hexdigest()
    assert Path(vf_zip.local_path).name == "cortes_2025.csv"


@respx.mock
def test_download_rejects_html_auth_and_too_few_rows(tmp_path: Path) -> None:
    # 1. Disguised HTML page on 200 OK
    html_url = "https://example.cl/fake.csv"
    respx.get(html_url).mock(
        return_value=httpx.Response(
            200,
            text="<!DOCTYPE html><html><body>Not found page</body></html>",
            headers={"content-type": "text/html"},
        )
    )
    with pytest.raises(DataDownloadError) as exc_html:
        download_and_verify_dataset(url=html_url, dest_dir=tmp_path, source_name="Fake", min_rows=30)
    assert "HTML" in exc_html.value.reason
    assert list(tmp_path.iterdir()) == []

    # 2. HTTP 401 auth wall
    auth_url = "https://api.private.cl/v1/series.json"
    respx.get(auth_url).mock(return_value=httpx.Response(401, json={"error": "API key required"}))
    with pytest.raises(DataDownloadError) as exc_auth:
        download_and_verify_dataset(url=auth_url, dest_dir=tmp_path, source_name="Private", min_rows=30)
    assert exc_auth.value.requires_auth is True
    assert exc_auth.value.http_status == 401

    # 3. Too few rows
    tiny_url = "https://example.cl/tiny.csv"
    respx.get(tiny_url).mock(
        return_value=httpx.Response(200, text="a,b\n1,2\n3,4\n", headers={"content-type": "text/csv"})
    )
    with pytest.raises(DataDownloadError) as exc_tiny:
        download_and_verify_dataset(url=tiny_url, dest_dir=tmp_path, source_name="Tiny", min_rows=30)
    assert "min_rows=30" in exc_tiny.value.reason
    assert list(tmp_path.iterdir()) == []


@respx.mock
def test_ckan_mindicador_and_global_connectors(tmp_path: Path) -> None:
    # CKAN datos.gob.cl
    respx.get("https://datos.gob.cl/api/3/action/package_search").mock(
        return_value=httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "results": [
                        {
                            "id": "pkg-1",
                            "name": "interrupciones-electricas-sec",
                            "title": "Interrupciones Eléctricas SEC",
                            "notes": "Registro oficial comunal",
                            "license_title": "CC BY 4.0",
                            "organization": {"title": "Superintendencia de Electricidad y Combustibles"},
                            "resources": [
                                {"id": "r-pdf", "name": "Manual", "format": "PDF", "url": "https://sec.cl/manual.pdf"},
                                {"id": "r-csv", "name": "Cortes 2025", "format": "CSV", "url": "https://sec.cl/cortes.csv"},
                            ],
                        }
                    ]
                },
            },
        )
    )
    ckan = CKANChileConnector()
    datasets = ckan.search_datasets("site:datos.gob.cl interrupciones electricas")
    assert len(datasets) == 1
    assert len(datasets[0].resources) == 1
    assert datasets[0].resources[0].format == "CSV"

    # mindicador.cl multi-year fetch
    for yr in (2023, 2024):
        respx.get(f"https://mindicador.cl/api/ipc/{yr}").mock(
            return_value=httpx.Response(
                200,
                json={
                    "codigo": "ipc",
                    "unidad_medida": "Porcentaje",
                    "serie": [
                        {"fecha": f"{yr}-{m:02d}-01T03:00:00.000Z", "valor": 0.3 + m * 0.05}
                        for m in range(1, 13)
                    ],
                },
            )
        )
    mindicador = MindicadorChileConnector()
    vf = mindicador.fetch_multi_year_csv("ipc", years=[2023, 2024], dest_dir=tmp_path, min_rows=20)
    assert vf.row_count == 24
    assert Path(vf.local_path).exists()
    inspection = inspect_tabular_file(Path(vf.local_path))
    assert inspection.row_count == 24
    assert "fecha" in inspection.column_names

    # OWID + World Bank + HF Datasets
    respx.get("https://ourworldindata.org/api/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "slug": "share-of-the-population-with-access-to-electricity",
                        "title": "Share of the population with access to electricity",
                        "subtitle": "Measured as percentage of total population",
                    }
                ]
            },
        )
    )
    respx.get("https://huggingface.co/api/datasets").mock(
        return_value=httpx.Response(
            200,
            json=[{"id": "surzua/chile-energy-sample", "description": "Chile energy data", "gated": False}],
        )
    )
    respx.get("https://huggingface.co/api/datasets/surzua/chile-energy-sample/tree/main").mock(
        return_value=httpx.Response(
            200,
            json=[{"path": "data.csv", "size": 1024}],
        )
    )

    global_conn = GlobalOpenDataConnector()
    owid_cands = global_conn.search_owid("electricity access")
    assert len(owid_cands) == 1
    assert owid_cands[0].download_url.startswith("https://ourworldindata.org/grapher/")

    wb_cands = global_conn.search_world_bank("electricity rural population", explicit_codes=["EG.ELC.ACCS.ZS"])
    assert any(c.candidate_id == "wb:EG.ELC.ACCS.ZS" for c in wb_cands)

    hf_cands = global_conn.search_hf_datasets("chile energy")
    assert len(hf_cands) == 1
    assert hf_cands[0].download_url.endswith("/resolve/main/data.csv")


@respx.mock
def test_download_disambiguates_colliding_filenames_preserving_sha256(tmp_path: Path) -> None:
    csv_a = "col1,col2\n" + "\n".join(f"A{i},{i}" for i in range(35)) + "\n"
    csv_b = "col1,col2\n" + "\n".join(f"B{i},{i * 10}" for i in range(35)) + "\n"
    respx.get("https://datos.gob.cl/resource/a.csv").mock(
        return_value=httpx.Response(200, content=csv_a.encode("utf-8"), headers={"Content-Type": "text/csv"})
    )
    respx.get("https://datos.gob.cl/resource/b.csv").mock(
        return_value=httpx.Response(200, content=csv_b.encode("utf-8"), headers={"Content-Type": "text/csv"})
    )

    vf_a = download_and_verify_dataset(
        url="https://datos.gob.cl/resource/a.csv",
        dest_dir=tmp_path,
        source_name="CKAN A",
        filename_hint="same_truncated_name.csv",
    )
    vf_b = download_and_verify_dataset(
        url="https://datos.gob.cl/resource/b.csv",
        dest_dir=tmp_path,
        source_name="CKAN B",
        filename_hint="same_truncated_name.csv",
    )

    assert vf_a.local_path != vf_b.local_path
    assert Path(vf_a.local_path).name == "same_truncated_name.csv"
    assert Path(vf_b.local_path).name == "same_truncated_name_2.csv"
    assert compute_sha256(Path(vf_a.local_path)) == vf_a.sha256
    assert compute_sha256(Path(vf_b.local_path)) == vf_b.sha256


def test_inspect_chilean_csv_skips_banner_preamble_and_detects_real_header(tmp_path: Path) -> None:
    """Reproduces datos.gob.cl IPS `bi-2024.csv` with 4 banner/blank rows before real headers."""
    csv_path = tmp_path / "bi-2024.csv"
    lines = [
        "\ufeffBONO INVIERNO ;;;;;;;;",
        "may-24;;;;;;;;",
        "(monto en miles de $);;;;;;;;",
        ";;;;;;;;",
        "Región;Cód.Comuna;Glosa Comuna;N° Hombre;Monto (m$) Hombre;N°  Mujer;Monto (m$) Mujer;Total N°;Total Monto (m$)",
        "15;15101;ARICA;7.834;610.911;12.445;970.486;20.279;1.581.397",
        "15;15102;CAMARONES;26;2.028;29;2.261;55;4.289",
        "15;15201;PUTRE;60;4.679;96;7.486;156;12.165",
    ]
    csv_path.write_bytes("\r\n".join(lines).encode("utf-8"))

    insp = inspect_tabular_file(csv_path)
    assert insp.delimiter == ";"
    assert insp.header_row_index == 4
    assert insp.preamble_lines == ["BONO INVIERNO", "may-24", "(monto en miles de $)"]
    assert insp.column_names[:3] == ["Región", "Cód.Comuna", "Glosa Comuna"]
    assert insp.row_count == 3
    assert insp.sample_rows[0]["Glosa Comuna"] == "ARICA"
    assert insp.sample_rows[0]["Total Monto (m$)"] == "1.581.397"
    assert any("skiprows=4" in w for w in insp.warnings)


def test_sniff_delimiter_and_header_detection_without_trailing_preamble_delimiters() -> None:
    sample = "\n".join(
        [
            "BONO INVIERNO",
            "may-24",
            "Fuente:;IPS",
            "Región;Cód.Comuna;Glosa Comuna;Total N°;Total Monto",
            "15;15101;ARICA;20279;1581397",
            "15;15102;CAMARONES;55;4289",
        ]
    )
    assert sniff_csv_delimiter(sample) == ";"
    rows = [line.split(";") for line in sample.splitlines()]
    assert detect_csv_header_row(rows) == 3
