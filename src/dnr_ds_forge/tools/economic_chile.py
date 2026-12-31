"""Connector for Chile's official public economic indicators API (mindicador.cl)."""

from __future__ import annotations

import csv
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from dnr_ds_forge.contracts.pipeline_contracts import VerifiedDataFile
from dnr_ds_forge.tools.http_data_inspector import (
    DEFAULT_USER_AGENT,
    DataDownloadError,
    compute_sha256,
)

logger = logging.getLogger(__name__)

MINDICADOR_BASE_URL = "https://mindicador.cl/api"

MINDICADOR_CATALOG: dict[str, dict[str, Any]] = {
    "uf": {
        "name": "Unidad de Fomento (UF)",
        "unit": "Pesos (CLP)",
        "frequency": "daily",
        "keywords": ["uf", "unidad de fomento", "vivienda", "hipotecario", "arriendo", "isapre", "inflacion"],
    },
    "ipc": {
        "name": "Índice de Precios al Consumidor (IPC)",
        "unit": "Porcentaje (%)",
        "frequency": "monthly",
        "keywords": ["ipc", "inflacion", "precios", "costo de vida", "canasta", "consumidor"],
    },
    "utm": {
        "name": "Unidad Tributaria Mensual (UTM)",
        "unit": "Pesos (CLP)",
        "frequency": "monthly",
        "keywords": ["utm", "tributaria", "impuesto", "multa", "sii"],
    },
    "dolar": {
        "name": "Dólar Observado",
        "unit": "Pesos (CLP)",
        "frequency": "daily",
        "keywords": ["dolar", "usd", "tipo de cambio", "divisa", "importacion", "exportacion"],
    },
    "euro": {
        "name": "Euro",
        "unit": "Pesos (CLP)",
        "frequency": "daily",
        "keywords": ["euro", "eur", "divisa", "tipo de cambio"],
    },
    "imacec": {
        "name": "Indicador Mensual de Actividad Económica (IMACEC)",
        "unit": "Porcentaje (%)",
        "frequency": "monthly",
        "keywords": ["imacec", "pib", "actividad economica", "crecimiento", "economia", "recesion"],
    },
    "tpm": {
        "name": "Tasa de Política Monetaria (TPM)",
        "unit": "Porcentaje (%)",
        "frequency": "monthly",
        "keywords": ["tpm", "banco central", "tasa de interes", "credito", "politica monetaria"],
    },
    "libra_cobre": {
        "name": "Libra de Cobre",
        "unit": "Dólares (USD)",
        "frequency": "daily",
        "keywords": ["cobre", "mineria", "codelco", "commodities", "exportaciones"],
    },
    "tasa_desempleo": {
        "name": "Tasa de Desempleo Chile",
        "unit": "Porcentaje (%)",
        "frequency": "monthly",
        "keywords": ["desempleo", "empleo", "trabajo", "mercado laboral", "cesantia"],
    },
    "ivp": {
        "name": "Índice de Valor Promedio (IVP)",
        "unit": "Pesos (CLP)",
        "frequency": "daily",
        "keywords": ["ivp", "valor promedio", "credito hipotecario"],
    },
}


def default_mindicador_years(*, span: int = 5) -> list[int]:
    """Return dynamic rolling window ending in the current UTC year (never stale hardcoded years)."""
    now_year = datetime.now(UTC).year
    return list(range(now_year - max(1, span) + 1, now_year + 1))


class MindicadorChileConnector:
    """Queries and downloads real historical Chilean economic indicators from mindicador.cl."""

    def __init__(
        self,
        *,
        base_url: str = MINDICADOR_BASE_URL,
        timeout_seconds: float = 25.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._external_client = client

    def list_supported_indicators(self) -> dict[str, dict[str, Any]]:
        return dict(MINDICADOR_CATALOG)

    def match_indicators(self, text: str) -> list[str]:
        """Match relevant Chilean economic series codes using word boundaries (avoids 'uf' in 'sufre')."""
        lower = text.lower()
        matches: list[str] = []
        for code, meta in MINDICADOR_CATALOG.items():
            terms = [code, *meta["keywords"]]
            if any(re.search(rf"\b{re.escape(term)}\b", lower) for term in terms):
                matches.append(code)
        return matches

    def build_year_url(self, indicator: str, year: int) -> str:
        code = indicator.strip().lower()
        if code not in MINDICADOR_CATALOG:
            raise ValueError(f"Unsupported mindicador.cl indicator: {indicator!r}")
        return f"{self.base_url}/{code}/{year}"

    def fetch_multi_year_csv(
        self,
        indicator: str,
        *,
        years: list[int],
        dest_dir: Path,
        min_rows: int = 30,
    ) -> VerifiedDataFile:
        """Download real multi-year series from mindicador.cl and persist verified CSV with SHA-256."""
        code = indicator.strip().lower()
        if code not in MINDICADOR_CATALOG:
            raise ValueError(f"Unsupported mindicador.cl indicator: {indicator!r}")
        if not years:
            raise ValueError("years must contain at least one year")

        meta = MINDICADOR_CATALOG[code]
        sorted_years = sorted(set(years))
        owns_client = self._external_client is None
        http_client = self._external_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )

        rows_by_date: dict[str, dict[str, Any]] = {}
        queried_urls: list[str] = []
        last_status = 200
        try:
            for year in sorted_years:
                url = self.build_year_url(code, year)
                try:
                    resp = http_client.get(url)
                    last_status = resp.status_code
                    if resp.status_code != 200:
                        logger.warning("mindicador.cl %s returned HTTP %d", url, resp.status_code)
                        continue
                    payload = resp.json()
                    serie = payload.get("serie")
                    if not isinstance(serie, list):
                        continue
                    queried_urls.append(url)
                    unit = str(payload.get("unidad_medida") or meta["unit"])
                    for point in serie:
                        if not isinstance(point, dict):
                            continue
                        fecha = str(point.get("fecha") or "").strip()
                        valor = point.get("valor")
                        if not fecha or valor is None:
                            continue
                        date_iso = fecha[:10]
                        rows_by_date[date_iso] = {
                            "fecha": date_iso,
                            "indicador": code,
                            "valor": valor,
                            "unidad_medida": unit,
                            "fuente_url": url,
                        }
                except Exception as exc:
                    logger.warning("mindicador.cl fetch error for %s: %s", url, exc)
        finally:
            if owns_client:
                http_client.close()

        ordered_rows = [rows_by_date[d] for d in sorted(rows_by_date.keys())]
        if len(ordered_rows) < min_rows:
            raise DataDownloadError(
                f"mindicador.cl '{code}' yielded only {len(ordered_rows)} rows across {sorted_years} (< min_rows={min_rows})",
                url=queried_urls[-1] if queried_urls else self.build_year_url(code, sorted_years[-1]),
                http_status=last_status,
            )

        dest_dir.mkdir(parents=True, exist_ok=True)
        filename = f"mindicador_{code}_{sorted_years[0]}_{sorted_years[-1]}.csv"
        out_path = dest_dir / filename
        fieldnames = ["fecha", "indicador", "valor", "unidad_medida", "fuente_url"]
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(ordered_rows)

        sha256_hex = compute_sha256(out_path)
        # Persist the official multi-year indicator endpoint URL (real HTTP 200 JSON endpoint, not just last year)
        primary_url = f"{self.base_url}/{code}"
        year_range_label = (
            f"{sorted_years[0]}-{sorted_years[-1]}"
            if len(sorted_years) > 1
            else str(sorted_years[0])
        )
        return VerifiedDataFile(
            local_path=str(out_path),
            source_name=f"mindicador.cl — {meta['name']} ({year_range_label})",
            source_url=primary_url,
            downloaded_at_utc=datetime.now(UTC),
            http_status=last_status,
            content_type="text/csv; charset=utf-8",
            sha256=sha256_hex,
            size_bytes=out_path.stat().st_size,
            row_count=len(ordered_rows),
            column_names=fieldnames,
            license="Datos Públicos Banco Central de Chile / INE vía mindicador.cl",
            encoding="utf-8",
        )
