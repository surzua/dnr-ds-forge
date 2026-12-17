"""$0 zero-credential Chilean Open Data connectors (Open-Meteo ERA5 Chile, SINCA MMA, CNE/INE)."""

from __future__ import annotations

import csv
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from dnr_ds_forge.contracts.pipeline_contracts import VerifiedDataFile
from dnr_ds_forge.tools.chile_geo import (
    CHILE_COMUNAS,
    ChileComuna,
    regional_capital_comunas,
)
from dnr_ds_forge.tools.http_data_inspector import (
    DEFAULT_USER_AGENT,
    DataDownloadError,
    compute_sha256,
)

logger = logging.getLogger(__name__)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
SINCA_STATIONS_URL = "https://sinca.mma.gob.cl/index.php/json/listadomapa2k19/"

CLIMATE_KEYWORDS = (
    "clima",
    "lluvia",
    "precipitacion",
    "frontal",
    "sistema frontal",
    "temporal",
    "viento",
    "racha",
    "temperatura",
    "sequia",
    "ola de calor",
    "helada",
    "nieve",
    "corte de luz",
    "cortes de luz",
    "electric",
    "interrupcion",
    "inundacion",
    "hidric",
)

AIR_QUALITY_KEYWORDS = (
    "aire",
    "calidad del aire",
    "contaminacion",
    "pm2.5",
    "pm25",
    "pm10",
    "esmog",
    "smog",
    "sinca",
    "preemergencia",
    "emergencia ambiental",
)

DAILY_WEATHER_VARS = (
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
)


class OpenMeteoChileConnector:
    """Fetches real daily ERA5 historical climate/storm series for Chilean comunas ($0, no API key)."""

    def __init__(
        self,
        *,
        base_url: str = OPEN_METEO_ARCHIVE_URL,
        timeout_seconds: float = 25.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self._external_client = client

    @staticmethod
    def matches_topic(query: str) -> bool:
        lower = query.lower()
        return any(kw in lower for kw in CLIMATE_KEYWORDS)

    def fetch_chile_daily_weather_csv(
        self,
        *,
        dest_dir: Path,
        comunas: list[ChileComuna] | None = None,
        days_back: int = 365,
        end_date_iso: str | None = None,
        min_rows: int = 30,
    ) -> VerifiedDataFile:
        """Download real daily wind/rain/temperature series across Chilean comunas via Open-Meteo ERA5."""
        target_comunas = comunas or regional_capital_comunas()
        end_dt = (
            datetime.fromisoformat(end_date_iso).date()
            if end_date_iso
            else (datetime.now(UTC) - timedelta(days=5)).date()
        )
        start_dt = end_dt - timedelta(days=max(30, days_back))
        start_str = start_dt.isoformat()
        end_str = end_dt.isoformat()

        owns_client = self._external_client is None
        http_client = self._external_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )

        rows: list[dict[str, Any]] = []
        last_status = 200
        # Open-Meteo supports batch multi-coordinate queries in one HTTP call
        lats = ",".join(f"{c.lat:.4f}" for c in target_comunas)
        lons = ",".join(f"{c.lon:.4f}" for c in target_comunas)
        params = {
            "latitude": lats,
            "longitude": lons,
            "start_date": start_str,
            "end_date": end_str,
            "daily": ",".join(DAILY_WEATHER_VARS),
            "timezone": "America/Santiago",
        }
        request_url = f"{self.base_url}?latitude={target_comunas[0].lat:.4f}&longitude={target_comunas[0].lon:.4f}&start_date={start_str}&end_date={end_str}&daily={','.join(DAILY_WEATHER_VARS)}"
        try:
            resp = http_client.get(self.base_url, params=params)
            last_status = resp.status_code
            if resp.status_code != 200:
                raise DataDownloadError(
                    f"Open-Meteo ERA5 returned HTTP {resp.status_code}",
                    url=str(resp.url),
                    http_status=resp.status_code,
                )
            payload = resp.json()
            request_url = str(resp.url)
        except DataDownloadError:
            raise
        except Exception as exc:
            raise DataDownloadError(
                f"Open-Meteo ERA5 transport error: {exc}",
                url=request_url,
            ) from exc
        finally:
            if owns_client:
                http_client.close()

        items = payload if isinstance(payload, list) else [payload]
        for comuna, item in zip(target_comunas, items, strict=False):
            if not isinstance(item, dict):
                continue
            daily = item.get("daily")
            if not isinstance(daily, dict):
                continue
            dates = daily.get("time") or []
            for idx, d_str in enumerate(dates):
                rec: dict[str, Any] = {
                    "fecha": str(d_str),
                    "cut_comuna": comuna.cut_comuna,
                    "comuna": comuna.name,
                    "cut_region": comuna.cut_region,
                    "region": comuna.region_name,
                    "lat": comuna.lat,
                    "lon": comuna.lon,
                }
                for var in DAILY_WEATHER_VARS:
                    series = daily.get(var) or []
                    rec[var] = series[idx] if idx < len(series) else None
                rows.append(rec)

        if len(rows) < min_rows:
            raise DataDownloadError(
                f"Open-Meteo ERA5 yielded only {len(rows)} rows (< min_rows={min_rows})",
                url=request_url,
                http_status=last_status,
            )

        dest_dir.mkdir(parents=True, exist_ok=True)
        out_path = dest_dir / f"open_meteo_chile_comunas_{start_str}_{end_str}.csv"
        fieldnames = [
            "fecha",
            "cut_comuna",
            "comuna",
            "cut_region",
            "region",
            "lat",
            "lon",
            *DAILY_WEATHER_VARS,
        ]
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        sha256_hex = compute_sha256(out_path)
        return VerifiedDataFile(
            local_path=str(out_path),
            source_name="open_meteo_chile: Open-Meteo ERA5 Clima Diario Comunas Chile",
            source_url=request_url,
            downloaded_at_utc=datetime.now(UTC),
            http_status=last_status,
            content_type="text/csv; charset=utf-8",
            sha256=sha256_hex,
            size_bytes=out_path.stat().st_size,
            row_count=len(rows),
            column_names=fieldnames,
            license="CC BY 4.0 (Open-Meteo / Copernicus ERA5)",
            encoding="utf-8",
        )


class SincaAirQualityChileConnector:
    """Fetches real-time/station air quality JSON from Chile's MMA SINCA network ($0, no API key)."""

    def __init__(
        self,
        *,
        stations_url: str = SINCA_STATIONS_URL,
        timeout_seconds: float = 20.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.stations_url = stations_url
        self.timeout_seconds = timeout_seconds
        self._external_client = client

    @staticmethod
    def matches_topic(query: str) -> bool:
        lower = query.lower()
        return any(kw in lower for kw in AIR_QUALITY_KEYWORDS)

    def fetch_sinca_stations_csv(
        self,
        *,
        dest_dir: Path,
        min_rows: int = 15,
    ) -> VerifiedDataFile:
        """Download SINCA MMA air quality stations JSON and flatten to verified Chilean CSV."""
        owns_client = self._external_client is None
        http_client = self._external_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        try:
            resp = http_client.get(self.stations_url)
            if resp.status_code != 200:
                raise DataDownloadError(
                    f"SINCA MMA returned HTTP {resp.status_code}",
                    url=self.stations_url,
                    http_status=resp.status_code,
                )
            raw_list = resp.json()
        except DataDownloadError:
            raise
        except Exception as exc:
            raise DataDownloadError(
                f"SINCA MMA fetch error: {exc}",
                url=self.stations_url,
            ) from exc
        finally:
            if owns_client:
                http_client.close()

        if not isinstance(raw_list, list):
            raise DataDownloadError(
                "SINCA MMA payload is not a station list",
                url=self.stations_url,
            )

        rows: list[dict[str, Any]] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            realtime = item.get("realtime")
            pm25_val = None
            pm10_val = None
            fecha_str = ""
            if isinstance(realtime, list):
                for entry in realtime:
                    if not isinstance(entry, dict):
                        continue
                    code = str(entry.get("code") or "").upper()
                    table_row = entry.get("tableRow") or {}
                    val = table_row.get("value") if isinstance(table_row, dict) else None
                    dt_s = table_row.get("datetime") if isinstance(table_row, dict) else ""
                    if "PM25" in code and val is not None:
                        pm25_val = val
                        fecha_str = str(dt_s or fecha_str)
                    elif "PM10" in code and val is not None:
                        pm10_val = val
                        fecha_str = str(dt_s or fecha_str)
            rows.append(
                {
                    "estacion": str(item.get("nombre") or item.get("key") or ""),
                    "comuna": str(item.get("comuna") or ""),
                    "region": str(item.get("region") or ""),
                    "lat": item.get("latitud"),
                    "lon": item.get("longitud"),
                    "fecha": fecha_str,
                    "pm25": pm25_val,
                    "pm10": pm10_val,
                }
            )

        if len(rows) < min_rows:
            raise DataDownloadError(
                f"SINCA MMA yielded only {len(rows)} station rows (< min_rows={min_rows})",
                url=self.stations_url,
            )

        dest_dir.mkdir(parents=True, exist_ok=True)
        out_path = dest_dir / "sinca_mma_estaciones_chile.csv"
        fieldnames = ["estacion", "comuna", "region", "lat", "lon", "fecha", "pm25", "pm10"]
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        sha256_hex = compute_sha256(out_path)
        return VerifiedDataFile(
            local_path=str(out_path),
            source_name="sinca_chile: SINCA MMA Estaciones Calidad del Aire Chile",
            source_url=self.stations_url,
            downloaded_at_utc=datetime.now(UTC),
            http_status=200,
            content_type="text/csv; charset=utf-8",
            sha256=sha256_hex,
            size_bytes=out_path.stat().st_size,
            row_count=len(rows),
            column_names=fieldnames,
            license="Datos Públicos Ministerio del Medio Ambiente (SINCA Chile)",
            encoding="utf-8",
        )


def export_chile_comunas_reference_csv(dest_dir: Path) -> Path:
    """Export canonical Chilean comuna CUT + centroid lookup table for territorial joins."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / "chile_cut_comunas_ref.csv"
    fieldnames = ["cut_comuna", "comuna", "cut_region", "region", "lat", "lon"]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for c in CHILE_COMUNAS:
            writer.writerow(
                {
                    "cut_comuna": c.cut_comuna,
                    "comuna": c.name,
                    "cut_region": c.cut_region,
                    "region": c.region_name,
                    "lat": c.lat,
                    "lon": c.lon,
                }
            )
    return out_path
