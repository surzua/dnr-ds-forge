"""CKAN API v3 connector for Chile's official open data portal (datos.gob.cl)."""

from __future__ import annotations

import csv
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from dnr_ds_forge.contracts.pipeline_contracts import VerifiedDataFile
from dnr_ds_forge.tools.http_data_inspector import (
    DEFAULT_USER_AGENT,
    DataDownloadError,
    compute_sha256,
    extract_first_http_url,
)

logger = logging.getLogger(__name__)

DATOS_GOB_CKAN_BASE = "https://datos.gob.cl/api/3/action"
PREFERRED_FORMATS = ("CSV", "JSON", "XLSX", "TSV", "GEOJSON", "ZIP")


class CKANResource(BaseModel):
    """Machine-readable resource attached to a datos.gob.cl CKAN dataset."""

    id: str = ""
    name: str = ""
    description: str = ""
    format: str = ""
    url: str
    size: int | None = None
    last_modified: str | None = None
    datastore_active: bool = False


class CKANDataset(BaseModel):
    """Dataset package returned by datos.gob.cl CKAN API v3."""

    id: str
    name: str
    title: str
    notes: str = ""
    organization: str = "datos.gob.cl"
    license_title: str = "Datos Abiertos Gobierno de Chile"
    resources: list[CKANResource] = Field(default_factory=list)


_YEAR_IN_TEXT_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")


def _extract_latest_year(resource: CKANResource) -> int:
    """Detect latest 4-digit year from resource name, URL, or last_modified so 2024-2026 beats 2010-2015."""
    years: list[int] = []
    for text in (resource.name, resource.url, resource.last_modified or ""):
        for match in _YEAR_IN_TEXT_RE.findall(text):
            yr = int(match)
            if 1990 <= yr <= 2035:
                years.append(yr)
    return max(years) if years else 0


def _format_priority(fmt: str, url: str) -> int:
    upper = fmt.strip().upper()
    if upper in PREFERRED_FORMATS:
        return PREFERRED_FORMATS.index(upper)
    lower_url = url.lower()
    for idx, candidate in enumerate(PREFERRED_FORMATS):
        if f".{candidate.lower()}" in lower_url:
            return idx
    return 99


class CKANChileConnector:
    """Searches and retrieves machine-readable open datasets from datos.gob.cl."""

    def __init__(
        self,
        *,
        base_url: str = DATOS_GOB_CKAN_BASE,
        timeout_seconds: float = 12.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._external_client = client

    def search_datasets(
        self,
        query: str,
        *,
        rows: int = 10,
        only_tabular: bool = True,
    ) -> list[CKANDataset]:
        """Search datos.gob.cl via CKAN `package_search` and filter machine-readable resources."""
        cleaned_query = query.replace("site:datos.gob.cl", "").strip()
        if not cleaned_query:
            return []

        owns_client = self._external_client is None
        http_client = self._external_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept": "application/json",
            },
        )
        try:
            resp = http_client.get(
                f"{self.base_url}/package_search",
                params={"q": cleaned_query, "rows": rows},
            )
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("CKAN datos.gob.cl search failed for %r: %s", cleaned_query, exc)
            return []
        finally:
            if owns_client:
                http_client.close()

        if not payload.get("success"):
            return []

        raw_packages = (payload.get("result") or {}).get("results") or []
        datasets: list[CKANDataset] = []
        for pkg in raw_packages:
            if not isinstance(pkg, dict):
                continue
            resources = self._parse_resources(pkg.get("resources") or [], only_tabular=only_tabular)
            if only_tabular and not resources:
                continue
            org = pkg.get("organization") or {}
            org_title = (
                org.get("title") or org.get("name") or "datos.gob.cl"
                if isinstance(org, dict)
                else "datos.gob.cl"
            )
            datasets.append(
                CKANDataset(
                    id=str(pkg.get("id") or pkg.get("name") or ""),
                    name=str(pkg.get("name") or ""),
                    title=str(pkg.get("title") or pkg.get("name") or "Untitled Dataset"),
                    notes=str(pkg.get("notes") or "")[:600],
                    organization=str(org_title),
                    license_title=str(pkg.get("license_title") or "Datos Abiertos Gobierno de Chile"),
                    resources=resources,
                )
            )
        return datasets

    def get_dataset(self, package_id: str, *, only_tabular: bool = True) -> CKANDataset | None:
        """Fetch full package metadata by ID or slug via CKAN `package_show`."""
        owns_client = self._external_client is None
        http_client = self._external_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept": "application/json",
            },
        )
        try:
            resp = http_client.get(
                f"{self.base_url}/package_show",
                params={"id": package_id},
            )
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("CKAN package_show failed for %r: %s", package_id, exc)
            return None
        finally:
            if owns_client:
                http_client.close()

        pkg = payload.get("result")
        if not payload.get("success") or not isinstance(pkg, dict):
            return None

        org = pkg.get("organization") or {}
        org_title = (
            org.get("title") or org.get("name") or "datos.gob.cl"
            if isinstance(org, dict)
            else "datos.gob.cl"
        )
        return CKANDataset(
            id=str(pkg.get("id") or ""),
            name=str(pkg.get("name") or ""),
            title=str(pkg.get("title") or pkg.get("name") or ""),
            notes=str(pkg.get("notes") or "")[:600],
            organization=str(org_title),
            license_title=str(pkg.get("license_title") or "Datos Abiertos Gobierno de Chile"),
            resources=self._parse_resources(pkg.get("resources") or [], only_tabular=only_tabular),
        )

    def fetch_datastore_csv(
        self,
        resource_id: str,
        *,
        dest_dir: Path,
        source_name: str,
        license_name: str = "Datos Abiertos Gobierno de Chile",
        limit: int = 10000,
        min_rows: int = 30,
    ) -> VerifiedDataFile:
        """Fallback to CKAN DataStore API (`/datastore_search`) when a direct resource URL is broken."""
        rid = resource_id.strip()
        if not rid:
            raise ValueError("CKAN resource_id is required for DataStore fallback.")
        url = f"{self.base_url}/datastore_search"
        owns_client = self._external_client is None
        http_client = self._external_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept": "application/json",
            },
        )
        try:
            resp = http_client.get(url, params={"resource_id": rid, "limit": limit})
            if resp.status_code != 200:
                raise DataDownloadError(
                    f"CKAN DataStore HTTP {resp.status_code} for resource_id={rid}",
                    url=str(resp.url),
                    http_status=resp.status_code,
                )
            payload = resp.json()
            final_url = str(resp.url)
        except DataDownloadError:
            raise
        except Exception as exc:
            raise DataDownloadError(
                f"CKAN DataStore error for resource_id={rid}: {exc}",
                url=f"{url}?resource_id={rid}",
            ) from exc
        finally:
            if owns_client:
                http_client.close()

        result = payload.get("result") if isinstance(payload, dict) else None
        records = result.get("records") if isinstance(result, dict) else None
        if not payload.get("success") or not isinstance(records, list) or len(records) < min_rows:
            count = len(records) if isinstance(records, list) else 0
            raise DataDownloadError(
                f"CKAN DataStore resource_id={rid} returned only {count} rows (< min_rows={min_rows})",
                url=final_url,
            )

        fieldnames = [k for k in records[0] if k != "_id"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        safe_rid = re.sub(r"[^a-zA-Z0-9_-]+", "_", rid)[:40]
        out_path = dest_dir / f"ckan_datastore_{safe_rid}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)

        return VerifiedDataFile(
            local_path=str(out_path),
            source_name=source_name,
            source_url=final_url,
            downloaded_at_utc=datetime.now(UTC),
            http_status=200,
            content_type="text/csv; charset=utf-8",
            sha256=compute_sha256(out_path),
            size_bytes=out_path.stat().st_size,
            row_count=len(records),
            column_names=fieldnames,
            license=license_name,
            encoding="utf-8",
        )

    @staticmethod
    def _parse_resources(raw_resources: list[Any], *, only_tabular: bool) -> list[CKANResource]:
        parsed: list[CKANResource] = []
        seen_urls: set[str] = set()
        for item in raw_resources:
            if not isinstance(item, dict):
                continue
            url = extract_first_http_url(str(item.get("url") or ""))
            if not url or url in seen_urls:
                continue
            fmt = str(item.get("format") or "").strip().upper()
            priority = _format_priority(fmt, url)
            if only_tabular and priority >= 99:
                continue
            seen_urls.add(url)
            raw_size = item.get("size")
            size_int = int(raw_size) if isinstance(raw_size, int) else None
            parsed.append(
                CKANResource(
                    id=str(item.get("id") or ""),
                    name=str(item.get("name") or item.get("description") or fmt or "resource"),
                    description=str(item.get("description") or "")[:300],
                    format=fmt or "CSV",
                    url=url,
                    size=size_int,
                    last_modified=item.get("last_modified") or item.get("created"),
                    datastore_active=bool(item.get("datastore_active", False)),
                )
            )
        # Rank by format priority, then newest detected year descending, then last_modified descending
        parsed.sort(
            key=lambda r: (
                _format_priority(r.format, r.url),
                -_extract_latest_year(r),
                -(
                    int(re.sub(r"\D+", "", (r.last_modified or "")[:10]) or "0")
                ),
            )
        )
        return parsed
