"""Global open-data connectors: World Bank API v2, Our World in Data, and HuggingFace Datasets."""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field

from dnr_ds_forge.tools.chile_open_data import (
    OpenMeteoChileConnector,
    SincaAirQualityChileConnector,
)
from dnr_ds_forge.tools.ckan_chile import CKANChileConnector
from dnr_ds_forge.tools.economic_chile import (
    MINDICADOR_CATALOG,
    MindicadorChileConnector,
    default_mindicador_years,
)
from dnr_ds_forge.tools.http_data_inspector import DEFAULT_USER_AGENT

logger = logging.getLogger(__name__)

WORLD_BANK_BASE = "https://api.worldbank.org/v2"
OWID_SEARCH_URL = "https://ourworldindata.org/api/search"
OWID_GRAPHER_CSV_TEMPLATE = (
    "https://ourworldindata.org/grapher/{slug}.csv?v=1&csvType=full&useColumnShortNames=true"
)
OWID_GRAPHER_METADATA_TEMPLATE = (
    "https://ourworldindata.org/grapher/{slug}.metadata.json?v=1&csvType=full&useColumnShortNames=true"
)
HF_API_BASE = "https://huggingface.co/api"

# Curated high-reliability World Bank indicator index for rapid keyword matching
CURATED_WORLD_BANK_INDICATORS: list[dict[str, str]] = [
    {
        "code": "EG.ELC.ACCS.ZS",
        "name": "Access to electricity (% of population)",
        "keywords": "electricity electricidad energia luz power outage",
    },
    {
        "code": "EG.USE.ELEC.KH.PC",
        "name": "Electric power consumption (kWh per capita)",
        "keywords": "electricity electricidad energia consumo kwh power",
    },
    {
        "code": "SP.RUR.TOTL.ZS",
        "name": "Rural population (% of total population)",
        "keywords": "rural population poblacion comuna demografia",
    },
    {
        "code": "SP.POP.TOTL",
        "name": "Population, total",
        "keywords": "population poblacion censo habitantes demografia",
    },
    {
        "code": "FP.CPI.TOTL.ZG",
        "name": "Inflation, consumer prices (annual %)",
        "keywords": "inflation inflacion ipc precios costo de vida",
    },
    {
        "code": "SL.UEM.TOTL.ZS",
        "name": "Unemployment, total (% of total labor force)",
        "keywords": "unemployment desempleo empleo trabajo laboral",
    },
    {
        "code": "NY.GDP.PCAP.CD",
        "name": "GDP per capita (current US$)",
        "keywords": "gdp pib economia ingreso per capita crecimiento",
    },
    {
        "code": "EN.ATM.PM25.MC.M3",
        "name": "PM2.5 air pollution, mean annual exposure (micrograms per cubic meter)",
        "keywords": "air pollution contaminacion aire pm2.5 calidad del aire clima",
    },
    {
        "code": "SH.XPD.CHEX.GD.ZS",
        "name": "Current health expenditure (% of GDP)",
        "keywords": "health salud isapre fonasa gasto salud hospital",
    },
    {
        "code": "IT.NET.USER.ZS",
        "name": "Individuals using the Internet (% of population)",
        "keywords": "internet conectividad digital telecomunicaciones brecha",
    },
    {
        "code": "SE.XPD.TOTL.GD.ZS",
        "name": "Government expenditure on education, total (% of GDP)",
        "keywords": "education educacion escolar universidad simce",
    },
    {
        "code": "VC.IHR.PSRC.P5",
        "name": "Intentional homicides (per 100,000 people)",
        "keywords": "crime seguridad homicidios delincuencia violencia",
    },
    {
        "code": "ER.H2O.FWTL.ZS",
        "name": "Annual freshwater withdrawals (% of internal resources)",
        "keywords": "water agua sequia hidrico precipitacion lluvia",
    },
]

# Pure countries only (OED/WLD macro aggregates intentionally excluded to prevent hierarchical contamination)
DEFAULT_LATAM_OECD_COUNTRIES = "CHL;ARG;PER;COL;BRA;MEX;URY"


class OpenDataCandidate(BaseModel):
    """Normalized candidate dataset discovered across Chilean or global open-data portals."""

    candidate_id: str
    source_portal: str
    title: str
    description: str = ""
    download_url: str
    format_hint: str = "CSV"
    organization: str = ""
    license: str = "Open Data"
    extra: dict[str, Any] = Field(default_factory=dict)


class GlobalOpenDataConnector:
    """Queries World Bank API v2, Our World in Data, and Hugging Face Datasets Hub."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 20.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._external_client = client

    def build_world_bank_url(
        self,
        indicator_code: str,
        *,
        countries: str = DEFAULT_LATAM_OECD_COUNTRIES,
        date_range: str = "1995:2026",
        per_page: int = 1000,
    ) -> str:
        code = indicator_code.strip()
        return (
            f"{WORLD_BANK_BASE}/country/{countries}/indicator/{quote(code, safe='.')}"
            f"?format=json&per_page={per_page}&date={date_range}"
        )

    def search_world_bank(
        self,
        query: str,
        *,
        explicit_codes: list[str] | None = None,
        countries: str = DEFAULT_LATAM_OECD_COUNTRIES,
        limit: int = 6,
    ) -> list[OpenDataCandidate]:
        """Return verified World Bank API v2 download candidates matching codes or keywords."""
        candidates: list[OpenDataCandidate] = []
        seen_codes: set[str] = set()

        for code in explicit_codes or []:
            cleaned = code.strip()
            if not cleaned or cleaned in seen_codes:
                continue
            if not re.match(r"^[A-Z0-9._-]+$", cleaned):
                continue
            seen_codes.add(cleaned)
            candidates.append(
                OpenDataCandidate(
                    candidate_id=f"wb:{cleaned}",
                    source_portal="world_bank",
                    title=f"World Bank Indicator {cleaned} ({countries})",
                    description=f"Official World Bank Open Data indicator {cleaned} for {countries} (1995-2026).",
                    download_url=self.build_world_bank_url(cleaned, countries=countries),
                    format_hint="JSON",
                    organization="World Bank Open Data",
                    license="CC BY 4.0 (World Bank Open Data)",
                    extra={"indicator_code": cleaned, "countries": countries},
                )
            )

        tokens = {tok for tok in re.findall(r"[a-z0-9.]+", query.lower()) if len(tok) >= 3}
        scored: list[tuple[int, dict[str, str]]] = []
        for item in CURATED_WORLD_BANK_INDICATORS:
            if item["code"] in seen_codes:
                continue
            haystack = f"{item['code']} {item['name']} {item['keywords']}".lower()
            overlap = sum(1 for tok in tokens if tok in haystack)
            if overlap > 0:
                scored.append((overlap, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)

        for _, item in scored[: max(0, limit - len(candidates))]:
            code = item["code"]
            seen_codes.add(code)
            candidates.append(
                OpenDataCandidate(
                    candidate_id=f"wb:{code}",
                    source_portal="world_bank",
                    title=f"World Bank: {item['name']} ({code})",
                    description=f"Multi-country time series ({countries}) from World Bank Open Data.",
                    download_url=self.build_world_bank_url(code, countries=countries),
                    format_hint="JSON",
                    organization="World Bank Open Data",
                    license="CC BY 4.0 (World Bank Open Data)",
                    extra={"indicator_code": code, "countries": countries},
                )
            )
        return candidates[:limit]

    def search_owid(self, query: str, *, limit: int = 6) -> list[OpenDataCandidate]:
        """Search Our World in Data charts and build direct Grapher CSV download URLs."""
        cleaned = query.strip()
        if not cleaned:
            return []

        owns_client = self._external_client is None
        http_client = self._external_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        try:
            resp = http_client.get(
                OWID_SEARCH_URL,
                params={"q": cleaned, "type": "charts", "hitsPerPage": limit},
            )
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("OWID search failed for %r: %s", cleaned, exc)
            return []
        finally:
            if owns_client:
                http_client.close()

        hits = payload.get("results") or payload.get("hits") or []
        candidates: list[OpenDataCandidate] = []
        seen_slugs: set[str] = set()
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            slug = str(hit.get("slug") or "").strip()
            if not slug or slug in seen_slugs:
                continue
            seen_slugs.add(slug)
            title = str(hit.get("title") or slug.replace("-", " ").title())
            subtitle = str(hit.get("subtitle") or "")[:300]
            candidates.append(
                OpenDataCandidate(
                    candidate_id=f"owid:{slug}",
                    source_portal="owid",
                    title=f"OWID: {title}",
                    description=subtitle,
                    download_url=OWID_GRAPHER_CSV_TEMPLATE.format(slug=slug),
                    format_hint="CSV",
                    organization="Our World in Data",
                    license="CC BY 4.0 (Our World in Data)",
                    extra={
                        "slug": slug,
                        "metadata_url": OWID_GRAPHER_METADATA_TEMPLATE.format(slug=slug),
                    },
                )
            )
            if len(candidates) >= limit:
                break
        return candidates

    def fetch_owid_metadata(self, slug: str) -> dict[str, dict[str, str]]:
        """Download `{slug}.metadata.json` from OWID to ground units & column definitions."""
        clean_slug = slug.strip()
        if not clean_slug:
            return {}
        url = OWID_GRAPHER_METADATA_TEMPLATE.format(slug=clean_slug)
        owns_client = self._external_client is None
        http_client = self._external_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        try:
            resp = http_client.get(url)
            if resp.status_code != 200:
                return {}
            payload = resp.json()
            raw_cols = payload.get("columns") if isinstance(payload, dict) else None
            if not isinstance(raw_cols, dict):
                return {}
            extracted: dict[str, dict[str, str]] = {}
            for col_key, col_meta in raw_cols.items():
                if not isinstance(col_meta, dict):
                    continue
                extracted[str(col_key)] = {
                    "title": str(col_meta.get("titleShort") or col_meta.get("titleLong") or col_key),
                    "unit": str(col_meta.get("unit") or col_meta.get("shortUnit") or ""),
                    "description": str(
                        col_meta.get("descriptionShort") or col_meta.get("descriptionKey") or ""
                    )[:300],
                    "source": str(col_meta.get("citationShort") or "Our World in Data")[:200],
                }
            return extracted
        except Exception as exc:
            logger.debug("Could not fetch OWID metadata for %s: %s", clean_slug, exc)
            return {}
        finally:
            if owns_client:
                http_client.close()

    def search_hf_datasets(self, query: str, *, limit: int = 5) -> list[OpenDataCandidate]:
        """Search Hugging Face Datasets Hub and resolve direct downloadable tabular files."""
        cleaned = query.strip()
        if not cleaned:
            return []

        owns_client = self._external_client is None
        http_client = self._external_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        try:
            resp = http_client.get(
                f"{HF_API_BASE}/datasets",
                params={"search": cleaned, "sort": "downloads", "direction": -1, "limit": limit},
            )
            resp.raise_for_status()
            datasets = resp.json()
            if not isinstance(datasets, list):
                return []

            candidates: list[OpenDataCandidate] = []
            for item in datasets[:limit]:
                if not isinstance(item, dict):
                    continue
                if item.get("gated") or item.get("private"):
                    continue
                repo_id = str(item.get("id") or "").strip()
                if not repo_id:
                    continue
                tree_url = f"{HF_API_BASE}/datasets/{repo_id}/tree/main"
                try:
                    tree_resp = http_client.get(tree_url, params={"recursive": "true"})
                    if tree_resp.status_code != 200:
                        continue
                    files = tree_resp.json()
                except Exception:
                    continue
                if not isinstance(files, list):
                    continue
                tabular_files = [
                    f
                    for f in files
                    if isinstance(f, dict)
                    and str(f.get("path") or "").lower().endswith(
                        (".csv", ".tsv", ".json", ".jsonl", ".parquet")
                    )
                    and (f.get("size") or 0) <= 20 * 1024 * 1024
                ]
                if not tabular_files:
                    continue
                chosen = tabular_files[0]
                rel_path = str(chosen["path"])
                ext = rel_path.rsplit(".", 1)[-1].upper()
                download_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{rel_path}"
                candidates.append(
                    OpenDataCandidate(
                        candidate_id=f"hf:{repo_id}:{rel_path}",
                        source_portal="huggingface_datasets",
                        title=f"HF Dataset: {repo_id} ({rel_path})",
                        description=str(item.get("description") or "")[:300],
                        download_url=download_url,
                        format_hint=ext,
                        organization="Hugging Face Datasets",
                        license="Dataset Card License (Hugging Face Hub)",
                        extra={"repo_id": repo_id, "file_path": rel_path},
                    )
                )
            return candidates
        except Exception as exc:
            logger.warning("HuggingFace Datasets search failed for %r: %s", cleaned, exc)
            return []
        finally:
            if owns_client:
                http_client.close()


class OpenDataToolkit:
    """Unified open-data discovery facade combining Chilean and global public portals."""

    def __init__(
        self,
        *,
        ckan: CKANChileConnector | None = None,
        mindicador: MindicadorChileConnector | None = None,
        global_connector: GlobalOpenDataConnector | None = None,
        open_meteo_chile: OpenMeteoChileConnector | None = None,
        sinca_chile: SincaAirQualityChileConnector | None = None,
    ) -> None:
        self.ckan = ckan or CKANChileConnector()
        self.mindicador = mindicador or MindicadorChileConnector()
        self.global_connector = global_connector or GlobalOpenDataConnector()
        self.open_meteo_chile = open_meteo_chile or OpenMeteoChileConnector()
        self.sinca_chile = sinca_chile or SincaAirQualityChileConnector()

    def discover_candidates(
        self,
        *,
        ckan_queries: list[str] | None = None,
        mindicador_indicators: list[str] | None = None,
        mindicador_years: list[int] | None = None,
        owid_queries: list[str] | None = None,
        world_bank_query: str = "",
        world_bank_codes: list[str] | None = None,
        hf_queries: list[str] | None = None,
        direct_urls: list[dict[str, str]] | None = None,
    ) -> list[OpenDataCandidate]:
        """Run multi-portal discovery and return deduplicated machine-readable candidates."""
        discovered: list[OpenDataCandidate] = []
        seen_urls: set[str] = set()

        def _add(cand: OpenDataCandidate) -> None:
            if cand.download_url not in seen_urls:
                seen_urls.add(cand.download_url)
                discovered.append(cand)

        # 1. Explicit direct URLs (e.g., verified URLs from DNR history)
        for idx, item in enumerate(direct_urls or []):
            url = (item.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                continue
            _add(
                OpenDataCandidate(
                    candidate_id=f"direct:{idx}",
                    source_portal=item.get("portal") or "direct_public_url",
                    title=item.get("name") or f"Direct Public Resource {idx + 1}",
                    description=item.get("description") or "",
                    download_url=url,
                    format_hint=item.get("format") or "CSV",
                    organization=item.get("organization") or "Public Source",
                    license=item.get("license") or "Public Portal",
                )
            )

        # 2. Chile CKAN (datos.gob.cl)
        for query in (ckan_queries or [])[:4]:
            for ds in self.ckan.search_datasets(query, rows=6, only_tabular=True):
                for res in ds.resources[:2]:
                    _add(
                        OpenDataCandidate(
                            candidate_id=f"ckan:{ds.name}:{res.id or res.name}",
                            source_portal="datos_gob_cl",
                            title=f"{ds.title} — {res.name}",
                            description=ds.notes[:280],
                            download_url=res.url,
                            format_hint=res.format or "CSV",
                            organization=ds.organization,
                            license=ds.license_title,
                            extra={"dataset_slug": ds.name, "resource_id": res.id},
                        )
                    )

        # 2b. Zero-credential Chilean domain APIs (Open-Meteo ERA5 Chile + SINCA MMA air quality)
        combined_topic_text = " ".join(
            [*(ckan_queries or []), world_bank_query, *(owid_queries or [])]
        )
        if self.open_meteo_chile.matches_topic(combined_topic_text):
            _add(
                OpenDataCandidate(
                    candidate_id="open_meteo_chile:daily_16_capitals",
                    source_portal="open_meteo_chile",
                    title="Open-Meteo ERA5: Clima Diario Comunas Chile (viento, rachas, lluvia, temp.)",
                    description=(
                        "Serie diaria real ERA5 para las 16 capitales regionales de Chile "
                        "(con código CUT comunal, precipitación, viento y rachas máximas, $0 sin API key)."
                    ),
                    download_url="open-meteo-chile://daily/16-capitals/365d",
                    format_hint="CSV",
                    organization="Open-Meteo / Copernicus ERA5 (Chile)",
                    license="CC BY 4.0",
                    extra={"days_back": 365},
                )
            )
        if self.sinca_chile.matches_topic(combined_topic_text):
            _add(
                OpenDataCandidate(
                    candidate_id="sinca_chile:estaciones_aire",
                    source_portal="sinca_chile",
                    title="SINCA MMA: Estaciones de Calidad del Aire en Chile (PM2.5 / PM10)",
                    description="Red oficial de monitoreo de calidad del aire del Ministerio del Medio Ambiente de Chile.",
                    download_url="sinca-chile://estaciones/listadomapa2k19",
                    format_hint="CSV",
                    organization="Ministerio del Medio Ambiente (SINCA Chile)",
                    license="Datos Públicos Chile (MMA)",
                )
            )

        # 3. Chile economic series (mindicador.cl)
        years = mindicador_years or default_mindicador_years(span=5)
        for ind in (mindicador_indicators or [])[:4]:
            code = ind.strip().lower()
            if code not in MINDICADOR_CATALOG:
                continue
            meta = MINDICADOR_CATALOG[code]
            _add(
                OpenDataCandidate(
                    candidate_id=f"mindicador:{code}",
                    source_portal="mindicador_cl",
                    title=f"mindicador.cl: {meta['name']} ({min(years)}-{max(years)})",
                    description=f"Serie histórica oficial de {meta['name']} ({meta['unit']}, frecuencia {meta['frequency']}).",
                    download_url=f"mindicador://{code}/{min(years)}-{max(years)}",
                    format_hint="CSV",
                    organization="Banco Central de Chile / INE vía mindicador.cl",
                    license="Datos Públicos Chile (mindicador.cl)",
                    extra={"indicator": code, "years": years},
                )
            )

        # 4. Our World in Data
        for query in (owid_queries or [])[:3]:
            for cand in self.global_connector.search_owid(query, limit=4):
                _add(cand)

        # 5. World Bank API v2
        if world_bank_query or world_bank_codes:
            for cand in self.global_connector.search_world_bank(
                world_bank_query,
                explicit_codes=world_bank_codes,
                limit=5,
            ):
                _add(cand)

        # 6. Hugging Face Datasets Hub
        for query in (hf_queries or [])[:2]:
            for cand in self.global_connector.search_hf_datasets(query, limit=3):
                _add(cand)

        return discovered
