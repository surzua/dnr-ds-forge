"""Safe HTTP dataset downloader with SHA-256 provenance, anti-HTML/WAF checks, and tabular sniffing."""

from __future__ import annotations

import csv
import hashlib
import io
import ipaddress
import json
import logging
import re
import socket
import xml.etree.ElementTree as ET
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import httpx
from pydantic import BaseModel, Field

from dnr_ds_forge.contracts.pipeline_contracts import VerifiedDataFile

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = (
    "dnr-ds-forge/0.1 (Open Data Verification Bot; +https://github.com/surzua/dnr-ds-forge)"
)

HTML_SIGNATURES = (
    "<!doctype html",
    "<html",
    "<head>",
    "<head ",
    "<body",
    "<title>",
    "<script",
)

WAF_SIGNATURES = (
    "cf-browser-verification",
    "just a moment...",
    "attention required! | cloudflare",
    "checking your browser before accessing",
    "cloudflare ray id",
    "incapsula incident",
    "akamai reference",
    "perimeterx",
    "bot protection",
    "g-recaptcha",
    "hcaptcha",
    "turnstile",
)

AUTH_WALL_SIGNATURES = (
    "iniciar sesión",
    "iniciar sesion",
    "claveúnica",
    "clave unica",
    "sign in to continue",
    "log in to continue",
    "authentication required",
    "api key required",
    "missing api key",
    "invalid api key",
    "subscription required",
    "unauthorized",
    "access token required",
)

TABULAR_EXTENSIONS = {".csv", ".tsv", ".txt", ".json", ".geojson", ".xlsx", ".parquet"}
MAX_ZIP_UNCOMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MB cap to mitigate zip bombs

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
        "169.254.169.254",
        "0.0.0.0",
    }
)


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


_HTTP_URL_TOKEN_RE = re.compile(r"https?://[^\s<>\"'`()\[\]{}]+", re.IGNORECASE)
_TRAILING_URL_PUNCT = ".,;:!?)]}>\"'"


def extract_http_urls(raw: str | None) -> list[str]:
    """Extract clean, syntactically valid HTTP(S) URLs from free-text or multi-URL strings."""
    if not raw:
        return []
    extracted: list[str] = []
    seen: set[str] = set()
    for match in _HTTP_URL_TOKEN_RE.finditer(raw):
        candidate = match.group(0).rstrip(_TRAILING_URL_PUNCT)
        if not candidate or candidate in seen:
            continue
        try:
            parsed = httpx.URL(candidate)
        except (httpx.InvalidURL, ValueError):
            continue
        if parsed.scheme not in {"http", "https"} or not parsed.host:
            continue
        seen.add(candidate)
        extracted.append(candidate)
    return extracted


def extract_first_http_url(raw: str | None) -> str | None:
    """Return the first valid HTTP(S) URL token in `raw`, or None if none is valid."""
    urls = extract_http_urls(raw)
    return urls[0] if urls else None


def validate_public_url(url: str, *, resolve_dns: bool = True) -> None:
    """Reject malformed URLs, non-HTTP(S) schemes, and loopback/RFC1918/link-local/metadata SSRF targets."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise DataDownloadError(f"Empty URL: {url!r}", url=url)
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise DataDownloadError(
            f"Refusing malformed URL containing whitespace or control characters: {url}",
            url=url,
        )
    try:
        httpx_url = httpx.URL(cleaned)
    except (httpx.InvalidURL, ValueError) as exc:
        raise DataDownloadError(f"Malformed URL ({exc}): {url}", url=url) from exc

    parsed = urlparse(cleaned)
    try:
        _ = parsed.port
    except ValueError as exc:
        raise DataDownloadError(f"Invalid port in URL ({exc}): {url}", url=url) from exc

    if parsed.scheme not in {"http", "https"} or httpx_url.scheme not in {"http", "https"}:
        raise DataDownloadError(
            f"Refusing non-HTTP(S) URL scheme '{parsed.scheme}': {url}",
            url=url,
        )
    hostname = (httpx_url.host or parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise DataDownloadError(f"URL has no valid hostname: {url}", url=url)
    if (
        hostname in _BLOCKED_HOSTNAMES
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise DataDownloadError(
            f"Refusing private/internal SSRF target hostname '{hostname}': {url}",
            url=url,
        )
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None
    if ip_literal is not None:
        if _is_forbidden_ip(ip_literal):
            raise DataDownloadError(
                f"Refusing private/loopback/link-local IP address '{hostname}': {url}",
                url=url,
            )
        return

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
        except (OSError, UnicodeError):
            return
        for info in infos:
            addr_str = info[4][0]
            try:
                resolved_ip = ipaddress.ip_address(addr_str)
            except ValueError:
                continue
            if _is_forbidden_ip(resolved_ip):
                raise DataDownloadError(
                    f"Refusing URL whose DNS resolves to private/internal IP ({addr_str}): {url}",
                    url=url,
                )


class DataDownloadError(RuntimeError):
    """Raised when an open-data download fails verification or hits an access wall."""

    def __init__(
        self,
        reason: str,
        *,
        url: str,
        http_status: int | None = None,
        requires_auth: bool = False,
        blocked_by_waf: bool = False,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.url = url
        self.http_status = http_status
        self.requires_auth = requires_auth
        self.blocked_by_waf = blocked_by_waf


class TabularInspection(BaseModel):
    """Structured inspection summary of a verified downloaded dataset file."""

    file_format: str
    encoding: str = "utf-8"
    delimiter: str | None = None
    header_row_index: int = Field(default=0, ge=0)
    sheet_name: str | None = None
    preamble_lines: list[str] = Field(default_factory=list)
    row_count: int = Field(ge=0)
    column_names: list[str] = Field(default_factory=list)
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_encoding(raw_bytes: bytes) -> str:
    """Detect text encoding with support for UTF-8 BOM, strict UTF-8, and Latin-1/CP1252."""
    if not raw_bytes:
        return "utf-8"
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    try:
        raw_bytes.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        pass
    try:
        raw_bytes.decode("cp1252")
        return "cp1252"
    except UnicodeDecodeError:
        return "latin-1"


def detect_fake_html_or_waf(
    raw_bytes: bytes,
    content_type: str | None = None,
    url: str = "",
) -> tuple[str | None, bool, bool]:
    """Detect empty files, disguised HTML error/login pages, WAF blocks, or PDFs.

    Returns `(reason, requires_auth, blocked_by_waf)`. `reason` is None if payload looks safe.
    """
    if not raw_bytes or not raw_bytes.strip():
        return "Empty response body", False, False

    if raw_bytes[:5] == b"%PDF-":
        return "Response is a PDF document, not machine-readable tabular data", False, False

    if raw_bytes[:4] == b"\xd0\xcf\x11\xe0":
        return "Response is a legacy binary OLE2 (.xls) file; prefer CSV/XLSX/JSON", False, False

    ct_lower = (content_type or "").lower()
    # Binary formats (xlsx/zip/parquet) start with PK\x03\x04 or PAR1 — skip text HTML sniff.
    if raw_bytes[:4] in (b"PK\x03\x04", b"PAR1"):
        return None, False, False

    head_text = raw_bytes[:8192].decode("utf-8", errors="ignore").lower()
    head_stripped = head_text.lstrip()

    blocked_by_waf = any(sig in head_text for sig in WAF_SIGNATURES)
    requires_auth = any(sig in head_text for sig in AUTH_WALL_SIGNATURES)

    if blocked_by_waf:
        return (
            f"Blocked by WAF/Cloudflare anti-bot challenge at {url or 'source'}",
            False,
            True,
        )

    is_html_ct = "text/html" in ct_lower or "application/xhtml" in ct_lower
    is_html_body = any(head_stripped.startswith(sig) for sig in HTML_SIGNATURES) or (
        "<html" in head_text[:1024] and ("<body" in head_text or "<head" in head_text)
    )

    if is_html_ct or is_html_body:
        if requires_auth:
            return (
                "Returned an HTML login/authentication wall instead of dataset content",
                True,
                False,
            )
        return (
            "Returned an HTML webpage instead of machine-readable dataset content",
            False,
            False,
        )

    # JSON API error payload masquerading as 200 OK
    if head_stripped.startswith("{") and len(raw_bytes) < 2048:
        try:
            obj = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
            if isinstance(obj, dict):
                err_keys = {"error", "errors", "detail", "message"}
                if err_keys.intersection(obj.keys()) and not any(
                    k in obj for k in ("data", "records", "results", "serie", "features", "result")
                ):
                    msg = str(
                        obj.get("error")
                        or obj.get("detail")
                        or obj.get("message")
                        or obj.get("errors")
                    )
                    auth_flag = any(sig in msg.lower() for sig in AUTH_WALL_SIGNATURES)
                    return f"JSON error response: {msg[:200]}", auth_flag, False
        except json.JSONDecodeError:
            pass

    return None, False, False


def sniff_csv_delimiter(sample_text: str) -> str:
    """Detect CSV delimiter reliably across comma, semicolon (Chile/LatAm), tab, and pipe.

    Handles leading preamble/title lines that may have fewer (or zero) delimiters than
    the actual tabular body by scoring each candidate delimiter against its modal
    multi-column width across the sampled lines.
    """
    lines = [line for line in sample_text.splitlines() if line.strip()][:30]
    if not lines:
        return ","

    candidates = [",", ";", "\t", "|"]
    best_delim = ","
    best_score = -1.0

    for delim in candidates:
        counts: list[int] = []
        populated_counts: list[int] = []
        for line in lines:
            try:
                parsed = next(csv.reader([line], delimiter=delim))
                counts.append(len(parsed))
                populated_counts.append(sum(1 for cell in parsed if cell.strip()))
            except csv.Error:
                counts.append(0)
                populated_counts.append(0)
        multi_col_counts = [c for c in counts if c > 1]
        if not multi_col_counts:
            continue
        # Modal column width (>1), preferring higher frequency then wider tables
        freq: dict[int, int] = {}
        for c in multi_col_counts:
            freq[c] = freq.get(c, 0) + 1
        mode_cols, mode_hits = max(freq.items(), key=lambda kv: (kv[1], kv[0]))
        if len(lines) >= 2 and mode_hits < 2:
            continue
        consistency_ratio = mode_hits / max(len(lines), 1)
        populated_rows = sum(
            1
            for c, pop in zip(counts, populated_counts, strict=False)
            if c == mode_cols and pop >= 2
        )
        populated_ratio = populated_rows / max(len(lines), 1)
        score = consistency_ratio * 80.0 + populated_ratio * 30.0 + min(mode_cols, 30) * 0.5
        if score > best_score:
            best_score = score
            best_delim = delim

    if best_score > 0:
        return best_delim

    try:
        dialect = csv.Sniffer().sniff("\n".join(lines[:10]), delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ","


def detect_csv_header_row(rows: list[list[str]], *, max_scan_rows: int = 25) -> int:
    """Detect the 0-based row index of the real CSV header, skipping banner/title preambles.

    Many Latin American / Chilean government CSV exports (e.g., datos.gob.cl / IPS / INE)
    prepend 1-5 title/subtitle/unit rows like `BONO INVIERNO ;;;;;;;;`, `may-24;;;;;;;;`,
    `(monto en miles de $);;;;;;;;` before the actual multi-column header row.
    """
    if not rows:
        return 0
    scan = rows[:max_scan_rows]
    populated_widths = [
        sum(1 for cell in row if cell.strip().lstrip("\ufeff"))
        for row in scan
    ]
    max_populated = max(populated_widths, default=0)
    if max_populated <= 1:
        for idx, width in enumerate(populated_widths):
            if width > 0:
                return idx
        return 0

    # Determine typical table width from rows with >= 2 populated cells
    multi_widths = [w for w in populated_widths if w >= 2]
    freq: dict[int, int] = {}
    for w in multi_widths:
        freq[w] = freq.get(w, 0) + 1
    target_width = max(freq.items(), key=lambda kv: (kv[1], kv[0]))[0]
    min_header_cells = max(2, (target_width * 3 + 4) // 5)

    for idx, width in enumerate(populated_widths):
        if width >= min_header_cells:
            return idx

    for idx, width in enumerate(populated_widths):
        if width >= 2:
            return idx
    return 0


def _extract_json_records(payload: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalize common open-data JSON shapes into a list of flat-ish row dicts."""
    warnings: list[str] = []

    # World Bank API v2 format: [metadata_dict, [records...]]
    if (
        isinstance(payload, list)
        and len(payload) == 2
        and isinstance(payload[0], dict)
        and isinstance(payload[1], list)
        and ("page" in payload[0] or "pages" in payload[0] or "total" in payload[0])
    ):
        raw_records = payload[1]
        flattened: list[dict[str, Any]] = []
        for item in raw_records:
            if not isinstance(item, dict):
                continue
            row: dict[str, Any] = {}
            for key, val in item.items():
                if isinstance(val, dict) and "value" in val:
                    row[f"{key}_id"] = val.get("id")
                    row[key] = val.get("value")
                else:
                    row[key] = val
            flattened.append(row)
        return flattened, warnings

    # Direct list of dicts
    if isinstance(payload, list):
        dict_rows = [r for r in payload if isinstance(r, dict)]
        if dict_rows:
            return dict_rows, warnings
        return [], ["JSON list does not contain record objects"]

    if isinstance(payload, dict):
        # GeoJSON FeatureCollection
        if payload.get("type") == "FeatureCollection" and isinstance(payload.get("features"), list):
            rows = []
            for feat in payload["features"]:
                if isinstance(feat, dict) and isinstance(feat.get("properties"), dict):
                    rows.append(dict(feat["properties"]))
            return rows, warnings

        # CKAN datastore_search shape: {"result": {"records": [...]}}
        if isinstance(payload.get("result"), dict) and isinstance(
            payload["result"].get("records"), list
        ):
            return [r for r in payload["result"]["records"] if isinstance(r, dict)], warnings

        # mindicador.cl & common REST wrappers
        for key in ("serie", "records", "data", "results", "items", "rows", "values"):
            candidate = payload.get(key)
            if isinstance(candidate, list) and candidate and isinstance(candidate[0], dict):
                return [r for r in candidate if isinstance(r, dict)], warnings

    return [], ["Could not locate a tabular record array in JSON payload"]


def _inspect_xlsx_openpyxl(file_path: Path, max_sample_rows: int = 5) -> TabularInspection | None:
    """Inspect `.xlsx` via `openpyxl` (`read_only=True`), choosing the densest tabular sheet."""
    try:
        import openpyxl  # type: ignore[import-not-found]
    except ImportError:
        return None

    wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
    best_sheet_rows: list[list[Any]] = []
    best_score = -1
    best_sheet_name = ""
    best_header_idx = 0
    best_preamble: list[str] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            non_empty_rows: list[list[Any]] = []
            for row_vals in ws.iter_rows(values_only=True):
                cleaned = ["" if v is None else str(v).strip() for v in row_vals]
                # Trim trailing empty cells
                while cleaned and cleaned[-1] == "":
                    cleaned.pop()
                if any(cleaned):
                    non_empty_rows.append(cleaned)
            if len(non_empty_rows) < 2:
                continue
            # Detect first row with >= 2 non-empty cells as header (skips ministry cover title lines)
            header_idx = 0
            for idx, r in enumerate(non_empty_rows[:15]):
                if sum(1 for cell in r if cell) >= 2:
                    header_idx = idx
                    break
            candidate_rows = non_empty_rows[header_idx:]
            if len(candidate_rows) < 2:
                continue
            col_count = len(candidate_rows[0])
            row_count = len(candidate_rows) - 1
            # Prefer wider multi-column tables over single-column institutional cover sheets
            density_score = row_count * col_count if col_count >= 2 else row_count // 10
            if density_score > best_score:
                best_score = density_score
                best_sheet_rows = candidate_rows
                best_sheet_name = sheet_name
                best_header_idx = header_idx
                best_preamble = [" ".join(r).strip() for r in non_empty_rows[:header_idx] if any(r)][:5]
    finally:
        wb.close()

    if not best_sheet_rows:
        return TabularInspection(
            file_format="xlsx",
            encoding="binary",
            row_count=0,
            column_names=[],
            warnings=["Workbook contains no populated tabular worksheets"],
        )

    columns = [c.strip() or f"col_{idx}" for idx, c in enumerate(best_sheet_rows[0])]
    data_rows = best_sheet_rows[1:]
    samples = [
        {columns[idx]: (row[idx] if idx < len(row) else "") for idx in range(len(columns))}
        for row in data_rows[:max_sample_rows]
    ]
    warnings = [f"Selected densest worksheet: {best_sheet_name}"] if best_sheet_name else []
    return TabularInspection(
        file_format="xlsx",
        encoding="binary",
        header_row_index=best_header_idx,
        sheet_name=best_sheet_name or None,
        preamble_lines=best_preamble,
        row_count=len(data_rows),
        column_names=columns,
        sample_rows=samples,
        warnings=warnings,
    )


def _inspect_xlsx_stdlib(file_path: Path, max_sample_rows: int = 5) -> TabularInspection:
    """Pure-Python `.xlsx` inspector using stdlib zipfile + ElementTree (no external deps needed)."""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(file_path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.findall("main:si", ns):
                text_parts = [t.text or "" for t in si.findall(".//main:t", ns)]
                shared_strings.append("".join(text_parts))

        sheet_names = sorted(
            name
            for name in zf.namelist()
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
        )
        if not sheet_names:
            raise ValueError("XLSX archive contains no worksheets")

        sheet_root = ET.fromstring(zf.read(sheet_names[0]))
        rows_raw: list[list[str]] = []
        for row_el in sheet_root.findall(".//main:sheetData/main:row", ns):
            vals: list[str] = []
            for cell in row_el.findall("main:c", ns):
                cell_type = cell.attrib.get("t", "")
                val_el = cell.find("main:v", ns)
                if cell_type == "inlineStr":
                    t_el = cell.find(".//main:t", ns)
                    vals.append(t_el.text if t_el is not None and t_el.text else "")
                elif val_el is not None and val_el.text is not None:
                    raw_val = val_el.text
                    if cell_type == "s" and raw_val.isdigit():
                        idx = int(raw_val)
                        vals.append(shared_strings[idx] if idx < len(shared_strings) else raw_val)
                    else:
                        vals.append(raw_val)
                else:
                    vals.append("")
            if any(v.strip() for v in vals):
                rows_raw.append(vals)

    if not rows_raw:
        return TabularInspection(
            file_format="xlsx",
            encoding="binary",
            row_count=0,
            column_names=[],
            warnings=["Worksheet is empty"],
        )

    columns = [c.strip() or f"col_{idx}" for idx, c in enumerate(rows_raw[0])]
    data_rows = rows_raw[1:]
    samples = [
        {
            columns[idx]: (row[idx] if idx < len(row) else "")
            for idx in range(len(columns))
        }
        for row in data_rows[:max_sample_rows]
    ]
    return TabularInspection(
        file_format="xlsx",
        encoding="binary",
        row_count=len(data_rows),
        column_names=columns,
        sample_rows=samples,
    )


def inspect_tabular_file(
    file_path: Path,
    *,
    content_type: str | None = None,
    max_sample_rows: int = 5,
) -> TabularInspection:
    """Inspect a local dataset file (CSV, TSV, JSON, GeoJSON, XLSX, Parquet) deterministically."""
    raw_bytes = file_path.read_bytes()
    suffix = file_path.suffix.lower()
    ct_lower = (content_type or "").lower()

    # Parquet check
    if suffix == ".parquet" or raw_bytes[:4] == b"PAR1":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            pf = pq.ParquetFile(file_path)
            cols = list(pf.schema_arrow.names)
            total_rows = pf.metadata.num_rows
            table = pf.read_row_group(0) if pf.num_row_groups > 0 else None
            samples = table.slice(0, max_sample_rows).to_pylist() if table is not None else []
            return TabularInspection(
                file_format="parquet",
                encoding="binary",
                row_count=total_rows,
                column_names=cols,
                sample_rows=samples,
            )
        except ImportError:
            return TabularInspection(
                file_format="parquet",
                encoding="binary",
                row_count=0,
                column_names=[],
                warnings=["pyarrow not installed in host environment; inspect parquet inside workspace .venv"],
            )

    # XLSX check (prefer openpyxl read_only multi-sheet selector, fallback to stdlib XML)
    if (
        suffix == ".xlsx"
        or "spreadsheetml" in ct_lower
        or (raw_bytes[:4] == b"PK\x03\x04" and suffix != ".zip")
    ):
        openpyxl_result = _inspect_xlsx_openpyxl(file_path, max_sample_rows=max_sample_rows)
        if openpyxl_result is not None:
            return openpyxl_result
        return _inspect_xlsx_stdlib(file_path, max_sample_rows=max_sample_rows)

    encoding = detect_encoding(raw_bytes)
    text = raw_bytes.decode(encoding, errors="replace")

    # JSON / GeoJSON / JSONL
    stripped = text.lstrip()
    if suffix in {".json", ".geojson", ".jsonl"} or "json" in ct_lower or stripped.startswith(("{", "[")):
        if suffix == ".jsonl":
            records = []
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            cols = list(records[0].keys()) if records else []
            return TabularInspection(
                file_format="jsonl",
                encoding=encoding,
                row_count=len(records),
                column_names=cols,
                sample_rows=records[:max_sample_rows],
            )
        try:
            payload = json.loads(text)
            records, warnings = _extract_json_records(payload)
            cols: list[str] = []
            for rec in records[:20]:
                for k in rec:
                    if k not in cols:
                        cols.append(str(k))
            return TabularInspection(
                file_format="geojson" if suffix == ".geojson" else "json",
                encoding=encoding,
                row_count=len(records),
                column_names=cols,
                sample_rows=records[:max_sample_rows],
                warnings=warnings,
            )
        except json.JSONDecodeError:
            if suffix in {".json", ".geojson"}:
                raise

    # CSV / TSV / delimited text
    delimiter = "\t" if suffix == ".tsv" else sniff_csv_delimiter(text[:16384])
    all_rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    header_idx = detect_csv_header_row(all_rows)
    preamble_lines: list[str] = []
    for raw_pre in all_rows[:header_idx]:
        non_empty = [cell.strip().lstrip("\ufeff") for cell in raw_pre if cell.strip().lstrip("\ufeff")]
        if non_empty:
            preamble_lines.append(" | ".join(non_empty))

    header_raw = all_rows[header_idx] if header_idx < len(all_rows) else []
    header = [col.strip().lstrip("\ufeff") or f"col_{i}" for i, col in enumerate(header_raw)]
    row_count = 0
    samples: list[dict[str, Any]] = []
    for row in all_rows[header_idx + 1 :]:
        if not row or not any(cell.strip() for cell in row):
            continue
        row_count += 1
        if len(samples) < max_sample_rows:
            samples.append(
                {
                    header[i]: (row[i].strip() if i < len(row) else "")
                    for i in range(len(header))
                }
            )

    warnings: list[str] = []
    if header_idx > 0:
        warnings.append(
            f"Skipped {header_idx} preamble/title row(s) before CSV header (use skiprows={header_idx})."
        )

    return TabularInspection(
        file_format="tsv" if delimiter == "\t" else "csv",
        encoding=encoding,
        delimiter=delimiter,
        header_row_index=header_idx,
        preamble_lines=preamble_lines[:10],
        row_count=row_count,
        column_names=header,
        sample_rows=samples,
        warnings=warnings,
    )


def _infer_filename(url: str, content_type: str | None, filename_hint: str | None) -> str:
    if filename_hint:
        cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", filename_hint).strip("_")
        if cleaned:
            return cleaned

    parsed = urlparse(url)
    base = unquote(Path(parsed.path).name)
    base = re.sub(r"[^a-zA-Z0-9._-]+", "_", base).strip("_")

    ct = (content_type or "").lower()
    ext_from_ct = ""
    if "csv" in ct:
        ext_from_ct = ".csv"
    elif "tab-separated" in ct or "tsv" in ct:
        ext_from_ct = ".tsv"
    elif "json" in ct:
        ext_from_ct = ".json"
    elif "spreadsheetml" in ct or "excel" in ct:
        ext_from_ct = ".xlsx"
    elif "zip" in ct:
        ext_from_ct = ".zip"

    if not base or base in {"api", "download", "export", "data"}:
        host_slug = re.sub(r"[^a-zA-Z0-9]+", "_", parsed.netloc).strip("_") or "dataset"
        return f"{host_slug}{ext_from_ct or '.csv'}"

    if "." not in base and ext_from_ct:
        return f"{base}{ext_from_ct}"
    return base


def _maybe_extract_tabular_from_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    max_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES,
) -> Path:
    """Extract all tabular + dictionary files from a ZIP (with zip-bomb cap) and return primary file."""
    tabular_exts = {".csv", ".tsv", ".json", ".xlsx"}
    aux_exts = {".txt", ".md"}
    with zipfile.ZipFile(zip_path, "r") as zf:
        tabular_candidates = [
            info
            for info in zf.infolist()
            if not info.is_dir()
            and not info.filename.startswith("__MACOSX")
            and Path(info.filename).suffix.lower() in tabular_exts
        ]
        if not tabular_candidates:
            raise ValueError("ZIP archive contains no supported tabular files (csv/tsv/json/xlsx)")

        aux_candidates = [
            info
            for info in zf.infolist()
            if not info.is_dir()
            and not info.filename.startswith("__MACOSX")
            and Path(info.filename).suffix.lower() in aux_exts
            and info.file_size <= 2 * 1024 * 1024
        ]
        ordered = sorted(tabular_candidates, key=lambda item: item.file_size, reverse=True)
        primary_info = ordered[0]
        if primary_info.file_size > max_uncompressed_bytes:
            raise ValueError(
                f"ZIP member '{primary_info.filename}' declares {primary_info.file_size} uncompressed bytes "
                f"(exceeds limit {max_uncompressed_bytes})"
            )

        cumulative_written = 0
        primary_extracted: Path | None = None
        for member in [*ordered, *aux_candidates[:4]]:
            if cumulative_written + member.file_size > max_uncompressed_bytes:
                if member is primary_info:
                    raise ValueError(
                        f"ZIP member '{member.filename}' exceeded uncompressed cap ({max_uncompressed_bytes} bytes)"
                    )
                continue
            safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(member.filename).name)
            extracted_path = dest_dir / safe_name
            with zf.open(member, "r") as src, extracted_path.open("wb") as dst:
                while True:
                    chunk = src.read(65536)
                    if not chunk:
                        break
                    cumulative_written += len(chunk)
                    if cumulative_written > max_uncompressed_bytes:
                        dst.close()
                        extracted_path.unlink(missing_ok=True)
                        if member is primary_info:
                            raise ValueError(
                                f"ZIP member '{member.filename}' exceeded uncompressed cap ({max_uncompressed_bytes} bytes)"
                            )
                        break
                    dst.write(chunk)
            if member is primary_info:
                primary_extracted = extracted_path

        assert primary_extracted is not None
        return primary_extracted


def download_and_verify_dataset(
    *,
    url: str,
    dest_dir: Path,
    source_name: str,
    license_name: str = "Unknown / Public Portal",
    min_rows: int = 30,
    max_size_mb: int = 25,
    filename_hint: str | None = None,
    headers: dict[str, str] | None = None,
    timeout_seconds: float = 20.0,
    client: httpx.Client | None = None,
) -> VerifiedDataFile:
    """Download a real open-data file, reject HTML/WAF/auth walls, verify schema and SHA-256."""
    # SSRF guard: block private/loopback/link-local/metadata targets (skip DNS lookup when a test client is injected)
    validate_public_url(url, resolve_dns=(client is None))
    dest_dir.mkdir(parents=True, exist_ok=True)
    req_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        req_headers.update(headers)

    def _validate_redirect_hook(request: httpx.Request) -> None:
        validate_public_url(str(request.url), resolve_dns=True)

    max_bytes = max_size_mb * 1024 * 1024
    owns_client = client is None
    http_client = client or httpx.Client(
        timeout=timeout_seconds,
        follow_redirects=True,
        headers=req_headers,
        event_hooks={"request": [_validate_redirect_hook]},
    )

    try:
        try:
            with http_client.stream("GET", url, headers=req_headers) as response:
                status_code = response.status_code
                content_type = response.headers.get("content-type")

                if status_code in (401, 407):
                    raise DataDownloadError(
                        f"HTTP {status_code} authentication required for {url}",
                        url=url,
                        http_status=status_code,
                        requires_auth=True,
                    )
                if status_code == 403:
                    body_preview = b""
                    for chunk in response.iter_bytes():
                        body_preview += chunk
                        if len(body_preview) >= 4096:
                            break
                    reason, req_auth, is_waf = detect_fake_html_or_waf(body_preview, content_type, url)
                    raise DataDownloadError(
                        reason or f"HTTP 403 Forbidden at {url}",
                        url=url,
                        http_status=403,
                        requires_auth=req_auth or not is_waf,
                        blocked_by_waf=is_waf,
                    )
                if status_code >= 400:
                    raise DataDownloadError(
                        f"HTTP {status_code} error downloading {url}",
                        url=url,
                        http_status=status_code,
                    )

                chunks: list[bytes] = []
                total_read = 0
                for chunk in response.iter_bytes():
                    total_read += len(chunk)
                    if total_read > max_bytes:
                        raise DataDownloadError(
                            f"Dataset exceeds max_size_mb={max_size_mb} MB limit ({url})",
                            url=url,
                            http_status=status_code,
                        )
                    chunks.append(chunk)
                raw_bytes = b"".join(chunks)
                final_url = str(response.url)
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise DataDownloadError(
                f"HTTP transport error for {url}: {exc}",
                url=url,
            ) from exc
    finally:
        if owns_client:
            http_client.close()

    # Guardrail: reject HTML error/login pages, WAF challenges, PDFs, or empty bodies
    reject_reason, req_auth, is_waf = detect_fake_html_or_waf(raw_bytes, content_type, final_url)
    if reject_reason is not None:
        raise DataDownloadError(
            reject_reason,
            url=final_url,
            http_status=status_code,
            requires_auth=req_auth,
            blocked_by_waf=is_waf,
        )

    filename = _infer_filename(final_url, content_type, filename_hint)
    target_path = dest_dir / filename
    if target_path.exists():
        stem = target_path.stem
        suffix = target_path.suffix
        counter = 2
        while target_path.exists():
            target_path = dest_dir / f"{stem}_{counter}{suffix}"
            counter += 1
    target_path.write_bytes(raw_bytes)

    # Handle ZIP archives containing tabular files transparently
    effective_path = target_path
    if (
        target_path.suffix.lower() == ".zip"
        or ("zip" in (content_type or "").lower() and "spreadsheetml" not in (content_type or "").lower())
    ):
        try:
            effective_path = _maybe_extract_tabular_from_zip(target_path, dest_dir)
            target_path.unlink(missing_ok=True)
        except Exception as exc:
            target_path.unlink(missing_ok=True)
            raise DataDownloadError(
                f"Failed to extract tabular file from ZIP ({final_url}): {exc}",
                url=final_url,
                http_status=status_code,
            ) from exc

    try:
        inspection = inspect_tabular_file(effective_path, content_type=content_type)
    except Exception as exc:
        effective_path.unlink(missing_ok=True)
        raise DataDownloadError(
            f"Downloaded file is not valid tabular data ({final_url}): {exc}",
            url=final_url,
            http_status=status_code,
        ) from exc

    if not inspection.column_names:
        effective_path.unlink(missing_ok=True)
        raise DataDownloadError(
            f"Downloaded dataset has 0 detectable columns ({final_url})",
            url=final_url,
            http_status=status_code,
        )

    if inspection.row_count < min_rows:
        effective_path.unlink(missing_ok=True)
        raise DataDownloadError(
            f"Dataset has only {inspection.row_count} rows (< min_rows={min_rows}) at {final_url}",
            url=final_url,
            http_status=status_code,
        )

    sha256_hex = compute_sha256(effective_path)
    size_bytes = effective_path.stat().st_size

    return VerifiedDataFile(
        local_path=str(effective_path),
        source_name=source_name,
        source_url=final_url,
        downloaded_at_utc=datetime.now(UTC),
        http_status=status_code,
        content_type=content_type,
        sha256=sha256_hex,
        size_bytes=size_bytes,
        row_count=inspection.row_count,
        column_names=inspection.column_names,
        license=license_name,
        encoding=inspection.encoding,
        delimiter=inspection.delimiter,
        header_row_index=inspection.header_row_index,
        sheet_name=inspection.sheet_name,
        preamble_lines=inspection.preamble_lines[:5],
    )
