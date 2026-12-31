"""Agent 7: UXVisualReviewerAgent — Headless browser DOM/geometry/console auditor + multimodal visual critic."""

from __future__ import annotations

import csv
import functools
import http.server
import json
import logging
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from dnr_ds_forge.agents.base import BaseAgent
from dnr_ds_forge.config import CapabilityTier
from dnr_ds_forge.contracts.column_semantics import is_geo_entity_column
from dnr_ds_forge.contracts.column_semantics import (
    is_geo_or_id_code_column as _is_geo_or_id_code_column,
)
from dnr_ds_forge.contracts.pipeline_contracts import (
    ProblemSpecArtifact,
    UXFinding,
    UXReviewArtifact,
    UXReviewDecision,
)
from dnr_ds_forge.sandbox.code_runner import SandboxCodeRunner
from dnr_ds_forge.sandbox.quality_gates import _find_free_port

logger = logging.getLogger(__name__)

# Matches ugly raw multi-underscore technical column names (e.g. eg_elc_accs_zs_without_number_region, ic_elc_outg)
RAW_SNAKE_ID_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+){1,}\b")
# Also catches 2-segment coded metrics like ic_elc or eg_elc when mixed with technical prefixes
TECHNICAL_PREFIX_ID_RE = re.compile(r"\b(?:ic|eg|sp|ny|sh|se|sl|ag|en|er|fp|gc|ne|nv|tx)_[a-z0-9_]+\b")
# Catches unhumanized internal model identifiers (e.g. OLS_Statistical_Inference, Ridge_Econometric_L2, NullMeanBenchmark)
RAW_MODEL_ID_RE = re.compile(
    r"\b(?:"
    r"(?:OLS|Ridge|Lasso|ElasticNet|LightGBM|LGBM|XGB|CatBoost|RandomForest|GradientBoosting|HistGradientBoosting|Linear|Logistic|Dummy|Null)[A-Za-z0-9]*_[A-Za-z0-9_]+"
    r"|NullMeanBenchmark|NaivePersistenceBenchmark|DummyMeanBaseline|DummyRegressor|DummyClassifier"
    r")\b"
)
# Catches internal workflow/versioning jargon that must NEVER appear in public-facing dashboards
INTERNAL_PROCESS_JARGON_RE = re.compile(
    r"(?:"
    r"\bv[1-9]\b"
    r"|\bpeer\s*review\b"
    r"|\biteraci[oó]n\s*(?:v?\d|peer|autom[aá]tica)\b"
    r"|\bronda\s*[1-9]\b"
    r"|\bagente\s*[0-9](?:\.[0-9])?\b"
    r"|\bdnr[- ]ds[- ]forge\b"
    r"|\bds[- ]forge\b"
    r")",
    re.IGNORECASE,
)
_DATE_LABEL_RE = re.compile(
    r"^(?:\d+\.\s*)?(?:\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?|\d{1,2}[-/]\d{1,2}[-/]\d{4}|\d{4}[-\s]?Q[1-4])$",
    re.IGNORECASE,
)
_NON_CATEGORY_COLS = frozenset(
    {
        "fecha", "date", "datetime", "timestamp", "periodo", "period",
        "year", "anio", "ano", "año", "month", "mes", "quarter", "trimestre",
        "semana", "week", "dia", "day", "id", "row_id", "uuid",
        "url", "fuente_url", "source_url", "sha256", "hash",
        "cut", "codigo", "code", "cod", "codigo_region", "cod_region",
        "codigo_comuna", "cod_comuna", "codigo_provincia", "cod_provincia",
    }
)
def is_geo_or_id_code_column(col: str) -> bool:
    """Return True if a column identifier represents a geographic/territorial code, entity, or ID."""
    return _is_geo_or_id_code_column(col) or is_geo_entity_column(col)

CHROME_CANDIDATE_PATHS: tuple[str, ...] = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
)

DOM_AUDIT_JS = """
() => {
  const vw = window.innerWidth;
  const scrollWidth = document.documentElement.scrollWidth;
  const horizontalOverflow = scrollWidth > vw + 4;

  // 0. Tables whose content is clipped inside its wrapper without a mobile card layout
  const clippedTables = [];
  for (const table of document.querySelectorAll('table')) {
    const wrap = table.parentElement;
    if (!wrap) continue;
    const display = window.getComputedStyle(table).display;
    if (display === 'block') continue; // stacked-card layout
    if (table.scrollWidth > wrap.clientWidth + 4 && vw < 640) {
      clippedTables.push(table.id || 'table');
    }
  }

  // 1. Detect overlapping sibling elements inside layout containers
  const overlaps = [];
  const containers = document.querySelectorAll(
    '.bar-row, .bar-item, .bar-header, .kpi-grid, .badge-row, .controls, header, nav, .section-head'
  );
  for (const container of containers) {
    const children = Array.from(container.children).filter((el) => {
      const style = window.getComputedStyle(el);
      if (style.display === 'none' || style.visibility === 'hidden') return false;
      const r = el.getBoundingClientRect();
      return r.width > 1 && r.height > 1;
    });
    for (let i = 0; i < children.length; i++) {
      const a = children[i].getBoundingClientRect();
      for (let j = i + 1; j < children.length; j++) {
        const b = children[j].getBoundingClientRect();
        const xOverlap = Math.min(a.right, b.right) - Math.max(a.left, b.left);
        const yOverlap = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
        if (xOverlap > 4 && yOverlap > 4 && xOverlap * yOverlap > 24) {
          overlaps.push({
            container: container.className || container.tagName,
            first: (children[i].innerText || children[i].className || children[i].tagName).trim().slice(0, 50),
            second: (children[j].innerText || children[j].className || children[j].tagName).trim().slice(0, 50),
            overlapPx: Math.round(xOverlap * yOverlap),
          });
        }
      }
    }
  }

  // 2. Detect text overflowing horizontally out of its own box (classic label-bleeding-into-bar bug)
  const textOverflows = [];
  const labelEls = document.querySelectorAll(
    '.bar-row span, .bar-label, .kpi-value, .kpi-label, h1, h2, h3, th, button, .badge'
  );
  for (const el of labelEls) {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') continue;
    if (style.overflowX === 'auto' || style.overflowX === 'scroll') continue;
    if (el.clientWidth > 0 && el.scrollWidth > el.clientWidth + 6) {
      textOverflows.push({
        tag: el.tagName,
        cls: el.className,
        text: (el.innerText || '').trim().slice(0, 60),
        scrollWidth: Math.round(el.scrollWidth),
        clientWidth: Math.round(el.clientWidth),
      });
    }
  }

  // 3. Collect visible UI labels (headers, chart labels, table headers, KPI subtitles, model names, dropdown options)
  const uiLabels = [];
  for (const el of document.querySelectorAll('h1, h2, h3, th, .bar-label, .bar-row span, option, .kpi-label, .kpi-sub, #comparisons-table td:first-child')) {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') continue;
    const txt = (el.innerText || el.textContent || '').trim();
    if (txt) uiLabels.push(txt.slice(0, 120));
  }

  // 4. Check for broken literal strings in visible table cells & body
  const brokenLiterals = [];
  const bodyText = (document.body.innerText || '');
  for (const token of ['[object Object]', 'undefined']) {
    if (bodyText.includes(token)) brokenLiterals.push(token);
  }
  if (/\\bNaN\\b/.test(bodyText)) brokenLiterals.push('NaN');
  for (const td of document.querySelectorAll('td')) {
    const txt = (td.innerText || '').trim().toLowerCase();
    if (txt === 'null' || txt === 'none' || txt === 'nan') {
      brokenLiterals.push('table_cell:' + txt);
      if (brokenLiterals.length >= 6) break;
    }
  }

  // 5. Check data sections are actually populated
  const emptySections = [];
  const compTable = document.querySelector('#comparisons-table tbody');
  if (compTable && compTable.querySelectorAll('tr').length === 0) {
    emptySections.push('#comparisons-table');
  }
  const recTable = document.querySelector('#records-table tbody');
  if (recTable && recTable.querySelectorAll('tr').length === 0) {
    emptySections.push('#records-table');
  }
  const featChart = document.querySelector('#features-chart');
  if (featChart && featChart.getBoundingClientRect().height < 20) {
    emptySections.push('#features-chart');
  }

  // 6. Inspect rendered category dropdown options for coverage parity (only when visible)
  const catSelect = document.querySelector('#category-filter');
  const catSelectVisible = Boolean(
    catSelect &&
    window.getComputedStyle(catSelect).display !== 'none' &&
    window.getComputedStyle(catSelect).visibility !== 'hidden'
  );
  const categoryOptions = catSelectVisible
    ? Array.from(catSelect.querySelectorAll('option'))
        .map((o) => (o.value || '').trim())
        .filter((v) => v.length > 0)
    : [];

  // 7. Inspect visible ranking items (catch nonsensical date rankings or uniform '1 obs.' pills)
  const rankingSec = document.querySelector('#ranking');
  const rankingVisible = Boolean(
    rankingSec &&
    window.getComputedStyle(rankingSec).display !== 'none' &&
    window.getComputedStyle(rankingSec).visibility !== 'hidden'
  );
  const rankingLabels = rankingVisible
    ? Array.from(document.querySelectorAll('#ranking-chart .bar-label')).map((el) => (el.innerText || '').trim())
    : [];
  const rankingPills = rankingVisible
    ? Array.from(document.querySelectorAll('#ranking-chart .dir-pill')).map((el) => (el.innerText || '').trim())
    : [];
  const rankingMetricOptions = rankingVisible
    ? Array.from(document.querySelectorAll('#ranking-metric-select option'))
        .map((o) => (o.value || '').trim())
        .filter((v) => v.length > 0)
    : [];

  // 8. Count rendered negative feature bars to verify signed coefficients are never flipped positive
  const renderedNegFeatureCount = document.querySelectorAll('#features-chart .bar-fill.neg').length;

  // 9. Collect visible public-facing dashboard copy (excluding footer/URLs) to guard against internal jargon
  const publicCopyTexts = [];
  if (document.title) publicCopyTexts.push(document.title.trim().slice(0, 200));
  for (const el of document.querySelectorAll(
    'h1, h2, h3, .badge, .subtitle, .kpi-label, .kpi-sub, #headline-finding, #citizen-impact, #baseline-summary, #comparisons-table td:first-child'
  )) {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') continue;
    const txt = (el.innerText || el.textContent || '').trim();
    if (txt) publicCopyTexts.push(txt.slice(0, 400));
  }

  return {
    viewportWidth: vw,
    scrollWidth,
    horizontalOverflow,
    clippedTables,
    overlaps: overlaps.slice(0, 10),
    textOverflows: textOverflows.slice(0, 10),
    uiLabels,
    publicCopyTexts,
    brokenLiterals: [...new Set(brokenLiterals)],
    emptySections,
    hasCategoryFilter: catSelectVisible,
    categoryOptions,
    rankingVisible,
    rankingLabels,
    rankingPills,
    rankingMetricOptions,
    renderedNegFeatureCount,
  };
}
"""


@dataclass
class BrowserUXAuditResult:
    """Deterministic Playwright browser audit across Desktop and Mobile viewports."""

    audited_url: str
    findings: list[UXFinding] = field(default_factory=list)
    console_error_count: int = 0
    failed_request_count: int = 0
    overlap_count: int = 0
    horizontal_overflow_viewports: list[str] = field(default_factory=list)
    raw_identifier_leaks: list[str] = field(default_factory=list)
    rendered_category_count: int = 0
    expected_category_count: int | None = None
    screenshot_paths: list[Path] = field(default_factory=list)
    interaction_checks_passed: bool = True

    @property
    def deterministic_passed(self) -> bool:
        return not any(f.severity == "critical" for f in self.findings)


def find_browser_executable() -> str | None:
    """Locate an installed Chrome/Chromium binary to avoid downloading redundant browsers."""
    for candidate in CHROME_CANDIDATE_PATHS:
        if Path(candidate).is_file():
            return candidate
    for cmd in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        found = shutil.which(cmd)
        if found:
            return found
    return None


@contextmanager
def _serve_local_app(
    workspace_dir: Path,
    target_platform: Literal["hf_spaces", "vercel"],
    *,
    code_runner: SandboxCodeRunner | None = None,
    startup_timeout_seconds: int = 30,
):
    """Temporarily serve the workspace app locally on 127.0.0.1 and yield its URL."""
    ws = workspace_dir.resolve()
    if target_platform == "vercel":
        app_dir = ws / "app"

        class _QuietHandler(http.server.SimpleHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

        handler_cls = functools.partial(_QuietHandler, directory=str(app_dir))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{port}/"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        return

    # Streamlit route
    runner = code_runner or SandboxCodeRunner(ws)
    python_exe = runner.venv_manager.ensure_venv()
    port = _find_free_port()
    env = runner.venv_manager.build_env(
        extra_env={"STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}
    )
    proc = subprocess.Popen(
        [
            str(python_exe),
            "-m",
            "streamlit",
            "run",
            str(ws / "app" / "main.py"),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(ws),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    url = f"http://127.0.0.1:{port}/"
    health_url = f"http://127.0.0.1:{port}/_stcore/health"
    deadline = time.monotonic() + startup_timeout_seconds
    ready = False
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(0.5)
        if not ready:
            raise RuntimeError(f"Streamlit failed to start for UX audit at {url}")
        yield url
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate(timeout=5)


def extract_raw_identifier_leaks(labels: list[str]) -> list[str]:
    """Identify raw snake_case column/model identifiers exposed in visible UI labels."""
    leaks: list[str] = []
    seen: set[str] = set()
    for text in labels:
        for pattern in (RAW_SNAKE_ID_RE, TECHNICAL_PREFIX_ID_RE, RAW_MODEL_ID_RE):
            for match in pattern.findall(text):
                if match not in seen:
                    seen.add(match)
                    leaks.append(match)
    return leaks


def extract_internal_jargon_leaks(texts: list[str]) -> list[str]:
    """Identify internal iteration/pipeline jargon (e.g. `v2`, `Peer Review`, `Agente 5`) in public UI copy."""
    leaks: list[str] = []
    seen: set[str] = set()
    for text in texts:
        for match in INTERNAL_PROCESS_JARGON_RE.findall(text):
            norm = " ".join(match.split()).lower()
            if norm and norm not in seen:
                seen.add(norm)
                leaks.append(match.strip())
    return leaks


def load_expected_negative_feature_count(workspace_dir: Path) -> int:
    """Count top features with negative `standardized_beta` in `app/data/bundle.json`."""
    bundle_json = workspace_dir.resolve() / "app" / "data" / "bundle.json"
    if not bundle_json.is_file():
        return 0
    try:
        bundle = json.loads(bundle_json.read_text(encoding="utf-8"))
        feats = (bundle.get("top_features") or [])[:10]
        return sum(
            1
            for item in feats
            if isinstance(item.get("standardized_beta"), (int, float))
            and float(item["standardized_beta"]) < 0
        )
    except Exception:
        return 0


def load_expected_categories(workspace_dir: Path) -> set[str]:
    """Read ground-truth unique category values from `data/processed/dataset_clean.csv`."""
    ws = workspace_dir.resolve()
    clean_csv = ws / "data" / "processed" / "dataset_clean.csv"
    if not clean_csv.is_file():
        return set()

    preferred_col: str | None = None
    bundle_json = ws / "app" / "data" / "bundle.json"
    if bundle_json.is_file():
        try:
            bundle_obj = json.loads(bundle_json.read_text(encoding="utf-8"))
            if "category_column" in bundle_obj:
                preferred_col = str(bundle_obj.get("category_column") or "")
        except Exception:
            preferred_col = None

    # Bundle explicitly determined this dataset has no categorical dimension (e.g. pure time series)
    if preferred_col == "":
        return set()

    with clean_csv.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        cols = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows or not cols:
        return set()

    cat_col = preferred_col if (preferred_col and preferred_col in cols) else ""
    if not cat_col:
        for col in cols:
            low = col.strip().lower()
            if low in _NON_CATEGORY_COLS or low.endswith(("_date", "_fecha", "_id", "_url")):
                continue
            sample = [r.get(col) for r in rows[:200] if r.get(col)]
            if sample:
                all_non_numeric = True
                for v in sample:
                    try:
                        float(v)
                        all_non_numeric = False
                        break
                    except ValueError:
                        continue
                if all_non_numeric:
                    date_hits = sum(1 for v in sample if _DATE_LABEL_RE.match(str(v).strip()))
                    if date_hits / len(sample) >= 0.6:
                        continue
                    cat_col = col
                    break
    if not cat_col:
        return set()
    return {str(r[cat_col]).strip() for r in rows if r.get(cat_col) and str(r[cat_col]).strip()}


def audit_url_with_browser(
    url: str,
    *,
    screenshots_dir: Path | None = None,
    wait_after_load_ms: int = 900,
    expected_categories: set[str] | None = None,
    expected_negative_feature_count: int = 0,
) -> BrowserUXAuditResult:
    """Run deterministic Desktop (1440x900) and Mobile (390x844) browser UX audit."""
    from playwright.sync_api import sync_playwright

    result = BrowserUXAuditResult(
        audited_url=url,
        expected_category_count=len(expected_categories) if expected_categories else None,
    )
    if screenshots_dir is not None:
        screenshots_dir.mkdir(parents=True, exist_ok=True)

    executable = find_browser_executable()
    launch_kwargs: dict[str, Any] = {"headless": True}
    if executable:
        launch_kwargs["executable_path"] = executable

    viewports: tuple[tuple[Literal["desktop", "mobile"], int, int], ...] = (
        ("desktop", 1440, 900),
        ("mobile", 390, 844),
    )
    all_raw_leaks: set[str] = set()
    all_jargon_leaks: set[str] = set()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(**launch_kwargs)
        try:
            for vp_name, width, height in viewports:
                context = browser.new_context(viewport={"width": width, "height": height})
                page = context.new_page()

                console_errors: list[str] = []
                failed_requests: list[str] = []

                page.on(
                    "console",
                    lambda msg, errs=console_errors: errs.append(msg.text)
                    if msg.type == "error"
                    else None,
                )
                page.on(
                    "pageerror",
                    lambda exc, errs=console_errors: errs.append(str(exc)),
                )
                page.on(
                    "response",
                    lambda resp, fails=failed_requests: fails.append(
                        f"HTTP {resp.status} {resp.url}"
                    )
                    if resp.status >= 400 and "favicon" not in resp.url
                    else None,
                )

                page.goto(url, wait_until="networkidle", timeout=30_000)
                page.wait_for_timeout(wait_after_load_ms)

                metrics: dict[str, Any] = page.evaluate(DOM_AUDIT_JS)

                # Interactive smoke test on desktop viewport
                if vp_name == "desktop":
                    try:
                        search = page.locator("#search-input")
                        if search.count() > 0:
                            search.fill("Chile")
                            page.wait_for_timeout(150)
                            search.fill("")
                            page.wait_for_timeout(150)
                        cat_sel = page.locator("#category-filter")
                        if cat_sel.count() > 0 and cat_sel.is_visible():
                            opts = cat_sel.locator("option").count()
                            if opts > 1:
                                cat_sel.select_option(index=1)
                                page.wait_for_timeout(150)
                                cat_sel.select_option(index=0)
                        rank_sel = page.locator("#ranking-metric-select")
                        if rank_sel.count() > 0 and rank_sel.is_visible():
                            opts = rank_sel.locator("option").count()
                            if opts > 1:
                                rank_sel.select_option(index=1)
                                page.wait_for_timeout(150)
                                rank_sel.select_option(index=0)
                        temp_sel = page.locator("#temporal-metric-select")
                        if temp_sel.count() > 0 and temp_sel.is_visible():
                            opts = temp_sel.locator("option").count()
                            if opts > 1:
                                temp_sel.select_option(index=1)
                                page.wait_for_timeout(150)
                                temp_sel.select_option(index=0)
                    except Exception as exc:
                        result.interaction_checks_passed = False
                        result.findings.append(
                            UXFinding(
                                code="INTERACTION_ERROR",
                                severity="critical",
                                viewport="desktop",
                                location="interactive_controls",
                                message=f"Interactive filter/search smoke check failed: {exc}",
                            )
                        )

                # Capture full-page screenshot for visual inspection & multimodal review
                if screenshots_dir is not None:
                    shot_path = screenshots_dir / f"ux_{vp_name}_{width}.png"
                    page.screenshot(path=str(shot_path), full_page=True)
                    result.screenshot_paths.append(shot_path)

                # Aggregate findings for this viewport
                result.console_error_count += len(console_errors)
                for err in console_errors[:5]:
                    result.findings.append(
                        UXFinding(
                            code="JS_CONSOLE_ERROR",
                            severity="critical",
                            viewport=vp_name,
                            location="browser_console",
                            message=f"JavaScript console/runtime error: {err[:220]}",
                        )
                    )

                result.failed_request_count += len(failed_requests)
                for freq in failed_requests[:5]:
                    result.findings.append(
                        UXFinding(
                            code="FAILED_NETWORK_REQUEST",
                            severity="critical",
                            viewport=vp_name,
                            location="network",
                            message=f"Failed resource request: {freq[:220]}",
                        )
                    )

                if metrics.get("horizontalOverflow"):
                    result.horizontal_overflow_viewports.append(vp_name)
                    result.findings.append(
                        UXFinding(
                            code="HORIZONTAL_OVERFLOW",
                            severity="critical",
                            viewport=vp_name,
                            location="document",
                            message=(
                                f"Horizontal overflow on {vp_name}: scrollWidth="
                                f"{metrics.get('scrollWidth')}px > viewport={metrics.get('viewportWidth')}px."
                            ),
                        )
                    )

                for tbl in metrics.get("clippedTables", []):
                    result.findings.append(
                        UXFinding(
                            code="TABLE_CLIPPED_ON_MOBILE",
                            severity="critical",
                            viewport=vp_name,
                            location=f"#{tbl}",
                            message=(
                                f"Table `{tbl}` is clipped horizontally on {vp_name} without a stacked-card "
                                "layout; metric columns are hidden from the user."
                            ),
                        )
                    )

                for ov in metrics.get("overlaps", []):
                    result.overlap_count += 1
                    result.findings.append(
                        UXFinding(
                            code="ELEMENT_OVERLAP",
                            severity="critical",
                            viewport=vp_name,
                            location=str(ov.get("container", "layout")),
                            message=(
                                f"Visual overlap ({ov.get('overlapPx')}px²) between "
                                f"'{ov.get('first')}' and '{ov.get('second')}'."
                            ),
                        )
                    )

                for tov in metrics.get("textOverflows", []):
                    result.overlap_count += 1
                    result.findings.append(
                        UXFinding(
                            code="ELEMENT_TEXT_OVERFLOW",
                            severity="critical",
                            viewport=vp_name,
                            location=str(tov.get("cls") or tov.get("tag")),
                            message=(
                                f"Text '{tov.get('text')}' overflows its container "
                                f"({tov.get('scrollWidth')}px > {tov.get('clientWidth')}px)."
                            ),
                        )
                    )

                for lit in metrics.get("brokenLiterals", []):
                    result.findings.append(
                        UXFinding(
                            code="BROKEN_DATA_LITERAL",
                            severity="critical",
                            viewport=vp_name,
                            location="dom_text",
                            message=f"Broken literal `{lit}` rendered visibly to the user.",
                        )
                    )

                for empty_sec in metrics.get("emptySections", []):
                    result.findings.append(
                        UXFinding(
                            code="EMPTY_DATA_SECTION",
                            severity="critical",
                            viewport=vp_name,
                            location=str(empty_sec),
                            message=f"Expected data section `{empty_sec}` rendered empty.",
                        )
                    )

                raw_leaks = extract_raw_identifier_leaks(metrics.get("uiLabels", []))
                for leak in raw_leaks:
                    all_raw_leaks.add(leak)

                jargon_leaks = extract_internal_jargon_leaks(metrics.get("publicCopyTexts", []))
                for jleak in jargon_leaks:
                    all_jargon_leaks.add(jleak)

                if vp_name == "desktop" and metrics.get("rankingVisible"):
                    r_labels = [str(x).strip() for x in (metrics.get("rankingLabels") or []) if str(x).strip()]
                    r_pills = [str(x).strip().lower() for x in (metrics.get("rankingPills") or []) if str(x).strip()]
                    if r_labels and sum(1 for lbl in r_labels if _DATE_LABEL_RE.match(lbl)) / len(r_labels) >= 0.6:
                        result.findings.append(
                            UXFinding(
                                code="DATE_RANKING_NONSENSE",
                                severity="critical",
                                viewport="both",
                                location="#ranking",
                                message=(
                                    "Ranking section displays date strings as entity categories "
                                    f"(e.g. {', '.join(r_labels[:3])}); hide #ranking for pure time series."
                                ),
                            )
                        )
                    elif r_pills and all(p == "1 obs." for p in r_pills):
                        result.findings.append(
                            UXFinding(
                                code="REDUNDANT_SINGLE_OBS_RANKING",
                                severity="warning",
                                viewport="both",
                                location="#ranking",
                                message=(
                                    "All ranking bars display a noisy '1 obs.' pill; omit observation-count "
                                    "badges when every entity has count=1."
                                ),
                            )
                        )
                    r_metric_opts = [
                        str(opt).strip()
                        for opt in (metrics.get("rankingMetricOptions") or [])
                        if str(opt).strip()
                    ]
                    bad_geo_opts = [opt for opt in r_metric_opts if is_geo_or_id_code_column(opt)]
                    if bad_geo_opts:
                        result.findings.append(
                            UXFinding(
                                code="GEO_CODE_IN_RANKING",
                                severity="critical",
                                viewport="both",
                                location="#ranking-metric-select",
                                message=(
                                    "Geographic or identifier code column(s) exposed as Ranking metrics "
                                    f"({', '.join(bad_geo_opts[:5])}); exclude territorial/ID codes from Ranking."
                                ),
                            )
                        )

                if (
                    vp_name == "desktop"
                    and expected_negative_feature_count > 0
                    and int(metrics.get("renderedNegFeatureCount") or 0) == 0
                ):
                    result.findings.append(
                        UXFinding(
                            code="FEATURE_SIGN_MISMATCH",
                            severity="critical",
                            viewport="both",
                            location="#features-chart",
                            message=(
                                f"Bundle contains {expected_negative_feature_count} feature(s) with negative "
                                "`standardized_beta`, but #features-chart rendered 0 negative bars (sign bug)."
                            ),
                        )
                    )

                if vp_name == "desktop" and metrics.get("hasCategoryFilter"):
                    rendered_cats = {str(v) for v in metrics.get("categoryOptions", []) if v}
                    result.rendered_category_count = len(rendered_cats)
                    if expected_categories:
                        missing = sorted(expected_categories - rendered_cats)
                        if missing:
                            sample = ", ".join(missing[:6])
                            result.findings.append(
                                UXFinding(
                                    code="CATEGORY_COVERAGE_TRUNCATION",
                                    severity="critical",
                                    viewport="both",
                                    location="#category-filter",
                                    message=(
                                        f"UI filter only exposes {len(rendered_cats)} of "
                                        f"{len(expected_categories)} unique dataset categories "
                                        f"(missing {len(missing)}, e.g. {sample})."
                                    ),
                                )
                            )

                context.close()
        finally:
            browser.close()

    result.raw_identifier_leaks = sorted(all_raw_leaks)
    if result.raw_identifier_leaks:
        result.findings.append(
            UXFinding(
                code="RAW_IDENTIFIER_IN_UI",
                severity="critical",
                viewport="both",
                location="ui_labels",
                message=(
                    "Raw technical snake_case column identifier(s) exposed to users instead of "
                    f"human-readable labels: {', '.join(result.raw_identifier_leaks[:6])}."
                ),
            )
        )

    if all_jargon_leaks:
        sorted_jargon = sorted(all_jargon_leaks)
        result.findings.append(
            UXFinding(
                code="INTERNAL_PROCESS_JARGON",
                severity="critical",
                viewport="both",
                location="public_dashboard_copy",
                message=(
                    "Internal iteration or pipeline jargon leaked into public dashboard copy "
                    f"({', '.join(sorted_jargon[:6])}); remove version/workflow terms like 'v1/v2', "
                    "'Peer Review', 'Iteración', or 'Agente N' from user-facing UI."
                ),
            )
        )

    return result


UX_REVIEWER_SYSTEM_PROMPT = """\
Eres un Staff Product Designer & Data Visualization Director auditando una app pública de portafolio de Data Science antes de mostrarla a reclutadores y a la comunidad.

TU MISIÓN:
1. Inspeccionar el reporte determinista del navegador headless (Desktop 1440px y Mobile 390px) Y las capturas de pantalla adjuntas (si están disponibles).
2. Evaluar la experiencia real del usuario:
   - Claridad en los primeros 10 segundos (¿se entiende la pregunta, el hallazgo, el baseline vs modelo y las limitaciones?).
   - Limpieza visual: cero textos montados/recortados, cero nombres técnicos crudos (`snake_case`), contraste legible, barras con dirección/leyenda clara, tablas limpias sin `null` ni `NaN`.
   - Cero jerga interna de proceso o versiones en el dashboard público: rechaza (`REVISE_UX`) si aparecen términos como `v1`, `v2`, `Peer Review`, `Iteración`, `Ronda 2`, `Agente N` o `DS Forge` en títulos, badges, KPIs, nombres de modelos o textos visibles al lector final.
   - Comodidad en móvil y desktop.
3. Emitir un veredicto honesto:
   - `APPROVE_UX`: experiencia cuidada, limpia, sin fallas críticas ni visuales notorias (`ux_score >= 7.5`).
   - `REVISE_UX`: hay problemas visuales, de solapamiento, de etiquetas técnicas crudas o de claridad que deben corregirse antes de publicar (entrega `fix_instructions` concretas y accionables).

REGLA ABSOLUTA:
- Si `deterministic_ux_passed` es `false`, NO puedes aprobar (`APPROVE_UX` está prohibido).
- Sé concreto y breve para que el JSON sea siempre limpio y válido.
"""


class UXVisualLLMReview(BaseModel):
    """Structured output returned by the multimodal LLM UX reviewer."""

    decision: UXReviewDecision
    ux_score: float = Field(ge=0.0, le=10.0)
    additional_visual_findings: list[UXFinding] = Field(default_factory=list)
    visual_strengths: list[str] = Field(min_length=1, max_length=6)
    fix_instructions: str | None = None


def _enforce_ux_policy(
    *,
    llm_review: UXVisualLLMReview,
    browser_audit: BrowserUXAuditResult,
    min_ux_score: float = 7.0,
) -> tuple[UXReviewDecision, float, list[UXFinding], str | None]:
    """Enforce deterministic non-negotiable UX guardrails over LLM judgment."""
    combined_findings = list(browser_audit.findings)
    for item in llm_review.additional_visual_findings:
        combined_findings.append(item)

    decision = llm_review.decision
    ux_score = round(llm_review.ux_score, 2)
    fix_instructions = llm_review.fix_instructions

    if not browser_audit.deterministic_passed:
        decision = UXReviewDecision.REVISE_UX
        ux_score = min(ux_score, 6.0)
        if not fix_instructions:
            crit_msgs = [f.message for f in browser_audit.findings if f.severity == "critical"]
            fix_instructions = "Corrige obligatoriamente los fallos UX críticos: " + "; ".join(
                crit_msgs[:4]
            )
    elif ux_score < min_ux_score:
        decision = UXReviewDecision.REVISE_UX
        if not fix_instructions:
            fix_instructions = (
                f"Mejora la calidad visual y claridad UX para superar el puntaje mínimo ({min_ux_score}/10)."
            )
    elif decision == UXReviewDecision.APPROVE_UX:
        fix_instructions = None

    return decision, ux_score, combined_findings, fix_instructions


def _response_used_images(response: Any) -> bool:
    """Only claim vision usage when the provider did not strip image blocks."""
    return not bool(getattr(response, "images_stripped", False))


class UXVisualReviewerAgent(BaseAgent):
    """Agent 7: Audits rendered app UX via headless Chrome + multimodal visual inspection."""

    name = "UXVisualReviewerAgent"
    phase_name = "ux_review"

    def run(
        self,
        *,
        problem_spec: ProblemSpecArtifact,
        target_platform: Literal["hf_spaces", "vercel"],
        workspace_dir: Path | None = None,
        live_url: str | None = None,
        code_runner: SandboxCodeRunner | None = None,
        browser_audit_override: BrowserUXAuditResult | None = None,
        min_ux_score: float = 7.0,
    ) -> tuple[UXReviewArtifact, Path]:
        screenshots_dir = self.ctx.artifacts_dir / "ux_screenshots"

        expected_cats = load_expected_categories(workspace_dir) if workspace_dir is not None else None
        expected_neg_feats = (
            load_expected_negative_feature_count(workspace_dir) if workspace_dir is not None else 0
        )
        if browser_audit_override is not None:
            browser_audit = browser_audit_override
        elif live_url:
            browser_audit = audit_url_with_browser(
                live_url,
                screenshots_dir=screenshots_dir,
                expected_categories=expected_cats or None,
                expected_negative_feature_count=expected_neg_feats,
            )
        elif workspace_dir is not None:
            with _serve_local_app(
                workspace_dir, target_platform, code_runner=code_runner
            ) as local_url:
                browser_audit = audit_url_with_browser(
                    local_url,
                    screenshots_dir=screenshots_dir,
                    expected_categories=expected_cats or None,
                    expected_negative_feature_count=expected_neg_feats,
                )
        else:
            raise ValueError("UXVisualReviewerAgent requires either `workspace_dir` or `live_url`.")

        audit_summary = {
            "project_slug": problem_spec.project_slug,
            "title": problem_spec.title,
            "target_platform": target_platform,
            "audited_url": browser_audit.audited_url,
            "deterministic_ux_passed": browser_audit.deterministic_passed,
            "console_error_count": browser_audit.console_error_count,
            "failed_request_count": browser_audit.failed_request_count,
            "overlap_count": browser_audit.overlap_count,
            "horizontal_overflow_viewports": browser_audit.horizontal_overflow_viewports,
            "raw_identifier_leaks": browser_audit.raw_identifier_leaks,
            "findings": [f.model_dump(mode="json") for f in browser_audit.findings],
            "screenshots_attached": [p.name for p in browser_audit.screenshot_paths],
        }
        user_prompt = (
            "Audita visualmente y a nivel UX la aplicación renderizada usando el reporte determinista "
            "del navegador headless (Desktop 1440px y Mobile 390px) y las capturas adjuntas:\n\n"
            f"{json.dumps(audit_summary, ensure_ascii=False, indent=2)}"
        )

        valid_shots = [p for p in browser_audit.screenshot_paths if p.is_file()]
        llm_review, llm_response = self.call_structured(
            tier=CapabilityTier.REASONING,
            system_prompt=UX_REVIEWER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=UXVisualLLMReview,
            temperature=0.15,
            max_tokens=2048,
            image_paths=valid_shots or None,
        )

        final_decision, final_score, all_findings, fix_instructions = _enforce_ux_policy(
            llm_review=llm_review,
            browser_audit=browser_audit,
            min_ux_score=min_ux_score,
        )

        artifact = UXReviewArtifact(
            project_slug=problem_spec.project_slug,
            target_platform=target_platform,
            audited_url=browser_audit.audited_url,
            decision=final_decision,
            ux_score=final_score,
            deterministic_ux_passed=browser_audit.deterministic_passed,
            console_error_count=browser_audit.console_error_count,
            failed_request_count=browser_audit.failed_request_count,
            overlap_count=browser_audit.overlap_count,
            horizontal_overflow_viewports=browser_audit.horizontal_overflow_viewports,
            raw_identifier_leaks=browser_audit.raw_identifier_leaks,
            findings=all_findings,
            visual_strengths=llm_review.visual_strengths,
            fix_instructions=fix_instructions,
            screenshot_paths=[str(p) for p in browser_audit.screenshot_paths],
            used_vision_model=bool(valid_shots) and _response_used_images(llm_response),
        )
        artifact_path = self.save_artifact("07_ux_review.json", artifact)
        return artifact, artifact_path
