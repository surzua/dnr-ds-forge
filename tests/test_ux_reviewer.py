"""Tests for Agent 7 (UXVisualReviewerAgent): real headless Chrome DOM/overlap/snake_case audit + revise loop."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from dnr_ds_forge.agents.base import AgentContext
from dnr_ds_forge.agents.craft_publisher import (
    SoftwareCraftAndPublisherAgent,
    _sample_records_preserving_all_categories,
)
from dnr_ds_forge.agents.ux_reviewer import (
    BrowserUXAuditResult,
    UXVisualReviewerAgent,
    _serve_local_app,
    audit_url_with_browser,
    extract_raw_identifier_leaks,
)
from dnr_ds_forge.contracts.pipeline_contracts import (
    UXFinding,
    UXReviewDecision,
)
from dnr_ds_forge.contracts.run_state import RunCheckpoint
from dnr_ds_forge.sandbox.code_runner import SandboxCodeRunner
from dnr_ds_forge.sandbox.venv_manager import WorkspaceVenvManager

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

from test_publishers_mock import (
    _sample_editorial_response,
    _ScriptedRouter,
    _seed_validated_workspace,
    _test_settings,
)


class _HostVenvManager(WorkspaceVenvManager):
    @property
    def python_executable(self) -> Path:
        return Path(sys.executable)

    @property
    def bin_dir(self) -> Path:
        return Path(sys.executable).parent

    def ensure_venv(self, timeout_seconds: int = 180) -> Path:
        return Path(sys.executable)


def test_extract_raw_identifier_leaks_catches_snake_case_columns() -> None:
    labels = [
        "Población sin acceso eléctrico (región)",
        "eg_elc_accs_zs_without_number_region",
        "ic_elc_outg",
        "Año",
    ]
    leaks = extract_raw_identifier_leaks(labels)
    assert "eg_elc_accs_zs_without_number_region" in leaks
    assert "ic_elc_outg" in leaks
    assert len(leaks) == 2


def test_browser_ux_audit_catches_overlap_raw_ids_console_error_and_null_cell(
    tmp_path: Path,
) -> None:
    """Reproduce the exact layout bugs from the screenshot and confirm Agent 7 blocks APPROVE_UX."""
    ws = tmp_path / "ws_buggy"
    (ws / "app" / "data").mkdir(parents=True)
    (ws / "app" / "data" / "bundle.json").write_text('{"ok": true}', encoding="utf-8")
    (ws / "app" / "index.html").write_text(
        """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  body { margin: 0; font-family: sans-serif; background: #0f172a; color: #fff; }
  .bar-row { display: grid; grid-template-columns: 140px 1fr 60px; align-items: center; }
  .bar-track { background: #1e293b; height: 14px; }
  .bar-fill { background: #10b981; height: 100%; width: 100%; }
  .wide-boom { width: 2200px; height: 10px; }
</style>
</head>
<body>
  <div class="bar-row">
    <span>eg_elc_accs_zs_without_number_region</span>
    <div class="bar-track"><div class="bar-fill"></div></div>
    <span>2.1540</span>
  </div>
  <table><tbody><tr><td>null</td></tr></tbody></table>
  <div class="wide-boom"></div>
  <script>console.error("synthetic runtime bug");</script>
</body>
</html>""",
        encoding="utf-8",
    )

    shots_dir = tmp_path / "shots"
    with _serve_local_app(ws, "vercel") as url:
        audit = audit_url_with_browser(url, screenshots_dir=shots_dir, wait_after_load_ms=200)

    assert audit.deterministic_passed is False
    assert audit.console_error_count >= 1
    assert audit.overlap_count >= 1
    assert "desktop" in audit.horizontal_overflow_viewports
    assert "mobile" in audit.horizontal_overflow_viewports
    assert "eg_elc_accs_zs_without_number_region" in audit.raw_identifier_leaks
    assert any(f.code == "BROKEN_DATA_LITERAL" for f in audit.findings)
    assert len(audit.screenshot_paths) == 2
    assert all(p.is_file() for p in audit.screenshot_paths)

    # Even if an optimistic LLM says APPROVE_UX, Agent 7 MUST override to REVISE_UX!
    settings = _test_settings(tmp_path)
    _, spec, *_ = _seed_validated_workspace(tmp_path, platform="vercel")
    optimistic_llm = {
        "decision": "APPROVE_UX",
        "ux_score": 9.5,
        "additional_visual_findings": [],
        "visual_strengths": ["Colores limpios."],
        "fix_instructions": None,
    }
    router = _ScriptedRouter(settings, responses=[optimistic_llm])
    run_dir = tmp_path / "runs" / "r_ux_block"
    ctx = AgentContext(
        run_id="r_ux_block",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        settings=settings,
        router=router,
        checkpoint=RunCheckpoint(run_id="r_ux_block"),
    )
    review, review_path = UXVisualReviewerAgent(ctx).run(
        problem_spec=spec,
        target_platform="vercel",
        browser_audit_override=audit,
    )
    assert review_path.is_file()
    assert review.decision == UXReviewDecision.REVISE_UX
    assert review.deterministic_ux_passed is False
    assert review.ux_score <= 6.0
    assert review.fix_instructions is not None


def test_upgraded_vercel_blueprint_passes_real_headless_chrome_ux_audit(tmp_path: Path) -> None:
    """Agent 6's upgraded Vercel blueprint must pass ALL deterministic Chrome UX checks on Desktop + Mobile."""
    settings = _test_settings(tmp_path)
    ws, spec, manifest, eda, modeling, validation = _seed_validated_workspace(
        tmp_path, platform="vercel"
    )
    editorial = _sample_editorial_response()
    editorial["column_labels"] = {
        "fecha": "Fecha del Evento",
        "comuna": "Comuna",
        "causa": "Tipo de Causa",
        "clientes_afectados": "Clientes Afectados",
        "duracion_horas": "Duración (horas)",
        "causa_meteorologica": "Evento Meteorológico",
    }
    ux_approve = {
        "decision": "APPROVE_UX",
        "ux_score": 8.9,
        "additional_visual_findings": [],
        "visual_strengths": [
            "Jerarquía clara, barras divergentes sin solapamiento y etiquetas legibles en español."
        ],
        "fix_instructions": None,
    }
    router = _ScriptedRouter(settings, responses=[editorial, ux_approve])
    run_dir = tmp_path / "runs" / "r_ux_clean"
    ctx = AgentContext(
        run_id="r_ux_clean",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        settings=settings,
        router=router,
        checkpoint=RunCheckpoint(run_id="r_ux_clean"),
    )
    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))

    card, _ = SoftwareCraftAndPublisherAgent(ctx).run(
        problem_spec=spec,
        data_manifest=manifest,
        eda_report=eda,
        modeling_result=modeling,
        validation_card=validation,
        workspace_dir=ws,
        dry_run=True,
        install_deps=False,
        code_runner=runner,
        run_ux_review=True,
    )

    assert all(g.passed for g in card.quality_gates)
    assert card.ux_review_passed is True
    assert card.ux_score == 8.9
    assert len(card.ux_screenshot_paths) == 2
    assert all(Path(p).is_file() for p in card.ux_screenshot_paths)
    review_json = json.loads((run_dir / "artifacts" / "07_ux_review.json").read_text(encoding="utf-8"))
    assert review_json["deterministic_ux_passed"] is True
    assert review_json["overlap_count"] == 0
    assert review_json["console_error_count"] == 0
    assert review_json["raw_identifier_leaks"] == []


def test_agent6_revises_ui_when_agent7_requests_revise_ux(tmp_path: Path) -> None:
    """When Agent 7 returns REVISE_UX on attempt 1, Agent 6 patches UI and re-audits cleanly."""
    settings = _test_settings(tmp_path)
    ws, spec, manifest, eda, modeling, validation = _seed_validated_workspace(
        tmp_path, platform="vercel"
    )
    editorial = _sample_editorial_response()
    editorial["column_labels"] = {
        "fecha": "Fecha",
        "comuna": "Comuna",
        "causa": "Causa",
        "clientes_afectados": "Clientes Afectados",
        "duracion_horas": "Duración (horas)",
        "causa_meteorologica": "Causa Meteorológica",
    }

    bad_audit = BrowserUXAuditResult(
        audited_url="http://127.0.0.1:9999/",
        findings=[
            UXFinding(
                code="ELEMENT_OVERLAP",
                severity="critical",
                viewport="desktop",
                location=".bar-row",
                message="Simulated overlap to trigger REVISE_UX loop.",
            )
        ],
        overlap_count=1,
    )
    ux_revise_resp: dict[str, Any] = {
        "decision": "REVISE_UX",
        "ux_score": 5.5,
        "additional_visual_findings": [],
        "visual_strengths": ["Buena paleta de colores."],
        "fix_instructions": "Asegura que los títulos no se solapen con las barras.",
    }
    patch_resp: dict[str, Any] = {
        "files_to_patch": {
            "app/vercel.json": json.dumps({"cleanUrls": True, "trailingSlash": False}, indent=2)
        },
        "rationale": "Applied UX cleanup patch.",
    }
    ux_approve_resp: dict[str, Any] = {
        "decision": "APPROVE_UX",
        "ux_score": 8.8,
        "additional_visual_findings": [],
        "visual_strengths": ["Solapamiento resuelto y móvil limpio."],
        "fix_instructions": None,
    }
    router = _ScriptedRouter(
        settings,
        responses=[editorial, ux_revise_resp, patch_resp, ux_approve_resp],
    )
    run_dir = tmp_path / "runs" / "r_ux_loop"
    ctx = AgentContext(
        run_id="r_ux_loop",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        settings=settings,
        router=router,
        checkpoint=RunCheckpoint(run_id="r_ux_loop"),
    )
    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))

    card, _ = SoftwareCraftAndPublisherAgent(ctx).run(
        problem_spec=spec,
        data_manifest=manifest,
        eda_report=eda,
        modeling_result=modeling,
        validation_card=validation,
        workspace_dir=ws,
        dry_run=True,
        install_deps=False,
        code_runner=runner,
        run_ux_review=True,
        ux_browser_audit_override=bad_audit,
        max_ux_revisions=2,
    )

    assert card.ux_review_passed is True
    assert card.ux_score == 8.8


def test_stratified_sampling_preserves_100_percent_categories_and_ux_catches_truncation(
    tmp_path: Path,
) -> None:
    # 1. Stratified sampler keeps ALL 50 alphabetically sorted entities even when max_records < total rows
    rows = [
        {"entity": f"Country_{i:02d}", "year": 2000 + y, "val": float(i + y)}
        for i in range(50)
        for y in range(10)
    ]
    rows.append({"entity": "Chile", "year": 2024, "val": 99.0})
    sampled = _sample_records_preserving_all_categories(
        rows, category_column="entity", max_records=120
    )
    sampled_entities = {r["entity"] for r in sampled}
    assert len(sampled) == 120
    assert len(sampled_entities) == 51
    assert "Chile" in sampled_entities
    assert "Country_49" in sampled_entities

    # 2. Agent 7 deterministically catches CATEGORY_COVERAGE_TRUNCATION in Chrome headless
    ws = tmp_path / "ws_trunc"
    (ws / "app").mkdir(parents=True)
    (ws / "app" / "index.html").write_text(
        """<!DOCTYPE html>
<html lang="es"><head><meta charset="UTF-8"><link rel="icon" href="data:,"></head>
<body>
  <select id="category-filter">
    <option value="">Todas</option>
    <option value="Afghanistan">Afghanistan</option>
    <option value="Albania">Albania</option>
  </select>
</body></html>""",
        encoding="utf-8",
    )
    with _serve_local_app(ws, "vercel") as url:
        audit = audit_url_with_browser(
            url,
            wait_after_load_ms=150,
            expected_categories={"Afghanistan", "Albania", "Chile", "Uruguay"},
        )
    assert audit.deterministic_passed is False
    assert audit.rendered_category_count == 2
    assert audit.expected_category_count == 4
    assert any(
        f.code == "CATEGORY_COVERAGE_TRUNCATION" and "Chile" in f.message for f in audit.findings
    )
