"""Tests for P0 audit fixes: Gate 2.5 alignment, sandbox secret isolation, deps sync, and privacy."""

from __future__ import annotations

import base64
import json
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx

from dnr_ds_forge.agents.craft_publisher import (
    _detect_third_party_dependencies,
    _ephemeral_vercel_preview_name,
    _sanitize_toml_single_line,
)
from dnr_ds_forge.agents.data_alignment import evaluate_data_question_alignment
from dnr_ds_forge.agents.data_scout import _build_stratified_catalog
from dnr_ds_forge.contracts.dnr_models import DNRHistoryEntry
from dnr_ds_forge.contracts.pipeline_contracts import (
    BaselineDefinition,
    DataAlignmentDecision,
    DataGrain,
    DataManifestArtifact,
    DataManifestStatus,
    DSTaskFamily,
    HypothesisItem,
    ProblemSpecArtifact,
    VerifiedDataFile,
)
from dnr_ds_forge.publishers.github_manager import GitHubRepoManager
from dnr_ds_forge.publishers.vercel_deployer import VercelDeployer
from dnr_ds_forge.sandbox.code_runner import SandboxCodeRunner
from dnr_ds_forge.sandbox.quality_gates import run_gate_security_and_size
from dnr_ds_forge.sandbox.venv_manager import WorkspaceVenvManager, sanitize_extra_packages
from dnr_ds_forge.tools.global_open_data import OpenDataCandidate
from dnr_ds_forge.tools.http_data_inspector import (
    DataDownloadError,
    _maybe_extract_tabular_from_zip,
    validate_public_url,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_problem_spec(
    *,
    title: str = "Horas sin luz por comuna durante sistemas frontales en Chile",
    question: str = "¿Cuántas horas sin luz sufre cada comuna y distribuidora en Chile?",
    slug: str = "cortes-luz-frontales",
) -> ProblemSpecArtifact:
    return ProblemSpecArtifact(
        dnr_id="2026-12-12-001",
        project_slug=slug,
        title=title,
        executive_question=question,
        ds_task_family=DSTaskFamily.STATISTICAL_OR_ECONOMETRIC_INFERENCE,
        target_audience="Ciudadanía chilena",
        community_value_proposition="Mide vulnerabilidad eléctrica con datos abiertos.",
        hypotheses=[
            HypothesisItem(
                id="H1",
                statement="Las comunas rurales sufren más cortes.",
                testable_signal="Mediana por comuna",
                expected_direction="Mayor en rurales",
            ),
            HypothesisItem(
                id="H2",
                statement="Las distribuidoras difieren en tiempo de reposición.",
                testable_signal="Brecha entre distribuidoras",
                expected_direction="Alta dispersión",
            ),
        ],
        primary_ds_metric="MAE",
        baseline_definition=BaselineDefinition(
            name="Media histórica",
            description="Promedio simple",
            why_honest_benchmark="Benchmark base",
        ),
        business_or_citizen_metric="Horas sin suministro por comuna",
        recommended_split_strategy="grouped",
        data_requirements=["Registros de interrupciones eléctricas en Chile"],
        candidate_data_queries=["interrupciones electricas chile"],
        explicit_non_goals=[
            "No es un sistema oficial SEC",
            "No predice cortes minuto a minuto",
        ],
        preferred_deployment_platform="vercel",
        deployment_rationale="Precomputable",
    )


def test_sandbox_build_env_strips_host_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_PAT", "ghp_SUPERSECRETTOKEN1234567890")
    monkeypatch.setenv("VERCEL_TOKEN", "vercel_super_secret_token_999999")
    monkeypatch.setenv("HF_TOKEN", "hf_SUPERSECRETTOKEN1234567890")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi")
    monkeypatch.setenv("GEMINI_API_KEYS", "AIzaSySuperSecretKey1234567890abcd")

    mgr = WorkspaceVenvManager(tmp_path)
    env = mgr.build_env()

    for secret_key in ("GITHUB_PAT", "VERCEL_TOKEN", "HF_TOKEN", "TELEGRAM_BOT_TOKEN", "GEMINI_API_KEYS"):
        assert secret_key not in env
    assert env["VIRTUAL_ENV"] == str(mgr.venv_dir)
    assert env["PYTHONPATH"] == str(tmp_path.resolve())
    assert env["MPLBACKEND"] == "Agg"


def test_sanitize_extra_packages_enforces_allowlist() -> None:
    cleaned = sanitize_extra_packages(
        [
            "lightgbm>=4.5.0",
            "shap",
            "--index-url=https://evil.example/simple",
            "git+https://github.com/attacker/pwn.git",
            "evil-backdoor-pkg",
            "pyarrow>=17.0.0",
        ]
    )
    assert cleaned == ["lightgbm>=4.5.0", "shap", "pyarrow>=17.0.0"]


def test_code_runner_timeout_kills_process_group(tmp_path: Path) -> None:
    class _HostVenv(WorkspaceVenvManager):
        @property
        def python_executable(self) -> Path:
            return Path(sys.executable)

        def ensure_venv(self, timeout_seconds: int = 180) -> Path:
            return Path(sys.executable)

    runner = SandboxCodeRunner(tmp_path, venv_manager=_HostVenv(tmp_path))
    res = runner.run_command([sys.executable, "-c", "import time; time.sleep(5)"], timeout_seconds=1)
    assert res.timed_out is True
    assert res.returncode == 124


def test_ssrf_guard_and_zip_bomb_protection(tmp_path: Path) -> None:
    for bad_url in (
        "http://127.0.0.1:8080/secret.csv",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal.csv",
        "http://localhost/data.csv",
        "file:///etc/passwd",
        "http://metadata.google.internal/computeMetadata/v1/",
    ):
        with pytest.raises(DataDownloadError):
            validate_public_url(bad_url, resolve_dns=False)

    validate_public_url("https://datos.gob.cl/dataset/test.csv", resolve_dns=False)

    # Zip-bomb size cap test
    zpath = tmp_path / "big.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("huge.csv", "a,b\n" + ("1,2\n" * 5000))
    with pytest.raises(ValueError, match="uncompressed"):
        _maybe_extract_tabular_from_zip(zpath, tmp_path, max_uncompressed_bytes=1024)


def test_gate3_streaming_secret_scan_catches_large_file_and_telegram_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERCEL_TOKEN", "opaqueCustomHostToken987654321")
    ws = tmp_path / "ws_sec"
    (ws / "data" / "processed").mkdir(parents=True)

    # 2.5 MB CSV file (> old 2 MB blind spot) containing a leaked Telegram token near the end
    filler = "a,b\n" + ("1,2\n" * 650_000)  # ~2.6 MB
    leaked = filler + "bot,123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi\n"
    (ws / "data" / "processed" / "big.csv").write_text(leaked, encoding="utf-8")

    res = run_gate_security_and_size(ws)
    assert res.passed is False
    assert "Telegram Bot Token" in res.details

    # Also catches opaque host secret injected via env var
    (ws / "data" / "processed" / "big.csv").write_text("a,b\n1,opaqueCustomHostToken987654321\n", encoding="utf-8")
    res2 = run_gate_security_and_size(ws)
    assert res2.passed is False
    assert "VERCEL_TOKEN" in res2.details


def test_ast_dependency_sync_dockerfile_libgomp1_and_toml_sanitization(tmp_path: Path) -> None:
    ws = tmp_path / "ws_deps"
    (ws / "src" / "models").mkdir(parents=True)
    (ws / "src" / "models" / "train.py").write_text(
        "import lightgbm as lgb\nimport shap\nfrom pyarrow import parquet\n",
        encoding="utf-8",
    )
    deps = _detect_third_party_dependencies(ws, target_platform="hf_spaces")
    assert any(d.startswith("lightgbm>=") for d in deps)
    assert any(d.startswith("shap>=") for d in deps)
    assert any(d.startswith("pyarrow>=") for d in deps)
    assert any(d.startswith("streamlit>=") for d in deps)

    dockerfile_tpl = (PROJECT_ROOT / "templates" / "ds_repo_blueprint" / "app_streamlit" / "Dockerfile.j2").read_text(
        encoding="utf-8"
    )
    assert "libgomp1" in dockerfile_tpl

    sanitized = _sanitize_toml_single_line('Line 1\nLine "2" \\ test\t3')
    assert "\n" not in sanitized
    assert '"' not in sanitized


@respx.mock
def test_vercel_ephemeral_preview_canonical_alias_and_delete(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    (app_dir / "vercel.json").write_text('{"cleanUrls": true, "headers": []}', encoding="utf-8")

    deploy_route = respx.post("https://api.vercel.com/v13/deployments").mock(
        side_effect=[
            httpx.Response(
                200,
                json={"id": "dpl_prv", "url": "prv-cortes-abc123.vercel.app", "readyState": "READY"},
            ),
            httpx.Response(
                200,
                json={
                    "id": "dpl_prod",
                    "url": "cortes-hash999.vercel.app",
                    "readyState": "READY",
                    "alias": [
                        "cortes-luz-surzuab.vercel.app",
                        "cortes-luz.vercel.app",
                    ],
                },
            ),
        ]
    )
    delete_route = respx.delete("https://api.vercel.com/v9/projects/prv-cortes-luz-abc123").mock(
        return_value=httpx.Response(204)
    )

    deployer = VercelDeployer(token="vc_mock_token")
    prv_name = _ephemeral_vercel_preview_name("cortes-luz", "run_20261216_abc123")
    assert prv_name.startswith("prv-cortes-luz-")

    deployer.deploy_directory(app_dir, project_name=prv_name, target="preview")
    # Verify X-Robots-Tag noindex injected into preview vercel.json without mutating disk
    preview_payload = json.loads(deploy_route.calls[0].request.content)
    vc_entry = next(f for f in preview_payload["files"] if f["file"] == "vercel.json")
    decoded_vc = json.loads(base64.b64decode(vc_entry["data"]).decode("utf-8"))
    assert any(
        h.get("key") == "X-Robots-Tag"
        for rule in decoded_vc["headers"]
        for h in rule.get("headers", [])
    )

    prod = deployer.promote_to_production(app_dir, project_name="cortes-luz")
    assert prod.url == "https://cortes-luz.vercel.app"

    deployer.delete_project("prv-cortes-luz-abc123")
    assert delete_route.called


@respx.mock
def test_github_resolve_unique_slug_avoids_force_push_collision() -> None:
    respx.get("https://api.github.com/repos/surzua/cortes-luz").mock(
        return_value=httpx.Response(200, json={"name": "cortes-luz"})
    )
    respx.get(url__regex=r"https://api\.github\.com/repos/surzua/cortes-luz-\d{4}-w\d{2}$").mock(
        return_value=httpx.Response(404, json={"message": "Not Found"})
    )

    mgr = GitHubRepoManager(owner="surzua", token="ghp_mock12345678901234567890")
    # Reuses slug if already owned by this run (e.g. /revise)
    assert mgr.resolve_unique_slug("cortes-luz", owned_slug="cortes-luz") == "cortes-luz"
    # Disambiguates if repo already exists and is unrelated
    unique = mgr.resolve_unique_slug("cortes-luz", owned_slug=None, run_id="run_20261216_abc123")
    assert unique != "cortes-luz"
    assert unique.startswith("cortes-luz-")


def test_gate_25_rejects_sparse_outdated_owid_for_chile_communal_spec(tmp_path: Path) -> None:
    ws = tmp_path / "ws_frankenstein"
    (ws / "data" / "raw").mkdir(parents=True)
    owid_csv = ws / "data" / "raw" / "owid_outages.csv"
    rows = ["Entity,Code,Year,ic_elc_outg", "Chile,CHL,2006,0.6", "Chile,CHL,2010,0.7"]
    rows.extend(f"Country{i},C{i:02d},2019,{i * 0.5}" for i in range(40))
    owid_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    spec = _make_problem_spec()
    manifest = DataManifestArtifact(
        dnr_id=spec.dnr_id,
        project_slug=spec.project_slug,
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path="data/raw/owid_outages.csv",
                source_name="owid: Power outages in firms",
                source_url="https://ourworldindata.org/grapher/power-outages.csv",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                sha256="a" * 64,
                size_bytes=owid_csv.stat().st_size,
                row_count=42,
                column_names=["Entity", "Code", "Year", "ic_elc_outg"],
            )
        ],
    )
    dnr_entry = DNRHistoryEntry(
        id=spec.dnr_id,
        timestamp=datetime.now(UTC),
        topic="Cortes de luz en Chile por sistema frontal",
        market_scope="CL",
    )

    report = evaluate_data_question_alignment(
        workspace_dir=ws,
        problem_spec=spec,
        data_manifest=manifest,
        dnr_entry=dnr_entry,
        reference_year=2026,
    )
    assert report.decision == DataAlignmentDecision.UNVIABLE_DOMAIN_MISMATCH
    assert report.detected_grain == DataGrain.PAIS_ANIO
    assert report.chile_row_count == 2
    assert report.chile_latest_year == 2010


def test_gate_25_triggers_reframe_when_chile_has_rich_macro_data_but_spec_promised_comunas(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws_reframe"
    (ws / "data" / "raw").mkdir(parents=True)
    owid_csv = ws / "data" / "raw" / "owid_energy.csv"
    rows = ["Entity,Code,Year,electricity_share"]
    rows.extend(f"Chile,CHL,{yr},{95.0 + idx * 0.1:.1f}" for idx, yr in enumerate(range(2005, 2025)))
    rows.extend(f"Argentina,ARG,{yr},{92.0 + idx * 0.1:.1f}" for idx, yr in enumerate(range(2005, 2025)))
    owid_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    spec = _make_problem_spec()
    manifest = DataManifestArtifact(
        dnr_id=spec.dnr_id,
        project_slug=spec.project_slug,
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path="data/raw/owid_energy.csv",
                source_name="owid: Electricity share",
                source_url="https://ourworldindata.org/grapher/electricity.csv",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                sha256="b" * 64,
                size_bytes=owid_csv.stat().st_size,
                row_count=40,
                column_names=["Entity", "Code", "Year", "electricity_share"],
            )
        ],
    )

    report = evaluate_data_question_alignment(
        workspace_dir=ws,
        problem_spec=spec,
        data_manifest=manifest,
        reference_year=2026,
    )
    assert report.decision == DataAlignmentDecision.REFRAME_AS_BENCHMARK
    assert report.detected_grain == DataGrain.PAIS_ANIO
    assert report.chile_row_count == 20
    assert report.chile_latest_year == 2024


def test_gate_25_aligns_on_real_chilean_communal_data(tmp_path: Path) -> None:
    ws = tmp_path / "ws_aligned"
    (ws / "data" / "raw").mkdir(parents=True)
    csv_path = ws / "data" / "raw" / "sec_comunas.csv"
    rows = ["fecha,comuna,clientes_sin_luz"]
    rows.extend(f"2026-06-{(i % 28) + 1:02d},Santiago,{100 + i}" for i in range(40))
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    spec = _make_problem_spec()
    manifest = DataManifestArtifact(
        dnr_id=spec.dnr_id,
        project_slug=spec.project_slug,
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path="data/raw/sec_comunas.csv",
                source_name="datos_gob_cl: SEC Interrupciones por Comuna",
                source_url="https://datos.gob.cl/dataset/sec_comunas.csv",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                sha256="c" * 64,
                size_bytes=csv_path.stat().st_size,
                row_count=40,
                column_names=["fecha", "comuna", "clientes_sin_luz"],
            )
        ],
    )

    report = evaluate_data_question_alignment(
        workspace_dir=ws,
        problem_spec=spec,
        data_manifest=manifest,
        reference_year=2026,
    )
    assert report.decision == DataAlignmentDecision.ALIGNED
    assert report.detected_grain == DataGrain.COMUNA
    assert report.chile_row_count == 40


def test_stratified_catalog_prevents_ckan_monopoly() -> None:
    discovered = [
        OpenDataCandidate(
            candidate_id=f"ckan:{i}",
            source_portal="datos_gob_cl",
            title=f"CKAN Dataset {i}",
            download_url=f"https://datos.gob.cl/d{i}.csv",
            format_hint="CSV",
        )
        for i in range(25)
    ] + [
        OpenDataCandidate(
            candidate_id="mindicador:uf",
            source_portal="mindicador_cl",
            title="UF Chile",
            download_url="https://mindicador.cl/api/uf",
            format_hint="JSON",
        ),
        OpenDataCandidate(
            candidate_id="owid:energy",
            source_portal="owid",
            title="Energy Access",
            download_url="https://ourworldindata.org/grapher/energy.csv",
            format_hint="CSV",
        ),
        OpenDataCandidate(
            candidate_id="wb:EG.ELC.ACCS.ZS",
            source_portal="world_bank",
            title="Access to electricity",
            download_url="https://api.worldbank.org/v2/country/all/indicator/EG.ELC.ACCS.ZS",
            format_hint="JSON",
        ),
    ]

    catalog = _build_stratified_catalog(discovered, max_items=20)
    portals = {c.source_portal for c in catalog}
    assert len(catalog) == 20
    assert {"datos_gob_cl", "mindicador_cl", "owid", "world_bank"}.issubset(portals)
