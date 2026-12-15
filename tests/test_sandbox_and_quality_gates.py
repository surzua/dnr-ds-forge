"""Tests for isolated sandbox (.venv + self-healing code runner), Agent 2/3, and Layer 2 engine."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from dnr_ds_forge.agents.base import AgentContext
from dnr_ds_forge.agents.data_prep_eda import DataPrepEDAAgent
from dnr_ds_forge.agents.data_scout import OpenDataScoutAgent
from dnr_ds_forge.config import (
    ForgeSettings,
    ForgeYamlConfig,
    ProvidersCatalog,
    ProviderSpec,
)
from dnr_ds_forge.contracts.pipeline_contracts import (
    BaselineDefinition,
    DataManifestArtifact,
    DataManifestStatus,
    DSTaskFamily,
    HypothesisItem,
    ProblemSpecArtifact,
)
from dnr_ds_forge.contracts.run_state import PipelinePhase, RunCheckpoint, RunStatus
from dnr_ds_forge.intake.dnr_bridge import DNRBridge
from dnr_ds_forge.llm.discovery import ModelDiscoveryService, ProviderDiscoveryResult
from dnr_ds_forge.llm.providers import LLMResponse
from dnr_ds_forge.llm.router import FreeLLMRouter
from dnr_ds_forge.orchestrator.engine import ForgeEngine
from dnr_ds_forge.sandbox.code_runner import SandboxCodeRunner, truncate_output
from dnr_ds_forge.sandbox.venv_manager import WorkspaceVenvManager
from dnr_ds_forge.tools.global_open_data import OpenDataCandidate, OpenDataToolkit

FIXTURE_HISTORY = Path(__file__).parent / "fixtures" / "sample_dnr_history.json"


class _ScriptedRouter(FreeLLMRouter):
    """Deterministic fake router returning pre-scripted JSON payloads per phase/call."""

    def __init__(self, settings: ForgeSettings, responses: list[dict[str, Any]]) -> None:
        discovery = ModelDiscoveryService(settings)
        super().__init__(settings, discovery=discovery)
        self._responses = list(responses)
        self._idx = 0

    def get_discovered_models(self, force_refresh: bool = False):
        return {
            "gemini": ProviderDiscoveryResult(
                provider="gemini",
                active_models=["gemini-3.8-flash"],
                ranked_by_tier={
                    "reasoning": ["gemini-3.8-flash"],
                    "coding": ["gemini-3.8-flash"],
                    "structured_fast": ["gemini-3.8-flash"],
                },
            )
        }

    def complete_text(self, **kwargs: Any) -> LLMResponse:
        if self._idx >= len(self._responses):
            raise AssertionError(
                f"ScriptedRouter ran out of responses at call #{self._idx + 1} (phase={kwargs.get('phase')})"
            )
        payload = self._responses[self._idx]
        self._idx += 1
        self.budget_guard.record_usage(
            phase=kwargs.get("phase", "test"),
            prompt_tokens=100,
            completion_tokens=150,
            total_tokens=250,
        )
        return LLMResponse(
            provider="gemini",
            model="gemini-3.8-flash",
            content=json.dumps(payload, ensure_ascii=False),
            prompt_tokens=100,
            completion_tokens=150,
            total_tokens=250,
            latency_ms=10,
            key_index=0,
        )


class _StubToolkit(OpenDataToolkit):
    """Deterministic OpenDataToolkit returning pre-configured candidates without live portal hits."""

    def __init__(self, candidates_by_call: list[list[OpenDataCandidate]]) -> None:
        super().__init__()
        self._batches = list(candidates_by_call)
        self._idx = 0

    def discover_candidates(self, **kwargs: Any) -> list[OpenDataCandidate]:
        if self._idx < len(self._batches):
            batch = self._batches[self._idx]
            self._idx += 1
            return batch
        return []


def _test_settings(tmp_path: Path) -> ForgeSettings:
    forge_cfg = ForgeYamlConfig()
    forge_cfg.sandbox.min_verified_rows = 15
    forge_cfg.sandbox.max_self_heal_attempts = 3
    catalog = ProvidersCatalog(
        providers={
            "gemini": ProviderSpec(
                name="gemini",
                kind="google_genai",
                env_keys=["GEMINI_API_KEYS"],
                discovery_mode="google_genai_list",
            )
        },
        tier_provider_order={"reasoning": ["gemini"], "coding": ["gemini"], "structured_fast": ["gemini"]},
    )
    return ForgeSettings(
        root_dir=tmp_path,
        forge=forge_cfg,
        providers_catalog=catalog,
        provider_api_keys={"gemini": ["fake-key"]},
        dnr_local_history_path=FIXTURE_HISTORY,
    )


def _sample_problem_spec() -> ProblemSpecArtifact:
    return ProblemSpecArtifact(
        dnr_id="2026-12-12-001",
        project_slug="cortes-frontales-chile",
        title="Cortes Frontales por Comuna en Chile",
        executive_question="¿Qué comunas acumulan más horas sin suministro eléctrico durante sistemas frontales?",
        ds_task_family=DSTaskFamily.STATISTICAL_OR_ECONOMETRIC_INFERENCE,
        target_audience="Ciudadanía y periodistas de datos",
        community_value_proposition="Visibiliza brechas comunales verificables en duración de cortes.",
        hypotheses=[
            HypothesisItem(
                id="H1",
                statement="Las causas meteorológicas duran más que las operativas.",
                testable_signal="Mediana y P90 de duración por causa",
                expected_direction="Mayor en eventos meteorológicos",
            ),
            HypothesisItem(
                id="H2",
                statement="Comunas rurales presentan mayor duración de reposición.",
                testable_signal="Correlación ruralidad vs duración",
                expected_direction="Positiva",
            ),
        ],
        primary_ds_metric="MAE en horas",
        baseline_definition=BaselineDefinition(
            name="Mediana histórica por región",
            description="Predice la mediana histórica de duración por región y causa.",
            why_honest_benchmark="Replicable en planilla sin ML.",
        ),
        business_or_citizen_metric="Horas esperadas sin luz por hogar",
        recommended_split_strategy="grouped",
        data_requirements=["Registros oficiales de interrupciones SEC por comuna"],
        candidate_data_queries=["interrupciones electricas SEC"],
        explicit_non_goals=["No emitir alertas en tiempo real", "No inventar datos"],
        preferred_deployment_platform="hf_spaces",
        deployment_rationale="Requiere simulador interactivo en Python/Streamlit.",
    )


def _sample_csv_payload(rows: int = 25) -> bytes:
    lines = ["fecha;comuna;causa;clientes_afectados;duracion_horas"]
    for i in range(rows):
        causa = "meteorologica" if i % 2 == 0 else "operativa"
        dur = 5.2 + (i % 6) if causa == "meteorologica" else 1.8 + (i % 3)
        lines.append(f"2025-06-{(i % 28) + 1:02d};Comuna_{i % 5};{causa};{120 + i * 10};{dur:.2f}")
    return "\n".join(lines).encode("utf-8")


# =============================================================================
# 1. Sandbox: truncate_output, WorkspaceVenvManager, and SandboxCodeRunner
# =============================================================================


def test_truncate_output_preserves_head_and_traceback_tail() -> None:
    long_log = "START_CONTEXT\n" + ("x" * 10000) + "\nTraceback (most recent call last):\nValueError: boom"
    truncated = truncate_output(long_log, max_chars=500)
    assert len(truncated) <= 560
    assert "START_CONTEXT" in truncated
    assert "ValueError: boom" in truncated
    assert "truncated" in truncated


def test_sandbox_venv_timeout_path_guard_and_self_heal(tmp_path: Path) -> None:
    ws = tmp_path / "proj_sandbox"
    venv_mgr = WorkspaceVenvManager(ws, prefer_uv=True)
    python_exe = venv_mgr.ensure_venv()
    assert python_exe.exists()

    env = venv_mgr.build_env()
    assert env["VIRTUAL_ENV"] == str(ws.resolve() / ".venv")
    assert str(ws.resolve()) in env["PYTHONPATH"]

    runner = SandboxCodeRunner(ws, venv_manager=venv_mgr, default_timeout_seconds=15)

    # Path traversal must be rejected
    with pytest.raises(ValueError, match="outside workspace"):
        runner.safe_resolve("../escape.py")

    # Timeout enforcement
    runner.write_files({"slow.py": "import time\ntime.sleep(5)\n"})
    timeout_res = runner.run_python_script("slow.py", timeout_seconds=1)
    assert timeout_res.timed_out is True
    assert timeout_res.succeeded is False
    assert timeout_res.returncode == 124

    # Write -> Run -> Self-Heal succeeds on attempt 2
    def _heal(_attempt: int, _files: dict[str, str], failed: Any) -> dict[str, str]:
        assert "ZeroDivisionError" in failed.stderr
        return {"calc.py": "print('OK_HEALED', 42 // 2)\n"}

    heal_res = runner.write_run_self_heal(
        initial_files={"calc.py": "print(1 / 0)\n"},
        verify_fn=lambda: runner.run_python_script("calc.py"),
        heal_callback=_heal,
        max_attempts=3,
    )
    assert heal_res.succeeded is True
    assert heal_res.attempts == 2
    assert "OK_HEALED 21" in heal_res.last_result.stdout

    # Unrecoverable failure halts cleanly after max_attempts
    fail_res = runner.write_run_self_heal(
        initial_files={"broken.py": "raise RuntimeError('still broken')\n"},
        verify_fn=lambda: runner.run_python_script("broken.py"),
        heal_callback=lambda _a, f, _r: f,
        max_attempts=2,
    )
    assert fail_res.succeeded is False
    assert fail_res.attempts == 2


# =============================================================================
# 2. Agent 2 (OpenDataScoutAgent): READY and WAITING_HUMAN_INPUT
# =============================================================================


@respx.mock
def test_open_data_scout_ready_and_waiting_human_input(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    spec = _sample_problem_spec()

    # Case A: READY with verified SHA-256 and data/README.md
    csv_url = "https://datos.gob.cl/sec/cortes.csv"
    respx.get(csv_url).mock(
        return_value=httpx.Response(200, content=_sample_csv_payload(25), headers={"content-type": "text/csv"})
    )
    cand_ok = OpenDataCandidate(
        candidate_id="ckan:sec:cortes",
        source_portal="datos_gob_cl",
        title="Cortes Eléctricos SEC",
        download_url=csv_url,
        format_hint="CSV",
        organization="SEC Chile",
        license="CC BY 4.0",
    )
    router_ok = _ScriptedRouter(
        settings,
        responses=[
            {
                "ckan_queries": ["cortes electricos"],
                "mindicador_indicators": [],
                "owid_queries": [],
                "world_bank_codes": [],
                "hf_queries": [],
                "search_rationale": "Buscar registros oficiales de cortes eléctricos en datos.gob.cl.",
            },
            {
                "selected_candidate_ids": ["ckan:sec:cortes"],
                "selection_notes": "Dataset principal oficial de la SEC.",
            },
        ],
    )
    run_dir = tmp_path / "runs" / "r1"
    ctx = AgentContext(
        run_id="r1",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        settings=settings,
        router=router_ok,
        checkpoint=RunCheckpoint(run_id="r1"),
    )
    scout = OpenDataScoutAgent(ctx)
    manifest, manifest_path = scout.run(
        problem_spec=spec,
        toolkit=_StubToolkit([[cand_ok]]),
    )
    assert manifest.status == DataManifestStatus.READY
    assert len(manifest.verified_files) == 1
    assert manifest.verified_files[0].row_count == 25
    assert manifest_path.exists()
    ws_dir = settings.workspaces_dir / spec.project_slug
    assert (ws_dir / "data" / "README.md").exists()
    assert manifest.verified_files[0].sha256[:16] in (ws_dir / "data" / "README.md").read_text(encoding="utf-8")

    # Case B: WAITING_HUMAN_INPUT on HTTP 401
    private_url = "https://api.sec-private.cl/v1/cortes.csv"
    respx.get(private_url).mock(return_value=httpx.Response(401, json={"error": "API key required"}))
    cand_auth = OpenDataCandidate(
        candidate_id="direct:sec-auth",
        source_portal="direct_public_url",
        title="SEC API Privada",
        download_url=private_url,
        format_hint="CSV",
        organization="SEC",
    )
    router_auth = _ScriptedRouter(
        settings,
        responses=[
            {
                "ckan_queries": ["sec"],
                "mindicador_indicators": [],
                "owid_queries": [],
                "world_bank_codes": [],
                "hf_queries": [],
                "search_rationale": "Buscar fuente SEC.",
            },
            {
                "selected_candidate_ids": ["direct:sec-auth"],
                "selection_notes": "Única fuente encontrada.",
            },
        ],
    )
    ctx_auth = AgentContext(
        run_id="r2",
        run_dir=tmp_path / "runs" / "r2",
        artifacts_dir=tmp_path / "runs" / "r2" / "artifacts",
        settings=settings,
        router=router_auth,
        checkpoint=RunCheckpoint(run_id="r2"),
    )
    manifest_auth, _ = OpenDataScoutAgent(ctx_auth).run(
        problem_spec=spec,
        workspace_dir=tmp_path / "ws_auth",
        toolkit=_StubToolkit([[cand_auth]]),
    )
    assert manifest_auth.status == DataManifestStatus.WAITING_HUMAN_INPUT
    assert manifest_auth.human_input_request is not None
    assert manifest_auth.human_input_request.can_skip_to_fallback is True
    assert "/key" in manifest_auth.human_input_request.instructions


# =============================================================================
# 3. Agent 3 (DataPrepEDAAgent): self-heal + honest EDA + DATA_DICTIONARY.md
# =============================================================================


def _working_fetch_py() -> str:
    return """\
from __future__ import annotations
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def verify_or_fetch_raw_data() -> list[Path]:
    manifest = json.loads((ROOT / "data" / "02_data_manifest.json").read_text(encoding="utf-8"))
    verified: list[Path] = []
    for item in manifest["verified_files"]:
        path = Path(item["local_path"])
        assert path.exists(), f"Missing raw file: {path}"
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert sha == item["sha256"], f"SHA mismatch for {path}"
        verified.append(path)
    return verified

if __name__ == "__main__":
    verify_or_fetch_raw_data()
"""


def _working_clean_py() -> str:
    return """\
from __future__ import annotations
import csv, json, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def run_cleaning_pipeline() -> dict:
    raw_file = ROOT / "data" / "raw" / "cortes.csv"
    out_csv = ROOT / "data" / "processed" / "dataset_clean.csv"
    out_json = ROOT / "data" / "processed" / "eda_summary.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with raw_file.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            rows.append({
                "fecha": row["fecha"].strip(),
                "comuna": row["comuna"].strip(),
                "causa": row["causa"].strip().lower(),
                "clientes_afectados": int(row["clientes_afectados"]),
                "duracion_horas": float(row["duracion_horas"]),
            })

    cols = ["fecha", "comuna", "causa", "clientes_afectados", "duracion_horas"]
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    durs = [r["duracion_horas"] for r in rows]
    dates = sorted(r["fecha"] for r in rows)
    summary = {
        "row_count_clean": len(rows),
        "column_count": len(cols),
        "temporal_coverage": f"{dates[0]} to {dates[-1]}",
        "missingness_summary": {c: 0.0 for c in cols},
        "outlier_notes": [f"Duración máxima observada: {max(durs):.2f}h vs mediana {statistics.median(durs):.2f}h."],
        "preliminary_findings": [
            f"Se procesaron {len(rows)} interrupciones reales entre {dates[0]} y {dates[-1]}.",
            f"La duración mediana es {statistics.median(durs):.2f} horas.",
        ],
        "columns": [
            {"name": "fecha", "dtype": "date", "missing_pct": 0.0, "n_unique": len(set(dates)), "sample_values": dates[:2], "stats": f"{dates[0]}..{dates[-1]}"},
            {"name": "comuna", "dtype": "string", "missing_pct": 0.0, "n_unique": len({r['comuna'] for r in rows}), "sample_values": ["Comuna_0"], "stats": "categorical"},
            {"name": "causa", "dtype": "string", "missing_pct": 0.0, "n_unique": 2, "sample_values": ["meteorologica", "operativa"], "stats": "categorical"},
            {"name": "clientes_afectados", "dtype": "int", "missing_pct": 0.0, "n_unique": len(rows), "sample_values": [120], "stats": f"min={min(r['clientes_afectados'] for r in rows)}, max={max(r['clientes_afectados'] for r in rows)}"},
            {"name": "duracion_horas", "dtype": "float", "missing_pct": 0.0, "n_unique": len(set(durs)), "sample_values": durs[:2], "stats": f"min={min(durs):.2f}, median={statistics.median(durs):.2f}, max={max(durs):.2f}"},
        ],
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary

if __name__ == "__main__":
    run_cleaning_pipeline()
"""


def _working_schema_tests_py() -> str:
    return """\
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def test_raw_manifest_sha256_integrity():
    manifest = json.loads((ROOT / "data" / "02_data_manifest.json").read_text(encoding="utf-8"))
    for vf in manifest["verified_files"]:
        raw = Path(vf["local_path"])
        assert raw.exists()
        assert hashlib.sha256(raw.read_bytes()).hexdigest() == vf["sha256"]

def test_processed_dataset_exists_and_row_count():
    csv_path = ROOT / "data" / "processed" / "dataset_clean.csv"
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 15

def test_processed_columns_snake_case():
    csv_path = ROOT / "data" / "processed" / "dataset_clean.csv"
    with csv_path.open("r", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    assert header == ["fecha", "comuna", "causa", "clientes_afectados", "duracion_horas"]

def test_eda_summary_matches_processed_csv():
    summary = json.loads((ROOT / "data" / "processed" / "eda_summary.json").read_text(encoding="utf-8"))
    with (ROOT / "data" / "processed" / "dataset_clean.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert summary["row_count_clean"] == len(rows)
    assert summary["column_count"] == 5

def test_numeric_ranges_positive():
    with (ROOT / "data" / "processed" / "dataset_clean.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert all(float(r["duracion_horas"]) > 0 for r in rows)
    assert all(int(r["clientes_afectados"]) > 0 for r in rows)
"""


def test_data_prep_eda_agent_self_heals_and_builds_dictionary(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    spec = _sample_problem_spec()
    ws_dir = settings.workspaces_dir / spec.project_slug
    raw_file = ws_dir / "data" / "raw" / "cortes.csv"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = _sample_csv_payload(25)
    raw_file.write_bytes(raw_bytes)

    import hashlib

    manifest = DataManifestArtifact(
        dnr_id=spec.dnr_id,
        project_slug=spec.project_slug,
        status=DataManifestStatus.READY,
        verified_files=[
            {
                "local_path": str(raw_file),
                "source_name": "SEC Chile",
                "source_url": "https://datos.gob.cl/sec/cortes.csv",
                "downloaded_at_utc": datetime(2026, 12, 15, tzinfo=UTC),
                "http_status": 200,
                "content_type": "text/csv",
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "size_bytes": len(raw_bytes),
                "row_count": 25,
                "column_names": ["fecha", "comuna", "causa", "clientes_afectados", "duracion_horas"],
                "license": "CC BY 4.0",
                "encoding": "utf-8",
            }
        ],
    )

    # First LLM codegen intentionally has a bug in clean_py; second call (heal) fixes it!
    router = _ScriptedRouter(
        settings,
        responses=[
            {
                "fetch_py": _working_fetch_py(),
                "clean_py": "def run_cleaning_pipeline():\n    raise ValueError('wrong delimiter')\nif __name__ == '__main__':\n    run_cleaning_pipeline()\n"
                + ("# pad " * 10),
                "test_data_schema_py": _working_schema_tests_py(),
                "extra_packages": [],
            },
            {
                "fetch_py": _working_fetch_py(),
                "clean_py": _working_clean_py(),
                "test_data_schema_py": _working_schema_tests_py(),
                "extra_packages": [],
            },
            {
                "dataset_overview": "Dataset limpio de interrupciones eléctricas por comuna derivado de fuentes públicas.",
                "cleaning_decisions": ["Normalización de nombres a snake_case y parseo numérico estricto."],
                "column_docs": [
                    {
                        "name": "duracion_horas",
                        "description": "Duración total del corte eléctrico.",
                        "unit_or_format": "horas",
                        "source_and_transformation": "SEC datos abiertos, convertido a float.",
                    }
                ],
                "preliminary_findings": [
                    "Se verificaron 25 interrupciones reales sin datos sintéticos.",
                    "Los cortes meteorológicos superan la mediana operativa.",
                ],
                "outlier_notes": ["Sin valores extremos imposibles."],
            },
        ],
    )

    # Use current project's pytest-equipped interpreter directly via a lightweight WorkspaceVenvManager pointing to it
    class _HostVenvManager(WorkspaceVenvManager):
        @property
        def python_executable(self) -> Path:
            return Path(sys.executable)

        @property
        def bin_dir(self) -> Path:
            return Path(sys.executable).parent

        def ensure_venv(self, timeout_seconds: int = 180) -> Path:
            return Path(sys.executable)

    runner = SandboxCodeRunner(ws_dir, venv_manager=_HostVenvManager(ws_dir))
    ctx = AgentContext(
        run_id="r_prep",
        run_dir=tmp_path / "runs" / "r_prep",
        artifacts_dir=tmp_path / "runs" / "r_prep" / "artifacts",
        settings=settings,
        router=router,
        checkpoint=RunCheckpoint(run_id="r_prep"),
    )

    report, report_path = DataPrepEDAAgent(ctx).run(
        problem_spec=spec,
        data_manifest=manifest,
        workspace_dir=ws_dir,
        code_runner=runner,
        install_deps=False,
    )
    assert report.row_count_clean == 25
    assert report.column_count == 5
    assert report.data_schema_tests_passed is True
    assert report_path.exists()
    assert (ws_dir / "docs" / "DATA_DICTIONARY.md").exists()
    assert "duracion_horas" in (ws_dir / "docs" / "DATA_DICTIONARY.md").read_text(encoding="utf-8")


# =============================================================================
# 4. Orchestrator Layer 2: Automatic Fallback on UNVIABLE + Pause/Skip on Auth
# =============================================================================


@respx.mock
def test_engine_auto_fallbacks_when_primary_is_unviable(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    fallback_csv_url = "https://datos.gob.cl/sernac/alertas_seguridad.csv"
    respx.get(fallback_csv_url).mock(
        return_value=httpx.Response(
            200,
            content=_sample_csv_payload(20),
            headers={"content-type": "text/csv"},
        )
    )

    triage_payload = {
        "selected_primary_dnr_id": "2026-12-12-001",
        "ranked_candidates": [
            {
                "dnr_id": "2026-12-12-001",
                "topic": "Cortes de luz",
                "scores": {"community_impact": 9.0, "ds_rigor": 8.5, "open_data_viability": 8.0},
                "is_pure_rule_calculator": False,
                "proposed_ds_angle": "Modelar severidad comunal de cortes de luz ante frentes.",
                "candidate_open_data_sources": ["datos.gob.cl"],
                "rationale": "Alto impacto ciudadano.",
                "risks": [],
            },
            {
                "dnr_id": "2026-12-11-001",
                "topic": "Alertas SERNAC",
                "scores": {"community_impact": 8.5, "ds_rigor": 8.5, "open_data_viability": 8.5},
                "is_pure_rule_calculator": False,
                "proposed_ds_angle": "Detección de anomalías en alertas de seguridad vehicular SERNAC.",
                "candidate_open_data_sources": ["datos.gob.cl"],
                "rationale": "Datos abiertos reproducibles.",
                "risks": [],
            },
        ],
        "editorial_summary": "Seleccionado primario con fallback sólido de alertas vehiculares.",
    }

    spec_primary = _sample_problem_spec().model_copy(
        update={"dnr_id": "2026-12-12-001", "project_slug": "cortes-frontales-chile"}
    )
    spec_fallback = _sample_problem_spec().model_copy(
        update={"dnr_id": "2026-12-11-001", "project_slug": "alertas-vehiculares-sernac"}
    )

    router = _ScriptedRouter(
        settings,
        responses=[
            triage_payload,
            # Primary framing + primary scout plan (toolkit returns 0 -> UNVIABLE!)
            spec_primary.model_dump(mode="json"),
            {
                "ckan_queries": ["cortes luz"],
                "mindicador_indicators": [],
                "owid_queries": [],
                "world_bank_codes": [],
                "hf_queries": [],
                "search_rationale": "Buscar interrupciones eléctricas.",
            },
            # Fallback framing + fallback scout plan + fallback selection
            spec_fallback.model_dump(mode="json"),
            {
                "ckan_queries": ["sernac alertas"],
                "mindicador_indicators": [],
                "owid_queries": [],
                "world_bank_codes": [],
                "hf_queries": [],
                "search_rationale": "Buscar alertas vehiculares SERNAC.",
            },
            {
                "selected_candidate_ids": ["ckan:sernac:alertas"],
                "selection_notes": "Dataset oficial verificado de SERNAC.",
            },
        ],
    )

    toolkit = _StubToolkit(
        [
            [],  # Primary discovery #1 -> empty
            [],  # Primary fallback discovery -> empty -> UNVIABLE!
            [
                OpenDataCandidate(
                    candidate_id="ckan:sernac:alertas",
                    source_portal="datos_gob_cl",
                    title="Alertas Seguridad SERNAC",
                    download_url=fallback_csv_url,
                    format_hint="CSV",
                    organization="SERNAC",
                )
            ],
        ]
    )

    engine = ForgeEngine(
        settings,
        router=router,
        dnr_bridge=DNRBridge(settings),
        open_data_toolkit=toolkit,
        install_sandbox_deps=False,
    )
    res = engine.run(
        window_days=7,
        stop_after=PipelinePhase.DATA_SCOUT,
        dry_run=True,
        reference_time_utc=datetime(2026, 12, 15, 4, 0, tzinfo=UTC),
    )

    assert res.checkpoint.status == RunStatus.STOPPED_EARLY
    assert res.checkpoint.active_dnr_id == "2026-12-11-001"
    assert "2026-12-12-001" in res.checkpoint.skipped_dnr_ids
    assert res.problem_spec is not None and res.problem_spec.project_slug == "alertas-vehiculares-sernac"
    assert res.data_manifest is not None and res.data_manifest.status == DataManifestStatus.READY


@respx.mock
def test_engine_pauses_on_auth_wall_and_resumes_on_skip(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    auth_url = "https://api.sec-private.cl/cortes.csv"
    fallback_url = "https://datos.gob.cl/sernac/alertas.csv"
    respx.get(auth_url).mock(return_value=httpx.Response(401, json={"error": "API key required"}))
    respx.get(fallback_url).mock(
        return_value=httpx.Response(
            200,
            content=_sample_csv_payload(20),
            headers={"content-type": "text/csv"},
        )
    )

    triage_payload = {
        "selected_primary_dnr_id": "2026-12-12-001",
        "ranked_candidates": [
            {
                "dnr_id": "2026-12-12-001",
                "topic": "Cortes de luz",
                "scores": {"community_impact": 9.0, "ds_rigor": 8.5, "open_data_viability": 8.0},
                "is_pure_rule_calculator": False,
                "proposed_ds_angle": "Modelar severidad comunal de cortes de luz ante frentes.",
                "candidate_open_data_sources": ["SEC"],
                "rationale": "Alto impacto ciudadano.",
                "risks": [],
            },
            {
                "dnr_id": "2026-12-11-001",
                "topic": "Alertas SERNAC",
                "scores": {"community_impact": 8.5, "ds_rigor": 8.5, "open_data_viability": 8.5},
                "is_pure_rule_calculator": False,
                "proposed_ds_angle": "Detección de anomalías en alertas SERNAC.",
                "candidate_open_data_sources": ["datos.gob.cl"],
                "rationale": "Datos abiertos reproducibles.",
                "risks": [],
            },
        ],
        "editorial_summary": "Primario con fallback SERNAC.",
    }
    spec_primary = _sample_problem_spec().model_copy(
        update={"dnr_id": "2026-12-12-001", "project_slug": "cortes-frontales-chile"}
    )
    spec_fallback = _sample_problem_spec().model_copy(
        update={"dnr_id": "2026-12-11-001", "project_slug": "alertas-vehiculares-sernac"}
    )

    router = _ScriptedRouter(
        settings,
        responses=[
            triage_payload,
            spec_primary.model_dump(mode="json"),
            {
                "ckan_queries": ["cortes"],
                "mindicador_indicators": [],
                "owid_queries": [],
                "world_bank_codes": [],
                "hf_queries": [],
                "search_rationale": "Buscar cortes SEC.",
            },
            {
                "selected_candidate_ids": ["direct:sec"],
                "selection_notes": "Fuente principal SEC.",
            },
            # After /skip -> fallback framing + scout plan + scout selection
            spec_fallback.model_dump(mode="json"),
            {
                "ckan_queries": ["sernac"],
                "mindicador_indicators": [],
                "owid_queries": [],
                "world_bank_codes": [],
                "hf_queries": [],
                "search_rationale": "Buscar SERNAC.",
            },
            {
                "selected_candidate_ids": ["ckan:sernac"],
                "selection_notes": "Dataset abierto SERNAC.",
            },
        ],
    )

    toolkit = _StubToolkit(
        [
            [
                OpenDataCandidate(
                    candidate_id="direct:sec",
                    source_portal="direct_public_url",
                    title="SEC API",
                    download_url=auth_url,
                    format_hint="CSV",
                    organization="SEC",
                )
            ],
            [
                OpenDataCandidate(
                    candidate_id="ckan:sernac",
                    source_portal="datos_gob_cl",
                    title="Alertas SERNAC",
                    download_url=fallback_url,
                    format_hint="CSV",
                    organization="SERNAC",
                )
            ],
        ]
    )

    engine = ForgeEngine(
        settings,
        router=router,
        dnr_bridge=DNRBridge(settings),
        open_data_toolkit=toolkit,
        install_sandbox_deps=False,
    )
    paused = engine.run(
        window_days=7,
        stop_after=PipelinePhase.DATA_SCOUT,
        dry_run=True,
        reference_time_utc=datetime(2026, 12, 15, 4, 0, tzinfo=UTC),
    )
    assert paused.checkpoint.status == RunStatus.WAITING_HUMAN_INPUT
    assert paused.checkpoint.pending_human_prompt is not None
    assert "/skip" in paused.checkpoint.pending_human_prompt

    resumed = engine.skip_waiting_candidate(
        run_dir=paused.run_dir,
        stop_after=PipelinePhase.DATA_SCOUT,
    )
    assert resumed.checkpoint.status == RunStatus.STOPPED_EARLY
    assert resumed.checkpoint.active_dnr_id == "2026-12-11-001"
    assert "2026-12-12-001" in resumed.checkpoint.skipped_dnr_ids
    assert resumed.data_manifest is not None and resumed.data_manifest.status == DataManifestStatus.READY
