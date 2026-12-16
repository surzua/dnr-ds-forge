"""Layer 4 tests: 4 Quality Gates, GitHub/HF Spaces/Vercel mocked publishers, Agent 6, and Engine Packaging."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
import respx

from dnr_ds_forge.agents.base import AgentContext
from dnr_ds_forge.agents.craft_publisher import (
    QualityGateFailureError,
    SoftwareCraftAndPublisherAgent,
)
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
    EDAReportArtifact,
    HypothesisItem,
    ModelComparisonRow,
    ModelingResultArtifact,
    ProblemSpecArtifact,
    QualityGateResult,
    ReviewerDecision,
    ValidationCardArtifact,
    VerifiedDataFile,
)
from dnr_ds_forge.contracts.run_state import PipelinePhase, RunCheckpoint, RunStatus
from dnr_ds_forge.llm.discovery import ModelDiscoveryService, ProviderDiscoveryResult
from dnr_ds_forge.llm.providers import LLMResponse
from dnr_ds_forge.llm.router import FreeLLMRouter
from dnr_ds_forge.orchestrator.engine import ForgeEngine
from dnr_ds_forge.publishers.github_manager import (
    GitHubRepoInfo,
    GitHubRepoManager,
    normalize_github_topics,
)
from dnr_ds_forge.publishers.hf_spaces_deployer import (
    HFSpacesDeployer,
    build_hf_space_readme,
)
from dnr_ds_forge.publishers.vercel_deployer import VercelDeployer, VercelPublishError
from dnr_ds_forge.sandbox.code_runner import SandboxCodeRunner
from dnr_ds_forge.sandbox.quality_gates import (
    run_gate_pytest,
    run_gate_ruff,
    run_gate_security_and_size,
    run_gate_ui_smoke_test,
)
from dnr_ds_forge.sandbox.venv_manager import WorkspaceVenvManager

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _HostVenvManager(WorkspaceVenvManager):
    """Lightweight venv manager reusing the test interpreter (has pytest & ruff)."""

    @property
    def python_executable(self) -> Path:
        return Path(sys.executable)

    @property
    def bin_dir(self) -> Path:
        return Path(sys.executable).parent

    def ensure_venv(self, timeout_seconds: int = 180) -> Path:
        return Path(sys.executable)


class _ScriptedRouter(FreeLLMRouter):
    def __init__(self, settings: ForgeSettings, responses: list[dict[str, Any]]) -> None:
        super().__init__(settings, discovery=ModelDiscoveryService(settings))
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
        payload = self._responses[self._idx]
        self._idx += 1
        self.budget_guard.record_usage(
            phase=kwargs.get("phase", "packaging"),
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


def _test_settings(tmp_path: Path) -> ForgeSettings:
    forge_cfg = ForgeYamlConfig()
    catalog = ProvidersCatalog(
        providers={
            "gemini": ProviderSpec(
                name="gemini",
                kind="google_genai",
                env_keys=["GEMINI_API_KEYS"],
                discovery_mode="google_genai_list",
            )
        },
        tier_provider_order={
            "reasoning": ["gemini"],
            "coding": ["gemini"],
            "structured_fast": ["gemini"],
        },
    )
    # Symlink templates/ so Agent 6 resolves the real Jinja2 blueprints inside tmp_path
    (tmp_path / "templates").symlink_to(PROJECT_ROOT / "templates")
    return ForgeSettings(
        root_dir=tmp_path,
        forge=forge_cfg,
        providers_catalog=catalog,
        provider_api_keys={"gemini": ["fake-key"]},
        github_owner="surzua",
        github_pat="ghp_FAKEUNITTESTTOKEN1234567890abcd",
        hf_username="Sebanakin",
        hf_token="hf_FAKEUNITTESTTOKEN1234567890abcd",
        vercel_token="vercel_fake_unit_test_token_1234",
    )


def _seed_validated_workspace(
    tmp_path: Path, *, platform: str = "vercel"
) -> tuple[
    Path,
    ProblemSpecArtifact,
    DataManifestArtifact,
    EDAReportArtifact,
    ModelingResultArtifact,
    ValidationCardArtifact,
]:
    slug = "cortes-frontales-chile"
    ws = tmp_path / "workspaces" / slug
    for sub in ("data/raw", "data/processed", "docs", "models", "src/data", "src/features", "src/models", "tests"):
        (ws / sub).mkdir(parents=True, exist_ok=True)

    raw_csv = "fecha,comuna,causa,clientes_afectados,duracion_horas\n" + "\n".join(
        f"2025-06-{(i % 28) + 1:02d},Comuna_{i % 5},{'meteorologica' if i % 2 == 0 else 'operativa'},{100 + i * 5},{2.0 + (i % 6):.2f}"
        for i in range(40)
    )
    raw_bytes = raw_csv.encode("utf-8")
    raw_path = ws / "data" / "raw" / "cortes.csv"
    raw_path.write_bytes(raw_bytes)
    (ws / "data" / "processed" / "dataset_clean.csv").write_bytes(raw_bytes)
    (ws / "data" / "processed" / "predictions.csv").write_text(
        "comuna,actual,predicted\nComuna_0,5.0,4.8\nComuna_1,3.0,3.1\n", encoding="utf-8"
    )
    (ws / "data" / "processed" / "eda_summary.json").write_text(
        json.dumps({"row_count_clean": 40, "column_count": 5}), encoding="utf-8"
    )

    sha = hashlib.sha256(raw_bytes).hexdigest()
    manifest = DataManifestArtifact(
        dnr_id="2026-12-12-001",
        project_slug=slug,
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path=str(raw_path),
                source_name="SEC Interrupciones Chile",
                source_url="https://datos.gob.cl/sec/cortes.csv",
                downloaded_at_utc=datetime(2026, 12, 15, tzinfo=UTC),
                http_status=200,
                content_type="text/csv",
                sha256=sha,
                size_bytes=len(raw_bytes),
                row_count=40,
                column_names=["fecha", "comuna", "causa", "clientes_afectados", "duracion_horas"],
                license="CC BY 4.0",
                encoding="utf-8",
            )
        ],
    )
    (ws / "data" / "02_data_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    (ws / "data" / "README.md").write_text(
        f"# Data Provenance\n\n- SHA-256: `{sha}`\n", encoding="utf-8"
    )
    (ws / "docs" / "DATA_DICTIONARY.md").write_text("# Data Dictionary\n", encoding="utf-8")
    (ws / "docs" / "MODEL_CARD.md").write_text("# Model Card\n", encoding="utf-8")

    spec = ProblemSpecArtifact(
        dnr_id="2026-12-12-001",
        project_slug=slug,
        title="Cortes Eléctricos Frontales en Chile",
        executive_question="¿Qué comunas acumulan más horas sin luz durante sistemas frontales?",
        ds_task_family=DSTaskFamily.STATISTICAL_OR_ECONOMETRIC_INFERENCE,
        target_audience="Ciudadanía y analistas de energía",
        community_value_proposition="Mide brechas comunales de reposición con datos abiertos verificados.",
        hypotheses=[
            HypothesisItem(
                id="H1",
                statement="Los cortes meteorológicos duran más que los operativos.",
                testable_signal="Mediana por causa",
                expected_direction="Mayor en meteorológicos",
            ),
            HypothesisItem(
                id="H2",
                statement="Existe heterogeneidad significativa entre comunas.",
                testable_signal="Dispersión inter-comunal",
                expected_direction="Alta varianza",
            ),
        ],
        primary_ds_metric="MAE",
        baseline_definition=BaselineDefinition(
            name="Media global",
            description="Predice el promedio global de duración.",
            why_honest_benchmark="Benchmark trivial sin covariables.",
        ),
        business_or_citizen_metric="Horas esperadas sin suministro por evento",
        recommended_split_strategy="grouped",
        data_requirements=["Registros históricos abiertos de cortes eléctricos"],
        candidate_data_queries=["interrupciones electricas chile"],
        explicit_non_goals=["No predice cortes en tiempo real", "No reemplaza reportes oficiales SEC"],
        preferred_deployment_platform=platform,  # type: ignore[arg-type]
        deployment_rationale="App interactiva rápida para explorar hallazgos.",
    )

    eda = EDAReportArtifact(
        project_slug=slug,
        fetch_script_path="src/data/fetch.py",
        clean_script_path="src/data/clean.py",
        processed_dataset_path="data/processed/dataset_clean.csv",
        data_dictionary_path="docs/DATA_DICTIONARY.md",
        row_count_clean=40,
        column_count=5,
        temporal_coverage="2025-06-01 to 2025-06-28",
        missingness_summary={"duracion_horas": 0.0},
        outlier_notes=["Sin valores negativos."],
        preliminary_findings=["Se procesaron 40 eventos reales en 5 comunas."],
        data_schema_tests_passed=True,
    )

    modeling = ModelingResultArtifact(
        project_slug=slug,
        split_strategy="descriptive_inference",
        baseline_metric_value=1.85,
        best_model_name="Entity-Level Mean (Grouped Benchmark)",
        best_model_metric_value=1.12,
        beats_baseline=True,
        comparisons=[
            ModelComparisonRow(
                model_name="Global Mean (Baseline)",
                is_baseline=True,
                primary_metric_name="MAE",
                primary_metric_value=1.85,
            ),
            ModelComparisonRow(
                model_name="Entity-Level Mean (Grouped Benchmark)",
                is_baseline=False,
                primary_metric_name="MAE",
                primary_metric_value=1.12,
            ),
        ],
        top_features_or_shap=[
            {"feature": "causa_meteorologica", "importance": 1.42, "method": "standardized_coef"}
        ],
        exported_artifacts=["models/modeling_metrics.json", "data/processed/predictions.csv"],
        reproducibility_verified=True,
    )
    (ws / "models" / "04_modeling_result.json").write_text(
        modeling.model_dump_json(indent=2), encoding="utf-8"
    )
    (ws / "models" / "modeling_metrics.json").write_text(
        json.dumps({"target_column": "duracion_horas", "higher_is_better": False}),
        encoding="utf-8",
    )

    validation = ValidationCardArtifact(
        project_slug=slug,
        decision=ReviewerDecision.APPROVE_MODEL,
        leakage_audit_passed=True,
        leakage_findings=[],
        baseline_comparison_summary="El modelo agrupado reduce el MAE de 1.85 a 1.12 (-39.5%).",
        citizen_impact_translation="Permite anticipar con menor error las horas sin suministro en cada comuna.",
        limitations=["Cobertura acotada a un mes de prueba.", "No incluye variables de viento por hora."],
        model_card_path="docs/MODEL_CARD.md",
    )
    (ws / "models" / "05_validation_card.json").write_text(
        validation.model_dump_json(indent=2), encoding="utf-8"
    )

    # Clean minimal src/ and tests/ (>= 3 existing real tests; Agent 6 adds 3 more -> 6 total >= 5)
    for pkg in ("src/__init__.py", "src/data/__init__.py", "src/features/__init__.py", "src/models/__init__.py"):
        (ws / pkg).write_text('"""Package."""\n', encoding="utf-8")

    (ws / "src" / "data" / "clean.py").write_text(
        '"""Clean helper."""\n\n\ndef compute_mean(values: list[float]) -> float:\n    return sum(values) / len(values)\n',
        encoding="utf-8",
    )
    (ws / "tests" / "test_data_schema.py").write_text(
        '''"""Schema tests."""

from __future__ import annotations

from pathlib import Path

from src.data.clean import compute_mean

ROOT = Path(__file__).resolve().parents[1]


def test_processed_csv_exists() -> None:
    assert (ROOT / "data" / "processed" / "dataset_clean.csv").is_file()


def test_clean_mean_helper() -> None:
    assert compute_mean([2.0, 4.0]) == 3.0


def test_manifest_file_exists() -> None:
    assert (ROOT / "data" / "02_data_manifest.json").is_file()
''',
        encoding="utf-8",
    )

    return ws, spec, manifest, eda, modeling, validation


def _sample_editorial_response() -> dict[str, Any]:
    return {
        "executive_tagline": "Análisis abierto y reproducible de cortes eléctricos por sistemas frontales en Chile.",
        "headline_finding": "El enfoque agrupado reduce el MAE de 1.85 a 1.12 horas (-39.5%) frente al baseline de media global usando datos abiertos verificados.",
        "github_topics": ["data-science", "open-data", "chile", "energy", "reproducible-research"],
        "linkedin_draft": (
            "¿Cuántas horas sin luz enfrentan las comunas durante sistemas frontales?\n"
            "Analizamos datos abiertos verificados: el modelo agrupado bajó el MAE de 1.85 a 1.12 horas.\n"
            "App interactiva: {APP_URL}\nCódigo abierto: {GITHUB_URL}"
        ),
        "reddit_draft": (
            "Comparto un análisis abierto y reproducible de cortes eléctricos en Chile.\n"
            "El enfoque agrupado redujo el MAE de 1.85 a 1.12 frente a media global. "
            "Incluye limitaciones claras y SHA-256 de fuentes.\nApp: {APP_URL} | Repo: {GITHUB_URL}"
        ),
        "x_draft": (
            "1/3 Analizamos datos abiertos de cortes eléctricos en Chile.\n"
            "2/3 El enfoque agrupado redujo el MAE de 1.85 a 1.12 horas vs baseline.\n"
            "3/3 Explora la app en {APP_URL} y el código en {GITHUB_URL}."
        ),
    }


# =============================================================================
# 1. Deterministic 4 Quality Gates Tests
# =============================================================================


def test_quality_gates_detect_ruff_trivial_tests_secrets_and_env(tmp_path: Path) -> None:
    ws = tmp_path / "ws_bad"
    (ws / "src").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)

    # Gate 1 fail: unused import
    (ws / "src" / "bad.py").write_text("import os\nx = 1\n", encoding="utf-8")
    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))
    g1 = run_gate_ruff(ws, code_runner=runner)
    assert g1.passed is False
    assert "F401" in g1.details

    # Gate 2 fail: trivial `assert True` and < 5 tests
    (ws / "tests" / "test_trivial.py").write_text(
        "def test_fake():\n    assert True\n", encoding="utf-8"
    )
    g2 = run_gate_pytest(ws, code_runner=runner, min_tests=5)
    assert g2.passed is False
    assert "trivial" in g2.details.lower()

    # Gate 3 fail: leaked secret token + forbidden .env
    (ws / "src" / "secret.py").write_text(
        'TOKEN = "ghp_1234567890abcdefghijklmnop"\n', encoding="utf-8"
    )
    (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
    g3 = run_gate_security_and_size(ws)
    assert g3.passed is False
    assert ".env" in g3.details
    assert "secret" in g3.details.lower()

    # Gate 3 fail: file > max_single_file_mb
    ws_big = tmp_path / "ws_big"
    ws_big.mkdir()
    (ws_big / "huge.bin").write_bytes(b"a" * (2 * 1024 * 1024))
    g3_big = run_gate_security_and_size(ws_big, max_single_file_mb=1.0, max_repo_size_mb=10.0)
    assert g3_big.passed is False
    assert "limit 1 MB" in g3_big.details


def test_quality_gate_vercel_smoke_test_pass_and_broken_ref_fail(tmp_path: Path) -> None:
    ws = tmp_path / "ws_vercel"
    (ws / "app" / "data").mkdir(parents=True)
    (ws / "app" / "vercel.json").write_text('{"cleanUrls": true}', encoding="utf-8")
    (ws / "app" / "index.html").write_text(
        '<html><body><script src="./app.js"></script></body></html>', encoding="utf-8"
    )
    (ws / "app" / "app.js").write_text('const U = "./data/bundle.json";', encoding="utf-8")
    (ws / "app" / "data" / "bundle.json").write_text('{"ok": true}', encoding="utf-8")

    ok = run_gate_ui_smoke_test(ws, target_platform="vercel")
    assert ok.passed is True
    assert "HTTP 200" in ok.details

    # Break local reference -> must fail
    (ws / "app" / "data" / "bundle.json").unlink()
    bad = run_gate_ui_smoke_test(ws, target_platform="vercel")
    assert bad.passed is False


# =============================================================================
# 2. Mocked Publishers: GitHub, Hugging Face Spaces, Vercel
# =============================================================================


@respx.mock
def test_github_repo_manager_private_create_topics_public_and_safe_push(tmp_path: Path) -> None:
    assert normalize_github_topics(["Data Science!", "Open_Data", "chile", "chile"]) == [
        "data-science",
        "open-data",
        "chile",
    ]

    respx.get("https://api.github.com/repos/surzua/my-ds-proj").mock(
        return_value=httpx.Response(404, json={"message": "Not Found"})
    )
    create_route = respx.post("https://api.github.com/user/repos").mock(
        return_value=httpx.Response(
            201,
            json={
                "name": "my-ds-proj",
                "full_name": "surzua/my-ds-proj",
                "html_url": "https://github.com/surzua/my-ds-proj",
                "clone_url": "https://github.com/surzua/my-ds-proj.git",
                "private": True,
                "default_branch": "main",
                "owner": {"login": "surzua"},
            },
        )
    )
    topics_route = respx.put("https://api.github.com/repos/surzua/my-ds-proj/topics").mock(
        return_value=httpx.Response(200, json={"names": ["data-science", "chile"]})
    )
    patch_route = respx.patch("https://api.github.com/repos/surzua/my-ds-proj").mock(
        return_value=httpx.Response(
            200,
            json={
                "name": "my-ds-proj",
                "full_name": "surzua/my-ds-proj",
                "html_url": "https://github.com/surzua/my-ds-proj",
                "clone_url": "https://github.com/surzua/my-ds-proj.git",
                "private": False,
                "homepage": "https://my-ds-proj.vercel.app",
                "default_branch": "main",
                "owner": {"login": "surzua"},
            },
        )
    )

    mgr = GitHubRepoManager(owner="surzua", token="ghp_SECRETTOKENVALUE1234567890")
    repo = mgr.create_or_get_repo(
        "my-ds-proj",
        description="Senior DS portfolio project",
        private=True,
        topics=["Data Science", "Chile"],
    )
    assert repo.private is True
    assert repo.html_url == "https://github.com/surzua/my-ds-proj"
    assert create_route.called
    assert json.loads(create_route.calls[0].request.content)["private"] is True
    assert topics_route.called

    pub = mgr.set_repo_public(
        "my-ds-proj",
        homepage="https://my-ds-proj.vercel.app",
        topics=["data-science"],
    )
    assert pub.private is False
    assert pub.homepage == "https://my-ds-proj.vercel.app"
    assert patch_route.called


@respx.mock
def test_hf_spaces_deployer_creates_private_space_commits_ndjson_and_publishes(tmp_path: Path) -> None:
    ws = tmp_path / "ws_hf"
    (ws / "app").mkdir(parents=True)
    (ws / "models").mkdir(parents=True)
    (ws / "data" / "raw").mkdir(parents=True)
    (ws / "data" / "processed").mkdir(parents=True)
    (ws / "app" / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (ws / "app" / "Dockerfile").write_text("FROM python:3.11-slim\n", encoding="utf-8")
    (ws / "README.md").write_text("# My Space\nBody text.\n", encoding="utf-8")
    (ws / "data" / "processed" / "dataset_clean.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    # Small models/*.joblib (<= 10 MB) MUST be included so HF Docker Spaces can load best_model.joblib,
    # whereas arbitrary .pkl / data/raw / .env MUST be excluded from HF NDJSON commit:
    (ws / "models" / "best_model.joblib").write_bytes(b"\x80binary")
    (ws / "models" / "scratch.pkl").write_bytes(b"\x80pickle")
    (ws / "data" / "raw" / "raw.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (ws / ".env").write_text("HF_TOKEN=hf_shouldneverupload\n", encoding="utf-8")

    readme_fm = build_hf_space_readme(title="My Space", existing_readme="# My Space\n")
    assert readme_fm.startswith("---\n")
    assert "sdk: docker" in readme_fm

    respx.get("https://huggingface.co/api/whoami-v2").mock(
        return_value=httpx.Response(200, json={"name": "Sebanakin"})
    )
    create_route = respx.post("https://huggingface.co/api/repos/create").mock(
        return_value=httpx.Response(201, json={"url": "https://huggingface.co/spaces/Sebanakin/my-space"})
    )
    commit_route = respx.post("https://huggingface.co/api/spaces/Sebanakin/my-space/commit/main").mock(
        return_value=httpx.Response(200, json={"commitUrl": "https://huggingface.co/spaces/Sebanakin/my-space/commit/abc"})
    )
    respx.get("https://huggingface.co/api/spaces/Sebanakin/my-space/runtime").mock(
        return_value=httpx.Response(200, json={"stage": "BUILDING"})
    )
    public_route = respx.put("https://huggingface.co/api/spaces/Sebanakin/my-space/settings").mock(
        return_value=httpx.Response(200, json={"private": False})
    )

    deployer = HFSpacesDeployer(token="hf_TESTTOKEN1234567890")
    info = deployer.deploy_workspace(ws, slug="my-space", title="My Space", private=True)
    assert info.repo_id == "Sebanakin/my-space"
    assert info.private is True
    assert info.runtime_stage == "BUILDING"
    assert create_route.called
    assert commit_route.called

    # Inspect NDJSON payload: Dockerfile + README.md + models/*.joblib included; .pkl/.env/raw excluded
    ndjson_lines = commit_route.calls[0].request.content.decode("utf-8").splitlines()
    file_entries = {
        json.loads(line)["value"]["path"]: json.loads(line)["value"]["content"]
        for line in ndjson_lines[1:]
    }
    assert "Dockerfile" in file_entries
    assert "app/main.py" in file_entries
    assert "README.md" in file_entries
    assert "models/best_model.joblib" in file_entries
    assert "models/scratch.pkl" not in file_entries
    assert "data/raw/raw.csv" not in file_entries
    assert ".env" not in file_entries
    decoded_readme = base64.b64decode(file_entries["README.md"]).decode("utf-8")
    assert "sdk: docker" in decoded_readme

    pub = deployer.set_space_public("my-space")
    assert pub.private is False
    assert public_route.called


@respx.mock
def test_vercel_deployer_preview_poll_production_and_error(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    (app_dir / "data").mkdir(parents=True)
    (app_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    (app_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")
    (app_dir / "vercel.json").write_text('{"cleanUrls": true}', encoding="utf-8")
    (app_dir / "data" / "bundle.json").write_text('{"ok": true}', encoding="utf-8")

    deploy_route = respx.post("https://api.vercel.com/v13/deployments").mock(
        side_effect=[
            httpx.Response(
                200,
                json={"id": "dpl_1", "url": "cortes-preview-123.vercel.app", "readyState": "BUILDING"},
            ),
            httpx.Response(
                200,
                json={"id": "dpl_2", "url": "cortes-frontales.vercel.app", "readyState": "READY"},
            ),
            httpx.Response(
                200,
                json={"id": "dpl_3", "url": "cortes-err.vercel.app", "readyState": "ERROR"},
            ),
        ]
    )
    respx.get("https://api.vercel.com/v13/deployments/dpl_1").mock(
        return_value=httpx.Response(
            200,
            json={"id": "dpl_1", "url": "cortes-preview-123.vercel.app", "readyState": "READY"},
        )
    )

    deployer = VercelDeployer(token="vercel_token_mock")
    preview = deployer.deploy_directory(
        app_dir,
        project_name="cortes-frontales",
        target="preview",
        poll_timeout_seconds=10,
        poll_interval_seconds=0.01,
    )
    assert preview.ready_state == "READY"
    assert preview.url == "https://cortes-preview-123.vercel.app"
    assert deploy_route.called
    first_body = json.loads(deploy_route.calls[0].request.content)
    assert "target" not in first_body
    assert len(first_body["files"]) == 4

    prod = deployer.promote_to_production(app_dir, project_name="cortes-frontales")
    assert prod.target == "production"
    assert prod.url == "https://cortes-frontales.vercel.app"
    second_body = json.loads(deploy_route.calls[1].request.content)
    assert second_body["target"] == "production"

    with pytest.raises(VercelPublishError, match="ERROR"):
        deployer.deploy_directory(app_dir, project_name="cortes-frontales")


# =============================================================================
# 3. Agent 6 + Engine Packaging (Hard Quality Gate Block + Mocked Full Publish)
# =============================================================================


def test_agent6_blocks_publishing_when_quality_gates_fail(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    ws, spec, manifest, eda, modeling, validation = _seed_validated_workspace(
        tmp_path, platform="vercel"
    )
    # Plant a leaked token in workspace so Gate 3 MUST fail and block all publishers
    (ws / "src" / "leaked.py").write_text(
        'API_KEY = "AIzaSyD1234567890abcdefghijklmnop"\n', encoding="utf-8"
    )

    router = _ScriptedRouter(settings, responses=[_sample_editorial_response()])
    run_dir = tmp_path / "runs" / "r_block"
    ctx = AgentContext(
        run_id="r_block",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        settings=settings,
        router=router,
        checkpoint=RunCheckpoint(run_id="r_block"),
    )
    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))

    class _ExplodingGitHub(GitHubRepoManager):
        def create_or_get_repo(self, *args: Any, **kwargs: Any) -> GitHubRepoInfo:
            raise AssertionError("GitHub MUST NOT be called when Quality Gates fail!")

    gh_guard = _ExplodingGitHub(owner="surzua", token="ghp_test12345678901234567890")
    agent = SoftwareCraftAndPublisherAgent(ctx)
    with pytest.raises(QualityGateFailureError) as exc_info:
        agent.run(
            problem_spec=spec,
            data_manifest=manifest,
            eda_report=eda,
            modeling_result=modeling,
            validation_card=validation,
            workspace_dir=ws,
            dry_run=False,
            install_deps=False,
            code_runner=runner,
            github_manager=gh_guard,
        )
    assert any(
        g.gate_name == "gate_3_security_and_size" and not g.passed
        for g in exc_info.value.report.gates
    )


@respx.mock
def test_engine_resumes_validated_run_into_packaging_and_waiting_approval(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    ws, spec, manifest, eda, modeling, validation = _seed_validated_workspace(
        tmp_path, platform="vercel"
    )

    # Create a completed Layer 3 checkpoint + artifacts ready to resume into PACKAGING
    run_id = "run_layer4_resume_test"
    run_dir = settings.runs_dir / run_id
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "01_problem_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    (artifacts_dir / "02_data_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (artifacts_dir / "03_eda_report.json").write_text(eda.model_dump_json(indent=2), encoding="utf-8")
    (artifacts_dir / "04_modeling_result.json").write_text(modeling.model_dump_json(indent=2), encoding="utf-8")
    (artifacts_dir / "05_validation_card.json").write_text(validation.model_dump_json(indent=2), encoding="utf-8")

    cp = RunCheckpoint(
        run_id=run_id,
        dry_run=False,
        status=RunStatus.STOPPED_EARLY,
        current_phase=PipelinePhase.PACKAGING,
        completed_phases=[
            PipelinePhase.INTAKE,
            PipelinePhase.TRIAGE,
            PipelinePhase.FRAMING,
            PipelinePhase.DATA_SCOUT,
            PipelinePhase.DATA_PREP,
            PipelinePhase.MODELING,
            PipelinePhase.VALIDATION,
        ],
        active_dnr_id=spec.dnr_id,
        project_slug=spec.project_slug,
    )
    cp.save_atomic(run_dir / "checkpoint.json")

    # Mock GitHub + Vercel APIs
    respx.get(f"https://api.github.com/repos/surzua/{spec.project_slug}").mock(
        return_value=httpx.Response(404, json={"message": "Not Found"})
    )
    respx.post("https://api.github.com/user/repos").mock(
        return_value=httpx.Response(
            201,
            json={
                "name": spec.project_slug,
                "full_name": f"surzua/{spec.project_slug}",
                "html_url": f"https://github.com/surzua/{spec.project_slug}",
                "clone_url": f"https://github.com/surzua/{spec.project_slug}.git",
                "private": True,
                "default_branch": "main",
                "owner": {"login": "surzua"},
            },
        )
    )
    respx.put(f"https://api.github.com/repos/surzua/{spec.project_slug}/topics").mock(
        return_value=httpx.Response(200, json={"names": ["data-science", "chile"]})
    )
    respx.patch(f"https://api.github.com/repos/surzua/{spec.project_slug}").mock(
        return_value=httpx.Response(
            200,
            json={
                "name": spec.project_slug,
                "full_name": f"surzua/{spec.project_slug}",
                "html_url": f"https://github.com/surzua/{spec.project_slug}",
                "clone_url": f"https://github.com/surzua/{spec.project_slug}.git",
                "private": True,
                "homepage": "https://cortes-frontales-chile-preview.vercel.app",
                "default_branch": "main",
                "owner": {"login": "surzua"},
            },
        )
    )
    respx.post("https://api.vercel.com/v13/deployments").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "dpl_preview_1",
                "url": "cortes-frontales-chile-preview.vercel.app",
                "readyState": "READY",
            },
        )
    )

    gh_mgr = GitHubRepoManager(owner="surzua", token=settings.github_pat or "ghp_mock")
    vc_deployer = VercelDeployer(token=settings.vercel_token or "vc_mock")
    router = _ScriptedRouter(settings, responses=[_sample_editorial_response()])

    engine = ForgeEngine(
        settings,
        router=router,
        install_sandbox_deps=False,
        code_runner_factory=lambda w: SandboxCodeRunner(w, venv_manager=_HostVenvManager(w)),
        github_manager=gh_mgr,
        vercel_deployer=vc_deployer,
        enable_ux_review=False,
        enable_ci_guardian=False,
    )

    with patch.object(GitHubRepoManager, "push_workspace", return_value="deadbeef123456") as mock_push:
        result = engine.resume_from_checkpoint(
            run_dir=run_dir,
            stop_after=PipelinePhase.PACKAGING,
            dry_run=False,
        )

    assert mock_push.called
    assert result.deployment_card is not None
    card = result.deployment_card
    assert card.target_platform == "vercel"
    assert card.private_github_url == f"https://github.com/surzua/{spec.project_slug}"
    assert card.preview_app_url == "https://cortes-frontales-chile-preview.vercel.app"
    assert len(card.quality_gates) == 4
    assert all(g.passed for g in card.quality_gates)

    assert result.checkpoint.status == RunStatus.WAITING_HUMAN_APPROVAL
    assert PipelinePhase.PACKAGING in result.checkpoint.completed_phases
    assert (artifacts_dir / "06_deployment_card.json").is_file()
    assert (ws / ".github" / "workflows" / "ci.yml").is_file()
    assert (ws / "Makefile").is_file()
    assert (ws / "pyproject.toml").is_file()
    assert (ws / "docs" / "LAUNCH_KIT.md").is_file()
    assert "https://cortes-frontales-chile-preview.vercel.app" in (ws / "README.md").read_text(encoding="utf-8")
    assert "https://cortes-frontales-chile-preview.vercel.app" in (ws / "docs" / "LAUNCH_KIT.md").read_text(encoding="utf-8")


@respx.mock
def test_agent6_streamlit_blueprint_and_hf_spaces_publish(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    ws, spec, manifest, eda, modeling, validation = _seed_validated_workspace(
        tmp_path, platform="hf_spaces"
    )
    router = _ScriptedRouter(settings, responses=[_sample_editorial_response()])
    run_dir = tmp_path / "runs" / "r_hf"
    ctx = AgentContext(
        run_id="r_hf",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        settings=settings,
        router=router,
        checkpoint=RunCheckpoint(run_id="r_hf"),
    )
    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))

    # Mock GitHub + HF Spaces APIs
    respx.get(f"https://api.github.com/repos/surzua/{spec.project_slug}").mock(
        return_value=httpx.Response(404, json={"message": "Not Found"})
    )
    respx.post("https://api.github.com/user/repos").mock(
        return_value=httpx.Response(
            201,
            json={
                "name": spec.project_slug,
                "full_name": f"surzua/{spec.project_slug}",
                "html_url": f"https://github.com/surzua/{spec.project_slug}",
                "clone_url": f"https://github.com/surzua/{spec.project_slug}.git",
                "private": True,
                "default_branch": "main",
                "owner": {"login": "surzua"},
            },
        )
    )
    respx.put(f"https://api.github.com/repos/surzua/{spec.project_slug}/topics").mock(
        return_value=httpx.Response(200, json={"names": ["data-science"]})
    )
    respx.patch(f"https://api.github.com/repos/surzua/{spec.project_slug}").mock(
        return_value=httpx.Response(
            200,
            json={
                "name": spec.project_slug,
                "full_name": f"surzua/{spec.project_slug}",
                "html_url": f"https://github.com/surzua/{spec.project_slug}",
                "clone_url": f"https://github.com/surzua/{spec.project_slug}.git",
                "private": True,
                "homepage": f"https://huggingface.co/spaces/Sebanakin/{spec.project_slug}",
                "default_branch": "main",
                "owner": {"login": "surzua"},
            },
        )
    )
    respx.post("https://huggingface.co/api/repos/create").mock(
        return_value=httpx.Response(201, json={"url": f"https://huggingface.co/spaces/Sebanakin/{spec.project_slug}"})
    )
    respx.post(f"https://huggingface.co/api/spaces/Sebanakin/{spec.project_slug}/commit/main").mock(
        return_value=httpx.Response(200, json={"commitUrl": "https://huggingface.co/commit/123"})
    )
    respx.get(f"https://huggingface.co/api/spaces/Sebanakin/{spec.project_slug}/runtime").mock(
        return_value=httpx.Response(200, json={"stage": "BUILDING"})
    )

    gh_mgr = GitHubRepoManager(owner="surzua", token=settings.github_pat or "ghp_mock")
    hf_dep = HFSpacesDeployer(token=settings.hf_token or "hf_mock", username="Sebanakin")

    # Mock only Streamlit subprocess smoke test in this unit test (host test venv doesn't ship streamlit);
    # Gates 1 (ruff), 2 (pytest on app/main.py), and 3 (secret/size) run 100% for real!
    fake_smoke = QualityGateResult(
        gate_name="gate_4_ui_smoke_test",
        passed=True,
        details="Streamlit smoke test passed (unit mock).",
    )
    with (
        patch("dnr_ds_forge.sandbox.quality_gates._smoke_test_streamlit", return_value=fake_smoke),
        patch.object(GitHubRepoManager, "push_workspace", return_value="abc123"),
    ):
        card, card_path = SoftwareCraftAndPublisherAgent(ctx).run(
            problem_spec=spec,
            data_manifest=manifest,
            eda_report=eda,
            modeling_result=modeling,
            validation_card=validation,
            workspace_dir=ws,
            dry_run=False,
            install_deps=False,
            code_runner=runner,
            github_manager=gh_mgr,
            hf_deployer=hf_dep,
            run_ux_review=False,
            run_ci_guardian=False,
        )

    assert card_path.is_file()
    assert card.target_platform == "hf_spaces"
    assert card.preview_app_url == f"https://huggingface.co/spaces/Sebanakin/{spec.project_slug}"
    assert all(g.passed for g in card.quality_gates)
    assert (ws / "app" / "main.py").is_file()
    assert (ws / "app" / "Dockerfile").is_file()
    assert (ws / "tests" / "test_app_logic.py").is_file()


@respx.mock
def test_agent6_auto_falls_back_to_vercel_when_hf_returns_402(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    ws, spec, manifest, eda, modeling, validation = _seed_validated_workspace(
        tmp_path, platform="hf_spaces"
    )
    router = _ScriptedRouter(settings, responses=[_sample_editorial_response()])
    run_dir = tmp_path / "runs" / "r_hf_402"
    ctx = AgentContext(
        run_id="r_hf_402",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        settings=settings,
        router=router,
        checkpoint=RunCheckpoint(run_id="r_hf_402"),
    )
    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))

    respx.get(f"https://api.github.com/repos/surzua/{spec.project_slug}").mock(
        return_value=httpx.Response(404, json={"message": "Not Found"})
    )
    respx.post("https://api.github.com/user/repos").mock(
        return_value=httpx.Response(
            201,
            json={
                "name": spec.project_slug,
                "full_name": f"surzua/{spec.project_slug}",
                "html_url": f"https://github.com/surzua/{spec.project_slug}",
                "clone_url": f"https://github.com/surzua/{spec.project_slug}.git",
                "private": True,
                "default_branch": "main",
                "owner": {"login": "surzua"},
            },
        )
    )
    respx.put(f"https://api.github.com/repos/surzua/{spec.project_slug}/topics").mock(
        return_value=httpx.Response(200, json={"names": ["data-science"]})
    )
    respx.patch(f"https://api.github.com/repos/surzua/{spec.project_slug}").mock(
        return_value=httpx.Response(
            200,
            json={
                "name": spec.project_slug,
                "full_name": f"surzua/{spec.project_slug}",
                "html_url": f"https://github.com/surzua/{spec.project_slug}",
                "clone_url": f"https://github.com/surzua/{spec.project_slug}.git",
                "private": True,
                "homepage": "https://cortes-402-fallback.vercel.app",
                "default_branch": "main",
                "owner": {"login": "surzua"},
            },
        )
    )
    # HF returns HTTP 402 (PRO required for Docker Spaces)
    respx.post("https://huggingface.co/api/repos/create").mock(
        return_value=httpx.Response(
            402,
            json={"error": "Docker Spaces require a PRO subscription."},
        )
    )
    # Vercel accepts the automatic fallback deployment
    respx.post("https://api.vercel.com/v13/deployments").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "dpl_fallback_1",
                "url": "cortes-402-fallback.vercel.app",
                "readyState": "READY",
            },
        )
    )

    gh_mgr = GitHubRepoManager(owner="surzua", token=settings.github_pat or "ghp_mock")
    hf_dep = HFSpacesDeployer(token=settings.hf_token or "hf_mock", username="Sebanakin")
    vc_dep = VercelDeployer(token=settings.vercel_token or "vc_mock")
    fake_smoke = QualityGateResult(
        gate_name="gate_4_ui_smoke_test",
        passed=True,
        details="Streamlit smoke test passed (unit mock).",
    )
    with (
        patch("dnr_ds_forge.sandbox.quality_gates._smoke_test_streamlit", return_value=fake_smoke),
        patch.object(GitHubRepoManager, "push_workspace", return_value="abc123"),
    ):
        card, _ = SoftwareCraftAndPublisherAgent(ctx).run(
            problem_spec=spec,
            data_manifest=manifest,
            eda_report=eda,
            modeling_result=modeling,
            validation_card=validation,
            workspace_dir=ws,
            dry_run=False,
            install_deps=False,
            code_runner=runner,
            github_manager=gh_mgr,
            hf_deployer=hf_dep,
            vercel_deployer=vc_dep,
            run_ux_review=False,
            run_ci_guardian=False,
        )

    assert card.target_platform == "vercel"
    assert card.preview_app_url == "https://cortes-402-fallback.vercel.app"
    assert all(g.passed for g in card.quality_gates)
    assert (ws / "app" / "index.html").is_file()
    assert (ws / "app" / "data" / "bundle.json").is_file()

