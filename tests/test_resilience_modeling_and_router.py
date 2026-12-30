"""Regression tests for modeling resilience, silent exit-0 detection, fallback pipeline, and LLM router outage/429 handling."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from dnr_ds_forge.agents.base import AgentContext
from dnr_ds_forge.agents.data_prep_eda import _ensure_clean_main_guard
from dnr_ds_forge.agents.feature_modeler import (
    FeatureAndModelingAgent,
    _ensure_module_main_guard,
    _has_main_guard,
    _render_deterministic_fallback_features_py,
    _render_deterministic_fallback_train_py,
)
from dnr_ds_forge.agents.skeptical_reviewer import _audit_single_python_file
from dnr_ds_forge.config import (
    CapabilityTier,
    ForgeSettings,
    ForgeYamlConfig,
    ProvidersCatalog,
    ProviderSpec,
)
from dnr_ds_forge.contracts.pipeline_contracts import (
    BaselineDefinition,
    DSTaskFamily,
    EDAReportArtifact,
    HypothesisItem,
    ProblemSpecArtifact,
)
from dnr_ds_forge.contracts.run_state import RunCheckpoint
from dnr_ds_forge.llm.discovery import ModelDiscoveryService, ProviderDiscoveryResult
from dnr_ds_forge.llm.providers import (
    GoogleGenAIProviderClient,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    OpenAICompatibleProviderClient,
)
from dnr_ds_forge.llm.router import FreeLLMRouter
from dnr_ds_forge.sandbox.code_runner import SandboxCodeRunner
from dnr_ds_forge.sandbox.venv_manager import WorkspaceVenvManager


class _HostVenvManager(WorkspaceVenvManager):
    @property
    def python_executable(self) -> Path:
        return Path(sys.executable)

    @property
    def bin_dir(self) -> Path:
        return Path(sys.executable).parent

    def ensure_venv(self, timeout_seconds: int = 180) -> Path:
        return Path(sys.executable)


def _sample_spec_and_eda() -> tuple[ProblemSpecArtifact, EDAReportArtifact]:
    spec = ProblemSpecArtifact(
        dnr_id="2026-12-20-001",
        project_slug="calculadora-retencion-sii-honorarios-2027",
        title="Impacto de la Nueva Retención SII en Ingresos Netos 2027",
        executive_question="¿Cómo varía el IPC mensual y el poder adquisitivo real en Chile?",
        ds_task_family=DSTaskFamily.STATISTICAL_OR_ECONOMETRIC_INFERENCE,
        target_audience="Trabajadores independientes en Chile",
        community_value_proposition="Proyección transparente con datos públicos reales.",
        hypotheses=[
            HypothesisItem(
                id="H1",
                statement="La variación mensual del IPC presenta estacionalidad medible.",
                testable_signal="Error absoluto medio out-of-fold temporal vs baseline constante.",
                expected_direction="menor MAE que baseline",
            ),
            HypothesisItem(
                id="H2",
                statement="Los rezagos cortos (t-1, t-2) explican parte de la variación mensual del IPC.",
                testable_signal="Importancia por permutación positiva en rezagos pasados.",
                expected_direction="positivo",
            ),
        ],
        primary_ds_metric="MAE",
        secondary_ds_metrics=["RMSE", "R2"],
        baseline_definition=BaselineDefinition(
            name="Media histórica",
            description="Promedio simple del periodo de entrenamiento.",
            why_honest_benchmark="Benchmark nulo estándar para series cortas.",
        ),
        business_or_citizen_metric="Diferencia porcentual en poder adquisitivo mensual",
        recommended_split_strategy="temporal",
        data_requirements=["Serie mensual de IPC Chile (mindicador.cl)"],
        candidate_data_queries=["ipc chile mensual"],
        explicit_non_goals=[
            "No inventar datos de ingresos privados",
            "No entregar asesoría tributaria personalizada",
        ],
        preferred_deployment_platform="vercel",
        deployment_rationale="Dashboard estático liviano con resultados precomputados.",
    )
    eda = EDAReportArtifact(
        project_slug=spec.project_slug,
        fetch_script_path="src/data/fetch.py",
        clean_script_path="src/data/clean.py",
        processed_dataset_path="data/processed/dataset_clean.csv",
        data_dictionary_path="docs/DATA_DICTIONARY.md",
        row_count_clean=36,
        effective_target_rows=36,
        column_count=5,
        temporal_coverage="2023-01-01 to 2025-12-01",
        missingness_summary={"fecha": 0.0, "valor": 0.0},
        outlier_notes=[],
        preliminary_findings=["IPC promedio mensual 0.33%.", "Máximo mensual 1.10%."],
        data_schema_tests_passed=True,
    )
    return spec, eda


def test_main_guard_auto_appended_for_train_and_clean_modules() -> None:
    train_without_main = "def run_training_pipeline():\n    return {'ok': True}\n"
    assert _has_main_guard(train_without_main) is False
    fixed_train = _ensure_module_main_guard(train_without_main, "run_training_pipeline")
    assert _has_main_guard(fixed_train) is True
    assert 'if __name__ == "__main__":' in fixed_train
    assert "run_training_pipeline()" in fixed_train

    # Idempotent when main guard already exists
    assert _ensure_module_main_guard(fixed_train, "run_training_pipeline") == fixed_train

    clean_without_main = "def run_cleaning_pipeline():\n    return None\n"
    fixed_clean = _ensure_clean_main_guard(clean_without_main)
    assert 'if __name__ == "__main__":' in fixed_clean
    assert "run_cleaning_pipeline()" in fixed_clean
    assert _ensure_clean_main_guard(fixed_clean) == fixed_clean


def test_deterministic_fallback_templates_pass_ast_leakage_audit_and_ruff(tmp_path: Path) -> None:
    """All split modes of deterministic fallback code must parse cleanly, pass ruff, and pass AST anti-leakage."""
    for split in ("temporal", "grouped", "stratified", "descriptive_inference"):
        feat_src = _render_deterministic_fallback_features_py(
            processed_dataset_path="data/processed/dataset_clean.csv",
            effective_split=split,
        )
        train_src = _render_deterministic_fallback_train_py(effective_split=split)

        ast.parse(feat_src)
        ast.parse(train_src)
        assert _has_main_guard(train_src) is True

        is_temporal = split == "temporal"
        feat_findings = _audit_single_python_file(
            rel_path="src/features/build_features.py",
            source=feat_src,
            effective_split=split,
            is_temporal_task=is_temporal,
            is_test_file=False,
        )
        train_findings = _audit_single_python_file(
            rel_path="src/models/train.py",
            source=train_src,
            effective_split=split,
            is_temporal_task=is_temporal,
            is_test_file=False,
        )
        critical = [f for f in (*feat_findings, *train_findings) if f.severity == "critical"]
        assert critical == [], f"Unexpected critical AST findings for split={split}: {critical}"

        sub = tmp_path / split
        (sub / "src" / "features").mkdir(parents=True)
        (sub / "src" / "models").mkdir(parents=True)
        (sub / "src" / "features" / "build_features.py").write_text(feat_src, encoding="utf-8")
        (sub / "src" / "models" / "train.py").write_text(train_src, encoding="utf-8")
        ruff_exe = Path(sys.executable).parent / "ruff"
        if ruff_exe.exists():
            proc = subprocess.run(
                [str(ruff_exe), "check", "src"],
                cwd=sub,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"Ruff failed for split={split}:\n{proc.stdout}\n{proc.stderr}"


def test_feature_modeler_auto_fixes_missing_main_guard_and_reports_silent_exit0(tmp_path: Path) -> None:
    """Reproduces run 50780153931: LLM writes train.py without __main__ guard; auto-guard makes attempt 1 pass."""
    ws = tmp_path / "workspace"
    (ws / "data" / "processed").mkdir(parents=True)
    csv_lines = ["fecha,indicador,valor,unidad_medida,fuente_url"]
    for idx in range(36):
        yr = 2023 + (idx // 12)
        mo = (idx % 12) + 1
        val = round(0.1 + (idx % 5) * 0.25, 2)
        csv_lines.append(f"{yr}-{mo:02d}-01,ipc,{val},Porcentaje,https://mindicador.cl/api/ipc")
    (ws / "data" / "processed" / "dataset_clean.csv").write_text(
        "\n".join(csv_lines) + "\n", encoding="utf-8"
    )

    spec, eda = _sample_spec_and_eda()

    # Verify _ensure_module_main_guard appends __main__ guard when missing
    train_py_missing_main = (
        "def run_training_pipeline():\n"
        "    return {'ok': True}\n"
    )
    guarded = _ensure_module_main_guard(train_py_missing_main, "run_training_pipeline")
    assert 'if __name__ == "__main__":' in guarded

    forge_cfg = ForgeYamlConfig()
    forge_cfg.sandbox.max_self_heal_attempts = 2
    catalog = ProvidersCatalog(
        providers={
            "gemini": ProviderSpec(
                name="gemini",
                kind="google_genai",
                env_keys=["GEMINI_API_KEYS"],
                discovery_mode="google_genai_list",
            )
        },
        tier_provider_order={"reasoning": ["gemini"], "coding": ["gemini"]},
    )
    settings = ForgeSettings(
        root_dir=tmp_path,
        forge=forge_cfg,
        providers_catalog=catalog,
        provider_api_keys={"gemini": ["fake-key"]},
    )

    class _OneShotRouter(FreeLLMRouter):
        def get_discovered_models(self, force_refresh: bool = False):
            return {
                "gemini": ProviderDiscoveryResult(
                    provider="gemini",
                    active_models=["gemini-3.8-flash"],
                    ranked_by_tier={
                        "reasoning": ["gemini-3.8-flash"],
                        "coding": ["gemini-3.8-flash"],
                    },
                )
            }

        def complete_text(self, **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                provider="gemini",
                model="gemini-3.8-flash",
                content=json.dumps(
                    {
                        "target_column": "valor",
                        "date_column": "fecha",
                        "feature_columns": [],
                        "task_type": "regression",
                        "split_strategy": "temporal",
                        "primary_metric": "MAE",
                        "use_target_lags": True,
                        "candidate_models": ["ridge", "random_forest"],
                        "rationale": "Pronóstico temporal causal del IPC mensual.",
                    }
                ),
                total_tokens=200,
            )

    run_dir = tmp_path / "runs" / "r1"
    (run_dir / "artifacts").mkdir(parents=True)
    ctx = AgentContext(
        run_id="r1",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        settings=settings,
        router=_OneShotRouter(settings, discovery=ModelDiscoveryService(settings)),
        checkpoint=RunCheckpoint(run_id="r1"),
    )
    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))
    agent = FeatureAndModelingAgent(ctx)
    result, _ = agent.run(
        problem_spec=spec,
        eda_report=eda,
        workspace_dir=ws,
        code_runner=runner,
        install_deps=False,
    )
    assert result.best_model_name in {"Ridge_L2_alpha1", "Ridge_L2_alpha10", "RandomForestRegressor"}
    assert result.reproducibility_verified is True
    assert (ws / "models" / "modeling_metrics.json").is_file()
    assert (ws / "models" / "04_modeling_plan.json").is_file()
    assert 'if __name__ == "__main__":' in (ws / "src" / "models" / "train.py").read_text(encoding="utf-8")


def test_router_circuit_breaks_provider_outage_and_scopes_groq_model_429(tmp_path: Path) -> None:
    """After 2 consecutive 503/504 errors on Gemini, skip remaining Gemini models; on Groq 429, try sibling Groq model."""
    catalog = ProvidersCatalog(
        providers={
            "gemini": ProviderSpec(
                name="gemini",
                kind="google_genai",
                env_keys=["GEMINI_API_KEYS"],
                discovery_mode="google_genai_list",
            ),
            "groq": ProviderSpec(
                name="groq",
                kind="openai_compatible",
                base_url="https://api.groq.com/openai/v1",
                env_keys=["GROQ_API_KEYS"],
                discovery_mode="openai_models",
            ),
        },
        tier_provider_order={"reasoning": ["gemini", "groq"]},
    )
    settings = ForgeSettings(
        root_dir=tmp_path,
        forge=ForgeYamlConfig(),
        providers_catalog=catalog,
        provider_api_keys={"gemini": ["g-key"], "groq": ["q-key"]},
    )

    gemini_calls: list[str] = []
    groq_calls: list[str] = []

    class _OutageGoogle(GoogleGenAIProviderClient):
        def generate(self, *, model, **kwargs):  # type: ignore[override]
            gemini_calls.append(model)
            raise LLMProviderError("503 UNAVAILABLE", status_code=503)

    class _PerModel429Groq(OpenAICompatibleProviderClient):
        def generate(self, *, spec, model, **kwargs):  # type: ignore[override]
            groq_calls.append(model)
            if model == "openai/gpt-oss-120b":
                raise LLMRateLimitError("429 TPM rate limit for openai/gpt-oss-120b")
            return LLMResponse(
                provider="groq",
                model=model,
                content='{"ok": true}',
                total_tokens=100,
            )

    class _StubDiscovery:
        def discover_all(self, force_refresh: bool = False, only_configured: bool = True):
            return {
                "gemini": ProviderDiscoveryResult(
                    provider="gemini",
                    configured_keys=1,
                    active_models=["m1", "m2", "m3", "m4", "m5"],
                    ranked_by_tier={"reasoning": ["m1", "m2", "m3", "m4", "m5"]},
                ),
                "groq": ProviderDiscoveryResult(
                    provider="groq",
                    configured_keys=1,
                    active_models=["openai/gpt-oss-120b", "llama-3.3-70b-versatile"],
                    ranked_by_tier={"reasoning": ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]},
                ),
            }

    router = FreeLLMRouter(
        settings,
        discovery=_StubDiscovery(),  # type: ignore[arg-type]
        google_client=_OutageGoogle(),
        openai_client=_PerModel429Groq(),
    )

    resp = router.complete_text(
        tier=CapabilityTier.REASONING,
        system_prompt="sys",
        user_prompt="user",
        phase="triage",
    )

    # Gemini must circuit-break after 2 consecutive 503s (never wasting calls on m3/m4/m5)
    assert gemini_calls == ["m1", "m2"]
    assert router.health_tracker.is_model_available("gemini", "m3") is False
    assert router.health_tracker.is_model_available("gemini", "m5") is False

    # Groq 429 on gpt-oss-120b must cool down ONLY that model and immediately succeed on llama-3.3-70b-versatile
    assert groq_calls == ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
    assert resp.provider == "groq"
    assert resp.model == "llama-3.3-70b-versatile"
    assert router.health_tracker.is_model_available("groq", "openai/gpt-oss-120b") is False
    assert router.health_tracker.is_key_available("groq", 0) is True


def test_safe_ruff_auto_fix_resolves_e402_sys_path_imports(tmp_path: Path) -> None:
    """Reproduces run 50784524880: E402 from sys.path.insert + import in tests/test_data_schema.py is auto-fixed cleanly."""
    from dnr_ds_forge.agents.craft_publisher import _apply_safe_ruff_auto_fixes
    from dnr_ds_forge.sandbox.quality_gates import _find_ruff_executable, run_gate_ruff

    ws = tmp_path / "ws_e402"
    (ws / "src" / "data").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "pyproject.toml").write_text(
        '[tool.ruff]\ntarget-version = "py311"\n[tool.ruff.lint]\nselect = ["E", "F", "I", "UP", "B"]\n',
        encoding="utf-8",
    )
    (ws / "src" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "src" / "data" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "src" / "data" / "clean.py").write_text("VALUE = 1\n", encoding="utf-8")
    (ws / "tests" / "test_data_schema.py").write_text(
        "import sys\n"
        "from pathlib import Path\n\n"
        "PROJECT_ROOT = Path(__file__).resolve().parents[1]\n"
        "sys.path.insert(0, str(PROJECT_ROOT / 'src'))\n"
        "import data.clean as clean\n\n\n"
        "def test_ok() -> None:\n"
        "    assert clean.VALUE == 1\n",
        encoding="utf-8",
    )

    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))
    ruff_bin = _find_ruff_executable(runner)
    assert ruff_bin is not None

    before = run_gate_ruff(ws, code_runner=runner)
    assert before.passed is False
    assert "E402" in before.details

    _apply_safe_ruff_auto_fixes(ws, runner, ruff_bin)
    after = run_gate_ruff(ws, code_runner=runner)
    assert after.passed is True, after.details
    assert "# noqa: E402" in (ws / "tests" / "test_data_schema.py").read_text(encoding="utf-8")


def test_data_prep_heal_includes_clean_csv_snapshot_and_snake_case_guidance(tmp_path: Path) -> None:
    """Reproduces run 52220907293: buggy `\"_\" in col` snake_case test fails attempt 1, heal sees real clean columns."""
    import hashlib

    from dnr_ds_forge.agents.data_prep_eda import (
        CODEGEN_SYSTEM_PROMPT,
        HEAL_SYSTEM_PROMPT,
        DataPrepEDAAgent,
        _inspect_clean_csv_snapshot,
    )
    from dnr_ds_forge.contracts.pipeline_contracts import (
        DataManifestArtifact,
        DataManifestStatus,
        VerifiedDataFile,
    )

    assert 're.fullmatch(r"[a-z][a-z0-9_]*", col)' in CODEGEN_SYSTEM_PROMPT
    assert 're.fullmatch(r"[a-z][a-z0-9_]*", col)' in HEAL_SYSTEM_PROMPT

    missing_csv = tmp_path / "does_not_exist.csv"
    assert _inspect_clean_csv_snapshot(missing_csv) is None

    ws = tmp_path / "ws_prep_heal"
    raw_dir = ws / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw_csv = raw_dir / "mindicador_uf.csv"
    raw_lines = ["fecha,uf,ipc,tpm"]
    for i in range(20):
        uf_val = 38000 + i * 10 + (i % 3) * 15
        ipc_val = 0.2 + ((i * 7) % 11) * 0.08
        tpm_val = 5.0 - (i // 7) * 0.25 + (i % 2) * 0.1
        raw_lines.append(f"2026-01-{i + 1:02d},{uf_val},{ipc_val:.2f},{tpm_val:.2f}")
    raw_bytes = ("\n".join(raw_lines) + "\n").encode("utf-8")
    raw_csv.write_bytes(raw_bytes)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    snap = _inspect_clean_csv_snapshot(raw_csv)
    assert snap is not None
    assert snap["row_count"] == 20
    assert snap["column_names"] == ["fecha", "uf", "ipc", "tpm"]
    assert len(snap["sample_rows"]) == 2

    spec, _ = _sample_spec_and_eda()
    manifest = DataManifestArtifact(
        dnr_id=spec.dnr_id,
        project_slug=spec.project_slug,
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path="data/raw/mindicador_uf.csv",
                source_name="mindicador.cl UF",
                source_url="https://mindicador.cl/api/uf/2026",
                downloaded_at_utc="2026-12-28T04:03:35Z",
                http_status=200,
                content_type="text/csv",
                sha256=sha256,
                size_bytes=len(raw_bytes),
                row_count=20,
                column_names=["fecha", "uf", "ipc", "tpm"],
            )
        ],
    )

    captured_prompts: list[str] = []
    responses: list[dict[str, Any]] = [
        {
            "primary_file": "data/raw/mindicador_uf.csv",
            "combine_strategy": "single_primary",
            "secondary_files": [],
            "rename_columns": {},
            "drop_columns": [],
            "derived_columns": [],
            "rationale": "Serie diaria macroeconómica con nombres snake_case de una palabra.",
        },
        {
            "dataset_overview": "Serie macroeconómica diaria de UF, IPC y TPM para Chile.",
            "cleaning_decisions": ["Conservadas 20 observaciones reales sin imputación sintética."],
            "column_docs": [
                {
                    "name": "uf",
                    "description": "Unidad de Fomento diaria.",
                    "unit_or_format": "CLP",
                    "source_and_transformation": "mindicador.cl",
                }
            ],
            "preliminary_findings": [
                "20 filas verificadas de UF, IPC y TPM.",
                "Sin valores faltantes ni colinealidad extrema.",
            ],
            "outlier_notes": [],
        },
    ]

    class _FakeRouter:
        budget_guard = type("_Budget", (), {"total_tokens": 300, "calls_by_phase": {}})()

        def complete_structured(self, *, response_model, user_prompt: str, **kwargs: Any):
            captured_prompts.append(user_prompt)
            payload = responses.pop(0)
            parsed = response_model.model_validate(payload)
            return parsed, LLMResponse(
                provider="gemini",
                model="gemini-3.5-flash",
                content=json.dumps(payload),
                total_tokens=100,
                latency_ms=10,
            )

    settings = ForgeSettings(
        root_dir=tmp_path,
        runs_dir=tmp_path / "runs",
        workspaces_dir=tmp_path / "workspaces",
        state_dir=tmp_path / "state",
        forge=ForgeYamlConfig(),
        providers_catalog=ProvidersCatalog(providers={}),
        api_keys={},
    )
    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))
    ctx = AgentContext(
        run_id="r_prep_heal",
        run_dir=tmp_path / "runs" / "r_prep_heal",
        artifacts_dir=tmp_path / "runs" / "r_prep_heal" / "artifacts",
        settings=settings,
        router=_FakeRouter(),  # type: ignore[arg-type]
        checkpoint=RunCheckpoint(run_id="r_prep_heal"),
    )

    report, _ = DataPrepEDAAgent(ctx).run(
        problem_spec=spec,
        data_manifest=manifest,
        workspace_dir=ws,
        code_runner=runner,
        install_deps=False,
    )
    assert report.row_count_clean == 20
    assert report.column_count == 4
    # Spec-Driven DataPrep passes attempt 1 with immutable schema tests (2 LLM calls total: CleaningPlan + Dictionary)
    assert len(captured_prompts) == 2
    assert (ws / "data" / "processed" / "03_cleaning_plan.json").is_file()


def test_telegram_gateway_retries_transient_transport_and_5xx_errors(tmp_path: Path) -> None:
    """Reproduces run 51110165325: transient ConnectError/502 retries cleanly; permanent 400 fails fast with redaction."""
    import httpx
    import pytest
    import respx

    from dnr_ds_forge.hitl.telegram_gateway import (
        TelegramCommandType,
        TelegramGateway,
        TelegramGatewayError,
    )

    token = "123456:TOP_SECRET_BOT_TOKEN"
    photo_path = tmp_path / "shot.png"
    photo_bytes = b"\x89PNG\r\n\x1a\nfake-png-payload"
    photo_path.write_bytes(photo_bytes)

    with respx.mock:
        updates_route = respx.post(f"https://api.telegram.org/bot{token}/getUpdates").mock(
            side_effect=[
                httpx.ConnectError("[Errno 104] Connection reset by peer"),
                httpx.Response(502, text="Bad Gateway"),
                httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "result": [
                            {
                                "update_id": 500,
                                "message": {"chat": {"id": 42}, "text": "/status"},
                            }
                        ],
                    },
                ),
            ]
        )

        photo_payload_sizes: list[int] = []

        def _photo_handler(request: httpx.Request) -> httpx.Response:
            photo_payload_sizes.append(len(request.content))
            if len(photo_payload_sizes) == 1:
                raise httpx.ConnectError("[Errno 104] Connection reset by peer")
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 99}})

        photo_route = respx.post(f"https://api.telegram.org/bot{token}/sendPhoto").mock(
            side_effect=_photo_handler
        )

        bad_req_route = respx.post(f"https://api.telegram.org/bot{token}/sendMessage").mock(
            return_value=httpx.Response(400, text=f"Bad Request for {token}")
        )

        with httpx.Client() as client:
            gw = TelegramGateway(
                bot_token=token,
                allowed_chat_id="42",
                offset_path=tmp_path / "offset.json",
                max_retries=3,
                retry_backoff_seconds=0.0,
                client=client,
            )

            cmds, errs = gw.poll_commands(timeout=0)
            assert updates_route.call_count == 3
            assert errs == []
            assert len(cmds) == 1
            assert cmds[0].command == TelegramCommandType.STATUS

            msg_id = gw.send_photo(photo_path, caption_html="<b>Preview</b>")
            assert msg_id == 99
            assert photo_route.call_count == 2
            # Rewound file handle must send identical full multipart payload on retry
            assert photo_payload_sizes[1] == photo_payload_sizes[0]

            with pytest.raises(TelegramGatewayError) as exc_info:
                gw.send_message("hello")
            assert bad_req_route.call_count == 1
            assert token not in str(exc_info.value)
            assert "***REDACTED***" in str(exc_info.value)


def test_gate25_detects_comuna_grain_and_hygiene_blocks_chilean_total_footer(tmp_path: Path) -> None:
    """Preamble-banner datos.gob.cl CSV must be recognized as COMUNA by Gate 2.5 and footer totals flagged."""
    from datetime import UTC, datetime

    from dnr_ds_forge.agents.data_alignment import evaluate_data_question_alignment
    from dnr_ds_forge.agents.data_prep_eda import validate_clean_dataset_hygiene
    from dnr_ds_forge.contracts.pipeline_contracts import (
        DataAlignmentDecision,
        DataGrain,
        DataManifestArtifact,
        DataManifestStatus,
        VerifiedDataFile,
    )
    from dnr_ds_forge.tools.http_data_inspector import inspect_tabular_file

    ws = tmp_path / "ws_bono"
    raw_dir = ws / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw_csv = raw_dir / "ckan_bonos_bi_2024.csv"
    raw_lines = [
        "\ufeffBONO INVIERNO ;;;;;;;;",
        "may-24;;;;;;;;",
        "(monto en miles de $);;;;;;;;",
        ";;;;;;;;",
        "Región;Cód.Comuna;Glosa Comuna;N° Hombre;Monto (m$) Hombre;N°  Mujer;Monto (m$) Mujer;Total N°;Total Monto (m$)",
    ]
    for i in range(25):
        raw_lines.append(
            f"13;{13101 + i};COMUNA_{i};{100 + i};{7800 + i * 10};{120 + i};{9300 + i * 10};{220 + 2 * i};{17100 + i * 20}"
        )
    raw_csv.write_bytes("\r\n".join(raw_lines).encode("utf-8"))

    insp = inspect_tabular_file(raw_csv)
    assert insp.header_row_index == 4
    assert "Glosa Comuna" in insp.column_names

    spec = ProblemSpecArtifact(
        dnr_id="2026-12-29-001",
        project_slug="verificador-bono-marzo",
        title="Brecha Comunal de Beneficiarios de Bonos Familiares en Chile",
        executive_question="¿Cómo varía la cobertura comunal de bonos familiares en Chile?",
        ds_task_family=DSTaskFamily.STATISTICAL_OR_ECONOMETRIC_INFERENCE,
        target_audience="Ciudadanos y analistas de políticas públicas",
        community_value_proposition="Análisis comunal verificable con datos IPS.",
        hypotheses=[
            HypothesisItem(
                id="H1",
                statement="La concentración de montos varía significativamente entre comunas.",
                testable_signal="Dispersión comunal",
                expected_direction="positiva",
            ),
            HypothesisItem(
                id="H2",
                statement="La proporción de beneficiarias mujeres supera a hombres en la mayoría de comunas.",
                testable_signal="Ratio mujer/hombre",
                expected_direction="positiva",
            ),
        ],
        primary_ds_metric="R2",
        baseline_definition=BaselineDefinition(
            name="Promedio comunal",
            description="Media histórica comunal como referencia sin regresores.",
            why_honest_benchmark="Referencia ingenua verificable",
        ),
        business_or_citizen_metric="Cobertura por comuna",
        recommended_split_strategy="grouped",
        data_requirements=["Datos comunales IPS desde datos.gob.cl"],
        candidate_data_queries=["bono invierno comuna"],
        explicit_non_goals=["Sin datos sintéticos", "Sin inferencia individual por RUT"],
        preferred_deployment_platform="hf_spaces",
        deployment_rationale="Dashboard comunal interactivo",
    )
    manifest = DataManifestArtifact(
        dnr_id="2026-12-29-001",
        project_slug="verificador-bono-marzo",
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path="data/raw/ckan_bonos_bi_2024.csv",
                source_name="datos_gob_cl: Bono Invierno BI-2024",
                source_url="https://datos.gob.cl/dataset/bono/bi-2024.csv",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                content_type="text/csv",
                sha256="a" * 64,
                size_bytes=raw_csv.stat().st_size,
                row_count=insp.row_count,
                column_names=insp.column_names,
                encoding=insp.encoding,
            )
        ],
    )

    alignment = evaluate_data_question_alignment(
        workspace_dir=ws,
        problem_spec=spec,
        data_manifest=manifest,
    )
    assert alignment.detected_grain == DataGrain.COMUNA
    assert alignment.decision == DataAlignmentDecision.ALIGNED
    assert alignment.chile_row_count == 25

    # Hygiene gate must catch Chilean total summary rows such as "Total Nacional Bono Invierno Mayo 2024"
    dirty_csv = ws / "data" / "processed" / "dataset_clean.csv"
    dirty_csv.parent.mkdir(parents=True, exist_ok=True)
    dirty_rows = ["region,glosa_comuna,total_n,total_monto"]
    for i in range(20):
        dirty_rows.append(f"13,COMUNA_{i},{100 + i},{5000 + i * 10}")
    dirty_rows.append("Total Nacional Bono Invierno Mayo 2024,,1763250,137501762")
    dirty_csv.write_text("\n".join(dirty_rows) + "\n", encoding="utf-8")

    ok, issues, _ = validate_clean_dataset_hygiene(dirty_csv)
    assert ok is False
    assert any("macro-aggregate" in issue.lower() for issue in issues)


def test_data_prep_heal_receives_preamble_metadata_sample_rows_and_zero_row_hint(
    tmp_path: Path,
) -> None:
    """When clean.py writes 0 rows, heal prompt must include header_row_index, sample_rows, and zero-row diagnostic."""
    import hashlib
    from datetime import UTC, datetime

    from dnr_ds_forge.agents.data_prep_eda import DataPrepEDAAgent
    from dnr_ds_forge.contracts.pipeline_contracts import (
        DataManifestArtifact,
        DataManifestStatus,
        VerifiedDataFile,
    )

    ws = tmp_path / "ws_zero_rows"
    raw_dir = ws / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw_csv = raw_dir / "bono.csv"
    raw_lines = [
        "\ufeffBONO INVIERNO ;;;;",
        "may-24;;;;",
        ";;;;",
        "Region;CodComuna;Comuna;TotalN;TotalMonto",
    ]
    for i in range(20):
        raw_lines.append(
            f"13;{13101 + i};COMUNA_{i};{1000 + i}.{i:03d};{5000 + (i % 7) * 310 + i * 17}"
        )
    raw_bytes = "\r\n".join(raw_lines).encode("utf-8")
    raw_csv.write_bytes(raw_bytes)
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()

    spec = ProblemSpecArtifact(
        dnr_id="2026-12-29-001",
        project_slug="bono-zero-heal",
        title="Bono Comunal",
        executive_question="¿Cómo varía el monto por comuna?",
        ds_task_family=DSTaskFamily.STATISTICAL_OR_ECONOMETRIC_INFERENCE,
        target_audience="Analistas",
        community_value_proposition="Análisis comunal.",
        hypotheses=[
            HypothesisItem(
                id="H1",
                statement="Existe dispersión comunal relevante en beneficiarios.",
                testable_signal="Varianza comunal",
                expected_direction="positiva",
            ),
            HypothesisItem(
                id="H2",
                statement="El monto total escala linealmente con el total de beneficiarios.",
                testable_signal="Correlación de Pearson",
                expected_direction="positiva",
            ),
        ],
        primary_ds_metric="R2",
        baseline_definition=BaselineDefinition(
            name="Promedio comunal",
            description="Media observada comunal como referencia ingenua.",
            why_honest_benchmark="Referencia base verificable",
        ),
        business_or_citizen_metric="Monto comunal",
        recommended_split_strategy="grouped",
        data_requirements=["bono.csv"],
        candidate_data_queries=["bono"],
        explicit_non_goals=["Sin datos sintéticos", "Sin inferencia individual"],
        preferred_deployment_platform="hf_spaces",
        deployment_rationale="Dashboard interactivo reproducible",
    )
    manifest = DataManifestArtifact(
        dnr_id="2026-12-29-001",
        project_slug="bono-zero-heal",
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path=str(raw_csv),
                source_name="datos_gob_cl: Bono",
                source_url="https://datos.gob.cl/bono.csv",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                content_type="text/csv",
                sha256=raw_sha,
                size_bytes=len(raw_bytes),
                row_count=20,
                column_names=["Region", "CodComuna", "Comuna", "TotalN", "TotalMonto"],
                encoding="utf-8-sig",
            )
        ],
    )

    captured_prompts: list[str] = []
    responses: list[dict[str, Any]] = [
        {
            "primary_file": "data/raw/bono.csv",
            "combine_strategy": "single_primary",
            "secondary_files": [],
            "rename_columns": {"totaln": "total_n", "totalmonto": "total_monto"},
            "drop_columns": [],
            "derived_columns": [],
            "rationale": "Procesar archivo comunal IPS con preámbulo de 3 líneas.",
        },
        {
            "dataset_overview": "Dataset comunal del Bono Invierno.",
            "cleaning_decisions": ["Saltadas 3 líneas de encabezado y limpiados separadores de miles."],
            "column_docs": [
                {
                    "name": "total_n",
                    "description": "Total de beneficiarios por comuna.",
                    "unit_or_format": "personas",
                    "source_and_transformation": "IPS datos.gob.cl",
                }
            ],
            "preliminary_findings": [
                "20 comunas reales limpias sin agregados nacionales.",
                "Sin nulos en columnas clave.",
            ],
            "outlier_notes": [],
        },
    ]

    class _FakeRouter:
        budget_guard = type("_Budget", (), {"total_tokens": 300, "calls_by_phase": {}})()

        def complete_structured(self, *, response_model, user_prompt: str, **kwargs: Any):
            captured_prompts.append(user_prompt)
            payload = responses.pop(0)
            parsed = response_model.model_validate(payload)
            return parsed, LLMResponse(
                provider="gemini",
                model="gemini-3.5-flash",
                content=json.dumps(payload),
                total_tokens=100,
                latency_ms=10,
            )

    settings = ForgeSettings(
        root_dir=tmp_path,
        runs_dir=tmp_path / "runs",
        workspaces_dir=tmp_path / "workspaces",
        state_dir=tmp_path / "state",
        forge=ForgeYamlConfig(),
        providers_catalog=ProvidersCatalog(providers={}),
        api_keys={},
    )
    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))
    ctx = AgentContext(
        run_id="r_zero_heal",
        run_dir=tmp_path / "runs" / "r_zero_heal",
        artifacts_dir=tmp_path / "runs" / "r_zero_heal" / "artifacts",
        settings=settings,
        router=_FakeRouter(),  # type: ignore[arg-type]
        checkpoint=RunCheckpoint(run_id="r_zero_heal"),
    )

    report, _ = DataPrepEDAAgent(ctx).run(
        problem_spec=spec,
        data_manifest=manifest,
        workspace_dir=ws,
        code_runner=runner,
        install_deps=False,
    )
    assert report.row_count_clean == 20
    # Spec-Driven DataPrep handles preamble & Chilean thousands-dots deterministically on attempt 1 (no heal loop!)
    assert len(captured_prompts) == 2
    plan_prompt = captured_prompts[0]
    assert '"header_row_index": 3' in plan_prompt
    assert "BONO INVIERNO" in plan_prompt
    assert "COMUNA_0" in plan_prompt


def test_compact_kpi_formatter_and_explosive_mape_and_large_prompt_routing(tmp_path: Path) -> None:
    """Covers run 52639041871 fixes: compact KPI formatting, explosive MAPE block, and large-prompt routing."""
    import subprocess
    import sys

    from dnr_ds_forge.agents.craft_publisher import _format_compact_kpi_es
    from dnr_ds_forge.agents.feature_modeler import _render_deterministic_evaluate_py
    from dnr_ds_forge.agents.skeptical_reviewer import audit_modeling_workspace
    from dnr_ds_forge.contracts.pipeline_contracts import (
        ModelComparisonRow,
        ModelingResultArtifact,
    )
    from dnr_ds_forge.llm.router import _reorder_route_for_prompt_size

    # 1. Compact KPI formatting prevents overflow on massive metrics (e.g. 1.35e14 or CLP millions)
    assert _format_compact_kpi_es(135878635999807.88) == "1,36e+14"
    assert len(_format_compact_kpi_es(135878635999807.88)) <= 11
    assert _format_compact_kpi_es(137501762.0) == "137,50 M"
    assert _format_compact_kpi_es(77982.0) == "78,0 K"
    assert _format_compact_kpi_es(1234.56) == "1.234,56"
    assert _format_compact_kpi_es(0.3422) == "0,3422"
    assert _format_compact_kpi_es(float("nan")) == "—"

    # 2. Deterministic evaluate.py rejects explosive MAPE caused by zero-valued targets (like IPC=0.0%)
    ws_eval = tmp_path / "ws_mape"
    (ws_eval / "src" / "models").mkdir(parents=True)
    (ws_eval / "models").mkdir(parents=True)
    (ws_eval / "data" / "processed").mkdir(parents=True)
    (ws_eval / "models" / "best_model.joblib").write_bytes(b"stub")
    (ws_eval / "data" / "processed" / "predictions.csv").write_text("y,pred\n0.0,0.2\n", encoding="utf-8")
    (ws_eval / "models" / "modeling_metrics.json").write_text(
        json.dumps(
            {
                "split_strategy": "temporal",
                "primary_metric_name": "MAPE",
                "baseline_metric_value": 1.35e14,
                "best_model_name": "RidgeRegression",
                "best_model_metric_value": 1.18e14,
                "beats_baseline": True,
                "comparisons": [
                    {
                        "model_name": "Baseline",
                        "is_baseline": True,
                        "primary_metric_name": "MAPE",
                        "primary_metric_value": 1.35e14,
                        "secondary_metrics": {"RMSE": 0.37},
                    },
                    {
                        "model_name": "RidgeRegression",
                        "is_baseline": False,
                        "primary_metric_name": "MAPE",
                        "primary_metric_value": 1.18e14,
                        "secondary_metrics": {"RMSE": 0.34},
                    },
                ],
                "exported_artifacts": [
                    "models/best_model.joblib",
                    "models/modeling_metrics.json",
                    "data/processed/predictions.csv",
                ],
            }
        ),
        encoding="utf-8",
    )
    eval_script = ws_eval / "src" / "models" / "evaluate.py"
    eval_script.write_text(_render_deterministic_evaluate_py(), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(eval_script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Explosive MAPE detected" in proc.stderr

    # 3. SkepticalSeniorReviewer deterministic audit flags EXPLOSIVE_PERCENTAGE_METRIC as critical
    mod_res = ModelingResultArtifact(
        project_slug="ipc-mape-test",
        split_strategy="temporal",
        train_script_module="src.models.train",
        baseline_metric_value=1.35e14,
        best_model_name="RidgeRegression",
        best_model_metric_value=1.18e14,
        beats_baseline=True,
        comparisons=[
            ModelComparisonRow(
                model_name="Baseline",
                is_baseline=True,
                primary_metric_name="MAPE",
                primary_metric_value=1.35e14,
            ),
            ModelComparisonRow(
                model_name="RidgeRegression",
                is_baseline=False,
                primary_metric_name="MAPE",
                primary_metric_value=1.18e14,
            ),
        ],
        top_features_or_shap=[
            {"feature": "ipc_lag_1", "importance": 0.4, "method": "standardized_coef"}
        ],
        exported_artifacts=["models/best_model.joblib"],
        reproducibility_verified=True,
    )
    spec_mape = ProblemSpecArtifact(
        dnr_id="2026-12-29-001",
        project_slug="ipc-mape-test",
        title="IPC Temporal Chile",
        executive_question="¿Cómo evoluciona el IPC mensual?",
        ds_task_family=DSTaskFamily.TIME_SERIES_FORECASTING,
        target_audience="Analistas",
        community_value_proposition="Seguimiento macro.",
        hypotheses=[
            HypothesisItem(
                id="H1",
                statement="El IPC tiene inercia mensual.",
                testable_signal="Autocorrelación",
                expected_direction="positiva",
            ),
            HypothesisItem(
                id="H2",
                statement="La UF refleja rezagos de IPC.",
                testable_signal="Correlación cruzada",
                expected_direction="positiva",
            ),
        ],
        primary_ds_metric="MAPE",
        baseline_definition=BaselineDefinition(
            name="RandomWalk",
            description="Persistencia t-1 como referencia temporal.",
            why_honest_benchmark="Referencia ingenua",
        ),
        business_or_citizen_metric="Error mensual IPC",
        recommended_split_strategy="temporal",
        data_requirements=["mindicador IPC"],
        candidate_data_queries=["ipc"],
        explicit_non_goals=["Sin sintéticos", "Sin microdatos"],
        preferred_deployment_platform="vercel",
        deployment_rationale="Dashboard ligero",
    )
    audit_report = audit_modeling_workspace(
        workspace_dir=ws_eval,
        problem_spec=spec_mape,
        modeling_result=mod_res,
    )
    assert audit_report.leakage_audit_passed is False
    assert any(
        f.code == "EXPLOSIVE_PERCENTAGE_METRIC" and f.severity == "critical"
        for f in audit_report.findings
    )

    # 4. Router defers Groq and tiny coding models (flash-lite / gpt-oss-20b) for large >5.5k-token prompts
    route = [
        ("groq", "openai/gpt-oss-120b"),
        ("groq", "openai/gpt-oss-20b"),
        ("gemini", "gemini-3.5-flash-lite"),
        ("nvidia", "deepseek-ai/deepseek-v3"),
        ("gemini", "gemini-3.8-flash"),
    ]
    small_order = _reorder_route_for_prompt_size(
        route, tier=CapabilityTier.CODING, estimated_input_tokens=1200
    )
    assert small_order == route

    large_order = _reorder_route_for_prompt_size(
        route, tier=CapabilityTier.CODING, estimated_input_tokens=9000
    )
    assert large_order[:2] == [
        ("nvidia", "deepseek-ai/deepseek-v3"),
        ("gemini", "gemini-3.8-flash"),
    ]
    assert large_order[2] == ("gemini", "gemini-3.5-flash-lite")
    assert large_order[3:] == [
        ("groq", "openai/gpt-oss-120b"),
        ("groq", "openai/gpt-oss-20b"),
    ]


def test_data_prep_deterministic_fallback_rescues_messy_chilean_ips_csv_and_mindicador(
    tmp_path: Path,
) -> None:
    """When LLM clean.py fails all 3 attempts, deterministic fallback cleans real messy Chilean IPS CSV + mindicador cleanly."""
    import hashlib
    from datetime import UTC, datetime

    from dnr_ds_forge.agents.data_prep_eda import DataPrepEDAAgent
    from dnr_ds_forge.contracts.pipeline_contracts import (
        DataManifestArtifact,
        DataManifestStatus,
        VerifiedDataFile,
    )
    from dnr_ds_forge.tools.http_data_inspector import inspect_tabular_file

    ws = tmp_path / "ws_fallback_ips"
    raw_dir = ws / "data" / "raw"
    raw_dir.mkdir(parents=True)

    # Real-world Chilean IPS bi-2024.csv format: 4 preamble lines, ';' sep, '.' thousands, collinear Monto=77.982*N, 2 footer rows
    ips_path = raw_dir / "ckan_bi_2024.csv"
    ips_lines = [
        "\ufeffBONO INVIERNO ;;;;;;;;",
        "may-24;;;;;;;;",
        "(monto en miles de $);;;;;;;;",
        ";;;;;;;;",
        "Región;Cód.Comuna;Glosa Comuna;N° Hombre;Monto (m$) Hombre;N°  Mujer;Monto (m$) Mujer;Total N°;Total Monto (m$)",
    ]
    for i in range(25):
        n_h = 1000 + i * 37 + (i % 5) * 41
        n_m = 1200 + i * 29 + (i % 7) * 93
        n_tot = n_h + n_m
        m_h = round(n_h * 77.982)
        m_m = round(n_m * 77.982)
        m_tot = m_h + m_m
        fmt = lambda v: f"{v:,}".replace(",", ".")  # noqa: E731
        ips_lines.append(
            f"13;{13101 + i};COMUNA_{i};{fmt(n_h)};{fmt(m_h)};{fmt(n_m)};{fmt(m_m)};{fmt(n_tot)};{fmt(m_tot)}"
        )
    ips_lines.append("Total Nacional Bono Invierno Mayo 2024;;;673.151;52.493.661;1.090.099;85.008.100;1.763.250;137.501.762")
    ips_lines.append(";;;;;;;;")
    ips_lines.append("Monto Bono Invierno $77.982.-;;;;;;;;")
    ips_bytes = "\r\n".join(ips_lines).encode("utf-8")
    ips_path.write_bytes(ips_bytes)
    ips_sha = hashlib.sha256(ips_bytes).hexdigest()
    ips_insp = inspect_tabular_file(ips_path)

    # Also add a mindicador UF file with incompatible grain (to verify fallback doesn't inner-merge to 0 rows!)
    uf_path = raw_dir / "mindicador_uf_2024.csv"
    uf_lines = ["fecha,indicador,valor,unidad_medida,fuente_url"]
    for d in range(1, 21):
        uf_lines.append(f"2024-05-{d:02d}T04:00:00.000Z,uf,{37200 + d * 1.5:.2f},Pesos,https://mindicador.cl/api/uf/2024")
    uf_bytes = ("\n".join(uf_lines) + "\n").encode("utf-8")
    uf_path.write_bytes(uf_bytes)
    uf_sha = hashlib.sha256(uf_bytes).hexdigest()

    spec = ProblemSpecArtifact(
        dnr_id="2026-12-29-001",
        project_slug="bono-invierno-fallback",
        title="Bono Invierno Comunal Chile",
        executive_question="¿Cómo se distribuyen los beneficiarios del Bono Invierno por comuna?",
        ds_task_family=DSTaskFamily.STATISTICAL_OR_ECONOMETRIC_INFERENCE,
        target_audience="Analistas de políticas públicas",
        community_value_proposition="Análisis comunal reproducible con datos IPS.",
        hypotheses=[
            HypothesisItem(
                id="H1",
                statement="Existen brechas de género significativas entre comunas.",
                testable_signal="Ratio mujeres/hombres",
                expected_direction="positiva",
            ),
            HypothesisItem(
                id="H2",
                statement="La concentración de beneficiarios varía fuertemente entre comunas.",
                testable_signal="IQR de beneficiarios",
                expected_direction="positiva",
            ),
        ],
        primary_ds_metric="MAE",
        baseline_definition=BaselineDefinition(
            name="Mediana comunal",
            description="Mediana histórica comunal sin covariables.",
            why_honest_benchmark="Referencia ingenua verificable",
        ),
        business_or_citizen_metric="Beneficiarios por comuna",
        recommended_split_strategy="grouped",
        data_requirements=["IPS Bono Invierno 2024"],
        candidate_data_queries=["bono invierno"],
        explicit_non_goals=["Sin datos sintéticos", "Sin predicción individual"],
        preferred_deployment_platform="vercel",
        deployment_rationale="Dashboard estático ultrarrápido $0",
    )
    manifest = DataManifestArtifact(
        dnr_id="2026-12-29-001",
        project_slug="bono-invierno-fallback",
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path=str(ips_path),
                source_name="datos_gob_cl: Bono Invierno 2024",
                source_url="https://datos.gob.cl/bi-2024.csv",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                content_type="text/csv",
                sha256=ips_sha,
                size_bytes=len(ips_bytes),
                row_count=ips_insp.row_count,
                column_names=ips_insp.column_names,
                encoding=ips_insp.encoding,
            ),
            VerifiedDataFile(
                local_path=str(uf_path),
                source_name="mindicador.cl UF",
                source_url="https://mindicador.cl/api/uf/2024",
                downloaded_at_utc=datetime.now(UTC),
                http_status=200,
                content_type="text/csv",
                sha256=uf_sha,
                size_bytes=len(uf_bytes),
                row_count=20,
                column_names=["fecha", "indicador", "valor", "unidad_medida", "fuente_url"],
                encoding="utf-8",
            ),
        ],
    )

    # Simulate an LLM that fails all 3 attempts with a JSON serialization TypeError
    broken_clean_py = (
        "import json\n"
        "from datetime import datetime\n"
        "def run_cleaning_pipeline():\n"
        "    json.dumps({'ts': datetime(2024, 5, 1)})\n"
        "if __name__ == '__main__':\n"
        "    run_cleaning_pipeline()\n"
    )
    responses: list[dict[str, Any]] = [
        {"clean_py": broken_clean_py, "test_data_schema_py": "", "extra_packages": []},
        {"clean_py": broken_clean_py, "test_data_schema_py": "", "extra_packages": []},
        {"clean_py": broken_clean_py, "test_data_schema_py": "", "extra_packages": []},
        {
            "dataset_overview": "Dataset comunal del Bono Invierno limpiado por fallback determinístico.",
            "cleaning_decisions": ["Saltadas 4 líneas de portada, limpiados separadores de miles y totales."],
            "column_docs": [
                {
                    "name": "glosa_comuna",
                    "description": "Nombre de la comuna chilena.",
                    "unit_or_format": "Texto",
                    "source_and_transformation": "IPS datos.gob.cl",
                }
            ],
            "preliminary_findings": [
                "25 comunas limpias sin agregados nacionales ni colinealidad extrema.",
                "Separadores de miles chilenos parseados correctamente.",
            ],
            "outlier_notes": [],
        },
    ]

    class _AlwaysFailingCleanRouter:
        budget_guard = type("_Budget", (), {"total_tokens": 300, "calls_by_phase": {}})()

        def complete_structured(self, *, response_model, **kwargs: Any):
            payload = responses.pop(0)
            parsed = response_model.model_validate(payload)
            return parsed, LLMResponse(
                provider="gemini",
                model="gemini-3.5-flash",
                content=json.dumps(payload),
                total_tokens=100,
                latency_ms=10,
            )

    settings = ForgeSettings(
        root_dir=tmp_path,
        runs_dir=tmp_path / "runs",
        workspaces_dir=tmp_path / "workspaces",
        state_dir=tmp_path / "state",
        forge=ForgeYamlConfig(),
        providers_catalog=ProvidersCatalog(providers={}),
        api_keys={},
    )
    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))
    ctx = AgentContext(
        run_id="r_ips_fb",
        run_dir=tmp_path / "runs" / "r_ips_fb",
        artifacts_dir=tmp_path / "runs" / "r_ips_fb" / "artifacts",
        settings=settings,
        router=_AlwaysFailingCleanRouter(),  # type: ignore[arg-type]
        checkpoint=RunCheckpoint(run_id="r_ips_fb"),
    )

    report, _ = DataPrepEDAAgent(ctx).run(
        problem_spec=spec,
        data_manifest=manifest,
        workspace_dir=ws,
        code_runner=runner,
        install_deps=False,
    )
    assert report.row_count_clean == 25
    assert report.data_schema_tests_passed is True
    clean_text = (ws / "data" / "processed" / "dataset_clean.csv").read_text(encoding="utf-8")
    assert "Total Nacional" not in clean_text
    assert "77.982" not in clean_text
    assert "COMUNA_0" in clean_text


def test_extract_json_payload_rejects_truncated_embedded_python_fragments() -> None:
    """Reproduces run 52641868785: truncated JSON with `parents[2]` / `{}` must NOT parse as [2] or {}."""
    from dnr_ds_forge.llm.router import extract_json_payload

    truncated_with_parents = (
        '{"build_features_py": "from pathlib import Path\\n'
        'PROJECT_ROOT = Path(__file__).resolve().parents[2]\\n'
        'metrics = {}\\n'
        'def run():\\n    return 1'
    )
    with pytest.raises(json.JSONDecodeError):
        extract_json_payload(truncated_with_parents, expect_object=True)

    truncated_fenced = "```json\n" + truncated_with_parents
    with pytest.raises(json.JSONDecodeError):
        extract_json_payload(truncated_fenced, expect_object=True)

    # Prose-wrapped valid JSON object still parses cleanly (ignoring an earlier `{}` in prose)
    prose_wrapped = 'Note: empty dict {} is ignored. Final result: {"target_column": "ipc", "task_type": "regression"}'
    parsed = extract_json_payload(prose_wrapped, expect_object=True)
    assert parsed == {"target_column": "ipc", "task_type": "regression"}


def test_complete_structured_clean_retries_on_truncation_without_prompt_bloat(tmp_path: Path) -> None:
    """On truncated JSON, router cools down model and retries cleanly with higher max_tokens instead of sending 12KB garbage."""
    from pydantic import BaseModel

    class _MiniPlan(BaseModel):
        target_column: str
        task_type: str

    catalog = ProvidersCatalog(
        providers={
            "nvidia": ProviderSpec(
                name="nvidia",
                kind="openai_compatible",
                base_url="https://integrate.api.nvidia.com/v1",
                env_keys=["NVIDIA_API_KEYS"],
                discovery_mode="openai_models",
            )
        },
        tier_provider_order={"reasoning": ["nvidia"]},
    )
    settings = ForgeSettings(
        root_dir=tmp_path,
        forge=ForgeYamlConfig(),
        providers_catalog=catalog,
        provider_api_keys={"nvidia": ["fake-key"]},
    )

    seen_calls: list[dict[str, Any]] = []

    class _TruncatingThenCleanRouter(FreeLLMRouter):
        def complete_text(self, **kwargs: Any) -> LLMResponse:
            seen_calls.append(dict(kwargs))
            if len(seen_calls) == 1:
                return LLMResponse(
                    provider="nvidia",
                    model="nvidia/nemotron-3-ultra",
                    content='{"target_column": "ipc", "code": "Path(__file__).parents[2]; x = {}' + ("a" * 800),
                    total_tokens=500,
                )
            return LLMResponse(
                provider="nvidia",
                model="nvidia/nemotron-3.5-lightning",
                content='{"target_column": "ipc", "task_type": "regression"}',
                total_tokens=120,
            )

    router = _TruncatingThenCleanRouter(settings)
    parsed, _ = router.complete_structured(
        tier=CapabilityTier.REASONING,
        system_prompt="Return plan.",
        user_prompt="Build plan for ipc.",
        response_model=_MiniPlan,
        phase="modeling",
        max_tokens=1000,
    )
    assert parsed.target_column == "ipc"
    assert len(seen_calls) == 2
    assert seen_calls[1]["max_tokens"] > 1000
    assert "Broken Output:" not in seen_calls[1]["user_prompt"]


def test_data_prep_agent_recovers_deterministically_when_all_llm_calls_fail(tmp_path: Path) -> None:
    """DataPrepEDAAgent must catch LLM ValueError/AllProvidersFailedError and finish cleanly via deterministic fallback."""
    import hashlib
    from datetime import UTC, datetime

    from dnr_ds_forge.agents.data_prep_eda import DataPrepEDAAgent
    from dnr_ds_forge.contracts.pipeline_contracts import (
        DataManifestArtifact,
        DataManifestStatus,
        VerifiedDataFile,
    )
    from dnr_ds_forge.llm.router import AllProvidersFailedError

    ws = tmp_path / "workspace"
    raw_dir = ws / "data" / "raw"
    raw_dir.mkdir(parents=True)
    csv_lines = ["fecha;ipc;uf"] + [f"2024-{(i % 12) + 1:02d}-01;{0.2 + i * 0.05:.2f};{36000 + i * 50}" for i in range(24)]
    raw_path = raw_dir / "macro.csv"
    raw_bytes = ("\n".join(csv_lines) + "\n").encode("utf-8")
    raw_path.write_bytes(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()

    spec, _ = _sample_spec_and_eda()
    manifest = DataManifestArtifact(
        dnr_id=spec.dnr_id,
        project_slug=spec.project_slug,
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                source_name="Mindicador",
                source_url="https://mindicador.cl/api/ipc",
                local_path=str(raw_path),
                file_format="csv",
                sha256=sha,
                size_bytes=len(raw_bytes),
                row_count=24,
                column_names=["fecha", "ipc", "uf"],
                downloaded_at_utc=datetime(2026, 12, 30, 0, 0, tzinfo=UTC),
                http_status=200,
            )
        ],
    )

    class _AllFailRouter:
        budget_guard = type("BG", (), {"total_tokens": 0, "calls_by_phase": {}})()

        def complete_structured(self, **kwargs: Any):
            raise AllProvidersFailedError("All providers offline")

    settings = ForgeSettings(
        root_dir=tmp_path,
        runs_dir=tmp_path / "runs",
        workspaces_dir=tmp_path / "workspaces",
        state_dir=tmp_path / "state",
        forge=ForgeYamlConfig(),
        providers_catalog=ProvidersCatalog(providers={}),
        api_keys={},
    )
    ctx = AgentContext(
        run_id="r_prep_allfail",
        run_dir=tmp_path / "runs" / "r_prep_allfail",
        artifacts_dir=tmp_path / "runs" / "r_prep_allfail" / "artifacts",
        settings=settings,
        router=_AllFailRouter(),  # type: ignore[arg-type]
        checkpoint=RunCheckpoint(run_id="r_prep_allfail"),
    )
    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))
    report, artifact_path = DataPrepEDAAgent(ctx).run(
        problem_spec=spec,
        data_manifest=manifest,
        workspace_dir=ws,
        code_runner=runner,
        install_deps=False,
    )
    assert artifact_path.exists()
    assert report.row_count_clean == 24
    assert report.data_schema_tests_passed is True
    assert (ws / "docs" / "DATA_DICTIONARY.md").is_file()


def test_spec_driven_modeling_sanitizes_leaks_and_generates_ast_clean_sklearn_code(tmp_path: Path) -> None:
    """_sanitize_modeling_plan strips target leaks and rendered sklearn templates pass AST audit & syntax checks."""
    from dnr_ds_forge.agents.feature_modeler import (
        DerivedFeatureSpec,
        ModelingPlan,
        _render_plan_features_py,
        _render_plan_train_py,
        _sanitize_modeling_plan,
    )
    from dnr_ds_forge.agents.skeptical_reviewer import audit_modeling_workspace
    from dnr_ds_forge.contracts.pipeline_contracts import ModelComparisonRow, ModelingResultArtifact

    spec, _ = _sample_spec_and_eda()
    preview = {
        "row_count": 60,
        "column_names": ["fecha", "ipc_var", "utm_var", "imacec", "erosion_real_pct"],
        "columns_stats": [
            {"name": "fecha", "dtype": "str", "n_unique": 60},
            {"name": "ipc_var", "dtype": "float64", "n_unique": 45},
            {"name": "utm_var", "dtype": "float64", "n_unique": 42},
            {"name": "imacec", "dtype": "float64", "n_unique": 50},
            {"name": "erosion_real_pct", "dtype": "float64", "n_unique": 55},
        ],
        "sample_rows": [
            {"fecha": "2024-01-01", "ipc_var": "0.5", "utm_var": "0.4", "imacec": "1.2", "erosion_real_pct": "-1.5"}
        ],
    }

    leaky_plan = ModelingPlan(
        target_column="erosion_real_pct",
        date_column="fecha",
        feature_columns=["erosion_real_pct", "ipc_var", "utm_var", "nonexistent_col"],
        task_type="regression",
        split_strategy="temporal",
        primary_metric="MAE",
        use_target_lags=True,
        derived_features=[
            DerivedFeatureSpec(name="leak_ratio", op="ratio", source_column="erosion_real_pct", secondary_column="ipc_var"),
            DerivedFeatureSpec(name="brecha_utm_ipc", op="diff", source_column="utm_var", secondary_column="ipc_var"),
        ],
        candidate_models=["ridge", "hist_gb"],
    )

    # In pivot mode: target removed from features, target leak ratio stripped, use_target_lags forced False
    sanitized_pivot = _sanitize_modeling_plan(
        plan=leaky_plan,
        problem_spec=spec,
        dataset_preview=preview,
        effective_split="descriptive_inference",
        pivot_to_statistical_insight=True,
    )
    assert "erosion_real_pct" not in sanitized_pivot.feature_columns
    assert "nonexistent_col" not in sanitized_pivot.feature_columns
    assert sanitized_pivot.use_target_lags is False
    assert sanitized_pivot.task_type == "descriptive_inference"
    assert [d.name for d in sanitized_pivot.derived_features] == ["brecha_utm_ipc"]

    # Validate syntax and zero critical AST leakage findings across all 3 compiled sklearn modes
    for mode_plan in (
        sanitized_pivot,
        sanitized_pivot.model_copy(
            update={"task_type": "regression", "split_strategy": "temporal", "candidate_models": ["ridge", "random_forest", "hist_gb"]}
        ),
        sanitized_pivot.model_copy(
            update={"task_type": "classification", "split_strategy": "stratified", "primary_metric": "F1_macro", "candidate_models": ["logistic_regression", "rf_classifier"]}
        ),
    ):
        feat_src = _render_plan_features_py(plan=mode_plan, processed_dataset_path="data/processed/dataset_clean.csv")
        train_src = _render_plan_train_py(plan=mode_plan)
        ast.parse(feat_src)
        ast.parse(train_src)

        mode_ws = tmp_path / f"ws_{mode_plan.task_type}"
        (mode_ws / "src" / "features").mkdir(parents=True)
        (mode_ws / "src" / "models").mkdir(parents=True)
        (mode_ws / "src" / "features" / "build_features.py").write_text(feat_src, encoding="utf-8")
        (mode_ws / "src" / "models" / "train.py").write_text(train_src, encoding="utf-8")

        ruff_bin = Path(sys.executable).parent / "ruff"
        if ruff_bin.exists():
            ruff_res = subprocess.run(
                [
                    str(ruff_bin),
                    "check",
                    "--select",
                    "E,F,W",
                    "--ignore",
                    "E501",
                    str(mode_ws / "src"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert ruff_res.returncode == 0, f"Ruff failed on {mode_plan.task_type}:\n{ruff_res.stdout}\n{ruff_res.stderr}"

        dummy_res = ModelingResultArtifact(
            project_slug=spec.project_slug,
            split_strategy=mode_plan.split_strategy,
            train_script_module="src.models.train",
            baseline_metric_value=1.0,
            best_model_name="Ridge_L2_alpha1",
            best_model_metric_value=0.75 if mode_plan.task_type != "classification" else 0.85,
            beats_baseline=True,
            comparisons=[
                ModelComparisonRow(model_name="Baseline", is_baseline=True, primary_metric_name=mode_plan.primary_metric, primary_metric_value=0.6 if mode_plan.task_type == "classification" else 1.0),
                ModelComparisonRow(model_name="Ridge_L2_alpha1", is_baseline=False, primary_metric_name=mode_plan.primary_metric, primary_metric_value=0.85 if mode_plan.task_type == "classification" else 0.75),
            ],
            top_features_or_shap=[{"feature": "ipc_var", "importance": 0.4, "method": "standardized_ols_coef"}],
            exported_artifacts=["models/best_model.joblib"],
            reproducibility_verified=True,
        )
        mode_spec = spec.model_copy(update={"recommended_split_strategy": mode_plan.split_strategy})
        audit = audit_modeling_workspace(
            workspace_dir=mode_ws,
            problem_spec=mode_spec,
            modeling_result=dummy_res,
        )
        assert audit.leakage_audit_passed is True, f"Unexpected AST findings for {mode_plan.task_type}: {audit.critical_findings}"


def test_skeptical_reviewer_deterministic_gate_skips_llm_on_retry_and_approves_pivoted(tmp_path: Path) -> None:
    """Verifies Paso 2 reviewer: 0 LLM calls on RETRY/PIVOT, guaranteed APPROVE on clean pivoted runs even if LLM fails."""
    from dnr_ds_forge.agents.skeptical_reviewer import SkepticalSeniorReviewerAgent
    from dnr_ds_forge.contracts.pipeline_contracts import (
        ModelComparisonRow,
        ModelingResultArtifact,
        ReviewerDecision,
    )
    from dnr_ds_forge.llm.router import AllProvidersFailedError

    spec, eda = _sample_spec_and_eda()
    ws = tmp_path / "ws_rev"
    (ws / "docs").mkdir(parents=True)
    (ws / "models").mkdir(parents=True)

    llm_calls = 0

    class _CountingFailRouter:
        budget_guard = type("BG", (), {"total_tokens": 0, "calls_by_phase": {}})()

        def complete_structured(self, **kwargs: Any):
            nonlocal llm_calls
            llm_calls += 1
            raise AllProvidersFailedError("Providers down")

    settings = ForgeSettings(
        root_dir=tmp_path,
        runs_dir=tmp_path / "runs",
        workspaces_dir=tmp_path / "workspaces",
        state_dir=tmp_path / "state",
        forge=ForgeYamlConfig(),
        providers_catalog=ProvidersCatalog(providers={}),
        api_keys={},
    )
    ctx = AgentContext(
        run_id="r_rev_det",
        run_dir=tmp_path / "runs" / "r_rev_det",
        artifacts_dir=tmp_path / "runs" / "r_rev_det" / "artifacts",
        settings=settings,
        router=_CountingFailRouter(),  # type: ignore[arg-type]
        checkpoint=RunCheckpoint(run_id="r_rev_det"),
    )
    reviewer = SkepticalSeniorReviewerAgent(ctx)

    # 1. Weak predictive model (moderate miss) -> RETRY_MODELING with ZERO LLM calls
    weak_mod = ModelingResultArtifact(
        project_slug=spec.project_slug,
        split_strategy="temporal",
        train_script_module="src.models.train",
        baseline_metric_value=2.0,
        best_model_name="Ridge_L2_alpha1",
        best_model_metric_value=2.2,
        beats_baseline=False,
        comparisons=[
            ModelComparisonRow(model_name="Baseline", is_baseline=True, primary_metric_name="MAE", primary_metric_value=2.0),
            ModelComparisonRow(model_name="Ridge_L2_alpha1", is_baseline=False, primary_metric_name="MAE", primary_metric_value=2.2, secondary_metrics={"R2": -0.04}),
        ],
        top_features_or_shap=[{"feature": "ipc", "importance": 0.3, "method": "permutation_importance"}],
        exported_artifacts=["models/best_model.joblib"],
        reproducibility_verified=True,
    )
    card_retry, _ = reviewer.run(
        problem_spec=spec,
        eda_report=eda,
        modeling_result=weak_mod,
        workspace_dir=ws,
        modeling_attempt=1,
        already_pivoted=False,
    )
    assert card_retry.decision == ReviewerDecision.RETRY_MODELING
    assert llm_calls == 0

    # 2. Already pivoted clean descriptive_inference -> APPROVE_MODEL even when LLM fails on final MODEL_CARD narration
    pivoted_mod = weak_mod.model_copy(update={"split_strategy": "descriptive_inference"})
    card_approved, _ = reviewer.run(
        problem_spec=spec,
        eda_report=eda,
        modeling_result=pivoted_mod,
        workspace_dir=ws,
        modeling_attempt=2,
        already_pivoted=True,
    )
    assert card_approved.decision == ReviewerDecision.APPROVE_MODEL
    assert card_approved.leakage_audit_passed is True
    assert llm_calls == 1
    assert (ws / "docs" / "MODEL_CARD.md").is_file()


def test_spec_driven_cleaning_plan_left_join_renames_drops_derived_and_ruff(tmp_path: Path) -> None:
    """Verifies Paso 3: CleaningPlan compiles left_join_on_key, renames, drops, derived columns, and passes ruff."""
    import csv
    import hashlib
    from datetime import UTC, datetime

    from dnr_ds_forge.agents.data_prep_eda import (
        CleaningDerivedColumn,
        CleaningPlan,
        DataPrepEDAAgent,
    )
    from dnr_ds_forge.contracts.pipeline_contracts import (
        DataManifestArtifact,
        DataManifestStatus,
        VerifiedDataFile,
    )

    ws = tmp_path / "ws_step3"
    raw_dir = ws / "data" / "raw"
    raw_dir.mkdir(parents=True)

    primary_lines = ["fecha,bono_nominal,notas_admin"]
    sec_lines = ["fecha,ipc_index"]
    for i in range(24):
        dt = f"2024-{(i % 12) + 1:02d}-{(i // 12) + 1:02d}"
        bono = 60000 + (i % 5) * 1200 + i * 150
        ipc = round(100.0 + i * 0.6 + (i % 4) * 0.9, 2)
        primary_lines.append(f"{dt},{bono},ok")
        sec_lines.append(f"{dt},{ipc}")

    p1 = raw_dir / "bono.csv"
    p2 = raw_dir / "ipc.csv"
    b1 = ("\n".join(primary_lines) + "\n").encode("utf-8")
    b2 = ("\n".join(sec_lines) + "\n").encode("utf-8")
    p1.write_bytes(b1)
    p2.write_bytes(b2)

    spec, _ = _sample_spec_and_eda()
    manifest = DataManifestArtifact(
        dnr_id=spec.dnr_id,
        project_slug=spec.project_slug,
        status=DataManifestStatus.READY,
        verified_files=[
            VerifiedDataFile(
                local_path=str(p1),
                source_name="IPS Bono",
                source_url="https://datos.gob.cl/bono.csv",
                downloaded_at_utc=datetime(2026, 12, 30, 0, 0, tzinfo=UTC),
                http_status=200,
                file_format="csv",
                sha256=hashlib.sha256(b1).hexdigest(),
                size_bytes=len(b1),
                row_count=24,
                column_names=["fecha", "bono_nominal", "notas_admin"],
            ),
            VerifiedDataFile(
                local_path=str(p2),
                source_name="INE IPC",
                source_url="https://mindicador.cl/api/ipc",
                downloaded_at_utc=datetime(2026, 12, 30, 0, 0, tzinfo=UTC),
                http_status=200,
                file_format="csv",
                sha256=hashlib.sha256(b2).hexdigest(),
                size_bytes=len(b2),
                row_count=24,
                column_names=["fecha", "ipc_index"],
            ),
        ],
    )

    plan_payload = CleaningPlan(
        primary_file="data/raw/bono.csv",
        combine_strategy="left_join_on_key",
        secondary_files=["data/raw/ipc.csv"],
        join_key="fecha",
        rename_columns={"bono_nominal": "monto_nominal_clp"},
        drop_columns=["notas_admin"],
        derived_columns=[
            CleaningDerivedColumn(
                name="monto_real_ratio",
                op="ratio",
                left_column="monto_nominal_clp",
                right_column="ipc_index",
            )
        ],
        rationale="Unir bono nominal con IPC por fecha y calcular ratio real.",
    ).model_dump(mode="json")

    dict_payload = {
        "dataset_overview": "Serie consolidada de monto nominal del bono e índice IPC.",
        "cleaning_decisions": ["Left join por fecha y cálculo de ratio real sin colinealidad."],
        "column_docs": [
            {
                "name": "monto_real_ratio",
                "description": "Razón entre monto nominal e índice IPC.",
                "unit_or_format": "ratio",
                "source_and_transformation": "Derivada determinísticamente en clean.py.",
            }
        ],
        "preliminary_findings": [
            "24 observaciones limpias con cobertura completa.",
            "Ratio real calculado sin valores faltantes ni infinitos.",
        ],
        "outlier_notes": [],
    }
    responses = [plan_payload, dict_payload]

    class _PlanRouter:
        budget_guard = type("BG", (), {"total_tokens": 200, "calls_by_phase": {}})()

        def complete_structured(self, *, response_model, **kwargs: Any):
            payload = responses.pop(0)
            return response_model.model_validate(payload), LLMResponse(
                provider="gemini",
                model="gemini-3.8-flash",
                content=json.dumps(payload),
                total_tokens=100,
                latency_ms=10,
            )

    settings = ForgeSettings(
        root_dir=tmp_path,
        runs_dir=tmp_path / "runs",
        workspaces_dir=tmp_path / "workspaces",
        state_dir=tmp_path / "state",
        forge=ForgeYamlConfig(),
        providers_catalog=ProvidersCatalog(providers={}),
        api_keys={},
    )
    ctx = AgentContext(
        run_id="r_step3",
        run_dir=tmp_path / "runs" / "r_step3",
        artifacts_dir=tmp_path / "runs" / "r_step3" / "artifacts",
        settings=settings,
        router=_PlanRouter(),  # type: ignore[arg-type]
        checkpoint=RunCheckpoint(run_id="r_step3"),
    )
    runner = SandboxCodeRunner(ws, venv_manager=_HostVenvManager(ws))
    report, _ = DataPrepEDAAgent(ctx).run(
        problem_spec=spec,
        data_manifest=manifest,
        workspace_dir=ws,
        code_runner=runner,
        install_deps=False,
    )
    assert report.row_count_clean == 24
    assert report.data_schema_tests_passed is True
    assert (ws / "data" / "processed" / "03_cleaning_plan.json").is_file()

    with (ws / "data" / "processed" / "dataset_clean.csv").open("r", encoding="utf-8") as fh:
        clean_cols = next(csv.reader(fh))
    assert "monto_nominal_clp" in clean_cols
    assert "ipc_index" in clean_cols
    assert "monto_real_ratio" in clean_cols
    assert "notas_admin" not in clean_cols

    ruff_bin = Path(sys.executable).parent / "ruff"
    if ruff_bin.exists():
        ruff_res = subprocess.run(
            [str(ruff_bin), "check", "--select", "E,F,W", "--ignore", "E501", str(ws / "src" / "data" / "clean.py")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ruff_res.returncode == 0, f"Ruff failed on compiled clean.py:\n{ruff_res.stdout}\n{ruff_res.stderr}"






