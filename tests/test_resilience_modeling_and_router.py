"""Regression tests for modeling resilience, silent exit-0 detection, fallback pipeline, and LLM router outage/429 handling."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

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

    # Pure-stdlib train.py intentionally OMITTING `if __name__ == "__main__":`
    build_features_py = (
        "from pathlib import Path\n"
        "PROJECT_ROOT = Path(__file__).resolve().parents[2]\n"
        "def load_rows():\n"
        "    return (PROJECT_ROOT / 'data' / 'processed' / 'dataset_clean.csv').read_text(encoding='utf-8').splitlines()\n"
    )
    train_py_missing_main = (
        "import json\n"
        "from pathlib import Path\n"
        "PROJECT_ROOT = Path(__file__).resolve().parents[2]\n"
        "def run_training_pipeline():\n"
        "    (PROJECT_ROOT / 'models').mkdir(parents=True, exist_ok=True)\n"
        "    (PROJECT_ROOT / 'data' / 'processed').mkdir(parents=True, exist_ok=True)\n"
        "    (PROJECT_ROOT / 'models' / 'best_model.joblib').write_text(json.dumps({'model': 'mean'}), encoding='utf-8')\n"
        "    (PROJECT_ROOT / 'data' / 'processed' / 'predictions.csv').write_text('actual,prediction\\n0.2,0.25\\n0.5,0.45\\n', encoding='utf-8')\n"
        "    metrics = {\n"
        "        'split_strategy': 'temporal',\n"
        "        'primary_metric_name': 'MAE',\n"
        "        'higher_is_better': False,\n"
        "        'baseline_metric_value': 0.42,\n"
        "        'best_model_name': 'Ridge_L2',\n"
        "        'best_model_metric_value': 0.31,\n"
        "        'beats_baseline': True,\n"
        "        'target_column': 'valor',\n"
        "        'sample_size': 36,\n"
        "        'n_features': 2,\n"
        "        'comparisons': [\n"
        "            {'model_name': 'Baseline', 'is_baseline': True, 'primary_metric_name': 'MAE', 'primary_metric_value': 0.42, 'secondary_metrics': {'RMSE': 0.50}},\n"
        "            {'model_name': 'Ridge_L2', 'is_baseline': False, 'primary_metric_name': 'MAE', 'primary_metric_value': 0.31, 'secondary_metrics': {'RMSE': 0.39}},\n"
        "        ],\n"
        "        'top_features_or_shap': [\n"
        "            {'feature': 'target_lag_1', 'importance': 0.65, 'method': 'permutation_importance'},\n"
        "            {'feature': 'month_sin', 'importance': 0.35, 'method': 'permutation_importance'},\n"
        "        ],\n"
        "        'exported_artifacts': ['models/best_model.joblib', 'models/modeling_metrics.json', 'data/processed/predictions.csv'],\n"
        "    }\n"
        "    (PROJECT_ROOT / 'models' / 'modeling_metrics.json').write_text(json.dumps(metrics), encoding='utf-8')\n"
        "    return metrics\n"
    )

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
        tier_provider_order={"coding": ["gemini"]},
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
                    ranked_by_tier={"coding": ["gemini-3.8-flash"]},
                )
            }

        def complete_text(self, **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                provider="gemini",
                model="gemini-3.8-flash",
                content=json.dumps(
                    {
                        "build_features_py": build_features_py,
                        "train_py": train_py_missing_main,
                        "test_features_and_model_py": "",
                        "inference_py": "",
                        "evaluate_py": "",
                        "extra_packages": [],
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
    assert result.best_model_name == "Ridge_L2"
    assert result.reproducibility_verified is True
    assert (ws / "models" / "modeling_metrics.json").is_file()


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

