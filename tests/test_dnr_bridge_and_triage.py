"""Unit tests for DNRBridge, ChiefDSEditor, BusinessFramingAgent, and ForgeEngine checkpoints."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx

from dnr_ds_forge.config import ForgeSettings, ForgeYamlConfig, ProvidersCatalog
from dnr_ds_forge.contracts.pipeline_contracts import (
    BaselineDefinition,
    DSTaskFamily,
    HypothesisItem,
    ProblemSpecArtifact,
    TriagedCandidate,
    TriageScoreBreakdown,
)
from dnr_ds_forge.contracts.run_state import PipelinePhase, RunCheckpoint, RunStatus
from dnr_ds_forge.intake.dnr_bridge import DNRBridge
from dnr_ds_forge.llm.health_tracker import TokenBudgetGuard
from dnr_ds_forge.llm.providers import LLMResponse
from dnr_ds_forge.orchestrator.engine import ForgeEngine

FIXTURE_HISTORY = Path(__file__).parent / "fixtures" / "sample_dnr_history.json"


def _make_settings(tmp_path: Path, history_path: Path | None = FIXTURE_HISTORY) -> ForgeSettings:
    return ForgeSettings(
        root_dir=tmp_path,
        forge=ForgeYamlConfig(),
        providers_catalog=ProvidersCatalog(),
        provider_api_keys={},
        dnr_local_history_path=history_path,
        dnr_github_repo="surzua/DNR",
    )


def test_dnr_bridge_filters_window_accepted_and_unpublished(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    bridge = DNRBridge(settings)
    ref_time = datetime(2026, 12, 15, 4, 0, 0, tzinfo=UTC)

    candidates, start, end = bridge.fetch_candidates(
        window_days=7,
        reference_time_utc=ref_time,
    )
    ids = [c.id for c in candidates]
    # Only accepted + unpublished inside [Dec 8, Dec 15]
    assert ids == ["2026-12-12-001", "2026-12-12-006", "2026-12-11-001"]
    assert start == datetime(2026, 12, 8, 4, 0, 0, tzinfo=UTC)
    assert end == ref_time


def test_dnr_bridge_github_api_fallback(tmp_path: Path) -> None:
    missing_local = tmp_path / "does_not_exist.json"
    settings = _make_settings(tmp_path, history_path=missing_local)
    raw_bytes = FIXTURE_HISTORY.read_bytes()
    encoded = base64.b64encode(raw_bytes).decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/repos/surzua/DNR/contents/data/history.json"
        return httpx.Response(200, json={"encoding": "base64", "content": encoded})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    bridge = DNRBridge(settings, http_client=client)
    entries = bridge.load_all_entries()
    assert len(entries) == 6


def test_triage_score_breakdown_enforces_exact_weights() -> None:
    # Even if an LLM supplies wrong arithmetic for composite_score, Pydantic recalculates deterministically
    scores = TriageScoreBreakdown(
        community_impact=9.0,
        ds_rigor=8.0,
        open_data_viability=7.0,
        composite_score=9.99,
    )
    assert scores.composite_score == round(9.0 * 0.40 + 8.0 * 0.35 + 7.0 * 0.25, 2)
    assert scores.composite_score == 8.15


class _StubRouter:
    """Deterministic LLM router stub for testing Agents 0 & 1 and ForgeEngine."""

    def __init__(self) -> None:
        self.budget_guard = TokenBudgetGuard()
        self.phases_called: list[str] = []

    def complete_structured(
        self,
        *,
        tier,
        system_prompt: str,
        user_prompt: str,
        response_model,
        phase: str,
        temperature: float = 0.15,
        max_tokens: int = 4096,
    ):
        self.phases_called.append(phase)
        self.budget_guard.record_usage(phase=phase, prompt_tokens=300, completion_tokens=200)

        if phase == "triage":
            payload = {
                "selected_primary_dnr_id": "2026-12-12-001",
                "ranked_candidates": [
                    TriagedCandidate(
                        dnr_id="2026-12-12-001",
                        topic="placeholder",
                        scores=TriageScoreBreakdown(
                            community_impact=9.2,
                            ds_rigor=8.6,
                            open_data_viability=8.4,
                        ),
                        is_pure_rule_calculator=False,
                        proposed_ds_angle="Clustering comunal y predicción de severidad de cortes de luz SEC ante frentes de lluvia.",
                        candidate_open_data_sources=["SEC Interrupciones", "datos.gob.cl"],
                        rationale="Alto impacto ciudadano y datos públicos históricos reales por comuna.",
                        risks=["Granularidad horaria puede variar por distribuidora."],
                    ).model_dump(),
                    TriagedCandidate(
                        dnr_id="2026-12-11-001",
                        topic="placeholder",
                        scores=TriageScoreBreakdown(
                            community_impact=7.5,
                            ds_rigor=7.2,
                            open_data_viability=7.0,
                        ),
                        is_pure_rule_calculator=False,
                        proposed_ds_angle="Detección de anomalías en alertas vehiculares SERNAC por marca y gravedad.",
                        candidate_open_data_sources=["SERNAC Alertas"],
                        rationale="Tema útil de consumo con registros públicos verificables.",
                    ).model_dump(),
                    TriagedCandidate(
                        dnr_id="2026-12-12-006",
                        topic="placeholder",
                        scores=TriageScoreBreakdown(
                            community_impact=8.0,
                            ds_rigor=2.5,
                            open_data_viability=4.0,
                        ),
                        is_pure_rule_calculator=True,
                        proposed_ds_angle="Solo calculadora de tasa fija SII sin modelamiento empírico.",
                        candidate_open_data_sources=[],
                        rationale="Descartada por ser calculadora de reglas fijas sin dataset abierto.",
                    ).model_dump(),
                    # Hallucinated ID should be stripped deterministically by ChiefDSEditor
                    TriagedCandidate(
                        dnr_id="9999-99-99-999",
                        topic="Hallucinated",
                        scores=TriageScoreBreakdown(
                            community_impact=10.0,
                            ds_rigor=10.0,
                            open_data_viability=10.0,
                        ),
                        is_pure_rule_calculator=False,
                        proposed_ds_angle="Inventado por alucinación.",
                        rationale="No existe en el historial de entrada.",
                    ).model_dump(),
                ],
                "editorial_summary": "Se selecciona el análisis de vulnerabilidad eléctrica comunal por máximo impacto y rigor DS.",
            }
            parsed = response_model.model_validate(payload)
        elif phase == "framing":
            parsed = ProblemSpecArtifact(
                dnr_id="2026-12-12-001",
                project_slug="Chile_Cortes_Luz_SEC!!",  # validator normalizes cleanly to kebab-case
                title="Vulnerabilidad Comunal a Cortes de Luz ante Sistemas Frontales en Chile",
                executive_question="¿Qué comunas entre O'Higgins y Los Lagos sufren cortes de luz desproporcionadamente más largos ante lluvias intensas y qué factores predicen la severidad?",
                ds_task_family=DSTaskFamily.SPATIAL_OR_COMMUNAL_CLUSTERING,
                target_audience="Ciudadanos, periodistas de datos y equipos municipales en Chile",
                community_value_proposition="Visibiliza con datos abiertos SEC qué comunas tienen peor resiliencia eléctrica real frente a frentes climáticos.",
                hypotheses=[
                    HypothesisItem(
                        id="H1",
                        statement="Las comunas rurales con baja densidad presentan tiempos de reposición significativamente mayores que las urbanas.",
                        testable_signal="Diferencia de mediana SAIDI/duración por cuartil de ruralidad",
                        expected_direction="Positiva (mayor ruralidad -> mayor duración)",
                    ),
                    HypothesisItem(
                        id="H2",
                        statement="El historial de cortes de los últimos 12 meses predice mejor la severidad del frente que la precipitación sola.",
                        testable_signal="Reducción de MAE en validación temporal respecto a baseline climático",
                        expected_direction="Mejora >= 15% en MAE",
                    ),
                ],
                primary_ds_metric="MAE (clientes afectados por comuna) + Silhouette Score para clusters",
                secondary_ds_metrics=["Spearman rho", "RMSE"],
                baseline_definition=BaselineDefinition(
                    name="Mediana histórica por comuna",
                    description="Predice la afectación esperada usando únicamente la mediana histórica comunal de eventos previos.",
                    why_honest_benchmark="Es simple, transparente y difícil de superar si las covariables climáticas no aportan señal real.",
                ),
                business_or_citizen_metric="Horas adicionales sin suministro respecto al promedio regional durante frentes de lluvia.",
                recommended_split_strategy="temporal",
                data_requirements=[
                    "Registros históricos de interrupciones eléctricas por comuna y distribuidora (SEC)",
                    "Precipitación diaria o por evento por estación/región (DMC / datos.gob.cl)",
                ],
                candidate_data_queries=[
                    "SEC interrupciones suministro electrico comuna chile",
                    "datos.gob.cl cortes de luz distribuidoras",
                ],
                explicit_non_goals=[
                    "No inventar series horarias faltantes mediante datos sintéticos.",
                    "No atribuir responsabilidad legal directa a empresas sin respaldo oficial SEC.",
                ],
                preferred_deployment_platform="hf_spaces",
                deployment_rationale="Requiere simulador interactivo en Python/Streamlit para explorar comunas y escenarios de lluvia.",
            )
        else:
            raise AssertionError(f"Unexpected phase: {phase}")

        return parsed, LLMResponse(
            provider="stub",
            model="stub-model",
            content=json.dumps(parsed.model_dump(mode="json")),
            prompt_tokens=300,
            completion_tokens=200,
            total_tokens=500,
        )


def test_engine_runs_intake_triage_framing_and_persists_checkpoint(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    stub_router = _StubRouter()
    engine = ForgeEngine(settings=settings, router=stub_router)  # type: ignore[arg-type]

    result = engine.run(
        window_days=7,
        stop_after=PipelinePhase.FRAMING,
        dry_run=True,
        run_id="test_layer1_run",
        reference_time_utc=datetime(2026, 12, 15, 4, 0, 0, tzinfo=UTC),
    )

    assert stub_router.phases_called == ["triage", "framing"]
    assert result.checkpoint.status == RunStatus.STOPPED_EARLY
    assert result.checkpoint.active_dnr_id == "2026-12-12-001"
    assert result.checkpoint.project_slug == "chile-cortes-luz-sec"
    assert result.checkpoint.fallback_dnr_ids == ["2026-12-11-001"]
    assert result.checkpoint.tokens_used == 1000

    # Verify hallucinated ID was dropped and real DNR metadata was grounded
    assert result.triage_artifact is not None
    assert result.triage_artifact.selected_primary.dnr_id == "2026-12-12-001"
    assert (
        result.triage_artifact.selected_primary.trigger_article_url
        == "https://www.biobiochile.cl/noticias/nacional/chile/2026/12/12/cortes-luz.shtml"
    )
    # Pure calculator was excluded from fallback_queue and placed in rejected_candidates
    assert [c.dnr_id for c in result.triage_artifact.fallback_queue] == ["2026-12-11-001"]
    assert [c.dnr_id for c in result.triage_artifact.rejected_candidates] == ["2026-12-12-006"]

    # Verify files written on disk and reloadable
    assert (result.run_dir / "artifacts" / "00_weekly_triage.json").exists()
    assert (result.run_dir / "artifacts" / "01_problem_spec.json").exists()
    reloaded = RunCheckpoint.load(result.checkpoint_path)
    assert reloaded.run_id == "test_layer1_run"
    assert PipelinePhase.FRAMING in reloaded.completed_phases
