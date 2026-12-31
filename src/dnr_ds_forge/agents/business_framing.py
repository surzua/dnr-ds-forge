"""Agent 1: BusinessFramingAgent — formulates rigorous DS problem specification."""

from __future__ import annotations

import json
from pathlib import Path

from dnr_ds_forge.agents.base import BaseAgent
from dnr_ds_forge.config import CapabilityTier
from dnr_ds_forge.contracts.dnr_models import DNRHistoryEntry
from dnr_ds_forge.contracts.pipeline_contracts import (
    DataAlignmentReport,
    DataManifestArtifact,
    ProblemSpecArtifact,
    TriagedCandidate,
)

SYSTEM_PROMPT = """\
Eres un Principal Data Scientist diseñando la especificación técnica y editorial de un proyecto público semanal de portafolio senior (`01_problem_spec.json`).

Tu objetivo es transformar la oportunidad seleccionada por el ChiefDSEditor en un problema de Data Science riguroso, reproducible y de alto impacto comunitario.

GUARDARRAÍLES NO NEGOCIABLES:
1. Cero datos sintéticos o inventados: especifica únicamente requerimientos de datos abiertos reales y verificables (`data_requirements` y `candidate_data_queries` como consultas cortas de búsqueda en lenguaje natural para `datos.gob.cl`, `mindicador.cl`, `Open-Meteo`, `World Bank` u `OWID` — JAMÁS escribas queries SQL como `SELECT ...` ni pidas bases internas privadas de clientes).
2. Cero ML forzado y alineación con motores soportados: elige `ds_task_family` honestamente entre:
   - `supervised_tabular` (regresión o clasificación supervisada sobre features exógenas reales)
   - `time_series_forecasting` (series temporales con validación cronológica estricta)
   - `statistical_or_econometric_inference` (inferencia estadística/econométrica con OLS/Ridge, intervalos de confianza y tamaños de efecto)
   - `spatial_or_communal_clustering` / `anomaly_detection` / `empirical_simulation_or_optimization` (solo cuando el análisis descriptivo/comparativo territorial o empírico pueda ejecutarse fielmente sobre los datos abiertos tabulares y mostrarse en el explorador estático de resultados — nunca prometas motores Monte Carlo ni optimizadores interactivos que la app estática no renderiza).
3. Anti-leakage desde el diseño: define `recommended_split_strategy` (`temporal` si hay eje temporal, `grouped` si hay entidades/comunas repetidas, `stratified`, o `descriptive_inference` si el objetivo es inferencia/clustering sin predicción supervisada).
4. Baseline honesto obligatorio (`baseline_definition`): siempre define un benchmark simple y defendible contra el cual cualquier modelo o hallazgo debe demostrar valor real.
5. Traducción ciudadana (`business_or_citizen_metric`): además de la métrica técnica (`primary_ds_metric` — NUNCA elijas `MAPE` si el target puede incluir ceros o valores negativos como `IPC %` o `IMACEC %`; usa `MAE`, `RMSE` o `R2`), define una métrica comprensible para ciudadanos/periodistas/tomadores de decisión.
6. `project_slug`: corto (3 a 6 palabras), en kebab-case ASCII en minúsculas (solo a-z, 0-9 y guiones, sin tildes ni ñ), ideal para nombre de repositorio en GitHub `github.com/surzua/<project-slug>`.
7. `preferred_deployment_platform`:
   - Prioriza `vercel` por defecto ($0, web estática precomputada ultrarrápida <1s en móvil, sin requerir plan HF PRO para Docker Spaces).
   - Elige `hf_spaces` solo si la app requiere estrictamente ejecución Python en vivo en servidor.
8. **Honestidad de producto (prohibido prometer herramientas personales inexistentes):** la app pública generada es un **explorador empírico y tablero estadístico reproducible sobre datos abiertos agregados**, NO un formulario individual de trámites ni verificador de elegibilidad personal. JAMÁS titules o enmarques el proyecto como "Verificador de Cargas", "Calculadora personal de elegibilidad" ni prometas que un ciudadano ingresará sus datos personales para validar requisitos legales; enfoca siempre `title`, `executive_question` y `community_value_proposition` en el **análisis empírico territorial, temporal o comparativo** respaldado por datos abiertos.
9. Escribe todo el contenido descriptivo en español claro y profesional.
"""


REFRAME_SYSTEM_PROMPT = """\
Eres un Principal Data Scientist re-encuadrando honestamente la especificación del proyecto (`01_problem_spec.json`) DESPUÉS de inspeccionar los datasets reales verificados por Gate 2.5.

REGLAS INQUEBRANTABLES DE HONESTIDAD EPISTEMOLÓGICA:
1. Adapta `title`, `executive_question`, `community_value_proposition`, `hypotheses`, `baseline_definition`, `business_or_citizen_metric` y `recommended_split_strategy` EXCLUSIVAMENTE al grano real verificado (`detected_grain`) y a las columnas/fuentes reales descargadas.
2. Si `detected_grain` es `pais_anio` o `serie_macro_nacional`, está ESTRICTAMENTE PROHIBIDO afirmar en `title`, `executive_question`, `hypotheses` o `business_or_citizen_metric` que el proyecto mide o predice "por comuna", "por distribuidora" o "por barrio". Encuadra honestamente como benchmark internacional o análisis macro nacional.
3. Si `detected_grain` es `region`, encuadra estrictamente a nivel regional (sin prometer grano comunal).
4. Mantén `dnr_id` y `project_slug` exactamente iguales a los originales para preservar continuidad del workspace y checkpoint.
5. Si el spec original prometía un "Verificador de cargas", "Calculadora personal" o herramienta individual sobre datos agregados (`comuna`, `region`, `pais_anio`, `serie_macro_nacional`), elimina por completo esa promesa y re-encuadra `title`, `executive_question`, `community_value_proposition` y `baseline_definition` estrictamente como un análisis empírico territorial/agregado honesto.
6. Incluye explícitamente en `explicit_non_goals` la limitación de granularidad descubierta en los datos abiertos reales.
"""


class BusinessFramingAgent(BaseAgent):
    """Agent 1: formulates 01_problem_spec.json from the selected DNR opportunity."""

    name = "BusinessFramingAgent"
    phase_name = "framing"

    def run(
        self,
        *,
        entry: DNRHistoryEntry,
        triaged: TriagedCandidate,
    ) -> tuple[ProblemSpecArtifact, Path]:
        payload = {
            "dnr_entry": entry.compact_summary(),
            "triage_decision": triaged.model_dump(mode="json"),
        }
        user_prompt = (
            "Formula la especificación completa de Data Science (`01_problem_spec.json`) para esta oportunidad:\n\n"
            f"{json.dumps(payload, indent=2, ensure_ascii=False)}\n\n"
            f"IMPORTANTE: `dnr_id` debe ser exactamente `{entry.id}`."
        )

        spec, _ = self.call_structured(
            tier=CapabilityTier.REASONING,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=ProblemSpecArtifact,
            temperature=0.15,
            max_tokens=8192,
        )

        # Ground dnr_id deterministically
        grounded_spec = spec.model_copy(update={"dnr_id": entry.id})
        artifact_path = self.save_artifact("01_problem_spec.json", grounded_spec)
        return grounded_spec, artifact_path

    def reframe_from_verified_data(
        self,
        *,
        problem_spec: ProblemSpecArtifact,
        data_manifest: DataManifestArtifact,
        alignment_report: DataAlignmentReport,
    ) -> tuple[ProblemSpecArtifact, Path]:
        """Agent 1B: Ground 01_problem_spec.json strictly in the verified grain/columns after Gate 2.5."""
        payload = {
            "original_problem_spec": problem_spec.model_dump(mode="json"),
            "alignment_report": alignment_report.model_dump(mode="json"),
            "verified_files": [
                {
                    "source_name": vf.source_name,
                    "source_url": vf.source_url,
                    "row_count": vf.row_count,
                    "column_names": vf.column_names[:25],
                }
                for vf in data_manifest.verified_files
            ],
        }
        user_prompt = (
            "Gate 2.5 detectó una discrepancia de grano entre el spec inicial y los datos abiertos reales.\n"
            "Re-encuadra honestamente `01_problem_spec.json` al grano real verificado (`detected_grain`):\n\n"
            f"{json.dumps(payload, indent=2, ensure_ascii=False)}\n\n"
            f"IMPORTANTE: conserva exactamente `dnr_id='{problem_spec.dnr_id}'` y "
            f"`project_slug='{problem_spec.project_slug}'`."
        )
        reframed, _ = self.call_structured(
            tier=CapabilityTier.REASONING,
            system_prompt=REFRAME_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=ProblemSpecArtifact,
            temperature=0.1,
            max_tokens=8192,
        )
        grounded = reframed.model_copy(
            update={
                "dnr_id": problem_spec.dnr_id,
                "project_slug": problem_spec.project_slug,
            }
        )
        artifact_path = self.save_artifact("01_problem_spec.json", grounded)
        return grounded, artifact_path
