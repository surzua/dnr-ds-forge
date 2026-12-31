"""Agent 0: ChiefDSEditor — weekly opportunity triage and editorial ranking."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from dnr_ds_forge.agents.base import BaseAgent
from dnr_ds_forge.config import CapabilityTier
from dnr_ds_forge.contracts.dnr_models import DNRHistoryEntry
from dnr_ds_forge.contracts.pipeline_contracts import (
    TriagedCandidate,
    TriageScoreBreakdown,
    WeeklyTriageArtifact,
)
from dnr_ds_forge.tools.http_data_inspector import (
    DataDownloadError,
    extract_http_urls,
    validate_public_url,
)


def probe_candidate_sources(
    candidates: list[DNRHistoryEntry],
    *,
    http_client: httpx.Client | None = None,
    timeout_seconds: float = 4.0,
    max_urls_per_candidate: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    """Lightweight HTTP HEAD/GET pre-probe of candidate `verification_url`s for Agent 0 triage."""
    results: dict[str, list[dict[str, Any]]] = {}
    owns_client = http_client is None

    def _validate_redirect_hook(request: httpx.Request) -> None:
        validate_public_url(str(request.url), resolve_dns=True)

    client = http_client or httpx.Client(
        timeout=timeout_seconds,
        follow_redirects=True,
        headers={"User-Agent": "dnr-ds-forge/0.1 (Triage Pre-Probe)"},
        event_hooks={"request": [_validate_redirect_hook]},
    )
    try:
        for entry in candidates:
            probes: list[dict[str, Any]] = []
            probed_urls: set[str] = set()
            for ds in entry.data_sources:
                raw_candidates = [ds.verification_url, ds.potential_url_or_query]
                extracted_urls: list[str] = []
                for raw in raw_candidates:
                    extracted_urls.extend(extract_http_urls(raw))
                if not extracted_urls:
                    raw_fallback = (ds.verification_url or ds.potential_url_or_query or "").strip()
                    if raw_fallback.startswith(("http://", "https://")):
                        extracted_urls = [raw_fallback]
                for url in extracted_urls:
                    if url in probed_urls:
                        continue
                    probed_urls.add(url)
                    try:
                        validate_public_url(url, resolve_dns=(http_client is None))
                        resp = client.head(url)
                        if resp.status_code in {405, 501}:
                            resp = client.get(url, headers={"Range": "bytes=0-1023"})
                        probes.append(
                            {
                                "source": ds.name,
                                "url": url,
                                "http_status": resp.status_code,
                                "content_type": (resp.headers.get("content-type") or "").split(";")[0].strip(),
                                "reachable": 200 <= resp.status_code < 400,
                            }
                        )
                    except (httpx.HTTPError, httpx.InvalidURL, DataDownloadError, ValueError) as exc:
                        probes.append(
                            {
                                "source": ds.name,
                                "url": url,
                                "http_status": None,
                                "reachable": False,
                                "error": str(exc)[:120],
                            }
                        )
                    if len(probes) >= max_urls_per_candidate:
                        break
                if len(probes) >= max_urls_per_candidate:
                    break
            if probes:
                results[entry.id] = probes
    finally:
        if owns_client:
            client.close()
    return results


class _LLMTriageResponse(BaseModel):
    """Schema requested directly from the LLM (timestamps and counts injected deterministically)."""

    selected_primary_dnr_id: str = Field(
        description="Exact dnr_id from the input list chosen as the Top 1 weekly project."
    )
    ranked_candidates: list[TriagedCandidate] = Field(
        min_length=1,
        description="Evaluated candidates from the input list, including primary, fallbacks, and rejected items.",
    )
    editorial_summary: str = Field(min_length=15)


_NON_TABULAR_SOURCE_RED_FLAGS_RE = re.compile(
    r"(?:"
    r"sint[eé]tic[oa]s?|synthetic|"
    r"pdf\.js|web3\.js|ethers\.js|"
    r"json[- ]?rpc|spl\s+token|solana\s+rpc|ethereum\s+rpc|"
    r"librer[ií]a\s+open\s+source|open[- ]source\s+library|"
    r"corpus\s+de\s+pdfs?\s+de\s+prueba"
    r")",
    re.IGNORECASE,
)

_TABULAR_OPEN_DATA_HINT_RE = re.compile(
    r"\b(?:datos\.gob\.cl|sinim|ine\b|cne\b|sec\b|sinca|open-meteo|era5|owid|our\s+world\s+in\s+data|"
    r"world\s+bank|banco\s+mundial|deis|minsal|mineduc|mindicador|csv|xlsx|parquet|dataset|kaggle|huggingface)\b",
    re.IGNORECASE,
)

_DEVTOOLS_OR_STATIC_PENALTY_RE = re.compile(
    r"\b(?:solana|web3|wallet|pdf\.js|redacci[oó]n\s+de\s+pdf|feriado\s+bancario|apuestas\s+online|"
    r"gu[ií]a\s+est[aá]tica|devtools|rent\s+reclaimer|token\s+account)\b",
    re.IGNORECASE,
)

MAX_LLM_TRIAGE_CANDIDATES = 12


def _prefilter_candidates_for_triage(
    candidates: list[DNRHistoryEntry],
    *,
    max_candidates: int = MAX_LLM_TRIAGE_CANDIDATES,
) -> list[DNRHistoryEntry]:
    """Deterministically cap triage input size so 14-30d windows never exceed free LLM TPM limits."""
    if len(candidates) <= max_candidates:
        return list(candidates)

    def _priority(entry: DNRHistoryEntry) -> tuple[int, int, int, float, str]:
        text = " ".join(
            [
                entry.topic or "",
                entry.category or "",
                " ".join(
                    f"{ds.name} {ds.potential_url_or_query or ''} {ds.verification_url or ''}"
                    for ds in entry.data_sources
                ),
            ]
        )
        not_devtools = 0 if _DEVTOOLS_OR_STATIC_PENALTY_RE.search(text) else 1
        has_tabular_hint = 1 if _TABULAR_OPEN_DATA_HINT_RE.search(text) else 0
        non_calc = 0 if re.search(r"\b(?:calculadora|verificador|gu[ií]a)\b", entry.topic or "", re.I) else 1
        base_score = float(getattr(entry, "virality_score", 0.0) or 0.0)
        return (not_devtools, has_tabular_hint, non_calc, base_score, entry.id)

    return sorted(candidates, key=_priority, reverse=True)[:max_candidates]


def _has_non_tabular_source_red_flags(cand: TriagedCandidate) -> bool:
    """Detect dev/crypto utility candidates citing libraries, synthetic files, or live RPCs instead of tabular datasets."""
    if not cand.candidate_open_data_sources:
        return False
    joined = " | ".join(cand.candidate_open_data_sources)
    return bool(_NON_TABULAR_SOURCE_RED_FLAGS_RE.search(joined))


SYSTEM_PROMPT = """\
Eres el Chief Data Science Editor de un estudio autónomo de portafolio senior en Chile y LATAM (`dnr-ds-forge`).
Tu misión es seleccionar la MEJOR oportunidad semanal proveniente de DNR (Data Newsjacking Radar) para construir un proyecto público de Data Science de nivel senior que maximice posicionamiento profesional ("darme a conocer") e impacto comunitario real.

CRITERIOS DE EVALUACIÓN (escala 0.0 a 10.0 cada uno):
1. `community_impact` (peso 40%): ¿A cuántas personas importa este tema esta semana? ¿Genera conversación genuina en LinkedIn, Reddit (r/chile, r/datascience) o prensa? ¿Responde una pregunta ciudadana o económica concreta?
2. `ds_rigor` (peso 35%): ¿Permite aplicar Data Science real y amplio? (ML supervisado tabular, series de tiempo / forecasting, clustering espacial o comunal, detección de anomalías, inferencia estadística/econométrica o simulación empírica sobre datos reales).
   - REGLA CRÍTICA: Penaliza (`ds_rigor <= 3.5` y `is_pure_rule_calculator = true`) cualquier idea que sea solo una calculadora de reglas fijas sin datos empíricos reales, A MENOS que se pueda transformar genuinamente en un análisis empírico con datos abiertos históricos reales de nuestros conectores.
3. `open_data_viability` (peso 25%): ¿Existen datasets **tabulares históricos descargables reales** (`CSV`, `XLSX`, `JSON` tabular) en nuestros conectores del estudio (`datos.gob.cl`, `mindicador.cl`, `CNE`, `SINIM/INE`, `Open-Meteo ERA5 Chile`, `SINCA MMA`, `World Bank`, `OWID`, `Hugging Face Datasets`, registros públicos chilenos o globales) sin paywall ni datos sintéticos?
   - PENALIZACIÓN CRÍTICA (`open_data_viability <= 2.5`): JAMÁS puntúes alto utilidades de software, ciberseguridad/devops o crypto cuyas "fuentes" sean librerías cliente (`pdf.js`, `Web3.js`), archivos de prueba sintéticos ("corpus sintético"), o llamadas RPC/wallets blockchain en vivo (`Solana JSON-RPC`) sin un dataset tabular abierto descargable. Recuerda: **CERO datos sintéticos**; esas utilidades fallarán el Open Data Gate (`UNVIABLE`).

REGLAS ESTRICTAS:
- Evalúa TODOS los candidatos proporcionados usando ÚNICAMENTE sus `id` exactos en `dnr_id`. Nunca inventes un `dnr_id`.
- `selected_primary_dnr_id` debe ser el `dnr_id` de un candidato con `is_pure_rule_calculator = false`, datos tabulares abiertos reales y el mayor `composite_score`.
- Si un tema ciudadano/económico chileno nace en DNR como "calculadora" o "verificador" de un beneficio o impuesto sectorial (ej. Bono Marzo, exención IVA vivienda, FUAS, contribuciones TGR), **NO lo promuevas como Top 1 si solo existen series macro genéricas de `mindicador.cl` (UF/IPC/TPM/UTM)** — Gate 2.5 lo rechazará automáticamente por falta de datos sectoriales. Prioriza temas que sí tengan datasets tabulares abiertos del mismo dominio (`datos.gob.cl`, `Open-Meteo ERA5 Chile`, `SINCA MMA`, `World Bank`, `OWID`, `CNE`, `SINIM/INE`) o temas genuinamente macroeconómicos (inflación/IPC, TPM, dólar, cobre, IMACEC, desempleo) respaldados por `mindicador.cl`, y propone siempre 2-3 fallbacks viables cuando existan.
- Propón un `proposed_ds_angle` concreto de Data Science (1-2 frases concisas, no una calculadora trivial) y lista posibles fuentes tabulares abiertas concretas en `candidate_open_data_sources`.
- Mantén `rationale`, `risks` y `editorial_summary` concisos (1-2 frases cada uno) y en español claro y directo para que la respuesta JSON completa nunca se trunque.
"""


class ChiefDSEditor(BaseAgent):
    """Agent 0: ranks weekly DNR candidates and produces 00_weekly_triage.json."""

    name = "ChiefDSEditor"
    phase_name = "triage"

    def run(
        self,
        *,
        candidates: list[DNRHistoryEntry],
        window_start_utc: datetime,
        window_end_utc: datetime,
        enable_source_probe: bool = False,
        http_client: httpx.Client | None = None,
    ) -> tuple[WeeklyTriageArtifact, Path]:
        if not candidates:
            raise ValueError("ChiefDSEditor received zero candidates to evaluate.")

        shortlisted = _prefilter_candidates_for_triage(candidates)
        by_id = {entry.id: entry for entry in shortlisted}
        probe_map = (
            probe_candidate_sources(shortlisted, http_client=http_client)
            if enable_source_probe
            else {}
        )
        compact_payload = []
        for entry in shortlisted:
            summary = entry.compact_summary()
            if entry.id in probe_map:
                summary["live_source_probes"] = probe_map[entry.id]
            compact_payload.append(summary)

        user_prompt = (
            f"Ventana analizada (UTC): {window_start_utc.isoformat()} a {window_end_utc.isoformat()}.\n"
            f"Total de candidatos en ventana: {len(candidates)} "
            f"(pre-seleccionados por viabilidad tabular para evaluación: {len(shortlisted)}).\n\n"
            "Evalúa cada candidato y selecciona el Top 1 semanal más fuerte para un proyecto de Data Science "
            "público con datos abiertos reales:\n\n"
            f"{json.dumps(compact_payload, separators=(',', ':'), ensure_ascii=False)}"
        )

        raw_result, _ = self.call_structured(
            tier=CapabilityTier.REASONING,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=_LLMTriageResponse,
            temperature=0.15,
            max_tokens=8192,
        )

        artifact = self._normalize_artifact(
            raw_result=raw_result,
            by_id=by_id,
            window_start_utc=window_start_utc,
            window_end_utc=window_end_utc,
        )
        artifact_path = self.save_artifact("00_weekly_triage.json", artifact)
        return artifact, artifact_path

    def _normalize_artifact(
        self,
        *,
        raw_result: _LLMTriageResponse,
        by_id: dict[str, DNRHistoryEntry],
        window_start_utc: datetime,
        window_end_utc: datetime,
    ) -> WeeklyTriageArtifact:
        """Deterministically ground IDs, URLs, sorting, and fallback queue against real DNR entries."""
        grounded: list[TriagedCandidate] = []
        seen_ids: set[str] = set()

        for cand in raw_result.ranked_candidates:
            if cand.dnr_id not in by_id or cand.dnr_id in seen_ids:
                continue
            seen_ids.add(cand.dnr_id)
            source_entry = by_id[cand.dnr_id]
            updated_scores = cand.scores
            if _has_non_tabular_source_red_flags(cand) and cand.scores.open_data_viability > 2.5:
                updated_scores = TriageScoreBreakdown(
                    community_impact=cand.scores.community_impact,
                    ds_rigor=cand.scores.ds_rigor,
                    open_data_viability=2.5,
                )
            grounded.append(
                cand.model_copy(
                    update={
                        "topic": source_entry.topic,
                        "category": source_entry.category,
                        "trigger_article_url": source_entry.trigger_article_url,
                        "scores": updated_scores,
                    }
                )
            )

        if not grounded:
            raise ValueError(
                "LLM triage response contained no valid dnr_id matching the input candidates."
            )

        # Sort candidates without non-tabular red flags and non-calculators first, then composite_score
        grounded.sort(
            key=lambda c: (
                not _has_non_tabular_source_red_flags(c),
                not c.is_pure_rule_calculator,
                c.scores.composite_score,
            ),
            reverse=True,
        )

        # Prefer LLM's chosen primary if valid, non-calculator, and without non-tabular red flags
        primary: TriagedCandidate | None = None
        for cand in grounded:
            if (
                cand.dnr_id == raw_result.selected_primary_dnr_id
                and not cand.is_pure_rule_calculator
                and not _has_non_tabular_source_red_flags(cand)
            ):
                primary = cand
                break
        if primary is None:
            primary = grounded[0]

        remaining = [c for c in grounded if c.dnr_id != primary.dnr_id]
        eligible_fallbacks = [
            c
            for c in remaining
            if not c.is_pure_rule_calculator and not _has_non_tabular_source_red_flags(c)
        ]
        fallback_limit = self.ctx.settings.forge.triage.fallback_queue_size
        fallback_queue = eligible_fallbacks[:fallback_limit]

        # If every non-calculator candidate was flagged or none remained, backfill with best tabular-sourced candidates
        if not fallback_queue:
            backfill_pool = [
                c
                for c in remaining
                if c.candidate_open_data_sources
                and not _has_non_tabular_source_red_flags(c)
                and c.scores.open_data_viability >= 3.0
            ]
            backfill_pool.sort(
                key=lambda c: (
                    c.scores.open_data_viability,
                    c.scores.community_impact,
                    c.scores.composite_score,
                ),
                reverse=True,
            )
            fallback_queue = backfill_pool[:fallback_limit]

        fallback_ids = {c.dnr_id for c in fallback_queue}
        rejected = [c for c in remaining if c.dnr_id not in fallback_ids]

        return WeeklyTriageArtifact(
            window_start_utc=window_start_utc,
            window_end_utc=window_end_utc,
            total_candidates_reviewed=len(by_id),
            selected_primary=primary,
            fallback_queue=fallback_queue,
            rejected_candidates=rejected,
            editorial_summary=raw_result.editorial_summary,
        )
