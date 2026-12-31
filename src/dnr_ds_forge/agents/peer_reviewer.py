"""Agent 5.5: PeerReviewRefinementAgent — domain-agnostic post-v1 Senior DS critique & refinement."""

from __future__ import annotations

import csv
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from dnr_ds_forge.agents.base import BaseAgent
from dnr_ds_forge.agents.data_scout import DataSearchPlan
from dnr_ds_forge.agents.feature_modeler import is_higher_better_metric
from dnr_ds_forge.config import CapabilityTier
from dnr_ds_forge.contracts.pipeline_contracts import (
    DataManifestArtifact,
    EDAReportArtifact,
    ModelingResultArtifact,
    PeerReviewHypothesis,
    PeerReviewReportArtifact,
    PeerReviewRoundRecord,
    ProblemSpecArtifact,
    ResidualDiagnostics,
    ValidationCardArtifact,
)
from dnr_ds_forge.tools.economic_chile import MINDICADOR_CATALOG, default_mindicador_years

SNAPSHOT_IGNORE_DIRS = frozenset(
    {".venv", "venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".vercel"}
)

PEER_REVIEW_SYSTEM_PROMPT = """\
Eres un Principal Data Scientist realizando una revisión por pares (Peer Review) rigurosa y constructiva sobre un experimento de Data Science ya ejecutado.

TU MISIÓN (AGNÓSTICA AL DOMINIO):
Analiza los resultados empíricos reales, el diagnóstico de residuos (`residual_diagnostics`), las limitaciones reportadas y las fuentes abiertas actuales, y diseña **1 a 2 hipótesis falsables de alto impacto** para mejorar el análisis en esta ronda sin romper el rigor científico.

4 EJES UNIVERSALES QUE PUEDES COMBINAR:
1. `add_open_data` (SIEMPRE PERMITIDO si aporta señal al mismo grano): sugiere fuentes abiertas reales y verificables mediante `extra_data_plan` (`ckan_queries`, `mindicador_indicators`, `owid_queries`, `world_bank_codes`, `hf_queries`) que cubran drivers ausentes mencionados en las limitaciones o en la pregunta ejecutiva. Jamás inventes URLs ni datos sintéticos.
2. `feature_engineering`: si hay regresores no estacionarios (drift temporal fuerte), autocorrelación en residuos (`residual_lag1_autocorr`), estacionalidad o relaciones no lineales, propón transformaciones estrictamente causales (`diff`, `pct_change`, `lag` en `t-1`/`t-12`, `rolling_mean`, `log1p`, ratios de dominio o poda de ruido).
3. `model_benchmark`: propón probar familias de modelos distintas y complementarias en `modeling_hints.candidate_models` (`ridge`, `lasso`, `random_forest`, `hist_gb`, `logistic_regression`, `rf_classifier`, `hist_gb_classifier`, `ols_inference`) y `use_target_lags` cuando sea legítimo para series temporales.
4. `framing_ux`: si la pregunta ejecutiva prometió dimensiones que los datos abiertos no cubren o el análisis descubrió un ángulo más honesto, propón ajustes precisos de enfoque.

GUARDARRAÍLES INQUEBRANTABLES:
- **NO REPITAS HIPÓTESIS:** Revisa `prior_rounds` y jamás repitas una hipótesis o fuente ya probada en rondas anteriores.
- **CERO DATA LEAKAGE:** Jamás sugieras features post-evento, `shift(-k)`, componentes algebraicos contemporáneos del target ni evaluación in-sample.
- **CERO JERGA INTERNA EN COPY PÚBLICO:** En `framing_adjustments` jamás incluyas palabras como `v1`, `v2`, `v3`, `Peer Review`, `Iteración`, `Ronda N`, `Agente N` ni `DS Forge`; el dashboard público debe leerse como una investigación final limpia.
- Si existe una `human_instruction` (del comando `/iterate`), priorízala explícitamente respetando siempre anti-leakage y cero datos sintéticos.
"""


class PeerReviewProposal(BaseModel):
    """Structured plan returned by Agent 5.5 for one Peer Review iteration round."""

    hypotheses: list[PeerReviewHypothesis] = Field(min_length=1, max_length=2)
    extra_data_plan: DataSearchPlan | None = None
    modeling_hints: dict[str, Any] = Field(default_factory=dict)
    framing_adjustments: str | None = None
    commit_summary: str = Field(min_length=10, max_length=120)


def _safe_float(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        val = float(raw)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    n = min(len(xs), len(ys))
    if n < 6:
        return None
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den_x = math.sqrt(sum((xs[i] - mx) ** 2 for i in range(n)))
    den_y = math.sqrt(sum((ys[i] - my) ** 2 for i in range(n)))
    if den_x <= 1e-12 or den_y <= 1e-12:
        return None
    return round(num / (den_x * den_y), 4)


def compute_residual_diagnostics(
    workspace_dir: Path,
    *,
    modeling_result: ModelingResultArtifact,
) -> ResidualDiagnostics:
    """Compute domain-agnostic residual & stationarity diagnostics deterministically from disk."""
    ws = workspace_dir.resolve()
    pred_csv = ws / "data" / "processed" / "predictions.csv"
    clean_csv = ws / "data" / "processed" / "dataset_clean.csv"
    metrics_json = ws / "models" / "modeling_metrics.json"

    target_col = ""
    if metrics_json.is_file():
        try:
            target_col = str(json.loads(metrics_json.read_text(encoding="utf-8")).get("target_column") or "")
        except Exception:
            target_col = ""

    residuals: list[float] = []
    slice_errors: dict[str, list[float]] = {}
    n_oof = 0

    if pred_csv.is_file():
        try:
            with pred_csv.open("r", encoding="utf-8", errors="replace") as fh:
                reader = csv.DictReader(fh)
                cols = list(reader.fieldnames or [])
                rows = list(reader)
            n_oof = len(rows)
            actual_col = next(
                (c for c in cols if c.lower() in {"y_true", "actual", "target", target_col.lower()}),
                None,
            )
            pred_col = next(
                (c for c in cols if c.lower() in {"y_pred", "predicted", "prediction", "pred"}),
                None,
            )
            resid_col = next((c for c in cols if "resid" in c.lower() or "error" in c.lower()), None)
            slice_col = next(
                (
                    c
                    for c in cols
                    if any(
                        tok in c.lower()
                        for tok in ("date", "fecha", "year", "anio", "ano", "region", "comuna", "entity", "pais")
                    )
                ),
                None,
            )

            for row in rows:
                r_val: float | None = None
                if actual_col and pred_col:
                    a = _safe_float(row.get(actual_col))
                    p = _safe_float(row.get(pred_col))
                    if a is not None and p is not None:
                        r_val = a - p
                elif resid_col:
                    r_val = _safe_float(row.get(resid_col))
                if r_val is not None:
                    residuals.append(r_val)
                    if slice_col and row.get(slice_col):
                        raw_slice = str(row[slice_col]).strip()
                        # Bucket ISO dates by year for readable worst-slice diagnosis
                        if len(raw_slice) >= 4 and raw_slice[:4].isdigit() and ("-" in raw_slice or "/" in raw_slice):
                            raw_slice = raw_slice[:4]
                        slice_errors.setdefault(raw_slice, []).append(abs(r_val))
        except Exception:
            pass

    residual_mean: float | None = None
    residual_std: float | None = None
    lag1_autocorr: float | None = None
    outlier_share = 0.0

    if len(residuals) >= 4:
        residual_mean = round(sum(residuals) / len(residuals), 5)
        var = sum((r - residual_mean) ** 2 for r in residuals) / max(1, len(residuals) - 1)
        residual_std = round(math.sqrt(var), 5)
        lag1_autocorr = _pearson_corr(residuals[:-1], residuals[1:])
        sorted_r = sorted(residuals)
        q1 = sorted_r[len(sorted_r) // 4]
        q3 = sorted_r[(3 * len(sorted_r)) // 4]
        iqr = max(q3 - q1, 1e-9)
        low_cut, high_cut = q1 - 3.0 * iqr, q3 + 3.0 * iqr
        outlier_share = round(
            sum(1 for r in residuals if r < low_cut or r > high_cut) / len(residuals), 4
        )

    worst_slice_summary: str | None = None
    if slice_errors:
        ranked_slices = [
            (key, sum(errs) / len(errs), len(errs))
            for key, errs in slice_errors.items()
            if len(errs) >= 2
        ]
        if ranked_slices:
            ranked_slices.sort(key=lambda item: item[1], reverse=True)
            top = ranked_slices[0]
            worst_slice_summary = f"Slice '{top[0]}' has highest mean |error|={top[1]:.4f} (n={top[2]})"

    # Detect non-stationary / strongly trending numeric features when a temporal structure exists
    non_stationary_features: list[str] = []
    if clean_csv.is_file() and modeling_result.split_strategy in {"temporal", "descriptive_inference"}:
        try:
            with clean_csv.open("r", encoding="utf-8", errors="replace") as fh:
                reader = csv.DictReader(fh)
                cols = list(reader.fieldnames or [])
                rows = list(reader)
            has_time_col = any(
                any(tok in c.lower() for tok in ("date", "fecha", "year", "anio", "ano", "period", "mes"))
                for c in cols
            )
            if has_time_col and len(rows) >= 20:
                idx_series = [float(i) for i in range(len(rows))]
                for col in cols:
                    if col == target_col or any(
                        tok in col.lower()
                        for tok in ("date", "fecha", "year", "anio", "ano", "period", "id", "codigo", "cut")
                    ):
                        continue
                    vals: list[float] = []
                    idxs: list[float] = []
                    for i, row in enumerate(rows):
                        v = _safe_float(row.get(col))
                        if v is not None:
                            vals.append(v)
                            idxs.append(idx_series[i])
                    if len(vals) >= 20:
                        corr = _pearson_corr(idxs, vals)
                        if corr is not None and abs(corr) >= 0.70:
                            non_stationary_features.append(col)
        except Exception:
            pass

    return ResidualDiagnostics(
        n_oof=n_oof,
        residual_mean=residual_mean,
        residual_std=residual_std,
        residual_lag1_autocorr=lag1_autocorr,
        outlier_share_3iqr=outlier_share,
        worst_slice_summary=worst_slice_summary,
        non_stationary_features=non_stationary_features[:10],
    )


def evaluate_peer_review_outcome(
    *,
    before: ModelingResultArtifact,
    after: ModelingResultArtifact,
    leakage_audit_passed: bool,
    ux_audit_passed: bool,
    added_data_files: list[str],
    min_improvement: float = 0.005,
) -> tuple[Literal["IMPROVED_AND_KEPT", "HONEST_NULL_DOCUMENTED", "REVERTED"], str]:
    """Deterministically decide whether a Peer Review round should be kept, documented as null, or reverted."""
    if not leakage_audit_passed:
        return "REVERTED", "Reverted: candidate iteration failed Agent 5 anti-leakage / integrity audit."
    if not ux_audit_passed:
        return "REVERTED", "Reverted: candidate iteration failed Agent 7 UX / zero-jargon audit."

    metric_name = (
        after.comparisons[0].primary_metric_name
        if after.comparisons
        else (before.comparisons[0].primary_metric_name if before.comparisons else "MAE")
    )
    higher_is_better = is_higher_better_metric(metric_name)

    before_val = float(before.best_model_metric_value)
    after_val = float(after.best_model_metric_value)
    delta = (after_val - before_val) if higher_is_better else (before_val - after_val)
    denom = max(abs(before_val), 1e-6)
    rel_gain = delta / denom

    flipped_to_beat_baseline = bool(after.beats_baseline and not before.beats_baseline)
    lost_baseline_win = bool(before.beats_baseline and not after.beats_baseline)

    if lost_baseline_win:
        return (
            "HONEST_NULL_DOCUMENTED",
            f"Candidate ({after.best_model_name}={after_val:.4f}) lost baseline advantage vs prior "
            f"({before.best_model_name}={before_val:.4f}); kept prior model and documented ablation.",
        )

    if flipped_to_beat_baseline:
        return (
            "IMPROVED_AND_KEPT",
            f"Promoted: {after.best_model_name} ({metric_name}={after_val:.4f}) now beats the honest "
            f"baseline ({after.baseline_metric_value:.4f}), reversing prior non-beating result ({before_val:.4f}).",
        )

    if rel_gain >= min_improvement:
        return (
            "IMPROVED_AND_KEPT",
            f"Promoted: {after.best_model_name} improved {metric_name} from {before_val:.4f} to "
            f"{after_val:.4f} ({rel_gain * 100:+.2f}% relative improvement) with clean leakage & UX audits.",
        )

    if added_data_files and rel_gain >= -0.01:
        return (
            "IMPROVED_AND_KEPT",
            f"Promoted: enriched dataset with {len(added_data_files)} verified open-data source(s) "
            f"({', '.join(added_data_files[:3])}) while preserving out-of-sample {metric_name} "
            f"({before_val:.4f} -> {after_val:.4f}).",
        )

    return (
        "HONEST_NULL_DOCUMENTED",
        f"Honest null result: {after.best_model_name} ({metric_name}={after_val:.4f}) did not meaningfully "
        f"improve over {before.best_model_name} ({before_val:.4f}, delta={rel_gain * 100:+.2f}%); "
        "kept prior best model and logged ablation in docs/EXPERIMENTS.md.",
    )


def snapshot_workspace(workspace_dir: Path) -> Path:
    """Create a lightweight temporary backup of workspace files (excluding `.venv` & `.git`)."""
    ws = workspace_dir.resolve()
    snap_dir = Path(tempfile.mkdtemp(prefix=f"dsforge_snap_{ws.name}_"))

    def _ignore(_dir: str, entries: list[str]) -> set[str]:
        return {name for name in entries if name in SNAPSHOT_IGNORE_DIRS}

    shutil.copytree(ws, snap_dir / "ws", dirs_exist_ok=True, ignore=_ignore)
    return snap_dir


def restore_workspace_snapshot(workspace_dir: Path, snapshot_dir: Path) -> None:
    """Restore workspace files from a snapshot while preserving `.venv` and `.git`."""
    ws = workspace_dir.resolve()
    src = snapshot_dir / "ws"
    if not src.is_dir():
        return

    for item in list(ws.iterdir()):
        if item.name in SNAPSHOT_IGNORE_DIRS:
            continue
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            item.unlink(missing_ok=True)

    for item in src.iterdir():
        dest = ws / item.name
        if item.is_dir():
            shutil.copytree(item, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dest)


def cleanup_workspace_snapshot(snapshot_dir: Path) -> None:
    """Remove temporary snapshot directory safely."""
    shutil.rmtree(snapshot_dir, ignore_errors=True)


def render_experiments_markdown(
    *,
    problem_spec: ProblemSpecArtifact,
    report: PeerReviewReportArtifact,
) -> str:
    """Render `docs/EXPERIMENTS.md` tracing the initial baseline and all Peer Review rounds."""
    lines = [
        f"# Registro de Experimentos y Ablación — {problem_spec.title}",
        "",
        "Este documento registra la evolución técnica completa del proyecto (hipótesis, fuentes abiertas agregadas, métricas fuera de muestra y decisiones de promoción o descarte) siguiendo un protocolo de validación congelado y cero fuga de datos.",
        "",
        "## Resumen de Rondas de Peer Review",
        "",
        "| Ronda | Disparador | Hipótesis Principal | Fuentes Agregadas | Métrica Antes → Después | Supera Baseline | Auditoría Leakage & UX | Resultado |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for rd in report.rounds:
        trigger = ", ".join(rd.triggered_by) or "automatic"
        hyp_text = rd.hypotheses[0].hypothesis[:95] if rd.hypotheses else "—"
        added = ", ".join(rd.added_data_files) if rd.added_data_files else "—"
        after_txt = (
            f"{rd.after_best_metric_value:.4f} ({rd.after_best_model_name})"
            if rd.after_best_metric_value is not None
            else "N/A"
        )
        metric_col = (
            f"{rd.before_metric_name}: {rd.before_best_metric_value:.4f} → {after_txt}"
        )
        beats = (
            "Sí"
            if rd.after_beats_baseline
            else ("No" if rd.after_beats_baseline is False else "—")
        )
        audits = f"Leakage={'OK' if rd.leakage_audit_passed else 'FAIL'}, UX={'OK' if rd.ux_audit_passed else 'FAIL'}"
        lines.append(
            f"| {rd.round_number} | `{trigger}` | {hyp_text} | {added} | {metric_col} | {beats} | {audits} | `{rd.outcome}` |"
        )

    lines.append("")
    for rd in report.rounds:
        lines.extend(
            [
                f"### Ronda {rd.round_number} (`{rd.outcome}`)",
                "",
                f"- **Disparador:** {', '.join(rd.triggered_by) or 'automatic'}",
            ]
        )
        if rd.human_instruction:
            lines.append(f"- **Instrucción humana (`/iterate`):** {rd.human_instruction}")
        if rd.added_data_files:
            lines.append(f"- **Fuentes abiertas verificadas agregadas:** {', '.join(rd.added_data_files)}")
        lines.append(f"- **Decisión:** {rd.decision_rationale}")
        if rd.commit_sha:
            lines.append(f"- **Commit Git:** `{rd.commit_sha[:10]}`")
        for h in rd.hypotheses:
            lines.append(f"- **[{h.id} · `{h.axis}`]** Diagnóstico: {h.diagnosis} | Hipótesis: {h.hypothesis}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


class PeerReviewRefinementAgent(BaseAgent):
    """Agent 5.5: Domain-agnostic Senior DS Peer Reviewer proposing falsifiable refinements."""

    name = "PeerReviewRefinementAgent"
    phase_name = "peer_review"

    def propose_round(
        self,
        *,
        problem_spec: ProblemSpecArtifact,
        data_manifest: DataManifestArtifact,
        eda_report: EDAReportArtifact,
        modeling_result: ModelingResultArtifact,
        validation_card: ValidationCardArtifact,
        residual_diagnostics: ResidualDiagnostics,
        round_number: int,
        triggered_by: list[str],
        prior_rounds: list[PeerReviewRoundRecord] | None = None,
        human_instruction: str | None = None,
        allow_new_data_fetch: bool = True,
    ) -> PeerReviewProposal:
        """Analyze current experiment results and propose 1-2 falsifiable improvement hypotheses."""
        prior_summary = [
            {
                "round_number": r.round_number,
                "outcome": r.outcome,
                "added_data_files": r.added_data_files,
                "hypotheses": [
                    {"id": h.id, "axis": h.axis, "hypothesis": h.hypothesis} for h in r.hypotheses
                ],
                "rationale": r.decision_rationale,
            }
            for r in (prior_rounds or [])
        ]

        payload: dict[str, Any] = {
            "round_number": round_number,
            "triggered_by": triggered_by,
            "allow_new_data_fetch": allow_new_data_fetch,
            "human_instruction": human_instruction,
            "problem_spec": {
                "project_slug": problem_spec.project_slug,
                "title": problem_spec.title,
                "executive_question": problem_spec.executive_question,
                "ds_task_family": problem_spec.ds_task_family.value,
                "primary_ds_metric": problem_spec.primary_ds_metric,
                "split_strategy": problem_spec.recommended_split_strategy,
                "data_requirements": problem_spec.data_requirements[:6],
            },
            "current_verified_files": [
                {
                    "file": Path(vf.local_path).name,
                    "source_name": vf.source_name,
                    "rows": vf.row_count,
                    "columns": vf.column_names[:15],
                }
                for vf in data_manifest.verified_files
            ],
            "eda_summary": {
                "row_count_clean": eda_report.row_count_clean,
                "column_count": eda_report.column_count,
                "temporal_coverage": eda_report.temporal_coverage,
                "preliminary_findings": eda_report.preliminary_findings[:4],
            },
            "current_modeling": {
                "split_strategy": modeling_result.split_strategy,
                "baseline_metric_value": modeling_result.baseline_metric_value,
                "best_model_name": modeling_result.best_model_name,
                "best_model_metric_value": modeling_result.best_model_metric_value,
                "beats_baseline": modeling_result.beats_baseline,
                "comparisons": [c.model_dump(mode="json") for c in modeling_result.comparisons],
                "top_features": modeling_result.top_features_or_shap[:8],
            },
            "validation_limitations": validation_card.limitations[:6],
            "baseline_comparison_summary": validation_card.baseline_comparison_summary,
            "residual_diagnostics": residual_diagnostics.model_dump(mode="json"),
            "available_open_data_connectors": {
                "mindicador_codes": sorted(MINDICADOR_CATALOG.keys()),
                "mindicador_default_years": default_mindicador_years(span=10),
                "portals": ["datos.gob.cl (ckan_queries)", "mindicador.cl", "owid_queries", "world_bank_codes", "hf_queries"],
            },
            "prior_rounds": prior_summary,
        }

        user_prompt = (
            f"Realiza la revisión por pares de la Ronda {round_number} y propón 1 a 2 hipótesis concretas "
            "y falsables para mejorar este experimento sin introducir data leakage:\n\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )

        proposal, _ = self.call_structured(
            tier=CapabilityTier.REASONING,
            system_prompt=PEER_REVIEW_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=PeerReviewProposal,
            temperature=0.2,
            max_tokens=2048,
        )
        if not allow_new_data_fetch:
            proposal.extra_data_plan = None
        return proposal

    def save_report(
        self,
        *,
        workspace_dir: Path,
        problem_spec: ProblemSpecArtifact,
        report: PeerReviewReportArtifact,
    ) -> Path:
        """Persist `05b_peer_review.json` in artifacts + workspace and render `docs/EXPERIMENTS.md`."""
        ws = workspace_dir.resolve()
        docs_dir = ws / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)
        exp_md = render_experiments_markdown(problem_spec=problem_spec, report=report)
        (docs_dir / "EXPERIMENTS.md").write_text(exp_md, encoding="utf-8")

        models_dir = ws / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        (models_dir / "05b_peer_review.json").write_text(
            report.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return self.save_artifact("05b_peer_review.json", report)
