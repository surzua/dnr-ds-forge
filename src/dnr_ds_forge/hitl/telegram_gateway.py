"""Bidirectional Telegram HITL gateway with strict chat-ID authorization and HTML cards."""

from __future__ import annotations

import contextlib
import html
import json
import logging
import os
import re
import tempfile
import time
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from dnr_ds_forge.contracts.pipeline_contracts import (
    DataManifestArtifact,
    DeploymentCardArtifact,
    ModelingResultArtifact,
    ProblemSpecArtifact,
    ValidationCardArtifact,
)
from dnr_ds_forge.contracts.run_state import RunCheckpoint

logger = logging.getLogger(__name__)

TELEGRAM_API_BASE = "https://api.telegram.org"
TELEGRAM_MAX_MESSAGE_CHARS = 4000
TELEGRAM_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
TELEGRAM_MAX_RETRY_AFTER_SECONDS = 15.0
ENV_KEY_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
RUN_ID_TOKEN_RE = re.compile(r"^run_[A-Za-z0-9_-]+$")


class TelegramGatewayError(RuntimeError):
    """Raised when a Telegram Bot API call fails."""


class TelegramCommandType(StrEnum):
    """Supported bidirectional HITL commands from the authorized operator chat."""

    STATUS = "status"
    KEY = "key"
    SKIP = "skip"
    REVISE = "revise"
    ITERATE = "iterate"
    APPROVE = "approve"
    DISCARD = "discard"
    HELP = "help"


class TelegramCommand(BaseModel):
    """Validated command parsed from an authorized Telegram message."""

    command: TelegramCommandType
    update_id: int
    chat_id: str
    run_id: str | None = None
    key_name: str | None = None
    key_value: str | None = None
    instruction: str | None = None

    def safe_repr(self) -> str:
        """Return a log-safe string that never exposes secret values from `/key`."""
        if self.command == TelegramCommandType.KEY:
            return f"/key {self.key_name}=***REDACTED*** (update_id={self.update_id})"
        if self.command == TelegramCommandType.REVISE:
            snippet = (self.instruction or "")[:80]
            return f"/revise {snippet!r} (update_id={self.update_id})"
        if self.command == TelegramCommandType.ITERATE:
            snippet = (self.instruction or "")[:80]
            return f"/iterate {snippet!r} (update_id={self.update_id})"
        suffix = f" {self.run_id}" if self.run_id else ""
        return f"/{self.command.value}{suffix} (update_id={self.update_id})"


def parse_telegram_command(
    text: str,
    *,
    update_id: int,
    chat_id: str,
) -> TelegramCommand | None:
    """Parse and strictly validate a Telegram command string.

    Returns ``None`` for ordinary non-command chat text.
    Raises ``ValueError`` with a user-safe usage message if a known command is malformed.
    """
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None

    parts = stripped.split(maxsplit=1)
    head = parts[0]
    remainder = parts[1].strip() if len(parts) > 1 else ""

    # Strip optional @BotUsername suffix (e.g., /approve@dnr_ds_forge_bot)
    cmd_token = head[1:].split("@", 1)[0].strip().lower()

    if cmd_token in {"help", "start"}:
        return TelegramCommand(
            command=TelegramCommandType.HELP,
            update_id=update_id,
            chat_id=chat_id,
        )

    if cmd_token in {"status", "skip", "approve", "discard"}:
        run_id: str | None = None
        if remainder:
            first = remainder.split()[0].strip()
            if not RUN_ID_TOKEN_RE.match(first):
                raise ValueError(
                    f"Uso: <code>/{cmd_token}</code> o <code>/{cmd_token} run_YYYYMMDD_...</code>"
                )
            run_id = first
        return TelegramCommand(
            command=TelegramCommandType(cmd_token),
            update_id=update_id,
            chat_id=chat_id,
            run_id=run_id,
        )

    if cmd_token == "key":
        if "=" not in remainder:
            raise ValueError(
                "Formato inválido para <code>/key</code>. Usa: <code>/key NOMBRE_VARIABLE=VALOR</code>"
            )
        raw_name, raw_value = remainder.split("=", 1)
        key_name = raw_name.strip().upper()
        key_value = raw_value.strip()
        if (
            len(key_value) >= 2
            and key_value[0] == key_value[-1]
            and key_value[0] in {'"', "'"}
        ):
            key_value = key_value[1:-1].strip()
        if not ENV_KEY_NAME_RE.match(key_name):
            raise ValueError(
                "Nombre de variable inválido en <code>/key</code>. "
                "Debe usar solo mayúsculas, números y guiones bajos (ej. <code>CM_API_KEY</code>)."
            )
        if not key_value or "\n" in key_value or "\r" in key_value:
            raise ValueError(
                f"El valor para <code>{html.escape(key_name)}</code> no puede estar vacío ni tener saltos de línea."
            )
        return TelegramCommand(
            command=TelegramCommandType.KEY,
            update_id=update_id,
            chat_id=chat_id,
            key_name=key_name,
            key_value=key_value,
        )

    if cmd_token in {"revise", "iterate"}:
        if not remainder:
            example = (
                "/revise destaca las 5 comunas con más cortes en el gráfico principal"
                if cmd_token == "revise"
                else "/iterate agrega TPM e IMACEC y prueba rezagos estacionales"
            )
            raise ValueError(
                f"Uso: <code>/{cmd_token} &lt;instrucción concreta&gt;</code> "
                f"(ej. <code>{example}</code>)."
            )
        run_id_opt: str | None = None
        instruction = remainder
        rev_parts = remainder.split(maxsplit=1)
        if len(rev_parts) == 2 and RUN_ID_TOKEN_RE.match(rev_parts[0]):
            run_id_opt = rev_parts[0]
            instruction = rev_parts[1].strip()
        if not instruction:
            raise ValueError(
                f"Debes incluir una instrucción después del run_id en <code>/{cmd_token}</code>."
            )
        return TelegramCommand(
            command=TelegramCommandType(cmd_token),
            update_id=update_id,
            chat_id=chat_id,
            run_id=run_id_opt,
            instruction=instruction,
        )

    # Ignore unrecognized slash commands gracefully (do not crash polling)
    return None


_HTML_TRACKED_TAGS = ("pre", "code", "b", "i")
_HTML_TAG_TOKEN_RE = re.compile(r"<(/?)(pre|code|b|i)(?:\s[^>]*)?>", re.IGNORECASE)


def _balance_html_chunks(raw_chunks: list[str]) -> list[str]:
    """Close any unclosed `<pre>/<code>/<b>/<i>` tags at chunk end and reopen on next chunk."""
    balanced: list[str] = []
    carry_open: list[str] = []
    for raw in raw_chunks:
        prefix = "".join(f"<{tag}>" for tag in carry_open)
        text = prefix + raw
        stack = list(carry_open)
        for match in _HTML_TAG_TOKEN_RE.finditer(raw):
            is_close = bool(match.group(1))
            tag = match.group(2).lower()
            if not is_close:
                stack.append(tag)
            elif tag in stack:
                # Pop last matching open tag
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx] == tag:
                        stack.pop(idx)
                        break
        suffix = "".join(f"</{tag}>" for tag in reversed(stack))
        balanced.append(text + suffix)
        carry_open = stack
    return balanced


def _split_html_message(text: str, max_chars: int = TELEGRAM_MAX_MESSAGE_CHARS) -> list[str]:
    """Split a long Telegram HTML message along boundaries while keeping `<pre>/<code>/<b>` balanced."""
    if len(text) <= max_chars:
        return [text]

    # Reserve headroom for closing/reopening balanced tags (e.g. `</pre>` + `<pre>`)
    effective_limit = max(200, max_chars - 64)
    raw_chunks: list[str] = []
    remaining = text
    while len(remaining) > effective_limit:
        split_at = remaining.rfind("\n\n", 0, effective_limit)
        if split_at == -1 or split_at < effective_limit // 3:
            split_at = remaining.rfind("\n", 0, effective_limit)
        if split_at == -1 or split_at < effective_limit // 3:
            split_at = effective_limit
        raw_chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip("\n")
    if remaining:
        raw_chunks.append(remaining)
    return _balance_html_chunks(raw_chunks)


def _e(value: Any) -> str:
    """HTML-escape any value safely for Telegram parse_mode='HTML'."""
    return html.escape("" if value is None else str(value), quote=True)


def _truncate(text: str, limit: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rstrip() + "…"


# =============================================================================
# Executive HTML Card Formatters
# =============================================================================


def format_help_message() -> str:
    """Return a concise HTML reference of supported operator commands."""
    return (
        "🤖 <b>dnr-ds-forge — Comandos HITL</b>\n\n"
        "• <code>/status</code> — Estado de la corrida activa (fase, tema, tokens)\n"
        "• <code>/key NOMBRE=VALOR</code> — Inyecta una credencial pedida y reanuda Data Scout\n"
        "• <code>/skip</code> — Descarta el candidato bloqueado y pasa al Fallback #2/#3\n"
        "• <code>/revise &lt;instrucción&gt;</code> — Aplica feedback editorial/UX con Agente 6 + Agente 7 y actualiza el preview\n"
        "• <code>/iterate &lt;instrucción&gt;</code> — Ejecuta una ronda extra de Peer Review DS (datos/features/modelos + UX) y commitea al preview\n"
        "• <code>/approve</code> — Publica Repo GitHub + App en producción y marca <code>published</code> en DNR\n"
        "• <code>/discard</code> — Descarta la corrida sin exponer nada público"
    )


def format_status_card(
    checkpoint: RunCheckpoint,
    deployment_card: DeploymentCardArtifact | None = None,
) -> str:
    """Format a compact status card for `/status`."""
    completed = ", ".join(p.value for p in checkpoint.completed_phases) or "ninguna"
    lines = [
        "📡 <b>dnr-ds-forge — Estado de Corrida</b>",
        "",
        f"• <b>Run ID:</b> <code>{_e(checkpoint.run_id)}</code>",
        f"• <b>Estado:</b> <code>{_e(checkpoint.status.value)}</code>",
        f"• <b>Fase actual:</b> <code>{_e(checkpoint.current_phase.value)}</code>",
        f"• <b>Proyecto:</b> <code>{_e(checkpoint.project_slug or 'pendiente')}</code>",
        f"• <b>DNR ID:</b> <code>{_e(checkpoint.active_dnr_id or 'pendiente')}</code>",
        f"• <b>Tokens usados:</b> {checkpoint.tokens_used:,}",
        f"• <b>Fases completadas:</b> {_e(completed)}",
    ]
    if checkpoint.fallback_dnr_ids:
        lines.append(f"• <b>Cola fallback:</b> <code>{_e(', '.join(checkpoint.fallback_dnr_ids))}</code>")
    if deployment_card:
        if deployment_card.public_app_url:
            lines.append(f"• <b>App pública:</b> {_e(deployment_card.public_app_url)}")
        elif deployment_card.preview_app_url:
            lines.append(f"• <b>Preview privado:</b> {_e(deployment_card.preview_app_url)}")
        if deployment_card.public_github_url:
            lines.append(f"• <b>GitHub público:</b> {_e(deployment_card.public_github_url)}")
        elif deployment_card.private_github_url:
            lines.append(f"• <b>GitHub privado:</b> {_e(deployment_card.private_github_url)}")
    if checkpoint.pending_human_prompt:
        lines.extend(["", f"<b>Pendiente:</b>\n{_e(_truncate(checkpoint.pending_human_prompt, 500))}"])
    if checkpoint.last_error:
        lines.extend(["", f"⚠️ <b>Último error:</b> {_e(_truncate(checkpoint.last_error, 400))}"])
    return "\n".join(lines)


def format_waiting_input_card(
    checkpoint: RunCheckpoint,
    problem_spec: ProblemSpecArtifact | None,
    data_manifest: DataManifestArtifact | None,
) -> str:
    """Format the Telegram alert when Phase 2 pauses in WAITING_HUMAN_INPUT."""
    req = data_manifest.human_input_request if data_manifest else None
    title = problem_spec.title if problem_spec else (checkpoint.project_slug or checkpoint.run_id)
    lines = [
        "⏸️ <b>dnr-ds-forge — Pausa en Data Scout (Input Requerido)</b>",
        "",
        f"<b>Proyecto:</b> {_e(title)}",
        f"<b>Run ID:</b> <code>{_e(checkpoint.run_id)}</code> | <b>DNR ID:</b> <code>{_e(checkpoint.active_dnr_id or 'N/A')}</code>",
    ]
    if req:
        lines.extend(
            [
                f"<b>Fuente:</b> {_e(req.provider_name)}",
                f"<b>Variable requerida:</b> <code>{_e(req.credential_env_var)}</code>",
                f"<b>Motivo:</b> {_e(req.reason)}",
                f"<b>Instrucciones:</b> {_e(req.instructions)}",
            ]
        )
    elif checkpoint.pending_human_prompt:
        lines.append(f"<b>Detalle:</b> {_e(checkpoint.pending_human_prompt)}")

    lines.extend(["", "<b>Opciones (0 recursos consumidos en espera):</b>"])
    if req:
        lines.append(f"• Enviar credencial: <code>/key {_e(req.credential_env_var)}=TU_VALOR</code>")
    else:
        lines.append("• Enviar credencial: <code>/key NOMBRE=VALOR</code>")
    if checkpoint.fallback_dnr_ids:
        lines.append(
            f"• Saltar al Candidato #2 (<code>{_e(checkpoint.fallback_dnr_ids[0])}</code>): <code>/skip</code>"
        )
    lines.append("• Descartar corrida: <code>/discard</code>")
    return "\n".join(lines)


def format_no_viable_data_card(
    checkpoint: RunCheckpoint,
    *,
    attempted_dnr_ids: list[str],
    reason: str,
) -> str:
    """Format a clean informational Telegram card when all candidates fail Open Data / Gate 2.5."""
    attempted_txt = ", ".join(f"<code>{_e(i)}</code>" for i in attempted_dnr_ids[:6]) or "ninguno"
    lines = [
        "🛡️ <b>dnr-ds-forge — Sin Publicación Esta Semana (Guardarraíl de Datos Reales)</b>",
        "",
        f"• <b>Run ID:</b> <code>{_e(checkpoint.run_id)}</code>",
        f"• <b>Ventana evaluada:</b> {checkpoint.window_days} días | <b>Tokens:</b> {checkpoint.tokens_used:,}",
        f"• <b>Candidatos descartados por falta de datos alineados:</b> {attempted_txt}",
        f"• <b>Motivo:</b> {_e(_truncate(reason, 420))}",
        "",
        "✅ <i>Cero datos sintéticos y cero 'Frankenstein analíticos' publicados. "
        "Puedes reintentar con una ventana mayor (ej. <code>window_days=30</code>) o sumar un tema con CSV abierto en DNR.</i>",
    ]
    return "\n".join(lines)


def format_approval_card(
    checkpoint: RunCheckpoint,
    problem_spec: ProblemSpecArtifact | None,
    modeling_result: ModelingResultArtifact | None,
    validation_card: ValidationCardArtifact | None,
    deployment_card: DeploymentCardArtifact,
) -> str:
    """Format the Monday-morning executive approval card with metrics, links, and LAUNCH_KIT."""
    title = problem_spec.title if problem_spec else deployment_card.project_slug
    passed_gates = sum(1 for g in deployment_card.quality_gates if g.passed)
    total_gates = len(deployment_card.quality_gates) or 4
    platform_label = (
        "Hugging Face Spaces (Streamlit)"
        if deployment_card.target_platform == "hf_spaces"
        else "Vercel (Web Precomputada)"
    )

    lines = [
        "🚀 <b>dnr-ds-forge — Preview Listo para Aprobación</b>",
        "",
        f"<b>{_e(title)}</b>",
        f"• <b>Slug:</b> <code>{_e(deployment_card.project_slug)}</code> | <b>DNR:</b> <code>{_e(deployment_card.dnr_id)}</code>",
        f"• <b>Run ID:</b> <code>{_e(checkpoint.run_id)}</code> | <b>Tokens:</b> {checkpoint.tokens_used:,}",
        f"• <b>Quality Gates:</b> ✅ {passed_gates}/{total_gates} en verde",
    ]

    if deployment_card.ux_review_passed is not None:
        ux_icon = "✅" if deployment_card.ux_review_passed else "⚠️"
        score_txt = f"{deployment_card.ux_score:.1f}/10" if deployment_card.ux_score is not None else "N/A"
        lines.append(f"• <b>Auditoría UX (Agente 7):</b> {ux_icon} {score_txt}")

    if deployment_card.peer_review_rounds > 0:
        pr_icon = "✅" if deployment_card.peer_review_improved else "📝"
        pr_status = (
            "mejora promovida"
            if deployment_card.peer_review_improved
            else "ablación documentada en docs/EXPERIMENTS.md"
        )
        lines.append(
            f"• <b>Peer Review DS (Agente 5.5):</b> {pr_icon} "
            f"{deployment_card.peer_review_rounds} ronda(s) · {pr_status}"
        )

    if deployment_card.ci_passed is not None:
        ci_icon = "✅" if deployment_card.ci_passed else "❌"
        fix_note = (
            f" ({deployment_card.ci_fix_attempts} auto-fix)"
            if deployment_card.ci_fix_attempts
            else ""
        )
        ci_label = f"{ci_icon} {_e((deployment_card.ci_conclusion or 'checked').upper())}{fix_note}"
        if deployment_card.ci_run_url:
            lines.append(
                f"• <b>GitHub Actions CI (Agente 8):</b> "
                f"<a href=\"{_e(deployment_card.ci_run_url)}\">{ci_label}</a>"
            )
        else:
            lines.append(f"• <b>GitHub Actions CI (Agente 8):</b> {ci_label}")

    if modeling_result:
        primary_metric = (
            modeling_result.comparisons[0].primary_metric_name
            if modeling_result.comparisons
            else "metric"
        )
        lines.extend(
            [
                "",
                "<b>📊 Rigor DS &amp; Métricas Reales</b>",
                f"• <b>Split:</b> <code>{_e(modeling_result.split_strategy)}</code>",
                f"• <b>Baseline ({_e(primary_metric)}):</b> <code>{modeling_result.baseline_metric_value:.4f}</code>",
                f"• <b>Mejor modelo ({_e(modeling_result.best_model_name)}):</b> <code>{modeling_result.best_model_metric_value:.4f}</code>",
            ]
        )

    if validation_card:
        lines.append(
            f"• <b>Impacto ciudadano:</b> {_e(_truncate(validation_card.citizen_impact_translation, 260))}"
        )

    lines.extend(["", "<b>🔗 Links Privados / Preview</b>"])
    if deployment_card.private_github_url:
        lines.append(
            f"• <b>GitHub (privado):</b> <a href=\"{_e(deployment_card.private_github_url)}\">{_e(deployment_card.private_github_url)}</a>"
        )
    if deployment_card.preview_app_url:
        lines.append(
            f"• <b>Preview ({_e(platform_label)}):</b> <a href=\"{_e(deployment_card.preview_app_url)}\">{_e(deployment_card.preview_app_url)}</a>"
        )

    if deployment_card.linkedin_draft:
        lines.extend(
            [
                "",
                "<b>📝 Extracto LAUNCH_KIT (LinkedIn)</b>",
                f"<pre>{_e(_truncate(deployment_card.linkedin_draft, 700))}</pre>",
            ]
        )

    lines.extend(
        [
            "",
            "<b>⚡ Acciones disponibles:</b>",
            "• <code>/approve</code> — Pasa Repo y App a <b>Público</b> + marca <code>published</code> en DNR",
            "• <code>/iterate &lt;instrucción&gt;</code> — Ronda extra de Peer Review DS (nuevos datos/features/modelos + UX)",
            "• <code>/revise &lt;instrucción&gt;</code> — Ajusta la app/README con Agente 6 y actualiza el preview",
            "• <code>/discard</code> — Archiva sin publicar nada",
        ]
    )
    return "\n".join(lines)


def format_published_card(
    checkpoint: RunCheckpoint,
    deployment_card: DeploymentCardArtifact,
    dnr_sync_summary: str,
) -> str:
    """Format the final confirmation message sent after `/approve` succeeds."""
    pub_github = deployment_card.public_github_url or deployment_card.private_github_url or "N/A"
    pub_app = deployment_card.public_app_url or deployment_card.preview_app_url or "N/A"

    lines = [
        "✅ <b>dnr-ds-forge — Proyecto Publicado Oficialmente</b>",
        "",
        f"• <b>Proyecto:</b> <code>{_e(deployment_card.project_slug)}</code>",
        f"• <b>DNR ID:</b> <code>{_e(deployment_card.dnr_id)}</code>",
        f"• <b>GitHub (público):</b> <a href=\"{_e(pub_github)}\">{_e(pub_github)}</a>",
        f"• <b>App en vivo:</b> <a href=\"{_e(pub_app)}\">{_e(pub_app)}</a>",
        f"• <b>Ciclo DNR:</b> {_e(dnr_sync_summary)}",
    ]

    if deployment_card.linkedin_draft:
        lines.extend(
            [
                "",
                "<b>💼 LinkedIn (listo para copiar):</b>",
                f"<pre>{_e(_truncate(deployment_card.linkedin_draft, 1100))}</pre>",
            ]
        )
    if deployment_card.x_draft:
        lines.extend(
            [
                "",
                "<b>🧵 X / Twitter (listo para copiar):</b>",
                f"<pre>{_e(_truncate(deployment_card.x_draft, 700))}</pre>",
            ]
        )
    if deployment_card.reddit_draft:
        lines.extend(
            [
                "",
                "<b>💬 Reddit (extracto — completo en docs/LAUNCH_KIT.md):</b>",
                f"<pre>{_e(_truncate(deployment_card.reddit_draft, 700))}</pre>",
            ]
        )
    return "\n".join(lines)


# =============================================================================
# Telegram Bot API Client + Offset Persistence
# =============================================================================


class TelegramGateway:
    """Secure bidirectional Telegram client bound to a single authorized `TELEGRAM_CHAT_ID`."""

    def __init__(
        self,
        *,
        bot_token: str,
        allowed_chat_id: str,
        offset_path: Path | None = None,
        api_base: str = TELEGRAM_API_BASE,
        timeout_seconds: float = 20.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not bot_token.strip():
            raise ValueError("TELEGRAM_BOT_TOKEN is required.")
        if not str(allowed_chat_id).strip():
            raise ValueError("TELEGRAM_CHAT_ID is required.")
        self._token = bot_token.strip()
        self.allowed_chat_id = str(allowed_chat_id).strip()
        self.offset_path = offset_path
        self.api_base = api_base.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self._external_client = client

    def _endpoint(self, method: str) -> str:
        return f"{self.api_base}/bot{self._token}/{method}"

    def _redact(self, text: str) -> str:
        return text.replace(self._token, "***REDACTED***")

    @staticmethod
    def _rewind_files(files: dict[str, Any] | None) -> None:
        """Reset seekable file handles before retrying multipart uploads."""
        if not files:
            return
        for item in files.values():
            candidate = item[1] if isinstance(item, tuple) and len(item) >= 2 else item
            if hasattr(candidate, "seek"):
                with contextlib.suppress(Exception):
                    candidate.seek(0)

    @staticmethod
    def _extract_retry_after_seconds(resp: httpx.Response) -> float | None:
        header_val = resp.headers.get("retry-after")
        if header_val:
            try:
                return min(TELEGRAM_MAX_RETRY_AFTER_SECONDS, max(0.0, float(header_val)))
            except ValueError:
                pass
        try:
            body = resp.json()
            if isinstance(body, dict):
                params = body.get("parameters")
                if isinstance(params, dict) and params.get("retry_after") is not None:
                    return min(
                        TELEGRAM_MAX_RETRY_AFTER_SECONDS,
                        max(0.0, float(params["retry_after"])),
                    )
        except Exception:
            pass
        return None

    def _request(
        self,
        http_method: str,
        api_method: str,
        *,
        json_body: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        url = self._endpoint(api_method)
        eff_timeout = timeout if timeout is not None else self.timeout_seconds
        resp: httpx.Response | None = None

        for attempt in range(1, self.max_retries + 1):
            if attempt > 1:
                self._rewind_files(files)
            try:
                if self._external_client is not None:
                    resp = self._external_client.request(
                        http_method,
                        url,
                        json=json_body,
                        data=data,
                        files=files,
                        timeout=eff_timeout,
                    )
                else:
                    with httpx.Client(timeout=eff_timeout) as client:
                        resp = client.request(
                            http_method,
                            url,
                            json=json_body,
                            data=data,
                            files=files,
                        )
            except httpx.TransportError as exc:
                if attempt < self.max_retries:
                    delay = self.retry_backoff_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "Telegram %s transient transport error (attempt %d/%d, retrying in %.1fs): %s",
                        api_method,
                        attempt,
                        self.max_retries,
                        delay,
                        self._redact(str(exc)),
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise TelegramGatewayError(
                    f"Telegram {api_method} network error: {self._redact(str(exc))}"
                ) from exc
            except (httpx.HTTPError, httpx.InvalidURL) as exc:
                raise TelegramGatewayError(
                    f"Telegram {api_method} network error: {self._redact(str(exc))}"
                ) from exc

            if resp.status_code in TELEGRAM_RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                retry_after = self._extract_retry_after_seconds(resp)
                delay = (
                    retry_after
                    if retry_after is not None
                    else self.retry_backoff_seconds * (2 ** (attempt - 1))
                )
                logger.warning(
                    "Telegram %s transient HTTP %d (attempt %d/%d, retrying in %.1fs)",
                    api_method,
                    resp.status_code,
                    attempt,
                    self.max_retries,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)
                continue
            break

        assert resp is not None
        if resp.status_code != 200:
            raise TelegramGatewayError(
                f"Telegram {api_method} failed (HTTP {resp.status_code}): "
                f"{self._redact(resp.text[:400])}"
            )

        payload = resp.json()
        if not isinstance(payload, dict) or not payload.get("ok"):
            desc = payload.get("description") if isinstance(payload, dict) else str(payload)
            raise TelegramGatewayError(
                f"Telegram {api_method} returned ok=false: {self._redact(str(desc))}"
            )
        return payload

    def send_message(
        self,
        text_html: str,
        *,
        parse_mode: str = "HTML",
        disable_web_page_preview: bool = False,
    ) -> list[int]:
        """Send an HTML-formatted message to the authorized chat, splitting if >4000 chars."""
        message_ids: list[int] = []
        for chunk in _split_html_message(text_html):
            payload = self._request(
                "POST",
                "sendMessage",
                json_body={
                    "chat_id": self.allowed_chat_id,
                    "text": chunk,
                    "parse_mode": parse_mode,
                    "disable_web_page_preview": disable_web_page_preview,
                },
            )
            result = payload.get("result") or {}
            if isinstance(result, dict) and result.get("message_id") is not None:
                message_ids.append(int(result["message_id"]))
        return message_ids

    def send_photo(self, photo_path: Path, *, caption_html: str | None = None) -> int | None:
        """Send an image file (e.g. Agent 7 desktop/mobile screenshot) to the authorized chat."""
        if not photo_path.is_file():
            return None
        form_data: dict[str, Any] = {"chat_id": self.allowed_chat_id}
        if caption_html:
            form_data["caption"] = _truncate(caption_html, 1000)
            form_data["parse_mode"] = "HTML"
        with photo_path.open("rb") as handle:
            payload = self._request(
                "POST",
                "sendPhoto",
                data=form_data,
                files={"photo": (photo_path.name, handle, "image/png")},
            )
        result = payload.get("result") or {}
        if isinstance(result, dict) and result.get("message_id") is not None:
            return int(result["message_id"])
        return None

    def load_last_update_id(self) -> int | None:
        """Load the last acknowledged Telegram update_id from disk."""
        if self.offset_path is None or not self.offset_path.exists():
            return None
        try:
            data = json.loads(self.offset_path.read_text(encoding="utf-8"))
            val = data.get("last_update_id")
            return int(val) if val is not None else None
        except Exception as exc:
            logger.warning("Could not read Telegram offset file %s: %s", self.offset_path, exc)
            return None

    def save_last_update_id(self, last_update_id: int) -> None:
        """Atomically persist the latest processed update_id to prevent duplicate execution."""
        if self.offset_path is None:
            return
        self.offset_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"last_update_id": int(last_update_id)}, indent=2)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.offset_path.parent),
            prefix=".tg_offset_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.offset_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def poll_commands(
        self,
        *,
        timeout: int = 0,
        limit: int = 50,
        persist_offset: bool = True,
    ) -> tuple[list[TelegramCommand], list[str]]:
        """Poll Telegram `getUpdates`, strictly accepting only messages from `allowed_chat_id`.

        Returns ``(commands, format_errors)`` where ``format_errors`` are safe HTML help hints
        for malformed commands sent by the authorized operator.
        """
        last_id = self.load_last_update_id()
        body: dict[str, Any] = {
            "timeout": max(0, int(timeout)),
            "limit": max(1, min(100, int(limit))),
            "allowed_updates": ["message", "edited_message"],
        }
        if last_id is not None:
            body["offset"] = last_id + 1

        payload = self._request(
            "POST",
            "getUpdates",
            json_body=body,
            timeout=max(self.timeout_seconds, float(timeout) + 10.0),
        )
        updates = payload.get("result") or []
        if not isinstance(updates, list):
            return [], []

        commands: list[TelegramCommand] = []
        format_errors: list[str] = []
        max_seen_id = last_id

        for upd in updates:
            if not isinstance(upd, dict) or upd.get("update_id") is None:
                continue
            update_id = int(upd["update_id"])
            if max_seen_id is None or update_id > max_seen_id:
                max_seen_id = update_id

            message = upd.get("message") or upd.get("edited_message")
            if not isinstance(message, dict):
                continue

            chat = message.get("chat") or {}
            incoming_chat_id = str(chat.get("id", "")).strip()
            if incoming_chat_id != self.allowed_chat_id:
                logger.warning(
                    "Ignoring unauthorized Telegram message from chat_id=%s (update_id=%d).",
                    incoming_chat_id or "unknown",
                    update_id,
                )
                continue

            text = str(message.get("text") or "").strip()
            if not text:
                continue

            try:
                parsed = parse_telegram_command(
                    text,
                    update_id=update_id,
                    chat_id=incoming_chat_id,
                )
            except ValueError as exc:
                format_errors.append(str(exc))
                continue

            if parsed is not None:
                logger.info("Received authorized Telegram command: %s", parsed.safe_repr())
                commands.append(parsed)

        if persist_offset and max_seen_id is not None and max_seen_id != last_id:
            self.save_last_update_id(max_seen_id)

        return commands, format_errors
