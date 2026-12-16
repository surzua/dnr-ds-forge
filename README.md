# `dnr-ds-forge`

Estudio autónomo multi-agente de Data Science encadenado aguas abajo de **DNR (Data Newsjacking Radar)**.

Transforma cada lunes la mejor oportunidad semanal detectada por DNR en un proyecto de portafolio senior reproducible con datos abiertos verificados (`SHA-256`), auditoría anti-leakage, 4 Quality Gates deterministas, revisión visual UX con Chrome headless (Agente 7), despliegue dual privado→público (GitHub + Hugging Face Spaces / Vercel) y control bidireccional por Telegram.

## Instalación local

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
playwright install chromium
```

## Comandos principales (Capas 1–5)

```bash
# Verificar proveedores LLM gratuitos y modelos activos descubiertos en vivo
ds-forge llm check

# Ejecutar solo el triaje semanal sobre la ventana de 7 días de DNR
ds-forge triage --window-days 7

# Ejecutar pipeline semanal completo (dry-run local sin publicar)
ds-forge run --window-days 7 --stop-after packaging --dry-run

# Ejecutar pipeline semanal en modo real (crea repo privado + preview + envía tarjeta a Telegram)
ds-forge run --window-days 7 --stop-after packaging --notify

# Reanudar una corrida existente desde cualquier fase guardada en checkpoint.json
ds-forge resume <run_id> --stop-after packaging --publish

# Ver estado de la corrida activa (o de un run_id específico)
ds-forge status [run_id]

# Enviar o reenviar la tarjeta ejecutiva de Telegram para una corrida
ds-forge notify [run_id] --screenshots

# Escuchar y procesar comandos HITL desde Telegram (/status, /key, /skip, /revise, /approve, /discard)
ds-forge poll-telegram --once
ds-forge poll-telegram --watch --interval 15

# Aprobar o descartar directamente desde CLI (mismo flujo que /approve y /discard en Telegram)
ds-forge approve [run_id]
ds-forge discard [run_id]

# Auditar los 4 Quality Gates, UX visual (Agente 7) y GitHub Actions CI (Agente 8)
ds-forge check-gates workspaces/<project-slug> --platform vercel
ds-forge audit-ux --workspace workspaces/<project-slug> --platform vercel
ds-forge audit-ci [run_id] --notify
```

## Comandos Bidireccionales por Telegram (HITL)

Solo responde a mensajes provenientes del `TELEGRAM_CHAT_ID` autorizado:

- `/status` — Estado actual de la corrida activa (`run_id`, fase, proyecto, tokens, links).
- `/key NOMBRE=VALOR` — Persiste la credencial pedida en `.env` local (`chmod 600`) y reanuda `DATA_SCOUT`.
- `/skip` — Descarta el candidato bloqueado y arranca `FRAMING` con el Fallback #2/#3 de la semana.
- `/revise <instrucción>` — Re-ejecuta Agente 6 + Agente 7 + 4 Quality Gates aplicando tu feedback y actualiza el preview privado.
- `/approve` — Promueve el repo de GitHub a **público** (con `homepage` y `topics`), promueve la app (HF Spaces o Vercel) a producción pública, marca la oportunidad como `published` en DNR (`--mark-published` local + GitHub API) y envía los links + `LAUNCH_KIT.md`.
- `/discard` — Marca la corrida como descartada sin exponer nada públicamente.

## Programación Semanal (Lunes 01:00 AM `America/Santiago`)

### Opción A — macOS `launchd` (recomendada si el Mac corre local)

```bash
cp deploy/macos/com.surzua.dnr-ds-forge.plist ~/Library/LaunchAgents/
cp deploy/macos/com.surzua.dnr-ds-forge-telegram.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.surzua.dnr-ds-forge.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.surzua.dnr-ds-forge-telegram.plist
```

### Opción B — GitHub Actions + `cron-job.org` (+ Cloudflare Worker opcional `$0`)

- El workflow `.github/workflows/weekly_ds_forge.yml` se dispara vía `workflow_dispatch` desde `cron-job.org` cada lunes a las `01:00 AM America/Santiago` (`action: "run"`).
- Opcionalmente despliega `deploy/cloudflare/telegram_resume_worker.js` como webhook de Telegram para disparar `poll_telegram` o `approve` directamente en GitHub Actions.

## Tests y linting

```bash
pytest tests/ -v
ruff check src tests
```
