# `dnr-ds-forge`

**Estudio autónomo multi-agente de Data Science** encadenado aguas abajo de **DNR (Data Newsjacking Radar)**.

Cada lunes transforma la mejor oportunidad semanal detectada por DNR (`accepted` + `unpublished`, ventana de 7 días) en un **proyecto completo de Data Science de nivel portafolio senior**: datos abiertos reales verificados con `SHA-256`, limpieza y EDA reproducibles en sandbox aislado, modelamiento con auditoría anti-leakage AST + numérica, **4 Quality Gates** deterministas, auditoría UX visual con **Chrome headless + visión multimodal** (Agente 7), vigilancia y auto-reparación remota de **GitHub Actions CI** (Agente 8), despliegue dual privado → público (**GitHub + Hugging Face Spaces / Vercel** con auto-fallback `$0`) y control bidireccional **Human-in-the-Loop (HITL)** por Telegram.

---

## Arquitectura y Flujo Multi-Agente (Agentes 0–8)

```mermaid
flowchart TD
    Cron["Cron Lunes 01:00 AM America/Santiago (launchd o cron-job.org)"] --> CLI["ds-forge run --window-days 7"]
    CLI --> Bridge["DNRBridge: DNR/data/history.json (local o GitHub API)"]
    Bridge --> Ag0["Agente 0: ChiefDSEditor (Top 1 + Cola Fallback #2/#3)"]
    Ag0 --> Ag1["Agente 1: BusinessFramingAgent (métricas, hipótesis y baseline)"]
    Ag1 --> Ag2["Agente 2: OpenDataScoutAgent (conectores abiertos + SHA-256)"]

    Ag2 --> GateData{"¿Datos reales verificados?"}
    GateData -->|"Requiere API Key / Login"| PauseInput["WAITING_HUMAN_INPUT (checkpoint + Telegram)"]
    PauseInput -->|"/key NOMBRE=VALOR"| Ag2
    PauseInput -->|"/skip (Fallback #2/#3)"| Ag1
    GateData -->|"OK (SHA-256, >=30 filas)"| Ag3["Agente 3: DataPrepEDAAgent (.venv aislado + DATA_DICTIONARY.md)"]

    Ag3 --> Ag4["Agente 4: FeatureAndModelingAgent (Baseline vs Candidatos + SHAP)"]
    Ag4 --> Ag5["Agente 5: SkepticalSeniorReviewerAgent (AST + anti-leakage + MODEL_CARD.md)"]

    Ag5 --> GateModel{"Veredicto Auditoría"}
    GateModel -->|"RETRY_MODELING (máx. 2)"| Ag4
    GateModel -->|"PIVOT_TO_STATISTICAL_INSIGHT"| Ag4
    GateModel -->|"APPROVE_MODEL"| Ag6["Agente 6: SoftwareCraftAndPublisherAgent (Blueprint + LAUNCH_KIT.md)"]

    Ag6 --> QGates["4 Quality Gates: ruff + pytest AST + Secret/Size Scan + UI Smoke HTTP 200"]
    QGates --> Ag7["Agente 7: UXVisualReviewerAgent (Chrome 1440px/390px + Visión)"]
    Ag7 -->|"REVISE_UX"| Ag6
    Ag7 -->|"APPROVE_UX"| Deploy["Repo GitHub PRIVADO + Preview HF Spaces (auto-fallback Vercel $0 ante HTTP 402)"]

    Deploy --> Ag8["Agente 8: CIGuardianAgent (monitorea y auto-corrige GitHub Actions CI)"]
    Ag8 --> PauseApprove["WAITING_HUMAN_APPROVAL (tarjeta ejecutiva + screenshots en Telegram)"]

    PauseApprove -->|"/revise instrucción"| Ag6
    PauseApprove -->|"/discard"| Discarded["DISCARDED (nada público)"]
    PauseApprove -->|"/approve"| GoLive["Repo y App a PÚBLICO + topics/homepage + DNR --mark-published"]
```

### Contratos y Responsabilidades por Agente

Cada agente consume únicamente contratos Pydantic v2 validados en `runs/<run_id>/artifacts/` y persiste checkpoints atómicos en `runs/<run_id>/checkpoint.json` para reanudación idempotente:

| Fase | Agente | Artefacto | Responsabilidad y Gate Clave |
|---|---|---|---|
| **0. Triage** | `ChiefDSEditor` | `00_weekly_triage.json` | Evalúa oportunidades `accepted` + `unpublished` de los últimos 7 días ponderando **Impacto Comunitario (40%)**, **Rigor DS (35%)** y **Viabilidad de Datos Abiertos (25%)** (`score >= 6.5`), generando Top 1 + cola fallback (#2 y #3). |
| **1. Framing** | `BusinessFramingAgent` | `01_problem_spec.json` | Define `project_slug`, pregunta ejecutiva, familia DS, hipótesis, métrica técnica, métrica ciudadana, **baseline explícito** y estrategia de split. |
| **2. Data Scout** | `OpenDataScoutAgent` | `02_data_manifest.json` | Consulta conectores abiertos reales (`datos.gob.cl` CKAN v3, `mindicador.cl`, World Bank, OWID, HuggingFace Datasets), verifica `SHA-256`, filas mínimas (`>= 30`), detección de HTML/WAF falso y prevención de colisiones de archivos. Pausa en `WAITING_HUMAN_INPUT` si se requiere credencial. |
| **3. Data Prep & EDA** | `DataPrepEDAAgent` | `03_eda_report.json` + `docs/DATA_DICTIONARY.md` | Genera `src/data/fetch.py`, `src/data/clean.py` y `tests/test_data_schema.py`, ejecutándolos en `.venv` aislado con bucle *Write → Run → Self-Heal* (hasta 3 intentos). |
| **4. Modeling** | `FeatureAndModelingAgent` | `04_modeling_result.json` | Construye features sin leakage, aplica `TimeSeriesSplit` / `GroupKFold` / estratificado, compara baseline honesto vs. candidatos (`scikit-learn`, `LightGBM`, `statsmodels`, `scipy`), calcula importancias/SHAP y valida reproducibilidad en subproceso limpio. |
| **5. Skeptical Review** | `SkepticalSeniorReviewerAgent` | `05_validation_card.json` + `docs/MODEL_CARD.md` | Auditoría **AST + numérica** anti-leakage (detecta `fit_transform` previo al split, shifts negativos, splits aleatorios en series de tiempo, `R² > 0.995` o `AUC > 0.995` sospechosos). Decide `APPROVE_MODEL`, `RETRY_MODELING` (máx. 2) o `PIVOT_TO_STATISTICAL_INSIGHT`. |
| **6. Packaging & Deploy** | `SoftwareCraftAndPublisherAgent` | `06_deployment_card.json` + `docs/LAUNCH_KIT.md` | Renderiza el blueprint completo Jinja2, exporta cobertura del **100% de entidades** y rankings completos en Vercel, ejecuta los 4 Quality Gates, crea el repo **privado** en GitHub (con fallback si el PAT carece del scope `workflow`) y despliega preview en **HF Spaces** o **Vercel** (auto-fallback a Vercel `$0` si HF Docker Spaces devuelve `HTTP 402`). |
| **7. UX Visual Review** | `UXVisualReviewerAgent` | `07_ux_review.json` | Audita la app renderizada en **Chrome headless (Playwright)** en Desktop (`1440px`) y Mobile (`390px`): detecta errores JS de consola, requests fallidos, solapamientos geométricos/texto, overflow horizontal, fugas de columnas `snake_case`, truncamiento de categorías (`CATEGORY_COVERAGE_TRUNCATION`) y realiza crítica visual multimodal. |
| **8. CI Guardian** | `CIGuardianAgent` | `08_ci_guardian.json` | Espera y audita el workflow real de **GitHub Actions** (Ubuntu Linux, Python 3.11) tras el push al repo privado. Si falla, diagnostica logs (incluyendo normalización determinista de rutas absolutas del host en `data/02_data_manifest.json` y parches dirigidos por LLM sin debilitar tests ni CI), valida los 4 Quality Gates, pushea y re-verifica. |

---

## Guardarraíles Reputacionales y los 4 Quality Gates

1. **Cero datos sintéticos o inventados:** Ningún pipeline puede fabricar CSVs de reemplazo. Todo archivo descargado registra URL exacta, headers HTTP, fecha, encoding, filas y hash `SHA-256` en `02_data_manifest.json` y `data/README.md`, evitando sobrescrituras por colisión de nombres.
2. **Cero ML forzado o data leakage:** Todo modelamiento exige split apropiado, comparación frente a baseline y aprobación del Agente 5 (con pivote transparente a hallazgo estadístico si ML no aporta valor real).
3. **4 Quality Gates deterministas previos a GitHub (`sandbox/quality_gates.py`):**
   - **Gate 1 — Linter (`ruff`):** `ruff check src app tests` en código 0.
   - **Gate 2 — Tests no triviales (`pytest` + AST):** `pytest -q` en verde con al menos 5 tests reales verificando por AST que no existan aserciones vacías (`assert True`).
   - **Gate 3 — Seguridad y peso Git:** Escáner regex de secretos (`AIza`, `nvapi-`, `gsk_`, `csk-`, `sk-or-`, `hf_`, `ghp_`, `github_pat_`, claves privadas), bloqueo de archivos `.env`, límite `< 25 MB` por archivo y `< 45 MB` total del repo.
   - **Gate 4 — Smoke test real de UI:** Levanta Streamlit (`/_stcore/health` HTTP 200 sin `Traceback`/`ModuleNotFoundError`) o valida y sirve el bundle estático de Vercel (`HTTP 200` + integridad de `app/data/bundle.json`).

---

## Pool Multi-LLM Gratuito (`$0`) y Anti-Deprecación

Configurado en `config/llm_providers.yaml` y gestionado por `src/dnr_ds_forge/llm/`:

- **4 proveedores gratuitos activos sin tarjeta:** **Google Gemini AI Studio**, **Groq**, **NVIDIA NIM** y **OpenRouter (`:free`)** (más soporte opcional para **Cerebras** y **Mistral** si se configuran claves).
- **Auto-descubrimiento en vivo (`discovery.py`):** Consulta `/models` y cachea modelos vigentes por 24h en `state/active_models_cache.json`, excluyendo automáticamente familias retiradas (`gemini-1.0` a `gemini-2.5`) y modelos no aptos (embeddings, TTS, audio, imagen, guard/moderation).
- **Enrutamiento por perfil (`router.py`):** Perfiles `reasoning`, `coding` y `structured_fast`, con validación Pydantic v2 y bucle automático de reparación JSON (hasta 3 intentos).
- **Resiliencia operativa (`health_tracker.py`):** Rotación multi-key por proveedor (variables `*_API_KEYS` separadas por coma), cooldowns diferenciados ante `HTTP 429` (`65s` para RPM vs. enfriamiento diario para RPD), timeout HTTP explícito (`40s`) con failover en un único intento en `google-genai`, y guardia de presupuesto (`600,000` tokens por corrida y `15` llamadas LLM por fase).

---

## Estructura del Proyecto

```text
dnr-ds-forge/
├── .github/workflows/
│   ├── ci.yml                               # Ruff + Pytest en push/PR a main
│   └── weekly_ds_forge.yml                  # workflow_dispatch (run | poll_telegram | resume | approve)
├── config/
│   ├── forge.yaml                           # Ventana 7d, pesos triaje, límites sandbox/modeling/budget
│   └── llm_providers.yaml                   # Catálogo multi-LLM, filtros anti-deprecación y prioridades
├── deploy/
│   ├── macos/
│   │   ├── com.surzua.dnr-ds-forge.plist            # LaunchAgent semanal (Lunes 01:00 AM CLT)
│   │   └── com.surzua.dnr-ds-forge-telegram.plist   # LaunchAgent poller HITL (cada 120s)
│   └── cloudflare/
│       └── telegram_resume_worker.js                # Webhook opcional $0 Telegram -> GitHub Actions
├── templates/ds_repo_blueprint/             # Plantillas Jinja2 del portafolio generado (CI, Makefile, docs, Streamlit/Vercel)
├── src/dnr_ds_forge/
│   ├── cli.py                               # CLI `ds-forge` (Typer + Rich)
│   ├── config.py                            # Settings tipados (Pydantic Settings + YAML)
│   ├── contracts/                           # Contratos DNR, pipeline (00–08) y checkpoints atómicos
│   ├── llm/                                 # discovery, health_tracker, providers y FreeLLMRouter
│   ├── intake/                              # dnr_bridge.py (lectura y --mark-published local + GitHub API)
│   ├── sandbox/                             # venv_manager, code_runner (self-heal) y quality_gates
│   ├── tools/                               # Conectores datos.gob.cl, mindicador.cl, World Bank/OWID/HF e inspector HTTP
│   ├── agents/                              # Agentes 0 al 8 (triage, framing, scout, eda, modeler, reviewer, publisher, ux, ci)
│   ├── publishers/                          # github_manager, hf_spaces_deployer y vercel_deployer
│   ├── hitl/                                # telegram_gateway.py (tarjetas HTML, screenshots y parser seguro)
│   └── orchestrator/                        # engine.py (máquina de estados, checkpoints, HITL y reanudación)
├── tests/                                   # 9 suites deterministas (64 tests)
├── .env.example                             # Plantilla de credenciales y rutas
└── pyproject.toml                           # Python >=3.11, dependencias, Ruff, Pytest y script `ds-forge`
```

### Estructura de Cada Repositorio Semanal Generado

Cada ejecución aprobada produce un repositorio independiente `github.com/<owner>/<project-slug>` listo para portafolio:

```text
<project-slug>/
├── .github/workflows/ci.yml     # CI propio: ruff + pytest en Ubuntu Python 3.11
├── app/                         # App Streamlit (HF Spaces) o Web estática ultrarrápida (Vercel + bundle.json)
├── data/
│   ├── README.md                # Procedencia oficial, URLs, fechas y hashes SHA-256
│   ├── 02_data_manifest.json    # Manifiesto portable con rutas relativas
│   └── processed/               # Dataset limpio ligero (<10 MB)
├── docs/
│   ├── DATA_DICTIONARY.md       # Variables, unidades, fuente y transformaciones
│   ├── MODEL_CARD.md            # Metodología, splits, baseline vs modelo, supuestos y límites
│   └── LAUNCH_KIT.md            # Borradores listos para LinkedIn, Reddit (r/chile, r/datascience) y X
├── src/                         # data/ (fetch, clean), features/ (build_features), models/ (train, evaluate, inference)
├── tests/                       # test_data_schema.py, test_features_and_model.py, test_app_logic.py
├── Makefile                     # make setup, data, train, test, app
├── pyproject.toml               # Dependencias, Ruff y Pytest
└── README.md                    # Portada ejecutiva: Pregunta -> Hallazgo -> App en Vivo -> Reproducción
```

---

## Instalación y Configuración

### 1. Instalación local

Requiere **Python 3.11+** y [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
playwright install chromium
```

### 2. Variables de entorno (`.env`)

Copia `.env.example` a `.env` y completa tus credenciales (las variables `*_API_KEYS` aceptan múltiples claves separadas por coma):

```bash
cp .env.example .env
chmod 600 .env
```

| Grupo | Variables en `.env` | Notas |
|---|---|---|
| **Pool LLM (`$0`)** | `GEMINI_API_KEYS`, `GROQ_API_KEYS`, `NVIDIA_API_KEYS`, `OPENROUTER_API_KEYS` | En OpenRouter activa el toggle de endpoints gratuitos en `openrouter.ai/settings/privacy`. Opcionales: `CEREBRAS_API_KEYS`, `MISTRAL_API_KEYS`. |
| **Puente DNR** | `DNR_LOCAL_HISTORY_PATH`, `DNR_LOCAL_REPO_PATH`, `DNR_GITHUB_REPO` | Lee `../DNR/data/history.json` localmente con fallback automático vía GitHub API (`surzua/DNR`). |
| **Telegram HITL** | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Allowlist estricta: el bot ignora cualquier otro chat ID. |
| **Publicación** | `GITHUB_OWNER`, `GITHUB_PAT`, `HF_USERNAME`, `HF_TOKEN`, `VERCEL_TOKEN` | En GitHub Actions usa los nombres `FORGE_GH_PAT` (Secret) y `FORGE_GH_OWNER` (Variable), ya que GitHub prohíbe el prefijo `GITHUB_`. |

---

## Comandos CLI (`ds-forge`)

```bash
# 1. Verificar proveedores LLM gratuitos y modelos activos descubiertos en vivo
ds-forge llm check
ds-forge llm check --probe

# 2. Ejecutar solo el triaje semanal sobre la ventana de 7 días de DNR
ds-forge triage --window-days 7

# 3. Ejecutar pipeline completo en dry-run local (sin crear repo ni desplegar)
ds-forge run --window-days 7 --stop-after packaging --dry-run

# 4. Ejecutar pipeline real (crea repo privado + preview + auditoría UX/CI + tarjeta Telegram)
ds-forge run --window-days 7 --stop-after packaging --notify

# 5. Reanudar una corrida desde checkpoint.json (con opción de publicar o aplicar feedback)
ds-forge resume <run_id> --stop-after packaging --publish
ds-forge resume <run_id> --revise "Agregar filtro por región en el gráfico principal"

# 6. Consultar estado o reenviar tarjeta ejecutiva (con capturas de Agente 7)
ds-forge status [run_id]
ds-forge notify [run_id] --screenshots

# 7. Escuchar y ejecutar comandos HITL desde Telegram
ds-forge poll-telegram --once
ds-forge poll-telegram --watch --interval 15

# 8. Aprobar o descartar manualmente desde CLI (equivalente a /approve y /discard)
ds-forge approve [run_id]
ds-forge discard [run_id] --delete-private-repo

# 9. Ejecutar auditorías individuales de Quality Gates, UX visual (Agente 7) y CI remoto (Agente 8)
ds-forge check-gates workspaces/<project-slug> --platform vercel
ds-forge audit-ux --workspace workspaces/<project-slug> --platform vercel
ds-forge audit-ux --url https://<preview-url>.vercel.app
ds-forge audit-ci [run_id] --max-fixes 2 --notify
```

---

## Control Bidireccional por Telegram (HITL)

Solo procesa comandos provenientes del `TELEGRAM_CHAT_ID` autorizado:

- `/status` — Reporta `run_id`, estado, fase actual, proyecto activo, tokens consumidos y links de preview/producción.
- `/key NOMBRE=VALOR` — Guarda de forma segura la credencial solicitada en `.env` local (`chmod 600`) y reanuda `DATA_SCOUT`.
- `/skip` — Descarta el candidato bloqueado y reinicia `FRAMING` con el siguiente candidato de la cola fallback (#2 o #3).
- `/revise <instrucción>` — Re-ejecuta Agente 6 + 4 Quality Gates + Agente 7 (UX) aplicando tu feedback y actualiza el preview privado.
- `/approve` — Promueve el repo de GitHub a **público** (con `homepage` y `topics`), promueve la app (HF Spaces o Vercel) a producción pública, marca la oportunidad como `published` en DNR (`--mark-published` local + GitHub API) y envía los links finales junto con `LAUNCH_KIT.md`.
- `/discard` — Marca la corrida como `DISCARDED` sin exponer nada públicamente.

---

## Programación Semanal (Lunes 01:00 AM `America/Santiago`)

### Opción A — macOS `launchd` (operación local)

Instala el cron semanal (lunes `01:00 AM America/Santiago`) y el poller liviano de Telegram (cada `120s`, `$0` en espera):

```bash
cp deploy/macos/com.surzua.dnr-ds-forge.plist ~/Library/LaunchAgents/
cp deploy/macos/com.surzua.dnr-ds-forge-telegram.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.surzua.dnr-ds-forge.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.surzua.dnr-ds-forge-telegram.plist
```

### Opción B — GitHub Actions + `cron-job.org` (+ Cloudflare Worker opcional `$0`)

- **Workflow cloud:** `.github/workflows/weekly_ds_forge.yml` expone `workflow_dispatch` con acciones `run`, `poll_telegram`, `resume` y `approve`, persiste `runs/`, `workspaces/` y `state/` entre ejecuciones vía caché/artifacts, instala Chromium para Agente 7 y notifica a Telegram si ocurre un fallo.
- **Secrets requeridos en GitHub Actions:** `GEMINI_API_KEYS`, `GROQ_API_KEYS`, `NVIDIA_API_KEYS`, `OPENROUTER_API_KEYS` (opcional `CEREBRAS_API_KEYS`), `FORGE_GH_PAT`, `HF_TOKEN`, `VERCEL_TOKEN`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`.
- **Variables opcionales en GitHub Actions:** `FORGE_GH_OWNER` (default `surzua`), `DNR_GITHUB_REPO` (default `surzua/DNR`), `HF_USERNAME`.
- **Disparador semanal:** Configura `cron-job.org` cada lunes a las `01:00 AM America/Santiago` llamando al endpoint `dispatches` del workflow con `{"ref": "main", "inputs": {"action": "run"}}`.
- **Webhook bidireccional `$0` (opcional):** Despliega `deploy/cloudflare/telegram_resume_worker.js` en Cloudflare Workers como webhook de Telegram para despachar `poll_telegram` o `approve` directo a GitHub Actions.

---

## Tests, Linting y CI

La suite cubre **64 tests deterministas** en 9 módulos (router/discovery multi-LLM, puente DNR y triaje, inspector de datos abiertos y anti-colisiones SHA-256, sandbox y 4 Quality Gates, auditoría anti-leakage AST+numérica, publishers y fallback HF→Vercel, Agente 7 UX en Chrome headless, Agente 8 CI Guardian y checkpoints/HITL end-to-end), ejecutados automáticamente en `.github/workflows/ci.yml`:

```bash
pytest tests/ -v
ruff check src tests
```
