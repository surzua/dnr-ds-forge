<div align="center">

# `dnr-ds-forge`

**Estudio autónomo multi-agente de Data Science** encadenado aguas abajo de **DNR (Data Newsjacking Radar)**.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CI](https://github.com/surzua/dnr-ds-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/surzua/dnr-ds-forge/actions/workflows/ci.yml)
[![Ruff](https://img.shields.io/badge/linter-ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Tests](https://img.shields.io/badge/tests-125%20passed-2EA44F?logo=pytest&logoColor=white)](tests/)
[![Cost](https://img.shields.io/badge/infra-%240%20free--tier-0EA5E9)](#pool-multi-llm-gratuito-0-y-resiliencia)
[![License: MIT](https://img.shields.io/badge/license-MIT-64748B)](pyproject.toml)

*Transforma automáticamente la mejor oportunidad semanal de DNR en un repositorio público de portafolio senior: datos abiertos reales verificados con `SHA-256`, compilación **Spec-Driven** libre de leakage, auditoría visual en Chrome headless, vigilancia de GitHub Actions CI, despliegue `$0` en Vercel/HF Spaces y aprobación Human-in-the-Loop por Telegram.*

[Arquitectura](#-arquitectura-spec-driven-y-flujo-multi-agente) · [Agentes (0–8)](#-contratos-y-responsabilidades-por-agente) · [Guardarraíles](#-guardarraíles-reputacionales-y-4-quality-gates) · [Pool LLM `$0`](#-pool-multi-llm-gratuito-0-y-resiliencia) · [Instalación](#-instalación-y-configuración) · [CLI y Telegram](#-comandos-cli-ds-forge)

</div>

---

## ¿Qué hace único a `dnr-ds-forge`?

- **Arquitectura *Spec-Driven* + Compiladores Deterministas:** en las fases críticas de ingeniería (**Data Prep**, **Feature Engineering**, **Modelamiento** y **Decisión de Auditoría**), el LLM **no improvisa scripts largos ni bucles frágiles de *self-heal***. Emite especificaciones JSON declarativas cortas (`CleaningPlan`, `ModelingPlan`, ~300–500 tokens) que un motor Python determinista sanitiza contra el esquema real en disco y compila en código `ruff`-clean, reproducible y **libre de data leakage por construcción**.
- **Cero datos sintéticos, cero ML forzado:** cada archivo crudo queda trazado con URL, fecha y `SHA-256`. Si los modelos supervisados no superan al baseline honesto (o sobreajustan), el sistema pivota automáticamente a **inferencia estadística/econométrica transparente** (`OLS` estandarizado con p-valores e IC 95% + `Ridge` frente a benchmark nulo).
- **Resiliencia total ante caídas de APIs gratuitas:** pool multi-proveedor (`$0`) con auto-descubrimiento en vivo, circuit-breaker por proveedor, anti-truncamiento JSON y **degradación determinista completa** en Fases 3, 4 y 5 si todos los proveedores LLM fallan simultáneamente.
- **Calidad de producción verificada antes de publicar:** 4 Quality Gates deterministas, auditoría visual en **Playwright Chromium** (Desktop `1440px` + Mobile `390px`), vigilancia remota de **GitHub Actions CI** en el repo generado y publicación privada → pública controlada desde **Telegram**.

> [!IMPORTANT]
> Nada se hace público sin aprobación humana explícita (`/approve` por Telegram o `ds-forge approve`). Todo el pipeline corre primero sobre un repositorio GitHub **privado** y un **preview efímero** en Vercel/HF Spaces.

---

## Arquitectura *Spec-Driven* y Flujo Multi-Agente

```mermaid
flowchart TD
    subgraph Intake["1. Intake y Framing"]
        Cron["Cron Lunes 01:00 AM CLT<br/>(launchd o cron-job.org)"] --> Bridge["DNRBridge<br/>DNR/data/history.json"]
        Bridge --> Ag0["Agente 0 · ChiefDSEditor<br/>Top 1 + Cola Fallback #2/#3"]
        Ag0 --> Ag1["Agente 1 · BusinessFramingAgent<br/>Pregunta, hipótesis, métricas y baseline"]
    end

    subgraph Datos["2. Datos Abiertos Reales y Alineamiento"]
        Ag1 --> Ag2["Agente 2 · OpenDataScoutAgent<br/>Conectores abiertos + SHA-256"]
        Ag2 --> GateData{"¿Datos reales verificados?"}
        GateData -->|"Requiere API Key"| PauseInput["WAITING_HUMAN_INPUT<br/>Telegram: /key o /skip"]
        PauseInput -->|"/key"| Ag2
        PauseInput -->|"/skip"| Ag1
        GateData -->|"OK (>=30 filas)"| Align["DataAlignmentGate (100% determinista)<br/>Verifica grano real y re-encuadra spec"]
    end

    subgraph Engine["3. Núcleo Spec-Driven (Fases 3–5)"]
        Align --> Ag3["Agente 3 · DataPrepEDAAgent<br/>CleaningPlan (~300 tok) → Compilador stdlib<br/>fetch.py + clean.py + test_data_schema.py"]
        Ag3 --> Ag4["Agente 4 · FeatureAndModelingAgent<br/>ModelingPlan (~400 tok) → Compilador sklearn/stdlib<br/>build_features.py + train.py + evaluate/inference"]
        Ag4 --> Ag5["Agente 5 · SkepticalSeniorReviewerAgent<br/>Veredicto 100% determinista (AST + numérico)<br/>+ 1 llamada final para MODEL_CARD.md"]
        Ag5 -->|"RETRY (máx. 2) o PIVOT"| Ag4
    end

    subgraph Release["4. Empaquetado, Auditoría Visual, CI y HITL"]
        Ag5 -->|"APPROVE_MODEL"| Ag6["Agente 6 · SoftwareCraftAndPublisherAgent<br/>Blueprint Jinja2 + bundle 100% entidades + LAUNCH_KIT.md"]
        Ag6 --> QGates["4 Quality Gates<br/>ruff · pytest AST · Secret/Size · UI Smoke"]
        QGates --> Ag7["Agente 7 · UXVisualReviewerAgent<br/>Playwright 1440px/390px + Visión"]
        Ag7 -->|"REVISE_UX"| Ag6
        Ag7 -->|"APPROVE_UX"| Deploy["Repo GitHub PRIVADO + Preview Vercel $0<br/>(o HF Spaces con auto-fallback Vercel)"]
        Deploy --> Ag8["Agente 8 · CIGuardianAgent<br/>Monitorea y auto-corrige GitHub Actions CI"]
        Ag8 --> PauseApprove["WAITING_HUMAN_APPROVAL<br/>Tarjeta ejecutiva + capturas en Telegram"]
        PauseApprove -->|"/revise"| Ag6
        PauseApprove -->|"/discard"| Discarded["DISCARDED (nada público)"]
        PauseApprove -->|"/approve"| GoLive["Repo + App PÚBLICOS + DNR --mark-published"]
    end
```

---

## Contratos y Responsabilidades por Agente

Cada fase consume contratos estrictos **Pydantic v2** guardados en `runs/<run_id>/artifacts/` y persiste checkpoints atómicos en `runs/<run_id>/checkpoint.json` para reanudación idempotente.

| Fase | Componente | Modo de Ejecución | Artefacto(s) | Responsabilidad y Gate Clave |
|---|---|---|---|---|
| **0. Triage** | `ChiefDSEditor` | LLM (`reasoning`) | `00_weekly_triage.json` | Rankea candidatos `accepted` + `unpublished` (7 días) ponderando **Impacto Comunitario (40%)**, **Rigor DS (35%)** y **Datos Abiertos (25%)** (`score >= 6.5`), promoviendo temas tabulares reales y armando cola fallback (#2/#3). |
| **1. Framing** | `BusinessFramingAgent` | LLM (`reasoning`) | `01_problem_spec.json` | Define `project_slug`, pregunta ejecutiva, familia DS, hipótesis, métrica primaria/ciudadana, **baseline explícito** y estrategia de split (con re-encuadre automático si el grano real difiere). |
| **2. Data Scout** | `OpenDataScoutAgent` | Conectores + LLM | `02_data_manifest.json` | Consulta `datos.gob.cl` (CKAN v3), `mindicador.cl`, World Bank, OWID y HF Datasets. Verifica `SHA-256`, `>= 30` filas, preámbulos CSV, rechaza HTML/WAF falso y evita colisiones de archivos. |
| **2.5 Alignment** | `DataAlignmentGate` | **100% Determinista** | `02_data_manifest.json` | Inspecciona el grano real en disco (`detected_grain`) antes de limpiar y dispara re-encuadre honesto si la pregunta no calza con los datos descargados. |
| **3. Data Prep & EDA** | `DataPrepEDAAgent` | **Spec-Driven** (`CleaningPlan` → compilador) | `03_eda_report.json`<br/>`03_cleaning_plan.json`<br/>`docs/DATA_DICTIONARY.md` | Compila determinísticamente `src/data/clean.py` + `fetch.py` y `tests/test_data_schema.py` inmutables: salta banners de ministerios (`header_row_index`), parsea miles chilenos (`1.581.397`), limpia pies de página (`Total Nacional`), soporta `mindicador_monthly_wide` y `left_join_on_key` no inflado, elimina agregados macro (`World`, `OWID_*`) y deduplica colineales (`|r| > 0.995`). |
| **4. Modeling** | `FeatureAndModelingAgent` | **Spec-Driven** (`ModelingPlan` → compilador) | `04_modeling_result.json`<br/>`04_modeling_plan.json` | Sanitiza el plan contra el CSV real y compila `build_features.py` + `train.py` (`evaluate.py`, `inference.py` y tests inmutables) en 3 modos: **regresión**, **clasificación** e **inferencia descriptiva/econométrica** (`OLS` estandarizado con p-valores e IC 95% + `Ridge`). Bloquea `MAPE` explosivo por diseño y verifica reproducibilidad en doble ejecución. |
| **5. Skeptical Review** | `SkepticalSeniorReviewerAgent` | **Veredicto Determinista** + 1 narrativa LLM final | `05_validation_card.json`<br/>`docs/MODEL_CARD.md` | Auditoría **AST + numérica** anti-leakage (`fit_transform` previo al split, `shift(-k)`, split aleatorio temporal, `R² > 0.995`, target en top features). Decide `APPROVE_MODEL` / `RETRY_MODELING` / `PIVOT_TO_STATISTICAL_INSIGHT` con **0 llamadas LLM** en reintentos/pivotes; llama al LLM una sola vez al aprobar para redactar `MODEL_CARD.md` (con respaldo determinista). |
| **6. Craft & Deploy** | `SoftwareCraftAndPublisherAgent` | Templates Jinja2 + copy editorial | `06_deployment_card.json`<br/>`docs/LAUNCH_KIT.md` | Genera el repo de portafolio, exporta el **100% de entidades/categorías** y KPIs compactos en español en `app/data/bundle.json`, corre los 4 Quality Gates, crea el repo **privado** en GitHub y despliega preview en **Vercel `$0`** (o HF Spaces con auto-fallback a Vercel ante `HTTP 402`). |
| **7. UX Visual Audit** | `UXVisualReviewerAgent` | Playwright + Visión LLM | `07_ux_review.json` | Audita la app real en **Chromium headless** (`1440px` Desktop y `390px` Mobile): errores de consola, HTTP 4xx/5xx, solapamientos geométricos, overflow horizontal/KPIs, columnas `snake_case` expuestas, truncamiento de categorías y crítica visual. |
| **8. CI Guardian** | `CIGuardianAgent` | GitHub API + auto-fix | `08_ci_guardian.json` | Monitorea el workflow real de **GitHub Actions** del repo privado recién creado. Si falla, diagnostica logs, normaliza rutas portables, aplica parches mínimos sin debilitar tests ni CI, valida los 4 Quality Gates y re-verifica hasta pasar en verde. |

---

## Guardarraíles Reputacionales y 4 Quality Gates

1. **Procedencia verificable (cero datos sintéticos):** todo dataset registra URL exacta, status HTTP, encoding, conteo de filas y `SHA-256` en `02_data_manifest.json` y `data/README.md`.
2. **Higiene estadística automática:** bloqueo de agregados jerárquicos (`World`, `OECD`, `Total Nacional`, `OWID_*`), límite de nulos (`<= 50%`) en columnas métricas, deduplicación de variables colineales (`|r| > 0.995`) y prohibición de `MAPE` crudo sobre targets con ceros o negativos.
3. **4 Quality Gates deterministas previos al push (`sandbox/quality_gates.py`):**
   - **Gate 1 — Linter (`ruff`):** `ruff check src app tests` en código 0.
   - **Gate 2 — Tests no triviales (`pytest` + AST):** `pytest -q` en verde verificando por AST que no existan aserciones vacías (`assert True`).
   - **Gate 3 — Seguridad y peso Git:** escáner de secretos (`AIza`, `nvapi-`, `gsk_`, `csk-`, `sk-or-`, `hf_`, `ghp_`, `github_pat_`, llaves privadas), bloqueo de `.env`, límite `< 25 MB` por archivo y `< 45 MB` total.
   - **Gate 4 — UI Smoke Test real:** sirve y valida el bundle estático de Vercel (`HTTP 200` + esquema e integridad de `app/data/bundle.json`) o levanta Streamlit (`/_stcore/health` HTTP 200 sin tracebacks).

---

## Pool Multi-LLM Gratuito (`$0`) y Resiliencia

Configurado en [`config/llm_providers.yaml`](config/llm_providers.yaml) y gestionado por [`src/dnr_ds_forge/llm/`](src/dnr_ds_forge/llm/):

- **4 proveedores gratuitos activos sin tarjeta:** **Google Gemini AI Studio**, **NVIDIA NIM**, **Groq** y **OpenRouter (`:free`)** (+ soporte opcional para **Cerebras** y **Mistral**).
- **Auto-descubrimiento en vivo (`discovery.py`):** consulta `/models` con caché de 24 h (`state/active_models_cache.json`) y excluye familias deprecadas (`gemini-1.0` a `gemini-2.5`) y modelos no aptos (embeddings, TTS, audio, imagen, moderación).
- **Enrutamiento inteligente (`router.py`):**
  - Perfiles `reasoning`, `coding` y `structured_fast`, con reordenamiento automático cuando el prompt excede los límites TPM de tiers gratuitos (`> 5,500` tokens estimados).
  - **Extractor JSON anti-truncamiento (`extract_json_payload`):** rechaza fragmentos accidentales embebidos dentro de código truncado (como `[2]` o `{}`), rota el modelo en fallo y regenera limpio desde el prompt original aumentando `max_tokens` en lugar de inflar prompts rotos.
- **Circuit-breaker y salud de llaves (`health_tracker.py`):**
  - Rotación multi-key por proveedor (`*_API_KEYS` separadas por coma).
  - Circuit-breaker por proveedor (`300s`) tras 2 fallos consecutivos `502`/`503`/`504`/timeout.
  - Cooldown granular por modelo en `HTTP 429` TPM (sin bloquear modelos hermanos del mismo proveedor) y presupuesto máximo de `600,000` tokens/run y `15` llamadas/fase.

---

## Estructura del Proyecto

<details open>
<summary><b>Árbol de <code>dnr-ds-forge</code></b></summary>

```text
dnr-ds-forge/
├── .github/workflows/
│   ├── ci.yml                               # Ruff + Pytest (125 tests) en push/PR a main
│   └── weekly_ds_forge.yml                  # workflow_dispatch (run | poll_telegram | resume | approve | ...)
├── config/
│   ├── forge.yaml                           # Ventana 7d, pesos triaje, límites sandbox/modeling/budget
│   └── llm_providers.yaml                   # Catálogo multi-LLM, anti-deprecación y prioridades por tier
├── deploy/
│   ├── macos/                               # LaunchAgents semanales y poller HITL de Telegram
│   └── cloudflare/telegram_resume_worker.js # Webhook opcional $0 Telegram -> GitHub Actions
├── templates/ds_repo_blueprint/             # Plantillas Jinja2 del portafolio (CI, docs, app Vercel/Streamlit)
├── src/dnr_ds_forge/
│   ├── cli.py                               # CLI `ds-forge` (Typer + Rich)
│   ├── config.py                            # Settings tipados (Pydantic Settings + YAML)
│   ├── contracts/                           # Contratos DNR, pipeline (00–08) y checkpoints atómicos
│   ├── llm/                                 # discovery, health_tracker, providers y FreeLLMRouter
│   ├── intake/                              # dnr_bridge.py (lectura y --mark-published local + GitHub API)
│   ├── sandbox/                             # venv_manager, code_runner y 4 quality_gates
│   ├── tools/                               # Conectores datos.gob.cl, mindicador.cl, WB/OWID/HF e inspector HTTP
│   ├── agents/                              # Agentes 0–8 + DataAlignmentGate
│   ├── publishers/                          # github_manager, vercel_deployer y hf_spaces_deployer
│   ├── hitl/                                # telegram_gateway.py (tarjetas HTML, capturas y parser seguro)
│   └── orchestrator/                        # engine.py (máquina de estados, checkpoints, HITL y fallback)
├── tests/                                   # 15 suites deterministas (125 tests)
├── .env.example                             # Plantilla de credenciales y rutas
└── pyproject.toml                           # Python >=3.11, Ruff, Pytest y script `ds-forge`
```

</details>

<details>
<summary><b>Estructura de cada repositorio semanal generado (<code>github.com/&lt;owner&gt;/&lt;project-slug&gt;</code>)</b></summary>

```text
<project-slug>/
├── .github/workflows/ci.yml     # CI propio: ruff + pytest en Ubuntu Python 3.11
├── app/                         # Web estática ultrarrápida (Vercel + bundle.json) o Streamlit (HF Spaces)
├── data/
│   ├── README.md                # Procedencia oficial, URLs, fechas y hashes SHA-256
│   ├── 02_data_manifest.json    # Manifiesto portable con rutas relativas
│   └── processed/               # dataset_clean.csv, eda_summary.json, 03_cleaning_plan.json, predictions.csv
├── docs/
│   ├── DATA_DICTIONARY.md       # Variables, unidades, fuente y transformaciones reales
│   ├── MODEL_CARD.md            # Metodología, splits, baseline vs modelo/inferencia, supuestos y límites
│   └── LAUNCH_KIT.md            # Borradores listos para LinkedIn, Reddit (r/chile, r/datascience) y X
├── models/                      # best_model.joblib, modeling_metrics.json, 04_modeling_plan.json
├── src/                         # data/ (fetch, clean), features/ (build_features), models/ (train, evaluate, inference)
├── tests/                       # test_data_schema.py, test_features_and_model.py, test_app_logic.py
├── Makefile                     # make setup, data, train, test, app
├── pyproject.toml               # Dependencias, Ruff y Pytest
└── README.md                    # Portada ejecutiva: Pregunta → Hallazgo → App en Vivo → Reproducción
```

</details>

---

## Instalación y Configuración

### 1. Entorno local

Requiere **Python 3.11+** y [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
playwright install chromium
```

### 2. Variables de entorno (`.env`)

```bash
cp .env.example .env
chmod 600 .env
```

| Grupo | Variables | Notas |
|---|---|---|
| **Pool LLM (`$0`)** | `GEMINI_API_KEYS`, `NVIDIA_API_KEYS`, `GROQ_API_KEYS`, `OPENROUTER_API_KEYS` | Aceptan múltiples claves separadas por coma. En OpenRouter activa endpoints gratuitos en `openrouter.ai/settings/privacy`. Opcionales: `CEREBRAS_API_KEYS`, `MISTRAL_API_KEYS`. |
| **Puente DNR** | `DNR_LOCAL_HISTORY_PATH`, `DNR_LOCAL_REPO_PATH`, `DNR_GITHUB_REPO` | Lee `../DNR/data/history.json` localmente con fallback automático vía GitHub API (`surzua/DNR`). |
| **Telegram HITL** | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Allowlist estricta: ignora cualquier otro chat ID. |
| **Publicación** | `GITHUB_OWNER`, `GITHUB_PAT`, `VERCEL_TOKEN`, `HF_USERNAME`, `HF_TOKEN` | En GitHub Actions usa `FORGE_GH_PAT` (Secret) y `FORGE_GH_OWNER` (Variable), ya que GitHub reserva el prefijo `GITHUB_`. |

---

## Comandos CLI (`ds-forge`)

```bash
# Diagnóstico de proveedores LLM gratuitos y modelos activos descubiertos en vivo
ds-forge llm check
ds-forge llm check --probe

# Triaje semanal (ventana de 7 días de DNR)
ds-forge triage --window-days 7

# Corrida completa en dry-run local (sin crear repo ni desplegar)
ds-forge run --window-days 7 --stop-after packaging --dry-run

# Corrida real (repo privado + preview Vercel $0 + auditoría UX/CI + tarjeta Telegram)
ds-forge run --window-days 7 --stop-after packaging --platform vercel --notify

# Reanudar desde checkpoint, aplicar feedback o saltar candidato
ds-forge resume <run_id> --stop-after packaging --publish
ds-forge revise <run_id> "Agregar filtro por región en el gráfico principal"
ds-forge skip <run_id>

# Estado, notificaciones y aprobación/descarte manual
ds-forge status [run_id]
ds-forge notify [run_id] --screenshots
ds-forge approve [run_id]
ds-forge discard [run_id] --delete-private-repo

# Escucha HITL desde Telegram
ds-forge poll-telegram --once
ds-forge poll-telegram --watch --interval 15

# Auditorías individuales (Quality Gates, Agente 7 UX y Agente 8 CI)
ds-forge check-gates workspaces/<project-slug> --platform vercel
ds-forge audit-ux --workspace workspaces/<project-slug> --platform vercel
ds-forge audit-ci [run_id] --max-fixes 2 --notify
```

---

## Control Bidireccional por Telegram (HITL)

Solo procesa mensajes provenientes del `TELEGRAM_CHAT_ID` autorizado:

| Comando | Acción |
|---|---|
| `/status` | Reporta `run_id`, estado, fase actual, proyecto activo, tokens consumidos y links de preview/producción. |
| `/key NOMBRE=VALOR` | Guarda de forma segura la credencial solicitada en `.env` (`chmod 600`) y reanuda `DATA_SCOUT`. |
| `/skip` | Descarta el candidato bloqueado y reinicia `FRAMING` con el siguiente candidato de la cola fallback (#2 o #3). |
| `/revise <instrucción>` | Re-ejecuta Agente 6 + 4 Quality Gates + Agente 7 (UX) aplicando tu feedback y actualiza el preview privado. |
| `/approve` | Promueve el repo de GitHub a **público** (con `homepage` y `topics`), pasa la app a producción pública, marca la oportunidad como `published` en DNR y envía los links finales + `LAUNCH_KIT.md`. |
| `/discard` | Marca la corrida como `DISCARDED` sin exponer nada públicamente. |

---

## Operación Semanal Automática (`Lunes 01:00 AM America/Santiago`)

<details>
<summary><b>Opción A — GitHub Actions + <code>cron-job.org</code> (recomendada en la nube, <code>$0</code>)</b></summary>

- **Workflow:** [`.github/workflows/weekly_ds_forge.yml`](.github/workflows/weekly_ds_forge.yml) soporta `workflow_dispatch` con acciones `run`, `poll_telegram`, `resume`, `approve`, `status`, `skip`, `discard` y `revise`, plataforma por defecto `vercel`, caché liviana de `runs/` + `state/` (sin `.venv`) + caché `uv`, Chromium para Agente 7 y alerta a Telegram ante fallos.
- **Secrets requeridos:** `GEMINI_API_KEYS`, `NVIDIA_API_KEYS`, `GROQ_API_KEYS`, `OPENROUTER_API_KEYS`, `FORGE_GH_PAT`, `VERCEL_TOKEN`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` *(opcionales: `HF_TOKEN`, `CEREBRAS_API_KEYS`, `MISTRAL_API_KEYS`)*.
- **Variables opcionales:** `FORGE_GH_OWNER` (`surzua`), `DNR_GITHUB_REPO` (`surzua/DNR`), `HF_USERNAME`.
- **Cron semanal:** configura `cron-job.org` cada lunes `01:00 AM America/Santiago` contra `dispatches` del workflow con `{"ref": "main", "inputs": {"action": "run", "platform": "vercel"}}`.
- **Webhook Telegram `$0` (opcional):** despliega [`deploy/cloudflare/telegram_resume_worker.js`](deploy/cloudflare/telegram_resume_worker.js) en Cloudflare Workers para despachar comandos HITL directo a GitHub Actions.

</details>

<details>
<summary><b>Opción B — macOS <code>launchd</code> (operación local)</b></summary>

```bash
cp deploy/macos/com.surzua.dnr-ds-forge.plist ~/Library/LaunchAgents/
cp deploy/macos/com.surzua.dnr-ds-forge-telegram.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.surzua.dnr-ds-forge.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.surzua.dnr-ds-forge-telegram.plist
```

</details>

---

## Tests, Linting y CI

La suite cubre **125 tests deterministas** en **15 módulos** (router multi-LLM anti-truncamiento y circuit-breaker, puente DNR y triaje, inspector de datos abiertos y preámbulos chilenos, `DataAlignmentGate`, compiladores *Spec-Driven* de `CleaningPlan` y `ModelingPlan`, auditoría AST+numérica y decisión determinista de `SkepticalSeniorReviewerAgent`, 4 Quality Gates, publishers Vercel/HF, Agente 7 UX en Chrome headless, Agente 8 CI Guardian y checkpoints/HITL end-to-end), ejecutados en cada push/PR en [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

```bash
ruff check src tests
pytest tests/ -v
```
