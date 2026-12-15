# Plan Maestro de Arquitectura e Implementación: `dnr-ds-forge`

## 1. Objetivo y Alcance del Proyecto

Construir **`dnr-ds-forge`** en `/Users/sebastianfelipeurzuaborquez/Proyectos/dnr-ds-forge` (repositorio remoto `github.com/surzua/dnr-ds-forge`): un **estudio autónomo multi-agente de Data Science** encadenado aguas abajo de [DNR](/Users/sebastianfelipeurzuaborquez/Proyectos/DNR/README.md), diseñado para transformar la mejor oportunidad semanal detectada por el radar en un **proyecto completo de Data Science de nivel portafolio senior** que maximice **impacto en la comunidad y posicionamiento profesional (`darme a conocer`)**.

### Ciclo Operativo Acordado (End-to-End)
1. **Lunes a Domingo:** `DNR` opera normalmente todos los días recolectando señales de Chile y el mundo, evaluando oportunidades y acumulándolas en `/Users/sebastianfelipeurzuaborquez/Proyectos/DNR/data/history.json` (`surzua/DNR`).
2. **Lunes a las 01:00 AM (`America/Santiago`):** `dnr-ds-forge` despierta vía cron confiable (`launchd` en macOS y/o `cron-job.org` → `workflow_dispatch` en GitHub Actions), lee todas las oportunidades con `evaluation_status == "accepted"` y `publication_status == "unpublished"` de los últimos **7 días** (ventana completa lunes–domingo) y selecciona la de **mayor impacto comunitario + potencial real de Data Science**.
3. **Madrugada del Lunes (01:00 – ~01:45 AM):** Los agentes recorren las fases CRISP-DM (Problema de Negocio → Descubrimiento y Descarga de Datos Abiertos → Limpieza y EDA → Feature Engineering y Modelamiento → Revisión Escéptica Senior → Empaquetado bajo buenas prácticas + Preview) usando un **Pool de 4 proveedores de LLMs gratuitos sin tarjeta** (más soporte opcional para proveedores adicionales) con rotación multi-credencial y auto-descubrimiento de modelos vigentes (no deprecados).
4. **Intervención Humana Mínima por Telegram:** Solo pausa y guarda `checkpoint.json` (gastando 0 recursos en espera) si:
   - Una fuente de datos indispensable exige registro, suscripción, API key o descarga manual (dándote opción de enviar la credencial `/key` o saltar automáticamente al Candidato #2 de la semana con `/skip`).
   - El proyecto terminó todos sus *Quality Gates* (`ruff`, `pytest`, anti-leakage, escaneo de secretos y smoke test de UI), creó el **repositorio privado** en `github.com/surzua/<project-slug>` y desplegó el **preview vivo** en **Hugging Face Spaces (Streamlit)** o **Vercel**.
5. **Lunes en la Mañana (Hora Punta LinkedIn / Reddit):** Recibes en tu Telegram la tarjeta ejecutiva con métricas, link al repo privado, link al preview y el `LAUNCH_KIT.md` (borradores listos para LinkedIn, Reddit `r/chile` / `r/datascience` y X). Al responder `/approve`, el sistema pasa el repo y la app a **Público** y marca la oportunidad como publicada en DNR (`--mark-published <id> --product-url <url>`).

---

## 2. Decisiones Arquitectónicas y Guardarraíles No Negociables

> [!IMPORTANT]
> **Decisiones Cerradas:**
> - **Ubicación local y remota:** `/Users/sebastianfelipeurzuaborquez/Proyectos/dnr-ds-forge` → `github.com/surzua/dnr-ds-forge`.
> - **Alcance de Data Science:** **DS Amplio** orientado a máximo impacto comunitario: ML supervisado tabular, series de tiempo / forecasting, clustering espacial/comunal, detección de anomalías, inferencia estadística/econométrica u optimización/simulación empírica con datos abiertos reales (descartando meras calculadoras de reglas fijas sin datos).
> - **Pool Multi-LLM Gratuito (4 proveedores `$0` sin tarjeta):** Google Gemini AI Studio, NVIDIA NIM, Groq y OpenRouter (`:free`), con soporte opcional para Cerebras/Mistral si en el futuro agregas medio de pago, y descubrimiento dinámico vía `/models` para excluir automáticamente cualquier modelo deprecado.
> - **Despliegue Dual 100% vía API (\$0):** **Hugging Face Spaces** (para apps Streamlit con Python/inferencia viva) + **Vercel** (para frontends ligeros ultrarrápidos con datos/predicciones precomputadas).
> - **Horario Semanal:** **Lunes 01:00 AM (`America/Santiago`)** sobre ventana de 7 días de DNR.
> - **Construcción:** **MVP Funcional por Capas (Capas 1 a 5)** cubriendo el 100% del sistema diseñado.

> [!WARNING]
> **Guardarraíles Reputacionales Inquebrantables (Protección de Marca Personal):**
> 1. **Cero Datos Sintéticos/Inventados:** Prohibido fabricar CSVs o simular datos reales si falla una descarga. Todo archivo crudo descargado debe registrarse con URL exacta, headers HTTP, fecha de descarga y hash `SHA-256` en `02_data_manifest.json` y `data/README.md`.
> 2. **Cero ML Forzado o Data Leakage:** Todo modelamiento exige split temporal (`TimeSeriesSplit`) cuando hay eje temporal o grupal (`GroupKFold`) cuando hay entidades repetidas, y comparación obligatoria frente a un **Baseline Honesto**. Si el modelo complejo no mejora al baseline o presenta señales de leakage (`R² > 0.995` sospechoso, variables post-evento), el Agente Revisor Escéptico bloquea el modelo o pivota el proyecto hacia un hallazgo estadístico/descriptivo transparente.
> 3. **Cero "AI Slop" en GitHub:** Ningún repositorio se crea en GitHub si antes no aprueba en sandbox local los **4 Quality Gates** (`ruff`, `pytest` con tests no triviales, escáner de secretos/archivos `<45 MB` y *smoke test* HTTP real de la app).

---

## 3. Guía Paso a Paso de Credenciales Gratuitas (`$0`)

Ya dispones de **Google Gemini AI Studio** (`GEMINI_API_KEYS`), **NVIDIA NIM** (`NVIDIA_API_KEYS`) y **Telegram** (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`). Así obtienes el resto sin costo:

### 3.1 Proveedores LLM Gratuitos Adicionales

| Proveedor | Variable en `.env` | Pasos Exactos y Configuración Crítica | Rol Principal en `dnr-ds-forge` |
|---|---|---|---|
| **Groq** | `GROQ_API_KEYS` | 1. Ingresa a https://console.groq.com (login con Google/GitHub, sin tarjeta).<br>2. Ve a **API Keys → Create API Key** y copia la clave (`gsk_...`). | Inferencia ultrarrápida (`structured_fast`, reparación de JSON, triaje con Llama-3.3-70B / Qwen). |
| **Cerebras** *(Opcional)* | `CEREBRAS_API_KEYS` | 1. Ingresa a https://cloud.cerebras.ai.<br>2. **Requiere tarjeta:** Actualmente otorga un crédito promocional de \$5 USD válido por 30 días (sin plan gratuito perpetuo sin tarjeta).<br>3. Ve a **API Keys → Generate New Key** (`csk-...`). | Velocidad extrema (~2,000 tok/s) para iteraciones de código, EDA y autocorrección de tests (opcional si prefieres evitar tarjeta). |
| **Mistral / Codestral** *(Descartado)* | `MISTRAL_API_KEYS`<br>`CODESTRAL_API_KEYS` *(opcional)* | Exige configurar medio de pago / suscripción en Workspace / Billing (sin billing responde `HTTP 402` en inferencia). No necesario en el pool gratuito. | *Opcional si agregas billing en el futuro.* |
| **OpenRouter** | `OPENROUTER_API_KEYS` | 1. Ingresa a https://openrouter.ai.<br>2. **Paso crítico obligatorio:** Ve a https://openrouter.ai/settings/privacy y **activa** las opciones de permitir endpoints gratuitos que registran prompts (como solo procesamos noticias públicas y datos abiertos, es 100% seguro; sin activarlo, los modelos `:free` fallan con `404 Data Policy`).<br>3. Ve a **Keys → Create Key** (`sk-or-v1-...`). | Fallback universal multi-modelo (`:free`). |
| **GitHub Models** *(Retirado)* | `—` | Servicio descontinuado oficialmente por GitHub el 30 de julio de 2026; ya no se utiliza en el pool. | *No aplica (retirado).* |

### 3.2 Credenciales de Publicación Automática (necesarias desde la Capa 4)

1. **GitHub Personal Access Token (`GITHUB_PAT`):**
   - GitHub → **Settings → Developer settings → Personal access tokens**.
   - Permisos: `repo` y `workflow` en tu cuenta `surzua` (para crear repos privados, hacer push, pasarlos a públicos y actualizar `surzua/DNR` al publicar).
2. **Hugging Face Write Token (`HF_TOKEN`):**
   - https://huggingface.co/settings/tokens → **Create new token** → tipo **`Write`** (`hf_...`). Permite crear y desplegar Spaces con SDK Streamlit/Docker 100% por API.
3. **Vercel API Token (`VERCEL_TOKEN`):**
   - https://vercel.com/account/tokens (cuenta Hobby gratuita) → **Create Token** → copiar token para despliegues automáticos vía REST API v13.

---

## 4. Arquitectura del Sistema y Flujo de Estados

```mermaid
flowchart TD
    Cron["Cron Lunes 01:00 AM America/Santiago (launchd o cron-job.org)"] --> CLI["ds-forge run --window-days 7"]
    CLI --> Bridge["DNRBridge: Lee DNR/data/history.json (accepted + unpublished)"]
    Bridge --> Ag0["Agente 0: ChiefDSEditor (Ranking Impacto Comunidad + Rigor DS + Datos Abiertos)"]
    Ag0 -->|"Top 1 Activo + Cola Fallback (Top 2, Top 3)"| Ag1["Agente 1: BusinessFramingAgent"]
    Ag1 -->|"01_problem_spec.json"| Ag2["Agente 2: OpenDataScoutAgent + Conectores Abiertos"]

    Ag2 -->|"¿Datos accesibles y válidos (SHA-256, filas mínimas)?"| CheckData{"Gate de Datos"}
    CheckData -->|"Requiere API Key / Login / Suscripción"| PauseData["Estado: WAITING_HUMAN_INPUT (Guarda checkpoint y envía Telegram)"]
    PauseData -->|"/key VALOR"| Ag2
    PauseData -->|"/skip (Pasa a Top 2)"| Ag1
    CheckData -->|"Datos Abiertos Verificados"| Ag3["Agente 3: DataPrepEDAAgent (Sandbox .venv)"]

    Ag3 -->|"03_eda_report.json + DATA_DICTIONARY.md + pytest data"| Ag4["Agente 4: FeatureAndModelingAgent (Baseline vs ML/Stats)"]
    Ag4 -->|"04_modeling_result.json + Artefactos + SHAP"| Ag5["Agente 5: SkepticalSeniorReviewerAgent"]

    Ag5 -->|"Veredicto Auditoría"| CheckModel{"Gate Anti-Leakage y Valor"}
    CheckModel -->|"RETRY_MODELING (máx 2 iteraciones)"| Ag4
    CheckModel -->|"PIVOT_TO_STATISTICAL_INSIGHT"| Ag4
    CheckModel -->|"APPROVE_MODEL + MODEL_CARD.md"| Ag6["Agente 6: SoftwareCraftAndPublisherAgent"]

    Ag6 --> QGates["4 Quality Gates: ruff + pytest + secret-scan + UI smoke test"]
    QGates --> PrivGH["Crea Repo GitHub PRIVADO: surzua/<slug>"]
    PrivGH --> RouteApp{"Router de Despliegue"}
    RouteApp -->|"Python Vivo / Simulador ML"| HF["Hugging Face Space Preview (Streamlit)"]
    RouteApp -->|"Precomputable / Carga <1s Móvil"| VC["Vercel Preview Deployment"]

    HF --> PauseApprove["Estado: WAITING_HUMAN_APPROVAL (Tarjeta Telegram + LAUNCH_KIT.md)"]
    VC --> PauseApprove

    PauseApprove -->|"/revise 'instrucción'"| Ag6
    PauseApprove -->|"/discard"| Archived["Estado: DISCARDED (Mantiene privado o elimina preview)"]
    PauseApprove -->|"/approve"| GoLive["Pasa Repo y App a PÚBLICO + DNR --mark-published"]
```

---

## 5. Estructura Exacta de Archivos de `dnr-ds-forge`

```text
dnr-ds-forge/
├── IMPLEMENTATION_PLAN.md              # Este documento maestro de referencia
├── README.md                           # Guía de operación, CLI y despliegue
├── pyproject.toml                      # Python >=3.11, dependencias, ruff, pytest y entrypoint `ds-forge`
├── .env.example                        # Variables documentadas con soporte multi-credencial
├── .gitignore                          # Excluye .env, workspaces/, runs/, state/
├── config/
│   ├── forge.yaml                      # Parámetros operativos (ventana 7d, pesos triaje, límites sandbox)
│   └── llm_providers.yaml              # Catálogo de proveedores, perfiles y filtros anti-deprecación
├── deploy/
│   ├── macos/
│   │   └── com.surzua.dnr-ds-forge.plist   # LaunchAgent macOS: Lunes 01:00 AM America/Santiago
│   └── cloudflare/
│       └── telegram_resume_worker.js       # Micro-webhook opcional ($0) para reanudar GitHub Actions desde Telegram
├── .github/
│   └── workflows/
│       ├── ci.yml                      # Linter + tests deterministas en cada push/PR
│       └── weekly_ds_forge.yml         # Workflow por workflow_dispatch (disparado por cron-job.org Lunes 01:00 CLT)
├── templates/
│   └── ds_repo_blueprint/              # Plantillas Jinja2 para cada repositorio semanal generado
│       ├── .github/workflows/ci.yml.j2
│       ├── Makefile.j2
│       ├── pyproject.toml.j2
│       ├── .gitignore.j2
│       ├── README.md.j2
│       ├── docs/
│       │   ├── DATA_DICTIONARY.md.j2
│       │   ├── MODEL_CARD.md.j2
│       │   └── LAUNCH_KIT.md.j2
│       ├── app_streamlit/
│       │   ├── Dockerfile.j2
│       │   └── main.py.j2
│       └── app_vercel/
│           ├── vercel.json.j2
│           ├── index.html.j2
│           └── app.js.j2
├── src/
│   └── dnr_ds_forge/
│       ├── __init__.py
│       ├── cli.py                      # Comandos: `run`, `resume`, `triage`, `llm check`, `poll-telegram`
│       ├── config.py                   # Configuración tipada (Pydantic Settings + YAML)
│       ├── contracts/
│       │   ├── __init__.py
│       │   ├── dnr_models.py           # Lectura compatible de HistoryEntry de DNR v0.2/v0.3
│       │   ├── pipeline_contracts.py   # Contratos Pydantic v2 entre los 7 agentes
│       │   └── run_state.py            # Estado serializable de corrida y checkpoints atómicos
│       ├── llm/
│       │   ├── __init__.py
│       │   ├── discovery.py            # Consulta `/models` en vivo y descarta modelos deprecados o pagos
│       │   ├── health_tracker.py       # Rotación multi-key, cooldowns 429 (RPM vs RPD) y presupuesto de tokens
│       │   ├── providers.py            # Clientes: google-genai + OpenAI-compatible REST (NVIDIA, Groq, Cerebras, Mistral, OpenRouter)
│       │   └── router.py               # FreeLLMRouter con validación Pydantic y bucle de auto-reparación JSON
│       ├── intake/
│       │   ├── __init__.py
│       │   └── dnr_bridge.py           # Puente lectura/escritura con DNR (local ../DNR y GitHub API surzua/DNR)
│       ├── sandbox/
│       │   ├── __init__.py
│       │   ├── venv_manager.py         # Gestión de .venv aislado para cada proyecto semanal generado
│       │   ├── code_runner.py          # Subprocesos con timeout, truncado inteligente de logs y self-healing (máx 3 intentos)
│       │   └── quality_gates.py        # 4 Quality Gates deterministas previos a GitHub
│       ├── tools/
│       │   ├── __init__.py
│       │   ├── ckan_chile.py           # Búsqueda y descarga en datos.gob.cl (API CKAN v3)
│       │   ├── economic_chile.py       # Series históricas mindicador.cl (UF, IPC, UTM, Dólar, TPM, Imacec)
│       │   ├── global_open_data.py     # World Bank API, Our World in Data, HuggingFace Datasets
│       │   └── http_data_inspector.py  # Descarga segura, SHA-256, detección WAF/Cloudflare/HTML falso y sniffing CSV/XLSX
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── base.py                 # Clase base con logging estructurado, conteo de tokens y guardado de artefactos
│       │   ├── triage_editor.py        # Agente 0: Selección semanal (Impacto Comunidad 40% + Rigor DS 35% + Datos Abiertos 25%)
│       │   ├── business_framing.py     # Agente 1: Formulación problema DS, hipótesis, baseline y métricas
│       │   ├── data_scout.py           # Agente 2: Descubrimiento, descarga real y manifiesto SHA-256 (o pausa HITL)
│       │   ├── data_prep_eda.py        # Agente 3: Limpieza reproducible, diccionario de datos, tests y EDA
│       │   ├── feature_modeler.py      # Agente 4: Ingeniería de variables, splits anti-leakage, baseline + modelos + SHAP
│       │   ├── skeptical_reviewer.py   # Agente 5: Auditoría senior anti-leakage, veredicto y MODEL_CARD.md
│       │   └── craft_publisher.py      # Agente 6: Construcción repo final, UI Streamlit/Vercel, tests y LAUNCH_KIT.md
│       ├── publishers/
│       │   ├── __init__.py
│       │   ├── github_manager.py       # API GitHub: crear repo privado, push, publicar, topics y homepage
│       │   ├── hf_spaces_deployer.py   # API huggingface_hub: crear/actualizar Space Streamlit preview y público
│       │   └── vercel_deployer.py      # API Vercel v13: despliegue preview y promoción a producción
│       ├── hitl/
│       │   ├── __init__.py
│       │   └── telegram_gateway.py     # Mensajería HTML + parser seguro de comandos entrantes
│       └── orchestrator/
│           ├── __init__.py
│           └── engine.py               # Máquina de estados principal, manejo de errores y reanudación idempotente
└── tests/
    ├── fixtures/
    │   └── sample_dnr_history.json
    ├── test_llm_discovery_and_router.py
    ├── test_dnr_bridge_and_triage.py
    ├── test_open_data_inspector.py
    ├── test_sandbox_and_quality_gates.py
    ├── test_skeptical_reviewer_leakage.py
    ├── test_publishers_mock.py
    └── test_orchestrator_checkpoint_resume.py
```

---

## 6. Especificación Detallada de Componentes Clave

### 6.1 Plantilla Exacta de `.env.example`

```dotenv
# ==============================================================================
# 1. POOL DE LLMs GRATUITOS (soporta múltiples keys separadas por coma)
# ==============================================================================
# Google AI Studio (también acepta GEMINI_API_KEY singular por compatibilidad con DNR)
GEMINI_API_KEYS=
# NVIDIA NIM (build.nvidia.com - también acepta NVIDIA_API_KEY singular)
NVIDIA_API_KEYS=
# Groq Cloud (console.groq.com)
GROQ_API_KEYS=
# Opcional (requieren medio de pago): Cerebras / Mistral
CEREBRAS_API_KEYS=
MISTRAL_API_KEYS=
CODESTRAL_API_KEYS=
# OpenRouter (:free endpoints - requiere activar privacy toggle en openrouter.ai/settings/privacy)
OPENROUTER_API_KEYS=

# ==============================================================================
# 2. PUENTE CON DNR (Data Newsjacking Radar)
# ==============================================================================
DNR_LOCAL_HISTORY_PATH=/Users/sebastianfelipeurzuaborquez/Proyectos/DNR/data/history.json
DNR_LOCAL_REPO_PATH=/Users/sebastianfelipeurzuaborquez/Proyectos/DNR
DNR_GITHUB_REPO=surzua/DNR

# ==============================================================================
# 3. HUMAN-IN-THE-LOOP (Telegram Bidireccional)
# ==============================================================================
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=

# ==============================================================================
# 4. PUBLICACIÓN AUTOMÁTICA (GitHub + Hugging Face Spaces + Vercel)
# ==============================================================================
GITHUB_OWNER=surzua
GITHUB_PAT=
HF_USERNAME=
HF_TOKEN=
VERCEL_TOKEN=
```

### 6.2 Estrategia Anti-Deprecación en el Router Multi-LLM (`src/dnr_ds_forge/llm/`)

1. **Descubrimiento Dinámico (`discovery.py`):**
   - Consulta los endpoints de listado de modelos (`/v1/models` y `genai_client.models.list()`) y cachea resultados válidos por 24h en `state/active_models_cache.json`.
   - **Reglas de filtrado por proveedor:**
     - **Gemini:** Excluye familias retiradas (`gemini-1.0*`, `gemini-1.5*`, `gemini-2.0*`, `gemini-2.5*`) y modelos exclusivos de pago si la key es gratuita; prioriza dinámicamente modelos vigentes de la cuenta (`gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.7-flash`, `gemini-3.6-flash`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemma-4*`).
     - **NVIDIA NIM:** Descubre slugs activos en `https://integrate.api.nvidia.com/v1/models` priorizando familias de razonamiento y código (`deepseek-ai/*`, `qwen/*coder*`, `qwen/*`, `nvidia/*nemotron*`, `meta/llama-3.3-70b-instruct` y sucesores activos).
     - **OpenRouter:** Selecciona dinámicamente modelos con `pricing.prompt == "0"` y `pricing.completion == "0"` (todos los `:free` disponibles ese día).
     - **Groq / OpenRouter (y opcionales):** Verifica disponibilidad real de modelos activos (p. ej. `openai/gpt-oss-120b`, `qwen/qwen3.8-27b` en Groq; `:free` no rate-limited en OpenRouter) antes de enrutar, excluyendo modelos TTS/guard/embed.
2. **Enrutamiento por Perfil (`CapabilityTier`):**
   - `REASONING` (Triage, Framing, Revisor Escéptico): prioriza modelos con mayor capacidad analítica (`gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3-flash-preview`, `openai/gpt-oss-120b` en Groq, `qwen/qwen4-35b-a3b` / `nemotron-3.5` en NVIDIA/OpenRouter).
   - `CODING` (Scout, Data Prep, Feature/Modeler, App Builder): prioriza especialistas en código y generación fiable (`qwen/qwen4-35b-a3b` y `nemotron-3.5-lightning` en NVIDIA, `qwen/qwen3.8-27b` / `openai/gpt-oss-120b` en Groq, `gemini-3.8-flash` / `gemini-3.5-flash-lite` en Gemini, `:free` en OpenRouter).
   - `STRUCTURED_FAST` (Reparación de JSON Schema, parsing rápido): prioriza baja latencia (`openai/gpt-oss-20b` en Groq, `gemini-3.5-flash-lite`, `nvidia/nemotron-3.5-lightning:free`).
3. **Rotación Multi-Key y Cooldowns (`health_tracker.py`):**
   - Si la `Key #1` de un proveedor recibe `HTTP 429`:
     - Si es límite por minuto (`RPM`), entra en cooldown por `65s` (o `Retry-After`) y la petición salta en el acto a `Key #2` o al siguiente proveedor del perfil.
     - Si el mensaje indica cuota diaria agotada (`RPD` / `daily limit`), queda en cooldown hasta las `00:05 UTC` sin bloquear el resto del pool.
   - **Presupuesto por Corrida (`TokenBudgetGuard`):** Límite configurable (ej. `600,000` tokens totales por corrida semanal y máximo `15` llamadas LLM por fase) para impedir bucles descontrolados.

### 6.3 Contratos Pydantic v2 entre Fases (`src/dnr_ds_forge/contracts/pipeline_contracts.py`)

Cada agente lee únicamente los contratos JSON previos desde `runs/<run_id>/artifacts/` y escribe su propio contrato validado:

| Fase | Artefacto Generado | Campos Clave Obligatorios | Gate para Avanzar |
|---|---|---|---|
| **0. Triage** | `00_weekly_triage.json` | `window_start_utc`, `window_end_utc`, `selected_primary`, `fallback_queue` (Top 2 y Top 3), desglose `community_impact` (40%), `ds_rigor` (35%), `open_data_viability` (25%). | Al menos 1 oportunidad `accepted` + `unpublished` con `composite_score >= 6.5`. |
| **1. Framing** | `01_problem_spec.json` | `project_slug`, `executive_question`, `ds_task_family`, `hypotheses`, `primary_ds_metric`, `baseline_definition`, `business_or_citizen_metric`, `explicit_non_goals`. | Slug válido, métrica técnica + métrica ciudadana definidas y baseline explícito. |
| **2. Data Scout** | `02_data_manifest.json` | `status` (`ready` / `waiting_human_input` / `unviable`), lista `verified_files` con `source_url`, `sha256`, `row_count`, `column_names`, licencia. | Archivos existen en disco, `row_count >= 30`, no son páginas HTML/403 disfrazadas, `SHA-256` calculado. |
| **3. Data Prep & EDA** | `03_eda_report.json` + `docs/DATA_DICTIONARY.md` | Scripts `src/data/fetch.py` y `src/data/clean.py`, estadísticas clave, outliers, cobertura temporal y hallazgos descriptivos preliminares. | Ejecución limpia en `.venv` del proyecto + `pytest tests/test_data_schema.py` en verde. |
| **4. Modeling** | `04_modeling_result.json` | Estrategia de split (`temporal` / `grouped` / `stratified`), métricas de baseline vs. candidatos, importancias/SHAP, ruta a modelo o predicciones exportadas. | Reproducibilidad verificada ejecutando `python -m src.models.train` en subproceso limpio. |
| **5. Skeptical Review** | `05_validation_card.json` + `docs/MODEL_CARD.md` | `decision` (`APPROVE_MODEL`, `RETRY_MODELING`, `PIVOT_TO_STATISTICAL_INSIGHT`), `leakage_audit_passed`, comparación honesta vs. baseline, impacto traducido a lenguaje ciudadano y limitaciones. | `leakage_audit_passed == True` y narrativa honesta coherente con los números reales. |
| **6. Packaging & Preview** | `06_deployment_card.json` + `docs/LAUNCH_KIT.md` | `target_platform` (`hf_spaces` o `vercel`), `private_github_url`, `preview_app_url`, resultados de los 4 Quality Gates y textos de lanzamiento para redes. | Los **4 Quality Gates** en verde + repo privado creado + URL preview respondiendo `HTTP 200`. |

### 6.4 Estructura Estándar de Cada Repositorio Semanal Generado (`github.com/surzua/<project-slug>`)

```text
<project-slug>/
├── .github/workflows/ci.yml     # CI público: ejecuta ruff + pytest en cada push
├── app/                         # App Streamlit (HF Spaces) o Web interactiva rápida (Vercel)
├── data/
│   ├── README.md                # Procedencia oficial, URLs exactas, fechas de corte y hashes SHA-256
│   └── processed/               # Dataset limpio/agregado ligero (<10 MB) para reproducibilidad inmediata
├── docs/
│   ├── DATA_DICTIONARY.md       # Tabla completa de variables, unidades, fuente y transformaciones
│   ├── MODEL_CARD.md            # Metodología, split usado, métricas vs baseline, supuestos y límites
│   └── LAUNCH_KIT.md            # Borrador listo para LinkedIn, Reddit (r/chile, r/datascience) y X
├── src/
│   ├── data/                    # fetch.py y clean.py modulares y tipados
│   ├── features/                # build_features.py sin data leakage
│   └── models/                  # train.py, evaluate.py e inference.py
├── tests/                       # test_data_schema.py, test_features_and_model.py, test_app_logic.py
├── Makefile                     # make setup, make data, make train, make test, make app
├── pyproject.toml               # Dependencias exactas, configuración de ruff y pytest
└── README.md                    # Portada ejecutiva: Pregunta -> Hallazgo Clave -> App en Vivo -> Cómo Reproducir
```

### 6.5 Los 4 Quality Gates Deterministas (`src/dnr_ds_forge/sandbox/quality_gates.py`)

1. **Gate 1 (`ruff`):** `ruff check src app tests` retorna `0`.
2. **Gate 2 (`pytest` no trivial):** `pytest -q` retorna `0`, ejecuta al menos `5` tests reales y verifica por AST que no sean aserciones vacías (`assert True`).
3. **Gate 3 (Seguridad y Peso Git):** Escaneo regex de secretos (`AIza`, `nvapi-`, `gsk_`, `csk-`, `sk-or-`, `hf_`, `ghp_`), ausencia de `.env` rastreado, ningún archivo `> 25 MB` y peso total rastreado `< 45 MB`.
4. **Gate 4 (Smoke Test Real de UI):**
   - *Ruta Hugging Face Spaces (Streamlit):* Inicia `streamlit run app/main.py --server.headless true`, verifica `HTTP 200` en `/_stcore/health` y ausencia de `Traceback`/`ModuleNotFoundError` en logs.
   - *Ruta Vercel (Web Precomputada):* Valida JSONs exportados, referencias de assets y ejecución limpia del build estático.

### 6.6 Protocolo Bidireccional de Telegram (`src/dnr_ds_forge/hitl/telegram_gateway.py`)

Solo acepta mensajes provenientes de `TELEGRAM_CHAT_ID`:
- `/status` → Devuelve estado actual de la corrida activa (`run_id`, fase, noticia seleccionada, consumo de tokens).
- `/key NOMBRE=VALOR` → Inyecta credencial solicitada en `.env` local / secreto de corrida y reanuda `DATA_SCOUTING`.
- `/skip` → Descarta limpiamente el candidato actual bloqueado y arranca `FRAMING` con el siguiente candidato de `fallback_queue` (Top 2 o Top 3 de la semana).
- `/revise <instrucción>` → Re-ejecuta el **Agente 6 (`SoftwareCraftAndPublisherAgent`)** aplicando tu feedback sobre la app, gráficos o README, vuelve a pasar los 4 Quality Gates y actualiza el preview privado.
- `/approve` → Cambia `github.com/surzua/<project-slug>` a **`public`**, promueve el despliegue en HF Spaces o Vercel a producción pública, fija `homepage` + `topics` en GitHub, actualiza `DNR` con `--mark-published <dnr_id> --product-url <public_url>` y te envía los links finales listos para publicar junto con el extracto de `LAUNCH_KIT.md`.
- `/discard` → Marca la corrida como descartada sin exponer nada en tu perfil público.

---

## 7. Roadmap Incremental en 5 Capas (Plan de Ejecución Paso a Paso)

Cada capa entrega valor funcional verificable y sirve de cimiento exacto para la siguiente hasta completar el 100% del proyecto:

### Capa 1 — Fundación, Router de LLMs Gratuitos, Puente DNR y Agentes de Selección/Framing
- **Construcción:**
  1. Inicializar proyecto Python en `/Users/sebastianfelipeurzuaborquez/Proyectos/dnr-ds-forge` (`pyproject.toml`, `.env.example`, `.gitignore`, `config/forge.yaml`, `config/llm_providers.yaml`).
  2. Implementar contratos Pydantic completos en `src/dnr_ds_forge/contracts/`.
  3. Implementar `FreeLLMRouter` con los 4 proveedores gratuitos activos (y soporte opcional para Cerebras/Mistral), soporte multi-key, auto-descubrimiento de modelos no deprecados (`discovery.py`), tracker de salud/cuotas (`health_tracker.py`) y auto-reparación JSON.
  4. Implementar `DNRBridge` leyendo `/Users/sebastianfelipeurzuaborquez/Proyectos/DNR/data/history.json` (y fallback GitHub API).
  5. Implementar **Agente 0 (`ChiefDSEditor`)**, **Agente 1 (`BusinessFramingAgent`)**, motor de checkpoints inicial (`engine.py`) y CLI (`ds-forge llm check`, `ds-forge triage`, `ds-forge run --stop-after framing`).
- **Verificación de Capa 1:**
  - `pytest tests/test_llm_discovery_and_router.py tests/test_dnr_bridge_and_triage.py -v`
  - `ds-forge llm check` (verifica modelos activos en Gemini/NVIDIA y cualquier otra key configurada).
  - `ds-forge run --window-days 7 --stop-after framing --dry-run` sobre el historial real de DNR.

### Capa 2 — Sandbox Aislado, Conectores de Datos Abiertos y Preparación/EDA Honesta
- **Construcción:**
  1. Implementar `venv_manager.py` y `code_runner.py` (ejecución aislada con timeouts y bucle *Write → Run → Self-Heal* hasta 3 intentos).
  2. Implementar conectores de datos abiertos: `ckan_chile.py` (`datos.gob.cl`), `economic_chile.py` (`mindicador.cl`), `global_open_data.py` (World Bank, OWID, HF Datasets) y `http_data_inspector.py` (SHA-256, anti-HTML falso, encoding sniffer).
  3. Implementar **Agente 2 (`OpenDataScoutAgent`)** (con soporte de pausa `WAITING_HUMAN_INPUT` y salto a fallback) y **Agente 3 (`DataPrepEDAAgent`)**.
- **Verificación de Capa 2:**
  - `pytest tests/test_open_data_inspector.py tests/test_sandbox_and_quality_gates.py -v`
  - `ds-forge run --window-days 7 --stop-after data_prep --dry-run` generando dataset real limpio, `DATA_DICTIONARY.md` y tests de esquema pasando en `workspaces/<slug>/`.

### Capa 3 — Ingeniería de Variables, Modelamiento Multi-Familia y Revisor Escéptico Senior
- **Construcción:**
  1. Implementar **Agente 4 (`FeatureAndModelingAgent`)** con plantillas sólidas anti-leakage (`TimeSeriesSplit` / `GroupKFold`), baseline obligatorio, entrenamiento (`scikit-learn`, `LightGBM`, `statsmodels`, `scipy`) e interpretabilidad (`SHAP` / permutation importance).
  2. Implementar **Agente 5 (`SkepticalSeniorReviewerAgent`)** con auditoría AST + numérica contra leakage, bucle de reintento (`máx 2`) o pivote estadístico honesto, y generación de `docs/MODEL_CARD.md`.
- **Verificación de Capa 3:**
  - `pytest tests/test_skeptical_reviewer_leakage.py -v`
  - `ds-forge run --window-days 7 --stop-after validation --dry-run` produciendo modelo auditado y `MODEL_CARD.md`.

### Capa 4 — Plantilla de Portafolio, 4 Quality Gates, Repo Privado en GitHub y Deploy Dual (HF Spaces + Vercel)
- **Construcción:**
  1. Crear `templates/ds_repo_blueprint/` completo (CI, `Makefile`, `README.md`, `LAUNCH_KIT.md`, plantillas Streamlit y Web Vercel).
  2. Implementar `quality_gates.py` (los 4 gates deterministas incluido smoke test HTTP real de la app).
  3. Implementar **Agente 6 (`SoftwareCraftAndPublisherAgent`)**.
  4. Implementar `github_manager.py` (repo privado inicial), `hf_spaces_deployer.py` y `vercel_deployer.py`.
- **Verificación de Capa 4:**
  - `pytest tests/test_publishers_mock.py -v`
  - Corrida completa local generando repo candidato con los 4 Quality Gates en verde + prueba controlada de creación de repo privado y preview.

### Capa 5 — Telegram Bidireccional, Cierre de Ciclo con DNR y Cron Lunes 01:00 AM
- **Construcción:**
  1. Implementar `telegram_gateway.py` (`/status`, `/key`, `/skip`, `/revise`, `/approve`, `/discard`) e integrarlo con `engine.py` (`ds-forge poll-telegram` y `ds-forge resume`).
  2. Implementar actualización automática de `DNR` (`--mark-published <id> --product-url <url>` en local y vía GitHub API).
  3. Crear `deploy/macos/com.surzua.dnr-ds-forge.plist` (Lunes 01:00 AM `America/Santiago`), `.github/workflows/weekly_ds_forge.yml` (`workflow_dispatch` para `cron-job.org`), `.github/workflows/ci.yml` y `deploy/cloudflare/telegram_resume_worker.js`.
- **Verificación de Capa 5 (Cierre Total del Proyecto):**
  - `pytest tests/ -v` y `ruff check src tests` al 100%.
  - Piloto real end-to-end con aprobación desde Telegram, publicación en GitHub + HF Spaces/Vercel, verificación de marca `published` en `DNR` y activación del cron semanal de los lunes a la 01:00 AM.
