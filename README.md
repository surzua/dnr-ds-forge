# `dnr-ds-forge`

Estudio autónomo multi-agente de Data Science encadenado aguas abajo de **DNR (Data Newsjacking Radar)**.

## Instalación local

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Comandos principales (Capas 1–4)

```bash
# Verificar proveedores LLM gratuitos y modelos activos descubiertos en vivo
ds-forge llm check

# Ejecutar solo el triaje semanal sobre la ventana de 7 días de DNR
ds-forge triage --window-days 7

# Ejecutar el pipeline hasta Business Framing (Capa 1)
ds-forge run --window-days 7 --stop-after framing --dry-run

# Ejecutar hasta Data Prep & EDA en sandbox aislado (Capa 2)
ds-forge run --window-days 7 --stop-after data_prep --dry-run

# Ejecutar hasta Modelamiento + Auditoría Anti-Leakage y MODEL_CARD.md (Capa 3)
ds-forge run --window-days 7 --stop-after validation --dry-run

# Ejecutar hasta Empaquetado + 4 Quality Gates locales (Capa 4, sin publicar)
ds-forge run --window-days 7 --stop-after packaging --dry-run

# Reanudar una corrida validada hacia Empaquetado y Preview Privado (GitHub + HF Spaces/Vercel)
ds-forge resume <run_id> --stop-after packaging --publish

# Auditar los 4 Quality Gates deterministas en cualquier workspace generado
ds-forge check-gates workspaces/<project-slug> --platform hf_spaces
```

## Tests y linting

```bash
pytest tests/ -v
ruff check src tests
```
