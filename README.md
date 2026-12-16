# `dnr-ds-forge`

Estudio autónomo multi-agente de Data Science encadenado aguas abajo de **DNR (Data Newsjacking Radar)**.

## Instalación local

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Comandos principales (Capas 1–3)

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
```

## Tests y linting

```bash
pytest tests/ -v
ruff check src tests
```
