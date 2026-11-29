# Release Notes v1.0.0

## MIPROPIOCHATBOT — primera release

### Fases incluidas
- **Fase 0**: estructura base del proyecto.
- **Fase 0.5–0.7**: hardening de configuración (precedencia env > config > defaults, ventana de historial configurable, coerción de tipos, logging centralizado).
- **Fase 1**: memory + tools (whitelist de apps, sandbox `workspace/`, notas persistentes, hora/fecha, nombre de usuario) con contrato `{ok, data, error}`.
- **Fase 2**: cliente LLM OpenAI-compatible + orquestador con tool calling real (`MAX_ITERATIONS=5`, confirmaciones centralizadas).
- **Fase 2.5**: fix de tool descriptions + errores específicos por tipo (auth/rate/connection/API).
- **Fase 3**: fallback Ollama (dispatcher `auto`/`openai`/`ollama`, tools opt-in vía `ollama_enable_tools`).
- **Fase 3.5**: fix estructural — aislamiento de ruta de `config.json` para tests (`get_config_path`/`set_config_path_override`) y eliminación de `data/config.json` contaminado.

### Entregables v1.0.0
- Chat en español con tool calling (OpenAI `gpt-4o-mini` / Ollama `qwen2.5:3b`).
- 75 tests OK en <1s.
- CLI mínima con comandos especiales (`/ayuda`, `salir`).
- Smoke test de apps: `python smoke_test_apps.py`.

### Limitaciones conocidas
- Sin voz (v2).
- Ollama sin tools por defecto (modo degradado documentado).
- Sin streaming (v1 bloqueante).
- Tool calling en modelo 3B (Ollama) con calidad irregular (opt-in).
