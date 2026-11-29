# MIPROPIOCHATBOT — Asistente personal de escritorio (híbrido)

## Visión
Asistente personal en español para Windows que entiende lenguaje natural de verdad
(sin parser rígido) y ejecuta acciones básicas de escritorio. Híbrido: cerebro en la
nube (API) para calidad y tool calling robusto, con fallback local (Ollama) para
modo offline degradado. Primero solo texto; la voz se añade después.

## Getting started

1. Requisitos:
   - Python 3.10+ (testado en 3.13)
   - Windows 10/11
   - (Opcional) OPENAI_API_KEY con budget mínimo (~$0.01 para probar)
     o Ollama instalado para modo offline

2. Instalación:
   ```bash
   git clone <repo>  # o descarga y descomprime
   cd MIPROPIOCHATBOT
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Configuración:
   - Copiar `.env.example` a `.env` y poner la API key (o dejar modo Ollama).
   - Opcional: `HISTORY_WINDOW` en `.env` (default 20).

4. Uso:
   ```bash
   python main.py
   ```

## Alcance v1 (texto)
**Incluido:**
- Chat natural con LLM (function calling).
- Abrir apps de la whitelist (una o varias).
- Listar apps disponibles.
- Crear/leer/borrar archivos en `workspace/` (confirmación para borrar/sobrescribir).
- Notas persistentes (apuntar, listar, buscar, borrar con confirmación).
- Consultas: hora, fecha, mis archivos, mis notas, mis apps.
- Cambio de nombre del usuario ("llámame X") como tool.
- Historial de conversación persistente (ventana deslizante).
- Ayuda y salida.

**Excluido (v2/v3):** voz (STT/TTS), wake word, GUI, WhatsApp, rutinas, contactos avanzados, streaming.

## Alcance v2+ (futuro)
- Voz offline (faster-whisper + Piper).
- Interfaz gráfica.
- Integración WhatsApp.
- Rutinas y contactos.

## Modo offline (expectativas)
El fallback local (Ollama) es **degradado**: chat de texto y, a lo sumo, tools
triviales (hora/fecha). No promete paridad con el modo API. Requiere cerrar apps
pesadas (navegador, IDE) para que el modelo quepa en 4 GB de VRAM.

## Modo Ollama (offline / fallback)
Requisitos: Ollama instalado y corriendo (`ollama serve`) + modelo descargado
(`ollama pull qwen2.5:3b`).

Configuración (data/config.json o env):
- llm_provider: "auto" (default) | "openai" | "ollama"
- ollama_model: "qwen2.5:3b" (default)
- ollama_enable_tools: false (default) — ver advertencia abajo
- ollama_timeout: 60

Modos:
- "auto": usa OpenAI si hay OPENAI_API_KEY; si falla o no hay, cae a Ollama
  si está disponible.
- "openai": solo OpenAI. Error si no hay key.
- "ollama": solo Ollama. Error si no está corriendo.

⚠️ Advertencia de calidad:
- Con ollama_enable_tools=false (default), el asistente responde en texto
  pero NO ejecuta acciones (abrir apps, archivos, notas). Es chat conversacional.
- Con ollama_enable_tools=true, el modelo 3B intentará tool calling pero la
  calidad es irregular: JSON malformado, tools inventadas, aclaraciones
  innecesarias. Útil para probar el flujo, no para uso diario.
- Hardware 8 GB RAM + 4 GB VRAM: qwen2.5:3b cabe, pero requiere cerrar
  navegador y apps pesadas. Si la latencia supera 30s por respuesta, el
  hardware es insuficiente.
- Para uso real de acciones, usa OpenAI (gpt-4o-mini es muy barato).

Verificación:
    python -c "import llm; print(llm._ollama_available())"
    → True si Ollama está corriendo.

## Apps disponibles

| Alias principal | Binario | Notas |
|---|---|---|
| bloc de notas | notepad.exe | En PATH por defecto en Windows. |
| edge | `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe` | Ruta absoluta; Edge no está en PATH por defecto. |
| calculadora | explorer.exe + shell:AppsFolder... | App UWP lanzada vía explorer. |
| explorador | explorer.exe | En PATH por defecto en Windows. |
| terminal | cmd.exe | cmd.exe; wt.exe no incluido en v1. |
| configuración | explorer.exe + ms-settings: | URI ms-settings: lanzado vía explorer. |

Verificación: `python smoke_test_apps.py`

## Seguridad
- Sandbox `workspace/` para archivos (validación de path traversal).
- Whitelist de apps en `data/apps.json`.
- Confirmación central para acciones sensibles (borrar, sobrescribir, WhatsApp nuevo).
- Subprocess con lista de args, nunca `shell=True` con string interpolado.
- Secretos solo en `.env` (gitignored).

## Estructura
```
MIPROPIOCHATBOT/
├── README.md
├── main.py
├── agent.py
├── llm.py
├── tools.py
├── memory.py
├── config.py
├── data/
│   ├── apps.json
│   ├── config.json
│   └── memory.json   (generado en runtime)
├── workspace/
├── tests/
├── .env.example
├── .gitignore
└── requirements.txt
```

## Decisiones de diseño
- Modo offline degradado: Ollama con qwen2.5:3b sirve para chat sin tools o tools triviales (hora/fecha). NO hay paridad con gpt-4o-mini. Requiere cerrar apps pesadas (navegador, VS Code) por límite de 8 GB RAM.
- Ventana de historial: N=20 turnos (user+assistant = 1 turno), configurable vía HISTORY_WINDOW.
- Bucle de tool calls limitado a MAX_ITERATIONS=5. Al superar, corta con mensaje amable al usuario.
- Sandbox workspace/ con validación de path traversal (realpath + prefijo).
- Confirmación central para acciones sensibles: borrar archivo, sobrescribir, borrar nota.
- Errores de tools se devuelven al LLM como resultado estructurado, nunca como excepción que mate el proceso.
- Precedencia de configuración: variables de entorno > data/config.json > DEFAULTS. set_pref() persiste en config.json.
## Setup
1. Crear entorno virtual e instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```
2. Copiar `.env.example` a `.env` y poner la API key.
3. (Opcional, offline) Instalar Ollama y descargar el modelo configurado.
4. Ejecutar:
   ```bash
   python main.py
   ```

## Decisiones técnicas
- Proveedor API v1: OpenAI-compatible (`gpt-4o-mini` o NVIDIA via `OPENAI_BASE_URL`/`OPENAI_MODEL`).
- Ventana de historial: 20 turnos (configurable).
- max_iterations de tool calls: 5.
- v1 bloqueante (sin streaming).

## v2 — Voz y modo continuo

Modos de ejecución:
- Texto: `python main.py`
- Voz única: `python main.py --voice`
- Continuo: `python main.py --continuous` (sin wake word por defecto)
- Con wake word: `WAKE_WORD_ENABLED=1 python main.py --continuous`

Variables de entorno relevantes (ver `.env.example`):
- `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `NVIDIA_MODEL` (LLM por defecto).
- `GROQ_API_KEY`, `GROQ_STT_MODEL` (STT en la nube).
- `SYSTEM_POWER=1` para habilitar control de energía.
- `BROWSER_AUTOMATION=1` para automatización de navegador vía CDP (puerto `CDP_PORT=9222`).
- `AUTO_SKIP_ADS=1` para omitir anuncios de YouTube automáticamente.
- `YOUTUBE_API_KEY` para búsqueda estructurada en YouTube.
- `YOUTUBE_CLIENT_ID` / `YOUTUBE_CLIENT_SECRET` para OAuth (playlists propias).
- `CONTINUOUS_TTS=1`, `TTS_RATE`, `TTS_PREBUFFER_MS`, `TTS_STALL_S`, `CONTINUOUS_REQUIRE_ADDRESS=1`.
- `ECHO_FILTER=0` (default), `FOLLOWUP_WINDOW=0`.

Funcionalidades v2:
- STT (Groq Whisper) + TTS (edge-tts) con VAD y filtro anti-eco.
- Modo continuo JARVIS con sleep/wake por voz.
- Tools de archivos, documentos (docx/pdf/xlsx/pptx), sistema (volumen, energía), ventanas y pestañas.
- Automatización de navegador (Playwright/CDP): navegación, clicks, teclas, control de video de YouTube, skip de anuncios.
- Búsqueda en YouTube (Data API v3) y OAuth para playlists propias.
- Suite de tests: 131 OK.