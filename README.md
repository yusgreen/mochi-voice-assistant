# MIPROPIOCHATBOT — Mochi

Asistente personal de escritorio para Windows, en español, que entiende lenguaje
natural y ejecuta acciones reales: abre aplicaciones, gestiona archivos y
documentos, toma notas, controla el sistema y las ventanas, automatiza el
navegador y YouTube, y reproduce música local.

Es híbrido: usa un LLM en la nube para calidad y tool calling, con fallback local
(Ollama) para modo degradado. La voz es bidireccional (STT + TTS) y existe un
modo continuo tipo JARVIS.

> **Estado (dic 2026):** v2 en desarrollo activo. Se usa por consola y voz;
> **todavía no tiene interfaz gráfica**. WhatsApp no está integrado: solo puede
> abrir la app si está en la whitelist.

## Modos de uso

| Modo | Comando | Descripción |
|---|---|---|
| Texto | `python main.py` | Chat en consola con streaming y tool calling. |
| Voz única | `python main.py --voice` | Graba ~5 s, transcribe, ejecuta y responde por voz. |
| Continuo | `python main.py --continuous` | Bucle IDLE → escucha (VAD) → LLM → TTS. Usa Gemini Live (audio a audio) y cae a la cascada STT → LLM → TTS si falla. |

Wake word opcional: `WAKE_WORD_ENABLED=1 python main.py --continuous`.
En modo voz el historial se reduce a 6 turnos para bajar latencia.

## Arquitectura

- `agent.py`: orquesta la conversación, elige el subconjunto de tools por
  intención y centraliza las confirmaciones.
- `llm.py`: cliente OpenAI-compatible (NVIDIA NIM por defecto; también OpenAI u
  Ollama) y conversión del registro de tools a function calling.
- `tools.py`: registro de herramientas con contrato `{ok, data, error}`.
- `voice.py` / `audio_playback.py`: STT (Groq Whisper, fallback faster-whisper),
  TTS (edge-tts, fallback local opcional con pyttsx3), VAD, filtro anti-eco y
  wake word.
- `continuous_agent.py` + `live_session.py` + `live_tools.py`: modo continuo con
  Gemini Live API (audio nativo), puente de tools, reconexión y fallback a la
  cascada local.
- `music.py`: índice de la biblioteca local (mutagen), búsqueda tolerante a
  typos, cola, reproducción en AIMP y estadísticas de escucha.
- `db.py`: SQLite en WAL (`music_plays`, `music_preferences`, `agenda_items`).
- `agenda.py`, `memory.py`, `prompts.py`, `config.py`: pendientes, notas e
  historial, prompts y configuración.

## Requisitos

- Python 3.10+ (probado en 3.13).
- Windows 10/11.
- `NVIDIA_API_KEY` (proveedor por defecto), `GROQ_API_KEY` (STT) y, para el modo
  continuo, `GEMINI_API_KEY`. Opcional: `OPENAI_API_KEY` u Ollama local.
- Para música: AIMP instalado (y su plugin WebControl si quieres seek).
- Para automatización de navegador: Edge/Chrome con CDP y `playwright install`.

## Instalación

```bash
git clone https://github.com/yusgreen/mochi-voice-assistant.git
cd mochi-voice-assistant
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium   # solo si usarás automatización de navegador
copy .env.example .env
```

Edita `.env` con tus claves y ejecuta `python main.py`.

## Configuración

Todo se lee de `.env` (precedencia: entorno > `data/config.json` > defaults).
Las variables principales:

| Variable | Default | Para qué |
|---|---|---|
| `LLM_PROVIDER` | `nvidia` | `nvidia`, `openai`, `ollama` o `auto`. |
| `NVIDIA_API_KEY` / `NVIDIA_BASE_URL` / `NVIDIA_MODEL` | — / NIM / nemotron | LLM en la nube por defecto. |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | — | Proveedor alternativo compatible. |
| `GROQ_API_KEY` / `GROQ_STT_MODEL` | — / `whisper-large-v3-turbo` | Transcripción de voz. |
| `GEMINI_API_KEY` | — | Gemini Live (modo continuo). |
| `STT_FALLBACK_MODE` | `auto` | Fallback local con faster-whisper. |
| `TTS_BACKEND` / `TTS_LOCAL_FALLBACK` | `edge-tts` / `false` | Voz de salida y respaldo local. |
| `HISTORY_WINDOW` / `MAX_ITERATIONS` | `20` / `5` | Contexto y límite de tool calls. |
| `CONTINUOUS_TTS`, `CONTINUOUS_REQUIRE_ADDRESS`, `BARGE_IN`, `ECHO_FILTER` | `1`, `0`, `0`, `0` | Comportamiento del modo continuo. |
| `SYSTEM_POWER` | `1` | Apagar, reiniciar, suspender, bloquear (con confirmación). |
| `BROWSER_AUTOMATION` / `CDP_PORT` | `0` / `9222` | Automatización de navegador. |
| `EXECUTE_SCRIPTS` / `SCRIPT_TIMEOUT` | `0` / `30` | Scripts Python en `workspace/` (opt-in). |
| `AUTO_SKIP_ADS` | `1` | Omitir anuncios de YouTube. |
| `YOUTUBE_API_KEY` | — | Búsqueda de videos (Data API v3). |
| `YOUTUBE_CLIENT_ID` / `YOUTUBE_CLIENT_SECRET` | — | OAuth para playlists propias. |
| `MUSIC_DIR` / `AIMP_REMOTE_URL` | — / `http://127.0.0.1:3553` | Biblioteca local y control de AIMP. |

El archivo `.env.example` documenta el resto (audio, VAD, tiempos de TTS, etc.).

## Ejemplos

- "¿Qué hora es?" · "Abre el bloc de notas" · "Cierra Spotify"
- "Apunta: comprar pan" · "Lista mis notas" · "Busca en mis notas pan"
- "Busca el archivo informe" · "Lee el PDF de la carpeta Descargas"
- "Sube el volumen" · "Minimiza la ventana de Chrome" · "Cierra la calculadora"
- "Busca en YouTube lofi" · "Pon el primero" · "Pausa el video"
- "Reproduce el álbum X" · "Qué sigue en la cola" · "Mi canción más escuchada"
- "Llámame Ángel" · "Salir"

## Capacidades

- **Aplicaciones:** whitelist configurable en `data/apps.json` con alias,
  lanzamiento por ruta, acceso directo o UWP.
- **Archivos:** crear, añadir, leer, borrar, buscar y abrir archivos en
  `workspace/`, Documentos, Descargas y Escritorio.
- **Documentos:** inspeccionar y extraer texto de `.docx`, `.pdf`, `.xlsx`,
  `.pptx`, `.txt`, `.csv`; editar párrafos, reemplazar texto y celdas de Excel
  creando copia `.bak`.
- **Notas:** notas persistentes con búsqueda, listado y borrado.
- **Sistema y ventanas:** volumen, energía, minimizar, ajustar, maximizar,
  enfocar y cerrar ventanas o pestañas.
- **Navegador y YouTube:** navegación, click, escritura, teclas, capturas,
  control de video, skip de anuncios, búsqueda por API y playlists por OAuth.
- **Música:** búsqueda por título/artista/álbum, cola, reproducción en AIMP,
  estadísticas por día/semana/mes/todo.
- **Personalización:** nombre del usuario, fecha/hora e historial persistente.

## Seguridad

- Sandbox de archivos con validación de *path traversal* y raíces permitidas.
- Whitelist de aplicaciones en `data/apps.json`.
- Confirmación central para acciones destructivas (borrar, sobrescribir,
  apagar) y confirmación por voz en modo voz.
- Subprocess con lista de argumentos, nunca `shell=True` con texto interpolado.
- Scripts (`EXECUTE_SCRIPTS`) y automatización de navegador
  (`BROWSER_AUTOMATION`) desactivados por defecto.
- Secretos solo en `.env` (ignorado por Git).

## Estructura

```
MIPROPIOCHATBOT/
├── main.py                 # CLI: texto, --voice, --continuous
├── agent.py                # orquestación, intenciones y confirmaciones
├── llm.py                  # proveedor LLM y schemas de tools
├── tools.py                # registro de herramientas
├── continuous_agent.py     # modo continuo (Live + fallback)
├── live_session.py         # sesión Gemini Live
├── live_tools.py           # puente de tools para Live
├── live_spike.py           # spike aislado de Live
├── voice.py                # STT/TTS, VAD y wake word
├── tts_stream.py           # streaming de voz
├── audio_playback.py       # reproducción de audio
├── music.py                # biblioteca, cola y AIMP
├── db.py                   # SQLite WAL
├── agenda.py               # pendientes
├── memory.py               # notas, historial y preferencias
├── prompts.py              # system prompts
├── config.py               # configuración y logging
├── data/                   # apps.json, config.json, cachés de runtime
├── workspace/              # sandbox de archivos
├── tests/                  # suite de pruebas
├── .env.example
├── requirements.txt
└── mochi.db                # generado en runtime
```

## Pruebas

```bash
python -m pytest -q
```

Más de 400 pruebas automatizadas: unidad, *fast paths* de intenciones,
integración de tools y flujos del agente.

## Decisiones de diseño

- **Híbrido con fallback:** nube para calidad; Ollama queda como modo degradado
  (chat y tools triviales), no como paridad.
- **Ventana de historial** de 20 turnos (6 en voz) y **máximo 5 iteraciones** de
  tool calls por turno.
- **Subconjunto de tools por intención** (`TOOL_SUBSET=1`) para reducir tokens y
  latencia sin perder herramientas.
- **Errores de tools** se devuelven al LLM como resultado estructurado, nunca
  como excepción que mate el proceso.
- **Persistencia:** SQLite en WAL para estadísticas y agenda; JSON para notas y
  preferencias simples.
- **Confirmación central** en lugar de preguntar dentro de cada tool.

## Limitaciones conocidas

- Solo Windows (pywin32, UI Automation, AIMP y `explorer.exe`).
- **Sin interfaz gráfica todavía**; hoy la entrada es consola o voz.
- WhatsApp: no hay integración de mensajes, solo apertura de la app.
- Gemini Live usa un modelo *preview*: requiere clave, puede reconectar y, sin
  cancelación de eco (AEC), `BARGE_IN` está desactivado por defecto.
- La whitelist de apps es específica de cada máquina: edita `data/apps.json`.
- AIMP debe estar instalado; seek/adelantar requiere su plugin WebControl.
- Ollama con modelos 3B es útil para probar, no para uso diario con tools.
- Las tools de agenda (`agenda_add/list/complete/delete`) existen y persisten en
  SQLite, pero el enrutado por intención del modo texto todavía no las incluye;
  en modo continuo (Live) sí se declaran al modelo.

## Hoja de ruta

- Interfaz gráfica (estados: escuchando, pensando, hablando).
- Exponer agenda y resto de tools fuera de sus grupos de intención en modo texto.
- Cancelación de eco para barge-in real.
- Empaquetado e instalador para Windows.
- Capturas y demo en el README.

## Historial

- `RELEASE_NOTES_v1.0.0.md`: primera release (texto, tools, fallback Ollama).
- README actualizado a dic 2026 para reflejar voz, modo continuo, música,
  documentos, agenda y el estado real de la suite de pruebas.
