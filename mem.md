# MEMORIA — MIPROPIOCHATBOT

> **Leer esto primero en una sesión nueva.** Los números y decisiones de abajo son el
> estado **actual**; las secciones históricas antiguas quedaron obsoletas y fueron
> reemplazadas por este resumen.

## 1. Qué es y cómo se ejecuta

Asistente de voz en Windows (Python 3.12). No es un repo git: todo está sin commitear.

```powershell
cd C:\Users\ANGEL\Downloads\MIPROPIOCHATBOT
python main.py                         # modo texto
python main.py --voice                 # una sola grabación + respuesta
python main.py --continuous            # conversación continua (sin wake word)
# WAKE_WORD_ENABLED=1 python main.py --continuous   # wake word "hey jarvis" (opcional)
python diag_mic.py                     # diagnóstico de mic/VAD
python smoke_tts.py                    # prueba de TTS
```

**Verificación obligatoria tras cualquier cambio:**

```powershell
python -m unittest discover -s tests --durations 5
python -m pytest -q
```

Resultado esperado hoy: **Ran 169 tests ... OK** (~5–7 s) y **169 passed, 11 subtests passed** (~10 s).
El `exit code` de `unittest` puede ser 1 por logs escritos en `stderr`; lo importante es que el texto final diga `OK`. **Reporta siempre el tiempo total de la suite.**

## 2. Estado actual (autoritativo)

- **34 tools** registradas. Contrato estricto: `{ok, data, error}`. `agent.procesar()` **nunca lanza**.
- **LLM**: NVIDIA (OpenAI-compatible, modelo Lightning). **STT**: Groq cloud_only (turbo, prompt, caché y cliente cacheado). **TTS**: Piper por defecto si el modelo existe en disco; si no, edge-tts.
- Modelo Piper: `data/piper/es_MX-ald-medium.onnx` (+ `.onnx.json`). Piper 22050 Hz; Edge 24000 Hz (se resamplea al mezclar).
- Piper: singleton cargado bajo lock, precarga explícita al arrancar, `PIPER_LENGTH_SCALE=0.9`. Primera llamada ~2.5–3.4 s (carga), llamadas calientes 0.03–0.45 s. Edge ~2.2 s por frase.
- Caché de frases: clave `(backend_real, voice, texto_normalizado)`; thread-local `_synth_backend_used` guarda si Piper cayó a Edge. Precarga de ~60 frases (canónicas + alias de `apps.json`) en un único hilo: **primero modelo, después frases**, y sus logs van a `DEBUG` (`_synth_quiet` / `_log_synth`).
- TTS incremental: `StreamingTTS.feed()` desde `on_chunk`, limpieza por frase, `TTS_MAX_SPOKEN_CHARS=350`, síntesis paralela (2), watchdog `TTS_STALL_S=8`, `POST_TTS_PAUSE_S=0.5`.
- Modo continuo: sleep (`a dormir`, `duérmete`), wake (`despierta`, `levanta`, `arriba`), **wake estando despierta se consume al instante** (solo frase aislada; no secuestra “levanta el volumen”). Ventana de conversación `CONTINUOUS_CONVERSATION_S=8`, anti-eco, filtro de alucinaciones, métricas `[Tiempos]`.
- Atajos deterministas en `agent.py` (sin LLM): `open_app`, control de video, volumen del sistema, apagado/reinicio (confirmación por voz obligatoria), búsqueda en YouTube, **elección de resultado de YouTube** y volumen “todo”.
- Navegador: Playwright vía CDP, puerto 9222, perfil separado `C:\Users\ANGEL\AppData\Local\MochiEdge` (acceso `Desktop\Edge (Mochi).lnk`). Requiere `BROWSER_AUTOMATION=1`.
- `browser_action navigate` usa `wait_until="domcontentloaded"` y timeout 15 s (antes esperaba `load`, 3–10 s). Si falla la conexión CDP, el tool loop aborta con mensaje claro, sin reintentos ni abrir otra app.
- YouTube: `youtube_search` devuelve **3 resultados por defecto** (schema y recorte local) y el prompt manda leer solo el top 3 en voz alta. Tras buscar, **nunca abre un vídeo automáticamente**: pregunta cuál. Para “pon el primero/segundo/último/de más vistas” hay atajo que usa la última lista en memoria (`_LAST_YT_RESULTS`, alimentada desde el tool loop). No se persiste en disco.
- `youtube_my_playlists` / `youtube_playlist_items` no pueden leer “Ver más tarde” (`WL`); alternativa: abrir `https://www.youtube.com/playlist?list=WL`.

## 3. Decisiones clave (no revertir sin preguntar)

1. **TTS**: `piper` si existe el modelo en disco; si Piper lanza excepción o devuelve None → fallback Edge. `voice.TTS_BACKENDS["piper"] = EdgeTTSTTS` es un shim; el backend real se decide dentro de `tts_stream._synth`.
2. **Caché**: `cache_phrase` guarda bajo el backend que **realmente** sintetizó, no el pedido. Mezclar Piper/Edge resamplea audio.
3. **Atajos**: van antes del LLM en `agent.procesar`, en este orden: `_fast_open` → `_fast_video` → `_fast_youtube_pick` → `_fast_system_volume` → `_fast_power`.
4. **Volumen**: “baja todo el volumen”, “dije que bajes todo” → `down, steps=50`. “baja más” baja (no sube). Cualquier frase con `video/vídeo/youtube/reproductor` va al reproductor, nunca al volumen del sistema.
5. **Video**: “omite/salta el vídeo” → `video_control next`. “omitir/saltar el anuncio” → `skip_ad` (no secuestrar).
6. **YouTube**: después de `youtube_search`, preguntar cuál ver; abrir solo por petición explícita (número, título o “el de más vistas”).
7. **Poder**: nunca ejecutar `system_power` sin confirmación afirmativa explícita por voz.
8. **Prefixes de `_fast_open`**: `quiero/espero/necesito que`, `puedes`, `podrías`, `por favor`, `oye`, `mochi`, `ahora` (comma y `¿`/`¡` opcionales).

## 4. Archivos principales

| Archivo | Contenido |
|---|---|
| `main.py` | CLI: texto / `--voice` / `--continuous` |
| `agent.py` | `procesar()`, tool loop, atajos, CDP-abort, `_LAST_YT_RESULTS` |
| `continuous_agent.py` | bucle continuo, sleep/wake, `_preload_tts`, streaming TTS, eco |
| `tts_stream.py` | `_synth` Piper/Edge, resample, caché de frases, `StreamingTTS`, watchdog, `_log_synth` |
| `voice.py` | STT/VAD, backends TTS, `speak_text`, `confirm_by_voice`, filtros |
| `llm.py` | `TOOL_DESCRIPTIONS`, system prompt (reglas de YouTube, archivos, tools) |
| `tools.py` | registro de 34 tools, `browser_action`, YouTube API/OAuth, sandbox de archivos |
| `config.py` | `ROOT`, `DEFAULTS`, `get_env`, `get_pref`, `load_dotenv`, logging |
| `data/apps.json` | whitelist de apps y alias (incluye `youtube`, `haxball`, Edge Mochi) |
| `data/piper/` | modelo y config de la voz española |
| `.env.example` | documenta todas las variables (TTS/Piper/continuo/YouTube) |
| `tests/` | `test_streaming_tts.py`, `test_agent_fastpaths.py`, `test_agent.py`, `test_tools.py`, `test_fast_actions.py`, etc. |

## 5. Configuración / entorno

- `.env` actual: keys de NVIDIA/OpenAI y Groq, `LLM_PROVIDER=nvidia`, `STT_FALLBACK_MODE=cloud_only`, `LOG_LEVEL=INFO`, YouTube API/OAuth.
- `.env` **no** tiene `TTS_BACKEND` ni `PIPER_*`: Piper se selecciona solo porque el modelo está en disco.
- Defaults importantes: `TTS_PHRASE_CACHE=1`, `TTS_PREBUFFER_MS=250`, `TTS_TIMEOUT=8`, `TTS_MAX_SPOKEN_CHARS=350`, `POST_TTS_PAUSE_S=0.5`, `CONTINUOUS_CONVERSATION_S=8`, `TTS_STALL_S=8`, `SILENCE_TIMEOUT_MS=700`, `MIN_SPEECH_FRAMES=5`, `CONTINUOUS_INITIAL_TIMEOUT=4.0`, `PIPER_VOICE=es_MX-ald-medium`, `PIPER_VOICE_DIR=data/piper`, `PIPER_LENGTH_SCALE=0.9`, `BROWSER_AUTOMATION=1`, `CDP_PORT=9222`.
- `config.get_env()` es `os.environ.get`; `.env` se carga al importar `config`. Variables numéricas: parsear una sola vez con fallback.
- Hardware: RTX 3050 4 GB + 8 GB RAM. Interfaz y voz en español.

## 6. Tests

- `tests/test_fast_actions.py` (18 tests): navegación `domcontentloaded`, atajos de YouTube, wake-awake, volumen “todo/bajes”, precarga ordenada/silenciosa, top 3, “omite el vídeo”.
- `tests/test_streaming_tts.py`: Piper/Edge, claves de caché, resample, watchdog, texto continuo.
- `tests/test_agent_fastpaths.py`: prefijos de `_fast_open`, volumen, video, búsqueda YouTube.
- `tests/test_phase1.py`: fallos y fallback de TTS.
- Total hoy: **169 tests + 11 subtests, todo verde**.

## 7. Pendiente (siguiente sesión)

Orden recomendado por impacto/riesgo:

1. **Persistir `_LAST_YT_RESULTS` en disco** (hoy se pierde al reiniciar): guardar en `memory.json` o archivo propio bajo `config.DATA_DIR`, con `query` y timestamp.
2. **Reducir segunda llamada al LLM** tras tools simples (ampliar el set de “respuestas directas”) y recortar el schema de 34 tools (~17.800 caracteres enviados en cada llamada). Riesgo medio.
3. **Conexión CDP persistente** en vez de abrir `sync_playwright()` en cada `browser_action` (ahorro ~0.3–1 s por acción).
4. **Wake con texto extra**: hoy solo se consume la frase aislada (“Mochi, despierta y abre X” sigue yendo al LLM). Ampliar con cuidado para no comer “levanta el volumen”.
5. AEC real para barge-in, single mic stream fan-out, Silero VAD, wake word en español: **fuera de alcance** salvo petición explícita (requieren dependencias o cambio de arquitectura).
6. Funcionalidad de producto más grande: proactividad/notificaciones, rutinas y contactos, GUI, correcciones STT de nombres propios.

## 8. Restricciones (no romper)

- Cambios **mínimos y localizados**; **no añadir dependencias** salvo que el usuario lo pida explícitamente; preferir stdlib.
- No añadir funciones ni tocar nada fuera de la lista de tareas dada. Si un punto no se puede cumplir exactamente, decirlo en vez de sustituirlo.
- UI y voz en **español**. Explicar los cambios en palabras simples cuando se pida.
- Todos los tests en verde tras cada paso e informar del tiempo total.
- Variables numéricas de entorno: parsear una vez con fallback; toda variable nueva documentada en `.env.example`.
- Nunca ejecutar acciones de apagado/reinicio (`system_power`) sin confirmación afirmativa explícita.
- No ampliar permisos de filesystem sin que se pida.

## 9. Historial breve

Fases 0 → 4.5 completadas. Fase 6 (voz + modo continuo) operativa. Últimos ciclos: Groq STT turbo + caché, anti-eco y métricas `[Tiempos]`, TTS incremental, Piper con fallback Edge, caché de frases, tool calling con 34 tools, atajos de velocidad (navegación, YouTube, despertar, volumen, “omite el vídeo”) y precarga ordenada/silenciosa. Números antiguos de “tests OK” en versiones previas del archivo ya no aplican: usar los de la sección 6.
