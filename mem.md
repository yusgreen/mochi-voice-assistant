# MEMORIA — MIPROPIOCHATBOT

> Leer esto primero en una sesión nueva. Estado **actual** abajo; secciones históricas antiguas quedaron obsoletas.

## 1. Ejecución y verificación

```powershell
cd C:\Users\ANGEL\Downloads\MIPROPIOCHATBOT
python main.py                         # texto
python main.py --voice                 # una grabación + respuesta
python main.py --continuous            # conversación continua (sin wake word)
python diag_mic.py                     # diagnóstico de mic/VAD
python smoke_tts.py                    # prueba de TTS
```

Verificación obligatoria tras cambios:
```powershell
python -m unittest discover -s tests > salida.txt 2>&1
python -m pytest -q
```
Resultado actual: **193 tests OK en ~5–8 s** y **pytest 193 passed + 11 subtests**.

## 2. Estado actual

- **53 tools** (incluye música/AIMP, playlists, recomendación, gustos, reset, seek remoto, volumen e info). Contrato: `{ok, data, error}`. `agent.procesar()` nunca lanza.
- **LLM**: NVIDIA (OpenAI-compatible, Lightning). **STT**: Groq cloud_only. **TTS**: Piper si el modelo está en disco (fallback Edge).
- Modelo Piper: `data/piper/es_MX-ald-medium.onnx` (+ `.onnx.json`). Piper 22050 Hz; Edge 24000 Hz (se resamplea al mezclar).
- Piper: singleton bajo lock, precarga ordenada (primero modelo, después frases), logs de precarga en `DEBUG` (`_synth_quiet`/`_log_synth`).
- Caché de frases: clave `(backend_real, voice, texto_normalizado)`; thread-local `_synth_backend_used`.
- TTS incremental: `StreamingTTS`, `TTS_MAX_SPOKEN_CHARS=350`, síntesis paralela (2), watchdog `TTS_STALL_S=8`, `POST_TTS_PAUSE_S=0.5`.
- Modo continuo: sleep/wake, **wake estando despierta consumido al instante** (solo frase aislada), ventana `CONTINUOUS_CONVERSATION_S=8`, anti-eco, métricas `[Tiempos]`.
- Atajos deterministas en `agent.py` (sin LLM): `open_app`, control de video, volumen del sistema, apagado/reinicio (confirmación por voz), búsqueda en YouTube, elección de resultado, volumen “todo”, **teclas multimedia** (`pausa`, `reanuda`, `play`, `siguiente`, `anterior`), **despertar estando despierta**.
- Navegador: Playwright vía CDP, puerto 9222, perfil `data/edge_mochi_profile` (auto-lanzado por `_ensure_cdp()` si no responde, hasta 6 s). `BROWSER_AUTOMATION=1`.
- `browser_action navigate`: `wait_until="domcontentloaded"`, timeout 15 s, mensaje claro si falla, reutiliza la pestaña de Mochi (por identidad/marca JS) para no acumular pestañas.
- YouTube: `youtube_search` devuelve **3 resultados** por defecto y el prompt manda leer solo el top 3. Tras buscar, no abre ningún vídeo automáticamente. “pon el primero/segundo/último/de más vistas” usa la última lista en memoria; si está vacía, intenta clic en `ytd-video-renderer a#video-title` si CDP responde, si no dice “No tengo resultados a la vista. Primero pídeme una búsqueda.” sin caer al LLM.
- `_LAST_YT_RESULTS` se puebla desde el tool loop **y** desde el atajo “busca X en youtube” (en hilo daemon, sin bloquear).
- `youtube_my_playlists` / `youtube_playlist_items` no leen “Ver más tarde” (`WL`); alternativa: abrir `https://www.youtube.com/playlist?list=WL`.
- **Subconjunto de tools (X)**: `TOOL_SUBSET=1` por defecto. Núcleo de 10 tools + grupos por palabras clave con memoria de 3 turnos. Reintento único con schema completo si el LLM usa una tool desconocida. Normaliza texto (sin tildes). `whatsapp_prefill`/`whatsapp_send_file` se incluyen solo si existen.
- `EXECUTE_SCRIPTS=0` por defecto (confirmación por voz; `parse_yes_no`, `None` = cancelar).

## 3. Decisiones clave (no revertir sin preguntar)

1. **TTS**: `piper` si existe el modelo; fallback Edge. `voice.TTS_BACKENDS["piper"] = EdgeTTSTTS` es un shim; el backend real se decide en `tts_stream._synth`.
2. **Caché**: `cache_phrase` guarda bajo el backend que **realmente** sintetizó. Mezclar Piper/Edge resamplea audio.
3. **Atajos**: orden en `agent.procesar`: `_fast_open` → `_fast_video` → `_fast_media_keys` → `_fast_youtube_pick` → `_fast_system_volume` → `_fast_power`.
4. **Volumen**: “baja todo el volumen” / “dije que bajes todo” → `down, steps=50`. “baja más” baja. Cualquier frase con `video/vídeo/youtube/reproductor` va al reproductor.
5. **Video**: “omite/salta el vídeo” → `video_control next`. “omitir/saltar el anuncio” → `skip_ad`.
6. **YouTube**: tras buscar, preguntar cuál ver; abrir solo por petición explícita.
7. **Poder**: nunca ejecutar `system_power` sin confirmación afirmativa explícita por voz.
8. **Prefixes de `_fast_open`**: `quiero/espero/necesito que`, `puedes`, `podrías`, `por favor`, `oye`, `mochi`, `ahora`.
9. **CDP**: `_ensure_cdp()` auto-lanza Edge con `--remote-debugging-port` y `--user-data-dir=data/edge_mochi_profile`; si no responde, `webbrowser.open` + log “CDP no disponible; usando navegador por defecto”. No usa `--remote-debugging-address`.
10. **TTS duplicado corregido**: en fast path, si la frase está en caché no se alimenta el stream; solo se reproduce la caché.

## 4. Archivos principales

| Archivo | Contenido |
|---|---|
| `main.py` | CLI: texto / `--voice` / `--continuous` |
| `agent.py` | `procesar()`, tool loop, atajos, subconjunto de tools, CDP-abort, `_LAST_YT_RESULTS`, `_ensure_cdp` (wrapper) |
| `continuous_agent.py` | bucle continuo, sleep/wake, `_preload_tts`, streaming TTS, `_stream_response` con `finally` para `close()` |
| `tts_stream.py` | `_synth` Piper/Edge, resample, caché de frases, `StreamingTTS`, watchdog, `_log_synth`, `_ensure_cdp` no (eso es tools) |
| `voice.py` | STT/VAD, backends TTS, `speak_text`, `confirm_by_voice`, `parse_yes_no` |
| `llm.py` | `TOOL_DESCRIPTIONS`, system prompt (YouTube top 3, archivos, tools) |
| `tools.py` | registro de 43 tools, `browser_action`, YouTube API/OAuth, sandbox, `_ensure_cdp`, `_cdp_available`, `_find_msedge` |
| `music.py` | índice de música, búsqueda (difflib), reproducción/control AIMP, playlists (.m3u) |
| `config.py` | `ROOT`, `DEFAULTS`, `get_env`, `get_pref`, `load_dotenv`, logging |
| `data/apps.json` | whitelist de apps y alias |
| `data/piper/` | modelo y config de la voz española |
| `.env.example` | documenta todas las variables |
| `mem.md` | esta memoria |
| `tests/` | 193 tests (ver sección 6) |

## 5. Configuración / entorno

- `.env`: keys NVIDIA/OpenAI y Groq, `LLM_PROVIDER=nvidia`, `STT_FALLBACK_MODE=cloud_only`, `LOG_LEVEL=INFO`, YouTube API/OAuth, `BROWSER_AUTOMATION=1`, `CDP_PORT=9222`, `BROWSER_AUTO_LAUNCH=1`.
- `.env` **no** tiene `TTS_BACKEND` ni `PIPER_*`: Piper se selecciona solo porque el modelo está en disco.
- Defaults: `TTS_PHRASE_CACHE=1`, `TTS_PREBUFFER_MS=250`, `TTS_TIMEOUT=8`, `TTS_MAX_SPOKEN_CHARS=350`, `POST_TTS_PAUSE_S=0.5`, `CONTINUOUS_CONVERSATION_S=8`, `TTS_STALL_S=8`, `SILENCE_TIMEOUT_MS=700`, `MIN_SPEECH_FRAMES=5`, `CONTINUOUS_INITIAL_TIMEOUT=4.0`, `PIPER_VOICE=es_MX-ald-medium`, `PIPER_VOICE_DIR=data/piper`, `PIPER_LENGTH_SCALE=0.9`, `EXECUTE_SCRIPTS=0`, `TOOL_SUBSET=1`.
- `config.get_env()` es `os.environ.get`; `.env` se carga al importar `config`.
- Hardware: RTX 3050 4 GB + 8 GB RAM. Interfaz y voz en español.

## 6. Tests

- `tests/test_fast_actions.py` (31 tests): navegación, atajos YouTube, wake-awake, volumen, precarga, top 3, omitir vídeo, subconjunto de tools, cierre de pestaña, CDP, medios.
- `tests/test_streaming_tts.py` (25 tests): Piper/Edge, caché, resample, watchdog, texto continuo, cierre en excepción, wait con timeout.
- `tests/test_agent_fastpaths.py` (18 tests): prefijos, volumen, video, búsqueda YouTube, medios.
- `tests/test_agent.py`, `test_tools.py`, `test_phase1.py`, etc.
- Total: **193 tests + 11 subtests, todo verde** (`unittest` ~5–8 s, `pytest` ~6–9 s).

## 7. Pendiente (siguiente sesión)

1. Persistir `_LAST_YT_RESULTS` en disco (hoy se pierde al reiniciar).
2. Reducir segunda llamada al LLM tras tools simples y recortar el schema por intención (B.5 ya implementado como subconjunto; falta afinar palabras clave).
3. Conexión CDP persistente en vez de abrir `sync_playwright()` en cada `browser_action`.
4. Wake con texto extra (“Mochi, despierta y abre X”) sin comer “levanta el volumen”.
5. AEC real, single mic stream fan-out, Silero VAD, wake word en español: fuera de alcance salvo petición explícita.
6. Funcionalidad de producto: proactividad/notificaciones, rutinas y contactos, GUI, correcciones STT de nombres propios.

## 8. Restricciones (no romper)

- Cambios mínimos y localizados; no añadir dependencias salvo petición explícita; preferir stdlib.
- No añadir funciones ni tocar nada fuera de la lista de tareas dada. Si un punto no se puede cumplir exactamente, decirlo en vez de sustituirlo.
- UI y voz en español. Explicar los cambios en palabras simples cuando se pida.
- Todos los tests en verde tras cada paso e informar del tiempo total.
- Variables numéricas de entorno: parsear una vez con fallback; toda variable nueva documentada en `.env.example`.
- Nunca ejecutar acciones de apagado/reinicio (`system_power`) sin confirmación afirmativa explícita.
- No ampliar permisos de filesystem sin que se pida.

## 9. Historial breve

Fases 0 → 4.5 completadas. Fase 6 (voz + modo continuo) operativa. Últimos ciclos: Groq STT turbo + caché, anti-eco y métricas `[Tiempos]`, TTS incremental, Piper con fallback Edge, caché de frases, tool calling con 34 tools, atajos de velocidad (navegación, YouTube, despertar, volumen, teclas multimedia, “omite el vídeo”), subconjunto de tools por intención, precarga ordenada/silenciosa, CDP auto-lanzado, pestaña única, corrección de TTS duplicado. Los números antiguos de “tests OK” en versiones previas ya no aplican: usar los de la sección 6.