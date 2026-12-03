# Contexto para revisión de arquitectura — MIPROPIOCHATBOT (Mochi)

> Documento para un arquitecto de software senior. Resume el estado real del proyecto, su arquitectura, decisiones tomadas, limitaciones conocidas y próximos pasos. La memoria operativa está en `mem.md`; este documento es más amplio y crítico.

## 1. Qué es Mochi

Asistente personal por voz y texto para Windows, en español. Ejecuta acciones locales y web: apps, archivos, notas, YouTube, control del navegador, volumen, energía, música local en AIMP y playlists. Funciona en tres modos:

- `python main.py` → texto.
- `python main.py --voice` → una grabación + respuesta.
- `python main.py --continuous` → conversación continua con VAD, sleep/wake, anti-eco y streaming TTS.

Hardware objetivo: RTX 3050 4 GB + 8 GB RAM. Python 3.12. Interfaz y voz en español.

## 2. Stack y dependencias

- LLM: NVIDIA (OpenAI-compatible, modelo Lightning). Fallback/config para Ollama.
- STT: Groq cloud (`whisper-large-v3-turbo`) con fallback opcional a `faster-whisper` local.
- TTS: Piper local si el modelo existe (`data/piper/es_MX-ald-medium.onnx`), fallback Edge TTS (`edge-tts`), fallback opcional `pyttsx3`.
- Navegador: Playwright sobre CDP (Edge en puerto 9222, perfil `data/edge_mochi_profile`).
- Música: AIMP + plugin Fluke AIMP Remote (HTTP en `127.0.0.1:3553`), fallback a switches CLI de AIMP.
- Persistencia: JSON atómico en `data/` (`memory.json`, `music_index.json`, `music_prefs.json`, `playlists/*.m3u`, `youtube_token.json`, `apps.json`).

## 3. Mapa de archivos

| Archivo | Responsabilidad |
|---|---|
| `main.py` | CLI, selección de modo, confirmaciones por consola/voz. |
| `agent.py` | `procesar()`, tool loop, subconjunto de tools, fast paths deterministas, `_LAST_YT_RESULTS`. |
| `tools.py` | Registro de 53 tools, sandbox de archivos, navegador/CDP, YouTube, ventanas, sistema y wrappers de música. Archivo grande (~115 KB). |
| `llm.py` | Cliente LLM, `TOOL_DESCRIPTIONS`, system prompt, conversión de tools a OpenAI schema. |
| `voice.py` | Backends STT/TTS, VAD, grabación, normalización de transcripción, confirmación por voz, anti-alucinación. |
| `continuous_agent.py` | Bucle continuo, sleep/wake, `_preload_tts`, streaming TTS, anti-eco, métricas `[Tiempos]`. |
| `tts_stream.py` | Síntesis Piper/Edge, resample, caché de frases, `StreamingTTS`, watchdog. |
| `music.py` | Índice musical, búsqueda difusa, reproducción/control AIMP, API remota, playlists, gustos y recomendación. |
| `memory.py` | Persistencia JSON atómica: historial, notas, nombre de usuario. |
| `config.py` | Rutas, `DEFAULTS`, `get_pref`, `get_env`, carga de `.env`, logging. |
| `audio_playback.py` | Reproducción de audio TTS en Windows. |

## 4. Flujo de una petición

1. `main.py` recibe texto o transcribe voz.
2. `agent.procesar(texto)`:
   - Fast paths sin LLM: abrir apps, video/YouTube, teclas multimedia, elección de resultado YouTube, música, volumen, energía.
   - Si no hay fast path: construye mensajes con historial + system prompt.
   - Selecciona subconjunto de tools según intención (`TOOL_SUBSET=1`).
   - Tool loop con máximo `MAX_ITERATIONS` (5). Ejecuta tools con contrato `{ok, data, error}`.
   - Respuesta directa para tools simples; si no, segunda llamada al LLM.
3. Respuesta se guarda en historial y se muestra/habla.

## 5. Música y AIMP

### Funcionalidad actual
- Índice recursivo de `MUSIC_DIR` (default `C:\Users\ANGEL\Desktop\MUSICAPAPA`), cacheado en `data/music_index.json`.
- Búsqueda difusa por título/ruta con `difflib`.
- Reproducción y control por CLI de AIMP (`/NEXT`, `/PREV`, `/PAUSE`, `/PLAY`, `/STOP`, `/REPEAT`).
- API remota Fluke (`/player/state`, `/player/next`, `/player/previous`, `/player/playpause`, `/player/seek`, `/player/repeat`, `/player/volume`, `/track/info`).
- Playlists `.m3u` en `data/playlists/`.
- Preferencias en `data/music_prefs.json`: favoritas, disliked, play_counts, skip_counts, mood_map.
- Recomendación: score por favoritas + reproducciones − saltos + ruido de exploración; top 3 aleatorio.
- Comandos: “pon música”, “pon X”, “siguiente/anterior/pausa/reanuda”, “pon de nuevo”, “loop”, “adelanta/retrocede 10 s”, “me gusta/no me gusta”, “mis favoritas”, “qué suena”, “olvida mis gustos”, playlists.

### Limitaciones
- La API remota requiere plugin Fluke instalado y activo; si no, seek/volumen remoto no funcionan.
- No hay seek por CLI; sí por API remota.
- La recomendación es heurística, no ML real; no usa género/álbum/energía de audio.
- No hay edición avanzada de playlists (quitar/reordenar).
- No hay ducking del volumen durante TTS.

## 6. STT/TTS

- Prompt STT enriquecido con alias de apps, comandos y nombres propios.
- `temperature=0.0` para Whisper.
- Normalización de transcripción y correcciones (`Mochi`, `Ángel`, `WhatsApp`, `YouTube`, `AIMP`).
- Filtro de alucinaciones por frases y repetición.
- VAD con `webrtcvad`, RMS mínimo, timeout inicial, silencio posterior.
- TTS incremental con caché de frases, Piper singleton bajo lock, watchdog `TTS_STALL_S`.

## 7. Estado de pruebas

- `python -m pytest -q` → **193 passed + 11 subtests**.
- `python -m unittest discover -s tests` → **193 tests OK** (~5–8 s).
- Tests principales: `test_fast_actions.py`, `test_streaming_tts.py`, `test_agent_fastpaths.py`, `test_agent.py`, `test_tools.py`, `test_voice.py`, `test_memory.py`.
- Los tests mutan globals directamente; no hay tests de concurrencia ni de `music.py`.

## 8. Deuda técnica y riesgos

### Arquitectura
- `tools.py` monolítico (~115 KB, 53 tools). Difícil de navegar y testear.
- `agent.py` concentra fast paths, selección de tools y tool loop; crece rápido.
- Estado global mutable sin locks: `_LAST_YT_RESULTS`, `_TOOL_GROUP_STATE`, `_load_apps_cache`, `_fw_cache`, `_CURRENT_SONG`.
- `main.py` reimplementa confirmación yes/no en vez de usar `voice.parse_yes_no`.
- `close_tab_by_title` tiene un `except Exception` duplicado inalcanzable.

### Rendimiento
- `config.get_pref` lee `data/config.json` en cada llamada.
- `memory.get_history`/`append_history` tocan disco por turno e iteración.
- `voice._resolve_input_device` prueba streams en cada grabación (hay caché parcial).
- `CloudSTT` ya reutiliza cliente Groq; el path OpenAI no.
- `browser_action` abre `sync_playwright()` por acción; la reutilización de pestañas es frágil.

### Seguridad
- `FILE_SEARCH_ROOTS` no se valida más allá de existencia.
- `create_file`/`append_file` pueden sobrescribir dentro de roots permitidos; confirmación depende de `confirm_fn`.
- El sandbox de archivos debe auditarse con casos de traversal y symlinks.

### Producto/UX
- Recomendación musical sin metadatos reales (ID3) ni análisis de audio.
- Sin GUI; todo consola/voz.
- Sin proactividad/notificaciones/rutinas/contactos.
- Wake word en español y barge-in real fuera de alcance actual.
- Mensajes de error de funciones deshabilitadas poco accionables.

## 9. Próximos pasos recomendados (orden sugerido)

1. **Dividir `tools.py`** en paquetes por dominio (`tools/apps.py`, `tools/files.py`, `tools/browser.py`, `tools/youtube.py`, `tools/music.py`, `tools/system.py`) manteniendo `TOOL_REGISTRY` como fachada.
2. **Cachear configuración e historial** en memoria con invalidación por mtime/escritura.
3. **Añadir locks/reset helpers** para globals y tests de concurrencia.
4. **Tests de `music.py`**: índice, búsqueda, playlists, gustos, recomendación y fallback CLI/remoto.
5. **Mejorar recomendación**: leer metadatos ID3 (sin dependencias nuevas si es posible) o usar `/track/info`; agrupar por artista/género; aprender de skips automáticos.
6. **Ducking de TTS**: bajar volumen de AIMP mientras Mochi habla y restaurarlo.
7. **Persistir `_LAST_YT_RESULTS`** y conexión CDP persistente.
8. **GUI mínima** (bandeja del sistema + estado + historial) si el producto lo requiere.

## 10. Restricciones del proyecto

- Cambios mínimos y localizados; no añadir dependencias salvo petición explícita; preferir stdlib.
- UI y voz en español.
- Tests en verde tras cada cambio e informar tiempo total.
- Variables numéricas de entorno: parsear una vez con fallback; documentar en `.env.example`.
- Nunca ejecutar `system_power` sin confirmación afirmativa explícita.
- No ampliar permisos de filesystem sin petición.

## 11. Preguntas para el arquitecto

1. ¿La prioridad es producto (nuevas capacidades) o estabilidad/rendimiento?
2. ¿Merece la pena dividir `tools.py` ahora o congelar y ampliar tests primero?
3. ¿La recomendación musical debe ser heurística o justifica un modelo local ligero?
4. ¿Se acepta una GUI (PySide/Tkinter) o se mantiene CLI/voz?
5. ¿El despliegue debe ser un ejecutable único o seguir como script Python?
