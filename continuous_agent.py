"""Modo Continuo JARVIS (Agente Operativo).

Bucle: IDLE (wake word opcional) -> RECORDING (VAD) -> PROCESSING (LLM) ->
SPEAKING (TTS), con soporte de barge-in desactivado por defecto (sin AEC).
"""
import logging
import os
import re
import threading
import time

import numpy as np
import sounddevice as sd

import agent
import config
import tts_stream
import voice

logger = logging.getLogger(__name__)

WAKE_THRESHOLD = float(os.environ.get("WAKE_THRESHOLD") or 0.5)
FRAME_SAMPLES = 1280  # 80ms at 16kHz (openwakeword frame size)


def _env_float(name, default):
    raw = os.environ.get(name)
    if raw is None:
        try:
            raw = config.get_env(name)
        except Exception:
            raw = None
    if raw is None:
        return float(default)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float(default)


def _env_int(name, default):
    raw = os.environ.get(name)
    if raw is None:
        try:
            raw = config.get_env(name)
        except Exception:
            raw = None
    if raw is None:
        return int(default)
    try:
        return int(float(raw))
    except (TypeError, ValueError):
        return int(default)


def _is_echo_enabled():
    return (os.environ.get("ECHO_FILTER") or config.get_env("ECHO_FILTER") or "0").lower() in {"1", "true", "yes", "on"}


def _is_echo(text: str, last_response: str, since_tts=None) -> bool:
    """Heurística anti-eco (solo si ECHO_FILTER=1)."""
    if not _is_echo_enabled():
        return False
    if since_tts is None or since_tts > _env_float("ECHO_WINDOW_S", 2.0):
        return False
    if not text or not last_response:
        return False
    t = " ".join(text.strip().lower().split())
    r = " ".join(last_response.strip().lower().split())
    if t in {"sí", "si", "no", "ok", "para", "espera", "hola", "vale", "claro"}:
        return False
    if len(t) < 12:
        return False
    if t in r:
        return True
    return False


def _clean_for_tts(text: str) -> str:
    import re

    if not text:
        return ""
    t = re.sub(r"```.*?```", " ", text, flags=re.S)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"\[[^\]]*\]\([^)]*\)", " ", t)
    for ch in ("*", "_", "`", "#"):
        t = t.replace(ch, " ")
    # Eliminar emojis básicos
    t = re.sub(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF]", " ", t)
    return " ".join(t.split())


def _spoken_text(text: str) -> str:
    """Versión para TTS: lee listas cortas, resume las largas."""
    if not text:
        return ""
    text = text.strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Detectar lista (3+ líneas que parecen nombres de archivo)
    if len(lines) >= 4:
        # Primera línea suele ser el resumen ("Encontré varios archivos...")
        head = lines[0]
        # Extraer nombres de archivo del resto (sin viñetas ni guiones)
        names = []
        for ln in lines[1:]:
            n = ln.lstrip("-*• ").strip()
            if n:
                names.append(n)
        if len(names) <= 4:
            spoken = _clean_for_tts(head + " " + ", ".join(names) + ".")
        else:
            spoken = _clean_for_tts(
                "%s Los primeros son: %s. Y %d más. Te muestro la lista completa en pantalla."
                % (head, ", ".join(names[:3]), len(names) - 3)
            )
        return spoken
    # Texto corto: hablar todo
    if len(text) <= 180:
        return _clean_for_tts(text)
    # Texto largo: primera frase + aviso
    import re

    m = re.search(r"[.!?]\s", text)
    first = text[: m.end()].strip() if m else text.split("\n", 1)[0].strip()
    if not first:
        first = text.split("\n", 1)[0].strip()
    spoken = _clean_for_tts(first)
    if len(text) > len(first) + 5:
        if not spoken.endswith("."):
            spoken = spoken + "."
        spoken = spoken + " Te muestro el resto en pantalla."
    return spoken


_SLEEP_RE = re.compile(
    r"\b(?:mochi\b.*\b(?:a\s+dormir|a\s+mimir|du[eé]rme(?:te)?|vete\s+a\s+dormir|descansa)|(?:a\s+dormir|a\s+mimir|du[eé]rme(?:te)?)\b.*\bmochi)\b",
    re.IGNORECASE,
)
_SLEEP_SHORT_RE = re.compile(
    r"^\s*(?:oye\s+)?(?:mochi[,\s]+)?(?:ya\s+)?(?:puedes\s+)?(?:a\s+dormir|a\s+mimir|du[eé]rme(?:te)?|vete\s+a\s+dormir|descansa)\b",
    re.IGNORECASE,
)
_WAKE_RE = re.compile(
    r"\b(?:mochi\b.*\b(?:despi[eé]rta(?:te)?|lev[aá]nta(?:te)?|arriba|ya\s+puedes\s+escuchar)|(?:despi[eé]rta(?:te)?|lev[aá]nta(?:te)?|arriba)\b.*\bmochi)\b",
    re.IGNORECASE,
)
_WAKE_SHORT_RE = re.compile(
    r"^\s*(?:oye\s+)?(?:mochi[,\s]+)?(?:despi[eé]rta(?:te)?|lev[aá]nta(?:te)?|arriba)\b",
    re.IGNORECASE,
)
# Para cuando ya está despierta: solo un saludo de despertar aislado,
# no "levanta el volumen" ni "mochi, arriba la música".
_WAKE_ALONE_RE = re.compile(
    r"^\s*[¿¡]?\s*(?:oye\s*[,:]?\s*)?(?:mochi\s*[,:]?\s*)?(?:ya\s+)?"
    r"(?:despi[eé]rta(?:te)?|lev[aá]nta(?:te)?|arriba|ya\s+puedes\s+escuchar)"
    r"(?:\s+por\s+favor)?\s*[.!?]*\s*$",
    re.IGNORECASE,
)


def _is_sleep_command(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if _SLEEP_RE.search(t):
        return True
    # Aceptar comandos cortos directos ("a dormir", "duérmete", "puedes dormir ya")
    if len(t) <= 60 and bool(_SLEEP_SHORT_RE.search(t)):
        return True
    # Fallback para frases cortas tipo "ahora puedes dormir", "ya duerme"
    return len(t) <= 40 and bool(re.search(r"\b(?:a\s+dormir|a\s+mimir|du[eé]rme(?:te)?|dormir|descansa)\b", t, re.I))


def _is_wake_command(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if _WAKE_RE.search(t):
        return True
    return len(t) <= 60 and bool(_WAKE_SHORT_RE.search(t))


def _is_wake_when_awake(text: str) -> bool:
    """True solo si el texto es un saludo de despertar aislado."""
    t = (text or "").strip()
    return bool(t) and bool(_WAKE_ALONE_RE.match(t))


def _preload_tts(phrases):
    """Carga primero el modelo Piper y después las frases, en un solo hilo."""
    try:
        if tts_stream._tts_backend_name() == "piper":
            tts_stream._get_piper_voice()
    except Exception:
        logger.exception("No se pudo precargar el modelo Piper")
    tts_stream.preload_phrases(phrases)


class ContinuousAgent:
    def __init__(self):
        self.state = "IDLE"
        self.sleeping = False
        self._stop = threading.Event()
        self._wake_event = threading.Event()
        self._wake_model = None
        self._wake_thread = None
        self._barge_thread = None
        self._barge_stop = threading.Event()
        self.barge_in_enabled = os.environ.get("BARGE_IN", "0").lower() in {"1", "true", "yes", "on"}
        self.last_response = ""
        self._tts_end_ts = None
        self._last_response_ts = 0.0
        self._llm_calls = 0
        global WAKE_THRESHOLD
        self.wake_threshold = _env_float("WAKE_THRESHOLD", WAKE_THRESHOLD)
        WAKE_THRESHOLD = self.wake_threshold

    def _init_wake_model(self):
        try:
            from openwakeword.model import Model

            model_name = os.environ.get("WAKE_MODEL") or "hey_jarvis"
            self._wake_model = Model(wakeword_models=[model_name], inference_framework="onnx")
            logger.info("Wake word model cargado: %s", model_name)
            return True
        except Exception as e:
            logger.error("No se pudo cargar wake word model: %s", e)
            return False

    def _wake_loop(self):
        if self._wake_model is None:
            return
        try:
            stream = sd.InputStream(samplerate=16000, channels=1, dtype="int16", blocksize=FRAME_SAMPLES)
            stream.start()
        except Exception as e:
            logger.exception("No se pudo abrir stream de wake word: %s", e)
            return
        try:
            while not self._stop.is_set():
                if self.state != "IDLE":
                    time.sleep(0.1)
                    continue
                try:
                    data, _ = stream.read(FRAME_SAMPLES)
                except Exception:
                    time.sleep(0.1)
                    continue
                if data is None or data.shape[0] < FRAME_SAMPLES:
                    continue
                frame = data.astype("int16").flatten()[:FRAME_SAMPLES]
                try:
                    pred = self._wake_model.predict(frame)
                except Exception:
                    continue
                score = 0.0
                if isinstance(pred, dict):
                    for v in pred.values():
                        try:
                            score = max(score, float(v))
                        except (TypeError, ValueError):
                            pass
                if score >= self.wake_threshold:
                    self._wake_model.reset()
                    self._wake_event.set()
                    time.sleep(0.5)
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def _barge_monitor(self):
        import webrtcvad

        vad = webrtcvad.Vad(3)
        frame_size = 480
        try:
            stream = sd.InputStream(samplerate=16000, channels=1, dtype="int16", blocksize=frame_size)
            stream.start()
        except Exception as e:
            logger.exception("No se pudo abrir stream de barge-in: %s", e)
            return
        time.sleep(0.8)
        consecutive = 0
        required = 8
        try:
            while not self._barge_stop.is_set():
                try:
                    data, _ = stream.read(frame_size)
                except Exception:
                    consecutive = 0
                    continue
                if data is None or data.shape[0] < frame_size:
                    continue
                frame_bytes = data.astype("int16").tobytes()
                try:
                    if vad.is_speech(frame_bytes, 16000):
                        consecutive += 1
                        if consecutive >= required:
                            voice.cancel_tts()
                            self._barge_stop.set()
                            break
                    else:
                        consecutive = 0
                except Exception:
                    consecutive = 0
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def _start_barge_monitor(self):
        self._barge_stop.clear()
        self._barge_thread = threading.Thread(target=self._barge_monitor, daemon=True)
        self._barge_thread.start()

    def _stop_barge_monitor(self):
        self._barge_stop.set()
        if self._barge_thread and self._barge_thread.is_alive():
            self._barge_thread.join(timeout=1)
        self._barge_thread = None

    def _listen_once(self, timeout=None):
        prev = voice.INITIAL_TIMEOUT_S
        if timeout is not None:
            try:
                voice.INITIAL_TIMEOUT_S = float(timeout)
            except (TypeError, ValueError):
                pass
        try:
            audio_path = voice.record_audio()
        finally:
            voice.INITIAL_TIMEOUT_S = prev
        if not audio_path:
            return None
        try:
            ok, text, err = voice.transcribe_file(audio_path)
        finally:
            try:
                os.remove(audio_path)
            except OSError:
                pass
        if not ok or not text:
            if err:
                logger.info("STT fallo: %s", err)
            return None
        text = text.strip()
        if voice.is_hallucination(text):
            logger.info("Descartado (alucinación): %r", text)
            return None
        since = None
        if self._tts_end_ts is not None:
            since = time.monotonic() - self._tts_end_ts
        if _is_echo(text, self.last_response, since):
            logger.info("Descartado (eco): %r", text)
            return None
        return text

    def _stream_response(self, text, barge=False):
        """Procesa con LLM. Alimenta TTS incrementalmente desde on_chunk."""
        tts_enabled = (os.environ.get("CONTINUOUS_TTS") or config.get_env("CONTINUOUS_TTS") or "1").lower() in {"1", "true", "yes", "on"}
        voice.reset_tts_cancel()
        player = None
        self.state = "THINKING"
        t_start = time.monotonic()
        t_first_token = None

        streamed = {"any": False}
        tts_buf = ""
        spoken_chars = 0
        tts_stopped = False
        try:
            tts_budget = int(float(os.environ.get("TTS_MAX_SPOKEN_CHARS") or config.get_env("TTS_MAX_SPOKEN_CHARS") or 350))
        except (TypeError, ValueError):
            tts_budget = 350

        voice_name = voice.DEFAULT_VOICE
        voice_rate = os.environ.get("TTS_RATE") or "+0%"
        if tts_enabled:
            backend = voice.get_tts_backend()
            if isinstance(backend, voice.EdgeTTSTTS):
                try:
                    voice_name = getattr(backend, "voice", None) or voice.DEFAULT_VOICE
                    voice_rate = getattr(backend, "rate", None) or (os.environ.get("TTS_RATE") or "+0%")
                except Exception:
                    voice_name = voice.DEFAULT_VOICE
                    voice_rate = os.environ.get("TTS_RATE") or "+0%"
                player = tts_stream.StreamingTTS(voice_name, voice_rate, voice.tts_was_cancelled)
                player.start()
                voice._tts_state["speaking"] = True
                voice._tts_cancel["value"] = False
            else:
                player = None

        def on_chunk(tok):
            nonlocal t_first_token, tts_buf, spoken_chars, tts_stopped
            if t_first_token is None:
                t_first_token = time.monotonic()
            if not streamed["any"]:
                print("Mochi: ", end="", flush=True)
                streamed["any"] = True
            print(tok, end="", flush=True)
            if not (tts_enabled and player is not None and not tts_stopped):
                return
            tts_buf += (tok or "")
            phrases, tts_buf = player._extract_phrases(tts_buf)
            for p in phrases:
                if tts_stopped:
                    break
                cleaned = _clean_for_tts(p)
                if not cleaned:
                    continue
                if spoken_chars + len(cleaned) > tts_budget:
                    try:
                        player.feed("El resto esta en pantalla.")
                    except Exception:
                        pass
                    tts_stopped = True
                    tts_buf = ""
                    break
                try:
                    player.feed(cleaned)
                except Exception:
                    pass
                spoken_chars += len(cleaned)

        try:
            self.state = "THINKING"
            respuesta = agent.procesar(
                text,
                confirm_fn=self._confirm_by_voice,
                stream=True,
                on_chunk=on_chunk,
            )
        except Exception as e:
            logger.exception("Error en agent.procesar: %s", e)
            respuesta = "No pude procesar tu peticion. Puedes repetirla?"
        finally:
            if barge and self.barge_in_enabled:
                self._stop_barge_monitor()

        if streamed["any"]:
            print()
        else:
            print("Mochi: %s" % respuesta, flush=True)

        spoken_final = _spoken_text(respuesta) if respuesta else ""
        if tts_enabled and player is not None and not tts_stopped:
            cached_here = (spoken_chars == 0 and spoken_final.strip()
                           and tts_stream.get_cached(spoken_final.strip(), voice=voice_name) is not None)
            if cached_here:
                # La frase está en caché: NO alimentar el stream; se reproduce abajo.
                text_to_feed = ""
            elif spoken_chars == 0 and spoken_final.strip():
                # Sin alimentacion incremental (p. ej. fast path): alimentar todo
                text_to_feed = spoken_final
                tts_buf = text_to_feed
            else:
                text_to_feed = tts_buf.strip()
            if text_to_feed and not tts_stopped:
                cleaned = _clean_for_tts(text_to_feed)
                if cleaned:
                    if spoken_chars + len(cleaned) <= tts_budget:
                        try:
                            player.feed(cleaned)
                        except Exception:
                            pass
                        spoken_chars += len(cleaned)
                    else:
                        try:
                            player.feed("El resto esta en pantalla.")
                        except Exception:
                            pass
                        tts_stopped = True

        try:
            if tts_enabled:
                cached_played = False
                if player is not None and spoken_final.strip() and tts_stream.get_cached(spoken_final.strip(), voice=voice_name) is not None:
                    try:
                        player.close()
                        player.wait()
                    except Exception:
                        pass
                    player = None
                    try:
                        tts_stream.play_cached(spoken_final.strip(), voice=voice_name)
                        cached_played = True
                    except Exception:
                        cached_played = False
                if player is not None:
                    try:
                        player.close()
                        player.wait()
                    except Exception:
                        pass
                    player = None
                elif not cached_played:
                    if spoken_final.strip():
                        voice.speak_text(spoken_final)
                voice._tts_state["speaking"] = False

            self.last_response = respuesta
            self._tts_end_ts = time.monotonic()
            try:
                time.sleep(_env_float("POST_TTS_PAUSE_S", 0.5))
            except Exception:
                pass

            try:
                timings = getattr(player, "timings", {}) if player is not None else {}
                first_audio = timings.get("first_audio_s")
                parts = []
                if t_first_token is not None:
                    parts.append("primer token LLM=%.2fs" % (t_first_token - t_start))
                if first_audio is not None:
                    parts.append("primer audio=%.2fs" % first_audio)
                parts.append("fin=%.2fs" % (time.monotonic() - t_start))
                print("[Tiempos] " + " | ".join(parts), flush=True)
            except Exception:
                pass

            self.state = "IDLE"
            return respuesta, (player if tts_enabled else None)
        finally:
            if player is not None:
                try:
                    player.close()
                except Exception:
                    pass

    def _confirm_by_voice(self, prompt: str) -> bool:
        return bool(voice.confirm_by_voice(prompt))

    def _handle_utterance(self, text):
        print("Tu: %s" % text, flush=True)
        respuesta, _player = self._stream_response(text, barge=self.barge_in_enabled)

        if self.barge_in_enabled and voice.tts_was_cancelled():
            print("[INTERRUMPIDO] Volviendo a grabar...", flush=True)
            audio_path = voice.record_audio()
            if audio_path is not None:
                ok, t2, err = voice.transcribe_file(audio_path)
                try:
                    os.remove(audio_path)
                except OSError:
                    pass
                if ok and t2:
                    if voice.is_hallucination(t2):
                        logger.info("Descartado (alucinación): %r", t2)
                    elif not _is_echo(t2, self.last_response, 0):
                        print("Tu: %s" % t2, flush=True)
                        self._stream_response(t2, barge=False)

        # Ventana de seguimiento solo con wake word
        wake_enabled = os.environ.get("WAKE_WORD_ENABLED", "0").lower() in {"1", "true", "yes", "on"}
        if wake_enabled:
            try:
                followup = _env_float("FOLLOWUP_WINDOW", 4.0)
            except (TypeError, ValueError):
                followup = 4.0
            if followup > 0:
                print("[ESCUCHANDO] Ventana de seguimiento (%.0fs)..." % followup, flush=True)
                time.sleep(0.4 if self.barge_in_enabled else 1.5)
                prev_timeout = voice.INITIAL_TIMEOUT_S
                try:
                    voice.INITIAL_TIMEOUT_S = followup
                    audio_path = voice.record_audio()
                finally:
                    voice.INITIAL_TIMEOUT_S = prev_timeout
                if audio_path is not None:
                    ok, t2, err = voice.transcribe_file(audio_path)
                    try:
                        os.remove(audio_path)
                    except OSError:
                        pass
                    if ok and t2:
                        if voice.is_hallucination(t2):
                            logger.info("Descartado (alucinación): %r", t2)
                        elif not _is_echo(t2, self.last_response, time.monotonic() - (self._tts_end_ts or 0)):
                            print("Tu: %s" % t2, flush=True)
                            self._stream_response(t2, barge=False)

    def run(self):
        wake_enabled = os.environ.get("WAKE_WORD_ENABLED", "0").lower() in {"1", "true", "yes", "on"}
        try:
            voice.INITIAL_TIMEOUT_S = _env_float("CONTINUOUS_INITIAL_TIMEOUT", 4.0)
        except (TypeError, ValueError):
            voice.INITIAL_TIMEOUT_S = 4.0
        # Pre-cargar frases cortas en cache (daemon) si TTS_PHRASE_CACHE=1
        try:
            import tools as _tools

            phrases = ["Listo.", "Anotado."]
            for app in _tools._load_apps().keys():
                phrases.append("Abriendo %s." % app)
            for app in _tools._load_apps().values():
                for a in app.get("alias", []):
                    phrases.append("Abriendo %s." % a)
            # Un solo hilo: primero el modelo y luego las frases, para que ninguna
            # frase pague la carga de ~2.5 s de Piper.
            threading.Thread(target=_preload_tts, args=(phrases,), daemon=True).start()
        except Exception:
            pass

        if wake_enabled:
            if not self._init_wake_model():
                print("No se pudo inicializar el wake word. Abortando modo continuo.")
                return
            self._wake_thread = threading.Thread(target=self._wake_loop, daemon=True)
            self._wake_thread.start()
            wake_label = os.environ.get("WAKE_WORD") or "hey jarvis"
            print("[IDLE] Escuchando wake word '%s'... (Ctrl+C para salir)" % wake_label, flush=True)
        else:
            print("[IDLE] Modo conversacion continua (sin wake word). Habla cuando quieras. Ctrl+C para salir.", flush=True)

        try:
            while not self._stop.is_set():
                self.state = "IDLE"
                if wake_enabled:
                    self._wake_event.wait(timeout=0.5)
                    if self._stop.is_set():
                        break
                    if not self._wake_event.is_set():
                        continue
                    if self.state != "IDLE":
                        self._wake_event.clear()
                        continue
                    self._wake_event.clear()
                else:
                    time.sleep(0.05)

                # RECORDING
                self.state = "LISTENING"
                text = self._listen_once()
                if not text:
                    continue

                # Comandos de sueño/despertar
                if self.sleeping:
                    if _is_wake_command(text):
                        self.sleeping = False
                        msg = "Ya estoy aquí. ¿En qué te ayudo?"
                        print("[WAKE] %s" % msg, flush=True)
                        try:
                            voice.speak_text(msg)
                        except Exception:
                            pass
                    else:
                        logger.info("Dormido: ignorando %r", text)
                        print("[SLEEPING] Zzz... (di 'Mochi, despierta' para reactivar)", flush=True)
                    continue

                if _is_sleep_command(text):
                    self.sleeping = True
                    msg = "Me voy a dormir. Di 'Mochi, despierta' cuando me necesites."
                    print("[SLEEP] %s" % msg, flush=True)
                    try:
                        voice.speak_text(msg)
                    except Exception:
                        pass
                    continue

                # Ya está despierta: no gastar LLM en un saludo de despertar.
                if _is_wake_when_awake(text):
                    msg = "Ya estoy despierta. ¿En qué te ayudo?"
                    print("[WAKE] %s" % msg, flush=True)
                    try:
                        voice.speak_text(msg)
                    except Exception:
                        pass
                    self._last_response_ts = time.monotonic()
                    continue

                require_addr = (os.environ.get("CONTINUOUS_REQUIRE_ADDRESS") or config.get_env("CONTINUOUS_REQUIRE_ADDRESS") or "0").lower() in {"1", "true", "yes", "on"}
                if require_addr:
                    conv_window = _env_float("CONTINUOUS_CONVERSATION_S", 8.0)
                    recently = (time.monotonic() - self._last_response_ts) <= conv_window
                    if (not recently) and "mochi" not in text.lower():
                        logger.info("Descartado (no dirigida, sin 'Mochi'): %r", text)
                        print("[IGNORADO] Di 'Mochi, ...' para que te haga caso.", flush=True)
                        continue

                # PROCESSING + SPEAKING
                try:
                    self._handle_utterance(text)
                    self._last_response_ts = time.monotonic()
                except Exception as e:
                    logger.exception("Error en turno: %s", e)
                    print("[IDLE] Error en turno: %s" % e, flush=True)
                    time.sleep(1.0)
                    continue

                if not wake_enabled:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nCerrando modo continuo...")
        finally:
            self._stop.set()
            self._wake_event.set()
            if self._wake_thread and self._wake_thread.is_alive():
                self._wake_thread.join(timeout=2)
            if self._barge_thread and self._barge_thread.is_alive():
                self._barge_thread.join(timeout=1)
            print("Recursos liberados. Adios.")