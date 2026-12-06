"""Modo Continuo JARVIS (Agente Operativo) - con Live + Fallback Cascade.

Bucle: IDLE (wake word opcional) -> RECORDING (VAD) -> PROCESSING (LLM) ->
SPEAKING (TTS), con soporte de barge-in desactivado por defecto (sin AEC).

NUEVO (Fase 4): modo `live` que usa Gemini Live API (audio-audio) con
LiveToolBridge. Si Live falla al conectar, cae o se deshabilita,
recae automaticamente en la cascada original (STT -> LLM -> TTS)
manteniendo wake-word, barge-in local y confirmaciones por voz.
"""
import io
import logging
import os
import queue
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import sounddevice as sd

import agent
import config
import tts_stream
import voice
import prompts


class _QuietSttStream(io.TextIOBase):
    """Filtra solo el aviso repetitivo de STT y deja pasar el resto de logs.

    Igual que el de live_spike.py: evita spam "STT: usando nube..." en modo dormido.
    """

    def __init__(self, stream):
        self._stream = stream
        self._skip_newline = False

    def write(self, text):
        if self._skip_newline:
            self._skip_newline = False
            if text in ("\n", "\r\n"):
                return len(text)
        if "STT: usando nube" in text:
            self._skip_newline = not text.endswith("\n")
            return len(text)
        return self._stream.write(text)

    def flush(self):
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)

logger = logging.getLogger(__name__)

WAKE_THRESHOLD = float(os.environ.get("WAKE_THRESHOLD") or 0.5)
FRAME_SAMPLES = 1280  # 80ms at 16kHz (openwakeword frame size)

LIVE_FALLBACK_CASCADE = (os.environ.get("LIVE_FALLBACK_CASCADE", "1")).lower() in {"1", "true", "yes", "on"}
LIVE_MODEL = os.environ.get("GEMINI_LIVE_MODEL") or "gemini-2.5-flash-native-audio-preview-12-2025"
LIVE_VOICE = os.environ.get("GEMINI_LIVE_VOICE") or "Puck"
LIVE_SILENCE_MS = int(os.environ.get("LIVE_SILENCE_MS", "330"))
LIVE_PREFIX_MS = int(os.environ.get("LIVE_PREFIX_MS", "140"))
LIVE_MIN_RMS = float(os.environ.get("LIVE_MIN_RMS", "750"))
LIVE_GRACE = float(os.environ.get("LIVE_GRACE", "2.5"))
LIVE_COOLDOWN = float(os.environ.get("LIVE_COOLDOWN", "0.30"))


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
    t = re.sub(r"https?://\S+", " un enlace ", t)
    t = re.sub(r"\b(?:timeout|traceback|stack\s*trace)\b", " tiempo de espera ", t, flags=re.I)
    for ch in ("*", "_", "`", "#", '"', "“", "”", "‘", "’", "«", "»"):
        t = t.replace(ch, " ")
    t = re.sub(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF]", " ", t)
    return " ".join(t.split())


def _spoken_text(text: str) -> str:
    if not text:
        return ""
    text = text.strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 4:
        head = lines[0]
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
    if len(text) <= 180:
        return _clean_for_tts(text)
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


# Usar las funciones y regex compartidas de prompts.py
_is_sleep_command = prompts.is_sleep_command
_is_wake_command = prompts.is_wake_command
_is_wake_when_awake = prompts._is_wake_when_awake  # type: ignore[attr-defined]

# Re-export regex para compatibilidad con código existente
_SLEEP_RE = prompts._SLEEP_RE
_SLEEP_SHORT_RE = prompts._SLEEP_SHORT_RE
_WAKE_RE = prompts._WAKE_RE
_WAKE_SHORT_RE = prompts._WAKE_SHORT_RE
_WAKE_ALONE_RE = prompts._WAKE_ALONE_RE
_WAKE_JUST_MOCHI_RE = prompts._WAKE_JUST_MOCHI_RE


def _preload_tts(phrases):
    try:
        if tts_stream._tts_backend_name() == "piper":
            tts_stream._get_piper_voice()
    except Exception:
        logger.exception("No se pudo precargar el modelo Piper")
    tts_stream.preload_phrases(phrases)


class ContinuousAgent:
    def __init__(self, mode: str = "cascade"):
        """
        mode: "cascade" (STT->LLM->TTS clásico) | "live" (Gemini Live audio-audio)
        """
        self.mode = mode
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

        # Live mode
        self._live_session = None
        self._live_bridge = None
        self._live_thread = None
        self._live_loop = None
        self._live_ready = threading.Event()
        self._live_error = None
        self._live_mic_thread = None
        self._live_mic_stop = threading.Event()
        self._live_transcripts = queue.Queue()
        # Sonda de wake: ThreadPoolExecutor con max_workers=1 + cola acotada
        self._live_wake_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-wake")
        self._live_wake_queue = queue.Queue(maxsize=2)  # evita acumulación de sondas
        self._live_probe = {"buf": bytearray(), "busy": False}
        # Health-check de sesión Live
        self._live_health_check_ts = 0.0

    # ------------------------------------------------------------------
    # Wake word
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Barge-in monitor (cascade mode)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Live mode
    # ------------------------------------------------------------------
    def _start_live_session(self) -> bool:
        """Arranca LiveSession + LiveToolBridge en hilo aparte. Returns True si ok."""
        try:
            from live_session import LiveSession
            from live_tools import LiveToolBridge
        except Exception as e:
            logger.error("No se pudo importar live_session/live_tools: %s", e)
            return False

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            logger.error("Falta GEMINI_API_KEY para modo live")
            return False

        self._live_error = None
        self._live_ready.clear()

        def _live_thread():
            import asyncio

            loop = asyncio.new_event_loop()
            self._live_loop = loop
            asyncio.set_event_loop(loop)

            async def _run():
                try:
                    holder = {"send": None}

                    def _send_later(call_id, name, payload):
                        sender = holder.get("send")
                        if sender is not None:
                            try:
                                sender(call_id, name, payload)
                            except Exception:
                                pass

                    bridge = LiveToolBridge(_send_later)
                    declarations = bridge.declarations
                    self._live_bridge = bridge

                    session = LiveSession(
                        model=LIVE_MODEL,
                        system_instruction=prompts.get_continuous_agent_prompt(),
                        tools=declarations,
                        voice=LIVE_VOICE,
                        language=prompts.get_live_language() or None,
                        silence_ms=LIVE_SILENCE_MS,
                        prefix_ms=LIVE_PREFIX_MS,
                        api_key=api_key,
                        on_audio=self._on_live_audio,
                        on_transcript=self._on_live_transcript,
                        on_tool_call=lambda n, a, c: bridge.on_tool_call(n, a, c),
                        on_interrupt=self._on_live_interrupt,
                        on_error=self._on_live_error,
                        max_reconnects=3,
                    )

                    def _send_tool_result(call_id, name, payload):
                        holder["send"](call_id, name, payload)

                    holder["send"] = _send_tool_result
                    session.start()
                    self._live_session = session
                    self._live_ready.set()
                    logger.info("LiveSession conectado")

                    # Mantener vivo hasta stop
                    while not self._stop.is_set() and session.is_connected:
                        await asyncio.sleep(0.5)

                except Exception as e:
                    self._live_error = e
                    logger.exception("Live session error: %s", e)
                    self._live_ready.set()
                finally:
                    self._live_session = None
                    self._live_bridge = None

            try:
                loop.run_until_complete(_run())
            except Exception:
                pass
            finally:
                try:
                    loop.run_until_complete(loop.shutdown_asyncgens())
                except Exception:
                    pass
                loop.close()

        self._live_thread = threading.Thread(target=_live_thread, name="gemini-live", daemon=True)
        self._live_thread.start()

        if not self._live_ready.wait(timeout=25):
            logger.error("Timeout conectando LiveSession")
            return False
        if self._live_error:
            logger.error("LiveSession error: %s", self._live_error)
            return False
        return True

    def _stop_live_session(self):
        self._stop_live_mic()
        if self._live_session is not None:
            try:
                self._live_session.close(timeout=8)
            except Exception:
                pass
        if self._live_bridge is not None:
            try:
                self._live_bridge.close()
            except Exception:
                pass
        if self._live_thread and self._live_thread.is_alive():
            self._live_thread.join(timeout=5)

    def _on_live_audio(self, pcm: bytes, rate: int):
        """Callback de audio 24 kHz desde LiveSession."""
        try:
            voice.feed_live_audio(pcm)
        except Exception:
            pass

    def _on_live_transcript(self, role: str, text: str, final: bool):
        """Callback de transcripciones (user/assistant)."""
        if role == "user" and final:
            # Ignorar eco corto si estábamos hablando
            if self._tts_end_ts and (time.monotonic() - self._tts_end_ts) < 1.0:
                if len(text.strip()) < 6:
                    return
            print(f"TU> {text}", flush=True)
            self._live_transcripts.put(text)
        elif role == "assistant" and final:
            print(f"MOCHI> {text}", flush=True)

    def _on_live_interrupt(self, reason: str):
        """Callback de interrupción (server o local)."""
        logger.info("Live interrupt: %s", reason)
        voice.cancel_tts()

    def _on_live_error(self, exc: Exception):
        logger.error("Live session error: %s", exc)
        self._live_error = exc

    # ------------------------------------------------------------------
    # Micro del modo Live (envio continuo + modo dormido)
    # ------------------------------------------------------------------
    def _start_live_mic(self):
        if self._live_mic_thread is not None and self._live_mic_thread.is_alive():
            return
        self._live_mic_stop.clear()
        self._live_mic_thread = threading.Thread(
            target=self._live_mic_loop, name="live-mic", daemon=True
        )
        self._live_mic_thread.start()

    def _stop_live_mic(self):
        self._live_mic_stop.set()
        t = self._live_mic_thread
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        self._live_mic_thread = None

    def _live_mic_loop(self):
        try:
            stream = sd.InputStream(samplerate=16000, channels=1, dtype="int16", blocksize=480)
            stream.start()
        except Exception as e:
            logger.exception("No se pudo abrir el micro del modo Live: %s", e)
            return
        try:
            while not self._live_mic_stop.is_set():
                try:
                    data, _ = stream.read(480)
                except Exception:
                    time.sleep(0.05)
                    continue
                if data is None or data.shape[0] < 480:
                    continue
                pcm = data.astype("int16").tobytes()
                if self.sleeping:
                    # Dormido: no viaja audio a Gemini; solo sonda local.
                    self._live_wake_probe(pcm)
                    continue
                sess = self._live_session
                if sess is None:
                    time.sleep(0.05)
                    continue
                sess.send_audio(pcm)
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def _live_wake_probe(self, pcm: bytes):
        probe = self._live_probe
        if probe["busy"]:
            return
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        if rms < 500:
            probe["buf"].clear()
            return
        probe["buf"].extend(pcm)
        if len(probe["buf"]) < int(16000 * 2 * 1.8):
            return
        data = bytes(probe["buf"])
        probe["buf"].clear()
        probe["busy"] = True
        # Usar ThreadPoolExecutor con max_workers=1 y cola acotada
        try:
            self._live_wake_queue.put_nowait(data)
        except queue.Full:
            probe["busy"] = False  # cola llena, descartar sonda
            return
        self._live_wake_executor.submit(self._live_wake_probe_worker, data)

    def _live_wake_probe_worker(self, pcm: bytes):
        import tempfile
        import wave

        try:
            fd, path = tempfile.mkstemp(prefix="mochi_wake_", suffix=".wav")
            os.close(fd)
            try:
                with wave.open(path, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(pcm)
                # Filtrar stdout para evitar spam "STT: usando nube..." en modo dormido
                old_stdout = sys.stdout
                if old_stdout is not None:
                    sys.stdout = _QuietSttStream(old_stdout)
                try:
                    ok, text, _err = voice.transcribe_file(path)
                finally:
                    if old_stdout is not None:
                        sys.stdout = old_stdout
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
            if ok and text and _is_wake_command(text):
                print("[WAKE] %s" % text.strip(), flush=True)
                self._set_live_dormant(False)
                # Desbloquear _wait_live_transcript poniendo un token especial
                try:
                    self._live_transcripts.put_nowait("__WAKE__")
                except queue.Full:
                    pass
                try:
                    voice.speak_text("Ya estoy despierta. ¿En qué te ayudo?")
                except Exception:
                    pass
        except Exception:
            logger.debug("Sonda de despertar falló", exc_info=True)
        finally:
            self._live_probe["busy"] = False
            try:
                self._live_wake_queue.get_nowait()
            except queue.Empty:
                pass

    def _set_live_dormant(self, dormant: bool):
        self.sleeping = dormant
        self._live_probe["buf"].clear()
        sess = self._live_session
        if sess is not None:
            try:
                sess.set_mic_muted(dormant)
            except Exception:
                logger.debug("No se pudo cambiar mute del micro Live", exc_info=True)
        if not dormant:
            # Al despertar, si la sesión Live está muerta, reiniciarla
            if self._live_session is None or not self._live_session.is_connected():
                logger.info("Sesión Live no disponible al despertar; reiniciando...")
                self._restart_live_session()

    def _restart_live_session(self):
        """Reinicia la sesión Live (cerrando la anterior si existe).
        
        Limpieza completa: micrófono, colas, bridge, session, thread, loop.
        """
        # 1. Detener micrófono ANTES de cerrar sesión
        self._stop_live_mic()
        
        # 2. Cerrar sesión y bridge de forma segura
        session = self._live_session
        bridge = self._live_bridge
        self._live_session = None
        self._live_bridge = None
        
        if session is not None:
            try:
                session.close(timeout=8)
            except Exception as e:
                logger.debug("Error cerrando LiveSession: %s", e)
        
        if bridge is not None:
            try:
                bridge.close()
            except Exception as e:
                logger.debug("Error cerrando LiveToolBridge: %s", e)
        
        # 3. Esperar thread del loop de eventos con timeout
        thread = self._live_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        
        # 4. Cerrar loop de eventos si existe
        loop = self._live_loop
        if loop is not None:
            try:
                # Programar cierre en el loop si aún está vivo
                if not loop.is_closed():
                    loop.call_soon_threadsafe(loop.stop)
            except Exception as e:
                logger.debug("Error deteniendo loop: %s", e)
        self._live_loop = None
        
        # 5. Limpiar colas de transcripciones y sonda
        try:
            while not self._live_transcripts.empty():
                self._live_transcripts.get_nowait()
        except Exception:
            pass
        try:
            while not self._live_wake_queue.empty():
                self._live_wake_queue.get_nowait()
        except Exception:
            pass
        self._live_probe["buf"].clear()
        self._live_probe["busy"] = False
        
        # 6. Intentar iniciar nueva sesión
        if self._start_live_session():
            self._start_live_mic()
            logger.info("Sesión Live reiniciada tras despertar")
            return True
        else:
            logger.error("No se pudo reiniciar la sesión Live tras despertar")
            return False

    # ------------------------------------------------------------------
    # Cascade mode (original)
    # ------------------------------------------------------------------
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
                text_to_feed = ""
            elif spoken_chars == 0 and spoken_final.strip():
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

    # ------------------------------------------------------------------
    # Run loop
    # ------------------------------------------------------------------
    def run(self):
        wake_enabled = os.environ.get("WAKE_WORD_ENABLED", "0").lower() in {"1", "true", "yes", "on"}
        try:
            voice.INITIAL_TIMEOUT_S = _env_float("CONTINUOUS_INITIAL_TIMEOUT", 4.0)
        except (TypeError, ValueError):
            voice.INITIAL_TIMEOUT_S = 4.0

        # Pre-cargar frases cortas en cache
        try:
            import tools as _tools

            phrases = ["Listo.", "Anotado."]
            for app in _tools._load_apps().keys():
                phrases.append("Abriendo %s." % app)
            for app in _tools._load_apps().values():
                for a in app.get("alias", []):
                    phrases.append("Abriendo %s." % a)
            threading.Thread(target=_preload_tts, args=(phrases,), daemon=True).start()
        except Exception:
            pass

        if self.mode == "live":
            if not self._start_live_session():
                if LIVE_FALLBACK_CASCADE:
                    logger.warning("Live fallo: cayendo a modo cascade")
                    print("[LIVE->CASCADE] Fallback a modo cascada...", flush=True)
                    self.mode = "cascade"
                else:
                    print("No se pudo iniciar Live y fallback deshabilitado. Abortando.", flush=True)
                    return
            self._start_live_mic()

        if wake_enabled:
            if not self._init_wake_model():
                print("No se pudo inicializar el wake word. Abortando modo continuo.", flush=True)
                return
            self._wake_thread = threading.Thread(target=self._wake_loop, daemon=True)
            self._wake_thread.start()
            wake_label = os.environ.get("WAKE_WORD") or "hey jarvis"
            print("[IDLE] Escuchando wake word '%s'... (Ctrl+C para salir)" % wake_label, flush=True)
        else:
            print("[IDLE] Modo conversacion continua (sin wake word). Habla cuando quieras. Ctrl+C para salir.", flush=True)

        try:
            while not self._stop.is_set():
                # Health-check periódico para modo live
                if self.mode == "live" and not self._live_health_check():
                    logger.warning("Health-check falló: intentando reiniciar sesión Live...")
                    if not self._restart_live_session():
                        if LIVE_FALLBACK_CASCADE:
                            print("[LIVE->CASCADE] Health-check falló; fallback a cascade...", flush=True)
                            self.mode = "cascade"
                        else:
                            logger.error("Health-check falló y fallback deshabilitado")
                            break
                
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
                if self.mode == "live":
                    # En live, el audio se maneja via LiveSession; solo esperamos transcripcion
                    # o usamos un timeout para detectar silencio
                    text = self._wait_live_transcript()
                else:
                    text = self._listen_once()

                if not text:
                    if self.mode == "live" and self._live_session is None and self._live_error is not None:
                        if LIVE_FALLBACK_CASCADE:
                            print("[LIVE->CASCADE] Sesión Live caída; fallback...", flush=True)
                            self._stop_live_session()
                            self.mode = "cascade"
                    continue

                # Token especial de despertar desde la sonda local
                if text == "__WAKE__":
                    # _set_live_dormant(False) ya se llamo desde la sonda;
                    # solo continuamos el loop para escuchar el siguiente turno.
                    continue

                # Comandos de sueño/despertar
                if self.sleeping:
                    if _is_wake_command(text):
                        if self.mode == "live":
                            self._set_live_dormant(False)
                        else:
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
                    if self.mode == "live":
                        self._set_live_dormant(True)
                    else:
                        self.sleeping = True
                    msg = "Me voy a dormir. Di 'Mochi, despierta' cuando me necesites."
                    print("[SLEEP] %s" % msg, flush=True)
                    try:
                        voice.cancel_tts()
                    except Exception:
                        pass
                    try:
                        voice.speak_text(msg)
                    except Exception:
                        pass
                    continue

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
                    if self.mode == "live":
                        self._handle_live_utterance(text)
                    else:
                        self._handle_utterance(text)
                    self._last_response_ts = time.monotonic()
                except Exception as e:
                    logger.exception("Error en turno: %s", e)
                    print("[IDLE] Error en turno: %s" % e, flush=True)
                    # Si falla en live y fallback habilitado, cambiar a cascade
                    if self.mode == "live" and LIVE_FALLBACK_CASCADE:
                        print("[LIVE->CASCADE] Error en live; fallback...", flush=True)
                        self._stop_live_session()
                        self.mode = "cascade"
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
            if self.mode == "live":
                self._stop_live_session()
            self._stop_live_mic()
            # Cerrar ThreadPoolExecutor de la sonda de wake
            try:
                self._live_wake_executor.shutdown(wait=True, timeout=2)
            except Exception:
                pass
            print("Recursos liberados. Adios.")

    def _wait_live_transcript(self, timeout: float = 30.0) -> str | None:
        """En modo live, espera la transcripcion final del usuario (callback -> cola).

        Si la sesion Live se ha caido, retorna None rapidamente para que el loop
        principal pueda detectar la caida y reconectar si es necesario.
        Retorna "__WAKE__" si se detecto la palabra de despertar.
        """
        deadline = time.monotonic() + timeout
        while not self._stop.is_set():
            # Si la sesion murio mientras esperabamos, salimos
            if self._live_session is None or not self._live_session.is_connected():
                logger.info("Sesion Live no disponible mientras esperabamos transcripcion")
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                text = self._live_transcripts.get(timeout=min(0.5, remaining))
                return text
            except queue.Empty:
                continue
        return None

    def _handle_live_utterance(self, text: str):
        """En modo live, enviamos el texto como contenido de usuario a la sesion."""
        if self._live_session is None:
            return
        try:
            # La sesion Live maneja el audio directamente; si queremos forzar
            # un turno de texto, usamos send_client_content.
            # Pero en flujo normal, el usuario habla al microfono y el VAD
            # del servidor detecta el turno. Este metodo es para compatibilidad.
            pass
        except Exception as e:
            logger.error("Error enviando a live: %s", e)

    def _live_health_check(self) -> bool:
        """Health-check periódico de la sesión Live.
        
        Returns True si la sesión está sana, False si hay problemas.
        """
        now = time.monotonic()
        if now - self._live_health_check_ts < 10.0:  # check cada 10s
            return True
        self._live_health_check_ts = now
        
        session = self._live_session
        if session is None:
            logger.warning("Health-check: sesión Live es None")
            return False
        
        if not session.is_connected():
            logger.warning("Health-check: sesión Live no conectada")
            return False
        
        return True


def run_continuous(mode: str = "cascade"):
    """Entry point: mode='cascade' | 'live'."""
    agent = ContinuousAgent(mode=mode)
    agent.run()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Modo continuo Mochi")
    parser.add_argument("--mode", choices=["cascade", "live"], default="cascade",
                        help="Modo: cascade (STT->LLM->TTS) o live (Gemini Live API)")
    args = parser.parse_args()
    run_continuous(args.mode)