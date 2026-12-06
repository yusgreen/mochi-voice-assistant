"""Sesion Gemini Live desacoplada de la app (Fase 2).

Sin imports desde `agent.py` (ni `llm.py`/`tools.py`): recibe el prompt y las
declaraciones de tools ya convertidas por el llamador.

La clase es sincrona por fuera y asincrona por dentro: abre un loop propio en
un hilo daemon. Los callbacks se ejecutan en ese hilo, asi que deben ser
rapidos y no bloqueantes.

Uso minimo:

    session = LiveSession(
        model="gemini-2.5-flash-native-audio-preview-12-2025",
        system_instruction="Eres Mochi...",
        tools=declaraciones_gemini,
        on_audio=lambda pcm, rate: ...,
        on_transcript=lambda role, text, final: ...,
        on_tool_call=lambda name, args, call_id: ...,
        on_interrupt=lambda reason: ...,
    )
    session.start()
    session.send_audio(pcm_16k_bytes)
    session.send_tool_result(call_id, name, {"ok": True, "data": ...})
    session.close()
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

try:
    from google import genai
    from google.genai import types
except Exception as _import_error:  # pragma: no cover
    genai = None
    types = None
    _IMPORT_ERROR = _import_error
else:
    _IMPORT_ERROR = None

logger = logging.getLogger(__name__)

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
DEFAULT_MODEL = "gemini-2.5-flash-native-audio-preview-12-2025"
AUDIO_QUEUE_MAX = 100  # ~2 s de audio a 20 ms/frame

# Se anade SIEMPRE al system_instruction: evita respuestas largas cuando el
# usuario solo suelta una muletilla para interrumpir ("oye", "espera").
BARGE_IN_HINT = (
    " Si el usuario te interrumpe con una muletilla breve como 'oye', 'espera' "
    "o 'para', responde como mucho con dos palabras ('Dime', 'Te escucho') o "
    "callate y espera la instruccion completa; no pierdas el hilo ni repitas "
    "lo que estabas diciendo."
)


def _extract_audio(message) -> Optional[bytes]:
    """Solo `inline_data`; nunca el getter combinado `.data` (text/thought)."""
    content = getattr(message, "server_content", None)
    if content is None:
        return None
    turn = getattr(content, "model_turn", None)
    parts = getattr(turn, "parts", None) if turn is not None else None
    if not parts:
        return None
    chunks = []
    for part in parts:
        inline = getattr(part, "inline_data", None)
        data = getattr(inline, "data", None) if inline is not None else None
        if data:
            chunks.append(data)
    return b"".join(chunks) or None


# Keep-alive del modo dormido: 20 ms de silencio cada 5 s para que Gemini Live
# no cierre la sesion por inactividad (1008) mientras no se envia el micro.
KEEPALIVE_INTERVAL_S = 5.0
KEEPALIVE_SILENCE = b"\x00\x00" * 320

# Configuración de reconexión
MAX_RECONNECT_DELAY_S = 30.0
RECONNECT_RESET_WINDOW_S = 300.0  # 5 min sin errores = reset contador

# Timeout para envío de audio (evita bloqueos si la sesión está atascada)
_AUDIO_SEND_TIMEOUT_S = 0.5


async def _send_audio_blob(session, pcm: bytes) -> None:
    blob = types.Blob(data=pcm, mime_type=f"audio/pcm;rate={INPUT_SAMPLE_RATE}")
    try:
        await asyncio.wait_for(
            session.send_realtime_input(audio=blob),
            timeout=_AUDIO_SEND_TIMEOUT_S,
        )
    except TypeError:
        await asyncio.wait_for(
            session.send_realtime_input(media_chunks=[blob]),
            timeout=_AUDIO_SEND_TIMEOUT_S,
        )


class LiveSession:
    """Ciclo de vida de una sesion Live con reconexion y cola acotada."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        system_instruction: str = "",
        tools: Optional[list] = None,
        voice: Optional[str] = None,
        language: Optional[str] = None,
        silence_ms: int = 330,
        prefix_ms: int = 140,
        api_key: Optional[str] = None,
        on_audio: Optional[Callable[[bytes, int], None]] = None,
        on_transcript: Optional[Callable[[str, str, bool], None]] = None,
        on_tool_call: Optional[Callable[[str, dict, str], None]] = None,
        on_interrupt: Optional[Callable[[str], None]] = None,
        on_error: Optional[Callable[[Exception], None]] = None,
        max_reconnects: int = 2,
        connect_timeout: float = 25.0,
        enable_resumption: bool = True,
        enable_compression: bool = False,
    ):
        if types is None:  # pragma: no cover
            raise RuntimeError(
                "Falta google-genai. Instala: pip install \"google-genai>=1.0.0\""
            ) from _IMPORT_ERROR

        self._model = model
        self._system_instruction = system_instruction
        self._tools = list(tools or [])
        self._voice = voice
        self._language = language
        self._silence_ms = silence_ms
        self._prefix_ms = prefix_ms
        self._api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )

        self._on_audio = on_audio
        self._on_transcript = on_transcript
        self._on_tool_call = on_tool_call
        self._on_interrupt = on_interrupt
        self._on_error = on_error

        self._max_reconnects = max(0, int(max_reconnects))
        self._connect_timeout = float(connect_timeout)
        self._enable_resumption = bool(enable_resumption)
        self._enable_compression = bool(enable_compression)

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._closed = threading.Event()
        self._start_error: Optional[Exception] = None

        self._stop: Optional[asyncio.Event] = None
        self._client = None
        self._manager = None
        self._session = None
        self._audio_queue: Optional[asyncio.Queue] = None
        self._resume_handle: Optional[str] = None
        self._reconnects = 0
        self._reconnects_total = 0  # contador persistente (no se resetea por mensaje)
        self._last_successful_reconnect = 0.0  # para ventana de reset
        self._sent_frames = 0
        self._dropped_frames = 0
        self._user_parts: list[str] = []
        self._bot_parts: list[str] = []
        self._mic_muted = threading.Event()

        # Tasks activas para cancelación limpia
        self._sender_task: Optional[asyncio.Task] = None
        self._receiver_task: Optional[asyncio.Task] = None
        self._keepalive_task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------------
    # API publica
    # ------------------------------------------------------------------
    def start(self) -> "LiveSession":
        if self._thread is not None and self._thread.is_alive():
            return self
        if self._thread is not None:
            # Reutilizacion tras close(): estado limpio y sesion nueva.
            self._thread = None
            self._ready.clear()
            self._closed.clear()
            self._start_error = None
            self._reconnects = 0
            self._reconnects_total = 0
            self._last_successful_reconnect = 0.0
            self._resume_handle = None
            self._user_parts = []
            self._bot_parts = []
            self._sender_task = None
            self._receiver_task = None
            self._keepalive_task = None
        if not self._api_key:
            raise RuntimeError(
                "Falta GEMINI_API_KEY (o GOOGLE_API_KEY) en el entorno/.env"
            )

        self._thread = threading.Thread(
            target=self._run_thread, name="gemini-live", daemon=True
        )
        self._thread.start()

        if not self._ready.wait(timeout=self._connect_timeout):
            raise TimeoutError("Timeout conectando con Gemini Live")
        if self._start_error is not None:
            raise self._start_error
        return self

    def send_audio(self, pcm: bytes) -> bool:
        """Encola PCM 16 kHz mono int16. Nunca lanza ni bloquea.

        Si el microfono esta silenciado (`set_mic_muted(True)`, modo dormido)
        los frames se descartan: la musica/ambiente no llegan a Gemini.
        """
        if not pcm or self._closed.is_set() or self._loop is None:
            return False
        if self._mic_muted.is_set():
            return False
        if self._stop is None or self._stop.is_set():
            return False
        try:
            self._loop.call_soon_threadsafe(self._enqueue_audio, pcm)
            return True
        except RuntimeError:
            return False

    def set_mic_muted(self, muted: bool) -> None:
        """Silencia/reactiva el envio de audio del microfono a Gemini."""
        if muted:
            self._mic_muted.set()
        else:
            self._mic_muted.clear()

    @property
    def mic_muted(self) -> bool:
        return self._mic_muted.is_set()

    def send_tool_result(
        self,
        call_id: str,
        name: str,
        result: Any,
        timeout: Optional[float] = None,
    ):
        """Devuelve un concurrent.futures.Future o None si no hay sesion."""
        if self._loop is None or self._closed.is_set():
            return None
        future = asyncio.run_coroutine_threadsafe(
            self._send_tool_response(call_id, name, result), self._loop
        )
        if timeout is not None:
            future.result(timeout)
        return future

    def close(self, timeout: float = 8.0) -> None:
        if threading.current_thread() is self._thread:
            # close() desde un callback: no unir el hilo consigo mismo.
            if self._loop is not None and self._stop is not None:
                self._loop.call_soon_threadsafe(self._stop.set)
            return
        if self._thread is None:
            return
        if self._loop is not None and self._stop is not None:
            try:
                self._loop.call_soon_threadsafe(self._stop.set)
            except RuntimeError:
                pass
        self._thread.join(timeout)
        self._closed.set()

    @property
    def is_connected(self) -> bool:
        return self._session is not None and not self._closed.is_set()

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    @property
    def sent_frames(self) -> int:
        return self._sent_frames

    def __enter__(self) -> "LiveSession":
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Hilo y loop
    # ------------------------------------------------------------------
    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._main())
        except Exception as exc:  # error antes o despues de conectar
            if not self._ready.is_set():
                self._start_error = exc
                self._ready.set()
            else:
                self._emit_error(exc)
        finally:
            self._session = None
            self._closed.set()
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                pass
            loop.close()

    async def _main(self) -> None:
        self._stop = asyncio.Event()
        self._audio_queue = asyncio.Queue(maxsize=AUDIO_QUEUE_MAX)

        self._client = self._create_client()
        await self._connect()
        self._ready.set()
        logger.info("Live conectado (modelo=%s)", self._model)

        # Guardar referencias a tasks para cancelación limpia
        self._sender_task = asyncio.create_task(self._sender_loop(), name="live-sender")
        self._receiver_task = asyncio.create_task(self._receive_loop(), name="live-receiver")
        self._keepalive_task = asyncio.create_task(self._keepalive_loop(), name="live-keepalive")
        watchdog_task = asyncio.create_task(self._watchdog(), name="live-watchdog")
        
        try:
            await self._stop.wait()
        finally:
            for task in (self._sender_task, self._receiver_task, self._keepalive_task, watchdog_task):
                task.cancel()
            await asyncio.gather(
                self._sender_task, self._receiver_task, self._keepalive_task, watchdog_task,
                return_exceptions=True
            )
            await self._close_session()

    async def _watchdog(self) -> None:
        """Health-check periódico: detecta sesión muerta sin depender solo de receive_loop."""
        while not self._stop.is_set():
            try:
                await asyncio.sleep(10.0)  # check cada 10s
                if self._stop.is_set():
                    break
                # Si no hay sesión o está cerrada, forzar reconexión
                if self._session is None or self._closed.is_set():
                    logger.warning("Watchdog: sesión None o cerrada, intentando reconectar...")
                    if not await self._reconnect():
                        logger.error("Watchdog: reconexión fallida, deteniendo")
                        self._stop.set()
                        break
                # Verificar si hace demasiado tiempo sin mensajes (stuck)
                if self._last_successful_reconnect and \
                   (time.monotonic() - self._last_successful_reconnect) > 60.0:
                    logger.warning("Watchdog: sin mensajes >60s, forzando reconexión")
                    await self._close_session()  # forzar reconexión en próximo ciclo
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Watchdog error: %s", exc)

    def _create_client(self):
        try:
            http_options = types.HttpOptions(api_version="v1beta")
            return genai.Client(api_key=self._api_key, http_options=http_options)
        except Exception:
            return genai.Client(api_key=self._api_key)

    async def _connect(self) -> None:
        config = self._build_config()
        self._manager = self._client.aio.live.connect(
            model=self._model, config=config
        )
        self._session = await self._manager.__aenter__()

    async def _close_session(self) -> None:
        manager, self._manager = self._manager, None
        self._session = None
        if manager is None:
            return
        try:
            await manager.__aexit__(None, None, None)
        except Exception:
            pass

    def _build_config(self):
        kwargs: dict = {"response_modalities": ["AUDIO"]}

        if self._system_instruction:
            try:
                instruction = self._system_instruction
                if "muletilla breve" not in instruction:
                    instruction += BARGE_IN_HINT
                kwargs["system_instruction"] = types.Content(
                    parts=[types.Part(text=instruction)]
                )
            except Exception:
                pass

        if self._voice:
            try:
                speech: dict = {
                    "voice_config": types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=self._voice
                        )
                    )
                }
                if self._language:
                    speech["language_code"] = self._language
                kwargs["speech_config"] = types.SpeechConfig(**speech)
            except Exception:
                pass

        try:
            kwargs["input_audio_transcription"] = types.AudioTranscriptionConfig()
            kwargs["output_audio_transcription"] = types.AudioTranscriptionConfig()
        except Exception:
            pass

        try:
            vad = types.AutomaticActivityDetection(
                disabled=False,
                silence_duration_ms=self._silence_ms,
                prefix_padding_ms=self._prefix_ms,
                start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_HIGH,
            )
        except Exception:
            try:
                vad = types.AutomaticActivityDetection(
                    disabled=False,
                    silence_duration_ms=self._silence_ms,
                    prefix_padding_ms=self._prefix_ms,
                )
            except Exception:
                vad = None
        if vad is not None:
            kwargs["realtime_input_config"] = types.RealtimeInputConfig(
                automatic_activity_detection=vad
            )

        if self._tools:
            try:
                kwargs["tools"] = [
                    types.Tool(function_declarations=list(self._tools))
                ]
            except Exception:
                logger.exception("No pude adjuntar las tools al config")

        try:
            if not self._enable_resumption:
                pass
            elif self._resume_handle:
                kwargs["session_resumption"] = types.SessionResumptionConfig(
                    handle=self._resume_handle
                )
            else:
                kwargs["session_resumption"] = types.SessionResumptionConfig()
        except Exception:
            pass

        if self._enable_compression:
            try:
                kwargs["context_window_compression"] = (
                    types.ContextWindowCompressionConfig(
                        sliding_window=types.SlidingWindow(target_tokens=8000)
                    )
                )
            except Exception:
                pass

        return types.LiveConnectConfig(**kwargs)

    # ------------------------------------------------------------------
    # Envio
    # ------------------------------------------------------------------
    def _enqueue_audio(self, pcm: bytes) -> None:
        if self._stop is None or self._stop.is_set() or self._audio_queue is None:
            return
        try:
            self._audio_queue.put_nowait(pcm)
        except asyncio.QueueFull:
            self._dropped_frames += 1  # backpressure: se descarta sin ruido

    async def _sender_loop(self) -> None:
        while not self._stop.is_set():
            pcm = await self._audio_queue.get()
            if self._stop.is_set():
                return
            session = self._session
            if session is None:
                continue
            try:
                await _send_audio_blob(session, pcm)
                self._sent_frames += 1
            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError:
                # Envío bloqueado: drenar cola y seguir con audio fresco
                logger.warning("send_audio timeout: drenando cola y continuando")
                await self._drain_audio_queue()
            except Exception as exc:
                if not self._stop.is_set():
                    logger.warning("send_audio fallo: %s: %s", type(exc).__name__, exc)
                await asyncio.sleep(0.05)

    async def _keepalive_loop(self) -> None:
        """Mantiene viva la sesion mientras el micro esta silenciado (dormido).

        Sin frames, Gemini Live cierra por inactividad (1008). Enviamos 20 ms
        de silencio cada 5 s: no hay voz ni letra que pueda disparar tools.
        """
        silent = KEEPALIVE_SILENCE
        while not self._stop.is_set():
            try:
                await asyncio.sleep(KEEPALIVE_INTERVAL_S)
                if self._stop.is_set():
                    return
                if not self._mic_muted.is_set():
                    continue
                session = self._session
                if session is None:
                    continue
                await _send_audio_blob(session, silent)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("keep-alive fallo: %s", exc)

    async def _send_tool_response(self, call_id: str, name: str, result: Any) -> None:
        session = self._session
        if session is None:
            return
        response = types.FunctionResponse(
            id=call_id, name=name, response={"result": result}
        )
        await session.send_tool_response(function_responses=[response])

    # ------------------------------------------------------------------
    # Recepcion
    # ------------------------------------------------------------------
    async def _receive_loop(self) -> None:
        while not self._stop.is_set():
            session = self._session
            if session is None:
                if not await self._reconnect():
                    return
                continue

            got_message = False
            try:
                async for message in session.receive():
                    got_message = True
                    # Un turno recibido confirma que la sesion esta sana: 
                    # NO reseteamos _reconnects (contador persistente).
                    # Solo actualizamos timestamp de último éxito.
                    self._last_successful_reconnect = time.monotonic()
                    
                    # Resetear contador persistente si ha pasado la ventana sin errores
                    if self._reconnects_total > 0 and \
                       (time.monotonic() - self._last_successful_reconnect) > RECONNECT_RESET_WINDOW_S:
                        logger.info("Ventana de reset (%ss) superada: reiniciando contador de reconexiones", RECONNECT_RESET_WINDOW_S)
                        self._reconnects = 0
                        self._reconnects_total = 0
                    
                    try:
                        self._handle_message(message)
                    except Exception:
                        # Un mensaje raro no debe tumbar la recepcion: seguimos
                        # escuchando el siguiente turno.
                        logger.exception("Error procesando mensaje Live")
                    if self._stop.is_set():
                        return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._stop.is_set():
                    return
                self._emit_error(exc)
                if not await self._reconnect():
                    return
                continue

            if self._stop.is_set():
                return
            if got_message:
                await asyncio.sleep(0)  # el SDK puede cerrar el iterador por turno
                continue
            # Dos ciclos vacios = la sesion ya no entrega nada.
            if not await self._reconnect():
                return

    async def _reconnect(self) -> bool:
        """Reconexión con cancelación limpia de tasks previas y drenado de cola."""
        if self._stop.is_set() or self._client is None:
            return False
        
        # Verificar límite de reconexiones (contador persistente)
        if self._reconnects >= self._max_reconnects:
            logger.warning("Reconexiones agotadas (%s)", self._max_reconnects)
            return False
        
        # Cancelar y esperar tasks previas ANTES de cerrar sesión
        await self._cancel_tasks()
        
        self._reconnects += 1
        self._reconnects_total += 1
        delay = min(MAX_RECONNECT_DELAY_S, 0.25 * (2 ** (self._reconnects - 1)))
        logger.info("Reconectando Live en %.2fs (intento %s, total=%s)", delay, self._reconnects, self._reconnects_total)
        await asyncio.sleep(delay)
        
        try:
            # Drenar cola de audio antes de reconectar
            await self._drain_audio_queue()
            
            await self._close_session()
            await self._connect()
            
            # Reactivar micrófono si estaba muteado por 1008 (keepalive lo mantiene)
            # pero asegurar que el mute state se respete
            if self._mic_muted.is_set():
                logger.info("Micrófono sigue muteado tras reconexión (modo dormido)")
            
            return True
        except Exception as exc:
            self._emit_error(exc)
            return False

    async def _cancel_tasks(self) -> None:
        """Cancela y espera limpiamente sender, receiver, keepalive."""
        tasks = []
        for attr in ("_sender_task", "_receiver_task", "_keepalive_task"):
            task = getattr(self, attr, None)
            if task is not None and not task.done():
                task.cancel()
                tasks.append(task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
            logger.debug("Tasks canceladas en reconexión: %s", [t.get_name() for t in tasks])

    async def _drain_audio_queue(self, batch_size: int = 20) -> None:
        """Drena la cola de audio para evitar frames huérfanos tras reconexión.

        Cede el control cada `batch_size` frames para no bloquear el loop
        si la cola tiene miles de elementos acumulados.
        """
        if self._audio_queue is None:
            return
        drained = 0
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
                drained += 1
                if drained % batch_size == 0:
                    await asyncio.sleep(0)
            except asyncio.QueueEmpty:
                break
        if drained:
            logger.info("Cola de audio drenada: %d frames descartados", drained)

    def _handle_message(self, message) -> None:
        content = getattr(message, "server_content", None)
        if content is not None:
            if getattr(content, "interrupted", False):
                self._emit(self._on_interrupt, "server")

            transcription = getattr(content, "input_transcription", None)
            text = getattr(transcription, "text", None) if transcription else None
            if text:
                self._user_parts.append(text)

            transcription = getattr(content, "output_transcription", None)
            text = getattr(transcription, "text", None) if transcription else None
            if text:
                self._bot_parts.append(text)

            if getattr(content, "turn_complete", False):
                self._flush_transcripts()

        audio = _extract_audio(message)
        if audio:
            self._emit(self._on_audio, audio, OUTPUT_SAMPLE_RATE)

        call = getattr(message, "tool_call", None)
        if call is not None:
            for function_call in getattr(call, "function_calls", None) or []:
                name = getattr(function_call, "name", "") or ""
                args = getattr(function_call, "args", None) or {}
                call_id = getattr(function_call, "id", "") or ""
                self._emit(self._on_tool_call, name, dict(args), call_id)

        update = getattr(message, "session_resumption_update", None)
        if update is not None:
            new_handle = getattr(update, "new_handle", None)
            if new_handle:
                self._resume_handle = new_handle

        go_away = getattr(message, "go_away", None)
        if go_away is not None:
            logger.warning(
                "El servidor cerrara la sesion en %s",
                getattr(go_away, "time_left", "?"),
            )

    def _flush_transcripts(self) -> None:
        user = " ".join(self._user_parts).strip()
        bot = " ".join(self._bot_parts).strip()
        self._user_parts = []
        self._bot_parts = []
        if user:
            self._emit(self._on_transcript, "user", user, True)
        if bot:
            self._emit(self._on_transcript, "assistant", bot, True)

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def _emit(self, callback, *args) -> None:
        if callback is None:
            return
        try:
            callback(*args)
        except Exception:
            logger.exception("Callback %s fallo", getattr(callback, "__name__", callback))

    def _emit_error(self, exc: Exception) -> None:
        logger.error("Live session: %s: %s", type(exc).__name__, exc)
        self._emit(self._on_error, exc)
