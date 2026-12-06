"""Spike aislado de Gemini Live API (Fase 1).

No toca agent.py ni continuous_agent.py: es un banco de pruebas para medir
latencia, cuota del Free Tier, transcripciones, Function Calling y barge-in.

Uso:
    python live_spike.py
    python live_spike.py --model gemini-2.5-flash-native-audio-preview-12-2025
    python live_spike.py --voice Puck --duration 120
    python live_spike.py --language es-US   # opcional: solo si el modelo lo soporta
    python live_spike.py --list-devices
    python live_spike.py --no-greet
    python live_spike.py --real-tools    # Fase 3: TOOL_REGISTRY real via vivo

Salidas esperadas:
    [LATENCIA] primer audio en N ms
    [BARGE-IN] interrumpido -> N chunks descartados
    [CUOTA] 429 RESOURCE_EXHAUSTED ...

Codigos de salida: 0 ok, 1 error generico, 2 cuota, 3 auth/permiso, 4 modelo.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import io
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv

import prompts

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

try:
    from google import genai
    from google.genai import types
except Exception:  # pragma: no cover - se informa en main()
    genai = None
    types = None

INPUT_RATE = 16000
OUTPUT_RATE = 24000
CHUNK_MS = 20
DEFAULT_MODEL = "gemini-2.5-flash-native-audio-preview-12-2025"
DEFAULT_VOICE = "Puck"

# Prompts unificados desde prompts.py
SYSTEM_PROMPT = prompts.get_spike_prompt(real_tools=False)
SYSTEM_PROMPT_REAL = prompts.get_spike_prompt(real_tools=True)
TOOL_DECLARATIONS = prompts.DUMMY_TOOL_DECLARATIONS

# Regex de sueño/despertar compartidas
_SLEEP_CMD_RE = prompts._SLEEP_CMD_RE
_WAKE_CMD_RE = prompts._WAKE_CMD_RE

# Sonda local de wake word mientras el modo dormido esta activo.
_DORMANT_PROBE_RMS = 500.0
_DORMANT_PROBE_HANGOVER_S = 0.40   # silencio que se conserva tras la voz
_DORMANT_PROBE_MIN_SPEECH_S = 0.30  # minima voz para intentar transcribir
_DORMANT_PROBE_MAX_S = 2.5          # corte de seguridad para no acumular infinito
_DORMANT_PROBE_STT_COOLDOWN_S = 1.0  # minimo entre transcripciones de la sonda
_DORMANT_PROBE_SECONDS = _DORMANT_PROBE_MAX_S  # compatibilidad

# Agilidad del loop de audio.
_LOCAL_BARGE_FRAMES = 4             # ~80 ms de voz para barge-in local
_LOCAL_BARGE_RESET_S = 3.0          # libera el estado si no llega turn_complete
_MIC_SEND_TIMEOUT_S = 1.0           # un envio colgado no debe frenar el micro
_TOOL_RESPONSE_TIMEOUT_S = 5.0      # respuesta de tool acotada


# ---------------------------------------------------------------------------
# Utilidades de audio
# ---------------------------------------------------------------------------
def _resample(samples: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or len(samples) == 0:
        return samples
    n_out = int(round(len(samples) * sr_out / sr_in))
    if n_out <= 1:
        return samples[:0]
    x_new = np.linspace(0, len(samples) - 1, n_out)
    y = np.interp(x_new, np.arange(len(samples)), samples.astype(np.float32))
    return np.clip(y, -32768, 32767).astype(np.int16)


class Playback:
    """Salida PCM mono. Gemini Live entrega 24 kHz: se abre a 24 kHz."""

    def __init__(self, samplerate: int = OUTPUT_RATE):
        self._lock = threading.Lock()
        self._chunks: collections.deque = collections.deque()
        self.source_rate = OUTPUT_RATE
        self.samplerate = samplerate
        try:
            self._stream = self._open_stream(samplerate)
        except Exception:
            # Dispositivo sin soporte nativo de 24 kHz: abrimos a su rate y
            # remuestreamos cada chunk para no alterar tono ni velocidad.
            fallback = int(
                sd.query_devices(kind="output").get("default_samplerate") or 48000
            )
            if fallback == samplerate:
                raise
            self.samplerate = fallback
            self._stream = self._open_stream(fallback)
        self.flushes = 0
        self.last_activity = 0.0

    def _open_stream(self, samplerate: int):
        return sd.OutputStream(
            samplerate=samplerate,
            channels=1,
            dtype="int16",
            blocksize=480,
            latency="low",
            callback=self._callback,
        )

    def active(self) -> bool:
        with self._lock:
            return bool(self._chunks)

    def recent(self, window: float) -> bool:
        """True si el altavoz sono hace menos de `window` segundos."""
        return (time.monotonic() - self.last_activity) <= window

    def start(self) -> None:
        self._stream.start()

    def feed(self, pcm: bytes) -> None:
        if not pcm or len(pcm) % 2:
            return
        arr = np.frombuffer(pcm, dtype=np.int16).copy()
        if arr.size == 0:
            return
        if self.samplerate != self.source_rate:
            arr = _resample(arr, self.source_rate, self.samplerate)
        with self._lock:
            self._chunks.append(arr)

    def flush(self, immediate: bool = False) -> int:
        """Vacia la cola de salida.

        `immediate=True` tambien descarta lo que el dispositivo ya tenia
        bufferizado (barge-in): aborta y rearranca el stream para que el audio
        viejo deje de sonar en el siguiente bloque, no 100-200 ms despues.
        """
        with self._lock:
            dropped = len(self._chunks)
            self._chunks.clear()
            self.flushes += 1
        if immediate:
            self._restart_output()
        return dropped

    def _restart_output(self) -> None:
        """Reinicia el stream de salida de forma segura.

        En lugar de `abort()` (no soportado por sounddevice.OutputStream),
        usamos stop() + start() que en PortAudio vacía el buffer HW y
        reanuda limpio. Si falla, recreamos el stream para no quedar mudos.
        """
        stream = self._stream
        if stream is None:
            return
        # Guardar samplerate antes de cualquier operación
        old_samplerate = self.samplerate
        # 1) Intentar stop + start (PortAudio vacía el buffer al hacer stop)
        try:
            stream.stop()
            stream.start()
            return
        except Exception as exc:
            print(
                f"[PLAYBACK] stop/start fallo, recreando stream: {exc}",
                flush=True,
            )
        # 2) Fallback: recrear el stream completamente
        try:
            stream.close()
        except Exception:
            pass
        try:
            self._stream = self._open_stream(old_samplerate)
            self._stream.start()
            # Vaciar cola interna por si acaso
            with self._lock:
                self._chunks.clear()
        except Exception as exc:
            print(
                f"[PLAYBACK] no pude recrear stream de salida: {exc}",
                flush=True,
            )

    def close(self) -> None:
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass

    def _callback(self, outdata, frames, _time_info, status) -> None:
        filled = 0
        with self._lock:
            while filled < frames and self._chunks:
                head = self._chunks[0]
                take = min(len(head), frames - filled)
                outdata[filled:filled + take, 0] = head[:take]
                filled += take
                if take == len(head):
                    self._chunks.popleft()
                else:
                    self._chunks[0] = head[take:]
        if filled:
            self.last_activity = time.monotonic()
        if filled < frames:
            outdata[filled:, 0] = 0


class Microphone:
    """Captura 16 kHz mono int16 y entrega bytes al loop de asyncio."""

    def __init__(self, loop, queue: asyncio.Queue, device=None):
        self._loop = loop
        self._queue = queue
        self._device = device
        self._stream = None
        self.rate = INPUT_RATE
        self.frames_sent = 0
        self.closing = False
        self.last_rms = 0.0

    def start(self) -> None:
        last_error = None
        for rate in (16000, 48000, 44100, 32000, 22050):
            try:
                self._stream = sd.InputStream(
                    samplerate=rate,
                    channels=1,
                    dtype="int16",
                    blocksize=max(160, int(rate * CHUNK_MS / 1000)),
                    device=self._device,
                    latency="low",
                    callback=self._callback,
                )
                self._stream.start()
                self.rate = rate
                return
            except Exception as exc:  # dispositivo sin soporte para ese rate
                last_error = exc
                self._stream = None
        raise RuntimeError(f"No pude abrir el microfono: {last_error}")

    def close(self) -> None:
        """Detiene la captura ANTES de tocar la cola o la sesion."""
        self.closing = True
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _callback(self, indata, _frames, _time_info, status) -> None:
        # Tras close() el driver puede entregar uno o dos frames mas.
        if self.closing:
            return
        mono = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
        if self.rate != INPUT_RATE:
            mono = _resample(mono, self.rate, INPUT_RATE)
        if mono.size == 0:
            return
        samples = mono.astype(np.float32)
        self.last_rms = float(np.sqrt(np.mean(samples * samples)))
        self.frames_sent += mono.size
        try:
            self._loop.call_soon_threadsafe(self._enqueue, mono.tobytes())
        except RuntimeError:
            # Loop cerrado durante el apagado.
            pass

    def _enqueue(self, pcm: bytes) -> None:
        """Se ejecuta en el loop: descarta sin ruido si la sesion esta cerrando."""
        if self.closing:
            return
        try:
            self._queue.put_nowait(pcm)
        except asyncio.QueueFull:
            # Backpressure normal: perder un frame de 20 ms es mejor que inundar.
            pass


# --- Modo dormido local (sin enviar audio a Gemini) ----------------------
def _is_sleep_text(text: str) -> bool:
    return prompts.is_sleep_command(text)


def _is_wake_text(text: str) -> bool:
    return prompts.is_wake_command(text)


def _reset_dormant_probe(stats) -> None:
    """Limpia la sonda para no arrastrar audio entre dormir/despertar."""
    stats.probe_buf = bytearray()
    stats.probe_speech_s = 0.0
    stats.probe_last_voice = 0.0


def _set_dormant(stats, dormant: bool, detail: str = "") -> bool:
    """Activa/desactiva el modo dormido y reinicia la sonda de wake word."""
    if dormant:
        if stats.dormant:
            return False
        stats.dormant = True
        _reset_dormant_probe(stats)
        print(
            "[SLEEP] modo dormido: audio a Gemini pausado; "
            "sonda local escuchando 'Mochi'/'despierta'",
            flush=True,
        )
        return True
    if not stats.dormant:
        return False
    stats.dormant = False
    _reset_dormant_probe(stats)
    stats.last_keepalive = 0.0
    clean = " ".join((detail or "").split())[:80]
    prefix = f"{clean} -> " if clean else ""
    print(f"[WAKE] {prefix}reanudando envio de audio del microfono", flush=True)
    return True


class _QuietSttStream(io.TextIOBase):
    """Filtra solo el aviso repetitivo de STT y deja pasar el resto de logs."""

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


def _start_dormant_transcription(data: bytes, stats) -> None:
    """Transcribe un segmento en segundo plano sin bloquear el loop de audio."""
    stats.probe_busy = True
    stats.probe_last_tx = time.monotonic()

    def _work():
        try:
            import wave
            import tempfile

            fd, path = tempfile.mkstemp(prefix="mochi_wake_", suffix=".wav")
            os.close(fd)
            try:
                with wave.open(path, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(INPUT_RATE)
                    wf.writeframes(data)
                import voice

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
            if ok and text and _is_wake_text(text) and stats.dormant:
                _set_dormant(stats, False, text)
        except Exception:
            pass
        finally:
            stats.probe_busy = False
            pending = getattr(stats, "probe_pending", None)
            stats.probe_pending = None
            if pending and stats.dormant:
                _start_dormant_transcription(pending, stats)

    threading.Thread(target=_work, name="wake-probe", daemon=True).start()


def _finalize_dormant_probe(stats) -> None:
    """Cierra el segmento actual y lo manda a transcribir si tiene voz suficiente."""
    data = bytes(stats.probe_buf)
    speech_s = stats.probe_speech_s
    _reset_dormant_probe(stats)
    if not data or speech_s < _DORMANT_PROBE_MIN_SPEECH_S:
        return
    if time.monotonic() - stats.probe_last_tx < _DORMANT_PROBE_STT_COOLDOWN_S:
        return
    if stats.probe_busy:
        # Una sola transcripcion a la vez; guarda la ultima para no perder el wake.
        stats.probe_pending = data
        return
    _start_dormant_transcription(data, stats)


def _dormant_probe(pcm: bytes, stats) -> None:
    """Acumula voz con hangover y transcribe 'Mochi/despierta' en local.

    Mientras esta dormido NO se envia nada a Gemini. Se conservan ~400 ms de
    silencio tras la voz para no cortar palabras cortas como "Mochi" y se
    manda a transcribir en cuanto termina la frase (minimo 300 ms de voz).
    """
    if not stats.dormant:
        return
    arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    frame_s = len(pcm) / float(INPUT_RATE * 2)
    now = time.monotonic()

    if rms >= _DORMANT_PROBE_RMS:
        stats.probe_buf.extend(pcm)
        stats.probe_speech_s += frame_s
        stats.probe_last_voice = now
    elif stats.probe_buf:
        if now - stats.probe_last_voice <= _DORMANT_PROBE_HANGOVER_S:
            stats.probe_buf.extend(pcm)
        else:
            _finalize_dormant_probe(stats)

    max_bytes = int(INPUT_RATE * 2 * _DORMANT_PROBE_MAX_S)
    if stats.probe_buf and len(stats.probe_buf) >= max_bytes:
        if stats.probe_speech_s >= _DORMANT_PROBE_MAX_S * 0.9:
            # Sonido continuo (musica/television): no es una orden corta de
            # wake. Se descarta sin llamar a STT para no spamear la nube.
            _reset_dormant_probe(stats)
        else:
            _finalize_dormant_probe(stats)


class Stats:
    def __init__(self):
        self.started = time.monotonic()
        self.audio_in_bytes = 0
        self.audio_out_bytes = 0
        self.audio_out_chunks = 0
        self.turns = 0
        self.interrupts = 0
        self.ignored_interrupts = 0
        self.echo_ignored = 0
        self.tool_calls = 0
        self.local_barge_in = False
        self.local_barge_in_at = 0.0
        self.consecutive_loud = 0
        self.dropped_late_chunks = 0
        self.first_audio_latency_ms = None
        self._awaiting_audio = False
        self._speech_end = 0.0
        self.user_parts = []
        self.bot_parts = []
        self.dormant = False
        self.probe_buf = bytearray()
        self.probe_busy = False
        self.probe_pending = None
        self.probe_speech_s = 0.0
        self.probe_last_voice = 0.0
        self.probe_last_tx = 0.0
        self.tool_errors = 0
        self.session_lost = False
        self.session_lost_reason = None
        self.session_error = None
        self.last_keepalive = 0.0
        # VAD automático del servidor (AutomaticActivityDetection).
        # Si True, NO enviar ActivityStart manual para evitar duplicidad/1007.
        self.vad_active = False

    def mark_user_speech(self) -> None:
        self._awaiting_audio = True
        self._speech_end = time.monotonic()

    def on_audio(self, data: bytes) -> None:
        self.audio_out_bytes += len(data)
        self.audio_out_chunks += 1
        if self._awaiting_audio:
            latency = (time.monotonic() - self._speech_end) * 1000
            if self.first_audio_latency_ms is None:
                self.first_audio_latency_ms = latency
            self._awaiting_audio = False
            print(f"[LATENCIA] primer audio en {latency:.0f} ms", flush=True)

    def reset_turn(self) -> None:
        """Deja el estado listo para la siguiente intervencion del usuario.

        Limpia tambien probe_pending para evitar que una transcripcion
        pendiente de la sonda dormida se lance tras [WAKE] con
        stats.dormant=False (falso wake / ruido).
        """
        self.consecutive_loud = 0
        self.local_barge_in = False
        self.local_barge_in_at = 0.0
        self.probe_pending = None

    def flush_transcripts(self) -> None:
        user = " ".join(self.user_parts).strip()
        bot = " ".join(self.bot_parts).strip()
        if user:
            print(f"TU> {user}", flush=True)
        if bot:
            print(f"MOCHI> {bot}", flush=True)
        self.user_parts = []
        self.bot_parts = []

    def summary(self) -> None:
        elapsed = time.monotonic() - self.started
        print("\n--- resumen ---", flush=True)
        print(f"duracion: {elapsed:.1f} s", flush=True)
        print(f"turnos: {self.turns}", flush=True)
        print(f"audio enviado: {self.audio_in_bytes / 1024:.0f} KiB", flush=True)
        print(f"audio recibido: {self.audio_out_bytes / 1024:.0f} KiB "
              f"({self.audio_out_chunks} chunks)", flush=True)
        print(f"interrupciones reales: {self.interrupts}", flush=True)
        print(f"interrupciones ignoradas: {self.ignored_interrupts}", flush=True)
        print(f"transcripciones de eco descartadas: {self.echo_ignored}", flush=True)
        print(f"chunks tardíos descartados (barge-in local): {self.dropped_late_chunks}", flush=True)
        print(f"tool calls: {self.tool_calls}", flush=True)
        if self.tool_errors:
            print(f"tool errors: {self.tool_errors}", flush=True)
        if self.first_audio_latency_ms is not None:
            print(f"latencia primer audio: {self.first_audio_latency_ms:.0f} ms", flush=True)


# ---------------------------------------------------------------------------
# Helpers de protocolo
# ---------------------------------------------------------------------------
def _extract_audio(message) -> bytes | None:
    """Lee SOLO inline_data de los parts.

    Evita el getter combinado `message.data`, que recorre text/thought y hace
    que google-genai emita "non-data parts in the response".
    """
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
        # part.text y part.thought se ignoran a proposito: las transcripciones
        # se leen de server_content.input/output_transcription.
    return b"".join(chunks) or None


async def _send_audio(session, pcm: bytes) -> None:
    blob = types.Blob(data=pcm, mime_type=f"audio/pcm;rate={INPUT_RATE}")
    try:
        await session.send_realtime_input(audio=blob)
    except TypeError:
        # SDK antiguo: media_chunks en lugar de audio.
        await session.send_realtime_input(media_chunks=[blob])


async def _signal_activity_start(session, vad_active: bool = False) -> None:
    """Avisa al servidor de que el usuario empezo a hablar (barge-in).

    Corta la generacion en curso cuanto antes: asi llegan menos chunks tardios
    del turno interrumpido y el siguiente turno arranca antes.

    Si VAD automatico esta activo (AutomaticActivityDetection), NO enviamos
    ActivityStart manual: el servidor ya detecta la voz y un ActivityStart
    extra puede causar errores (ej. 1007 unsupported) o comportamiento duplicado.
    """
    # Con VAD automatico, el servidor detecta la voz solo; ActivityStart
    # manual es innecesario y puede chocar.
    if vad_active:
        return
    activity_cls = getattr(types, "ActivityStart", None)
    if session is None or activity_cls is None:
        return
    try:
        await asyncio.wait_for(
            session.send_realtime_input(activity_start=activity_cls()),
            timeout=0.5,
        )
    except TypeError:
        # SDK sin soporte de activity_start: el flush local ya silencia salida.
        return


def _tool_responses(message) -> list:
    call = getattr(message, "tool_call", None)
    if call is None:
        return []
    responses = []
    for fc in getattr(call, "function_calls", None) or []:
        name = getattr(fc, "name", "") or ""
        args = getattr(fc, "args", None) or {}
        print(f"[TOOL] {name}({args})", flush=True)
        if name == "get_current_time":
            result = {"time": time.strftime("%H:%M:%S")}
        elif name == "echo":
            result = {"echo": str(args.get("text", ""))}
        else:
            result = {"error": f"tool desconocida: {name}"}
        responses.append(
            types.FunctionResponse(
                id=getattr(fc, "id", None),
                name=name,
                response={"result": result},
            )
        )
    return responses


def _handle_interrupt(playback: Playback, mic: Microphone, stats: Stats, args) -> None:
    """Distingue barge-in real de eco/ruido antes de vaciar el buffer."""
    now = time.monotonic()
    rms = mic.last_rms
    elapsed = now - stats.started

    if elapsed < args.grace:
        stats.ignored_interrupts += 1
        print(
            f"[BARGE-IN] ignorado (gracia {elapsed:.1f}/{args.grace:.1f}s, rms={rms:.0f})",
            flush=True,
        )
        return
    if rms < args.min_rms:
        stats.ignored_interrupts += 1
        print(
            f"[BARGE-IN] ignorado (rms {rms:.0f} < min {args.min_rms:.0f})",
            flush=True,
        )
        return
    if not playback.active() and playback.recent(args.cooldown):
        stats.ignored_interrupts += 1
        print(
            f"[BARGE-IN] ignorado (cooldown {args.cooldown:.2f}s, rms={rms:.0f})",
            flush=True,
        )
        return

    dropped = playback.flush(immediate=True)
    stats.interrupts += 1
    print(
        f"[BARGE-IN] real (rms={rms:.0f}, descartados={dropped} chunks)",
        flush=True,
    )


async def receive_loop(session, playback: Playback, stats: Stats,
                       stop_event: asyncio.Event, mic: Microphone, args,
                       bridge=None) -> None:
    """Consume turnos hasta stop_event.

    En google-genai, `session.receive()` puede terminar al completar un turno
    (turn_complete). Por eso se reabre el iterador mientras la sesion siga viva
    y no se haya pedido parar (--duration cumplido o Ctrl+C).
    """
    empty_cycles = 0
    while not stop_event.is_set():
        got_message = False
        try:
            async for message in session.receive():
                got_message = True
                if (
                    stats.local_barge_in
                    and time.monotonic() - stats.local_barge_in_at
                    > _LOCAL_BARGE_RESET_S
                ):
                    # Si el servidor no manda turn_complete tras el barge-in,
                    # no dejamos el audio descartandose para siempre.
                    stats.local_barge_in = False
                content = getattr(message, "server_content", None)

                if content is not None:
                    if getattr(content, "interrupted", False):
                        _handle_interrupt(playback, mic, stats, args)

                    transcription = getattr(content, "input_transcription", None)
                    text = getattr(transcription, "text", None) if transcription else None
                    if text:
                        if stats.local_barge_in:
                            stats.local_barge_in = False
                            stats.local_barge_in_at = 0.0
                        if (playback.active() or playback.recent(args.cooldown)) and (
                            mic.last_rms < args.min_rms
                        ):
                            # Eco del altavoz entrando por el microfono: no es el usuario.
                            stats.echo_ignored += 1
                        elif stats.local_barge_in and len(text.strip()) < 6:
                            # Transcripcion muy corta tras barge-in local: probable ruido,
                            # no una instruccion real. Ignorar para evitar busquedas raras.
                            stats.echo_ignored += 1
                            stats.local_barge_in = False
                        else:
                            stats.user_parts.append(text)
                            stats.mark_user_speech()
                            if _is_sleep_text(text):
                                if _set_dormant(stats, True):
                                    playback.flush()
                            elif stats.dormant and _is_wake_text(text):
                                _set_dormant(stats, False, text)

                    transcription = getattr(content, "output_transcription", None)
                    text = getattr(transcription, "text", None) if transcription else None
                    if text:
                        stats.bot_parts.append(text)

                    if getattr(content, "turn_complete", False):
                        stats.turns += 1
                        stats.flush_transcripts()
                        stats.reset_turn()

                audio = _extract_audio(message)
                if audio:
                    if stats.dormant:
                        # Modo dormido: descartar audio tardio del servidor.
                        stats.dropped_late_chunks += 1
                    elif stats.local_barge_in:
                        # Descartar audio tardio del turno interrumpido.
                        stats.dropped_late_chunks += 1
                    else:
                        stats.on_audio(audio)
                        playback.feed(audio)

                responses = [] if bridge is not None else _tool_responses(message)
                if bridge is not None and not stats.dormant:
                    call = getattr(message, "tool_call", None)
                    for fc in (getattr(call, "function_calls", None) or []) if call else []:
                        name = getattr(fc, "name", "") or ""
                        call_args = getattr(fc, "args", None) or {}
                        call_id = getattr(fc, "id", None)
                        stats.tool_calls += 1
                        print(f"[TOOL] {name}({dict(call_args)})", flush=True)
                        try:
                            bridge.on_tool_call(name, dict(call_args), call_id)
                        except Exception as exc:
                            # Una tool que falla no debe detener la escucha.
                            stats.tool_errors += 1
                            print(
                                f"[TOOL] error {name}: {type(exc).__name__}: {exc}",
                                flush=True,
                            )
                if responses:
                    stats.tool_calls += len(responses)
                    await session.send_tool_response(function_responses=responses)

                go_away = getattr(message, "go_away", None)
                if go_away is not None:
                    print(
                        "[AVISO] el servidor cerrara la sesion: "
                        f"{getattr(go_away, 'time_left', '?')}",
                        flush=True,
                    )

                if stop_event.is_set():
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            stats.session_error = exc
            stats.session_lost = True
            stats.session_lost_reason = f"{type(exc).__name__}: {exc}"
            
            # Clasificar excepción usando helpers compartidos (_describe_error, _is_config_error, _is_language_error)
            # para consistencia con _open_session / config_candidates
            _, exc_desc = _describe_error(exc)
            code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            try:
                code = int(code) if code is not None else None
            except (TypeError, ValueError):
                code = None
            
            # Errores recuperables (reconexión automática)
            recoverable_codes = {1006, 1007, 1008}  # abnormal closure, unsupported language, inactivity
            is_recoverable = (
                code in recoverable_codes
                or _is_abnormal_closure(exc)
                or _is_inactivity_error(exc)
                or _is_language_error(exc)
            )
            
            # Errores fatales (no reintentar automáticamente)
            # 400 solo es fatal si NO es error de config (speech_config, voice, language, transcription)
            fatal_codes = {401, 403, 404, 429, 500, 503}
            is_fatal = (
                (code in fatal_codes)
                or (code == 400 and not _is_config_error(exc))
                or "resource_exhausted" in str(exc).lower()
            )
            
            if not stop_event.is_set():
                if is_recoverable:
                    print(
                        f"[LIVE] receive error (RECUPERABLE): {type(exc).__name__}: {exc} "
                        f"→ reintentando reconexión...",
                        flush=True,
                    )
                elif is_fatal:
                    print(
                        f"[LIVE] receive error (FATAL): {type(exc).__name__}: {exc} "
                        f"→ no se reintentará",
                        flush=True,
                    )
                else:
                    print(
                        f"[LIVE] receive error (DESCONOCIDO): {type(exc).__name__}: {exc} "
                        f"→ se evaluará en _converse",
                        flush=True,
                    )
            return

        if stop_event.is_set():
            break
        if got_message:
            empty_cycles = 0
            # Cede el control al loop: si el SDK cierra el iterador en cada
            # turno, sin este yield un watcher de parada podria no ejecutarse.
            await asyncio.sleep(0)
            continue
        empty_cycles += 1
        if empty_cycles >= 2:
            if stats.dormant:
                # Dormido no hay turnos del servidor: no confundir silencio con
                # sesion cerrada. El mic sigue capturando para la sonda local.
                empty_cycles = 0
                await asyncio.sleep(0.05)
                continue
            # El iterador termino sin error pero la sesion deberia seguir viva:
            # se marca como perdida para que _converse la reabra y el micro no
            # quede enviando audio a una sesion que ya no responde.
            stats.session_lost = True
            stats.session_error = RuntimeError("receive sin datos")
            stats.session_lost_reason = "receive sin datos"
            print("[LIVE] receive sin datos: reabriendo sesion...", flush=True)
            return
        await asyncio.sleep(0.05)


def _drain_queue(queue: asyncio.Queue, batch_size: int = 20) -> None:
    """Descarta audio viejo para no reenviarlo tras un corte o reconexion.

    Cede el control cada `batch_size` frames para no bloquear el loop
    si la cola tiene miles de elementos acumulados.
    """
    count = 0
    while True:
        try:
            queue.get_nowait()
            count += 1
            if count % batch_size == 0:
                # Ceder control para que otras tareas corran
                # Nota: esta funcion es sincrona, asi que usamos asyncio.get_event_loop()
                # si estamos en un loop, pero en contexto sync no hay await.
                # La version async se usa en _mic_supervisor y reconexion.
                pass
        except asyncio.QueueEmpty:
            return


async def _drain_queue_async(queue: asyncio.Queue, batch_size: int = 20) -> None:
    """Version asincrona de _drain_queue que cede el control periodicamente."""
    count = 0
    while True:
        try:
            queue.get_nowait()
            count += 1
            if count % batch_size == 0:
                await asyncio.sleep(0)
        except asyncio.QueueEmpty:
            return


async def mic_loop(session_ref: dict, mic: Microphone, queue: asyncio.Queue, stats: Stats,
                   playback: Playback, args) -> None:
    while not mic.closing:
        pcm = await queue.get()
        if mic.closing:
            break
        if stats.dormant:
            # Modo dormido: no se envia voz a Gemini; solo sonda local de
            # despertar para no reaccionar a la letra de la musica.
            stats.consecutive_loud = 0
            # Evitar sondas concurrentes o con transcripcion pendiente:
            # probe_busy = ya hay un worker transcribiendo
            # probe_pending = hay un resultado esperando a ser evaluado
            if not stats.probe_busy and not stats.probe_pending:
                try:
                    _dormant_probe(pcm, stats)
                except Exception as exc:
                    print(f"[MIC] probe error: {type(exc).__name__}: {exc}", flush=True)
            if not stats.dormant:
                # [WAKE]: el primer turno arranca sin restos de la sonda ni del
                # barge-in anterior.
                stats.reset_turn()
                stats.last_keepalive = 0.0
            # Keep-alive: 20 ms de silencio cada 5 s para que el servidor no
            # cierre la sesion por inactividad (1008) mientras esta dormido.
            now = time.monotonic()
            if now - stats.last_keepalive >= 5.0:
                stats.last_keepalive = now
                session = session_ref.get("session")
                if session is not None:
                    try:
                        await asyncio.wait_for(
                            _send_audio(session, b"\x00\x00" * 320),
                            timeout=_MIC_SEND_TIMEOUT_S,
                        )
                    except asyncio.TimeoutError:
                        print("[MIC] keep-alive lento; sigo escuchando", flush=True)
                    except Exception as exc:
                        print(
                            f"[MIC] keep-alive fallo: {type(exc).__name__}: {exc}",
                            flush=True,
                        )
            continue
        # Barge-in local inmediato: si el bot esta hablando y el microfono
        # detecta voz fuerte durante ~80 ms, se vacia la salida (cola + buffer
        # del dispositivo) sin esperar al evento interrupted del servidor.
        if playback.active() or playback.recent(args.cooldown):
            arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
            rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
            if rms > args.min_rms:
                stats.consecutive_loud += 1
            else:
                stats.consecutive_loud = 0
            if (
                stats.consecutive_loud >= _LOCAL_BARGE_FRAMES
                and not stats.local_barge_in
                and (time.monotonic() - stats.started) >= args.grace
            ):
                stats.local_barge_in = True
                stats.local_barge_in_at = time.monotonic()
                stats.consecutive_loud = 0
                dropped = playback.flush(immediate=True)
                stats.interrupts += 1
                print(
                    f"[LOCAL BARGE-IN] voz detectada (rms={rms:.0f}, "
                    f"descartados={dropped} chunks)",
                    flush=True,
                )
                session = session_ref.get("session")
                if session is not None:
                    try:
                        await _signal_activity_start(session, stats.vad_active)
                    except Exception as exc:
                        print(
                            f"[MIC] activity_start fallo: "
                            f"{type(exc).__name__}: {exc}",
                            flush=True,
                        )
        else:
            stats.consecutive_loud = 0
        session = session_ref.get("session")
        if session is None:
            await asyncio.sleep(0.05)
            continue
        try:
            # Un envio colgado no debe congelar la captura: si tarda demasiado,
            # se descarta ese frame y se sigue con audio fresco.
            await asyncio.wait_for(
                _send_audio(session, pcm), timeout=_MIC_SEND_TIMEOUT_S
            )
        except asyncio.TimeoutError:
            print("[MIC] envio bloqueado: descarto audio atrasado y sigo", flush=True)
            await _drain_queue_async(queue)
            continue
        except Exception as exc:
            # No matamos la captura: la sesion puede reabrirse al despertar.
            print(
                f"[MIC] envio fallo, sigo capturando: {type(exc).__name__}: {exc}",
                flush=True,
            )
            await asyncio.sleep(0.1)
            continue
        stats.audio_in_bytes += len(pcm)


async def _mic_supervisor(session_ref: dict, mic: Microphone, queue: asyncio.Queue,
                          stats: Stats, playback: Playback, args) -> None:
    """Reinicia la captura si `mic_loop` muere por un error inesperado.

    La captura de audio es el latido de la sesion: si se detiene, el usuario
    deja de ser escuchado aunque Gemini siga conectado. Este supervisor la
    mantiene viva hasta que se cierre el microfono de verdad.
    """
    loop = asyncio.get_running_loop()
    device = getattr(mic, '_device', None)
    restart_attempts = 0
    MAX_RESTART_ATTEMPTS = 5
    while not mic.closing:
        try:
            await mic_loop(session_ref, mic, queue, stats, playback, args)
            restart_attempts = 0  # reset on clean exit
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(
                f"[MIC] captura reiniciada tras error: {type(exc).__name__}: {exc}",
                flush=True,
            )
            # Cerrar microfono actual y limpiar cola para no mezclar frames viejos
            try:
                mic.close()
            except Exception:
                pass
            restart_attempts += 1
            if restart_attempts > MAX_RESTART_ATTEMPTS:
                print(
                    f"[MIC] demasiados fallos reiniciando captura ({restart_attempts}), "
                    f"deteniendo supervisor",
                    flush=True,
                )
                break
            # Nueva cola y nuevo microfono
            queue = asyncio.Queue(maxsize=50)
            mic = Microphone(loop, queue, device=device)
            try:
                mic.start()
            except Exception as e:
                print(f"[MIC] no pude reiniciar microfono: {e}", flush=True)
                restart_attempts += 1
                if restart_attempts > MAX_RESTART_ATTEMPTS:
                    print(
                        f"[MIC] demasiados fallos reiniciando captura ({restart_attempts}), "
                        f"deteniendo supervisor",
                        flush=True,
                    )
                    break
                await asyncio.sleep(0.5)
                continue
            await asyncio.sleep(0.1)
            continue
        if mic.closing:
            break
        # mic_loop solo deberia terminar al cerrar; si no, se reintenta.
        await asyncio.sleep(0.05)


# ---------------------------------------------------------------------------
# Configuracion y errores
# ---------------------------------------------------------------------------
def _build_config(args, level: int, tools: list | None = None):
    """level 2 = voz(+idioma)+transcripciones, 1 = voz sin idioma, 0 = minimo.

    `language_code` se envia por defecto en español (es-US) si hay idioma
    configurado: native-audio rechaza codigos que no soporta (1007). El
    fallback de `config_candidates` reintenta sin idioma si aun asi falla.
    `tools` permite inyectar las declaraciones reales de live_tools (Fase 3).

    Returns:
        tuple: (LiveConnectConfig, vad_active_bool)
    """
    prompt = SYSTEM_PROMPT_REAL if getattr(args, "real_tools", False) else SYSTEM_PROMPT
    declarations = TOOL_DECLARATIONS if tools is None else tools
    kwargs = {"response_modalities": ["AUDIO"]}
    try:
        kwargs["system_instruction"] = types.Content(
            parts=[types.Part(text=prompt)]
        )
    except Exception:
        pass

    vad_active = False
    if level >= 1:
        try:
            speech_kwargs = {
                "voice_config": types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=args.voice
                    )
                )
            }
            if level >= 2 and args.language:
                speech_kwargs["language_code"] = args.language
            kwargs["speech_config"] = types.SpeechConfig(**speech_kwargs)
        except Exception as exc:
            print(f"[CONFIG] sin speech_config: {exc}", flush=True)

        try:
            kwargs["input_audio_transcription"] = types.AudioTranscriptionConfig()
            kwargs["output_audio_transcription"] = types.AudioTranscriptionConfig()
        except Exception as exc:
            print(f"[CONFIG] sin transcripciones: {exc}", flush=True)
        try:
            vad = types.AutomaticActivityDetection(
                disabled=False,
                silence_duration_ms=args.silence_ms,
                prefix_padding_ms=args.prefix_ms,
                start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_HIGH,
            )
        except Exception:
            try:
                vad = types.AutomaticActivityDetection(
                    disabled=False,
                    silence_duration_ms=args.silence_ms,
                    prefix_padding_ms=args.prefix_ms,
                )
            except Exception:
                vad = None
        if vad is not None:
            vad_active = True
            kwargs["realtime_input_config"] = types.RealtimeInputConfig(
                automatic_activity_detection=vad
            )

    try:
        kwargs["tools"] = [types.Tool(function_declarations=declarations)]
    except Exception as exc:
        print(f"[CONFIG] sin tools: {exc}", flush=True)

    return types.LiveConnectConfig(**kwargs), vad_active


def config_candidates(args, tools: list | None = None) -> list:
    """De mas a menos completo; el retry por 1007 usa el nivel 1 (voz sin idioma).

    Returns:
        list: Lista de tuplas (LiveConnectConfig, vad_active_bool)
    """
    candidates = []
    for level in (2, 1, 0):
        try:
            candidates.append(_build_config(args, level, tools))
        except Exception as exc:
            print(f"[CONFIG] variante nivel {level} rechazada: {exc}", flush=True)
    if not candidates:
        raise RuntimeError("No pude construir LiveConnectConfig")
    return candidates


def _describe_error(exc) -> tuple[int, str]:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    status = getattr(exc, "status", None) or ""
    text = f"{type(exc).__name__}: {exc}"
    low = f"{text} {status}".lower()

    try:
        code = int(code) if code is not None else None
    except (TypeError, ValueError):
        code = None

    if code == 429 or "429" in low or "resource_exhausted" in low or "quota" in low:
        return 2, (
            "[CUOTA] 429 RESOURCE_EXHAUSTED: el Free Tier no cubre esta sesion.\n"
            "  - Prueba otro alias con --model (p. ej. gemini-2.5-flash-preview-native-audio).\n"
            "  - Revisa limites en https://aistudio.google.com/apikey y el uso del dia.\n"
            "  - Si el proyecto no tiene facturacion, Live puede requerirla."
        )
    if code == 403 or "403" in low or "permission_denied" in low or "api key" in low:
        return 3, (
            "[AUTH] 403 PERMISSION_DENIED / API key invalida.\n"
            "  - Comprueba GEMINI_API_KEY en .env (sin comillas ni espacios).\n"
            "  - Verifica que la key pertenece al proyecto con Live habilitado."
        )
    if code == 1007 or "unsupported language" in low:
        return 1, (
            "[IDIOMA] 1007: el modelo rechaza el language_code enviado.\n"
            "  - Omitelo: --language \"\" (o no pases --language).\n"
            "  - El system_instruction ya fuerza respuestas en espanol."
        )
    if code == 404 or "not found" in low or "not_found" in low:
        return 4, (
            "[MODELO] 404: el modelo Live no existe para esta key/region.\n"
            "  - Prueba --model con otro alias disponible en AI Studio."
        )
    return 1, f"[ERROR] {text}"


def _is_config_error(exc) -> bool:
    code = getattr(exc, "code", None)
    text = str(exc).lower()
    try:
        code = int(code) if code is not None else None
    except (TypeError, ValueError):
        code = None
    if code not in (None, 400):
        return False
    return any(
        token in text
        for token in (
            "speech_config",
            "speechconfig",
            "voice",
            "language",
            "unsupported",
            "transcription",
        )
    )


def _is_language_error(exc) -> bool:
    """1007 = el modelo no soporta el language_code enviado."""
    code = getattr(exc, "code", None)
    try:
        code = int(code) if code is not None else None
    except (TypeError, ValueError):
        code = None
    text = str(exc).lower()
    return code == 1007 or "unsupported language" in text or "language code" in text


def _is_abnormal_closure(exc) -> bool:
    """1006 = cierre abrupto de la sesion Live (abnormal closure)."""
    code = getattr(exc, "code", None)
    try:
        code = int(code) if code is not None else None
    except (TypeError, ValueError):
        code = None
    text = str(exc).lower()
    return code == 1006 or "abnormal closure" in text or "1006" in text


def _is_inactivity_error(exc) -> bool:
    """1008 = el servidor cierra por inactividad del cliente."""
    code = getattr(exc, "code", None)
    try:
        code = int(code) if code is not None else None
    except (TypeError, ValueError):
        code = None
    text = str(exc).lower()
    return (
        code == 1008
        or "1008" in text
        or "client inactivity" in text
        or "due to inactivity" in text
    )


async def _open_session(client, model: str, configs: list):
    last = None
    for index, cfg_tuple in enumerate(configs):
        cfg, _vad_active = cfg_tuple
        try:
            manager = client.aio.live.connect(model=model, config=cfg)
            session = await manager.__aenter__()
            if index:
                print("[CONFIG] usando variante reducida", flush=True)
            return manager, session, cfg_tuple
        except Exception as exc:
            last = exc
            retryable = _is_config_error(exc) or _is_language_error(exc)
            if not retryable or index == len(configs) - 1:
                raise
            if _is_language_error(exc):
                print(
                    "[CONFIG] 1007 idioma no soportado: reintento limpio sin "
                    "language_code (el prompt fuerza espanol)",
                    flush=True,
                )
            else:
                print(f"[CONFIG] reintento sin extras: {exc}", flush=True)
    raise last


async def _converse(session, args, stats: Stats, playback: Playback, mic: Microphone,
                    queue: asyncio.Queue, stop_event: asyncio.Event,
                    bridge=None, holder=None, client=None, configs=None,
                    manager_ref=None, current_cfg_tuple=None) -> None:
    # Descarta el audio capturado mientras se conectaba o reintentaba.
    await _drain_queue_async(queue)

    # Vad_active del config actual para _signal_activity_start
    if current_cfg_tuple is not None:
        _, vad_active = current_cfg_tuple
        stats.vad_active = vad_active

    # Referencia mutable: permite reabrir la sesion sin matar el mic.
    session_ref = {"session": session}

    if bridge is not None and holder is not None:
        running_loop = asyncio.get_running_loop()

        def _send_tool_result(call_id, name, payload):
            # Evitar enviar respuestas si el bridge está cerrado (evita
            # "Event loop is closed" o enviar a sesión muerta).
            if bridge._closed.is_set():
                return
            live = session_ref.get("session")
            if live is None:
                return

            async def _send():
                await asyncio.wait_for(
                    live.send_tool_response(
                        function_responses=[
                            types.FunctionResponse(
                                id=call_id,
                                name=name,
                                response={"result": payload},
                            )
                        ]
                    ),
                    timeout=_TOOL_RESPONSE_TIMEOUT_S,
                )

            coro = _send()
            try:
                future = asyncio.run_coroutine_threadsafe(coro, running_loop)
            except RuntimeError:
                coro.close()
                return

            def _done(fut):
                try:
                    fut.result()
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    # Una respuesta perdida no debe trabar el resto de turnos.
                    print(
                        f"[TOOL] respuesta no enviada: {type(exc).__name__}: {exc}",
                        flush=True,
                    )

            future.add_done_callback(_done)

        holder["send"] = _send_tool_result

    mic_task = asyncio.create_task(
        _mic_supervisor(session_ref, mic, queue, stats, playback, args)
    )
    try:
        if not args.no_greet:
            await session_ref["session"].send_client_content(
                turns=[
                    types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                text="Presentate en una frase y di que estas listo."
                            )
                        ],
                    )
                ],
                turn_complete=True,
            )

        inactivity_reconnects = 0
        while not stop_event.is_set():
            stats.session_lost = False
            stats.session_error = None
            stats.session_lost_reason = None
            await receive_loop(
                session_ref["session"], playback, stats, stop_event, mic, args, bridge
            )
            if stop_event.is_set():
                break
            exc = stats.session_error
            if not stats.session_lost or exc is None:
                break  # fin normal (duracion o Ctrl+C)
            empty_receive = stats.session_lost_reason == "receive sin datos"
            recoverable = (
                stats.dormant or _is_inactivity_error(exc) or empty_receive
            )
            if not recoverable or client is None or configs is None:
                raise exc
            inactivity_reconnects += 1
            if inactivity_reconnects > 3:
                print("[LIVE] demasiados cortes de sesion; salgo", flush=True)
                raise exc
            if stats.dormant:
                print(
                    "[DORMIDO] sesion cerrada por inactividad (1008); esperando "
                    f"'Mochi'/'despierta' para reconectar ({inactivity_reconnects}/3)",
                    flush=True,
                )
                while not stop_event.is_set() and stats.dormant:
                    await asyncio.sleep(0.2)
                if stop_event.is_set():
                    break
                print("[DORMIDO] despertando: reabriendo sesion Live...", flush=True)
            elif empty_receive:
                print(
                    "[LIVE] receive sin datos: reabriendo sesion Live "
                    f"({inactivity_reconnects}/3)",
                    flush=True,
                )
            else:
                print(
                    "[LIVE] sesion perdida por inactividad: reabriendo "
                    f"({inactivity_reconnects}/3)",
                    flush=True,
                )
            if manager_ref is not None:
                old_manager = manager_ref.get("manager")
                if old_manager is not None:
                    try:
                        await old_manager.__aexit__(None, None, None)
                    except Exception:
                        pass
            new_manager, new_session, new_cfg_tuple = await _open_session(client, args.model, configs)
            if manager_ref is not None:
                manager_ref["manager"] = new_manager
            session_ref["session"] = new_session
            # Actualizar vad_active para la nueva sesion
            _, vad_active = new_cfg_tuple
            stats.vad_active = vad_active
            # El audio capturado durante el corte ya no sirve: al reabrir se
            # empieza con sonido fresco y el estado de turno limpio.
            await _drain_queue_async(queue)
            stats.reset_turn()
            stats.last_keepalive = 0.0
            print("[OK] sesion Live reabierta y lista para el siguiente turno", flush=True)
    finally:
        stop_event.set()
        # 1) cortar el microfono: el callback deja de encolar en cuanto closing=True
        mic.close()
        # 2) recien despues cancelamos la tarea que consume la cola
        mic_task.cancel()
        try:
            await mic_task
        except asyncio.CancelledError:
            pass
        except Exception:
            pass


async def run(args) -> int:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("[ERROR] Falta GEMINI_API_KEY en .env o en el entorno.", flush=True)
        return 3

    print("=== Gemini Live spike ===", flush=True)
    print(f"modelo:     {args.model}", flush=True)
    print(f"voz:        {args.voice} (idioma: {args.language or 'auto'})", flush=True)
    print(f"api key:    {api_key[:6]}...{api_key[-4:]}", flush=True)
    print(f"duracion:   {args.duration:.0f} s", flush=True)
    print(
        f"tools:      {'reales (TOOL_REGISTRY)' if args.real_tools else 'dummy (get_current_time, echo)'}",
        flush=True,
    )
    print(
        f"VAD:        silence={args.silence_ms} ms prefix={args.prefix_ms} ms | "
        f"min-rms={args.min_rms:.0f} grace={args.grace:.1f}s "
        f"cooldown={args.cooldown:.2f}s",
        flush=True,
    )
    print("Ctrl+C para salir.\n", flush=True)

    try:
        http_options = types.HttpOptions(api_version="v1beta")
        client = genai.Client(api_key=api_key, http_options=http_options)
    except Exception:
        client = genai.Client(api_key=api_key)

    try:
        playback = Playback()
        playback.start()
    except Exception as exc:
        print(f"[AUDIO] no pude abrir el altavoz: {exc}", flush=True)
        print("  Usa --list-devices para ver los dispositivos disponibles.", flush=True)
        return 1

    stats = Stats()
    loop = asyncio.get_running_loop()

    bridge = None
    holder = None
    declarations = None
    if getattr(args, "real_tools", False):
        from live_tools import LiveToolBridge

        holder = {"send": None}

        def _send_later(call_id, name, payload):
            sender = holder.get("send")
            if sender is not None:
                sender(call_id, name, payload)

        bridge = LiveToolBridge(_send_later)
        declarations = bridge.declarations
        print(
            f"tools:      {len(declarations)} declaraciones reales "
            f"(TOOL_REGISTRY + confirm_action)",
            flush=True,
        )

    configs = config_candidates(args, declarations)
    language_retried = False
    exit_code = 0
    abnormal_retries = 0
    MAX_ABNORMAL_RETRIES = 3

    while True:
        queue: asyncio.Queue = asyncio.Queue(maxsize=50)
        mic = Microphone(loop, queue, device=args.device)
        try:
            mic.start()
        except Exception as exc:
            print(f"[AUDIO] {exc}", flush=True)
            print("  Usa --list-devices para ver los dispositivos disponibles.", flush=True)
            exit_code = 1
            break

        manager = None
        manager_ref = None
        stop_event = asyncio.Event()
        try:
            try:
                manager, session = await _open_session(client, args.model, configs)
            except Exception as exc:
                if _is_language_error(exc) and not language_retried:
                    language_retried = True
                    configs = configs[1:] or configs
                    print(
                        "[CONFIG] 1007 idioma no soportado: reintento limpio sin "
                        "language_code",
                        flush=True,
                    )
                    continue
                raise

            print(
                f"[OK] sesion Live conectada | micro {mic.rate} Hz -> PCM "
                f"{INPUT_RATE} Hz | altavoz {playback.samplerate} Hz\n",
                flush=True,
            )
            manager_ref = {"manager": manager}
            # Guardar el config tuple actual (incluye vad_active)
            current_cfg_tuple = configs[0]

            await asyncio.wait_for(
                _converse(
                    session, args, stats, playback, mic, queue, stop_event,
                    bridge, holder, client, configs, manager_ref, current_cfg_tuple,
                ),
                timeout=args.duration,
            )
            break
        except asyncio.TimeoutError:
            print(f"\n[FIN] duracion alcanzada ({args.duration:.0f} s)", flush=True)
            break
        except (KeyboardInterrupt, asyncio.CancelledError):
            print("\n[FIN] interrumpido por el usuario", flush=True)
            break
        except Exception as exc:
            if _is_abnormal_closure(exc):
                abnormal_retries += 1
                print(
                    f"[RECONECTANDO] sesion cerrada abruptamente (1006); "
                    f"reintento {abnormal_retries}/{MAX_ABNORMAL_RETRIES}...",
                    flush=True,
                )
                if abnormal_retries > MAX_ABNORMAL_RETRIES:
                    print(
                        "[RECONECTANDO] demasiados cierres abruptos; abortando.",
                        flush=True,
                    )
                    break
                continue
            exit_code, message = _describe_error(exc)
            print(message, flush=True)
            break
        finally:
            # El microfono se corta SIEMPRE antes de cerrar la sesion.
            stop_event.set()
            mic.close()
            playback.flush()
            current_manager = (
                manager_ref.get("manager") if manager_ref is not None else manager
            )
            if current_manager is not None:
                try:
                    await current_manager.__aexit__(None, None, None)
                except Exception:
                    pass
                if manager_ref is not None:
                    manager_ref["manager"] = None

    playback.close()
    if bridge is not None:
        bridge.close()
    stats.summary()
    return exit_code


def _list_devices() -> None:
    print(sd.query_devices(), flush=True)
    print("\nDispositivo por defecto:", sd.default.device, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Spike aislado de Gemini Live API")
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_LIVE_MODEL", DEFAULT_MODEL),
        help=f"Modelo Live (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--voice",
        default=os.environ.get("GEMINI_LIVE_VOICE", DEFAULT_VOICE),
        help=f"Voz prebuilt (default: {DEFAULT_VOICE})",
    )
    parser.add_argument(
        "--language",
        default=prompts.get_live_language(),
        help=(
            "Codigo de idioma (ej. es-US). Por defecto es-US para forzar voz/"
            "entrada en espanol; usa --language \"\" para auto."
        ),
    )
    parser.add_argument("--duration", type=float, default=180.0)
    parser.add_argument(
        "--silence-ms",
        type=int,
        default=int(os.environ.get("LIVE_SILENCE_MS", "600")),
        help="Silencio para cerrar turno (default 600 ms)",
    )
    parser.add_argument(
        "--prefix-ms",
        type=int,
        default=int(os.environ.get("LIVE_PREFIX_MS", "140")),
        help="Audio previo que conserva el VAD (default 140 ms)",
    )
    parser.add_argument(
        "--min-rms",
        type=float,
        default=float(os.environ.get("LIVE_MIN_RMS", "750")),
        help="RMS minimo (int16) para aceptar barge-in (default 750)",
    )
    parser.add_argument(
        "--grace",
        type=float,
        default=float(os.environ.get("LIVE_GRACE", "2.5")),
        help="Segundos tras conectar en los que se ignoran interrupciones",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=float(os.environ.get("LIVE_COOLDOWN", "0.30")),
        help="Segundos tras el ultimo audio del bot para ignorar colas de eco",
    )
    parser.add_argument(
        "--real-tools",
        action="store_true",
        help="Conecta TOOL_REGISTRY real (live_tools) en lugar de las tools dummy",
    )
    parser.add_argument("--device", default=None, help="Indice o nombre de entrada")
    parser.add_argument("--no-greet", action="store_true", help="No pedir saludo inicial")
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()

    if args.list_devices:
        _list_devices()
        return 0
    if genai is None:
        print(
            "[ERROR] Falta google-genai. Instala: pip install \"google-genai>=1.0.0\"",
            flush=True,
        )
        return 1
    if args.device is not None:
        try:
            args.device = int(args.device)
        except (TypeError, ValueError):
            pass

    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
