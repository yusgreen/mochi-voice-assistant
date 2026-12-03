"""Capacidades de voz (STT + TTS) para Fase 6 (JARVIS).

Diseño ligero para hardware justo (RTX 3050 / 8 GB RAM), inspirado en el
patrón de "backends registrados" de OpenJarvis (open-jarvis/OpenJarvis) pero
simplificado para nuestro tamaño de proyecto.

Arquitectura (estilo OpenJarvis, simplificado):
    - STTBackend / TTSBackend: clases base con contrato común.
    - Backends concretos: CloudSTT, FasterWhisperSTT, EdgeTTSTTS, Pyttsx3TTS.
    - Registry (dict) + factory para seleccionar backend activo por config/env.
    - Funciones públicas record_and_transcribe() / speak_text() delegan a los
      backends activos, manteniendo la interfaz que usa main.py.

Para añadir un nuevo backend en el futuro:
    1. Crear una clase que herede de STTBackend/TTSBackend.
    2. Implementar transcribe()/speak() y actualizar last_error en fallos.
    3. Registrarla en STT_BACKENDS/TTS_BACKENDS.
    4. Añadir su nombre a la lógica de get_stt_backend()/get_tts_backend().

Resiliencia en Windows:
    - Temp files se crean con mkstemp y se CIERRAN antes de reabrir (evita
      EACCES de PyAV/faster-whisper en Windows).
    - Limpieza en finally.
    - Fallback de compute_type (float16 -> int8) si la GPU falla.
"""
import asyncio
import logging
import os
import config
import pathlib
import tempfile
import time
import wave

logger = logging.getLogger(__name__)

# --- Control de cancelación TTS (barge-in) ---
_tts_cancel = {"value": False}
_tts_state = {"speaking": False}
_fw_cache = {"instance": None}


def cancel_tts() -> None:
    _tts_cancel["value"] = True


def reset_tts_cancel() -> None:
    if not _tts_state["speaking"]:
        _tts_cancel["value"] = False


def tts_was_cancelled() -> bool:
    return bool(_tts_cancel["value"])


DEFAULT_SAMPLERATE = 16000
DEFAULT_VOICE = "es-ES-AlvaroNeural"

VAD_FRAME_MS = 30
MAX_RECORD_SECONDS = 15
MIN_VOICE_FRAMES = 8  # ~240ms de voz mínima
INITIAL_TIMEOUT_S = 8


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


SILENCE_TIMEOUT_MS = _env_int("SILENCE_TIMEOUT_MS", 700)
MIN_SPEECH_FRAMES = _env_int("MIN_SPEECH_FRAMES", 5)


# ---------------------------------------------------------------------------
# Clases base (contrato común, estilo OpenJarvis)
# ---------------------------------------------------------------------------


class STTBackend:
    """Contrato común para backends de Speech-to-Text."""

    name = "stt-base"

    def __init__(self):
        self._last_error = None

    def transcribe(self, audio_path: str):
        """Devuelve (texto, error). Actualiza last_error."""
        raise NotImplementedError

    def last_error(self):
        return self._last_error


class TTSBackend:
    """Contrato común para backends de Text-to-Speech."""

    name = "tts-base"

    def __init__(self):
        self._last_error = None

    def speak(self, text: str):
        """Reproduce el texto. Devuelve (ok, error)."""
        raise NotImplementedError

    def last_error(self):
        return self._last_error


# ---------------------------------------------------------------------------
# Backends STT
# ---------------------------------------------------------------------------


# Cache de cliente Groq (evita TLS handshake por turno)
_groq_client_cache = {"client": None, "key": None}


def _get_groq_client():
    import os

    groq_key = os.environ.get("GROQ_API_KEY") or config.get_env("GROQ_API_KEY")
    if not groq_key:
        return None
    from openai import OpenAI

    try:
        from unittest.mock import MagicMock as _MM
        _is_mock = isinstance(OpenAI, _MM)
    except Exception:
        _is_mock = False

    if (not _is_mock) and _groq_client_cache["client"] is not None and _groq_client_cache["key"] == groq_key:
        return _groq_client_cache["client"]

    timeout = _env_float("GROQ_STT_TIMEOUT", 8)
    client = OpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1", timeout=timeout)
    if not _is_mock:
        _groq_client_cache["client"] = client
        _groq_client_cache["key"] = groq_key
    return client


_stt_prompt_cache = {"mtime": None, "prompt": None}


def _build_stt_prompt():
    override = os.environ.get("GROQ_STT_PROMPT") or config.get_env("GROQ_STT_PROMPT")
    if override:
        return override
    try:
        import tools

        mtime = tools._load_apps_cache.get("mtime")
    except Exception:
        mtime = None
    if _stt_prompt_cache["mtime"] == mtime and _stt_prompt_cache["prompt"] is not None:
        return _stt_prompt_cache["prompt"]
    try:
        import tools

        apps = tools._load_apps()
    except Exception:
        apps = {}
    aliases = []
    for app in apps.values():
        for a in app.get("alias", []):
            if a and a not in aliases:
                aliases.append(a)
    # Asegurar alias "blog de notas" para el bloc de notas
    if "bloc de notas" in [a.lower() for a in aliases] and "blog de notas" not in [a.lower() for a in aliases]:
        aliases.append("blog de notas")
    parts = aliases + [
        "Mochi.", "Abre WhatsApp.", "Abre el bloc de notas.", "Apunta una nota.",
        "¿Qué hora es?", "Llámame Ángel.", "Pon música.", "Me gusta esta canción.",
        "Recomiéndame algo que me guste.", "Olvida mis gustos.", "Mis favoritas.",
        "Siguiente canción.", "Pausa la música.", "Crea una playlist llamada Rock.",
        "Abre YouTube.", "Abre AIMP.", "Baja el volumen.", "Sube el volumen.",
    ]
    prompt = " ".join(parts)
    # Cap ~220 tokens (~880 chars)
    if len(prompt) > 880:
        prompt = prompt[:880]
    _stt_prompt_cache["mtime"] = mtime
    _stt_prompt_cache["prompt"] = prompt
    return prompt


class CloudSTT(STTBackend):
    name = "cloud"

    def transcribe(self, audio_path: str):
        import llm

        mode = (config.get_pref("stt_fallback_mode") or "auto").lower()
        if mode == "local_only":
            self._last_error = "Modo local_only: se omite la nube."
            return None, self._last_error

        import os

        groq_key = os.environ.get("GROQ_API_KEY") or config.get_env("GROQ_API_KEY")
        print("STT: usando nube...")
        try:
            if groq_key:
                client = _get_groq_client()
                if client is None:
                    self._last_error = "No hay cliente Groq disponible."
                    return None, self._last_error
                model_name = os.environ.get("GROQ_STT_MODEL") or config.get_env("GROQ_STT_MODEL") or "whisper-large-v3-turbo"
                prompt = _build_stt_prompt()
            else:
                client = llm._get_client()
                if client is None:
                    self._last_error = "No hay cliente LLM / API key configurada para transcripción."
                    return None, self._last_error
                model_name = "whisper-1"
                prompt = None

            # open file manually to pass prompt
            f = open(audio_path, "rb")
            try:
                create_kwargs = {"model": model_name, "file": f, "language": "es", "temperature": 0.0}
                if prompt:
                    create_kwargs["prompt"] = prompt
                resp = client.audio.transcriptions.create(**create_kwargs)
            finally:
                f.close()
            text = getattr(resp, "text", None)
            if text is None:
                text = str(resp)
            text = _normalize_transcription((text or "").strip())
            if not text:
                self._last_error = "La nube devolvió texto vacío."
                return None, self._last_error
            self._last_error = None
            return text, None
        except Exception as e:
            logger.warning("STT nube falló: %s", e)
            self._last_error = f"Error de transcripción en nube: {e}"
            return None, self._last_error


class FasterWhisperSTT(STTBackend):
    name = "faster-whisper"

    def __init__(self, model_size=None, device=None, compute_type=None):
        super().__init__()

        self.model_size = model_size or (config.get_pref("stt_local_model") or "tiny")
        self.device = device or (config.get_pref("stt_local_device") or "cpu")
        self.compute_type = compute_type
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        import ctranslate2

        if self.compute_type is None:
            self.compute_type = "int8" if self.device == "cpu" else "float16"

        # Fallback compute_type si la GPU no soporta el solicitado (estilo OpenJarvis)
        try:
            supported = ctranslate2.get_supported_compute_types(self.device)
        except Exception:
            supported = None
        if supported is not None and self.compute_type not in supported:
            logger.warning(
                "compute_type '%s' no soportado en %s; usando int8.",
                self.compute_type, self.device,
            )
            self.compute_type = "int8" if "int8" in supported else sorted(supported)[0]

        try:
            self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        except Exception as e:
            # Último recurso: CPU int8
            logger.warning("Fallo cargando modelo en %s (%s); reintentando en CPU int8.", self.device, e)
            self.device = "cpu"
            self.compute_type = "int8"
            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, audio_path: str):

        mode = (config.get_pref("stt_fallback_mode") or "auto").lower()
        if mode == "cloud_only":
            self._last_error = "Modo cloud_only: se omite el fallback local."
            return None, self._last_error

        print("STT: cambiando a modo local (faster-whisper)...")
        # Temp file ya existe (audio_path). faster-whisper lo reabre; asegurar que
        # no haya handle abierto (patrón OpenJarvis: cerrar antes de reabrir).
        try:
            model = self._ensure_model()
        except Exception as e:
            logger.exception("No se pudo cargar el modelo local")
            self._last_error = f"No se pudo cargar faster-whisper: {e}"
            return None, self._last_error

        try:
            segments, info = model.transcribe(audio_path, beam_size=1, language="es")
            text = _normalize_transcription(" ".join(seg.text for seg in segments).strip())
            if not text:
                self._last_error = "El modelo local no detectó voz."
                return None, self._last_error
            self._last_error = None
            return text, None
        except Exception as e:
            logger.exception("STT local falló")
            self._last_error = f"Error de transcripción local: {e}"
            return None, self._last_error


# Registry STT
STT_BACKENDS = {
    "cloud": CloudSTT,
    "faster-whisper": FasterWhisperSTT,
}


def _stt_primary_name():

    mode = (config.get_pref("stt_fallback_mode") or "auto").lower()
    if mode == "local_only":
        return "faster-whisper"
    return "cloud"



def get_faster_whisper():
    """Instancia cacheada de FasterWhisperSTT (evita recargar modelo cada turno)."""
    if _fw_cache["instance"] is None:
        _fw_cache["instance"] = FasterWhisperSTT()
    return _fw_cache["instance"]


def get_stt_backend(name=None):
    if name is None:
        name = _stt_primary_name()
    cls = STT_BACKENDS.get(name)
    if cls is None:
        logger.warning("Backend STT desconocido '%s'; usando cloud.", name)
        cls = CloudSTT
    return cls()


# ---------------------------------------------------------------------------
# Backends TTS
# ---------------------------------------------------------------------------


class EdgeTTSTTS(TTSBackend):
    name = "edge-tts"

    def __init__(self, voice=None, rate=None):
        super().__init__()
        import os

        self.voice = voice or os.environ.get("TTS_VOICE") or DEFAULT_VOICE
        self.rate = rate or os.environ.get("TTS_RATE") or config.get_env("TTS_RATE") or "+0%"

    def speak(self, text: str):
        if not text:
            return True, None
        t0 = time.time()
        try:
            import tts_stream
            sentences = tts_stream.split_sentences(text)
            t_first = time.time()
            ok, err = tts_stream.play_sentences(
                sentences, self.voice, self.rate, lambda: _tts_cancel["value"]
            )
            logger.info("TTS total elapsed=%.2fs (primer audio tras %.2fs)", time.time() - t0, time.time() - t_first)
            if not ok:
                self._last_error = err or "edge-tts fallo"
                return False, self._last_error
            self._last_error = None
            return True, None
        except Exception as e:
            logger.warning("edge-tts fallo: %s", e)
            self._last_error = f"edge-tts fallo: {e}"
            return False, self._last_error

    async def _to_file(self, text, path):
        import edge_tts

        communicate = edge_tts.Communicate(text, self.voice, rate=self.rate)
        await communicate.save(path)


_pyttsx3_engine_cache = {"engine": None}


class Pyttsx3TTS(TTSBackend):
    name = "pyttsx3"

    def _get_engine(self):
        import pyttsx3

        if _pyttsx3_engine_cache["engine"] is not None:
            return _pyttsx3_engine_cache["engine"]
        engine = pyttsx3.init()
        # Velocidad (palabras por minuto). Default ~200; subimos un poco.
        try:
            rate = int(os.environ.get("PYTTSX3_RATE") or config.get_env("PYTTSX3_RATE") or 220)
            engine.setProperty("rate", rate)
        except (TypeError, ValueError):
            pass
        # Intentar voz en español
        try:
            voices = engine.getProperty("voices") or []
            preferred = None
            for v in voices:
                vid = str(getattr(v, "id", "")).lower()
                vname = str(getattr(v, "name", "")).lower()
                if "spanish" in vname or "es_" in vid or "es-" in vid or "helena" in vname or "sabina" in vname:
                    preferred = v
                    break
            if preferred is not None:
                engine.setProperty("voice", preferred.id)
        except Exception:
            pass
        _pyttsx3_engine_cache["engine"] = engine
        return engine

    def speak(self, text: str):
        if not text:
            return True, None
        try:
            engine = self._get_engine()
            engine.say(text)
            engine.runAndWait()
            self._last_error = None
            return True, None
        except Exception as e:
            logger.error("pyttsx3 falló: %s", e)
            # Invalidar cache por si el engine quedó en mal estado
            _pyttsx3_engine_cache["engine"] = None
            self._last_error = f"pyttsx3 falló: {e}"
            return False, self._last_error


TTS_BACKENDS = {
    "edge-tts": EdgeTTSTTS,
    # Piper se sintetiza dentro de tts_stream._synth; este backend usa la misma
    # ruta de reproducción/streaming y cae a Edge si Piper falla.
    "piper": EdgeTTSTTS,
    "pyttsx3": Pyttsx3TTS,
}


def _tts_primary_name():

    # Por defecto edge-tts; permite override por env/config si se añade.
    return os.environ.get("TTS_BACKEND") or "edge-tts"


def get_tts_backend(name=None):
    if name is None:
        name = _tts_primary_name()
    cls = TTS_BACKENDS.get(name)
    if cls is None:
        logger.warning("Backend TTS desconocido '%s'; usando edge-tts.", name)
        cls = EdgeTTSTTS
    return cls()


# ---------------------------------------------------------------------------
# Utilidades compartidas
# ---------------------------------------------------------------------------


def _play_mp3(path: str) -> None:
    from audio_playback import play_mp3
    play_mp3(path)


def _play_tone(freq: float, duration: float) -> None:
    try:
        import winsound

        winsound.Beep(int(freq), int(duration * 1000))
        return
    except Exception:
        pass
    try:
        import numpy as np
        import sounddevice as sd

        t = np.linspace(0, duration, int(DEFAULT_SAMPLERATE * duration), endpoint=False)
        wave_data = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        sd.play(wave_data, DEFAULT_SAMPLERATE)
        sd.wait()
    except Exception:
        pass


def beep_start() -> None:
    _play_tone(660, 0.07)
    _play_tone(880, 0.07)


def beep_stop() -> None:
    _play_tone(880, 0.07)
    _play_tone(660, 0.07)


def beep_error() -> None:
    _play_tone(330, 0.18)


def _resolve_input_device(mic):
    import sounddevice as sd

    candidates = []
    if mic is None or str(mic).strip() == "":
        try:
            candidates.append(sd.default.device[0])
        except Exception:
            pass
    elif not str(mic).isdigit():
        needle = str(mic).lower()
        for i, d in enumerate(sd.query_devices()):
            if d.get("max_input_channels", 0) > 0 and needle in d.get("name", "").lower():
                candidates.append(i)
    else:
        candidates.append(int(mic))

    for idx in candidates:
        try:
            info = sd.query_devices(idx)
            sr = int(info.get("default_samplerate") or 16000)
            if sr not in (8000, 16000, 32000, 48000):
                sr = 16000
            test_stream = sd.InputStream(samplerate=sr, channels=1, dtype="int16", blocksize=int(sr * 0.03), device=idx)
            test_stream.close()
            return idx
        except Exception:
            continue

    preferred = []
    others = []
    for i, d in enumerate(sd.query_devices()):
        if d.get("max_input_channels", 0) <= 0:
            continue
        name = d.get("name", "").lower()
        if "asignador" in name or "stereo mix" in name or "mezcla" in name:
            others.append(i)
        elif "mic" in name:
            preferred.append(i)
        else:
            others.append(i)
    for idx in preferred + others:
        try:
            info = sd.query_devices(idx)
            sr = int(info.get("default_samplerate") or 16000)
            if sr not in (8000, 16000, 32000, 48000):
                sr = 16000
            test_stream = sd.InputStream(samplerate=sr, channels=1, dtype="int16", blocksize=int(sr * 0.03), device=idx)
            test_stream.close()
            return idx
        except Exception:
            continue
    return None

# Cache del dispositivo de entrada resuelto
_input_device_cache = {"raw": None, "device": None, "samplerate": None, "valid": False}


def _cached_resolve_input_device(mic_raw):
    global _input_device_cache
    if _input_device_cache["valid"] and _input_device_cache["raw"] == mic_raw:
        return _input_device_cache["device"], _input_device_cache["samplerate"]
    mic_device = _resolve_input_device(mic_raw)
    samplerate = None
    if mic_device is not None:
        try:
            import sounddevice as sd

            dev_info = sd.query_devices(mic_device)
            native_sr = int(dev_info.get("default_samplerate") or DEFAULT_SAMPLERATE)
            if native_sr in (8000, 16000, 32000, 48000):
                samplerate = native_sr
        except Exception:
            samplerate = None
    if samplerate is None:
        samplerate = DEFAULT_SAMPLERATE
    _input_device_cache = {"raw": mic_raw, "device": mic_device, "samplerate": samplerate, "valid": True}
    return mic_device, samplerate


def record_audio(max_seconds: int = MAX_RECORD_SECONDS, samplerate: int = DEFAULT_SAMPLERATE):
    """Graba con VAD. Devuelve ruta WAV o None (sin voz)."""
    time.sleep(0.03)  # estabilización tras beeps/reproducción
    import numpy as np
    from collections import deque
    import sounddevice as sd
    import webrtcvad

    # Dispositivo de entrada configurable (cacheado)
    mic_device_raw = os.environ.get("MIC_DEVICE") or config.get_env("MIC_DEVICE")
    try:
        mic_device, native_sr = _cached_resolve_input_device(mic_device_raw)
        if native_sr:
            samplerate = native_sr
    except Exception:
        _input_device_cache["valid"] = False
        mic_device = _resolve_input_device(mic_device_raw)
        if mic_device is not None:
            try:
                dev_info = sd.query_devices(mic_device)
                nsr = int(dev_info.get("default_samplerate") or samplerate)
                if nsr in (8000, 16000, 32000, 48000):
                    samplerate = nsr
            except Exception:
                pass

    vad = webrtcvad.Vad(2)
    frame_size = int(samplerate * VAD_FRAME_MS / 1000)
    try:
        dev_info = sd.query_devices(mic_device) if mic_device is not None else sd.query_devices(kind="input")
        dev_name = dev_info.get("name", str(mic_device))
    except Exception:
        dev_name = str(mic_device)
    logger.info("record_audio: device=%s name=%s samplerate=%d", mic_device, dev_name, samplerate)
    t_start = time.monotonic()
    silence_threshold_frames = int(SILENCE_TIMEOUT_MS / VAD_FRAME_MS)
    initial_timeout_frames = int(INITIAL_TIMEOUT_S * 1000 / VAD_FRAME_MS)
    max_post_frames = int(max_seconds * 1000 / VAD_FRAME_MS)

    voiced_frames = []
    preroll = deque(maxlen=10)
    triggered = False
    silence_frames = 0
    no_voice_count = 0
    speech_frames = 0
    total_frames = 0
    post_frames = 0
    exit_reason = "max"

    try:
        stream = sd.InputStream(samplerate=samplerate, channels=1, dtype="int16", blocksize=frame_size, device=mic_device)
        stream.start()
    except Exception as e:
        logger.exception("No se pudo abrir el stream de entrada: %s", e)
        _input_device_cache["valid"] = False
        return None
    try:
        while True:
            data, _ = stream.read(frame_size)
            if data is None or data.shape[0] < frame_size:
                break
            total_frames += 1
            frame_bytes = data.astype("int16").tobytes()
            frame_rms = float(np.sqrt(np.mean(data.astype(np.float32) ** 2)))
            try:
                vad_speech = vad.is_speech(frame_bytes, samplerate)
            except Exception:
                vad_speech = False
            frame_min_rms = _env_float("FRAME_MIN_RMS", 150)
            is_speech = vad_speech and (frame_rms >= frame_min_rms)
            if is_speech:
                speech_frames += 1

            if not triggered:
                preroll.append(frame_bytes)
                if is_speech:
                    triggered = True
                    voiced_frames.extend(list(preroll))
                    no_voice_count = 0
                else:
                    no_voice_count += 1
                    if no_voice_count >= initial_timeout_frames:
                        exit_reason = "no_voice"
                        break
            else:
                post_frames += 1
                voiced_frames.append(frame_bytes)
                if is_speech:
                    silence_frames = 0
                else:
                    silence_frames += 1
                    if silence_frames >= silence_threshold_frames:
                        exit_reason = "silence_after_voice"
                        break
                if post_frames >= max_post_frames:
                    exit_reason = "max"
                    break
    finally:
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass

    if not triggered or not voiced_frames or speech_frames < MIN_SPEECH_FRAMES:
        logger.info("Grabación descartada: voz insuficiente (speech_frames=%d).", speech_frames)
        exit_reason = "no_voice"
        duration = time.monotonic() - t_start
        logger.info("record_audio metrics: total_frames=%d speech_frames=%d voiced_frames=%d exit=%s duration=%.2fs",
                    total_frames, speech_frames, len(voiced_frames), exit_reason, duration)
        return None
    # Energía mínima (RMS) para descartar ruido/eco residual
    try:
        audio_tmp = np.frombuffer(b"".join(voiced_frames), dtype=np.int16).astype(np.float32)
        rms = float((audio_tmp ** 2).mean() ** 0.5)
        min_rms = _env_float("MIN_AUDIO_RMS", 150)
        if rms < min_rms:
            logger.info("Grabación descartada: energía insuficiente (rms=%.1f < %.1f).", rms, min_rms)
            exit_reason = "low_energy"
            duration = time.monotonic() - t_start
            logger.info("record_audio metrics: total_frames=%d speech_frames=%d voiced_frames=%d rms=%.1f exit=%s duration=%.2fs",
                        total_frames, speech_frames, len(voiced_frames), rms, exit_reason, duration)
            return None
    except Exception:
        pass

    audio = np.frombuffer(b"".join(voiced_frames), dtype=np.int16)
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(audio.tobytes())
    duration = time.monotonic() - t_start
    logger.info("record_audio metrics: total_frames=%d speech_frames=%d voiced_frames=%d rms=%.1f exit=%s duration=%.2fs",
                total_frames, speech_frames, len(voiced_frames), rms if 'rms' in locals() else 0, exit_reason, duration)
    return path


def parse_yes_no(text: str):
    """Devuelve True/False/None a partir de texto, tokenizado (sin substrings)."""
    import re

    if not text:
        return None
    tokens = re.findall(r"\w+", text.lower())
    if not tokens:
        return None
    neg_tokens = {"no", "cancela", "cancelar", "nunca", "déjalo", "dejalo"}
    # "mejor no" / "mejor no sigas"
    if "mejor" in tokens and "no" in tokens:
        return False
    if any(t in neg_tokens for t in tokens):
        return False
    aff_tokens = {"sí", "si", "yes", "claro", "ok", "vale", "dale", "confirmo", "correcto"}
    if any(t in aff_tokens for t in tokens):
        return True
    return None


def is_hallucination(text: str) -> bool:
    if not text:
        return True
    t = text.strip()
    if len(t) < 2:
        return True
    low = t.lower()
    for phrase in (
        "gracias por ver",
        "suscríbete",
        "suscribete",
        "subtítulos por",
        "subtitulos por",
        "amara.org",
        "subtitulado por",
        "thanks for watching",
        "thank you for watching",
    ):
        if phrase in low:
            return True
    # Alucinación por repetición: "X. X. X." o misma frase repetida
    import re
    parts = [p.strip().lower() for p in re.split(r"[.!?\n,;]+", low) if p.strip()]
    if len(parts) >= 3:
        from collections import Counter
        counts = Counter(parts)
        most_common, freq = counts.most_common(1)[0]
        if freq >= 3 and len(most_common) >= 3:
            return True
    words = low.split()
    if len(words) >= 6:
        from collections import Counter
        wc = Counter(words)
        _, freq = wc.most_common(1)[0]
        if freq >= max(4, len(words) * 0.6):
            return True
    return False


_STT_CORRECTIONS = {
    "mochy": "Mochi",
    "mochie": "Mochi",
    "anghel": "Ángel",
    "angel": "Ángel",
    "wathsapp": "WhatsApp",
    "whatsap": "WhatsApp",
    "youtube": "YouTube",
    "aimp": "AIMP",
}


def _normalize_transcription(text: str) -> str:
    if not text:
        return text
    import re
    # Colapsar espacios
    t = re.sub(r"\s+", " ", text).strip()
    # Corregir términos comunes (palabra completa, case-insensitive)
    def _repl(m):
        key = m.group(0).lower()
        return _STT_CORRECTIONS.get(key, m.group(0))
    t = re.sub(r"\b[\wáéíóúñÁÉÍÓÚÑ]+\b", _repl, t)
    # Capitalizar primera letra
    if t:
        t = t[0].upper() + t[1:]
    return t


def transcribe_file(audio_path: str):
    """Transcribe un archivo WAV con fallback nube->local. Devuelve (ok, texto, err)."""
    import os
    import shutil
    import pathlib

    # Depuración de audio
    debug_enabled = (os.environ.get("DEBUG_SAVE_AUDIO") or config.get_env("DEBUG_SAVE_AUDIO") or "false").lower() in {"1", "true", "yes", "on"}
    if debug_enabled and audio_path:
        try:
            import datetime as _dt

            dbg_dir = pathlib.Path(config.LOGS_DIR) if hasattr(config, "LOGS_DIR") else pathlib.Path("logs")
            dbg_dir = dbg_dir / "debug_audio"
            dbg_dir.mkdir(parents=True, exist_ok=True)
            dbg_path = dbg_dir / f"capture_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
            shutil.copy(audio_path, dbg_path)
            logger.info("DEBUG_SAVE_AUDIO: guardado %s", dbg_path)
        except Exception:
            pass

    mode = (config.get_pref("stt_fallback_mode") or "auto").lower()
    last_err = None
    if mode != "local_only":
        backend = CloudSTT()
        text, err = backend.transcribe(audio_path)
        if not err and text:
            return True, text, None
        last_err = err
        logger.info("STT: nube no disponible (%s). Pasando a fallback local.", err)
    if mode != "cloud_only":
        backend = get_faster_whisper()
        text, err = backend.transcribe(audio_path)
        if not err and text:
            return True, text, None
        return False, None, err or last_err or "No pude entender el audio."
    return False, None, last_err or "No pude entender el audio."


def confirm_by_voice(prompt: str) -> bool:
    """Confirmación por voz. Habla (o imprime) el prompt sin [s/n], graba y decide."""
    global INITIAL_TIMEOUT_S
    import re

    clean = re.sub(r"\s*\[s/n\]\s*$", "", (prompt or "").strip(), flags=re.IGNORECASE)
    try:
        speak_text(clean)
    except Exception:
        print(clean)
    prev = INITIAL_TIMEOUT_S
    try:
        INITIAL_TIMEOUT_S = _env_float("CONFIRM_TIMEOUT", 6)
    except Exception:
        INITIAL_TIMEOUT_S = 6.0
    try:
        ok, text, err = record_and_transcribe()
    finally:
        INITIAL_TIMEOUT_S = prev
    if not ok or not text:
        return False
    res = parse_yes_no(text)
    return res is True


# ---------------------------------------------------------------------------
# Funciones públicas (interfaz estable para main.py)
# ---------------------------------------------------------------------------


def record_and_transcribe():
    """Graba con VAD y transcribe con fallback híbrido (nube -> local).

    Devuelve (ok, texto, error). Interfaz pública estable.
    """
    wav_path = None
    try:
        wav_path = record_audio()
    except Exception as e:
        logger.exception("Error grabando audio")
        beep_error()
        return False, None, f"No se pudo grabar audio: {e}"
    if wav_path is None:
        beep_error()
        return False, None, "No se detectó voz."

    try:
        return transcribe_file(wav_path)
    finally:
        if wav_path:
            try:
                os.remove(wav_path)
            except OSError:
                pass


def speak_text(text: str, voice: str = None) -> None:
    """Convierte texto a audio y lo reproduce (bloqueante).

    Interfaz pública estable. Prioridad edge-tts, fallback pyttsx3.
    """
    if not text:
        return
    _tts_state["speaking"] = True
    _tts_cancel["value"] = False
    try:
        # Intentar backend primario
        backend = get_tts_backend()
        ok, err = backend.speak(text)
        if ok:
            return
        logger.info("TTS primario falló (%s).", err)
        local_enabled = (os.environ.get("TTS_LOCAL_FALLBACK") or config.get_env("TTS_LOCAL_FALLBACK") or "false").lower() in {"1", "true", "yes", "on"}
        if not local_enabled:
            logger.info("Fallback local TTS deshabilitado (TTS_LOCAL_FALLBACK=false).")
            return
        logger.info("Probando fallback pyttsx3 (habilitado explícitamente).")
        fallback = Pyttsx3TTS()
        ok2, err2 = fallback.speak(text)
        if not ok2:
            logger.error("TTS fallback también falló: %s", err2)
    finally:
        _tts_state["speaking"] = False