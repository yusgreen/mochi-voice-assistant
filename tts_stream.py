"""Cola por frases para TTS: sintetiza y reproduce sin esperar todo el audio."""
import asyncio
import logging
import os
import queue
import re
import tempfile
import threading
import time

import numpy as np

import config

logger = logging.getLogger(__name__)



_phrase_cache = {}
_phrase_cache_lock = threading.Lock()
# Backend que realmente sintetizó la última llamada a _synth en este hilo.
# Piper puede fallar y caer a Edge; así la caché guarda la clave correcta.
_synth_backend_used = threading.local()
# Durante la precarga las síntesis se registran en DEBUG para no llenar la consola.
_synth_quiet = threading.local()


def _log_synth(msg, *args):
    if getattr(_synth_quiet, "enabled", False):
        logger.debug(msg, *args)
    else:
        logger.info(msg, *args)


def _normalize_cache_key(text):
    key = (text or "").strip().lower()
    if key.endswith("."):
        key = key[:-1].strip()
    return key


def _resample_audio(audio, sr_in, sr_out):
    """Adapta un bloque al samplerate del stream de salida (Piper 22050 / Edge 24000)."""
    if audio is None or not sr_in or not sr_out or int(sr_in) == int(sr_out):
        return audio
    n_in = audio.shape[0] if hasattr(audio, "shape") else len(audio)
    if n_in <= 1:
        return audio
    n_out = int(round(n_in * float(sr_out) / float(sr_in)))
    if n_out <= 1:
        return audio
    idx = np.linspace(0.0, n_in - 1.0, n_out)
    base = np.arange(n_in, dtype=np.float64)
    if getattr(audio, "ndim", 1) == 1:
        return np.interp(idx, base, audio).astype(np.float32)
    cols = [np.interp(idx, base, audio[:, c]) for c in range(audio.shape[1])]
    return np.stack(cols, axis=1).astype(np.float32)


def _phrase_cache_enabled():
    return (os.environ.get("TTS_PHRASE_CACHE") or config.get_env("TTS_PHRASE_CACHE") or "1").lower() in {"1", "true", "yes", "on"}


def get_cached(text, voice=None, rate=None):
    if not _phrase_cache_enabled():
        return None
    backend = _tts_backend_name()
    v = voice or (os.environ.get("TTS_VOICE") or "es-ES-AlvaroNeural")
    key = (backend, v, _normalize_cache_key(text))
    with _phrase_cache_lock:
        return _phrase_cache.get(key)


def cache_phrase(text, voice=None, rate=None):
    if not _phrase_cache_enabled():
        return
    text = (text or "").strip()
    if not text:
        return
    backend = _tts_backend_name()
    v = voice or (os.environ.get("TTS_VOICE") or "es-ES-AlvaroNeural")
    r = rate or (os.environ.get("TTS_RATE") or config.get_env("TTS_RATE") or "+0%")
    key = (backend, v, _normalize_cache_key(text))
    with _phrase_cache_lock:
        if key in _phrase_cache:
            return
    res = _synth(text, v, r)
    if res is not None:
        actual_backend = getattr(_synth_backend_used, "name", backend)
        final_key = (actual_backend, v, _normalize_cache_key(text))
        with _phrase_cache_lock:
            _phrase_cache.setdefault(final_key, res)


def preload_phrases(phrases, voice=None, rate=None):
    if not _phrase_cache_enabled():
        return
    _synth_quiet.enabled = True
    try:
        for ph in (phrases or []):
            try:
                cache_phrase(ph, voice=voice, rate=rate)
            except Exception:
                pass
    finally:
        _synth_quiet.enabled = False


def play_cached(text, voice=None, rate=None):
    cached = get_cached(text, voice=voice, rate=rate)
    if cached is None:
        return False
    audio, sr = cached
    try:
        import sounddevice as sd

        sd.play(audio, sr)
        import time
        duration = (audio.shape[0] if hasattr(audio, "shape") else len(audio)) / float(sr)
        deadline = time.time() + duration + 0.5
        while time.time() < deadline:
            try:
                if not sd.get_stream().active:
                    break
            except Exception:
                break
            time.sleep(0.05)
        sd.stop()
    except Exception as e:
        logger.warning("play_cached fallo: %s", e)
        return False
    return True

def split_sentences(text: str):
    text = (text or "").strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    result = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # Dividir frases largas por comas para reducir latencia inicial
        if len(p) > 60:
            sub = re.split(r"(?<=[,;:])\s+", p)
            for s2 in sub:
                s2 = s2.strip()
                if s2:
                    result.append(s2)
        else:
            result.append(p)
    return result


_tts_loop = None
_tts_loop_thread = None
_tts_loop_lock = threading.Lock()


def _ensure_tts_loop():
    global _tts_loop, _tts_loop_thread
    with _tts_loop_lock:
        if _tts_loop is not None and _tts_loop_thread is not None and _tts_loop_thread.is_alive():
            try:
                if _tts_loop.is_running():
                    return _tts_loop
            except Exception:
                pass
        loop = asyncio.new_event_loop()

        def _run():
            asyncio.set_event_loop(loop)
            loop.run_forever()

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        _tts_loop = loop
        _tts_loop_thread = t
        return loop


_piper_voice = None
_piper_lock = threading.Lock()
_piper_last_try = 0.0
_PIPER_RETRY_AFTER_S = 30.0


def _piper_voice_dir():
    vdir = os.environ.get("PIPER_VOICE_DIR") or config.get_env("PIPER_VOICE_DIR") or os.path.join(str(config.ROOT), "data", "piper")
    if not os.path.isabs(vdir):
        vdir = os.path.join(str(config.ROOT), vdir)
    return vdir


def _piper_voice_name():
    return os.environ.get("PIPER_VOICE") or config.get_env("PIPER_VOICE") or "es_MX-ald-medium"


def _piper_length_scale():
    raw = os.environ.get("PIPER_LENGTH_SCALE") or config.get_env("PIPER_LENGTH_SCALE") or "0.9"
    try:
        v = float(raw)
    except (TypeError, ValueError):
        v = 0.9
    if v < 0.5 or v > 1.5:
        v = 0.9
    return v


def _get_piper_voice():
    global _piper_voice, _piper_last_try
    with _piper_lock:
        if _piper_voice is not None:
            return _piper_voice
        now = time.monotonic()
        if now - _piper_last_try < _PIPER_RETRY_AFTER_S:
            return None
        _piper_last_try = now
        name = _piper_voice_name()
        vdir = _piper_voice_dir()
        model_path = os.path.join(vdir, name + ".onnx")
        if not os.path.exists(model_path):
            return None
        try:
            from piper import PiperVoice

            _piper_voice = PiperVoice.load(model_path)
            return _piper_voice
        except Exception as e:
            logger.warning("No se pudo cargar Piper: %s", e)
            return None


def _synth_piper(text):
    voice = _get_piper_voice()
    if voice is None:
        return None
    try:
        import numpy as np
        from piper.config import SynthesisConfig

        sc = SynthesisConfig(length_scale=_piper_length_scale())
        audio = np.array([], dtype=np.float32)
        sr = None
        for chunk in voice.synthesize(text, syn_config=sc):
            if audio.size == 0:
                audio = chunk.audio_float_array.copy()
            else:
                audio = np.concatenate([audio, chunk.audio_float_array])
            sr = chunk.sample_rate
        if audio.size == 0 or sr is None:
            return None
        if audio.ndim > 1:
            audio = audio.reshape(-1)
        return audio.astype("float32"), int(sr)
    except Exception as e:
        logger.warning("Piper fallo: %s", e)
        return None


def _synth_one(text, voice, rate):
    import av
    import io
    import edge_tts

    t0 = time.monotonic()
    timeout = 8.0
    try:
        timeout = float(os.environ.get("TTS_TIMEOUT") or config.get_env("TTS_TIMEOUT") or 8)
    except (TypeError, ValueError):
        timeout = 8.0

    loop = _ensure_tts_loop()

    async def _run():
        comm = edge_tts.Communicate(text, voice, rate=rate)
        audio = bytearray()
        async for chunk in comm.stream():
            if isinstance(chunk, dict) and chunk.get("type") == "audio":
                data = chunk.get("data")
                if data:
                    audio += data
        if not audio:
            return None
        buf = io.BytesIO(bytes(audio))
        container = av.open(buf)
        stream = container.streams.audio[0]
        sr = stream.rate
        chunks = []
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray()
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            chunks.append(arr)
        container.close()
        if not chunks:
            return None
        audio_arr = np.concatenate(chunks, axis=1).T
        if audio_arr.ndim == 2 and audio_arr.shape[1] == 1:
            audio_arr = audio_arr.reshape(-1)
        return audio_arr, sr

    res = None
    fut = None
    try:
        fut = asyncio.run_coroutine_threadsafe(_run(), loop)
        res = fut.result(timeout=timeout)
    except Exception as e:
        logger.warning("synth_one fallo: %s", e)
        res = None
        if fut is not None:
            try:
                fut.cancel()
            except Exception:
                pass
    elapsed = time.monotonic() - t0
    return res


_tts_backend_name_cache = {"key": None, "value": None}


def _tts_backend_name():
    env = (os.environ.get("TTS_BACKEND") or config.get_env("TTS_BACKEND") or "").strip().lower()
    vdir = _piper_voice_dir()
    name = _piper_voice_name()
    model_path = os.path.join(vdir, name + ".onnx")
    try:
        mtime = os.path.getmtime(model_path)
    except OSError:
        mtime = None
    key = (env, vdir, name, mtime)
    if _tts_backend_name_cache["key"] == key:
        return _tts_backend_name_cache["value"]
    if env in ("piper", "edge-tts"):
        value = env
    elif os.path.exists(model_path):
        value = "piper"
    else:
        value = "edge-tts"
    _tts_backend_name_cache["key"] = key
    _tts_backend_name_cache["value"] = value
    return value


def _synth(text, voice, rate):
    backend = _tts_backend_name()
    # Por defecto asumimos el backend pedido; si Piper cae a Edge, lo cambiamos.
    _synth_backend_used.name = backend
    if backend == "piper":
        t0 = time.monotonic()
        try:
            res = _synth_piper(text)
        except Exception as e:
            logger.warning("Piper lanzo excepcion: %s; usando Edge", e)
            res = None
        if res is not None:
            _log_synth("TTS synth [piper]: %.2fs para %r", time.monotonic() - t0, (text or "")[:40])
            return res
        logger.warning("Piper no disponible/devolvio None; usando Edge")
        _synth_backend_used.name = "edge-tts"
        t1 = time.monotonic()
        r = _synth_one(text, voice, rate)
        if r is not None:
            _log_synth("TTS synth [edge-tts]: %.2fs para %r (fallback)", time.monotonic() - t1, (text or "")[:40])
        return r
    t0 = time.monotonic()
    r = _synth_one(text, voice, rate)
    if r is not None:
        _log_synth("TTS synth [edge-tts]: %.2fs para %r", time.monotonic() - t0, (text or "")[:40])
    return r

def play_sentences(sentences, voice, rate, cancel_check):
    """Reproduce una lista de frases en orden con un unico stream de salida.

    Devuelve (ok, error). cancel_check() debe devolver True para cancelar.
    """
    import sounddevice as sd

    sentences = [s for s in sentences if s.strip()]
    if not sentences:
        return True, None

    q = queue.Queue()
    cancelled = {"v": False}

    def is_cancelled():
        return bool(cancel_check()) or cancelled["v"]

    def producer():
        for s in sentences:
            if is_cancelled():
                break
            res = _synth(s, voice, rate)
            if res is None:
                # Reintento una vez
                res = _synth(s, voice, rate)
            if res is not None:
                q.put(res)
            else:
                logger.warning("Frase omitida por fallo de síntesis: %s", s)
        q.put(None)

    prod = threading.Thread(target=producer, daemon=True)
    prod.start()

    # Esperar primer audio (o cancel/sentinel)
    t_play_start = time.time()
    first = None
    got_audio = False
    while first is None:
        if is_cancelled():
            cancelled["v"] = True
            prod.join(timeout=2)
            return False, "cancelado"
        try:
            item = q.get(timeout=0.1)
        except queue.Empty:
            continue
        if item is None:
            prod.join(timeout=2)
            if not got_audio:
                return False, "%s falló" % _tts_backend_name()
            return True, None
        first = item
        got_audio = True
        break
    logger.info("TTS: primer audio listo tras %.2fs", time.time() - t_play_start)

    audio, sr = first
    channels = 1 if (isinstance(audio, np.ndarray) and audio.ndim == 1) else (audio.shape[1] if audio.ndim == 2 else 1)

    stall_s = 8.0
    try:
        stall_s = float(os.environ.get("TTS_STALL_S") or config.get_env("TTS_STALL_S") or 8)
    except (TypeError, ValueError):
        stall_s = 8.0
    state = {"buf": audio, "pos": 0, "finished": False, "last_progress": time.monotonic()}
    lock = threading.Lock()

    def callback(outdata, frames, time_info, status):
        filled = 0
        while filled < frames and not state["finished"]:
            with lock:
                buf = state["buf"]
                pos = state["pos"]
            if buf is None:
                try:
                    item = q.get_nowait()
                except queue.Empty:
                    outdata[filled:] = 0
                    return
                if item is None:
                    state["finished"] = True
                    outdata[filled:] = 0
                    state["last_progress"] = time.monotonic()
                    return
                a, item_sr = item
                a = _resample_audio(a, item_sr, sr)
                with lock:
                    state["buf"] = a
                    state["pos"] = 0
                buf = a
                pos = 0
            rem = (buf.shape[0] if buf.ndim == 1 else buf.shape[0]) - pos
            n = min(frames - filled, rem)
            if n <= 0:
                break
            if buf.ndim == 1:
                outdata[filled:filled + n, 0] = buf[pos:pos + n]
                if outdata.shape[1] > 1:
                    outdata[filled:filled + n, 1:] = 0
            else:
                outdata[filled:filled + n] = buf[pos:pos + n]
            with lock:
                state["pos"] += n
                if state["pos"] >= (state["buf"].shape[0]):
                    state["buf"] = None
            state["last_progress"] = time.monotonic()
            filled += n

    try:
        stream = sd.OutputStream(samplerate=sr, channels=channels, callback=callback, blocksize=1024)
    except Exception as e:
        prod.join(timeout=2)
        return False, str(e)
    stream.start()
    while not state["finished"]:
        if is_cancelled():
            cancelled["v"] = True
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
            prod.join(timeout=2)
            return False, "cancelado"
        if time.monotonic() - state["last_progress"] > stall_s:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
            prod.join(timeout=2)
            return False, "audio sin progreso"
        time.sleep(0.05)
    try:
        stream.stop()
        stream.close()
    except Exception:
        pass
    prod.join(timeout=5)
    return True, None


class StreamingTTS:
    """Reproduce texto que llega por partes (streaming) sin esperar al final."""

    def __init__(self, voice, rate, cancel_check):
        self.voice = voice
        self.rate = rate
        self.cancel_check = cancel_check
        self._text_q = queue.Queue()
        self._audio_q = queue.Queue()
        self._cancelled = {"v": False}
        self.error = None
        self._produced_any = False
        self._any_failed = False
        self.started_ts = time.monotonic()
        self._first_token_ts = None
        self._first_phrase_ts = None
        self._tts_start_ts = None
        self._first_audio_ts = None
        self._end_ts = None
        self._producer = threading.Thread(target=self._produce, daemon=True)
        self._player = threading.Thread(target=self._play, daemon=True)
        self._started = False
        self._fed = False
        self.timings = {}

    def start(self):
        if not self._started:
            self._started = True
            self._producer.start()
            self._player.start()

    def feed(self, chunk):
        if not chunk:
            return
        if not self._fed:
            self._fed = True
            self._first_token_ts = time.monotonic()
        self._text_q.put(chunk)

    def close(self):
        self._text_q.put(None)

    def _is_cancelled(self):
        try:
            if bool(self.cancel_check()):
                self._cancelled["v"] = True
        except Exception:
            pass
        return bool(self._cancelled["v"])

    def _extract_phrases(self, buf):
        matches = list(re.finditer(r"[.!?](?:\s+|$)", buf))
        if not matches:
            comma_matches = list(re.finditer(r"[,;:](?:\s+|$)", buf))
            if comma_matches and len(buf) > 40:
                last_end = comma_matches[-1].end()
                complete_text = buf[:last_end]
                remainder = buf[last_end:]
                phrases = [p.strip() for p in re.split(r"(?<=[,;:])\s+", complete_text) if p.strip()]
                expanded = []
                for p in phrases:
                    if len(p) > 60:
                        for s in re.split(r"(?<=[,;:])\s+", p):
                            if s.strip():
                                expanded.append(s.strip())
                    else:
                        expanded.append(p)
                return expanded, remainder
            # Primer chunk a >=25 caracteres aunque no haya puntuación
            if len(buf) >= 25:
                cut = buf[:40]
                idx = cut.rfind(" ")
                if idx >= 20:
                    return [buf[:idx].strip()], buf[idx + 1:]
            return [], buf
        last_end = matches[-1].end()
        complete_text = buf[:last_end]
        remainder = buf[last_end:]
        phrases = [p.strip() for p in re.split(r"(?<=[.!?])\s+", complete_text) if p.strip()]
        expanded = []
        for p in phrases:
            if len(p) > 60:
                for s in re.split(r"(?<=[,;:])\s+", p):
                    if s.strip():
                        expanded.append(s.strip())
            else:
                expanded.append(p)
        return expanded, remainder

    def _produce(self):
        from concurrent.futures import ThreadPoolExecutor

        buf = ""
        first_phrase_done = False
        executor = ThreadPoolExecutor(max_workers=2)
        pending = []

        def _synth_with_retry(p):
            audio = _synth(p, self.voice, self.rate)
            if audio is None:
                audio = _synth(p, self.voice, self.rate)
            return p, audio

        def _drain_completed():
            while pending and pending[0].done():
                f = pending.pop(0)
                try:
                    pp, audio = f.result()
                except Exception as e:
                    logger.warning("Error sintetizando frase: %s", e)
                    audio = None
                    pp = None
                if audio is None:
                    if pp is not None:
                        logger.warning("Frase omitida por fallo de sintesis: %s", pp)
                    self._any_failed = True
                    return
                self._produced_any = True
                self._audio_q.put(audio)

        def _submit(p):
            if not first_phrase_done:
                pass
            pending.append(executor.submit(_synth_with_retry, p))

        try:
            while True:
                if self._is_cancelled():
                    self._cancelled["v"] = True
                    break
                # drain any completed futures while waiting
                _drain_completed()
                # backpressure: if 2 in flight, wait for first
                if len(pending) >= 2:
                    try:
                        f = pending[0]
                        f.result()
                    except Exception:
                        pass
                    _drain_completed()
                    continue
                try:
                    item = self._text_q.get(timeout=0.05)
                except Exception:
                    continue
                if item is None:
                    if buf.strip():
                        for p in split_sentences(buf):
                            if self._is_cancelled():
                                break
                            if not first_phrase_done:
                                self._first_phrase_ts = time.monotonic()
                                first_phrase_done = True
                            if self._tts_start_ts is None:
                                self._tts_start_ts = time.monotonic()
                            _submit(p)
                            _drain_completed()
                            if len(pending) >= 2:
                                try:
                                    pending[0].result()
                                except Exception:
                                    pass
                                _drain_completed()
                    # drain remaining
                    while pending and not self._is_cancelled():
                        try:
                            f = pending[0]
                            f.result()
                        except Exception:
                            pass
                        _drain_completed()
                    break
                # Cada item es una frase ya extraida: sin este espacio se pegan
                # palabras en la frontera ("vez" + "que" -> "vezque").
                if buf and item and not buf[-1].isspace() and not item[0].isspace():
                    buf += " "
                buf += item
                phrases, buf = self._extract_phrases(buf)
                for p in phrases:
                    if self._is_cancelled():
                        self._cancelled["v"] = True
                        break
                    if not first_phrase_done:
                        self._first_phrase_ts = time.monotonic()
                        first_phrase_done = True
                    if self._tts_start_ts is None:
                        self._tts_start_ts = time.monotonic()
                    _submit(p)
                    _drain_completed()
                    if len(pending) >= 2:
                        try:
                            pending[0].result()
                        except Exception:
                            pass
                        _drain_completed()
                if self._cancelled["v"]:
                    break
        except Exception as e:
            self.error = "%s fallo: %s" % (_tts_backend_name(), e)
            self._cancelled["v"] = True
        finally:
            try:
                executor.shutdown(wait=False)
            except Exception:
                pass
            if not self._cancelled["v"] and not self._produced_any:
                self.error = "%s fallo al sintetizar" % _tts_backend_name()
            self._audio_q.put(None)


    def _play(self):
        first = None
        # El plazo no corre mientras el LLM piensa: se cuenta desde el primer feed
        # (o se elimina). Aquí no hay deadline fijo; se espera al productor/cola.
        while first is None and (self._producer.is_alive() or not self._audio_q.empty()):
            if self._is_cancelled():
                self._cancelled["v"] = True
                try:
                    self._audio_q.put(None)
                except Exception:
                    pass
                return
            try:
                item = self._audio_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                return
            first = item
            break
        if self._cancelled["v"] or first is None:
            return
        self._first_audio_ts = time.monotonic()
        audio, sr = first
        channels = 1 if (isinstance(audio, np.ndarray) and audio.ndim == 1) else (audio.shape[1] if (isinstance(audio, np.ndarray) and audio.ndim == 2) else 1)

        state = {"buf": audio, "pos": 0, "finished": False, "last_progress": time.monotonic()}
        lock = threading.Lock()

        def callback(outdata, frames, time_info, status):
            filled = 0
            while filled < frames and not state["finished"]:
                with lock:
                    buf = state["buf"]
                    pos = state["pos"]
                if buf is None:
                    try:
                        item = self._audio_q.get_nowait()
                    except queue.Empty:
                        outdata[filled:] = 0
                        return
                    if item is None:
                        state["finished"] = True
                        outdata[filled:] = 0
                        state["last_progress"] = time.monotonic()
                        return
                    a, item_sr = item
                    a = _resample_audio(a, item_sr, sr)
                    with lock:
                        state["buf"] = a
                        state["pos"] = 0
                    buf = a
                    pos = 0
                rem = (buf.shape[0] if getattr(buf, "ndim", 1) >= 1 else 1) - pos
                n = min(frames - filled, rem)
                if n <= 0:
                    break
                if buf.ndim == 1:
                    outdata[filled:filled + n, 0] = buf[pos:pos + n]
                    if outdata.shape[1] > 1:
                        outdata[filled:filled + n, 1:] = 0
                else:
                    outdata[filled:filled + n] = buf[pos:pos + n]
                with lock:
                    state["pos"] += n
                    if state["pos"] >= state["buf"].shape[0]:
                        state["buf"] = None
                state["last_progress"] = time.monotonic()
                filled += n

        try:
            import sounddevice as sd

            stream = sd.OutputStream(samplerate=sr, channels=channels, callback=callback, blocksize=1024)
        except Exception as e:
            self.error = "%s fallo: %s" % (_tts_backend_name(), e)
            self._cancelled["v"] = True
            return
        _pb_ms = 250.0
        try:
            _pb_ms = float(os.environ.get("TTS_PREBUFFER_MS") or config.get_env("TTS_PREBUFFER_MS") or 250)
        except (TypeError, ValueError):
            _pb_ms = 250.0
        _pb_deadline = time.monotonic() + (_pb_ms / 1000.0)
        while time.monotonic() < _pb_deadline and self._audio_q.empty() and self._producer.is_alive():
            time.sleep(0.02)
        stall_s = 8.0
        try:
            stall_s = float(os.environ.get("TTS_STALL_S") or config.get_env("TTS_STALL_S") or 8)
        except (TypeError, ValueError):
            stall_s = 8.0
        stream.start()
        while not state["finished"]:
            if self._is_cancelled():
                self._cancelled["v"] = True
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
                return
            if time.monotonic() - state["last_progress"] > stall_s:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
                self.error = "audio sin progreso"
                return
            time.sleep(0.02)
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass
        self._end_ts = time.monotonic()

    def wait(self):
        self._producer.join(timeout=120)
        self._player.join(timeout=120)
        if self._producer.is_alive() or self._player.is_alive():
            self._cancelled["v"] = True
            try:
                self._text_q.put_nowait(None)
            except Exception:
                pass
            try:
                self._audio_q.put_nowait(None)
            except Exception:
                pass
            self._producer.join(timeout=5)
            self._player.join(timeout=5)
            logger.warning("StreamingTTS wait: hilos forzados a detenerse por timeout")
        self._fill_timings()
        if (os.environ.get("TTS_TIMINGS") or config.get_env("TTS_TIMINGS") or "0").lower() in {"1", "true", "yes", "on"}:
            self._print_timings()

    def _fill_timings(self):
        base = self.started_ts
        self.timings = {
            "first_token_nemotron_s": (self._first_token_ts - base) if self._first_token_ts else None,
            "first_phrase_s": (self._first_phrase_ts - base) if self._first_phrase_ts else None,
            "tts_start_s": (self._tts_start_ts - base) if self._tts_start_ts else None,
            "first_audio_s": (self._first_audio_ts - base) if self._first_audio_ts else None,
            "end_s": (self._end_ts - base) if self._end_ts else None,
        }

    def _print_timings(self):
        def fmt(v):
            return "n/a" if v is None else "%.3f" % v
        print(
            "[Tiempos] primer token Nemotron=%ss, primera frase=%ss, inicio sintesis TTS=%ss, primer audio=%ss, fin=%ss"
            % (
                fmt(self.timings.get("first_token_nemotron_s")),
                fmt(self.timings.get("first_phrase_s")),
                fmt(self.timings.get("tts_start_s")),
                fmt(self.timings.get("first_audio_s")),
                fmt(self.timings.get("end_s")),
            ),
            flush=True,
        )
