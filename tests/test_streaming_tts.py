import os
import threading
import time
import unittest
from unittest.mock import patch, MagicMock

import numpy as np

import tts_stream


class FakeOutputStream:
    """OutputStream falso que invoca el callback hasta que state['finished'] sea True."""

    def __init__(self, samplerate=16000, channels=1, callback=None, blocksize=1024, **kw):
        self.samplerate = samplerate
        self.channels = channels
        self.callback = callback
        self.blocksize = blocksize
        self._thread = None
        self._stop = False

    def start(self):
        def run():
            # buffer de salida
            while not self._stop:
                # acceder al state a través del closure del callback? El callback captura state.
                # Llamamos al callback con un buffer; el callback decide cuándo terminar.
                try:
                    outdata = np.zeros((self.blocksize, self.channels), dtype=np.float32)
                    self.callback(outdata, self.blocksize, None, None)
                except Exception:
                    break
                # El callback setea state finished; detectamos por atributo compartido
                # Buscamos en los closures del callback
                # (state está en closure; no accesible aquí directamente)
                time.sleep(0.001)
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True

    def close(self):
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=1)


# Nota: FakeOutputStream no puede leer state["finished"] del closure del callback.
# Para los tests usamos un enfoque alternativo: el callback se ejecuta hasta que
# ponga state["finished"]=True; el hilo se detiene cuando el test lo indique.
# Los tests de este archivo usan patch de OutputStream con esta clase y controlan
# la terminación mediante el propio callback.


class StreamingTTSTests(unittest.TestCase):
    def _make_fake_stream_class(self):
        # Clase que invoca el callback hasta que state finished (detectado por excepción/flag)
        class FakeStream:
            instances = []

            def __init__(self, samplerate=16000, channels=1, callback=None, blocksize=1024, **kw):
                self.samplerate = samplerate
                self.channels = channels
                self.callback = callback
                self.blocksize = blocksize
                self._thread = None
                self._stop = False
                self.started = False
                FakeStream.instances.append(self)

            def start(self):
                self.started = True

                def run():
                    # Invocar el callback repetidamente; el callback setea state["finished"]
                    # pero no tenemos acceso directo. Usamos un contador de seguridad.
                    i = 0
                    while not self._stop and i < 100000:
                        i += 1
                        try:
                            outdata = np.zeros((self.blocksize, self.channels), dtype=np.float32)
                            self.callback(outdata, self.blocksize, None, None)
                        except Exception:
                            break
                        time.sleep(0)
                self._thread = threading.Thread(target=run, daemon=True)
                self._thread.start()

            def stop(self):
                self._stop = True

            def close(self):
                self._stop = True
                if self._thread is not None:
                    self._thread.join(timeout=2)

        return FakeStream

    def test_first_audio_before_full_response(self):
        dummy = (np.zeros(4, dtype=np.float32), 16000)
        FakeStream = self._make_fake_stream_class()

        with patch("tts_stream._synth", return_value=dummy), \
             patch("sounddevice.OutputStream", FakeStream):
            player = tts_stream.StreamingTTS("v", "+0%", lambda: False)
            player.start()
            player.feed("Primera frase. ")
            time.sleep(0.2)
            first_audio = player._first_audio_ts
            self.assertIsNotNone(first_audio, "primer audio no reproducido")
            self.assertIsNone(player._end_ts)
            player.feed("Segunda frase. ")
            player.close()
            player.wait()
            self.assertGreaterEqual(player.timings.get("first_audio_s"), 0)

    def test_phrases_in_order(self):
        calls = []

        def fake_synth(text, voice, rate):
            calls.append(text)
            return (np.zeros(2, dtype=np.float32), 16000)

        FakeStream = self._make_fake_stream_class()
        with patch("tts_stream._synth", side_effect=fake_synth), \
             patch("sounddevice.OutputStream", FakeStream):
            player = tts_stream.StreamingTTS("v", "+0%", lambda: False)
            player.start()
            player.feed("Primero. ")
            player.feed("Segundo. ")
            player.close()
            player.wait()
            self.assertEqual(calls, ["Primero.", "Segundo."])

    def test_cancel_stops(self):
        dummy = (np.zeros(2, dtype=np.float32), 16000)
        cancelled = {"v": False}

        def cancel():
            return cancelled["v"]

        FakeStream = self._make_fake_stream_class()
        with patch("tts_stream._synth", return_value=dummy), \
             patch("sounddevice.OutputStream", FakeStream):
            player = tts_stream.StreamingTTS("v", "+0%", cancel)
            player.start()
            player.feed("Hola. ")
            cancelled["v"] = True
            player.close()
            player.wait()
            self.assertTrue(player._cancelled["v"])

    def test_edge_tts_failure_visible(self):
        FakeStream = self._make_fake_stream_class()
        with patch.dict("os.environ", {"TTS_BACKEND": "edge-tts"}), \
             patch("tts_stream._synth_piper", return_value=None), \
             patch("tts_stream._synth_one", return_value=None), \
             patch("sounddevice.OutputStream", FakeStream):
            player = tts_stream.StreamingTTS("v", "+0%", lambda: False)
            player.start()
            player.feed("Hola. ")
            player.close()
            player.wait()
            self.assertIsNotNone(player.error)
            self.assertIn("edge-tts", player.error)

    def test_long_audio_over_30s_plays_complete(self):
        # Audio simulado largo: una frase con muchos samples (>30s a 16k)
        long_audio = np.zeros(40 * 16000, dtype=np.float32)
        dummy = (long_audio, 16000)
        FakeStream = self._make_fake_stream_class()
        with patch("tts_stream._synth", return_value=dummy), \
             patch("sounddevice.OutputStream", FakeStream):
            player = tts_stream.StreamingTTS("v", "+0%", lambda: False)
            player.start()
            player.feed("Frase larga. ")
            player.close()
            player.wait()
            self.assertIsNone(player.error)
            self.assertIsNotNone(player._end_ts)

    def test_play_waits_for_feed_after_long_delay(self):
        dummy = (np.zeros(2, dtype=np.float32), 16000)
        FakeStream = self._make_fake_stream_class()
        calls = {"n": 0}

        def fake_mono():
            calls["n"] += 1
            return 0.0 if calls["n"] < 5 else 100.0

        with patch("tts_stream._synth", return_value=dummy), \
             patch("sounddevice.OutputStream", FakeStream), \
             patch("tts_stream.time.monotonic", side_effect=fake_mono):
            player = tts_stream.StreamingTTS("v", "+0%", lambda: False)
            player.start()
            player.feed("Hola.")
            player.close()
            player.wait()
        self.assertIsNone(player.error)

    def test_wait_cancels_on_join_timeout(self):
        import tts_stream
        import logging

        class FakeThread:
            def __init__(self):
                self.joined = 0

            def join(self, timeout=None):
                self.joined += 1

            def is_alive(self):
                return True

        player = tts_stream.StreamingTTS.__new__(tts_stream.StreamingTTS)
        player._producer = FakeThread()
        player._player = FakeThread()
        player._cancelled = {"v": False}
        player._text_q = __import__("queue").Queue()
        player._audio_q = __import__("queue").Queue()
        player._fill_timings = lambda: None
        with patch("tts_stream.logger") as mock_logger, \
             patch("tts_stream.os.environ.get", return_value="0"):
            player.wait()
        self.assertTrue(player._cancelled["v"])
        self.assertTrue(mock_logger.warning.called)

    def test_watchdog_aborts_on_stall(self):
        dummy = (np.zeros(2048, dtype=np.float32), 16000)

        class StallingStream:
            def __init__(self, samplerate=16000, channels=1, callback=None, blocksize=1024, **kw):
                self.callback = callback
                self.blocksize = blocksize
                self.channels = channels

            def start(self):
                try:
                    outdata = np.zeros((self.blocksize, self.channels), dtype=np.float32)
                    self.callback(outdata, self.blocksize, None, None)
                except Exception:
                    pass

            def stop(self):
                pass

            def close(self):
                pass

        with patch("tts_stream._synth", return_value=dummy), \
             patch("sounddevice.OutputStream", StallingStream), \
             patch.dict("os.environ", {"TTS_STALL_S": "0.1"}):
            player = tts_stream.StreamingTTS("v", "+0%", lambda: False)
            player.start()
            player.feed("Hola. ")
            threading.Thread(target=lambda: (time.sleep(0.4), player.close()), daemon=True).start()
            player.wait()
            self.assertEqual(player.error, "audio sin progreso")


class PhraseCacheTests(unittest.TestCase):
    def setUp(self):
        tts_stream._phrase_cache.clear()
        os.environ["TTS_PHRASE_CACHE"] = "1"

    def test_normalize_key(self):
        self.assertEqual(tts_stream._normalize_cache_key("  Abriendo X.  "), "abriendo x")

    def test_cached_phrase_exact_key(self):
        import json, os
        apps_path = os.path.join(os.path.dirname(__file__), "..", "data", "apps.json")
        with open(apps_path, encoding="utf-8") as f:
            apps = json.load(f)
        for name in apps.keys():
            backend = tts_stream._tts_backend_name()
            voice = os.environ.get("TTS_VOICE") or "es-ES-AlvaroNeural"
            key = (backend, voice, tts_stream._normalize_cache_key("Abriendo %s." % name))
            tts_stream._phrase_cache[key] = (__import__("numpy").zeros(2, dtype=__import__("numpy").float32), 16000)
        for name in apps.keys():
            self.assertIsNotNone(tts_stream.get_cached("Abriendo %s." % name))

    def test_cached_does_not_call_synth(self):
        tts_stream._phrase_cache.clear()
        with patch.dict("os.environ", {"TTS_BACKEND": "edge-tts"}):
            tts_stream._phrase_cache[(tts_stream._tts_backend_name(), os.environ.get("TTS_VOICE") or "es-ES-AlvaroNeural", tts_stream._normalize_cache_key("Listo."))] = (__import__("numpy").zeros(2, dtype=__import__("numpy").float32), 16000)
            with patch("tts_stream._synth") as m:
                tts_stream.play_cached("Listo.")
                m.assert_not_called()

    def test_uncached_calls_synth(self):
        with patch.dict("os.environ", {"TTS_BACKEND": "edge-tts"}):
            with patch("tts_stream._synth", return_value=(__import__("numpy").zeros(2, dtype=__import__("numpy").float32), 16000)) as m:
                tts_stream.cache_phrase("NoCacheada.")
                m.assert_called_once()

    def test_synth_one_returns_audio(self):
        dummy_audio = __import__("numpy").zeros(4, dtype=__import__("numpy").float32)
        async def fake_stream():
            yield {"type": "audio", "data": b"\x00" * 100}
        class FakeComm:
            def __init__(self, *a, **k): pass
            def stream(self):
                return fake_stream()
        with patch("edge_tts.Communicate", FakeComm), \
             patch("av.open") as mock_av:
            mock_container = MagicMock()
            mock_stream = MagicMock()
            mock_stream.rate = 16000
            mock_container.streams.audio = [mock_stream]
            mock_frame = MagicMock()
            mock_frame.to_ndarray.return_value = dummy_audio.reshape(1, -1)
            mock_container.decode.return_value = [mock_frame]
            mock_av.return_value = mock_container
            res = tts_stream._synth_one("hola", "v", "+0%")
            self.assertIsNotNone(res)
            self.assertEqual(res[1], 16000)

    def test_synth_one_timeout(self):
        import asyncio
        async def slow_stream():
            await asyncio.sleep(10)
            yield {"type": "audio", "data": b"\x00"}
        class FakeComm:
            def __init__(self, *a, **k): pass
            def stream(self):
                return slow_stream()
        with patch("edge_tts.Communicate", FakeComm), \
             patch.dict("os.environ", {"TTS_TIMEOUT": "0.1"}):
            res = tts_stream._synth_one("hola", "v", "+0%")
            self.assertIsNone(res)

    def test_loop_recreated_if_dead(self):
        # force dead thread
        tts_stream._tts_loop_thread = None
        tts_stream._tts_loop = None
        loop = tts_stream._ensure_tts_loop()
        self.assertTrue(loop.is_running())
        self.assertTrue(tts_stream._tts_loop_thread.is_alive())


class ContinuousAgentTextTests(unittest.TestCase):
    def test_returns_response_without_voice(self):
        import continuous_agent
        import os

        os.environ["CONTINUOUS_TTS"] = "0"
        try:
            ca = continuous_agent.ContinuousAgent()
            ca.barge_in_enabled = False

            with patch("continuous_agent.agent.procesar", return_value="respuesta final"), \
                 patch("continuous_agent.voice.beep_stop"), \
                 patch("builtins.print"):
                resp, player = ca._stream_response("hola", barge=False)
            self.assertEqual(resp, "respuesta final")
            self.assertIsNone(player)
        finally:
            os.environ.pop("CONTINUOUS_TTS", None)

    def test_stream_response_closes_player_on_exception(self):
        import continuous_agent
        import os

        os.environ["CONTINUOUS_TTS"] = "1"
        try:
            ca = continuous_agent.ContinuousAgent()
            ca.barge_in_enabled = False
            with patch("continuous_agent.agent.procesar", side_effect=RuntimeError("boom")), \
                 patch("continuous_agent.voice.beep_stop"), \
                 patch("continuous_agent.tts_stream.StreamingTTS") as mock_stt, \
                 patch("continuous_agent.voice.speak_text"), \
                 patch("builtins.print"):
                player = mock_stt.return_value
                player.timings = {}
                try:
                    ca._stream_response("hola", barge=False)
                except Exception:
                    pass
            player.close.assert_called()
        finally:
            os.environ.pop("CONTINUOUS_TTS", None)

    def test_shortcut_phrase_played_once(self):
        import continuous_agent
        import os
        import numpy as np

        os.environ["CONTINUOUS_TTS"] = "1"
        try:
            ca = continuous_agent.ContinuousAgent()
            ca.barge_in_enabled = False
            dummy = (np.zeros(2, dtype=np.float32), 22050)
            with patch("continuous_agent.agent.procesar", return_value="Abriendo youtube."), \
                 patch("continuous_agent.voice.beep_stop"), \
                 patch("continuous_agent.tts_stream.StreamingTTS") as mock_stt, \
                 patch("continuous_agent.tts_stream.get_cached", return_value=dummy), \
                 patch("continuous_agent.tts_stream.play_cached") as mock_play, \
                 patch("continuous_agent.voice.speak_text"), \
                 patch("builtins.print"):
                player = mock_stt.return_value
                player.timings = {}
                resp, _ = ca._stream_response("abre youtube", barge=False)
            self.assertEqual(resp, "Abriendo youtube.")
            player.feed.assert_not_called()
            mock_play.assert_called_once()
        finally:
            os.environ.pop("CONTINUOUS_TTS", None)


class PiperBackendTests(unittest.TestCase):
    def test_synth_piper_returns_audio(self):
        dummy = (__import__("numpy").zeros(4, dtype=__import__("numpy").float32), 22050)
        with patch("tts_stream._synth_piper", return_value=dummy) as mp, \
             patch.dict("os.environ", {"TTS_BACKEND": "piper"}):
            res = tts_stream._synth("hola", "v", "+0%")
            self.assertEqual(res, dummy)
            mp.assert_called_once()

    def test_synth_piper_exception_uses_edge(self):
        with patch("tts_stream._synth_piper", side_effect=RuntimeError("boom")), \
             patch("tts_stream._synth_one", return_value=(__import__("numpy").zeros(2, dtype=__import__("numpy").float32), 16000)) as me, \
             patch.dict("os.environ", {"TTS_BACKEND": "piper"}), \
             patch("logging.Logger.warning") as lw:
            res = tts_stream._synth("hola", "v", "+0%")
            self.assertIsNotNone(res)
            me.assert_called_once()
            self.assertTrue(any("boom" in str(c) or "excepcion" in str(c).lower() or "excepción" in str(c).lower() for c in [str(x) for x in lw.call_args_list]))

    def test_synth_no_voice_uses_edge(self):
        with patch("tts_stream._get_piper_voice", return_value=None), \
             patch("tts_stream._synth_one", return_value=(__import__("numpy").zeros(2, dtype=__import__("numpy").float32), 16000)) as me, \
             patch.dict("os.environ", {"TTS_BACKEND": "piper"}):
            res = tts_stream._synth("hola", "v", "+0%")
            self.assertIsNotNone(res)
            me.assert_called_once()

    def test_cache_distinct_backends(self):
        tts_stream._phrase_cache.clear()
        key_piper = ("piper", "v", tts_stream._normalize_cache_key("hola."))
        key_edge = ("edge-tts", "v", tts_stream._normalize_cache_key("hola."))
        tts_stream._phrase_cache[key_piper] = (__import__("numpy").zeros(2, dtype=__import__("numpy").float32), 22050)
        tts_stream._phrase_cache[key_edge] = (__import__("numpy").zeros(2, dtype=__import__("numpy").float32), 24000)
        with patch.dict("os.environ", {"TTS_BACKEND": "piper"}):
            self.assertEqual(tts_stream.get_cached("hola.", voice="v")[1], 22050)
        with patch.dict("os.environ", {"TTS_BACKEND": "edge-tts"}):
            self.assertEqual(tts_stream.get_cached("hola.", voice="v")[1], 24000)

    def test_cache_uses_actual_backend_on_piper_fallback(self):
        tts_stream._phrase_cache.clear()
        dummy = (np.zeros(4, dtype=np.float32), 24000)
        with patch.dict("os.environ", {"TTS_BACKEND": "piper"}), \
             patch("tts_stream._synth_piper", return_value=None), \
             patch("tts_stream._synth_one", return_value=dummy):
            tts_stream.cache_phrase("Hola.")
        voice_name = os.environ.get("TTS_VOICE") or "es-ES-AlvaroNeural"
        normalized = tts_stream._normalize_cache_key("Hola.")
        self.assertIn(("edge-tts", voice_name, normalized), tts_stream._phrase_cache)
        self.assertNotIn(("piper", voice_name, normalized), tts_stream._phrase_cache)

    def test_cache_uses_piper_when_piper_succeeds(self):
        tts_stream._phrase_cache.clear()
        dummy = (np.zeros(4, dtype=np.float32), 22050)
        with patch.dict("os.environ", {"TTS_BACKEND": "piper"}), \
             patch("tts_stream._synth_piper", return_value=dummy), \
             patch("tts_stream._synth_one") as mock_edge:
            tts_stream.cache_phrase("Hola.")
        voice_name = os.environ.get("TTS_VOICE") or "es-ES-AlvaroNeural"
        normalized = tts_stream._normalize_cache_key("Hola.")
        self.assertIn(("piper", voice_name, normalized), tts_stream._phrase_cache)
        self.assertNotIn(("edge-tts", voice_name, normalized), tts_stream._phrase_cache)
        mock_edge.assert_not_called()

    def test_length_scale_invalid(self):
        for val in ("abc", "0.1", "9"):
            with patch.dict("os.environ", {"PIPER_LENGTH_SCALE": val}):
                self.assertEqual(tts_stream._piper_length_scale(), 0.9)
        with patch.dict("os.environ", {"PIPER_LENGTH_SCALE": "0.85"}):
            self.assertEqual(tts_stream._piper_length_scale(), 0.85)


if __name__ == "__main__":
    unittest.main()