"""Modo dormido: la cola sigue avanzando y la sesion Live se recupera tras 1008.

1. El watcher de PLAY_QUEUE vive en music.py: no depende de la sesion Live.
2. Un cierre 1008 por inactividad se considera recuperable: al despertar se
   reabre la sesion (live_spike) o el keep-alive evita el cierre (live_session).
"""
import asyncio
import collections
import io
import os
import queue
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import numpy as np

import music
import prompts
import voice

try:
    import live_spike

    _HAS_SPIKE = True
except Exception:  # pragma: no cover - depende del entorno
    live_spike = None
    _HAS_SPIKE = False

try:
    import live_session

    _HAS_SESSION = True
except Exception:  # pragma: no cover
    live_session = None
    _HAS_SESSION = False

try:
    import continuous_agent as ca
    _HAS_CA = True
except Exception:
    ca = None
    _HAS_CA = False


class InactivityErrorTest(unittest.TestCase):
    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    def test_detecta_1008_por_texto(self):
        exc = RuntimeError(
            "APIError: 1008 None. Session closed due to client inactivity"
        )
        self.assertTrue(live_spike._is_inactivity_error(exc))

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    def test_detecta_1008_por_codigo(self):
        exc = RuntimeError("closed")
        exc.code = 1008
        self.assertTrue(live_spike._is_inactivity_error(exc))

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    def test_no_confunde_otros_errores(self):
        self.assertFalse(live_spike._is_inactivity_error(RuntimeError("1007 unsupported")))

    @unittest.skipUnless(_HAS_SESSION, "live_session no importable")
    def test_mute_corta_envio_y_keepalive_existe(self):
        session = live_session.LiveSession(api_key="test-key")
        calls = []

        class _FakeLoop:
            def call_soon_threadsafe(self, fn, *args):
                calls.append((fn, args))

        session._loop = _FakeLoop()
        session._stop = threading.Event()
        session._closed.clear()

        session.set_mic_muted(True)
        self.assertTrue(session.mic_muted)
        self.assertFalse(session.send_audio(b"\x00\x00"))
        self.assertEqual(calls, [])

        session.set_mic_muted(False)
        self.assertTrue(session.send_audio(b"\x00\x00"))
        self.assertEqual(len(calls), 1)
        self.assertTrue(hasattr(session, "_keepalive_loop"))


class QueueWhileDormantTest(unittest.TestCase):
    """El avance de la cola no depende del estado dormido del agente."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "Here Comes The Winner.flac").write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        self._old_poll = os.environ.get("MUSIC_QUEUE_POLL_S")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"
        self._index_patch = patch.object(
            music, "_index_path", return_value=self.root / "index.json"
        )
        self._index_patch.start()
        music.build_index(force=True)
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None
        music._QUEUE_WATCHER["thread"] = None

    def tearDown(self):
        os.environ["MUSIC_QUEUE"] = "0"
        self._index_patch.stop()
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None
        for key, old in (
            ("MUSIC_DIR", self._old_dir),
            ("MUSIC_QUEUE", self._old_queue),
            ("MUSIC_QUEUE_POLL_S", self._old_poll),
        ):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    def test_watcher_avanza_mientras_el_agente_duerme(self):
        import continuous_agent as ca

        agent = ca.ContinuousAgent(mode="live")
        agent._live_session = None
        agent._set_live_dormant(True)
        self.assertTrue(agent.sleeping)

        played = []
        os.environ["MUSIC_QUEUE"] = "1"
        os.environ["MUSIC_QUEUE_POLL_S"] = "0.1"
        try:
            with patch.object(music, "_track_finished", return_value=True), \
                    patch.object(music, "_play_file",
                                 side_effect=lambda p: played.append(p) or True), \
                    patch.object(music, "record_play", lambda p: None):
                with music._QUEUE_LOCK:
                    music.PLAY_QUEUE.append({
                        "path": str(self.root / "Here Comes The Winner.flac"),
                        "title": "Here Comes The Winner",
                        "ext": "flac",
                    })
                music._QUEUE_WATCHER["thread"] = None
                music._start_queue_watcher()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and music.get_queue()["data"]["count"] > 0:
                    time.sleep(0.02)
                time.sleep(0.15)
        finally:
            agent._set_live_dormant(False)
            os.environ["MUSIC_QUEUE"] = "0"

        self.assertFalse(agent.sleeping)
        self.assertEqual(len(played), 1)
        self.assertTrue(played[0].endswith("Here Comes The Winner.flac"))
        self.assertEqual(music.get_queue()["data"]["count"], 0)


class KeepaliveDormantTest(unittest.IsolatedAsyncioTestCase):
    """El keep-alive mantiene viva la sesion sin reenviar voz del micro."""

    @unittest.skipUnless(_HAS_SESSION, "live_session no importable")
    async def test_keepalive_envia_silencio_solo_si_esta_muteado(self):
        try:
            session = live_session.LiveSession(api_key="test-key")
        except Exception as exc:  # pragma: no cover - sin google-genai
            self.skipTest(f"LiveSession no disponible: {exc}")

        class _FakeLive:
            def __init__(self):
                self.sent = []

            async def send_realtime_input(self, audio=None, **kwargs):
                self.sent.append(getattr(audio, "data", None))

        fake = _FakeLive()
        session._session = fake
        session._stop = asyncio.Event()
        session._mic_muted.set()

        with patch.object(live_session, "KEEPALIVE_INTERVAL_S", 0.01):
            task = asyncio.create_task(session._keepalive_loop())
            await asyncio.sleep(0.05)
            session._stop.set()
            await asyncio.wait_for(task, timeout=1.0)
        self.assertGreater(len(fake.sent), 0)
        self.assertTrue(all(data == live_session.KEEPALIVE_SILENCE for data in fake.sent))

        # Despierto: no debe enviar silencios extra.
        fake.sent.clear()
        session._mic_muted.clear()
        session._stop = asyncio.Event()
        with patch.object(live_session, "KEEPALIVE_INTERVAL_S", 0.01):
            task = asyncio.create_task(session._keepalive_loop())
            await asyncio.sleep(0.05)
            session._stop.set()
            await asyncio.wait_for(task, timeout=1.0)
        self.assertEqual(fake.sent, [])


class WakeRecoveryTest(unittest.TestCase):
    """Pruebas de recuperacion tras cierre de sesion en modo dormido."""

    @unittest.skipUnless(_HAS_CA, "continuous_agent no importable")
    def test_wake_desbloquea_wait_live_transcript(self):
        """__WAKE__ en la cola desbloquea _wait_live_transcript."""
        agent = ca.ContinuousAgent(mode="live")
        agent._live_transcripts = queue.Queue()
        agent._live_session = MagicMock()
        agent._live_session.is_connected.return_value = True
        agent._stop = threading.Event()

        # Poner token de wake en la cola
        agent._live_transcripts.put("__WAKE__")

        # Debe retornar inmediatamente el token
        result = agent._wait_live_transcript(timeout=1.0)
        self.assertEqual(result, "__WAKE__")

    @unittest.skipUnless(_HAS_CA, "continuous_agent no importable")
    def test_wait_live_transcript_detecta_sesion_muerta(self):
        """Si la sesion es None o no conectada, retorna None rapido."""
        agent = ca.ContinuousAgent(mode="live")
        agent._live_transcripts = queue.Queue()
        agent._live_session = None
        agent._stop = threading.Event()

        result = agent._wait_live_transcript(timeout=1.0)
        self.assertIsNone(result)

    @unittest.skipUnless(_HAS_CA, "continuous_agent no importable")
    def test_set_live_dormant_false_reinicia_sesion_si_muerta(self):
        """_set_live_dormant(False) reinicia la sesion si esta muerta."""
        agent = ca.ContinuousAgent(mode="live")
        agent._live_session = None
        agent._live_probe = {"buf": bytearray(), "busy": False}
        agent.sleeping = True

        # Mock _start_live_session para que "exitoso" y _start_live_mic
        agent._start_live_session = MagicMock(return_value=True)
        agent._start_live_mic = MagicMock()

        agent._set_live_dormant(False)

        self.assertFalse(agent.sleeping)
        agent._start_live_session.assert_called_once()
        agent._start_live_mic.assert_called_once()


class SpikeWakeCycleTest(unittest.TestCase):
    """Ciclo dormido -> despertar con la sonda local de live_spike."""

    def _pcm(self, ms: int = 20, amp: int = 0) -> bytes:
        samples = int(live_spike.INPUT_RATE * ms / 1000)
        return np.full(samples, amp, dtype=np.int16).tobytes()

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    def test_set_dormant_loguea_sleep_y_wake(self):
        stats = live_spike.Stats()
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertTrue(live_spike._set_dormant(stats, True))
            self.assertTrue(stats.dormant)
            self.assertTrue(live_spike._set_dormant(stats, False, "Mochi"))
        self.assertFalse(stats.dormant)
        log = out.getvalue()
        self.assertIn("[SLEEP]", log)
        self.assertIn("[WAKE]", log)
        self.assertIn("reanudando", log)

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    def test_probe_voz_corta_mochi_despierta(self):
        """0.5 s de 'Mochi' + silencio debe finalizar y despertar (no esperar 1.8 s)."""
        stats = live_spike.Stats()
        stats.dormant = True
        captured = {}

        def fake_transcribe(path):
            import wave

            with wave.open(path, "rb") as wf:
                captured["frames"] = wf.getnframes()
                captured["rate"] = wf.getframerate()
            return True, "Mochi", None

        class _InlineThread:
            def __init__(self, target=None, name=None, daemon=None, args=(), kwargs=None):
                self._target = target
                self._args = args or ()
                self._kwargs = kwargs or {}

            def start(self):
                self._target(*self._args, **self._kwargs)

        clock = {"t": 100.0}

        def tick():
            clock["t"] += 0.02
            return clock["t"]

        frames = [self._pcm(amp=2000)] * 25 + [self._pcm(amp=0)] * 30
        with patch.object(live_spike.time, "monotonic", side_effect=tick), \
                patch.object(live_spike.threading, "Thread", _InlineThread), \
                patch.object(voice, "transcribe_file", side_effect=fake_transcribe):
            for frame in frames:
                live_spike._dormant_probe(frame, stats)

        self.assertFalse(stats.dormant)
        self.assertFalse(stats.probe_busy)
        self.assertGreaterEqual(captured["frames"], int(16000 * 0.5))
        self.assertEqual(captured["rate"], 16000)
        self.assertEqual(bytes(stats.probe_buf), b"")

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    def test_probe_texto_ajeno_no_despierta(self):
        stats = live_spike.Stats()
        stats.dormant = True
        calls = []

        def fake_transcribe(_path):
            calls.append(1)
            return True, "hola que tal", None

        class _InlineThread:
            def __init__(self, target=None, name=None, daemon=None, args=(), kwargs=None):
                self._target = target
                self._args = args or ()
                self._kwargs = kwargs or {}

            def start(self):
                self._target(*self._args, **self._kwargs)

        clock = {"t": 50.0}

        def tick():
            clock["t"] += 0.02
            return clock["t"]

        with patch.object(live_spike.time, "monotonic", side_effect=tick), \
                patch.object(live_spike.threading, "Thread", _InlineThread), \
                patch.object(voice, "transcribe_file", side_effect=fake_transcribe):
            for _ in range(25):
                live_spike._dormant_probe(self._pcm(amp=2000), stats)
            for _ in range(30):
                live_spike._dormant_probe(self._pcm(amp=0), stats)

        self.assertTrue(stats.dormant)
        self.assertEqual(len(calls), 1)


class SpikeMicWakeTest(unittest.IsolatedAsyncioTestCase):
    """Al despertar, mic_loop vuelve a enviar audio a la sesion Live."""

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    async def test_mic_loop_reenvia_audio_tras_despertar(self):
        stats = live_spike.Stats()
        stats.dormant = True
        frame_wake = np.full(320, 2000, dtype=np.int16).tobytes()
        frame_next = np.full(320, 1800, dtype=np.int16).tobytes()

        class _FakeMic:
            closing = False

        class _FakePlayback:
            def active(self):
                return False

            def recent(self, _cooldown):
                return False

        class _FakeArgs:
            cooldown = 0.3
            grace = 2.5
            min_rms = 750

        mic = _FakeMic()
        q = asyncio.Queue()
        await q.put(frame_wake)
        await q.put(frame_next)
        sent = []
        done = asyncio.Event()

        async def fake_send(_session, pcm):
            sent.append(pcm)
            if pcm == frame_next:
                done.set()

        def fake_probe(_pcm, st):
            live_spike._set_dormant(st, False, "Mochi")

        with patch.object(live_spike, "_send_audio", side_effect=fake_send), \
                patch.object(live_spike, "_dormant_probe", side_effect=fake_probe):
            task = asyncio.create_task(
                live_spike.mic_loop(
                    {"session": object()}, mic, q, stats, _FakePlayback(), _FakeArgs()
                )
            )
            await asyncio.wait_for(done.wait(), timeout=1.0)
            mic.closing = True
            await q.put(b"stop")
            await asyncio.wait_for(task, timeout=1.0)

        self.assertFalse(stats.dormant)
        self.assertIn(frame_next, sent)
        self.assertFalse(any(pcm == frame_wake for pcm in sent))


class SpikeReceiveDormantTest(unittest.IsolatedAsyncioTestCase):
    """receive_loop no debe cerrar la sesion por silencio mientras esta dormido."""

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    async def test_receive_vacio_no_cierra_sesion_dormida(self):
        class _EmptySession:
            def receive(self):
                async def _gen():
                    if False:
                        yield None
                return _gen()

        class _FakeMic:
            last_rms = 0.0

        class _FakePlayback:
            def active(self):
                return False

            def recent(self, _cooldown):
                return False

        stats = live_spike.Stats()
        stats.dormant = True
        stop = asyncio.Event()
        task = asyncio.create_task(
            live_spike.receive_loop(
                _EmptySession(), _FakePlayback(), stats, stop, _FakeMic(), None, None
            )
        )
        await asyncio.sleep(0.15)
        self.assertFalse(task.done(), "receive_loop cerro la sesion estando dormido")
        stop.set()
        await asyncio.wait_for(task, timeout=1.0)


class WakeRegexEsUSTest(unittest.TestCase):
    """Cobertura de wake words habituales en es-US."""

    def test_mochi_y_despierta(self):
        for text in (
            "Mochi",
            "mochi",
            "Mochis",
            "despierta",
            "Despierta.",
            "Mochi, despierta",
            "oye Mochi despierta",
            "despiértate",
            "despiertá",
            "levántate",
            "ya puedes escuchar",
        ):
            self.assertTrue(prompts.is_wake_command(text), text)

    def test_no_confunde_frases_normales(self):
        for text in ("la canción suena bien", "pon otra canción", "hola"):
            self.assertFalse(prompts.is_wake_command(text), text)


class SpikePlaybackFlushTest(unittest.TestCase):
    """El barge-in debe vaciar tambien el buffer interno del dispositivo."""

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    def test_flush_inmediato_aborta_y_rearranca_stream(self):
        """Flush inmediato debe detener y reiniciar el stream (stop/start)."""
        playback = live_spike.Playback.__new__(live_spike.Playback)
        playback._lock = threading.Lock()
        playback._chunks = collections.deque([np.zeros(8, dtype=np.int16)])
        playback.flushes = 0
        playback.samplerate = 24000  # necesario para _restart_output

        class _Stream:
            def __init__(self):
                self.stopped = 0
                self.started = 0

            def stop(self):
                self.stopped += 1

            def start(self):
                self.started += 1

            def close(self):
                pass

        playback._stream = _Stream()
        dropped = playback.flush(immediate=True)

        self.assertEqual(dropped, 1)
        self.assertEqual(playback._stream.stopped, 1)
        self.assertEqual(playback._stream.started, 1)
        self.assertFalse(playback._chunks)


class SpikeMicLoopAgilityTest(unittest.IsolatedAsyncioTestCase):
    """El mic no se congela si un envio tarda y el barge-in es inmediato."""

    class _Mic:
        closing = False

    class _Args:
        cooldown = 0.0
        grace = 0.0
        min_rms = 750

    class _Playback:
        def active(self):
            return False

        def recent(self, _window):
            return False

        def flush(self, immediate=False):
            return 0

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    async def test_envio_colgado_no_congela_la_captura(self):
        stats = live_spike.Stats()
        frame1 = np.full(320, 1000, dtype=np.int16).tobytes()
        frame2 = np.full(320, 1200, dtype=np.int16).tobytes()
        q = asyncio.Queue()
        await q.put(frame1)
        sent = []
        done = asyncio.Event()

        async def fake_send(_session, pcm):
            sent.append(pcm)
            if len(sent) == 1:
                await asyncio.sleep(10)  # simula envio colgado
            else:
                done.set()

        class _Mic:
            closing = False

        with patch.object(live_spike, "_MIC_SEND_TIMEOUT_S", 0.02), \
                patch.object(live_spike, "_send_audio", side_effect=fake_send):
            task = asyncio.create_task(
                live_spike.mic_loop(
                    {"session": object()}, _Mic(), q, stats,
                    self._Playback(), self._Args(),
                )
            )
            await asyncio.sleep(0.06)
            await q.put(frame2)
            await asyncio.wait_for(done.wait(), timeout=1.0)
            _Mic.closing = True
            await q.put(b"stop")
            await asyncio.wait_for(task, timeout=1.0)

        self.assertEqual(len(sent), 2)
        self.assertIn(frame2, sent)

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    async def test_barge_in_local_vacia_salida_y_avisa_servidor(self):
        stats = live_spike.Stats()
        activity = []

        class _Session:
            async def send_realtime_input(self, **kwargs):
                activity.append(kwargs)

        class _Playback:
            def __init__(self):
                self.flushed = []

            def active(self):
                return True

            def recent(self, _window):
                return True

            def flush(self, immediate=False):
                self.flushed.append(immediate)
                return 2

        class _Mic:
            closing = False

        class _Args:
            cooldown = 0.0
            grace = 0.0
            min_rms = 750

        playback = _Playback()
        q = asyncio.Queue()
        loud = np.full(320, 4000, dtype=np.int16).tobytes()
        for _ in range(4):
            await q.put(loud)

        async def fake_send(_session, _pcm):
            return None

        with patch.object(live_spike, "_send_audio", side_effect=fake_send):
            task = asyncio.create_task(
                live_spike.mic_loop(
                    {"session": _Session()}, _Mic(), q, stats, playback, _Args()
                )
            )
            await asyncio.sleep(0.1)
            _Mic.closing = True
            await q.put(b"stop")
            await asyncio.wait_for(task, timeout=1.0)

        self.assertEqual(playback.flushed, [True])
        self.assertTrue(stats.local_barge_in)
        self.assertEqual(stats.interrupts, 1)
        self.assertTrue(any("activity_start" in kw for kw in activity))


class SpikeMicSupervisorTest(unittest.IsolatedAsyncioTestCase):
    """El supervisor mantiene viva la captura tras un fallo inesperado."""

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    async def test_reinicia_mic_loop_tras_error(self):
        calls = []
        mic_instances = []

        class _MockMic:
            def __init__(self, *args, **kwargs):
                self.closing = False
                self._device = None
                mic_instances.append(self)

            def close(self):
                pass

            def start(self):
                pass

        class _Mic:
            closing = False

        mic = _Mic()

        async def fake_loop(*_args, **_kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("fallo simulado")
            # En la segunda llamada, el supervisor ya habra creado un nuevo microfono
            # Marcamos el ULTIMO microfono creado como closing
            if mic_instances:
                mic_instances[-1].closing = True

        with patch.object(live_spike, "mic_loop", side_effect=fake_loop):
            with patch.object(live_spike, "Microphone", side_effect=_MockMic):
                await asyncio.wait_for(
                    live_spike._mic_supervisor(
                        None, mic, None, None, None, None
                    ),
                    timeout=2.0,
                )

        # Deberia haber llamado a mic_loop dos veces (fallo + reintento)
        self.assertGreaterEqual(len(calls), 2)


class SpikeReceiveTurnStateTest(unittest.IsolatedAsyncioTestCase):
    """El estado de turno queda limpio y una sesion vacia se marca perdida."""

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    async def test_turn_complete_reinicia_estado_de_turno(self):
        class _Msg:
            server_content = SimpleNamespace(
                interrupted=False,
                input_transcription=None,
                output_transcription=None,
                turn_complete=True,
            )
            tool_call = None
            go_away = None

        class _Session:
            def __init__(self):
                self.called = False

            def receive(self):
                async def _gen():
                    if not self.called:
                        self.called = True
                        yield _Msg()

                return _gen()

        class _Mic:
            last_rms = 0.0

        class _Playback:
            def active(self):
                return False

            def recent(self, _window):
                return False

        stats = live_spike.Stats()
        stats.local_barge_in = True
        stats.local_barge_in_at = time.monotonic()
        stats.consecutive_loud = 9
        stop = asyncio.Event()
        task = asyncio.create_task(
            live_spike.receive_loop(
                _Session(), _Playback(), stats, stop, _Mic(), None, None
            )
        )
        await asyncio.wait_for(task, timeout=1.0)

        self.assertEqual(stats.turns, 1)
        self.assertFalse(stats.local_barge_in)
        self.assertEqual(stats.consecutive_loud, 0)

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    async def test_receive_vacio_despierto_marca_sesion_perdida(self):
        class _EmptySession:
            def receive(self):
                async def _gen():
                    if False:
                        yield None

                return _gen()

        class _Mic:
            last_rms = 0.0

        class _Playback:
            def active(self):
                return False

            def recent(self, _window):
                return False

        stats = live_spike.Stats()
        stop = asyncio.Event()
        task = asyncio.create_task(
            live_spike.receive_loop(
                _EmptySession(), _Playback(), stats, stop, _Mic(), None, None
            )
        )
        await asyncio.wait_for(task, timeout=1.0)

        self.assertTrue(stats.session_lost)
        self.assertEqual(stats.session_lost_reason, "receive sin datos")
        self.assertIsNotNone(stats.session_error)


class SpikeDormantSttQuietTest(unittest.TestCase):
    """La sonda dormida no debe spamear 'STT: usando nube...'."""

    class _InlineThread:
        def __init__(self, target=None, name=None, daemon=None, args=(), kwargs=None):
            self._target = target
            self._args = args or ()
            self._kwargs = kwargs or {}

        def start(self):
            self._target(*self._args, **self._kwargs)

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    def test_transcripcion_dormida_silencia_aviso_stt(self):
        stats = live_spike.Stats()
        stats.dormant = True

        def fake_transcribe(_path):
            print("STT: usando nube...")
            return True, "Mochi", None

        out = io.StringIO()
        with patch.object(live_spike.threading, "Thread", self._InlineThread), \
                patch.object(voice, "transcribe_file", side_effect=fake_transcribe), \
                redirect_stdout(out):
            live_spike._start_dormant_transcription(b"\x00\x00" * 1600, stats)

        log = out.getvalue()
        self.assertNotIn("STT: usando nube", log)
        self.assertIn("[WAKE]", log)
        self.assertFalse(stats.dormant)

    @unittest.skipUnless(_HAS_SPIKE, "live_spike no importable")
    def test_sonido_continuo_no_llama_a_stt(self):
        stats = live_spike.Stats()
        stats.dormant = True
        calls = []
        frame = np.full(320, 2000, dtype=np.int16).tobytes()

        with patch.object(
            voice, "transcribe_file",
            side_effect=lambda _p: calls.append(1) or (True, "x", None),
        ):
            for _ in range(130):  # 2.6 s de sonido continuo
                live_spike._dormant_probe(frame, stats)

        self.assertEqual(calls, [])
        self.assertTrue(stats.dormant)


if __name__ == "__main__":
    unittest.main()
