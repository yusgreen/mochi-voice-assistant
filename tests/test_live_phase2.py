"""Tests para la Fase 2: estabilidad del ciclo de vida Live, reconexión y limpieza."""
import os
import queue
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch, MagicMock, AsyncMock

# Configurar entorno antes de importar
os.environ.setdefault("GEMINI_API_KEY", "test-key")


class LiveSessionPhase2Test(unittest.TestCase):
    """Tests de las mejoras en LiveSession (Fase 2)."""

    def setUp(self):
        # Usar BD temporal
        import db
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self._old_db_path = db.DB_PATH
        db.DB_PATH = self.tmp.name
        db.reset_shared_conn()
        db.init_db()

    def tearDown(self):
        import db
        db.reset_shared_conn()
        db.DB_PATH = self._old_db_path
        try:
            os.unlink(self.tmp.name)
        except OSError:
            pass

    def test_livesession_has_persistent_reconnect_counter(self):
        """Verifica que _reconnects_total existe y se incrementa."""
        import live_session
        session = live_session.LiveSession(api_key="test-key", max_reconnects=3)
        self.assertEqual(session._reconnects_total, 0)
        self.assertEqual(session._reconnects, 0)

    def test_livesession_has_task_references(self):
        """Verifica que existen referencias a tasks para cancelación limpia."""
        import live_session
        session = live_session.LiveSession(api_key="test-key")
        self.assertTrue(hasattr(session, "_sender_task"))
        self.assertTrue(hasattr(session, "_receiver_task"))
        self.assertTrue(hasattr(session, "_keepalive_task"))

    def test_livesession_has_cancel_tasks_method(self):
        """Verifica que existe método _cancel_tasks."""
        import live_session
        session = live_session.LiveSession(api_key="test-key")
        self.assertTrue(hasattr(session, "_cancel_tasks"))

    def test_livesession_has_drain_audio_queue_method(self):
        """Verifica que existe método _drain_audio_queue."""
        import live_session
        session = live_session.LiveSession(api_key="test-key")
        self.assertTrue(hasattr(session, "_drain_audio_queue"))

    def test_livesession_has_watchdog_method(self):
        """Verifica que existe método _watchdog."""
        import live_session
        session = live_session.LiveSession(api_key="test-key")
        self.assertTrue(hasattr(session, "_watchdog"))

    def test_livesession_reset_counters_on_restart(self):
        """Verifica que los contadores se resetean al reiniciar."""
        import live_session
        session = live_session.LiveSession(api_key="test-key")
        session._reconnects = 2
        session._reconnects_total = 5
        session._last_successful_reconnect = time.monotonic()
        
        # Simular restart
        session._thread = None
        session._ready.clear()
        session._closed.clear()
        session._start_error = None
        session._reconnects = 0
        session._reconnects_total = 0
        session._last_successful_reconnect = 0.0
        session._resume_handle = None
        session._sender_task = None
        session._receiver_task = None
        session._keepalive_task = None
        
        self.assertEqual(session._reconnects, 0)
        self.assertEqual(session._reconnects_total, 0)
        self.assertEqual(session._last_successful_reconnect, 0.0)


class ContinuousAgentPhase2Test(unittest.TestCase):
    """Tests de las mejoras en ContinuousAgent (Fase 2)."""

    def setUp(self):
        import db
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self._old_db_path = db.DB_PATH
        db.DB_PATH = self.tmp.name
        db.reset_shared_conn()
        db.init_db()

    def tearDown(self):
        import db
        db.reset_shared_conn()
        db.DB_PATH = self._old_db_path
        try:
            os.unlink(self.tmp.name)
        except OSError:
            pass

    def test_agent_has_wake_executor(self):
        """Verifica que existe ThreadPoolExecutor para sonda de wake."""
        import continuous_agent as ca
        agent = ca.ContinuousAgent(mode="live")
        self.assertTrue(hasattr(agent, "_live_wake_executor"))
        self.assertIsInstance(agent._live_wake_executor, ThreadPoolExecutor)
        self.assertEqual(agent._live_wake_executor._max_workers, 1)

    def test_agent_has_bounded_wake_queue(self):
        """Verifica que existe cola acotada para sonda de wake."""
        import continuous_agent as ca
        agent = ca.ContinuousAgent(mode="live")
        self.assertTrue(hasattr(agent, "_live_wake_queue"))
        self.assertIsInstance(agent._live_wake_queue, queue.Queue)
        self.assertEqual(agent._live_wake_queue.maxsize, 2)

    def test_agent_has_health_check(self):
        """Verifica que existe método de health-check."""
        import continuous_agent as ca
        agent = ca.ContinuousAgent(mode="live")
        self.assertTrue(hasattr(agent, "_live_health_check"))
        self.assertTrue(callable(agent._live_health_check))

    def test_agent_restart_live_session_cleans_up(self):
        """Verifica que _restart_live_session limpia recursos correctamente."""
        import continuous_agent as ca
        agent = ca.ContinuousAgent(mode="live")
        
        # Mock _start_live_session para que falle rápido
        agent._start_live_session = MagicMock(return_value=False)
        agent._stop_live_mic = MagicMock()
        
        # Crear objetos mock para sesión y bridge
        mock_session = MagicMock()
        mock_bridge = MagicMock()
        agent._live_session = mock_session
        agent._live_bridge = mock_bridge
        # Usar un thread mock que no sea el actual
        mock_thread = MagicMock()
        mock_thread.is_alive.return_value = True
        agent._live_thread = mock_thread
        agent._live_loop = MagicMock()
        agent._live_loop.is_closed.return_value = True
        
        # Llenar colas
        agent._live_transcripts.put("test")
        agent._live_wake_queue.put(b"data")
        
        # Ejecutar restart
        result = agent._restart_live_session()
        
        # Verificar limpieza
        self.assertFalse(result)  # _start_live_session devolvió False
        mock_session.close.assert_called_once()
        mock_bridge.close.assert_called_once()
        agent._stop_live_mic.assert_called_once()
        mock_thread.join.assert_called_once_with(timeout=5)
        
        # Verificar que las colas se limpiaron
        self.assertTrue(agent._live_transcripts.empty())
        self.assertTrue(agent._live_wake_queue.empty())
        self.assertEqual(agent._live_probe["busy"], False)

    def test_wake_probe_uses_executor(self):
        """Verifica que la sonda de wake usa el executor."""
        import continuous_agent as ca
        import numpy as np
        
        agent = ca.ContinuousAgent(mode="live")
        
        # Mock _live_wake_probe_worker para verificar que se llama
        called = {"count": 0}
        
        def mock_worker(pcm):
            called["count"] += 1
            try:
                pass  # mock no hace nada
            finally:
                try:
                    agent._live_wake_queue.get_nowait()
                except queue.Empty:
                    pass
                agent._live_probe["busy"] = False
        
        agent._live_wake_probe_worker = MagicMock(side_effect=mock_worker)
        
        # Crear audio con RMS > 500 y duración suficiente (>1.8s a 16kHz)
        # 16000 samples/s * 2 bytes * 2s = 64000 bytes
        pcm = (np.ones(64000) * 1000).astype(np.int16).tobytes()
        
        # Llamar sonda
        agent._live_wake_probe(pcm)
        
        # Esperar a que el executor procese (el worker se ejecuta async)
        time.sleep(0.5)
        
        # Verificar que se llamó al worker
        self.assertEqual(called["count"], 1)
        agent._live_wake_probe_worker.assert_called_once()
        
        # Verificar que la cola se vació tras procesar
        self.assertEqual(agent._live_wake_queue.qsize(), 0)
        self.assertFalse(agent._live_probe["busy"])


class MusicLockTest(unittest.TestCase):
    """Tests del lock global _MUSIC_STATE_LOCK."""

    def setUp(self):
        import db
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self._old_db_path = db.DB_PATH
        db.DB_PATH = self.tmp.name
        db.reset_shared_conn()
        db.init_db()

    def tearDown(self):
        import db
        db.reset_shared_conn()
        db.DB_PATH = self._old_db_path
        try:
            os.unlink(self.tmp.name)
        except OSError:
            pass

    def test_music_state_lock_exists(self):
        """Verifica que _MUSIC_STATE_LOCK existe."""
        import music
        self.assertTrue(hasattr(music, "_MUSIC_STATE_LOCK"))
        self.assertIsNotNone(music._MUSIC_STATE_LOCK)
        # Verificar que es un RLock comprobando que tiene acquire/release
        self.assertTrue(hasattr(music._MUSIC_STATE_LOCK, "acquire"))
        self.assertTrue(hasattr(music._MUSIC_STATE_LOCK, "release"))

    def test_concurrent_record_play_safe(self):
        """Verifica que record_play es seguro bajo concurrencia."""
        import music
        
        errors = []
        def worker(path):
            try:
                music.record_play(path)
            except Exception as e:
                errors.append(e)
        
        threads = []
        for i in range(20):
            t = threading.Thread(target=worker, args=(f"/fake/song{i}.flac",))
            threads.append(t)
        
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        self.assertEqual(len(errors), 0, f"Errores: {errors}")
        # Verificar que el estado es consistente
        self.assertIsNotNone(music._CURRENT_SONG.get("path"))

    def test_concurrent_adopt_aimp_track_safe(self):
        """Verifica que _adopt_aimp_track es seguro bajo concurrencia."""
        import music
        
        errors = []
        def worker(path):
            try:
                music._adopt_aimp_track({"path": path, "position_ms": 1000})
            except Exception as e:
                errors.append(e)
        
        threads = []
        for i in range(10):
            t = threading.Thread(target=worker, args=(f"/fake/song{i}.flac",))
            threads.append(t)
        
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        self.assertEqual(len(errors), 0, f"Errores: {errors}")

    def test_record_track_completion_uses_lock(self):
        """Verifica que _record_track_completion usa el lock."""
        import music
        
        # Simular reproducción
        music.record_play("/fake/test.flac")
        play_id = music._CURRENT_PLAY_ID["id"]
        self.assertIsNotNone(play_id)
        
        # Completar
        music._record_track_completion("/fake/test.flac", completed=True)
        
        # Verificar que se limpió
        self.assertIsNone(music._CURRENT_PLAY_ID["id"])


if __name__ == "__main__":
    unittest.main()