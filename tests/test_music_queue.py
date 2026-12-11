"""Tests de la cola de reproduccion musical (PLAY_QUEUE).

Cubre: resolucion de multiples canciones en MUSICAPAPA, orden de la cola,
avance automatico al terminar la pista, limpieza y tools del registro.
"""
import json
import os
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock

import music
import tools

# Los tests no deben escribir en data/music_play_log.jsonl real.
os.environ["MUSIC_PLAY_LOG"] = "0"


class MusicQueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in (
            "Dance Gavin Dance - Son of Robot.flac",
            "Dance Gavin Dance - Death of a Strawberry.mp3",
            "Dance Gavin Dance - Young Robot.flac",
            "Dance Gavin Dance - Carl Barker.flac",
            "Polyphia - Playing God.flac",
        ):
            (self.root / name).write_bytes(b"\x00" * 16)

        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"  # sin watcher en tests

        self._index_patch = patch.object(music, "_index_path", return_value=self.root / "index.json")
        self._index_patch.start()
        music.build_index(force=True)

        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None
        music._QUEUE_CURRENT_START["path"] = None
        music._QUEUE_WATCHER["thread"] = None

    def tearDown(self):
        self._index_patch.stop()
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None
        for key, old in (("MUSIC_DIR", self._old_dir), ("MUSIC_QUEUE", self._old_queue)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    def _fill_queue(self):
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.extend([
                {"path": str(self.root / "Polyphia - Playing God.flac"), "title": "Polyphia - Playing God", "ext": "flac"},
                {"path": str(self.root / "Dance Gavin Dance - Death of a Strawberry.mp3"), "title": "Dance Gavin Dance - Death of a Strawberry", "ext": "mp3"},
            ])

    # ------------------------------------------------------------------
    def test_search_tokens_sin_orden(self):
        res = music.search("robot son", limit=3)
        self.assertTrue(res)
        self.assertEqual(res[0]["title"], "Dance Gavin Dance - Son of Robot")

    def test_busqueda_tolerante_pegada(self):
        for query in ("Carbarker", "carlbarker", "carl barker", "Dance Gavin Dance Carbarker"):
            res = music.search(query, limit=5)
            self.assertTrue(res, query)
            self.assertEqual(res[0]["title"], "Dance Gavin Dance - Carl Barker", query)

    def test_enqueue_no_pisa_pista_previa(self):
        previa = str(self.root / "Dance Gavin Dance - Son of Robot.flac")
        played = []
        with patch.object(
            music,
            "_aimp_now_playing",
            return_value={"playing": True, "path": previa, "position_ms": 30000},
        ), patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True):
            out = music.enqueue_tracks(["playing god", "death of a strawberry"])
        self.assertTrue(out["ok"], out)
        self.assertEqual(played, [])
        self.assertEqual([e["title"] for e in out["data"]["queue"]], [
            "Polyphia - Playing God",
            "Dance Gavin Dance - Death of a Strawberry",
        ])
        self.assertEqual(music._CURRENT_SONG["path"], previa)
        self.assertEqual(music._QUEUE_CURRENT_START["path"], previa)
        # El timestamp puede ser igual si la ejecución es muy rápida; usar <=
        self.assertLessEqual(music._QUEUE_CURRENT_START["ts"], time.monotonic())

    def test_enqueue_respeta_orden(self):
        music._CURRENT_SONG["path"] = str(self.root / "Dance Gavin Dance - Young Robot.flac")
        with patch.object(music, "_aimp_now_playing", return_value={"playing": True, "path": None, "position_ms": None}):
            out = music.enqueue_tracks(
                ["son of robot", "death of a strawberry", "playing god"]
            )
        self.assertTrue(out["ok"], out)
        titles = [e["title"] for e in out["data"]["queue"]]
        self.assertEqual(titles, [
            "Dance Gavin Dance - Son of Robot",
            "Dance Gavin Dance - Death of a Strawberry",
            "Polyphia - Playing God",
        ])
        self.assertEqual(out["data"]["not_found"], [])

    def test_enqueue_dos_pistas_orden_explicito_exacto(self):
        """Dos pistas válidas se encolan en el orden pedido, no en orden de biblioteca."""
        previa = str(self.root / "Dance Gavin Dance - Young Robot.flac")
        with patch.object(music, "_aimp_now_playing", return_value={
            "playing": True, "path": previa, "position_ms": 10000,
        }), patch.object(music, "_play_file", return_value=True):
            out = music.enqueue_tracks(["playing god", "son of robot"])
        self.assertTrue(out["ok"], out)
        self.assertEqual([r["status"] for r in out["data"]["results"]], ["added", "added"])
        self.assertEqual(out["data"]["duplicates"], [])
        self.assertEqual(out["data"]["not_found"], [])
        self.assertEqual([e["title"] for e in out["data"]["queue"]], [
            "Polyphia - Playing God",
            "Dance Gavin Dance - Son of Robot",
        ])
        # Mismo orden en la estructura interna (lo que consume el watcher).
        self.assertEqual([e["title"] for e in music.PLAY_QUEUE], [
            "Polyphia - Playing God",
            "Dance Gavin Dance - Son of Robot",
        ])

    def test_enqueue_inicia_si_no_hay_nada_sonando(self):
        played = []
        with patch.object(music, "_aimp_now_playing", return_value={"playing": False, "path": None, "position_ms": None}), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None):
            out = music.enqueue_tracks(["son of robot", "playing god"])
        self.assertTrue(out["ok"], out)
        self.assertEqual(len(played), 1)
        self.assertIn("Son of Robot", played[0])
        self.assertEqual(music.get_queue()["data"]["count"], 1)

    def test_avance_al_terminar_la_pista(self):
        played = []
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.extend([
                {"path": str(self.root / "Polyphia - Playing God.flac"), "title": "Playing God", "ext": "flac"},
                {"path": str(self.root / "Dance Gavin Dance - Young Robot.flac"), "title": "Young Robot", "ext": "flac"},
            ])
        music._CURRENT_SONG["path"] = str(self.root / "Dance Gavin Dance - Son of Robot.flac")

        with patch.object(music, "_track_finished", return_value=False), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None):
            self.assertIsNone(music._queue_advance_once())
            self.assertEqual(played, [])
            self.assertEqual(music.get_queue()["data"]["count"], 2)

        with patch.object(music, "_track_finished", return_value=True), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None):
            nxt = music._queue_advance_once()
        self.assertIsNotNone(nxt)
        self.assertEqual(nxt["title"], "Playing God")
        self.assertEqual(len(played), 1)
        self.assertEqual(music.get_queue()["data"]["count"], 1)

    def test_clear_queue(self):
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.append({"path": "x", "title": "X", "ext": "mp3"})
        out = music.clear_queue()
        self.assertEqual(out["data"]["cleared"], 1)
        self.assertEqual(music.get_queue()["data"]["count"], 0)

    def test_enqueue_no_encontrada(self):
        with patch.object(music, "_aimp_now_playing", return_value={"playing": False, "path": None, "position_ms": None}):
            out = music.enqueue_tracks(["cancion inexistente xyz"])
        self.assertFalse(out["ok"])
        self.assertEqual(out["data"]["not_found"], ["cancion inexistente xyz"])

    def test_tools_registradas(self):
        for name in ("music_queue", "music_queue_list", "music_queue_clear",
                     "music_now_playing", "music_queue_remove"):
            self.assertIn(name, tools.TOOL_REGISTRY)
        music._CURRENT_SONG["path"] = str(self.root / "Polyphia - Playing God.flac")
        with patch.object(music, "_aimp_now_playing", return_value={"playing": True, "path": None, "position_ms": None}):
            out = tools.music_queue(["son of robot"])
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["added"][0]["title"], "Dance Gavin Dance - Son of Robot")
        self.assertEqual(tools.music_queue_list()["data"]["count"], 1)
        self.assertTrue(tools.music_queue_clear()["ok"])
        self.assertEqual(tools.music_queue_list()["data"]["count"], 0)

    # ------------------------------------------------------------------
    # Tests para music.play() - reproducción directa
    # ------------------------------------------------------------------
    # Tests para music.play() - reproducción directa con detección de pista actual
    # ------------------------------------------------------------------
    def test_play_pista_distinta_detiene_y_reproduce_nueva(self):
        """Si la pista pedida es DISTINTA a la actual: stop + play nueva."""
        played = []
        stopped = []
        with patch.object(music, "control", side_effect=lambda a: stopped.append(a) or {"ok": True}), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "_queue_enabled", return_value=False), \
                patch.object(music, "_aimp_now_playing", return_value={"playing": True, "path": "otra.mp3", "position_ms": 10000}):
            out = music.play("son of robot")
        self.assertTrue(out["ok"], out)
        self.assertIn("stop", stopped)
        self.assertEqual(len(played), 1)
        self.assertIn("Son of Robot", played[0])
        self.assertEqual(out["data"]["title"], "Dance Gavin Dance - Son of Robot")

    def test_play_ya_sonando_no_reinicia_devuelve_already_playing(self):
        """Si la pista pedida YA está sonando: devuelve already_playing SIN stop/play."""
        played = []
        stopped = []
        controlled = []
        with patch.object(music, "control", side_effect=lambda a: controlled.append(a) or {"ok": True}), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "_queue_enabled", return_value=False), \
                patch.object(music, "_aimp_now_playing", return_value={
                    "playing": True, "status": "reproduciendo",
                    "path": str(self.root / "Dance Gavin Dance - Son of Robot.flac"),
                    "title": "Dance Gavin Dance - Son of Robot",
                    "artist": "Dance Gavin Dance",
                    "position_ms": 50000
                }):
            out = music.play("son of robot")
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["status"], "already_playing")
        self.assertEqual(out["data"]["title"], "Dance Gavin Dance - Son of Robot")
        # NO debe llamar a stop ni a _play_file
        self.assertNotIn("stop", controlled)
        self.assertEqual(len(played), 0)

    def test_play_en_pausa_reanuda_devuelve_resumed(self):
        """Si la pista pedida está en PAUSA: reanuda (control play) y devuelve resumed."""
        controlled = []
        with patch.object(music, "control", side_effect=lambda a: controlled.append(a) or {"ok": True}), \
                patch.object(music, "_play_file", return_value=True), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "_queue_enabled", return_value=False), \
                patch.object(music, "_aimp_now_playing", return_value={
                    "playing": True, "status": "pausado",
                    "path": str(self.root / "Dance Gavin Dance - Son of Robot.flac"),
                    "title": "Dance Gavin Dance - Son of Robot",
                    "artist": "Dance Gavin Dance",
                    "position_ms": 30000
                }):
            out = music.play("son of robot")
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["status"], "resumed")
        self.assertEqual(out["data"]["title"], "Dance Gavin Dance - Son of Robot")
        # Debe llamar a control('play') para reanudar, NO a stop
        self.assertIn("play", controlled)
        self.assertNotIn("stop", controlled)

    def test_play_no_afecta_cola_encolada(self):
        """play() directo no vacía ni altera PLAY_QUEUE."""
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.extend([
                {"path": "a.mp3", "title": "Track A", "ext": "mp3"},
                {"path": "b.mp3", "title": "Track B", "ext": "mp3"},
            ])
        with patch.object(music, "control", return_value={"ok": True}), \
                patch.object(music, "_play_file", return_value=True), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "_queue_enabled", return_value=False), \
                patch.object(music, "_aimp_now_playing", return_value={"playing": False, "path": None}):
            out = music.play("son of robot")
        self.assertTrue(out["ok"])
        # Cola debe seguir intacta
        self.assertEqual(music.get_queue()["data"]["count"], 2)

    def test_remove_por_index_1_es_la_primera(self):
        """Indice 1 (1-based) elimina la primera cancion de la cola, no la ultima."""
        self._fill_queue()  # Queue: [Playing God, Death of a Strawberry]
        # Index 1 = primera en cola = Playing God
        out = music.remove_from_queue(index=1)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["removed"]["title"], "Polyphia - Playing God")
        remaining = [e["title"] for e in out["data"]["queue"]]
        self.assertEqual(remaining, ["Dance Gavin Dance - Death of a Strawberry"])

        # Index 2 (ahora la primera tras eliminar) = Death of a Strawberry
        out2 = music.remove_from_queue(index=1)
        self.assertTrue(out2["ok"], out2)
        self.assertEqual(out2["data"]["removed"]["title"], "Dance Gavin Dance - Death of a Strawberry")

    def test_queue_remove_por_nombre_sin_vaciar_cola(self):
        """queue_remove('strawberry') quita solo esa pista y conserva el resto."""
        self._fill_queue()
        out = music.queue_remove("strawberry")
        self.assertTrue(out["ok"], out)
        self.assertEqual(
            out["data"]["removed"]["title"],
            "Dance Gavin Dance - Death of a Strawberry",
        )
        self.assertEqual(
            [e["title"] for e in out["data"]["queue"]],
            ["Polyphia - Playing God"],
        )
        self.assertEqual(out["data"]["count"], 1)

    def test_queue_remove_ultima_sin_argumento(self):
        """Sin argumento (o 'ultima') quita la ultima pista anadida."""
        self._fill_queue()
        out = music.queue_remove()
        self.assertTrue(out["ok"], out)
        self.assertEqual(
            out["data"]["removed"]["title"],
            "Dance Gavin Dance - Death of a Strawberry",
        )
        self.assertEqual(out["data"]["count"], 1)

        out2 = music.queue_remove("ultima")
        self.assertTrue(out2["ok"], out2)
        self.assertEqual(out2["data"]["removed"]["title"], "Polyphia - Playing God")
        self.assertEqual(out2["data"]["count"], 0)

    def test_queue_remove_por_indice_texto(self):
        self._fill_queue()
        out = music.queue_remove("2")
        self.assertTrue(out["ok"], out)
        self.assertEqual(
            out["data"]["removed"]["title"],
            "Dance Gavin Dance - Death of a Strawberry",
        )
        self.assertEqual(
            [e["title"] for e in out["data"]["queue"]],
            ["Polyphia - Playing God"],
        )

    def test_queue_remove_query_inexistente_no_vacia(self):
        self._fill_queue()
        out = music.queue_remove("cancion inexistente xyz")
        self.assertFalse(out["ok"], out)
        self.assertEqual(out["data"]["queue"] and len(out["data"]["queue"]), 2)

    def test_tool_music_queue_remove_usa_queue_remove(self):
        self._fill_queue()
        out = tools.music_queue_remove(query_or_index="playing god")
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["removed"]["title"], "Polyphia - Playing God")
        self.assertEqual(
            [e["title"] for e in out["data"]["queue"]],
            ["Dance Gavin Dance - Death of a Strawberry"],
        )


class NowPlayingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in (
            "Dance Gavin Dance - Son of Robot.flac",
            "Dance Gavin Dance - Death of a Strawberry.mp3",
            "Polyphia - Playing God.flac",
            "Willowcrest - Buddy Rich.flac",
        ):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        os.environ["MUSIC_DIR"] = str(self.root)
        self._index_patch = patch.object(music, "_index_path", return_value=self.root / "index.json")
        self._index_patch.start()
        music.build_index(force=True)
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = str(self.root / "Dance Gavin Dance - Son of Robot.flac")

    def tearDown(self):
        self._index_patch.stop()
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None
        if self._old_dir is None:
            os.environ.pop("MUSIC_DIR", None)
        else:
            os.environ["MUSIC_DIR"] = self._old_dir
        self.tmp.cleanup()

    def _fill_queue(self):
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.extend([
                {"path": str(self.root / "Polyphia - Playing God.flac"), "title": "Polyphia - Playing God", "ext": "flac"},
                {"path": str(self.root / "Dance Gavin Dance - Death of a Strawberry.mp3"), "title": "Dance Gavin Dance - Death of a Strawberry", "ext": "mp3"},
            ])

    def test_now_playing_sin_remote(self):
        with patch.object(music, "_remote_request", return_value=(False, "no")), \
                patch.object(music, "_aimp_running", return_value=True):
            self._fill_queue()
            out = music.get_now_playing()
        data = out["data"]
        self.assertTrue(out["ok"])
        self.assertEqual(data["title"], "Son of Robot")
        self.assertEqual(data["artist"], "Dance Gavin Dance")
        self.assertEqual(data["status"], "reproduciendo")
        self.assertEqual(data["queue_count"], 2)
        self.assertEqual(data["next_track"], "Polyphia - Playing God")

    def test_now_playing_pista_externa_aimp(self):
        music._CURRENT_SONG["path"] = None
        externa = str(self.root / "Willowcrest - Buddy Rich.flac")

        def fake_remote(method, path, data=None, timeout=2.0):
            if path == "/player/state":
                # Formato real del plugin: state=2 -> reproduciendo
                return True, {"position": 60000, "duration": 240000, "state": 2}
            if path == "/track/info":
                # El plugin real no envia la ruta del archivo
                return True, {
                    "title": "Willowcrest",
                    "artist": "Buddy Rich",
                    "album": "The Lost Tapes",
                }
            return False, "no"

        with patch.object(music, "_remote_request", side_effect=fake_remote):
            out = music.get_now_playing()
        data = out["data"]
        self.assertTrue(out["ok"])
        self.assertEqual(data["title"], "Willowcrest")
        self.assertEqual(data["artist"], "Buddy Rich")
        self.assertEqual(data["status"], "reproduciendo")
        self.assertEqual(data["path"], externa)
        self.assertEqual(data["position_ms"], 60000)
        self.assertEqual(data["duration_ms"], 240000)
        self.assertEqual(data["queue_count"], 0)
        # El watcher adopta la pista externa para no cortarla
        self.assertEqual(music._CURRENT_SONG["path"], externa)
        self.assertEqual(music._QUEUE_CURRENT_START["path"], externa)

    def test_now_playing_con_remote_pausado(self):
        state = {"position": 30000, "duration": 200000, "state": "paused"}
        with patch.object(music, "_remote_request", return_value=(True, state)):
            out = music.get_now_playing()
        self.assertEqual(out["data"]["status"], "pausado")
        self.assertEqual(out["data"]["position_ms"], 30000)
        self.assertEqual(out["data"]["duration_ms"], 200000)

    def test_arranque_en_frio_aimp_pausado_adopta_y_reanuda(self):
        """Sin tracking interno, AIMP pausado debe adoptarse y poder reanudarse."""
        music._CURRENT_SONG["path"] = None
        track_path = str(self.root / "Dance Gavin Dance - Son of Robot.flac")
        calls = []

        def fake_remote(method, path, data=None, timeout=2.0):
            calls.append((method, path))
            if path == "/player/state":
                return True, {"position": 75000, "duration": 240000, "state": 1}
            if path == "/track/info":
                return True, {
                    "title": "Son of Robot",
                    "artist": "Dance Gavin Dance",
                    "path": track_path,
                }
            if path == "/player/playpause":
                return True, {"ok": True}
            return False, "no"

        with patch.object(music, "_remote_request", side_effect=fake_remote), \
                patch.object(music, "_remote_available", return_value=True), \
                patch.object(music, "record_play", lambda p: None):
            current = tools.music_current()
            resumed = tools.music_control("resume")
            toggled = tools.music_control("toggle")

        self.assertTrue(current["ok"], current)
        self.assertEqual(current["data"]["path"], track_path)
        self.assertEqual(current["data"]["status"], "pausado")
        self.assertEqual(music._CURRENT_SONG["path"], track_path)
        self.assertTrue(resumed["ok"], resumed)
        self.assertTrue(toggled["ok"], toggled)
        self.assertEqual(calls.count(("POST", "/player/playpause")), 2)

    def test_now_playing_detenido_sin_pista(self):
        music._CURRENT_SONG["path"] = None
        with patch.object(music, "_remote_request", return_value=(False, "no")), \
                patch.object(music, "_aimp_running", return_value=False):
            out = music.get_now_playing()
        self.assertEqual(out["data"]["status"], "detenido")
        self.assertIsNone(out["data"]["title"])
        self.assertEqual(out["data"]["queue_count"], 0)

    def test_remove_por_index(self):
        self._fill_queue()
        out = music.remove_from_queue(index=1)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["removed"]["title"], "Polyphia - Playing God")
        self.assertEqual(out["data"]["count"], 1)
        self.assertEqual(out["data"]["queue"][0]["title"], "Dance Gavin Dance - Death of a Strawberry")

    def test_remove_index_fuera_de_rango(self):
        self._fill_queue()
        out = music.remove_from_queue(index=5)
        self.assertFalse(out["ok"])
        self.assertIn("fuera de rango", out["error"])
        self.assertEqual(music.get_queue()["data"]["count"], 2)

    def test_remove_por_query(self):
        self._fill_queue()
        out = music.remove_from_queue(query="strawberry")
        self.assertTrue(out["ok"], out)
        self.assertIn("Strawberry", out["data"]["removed"]["title"])
        self.assertEqual(out["data"]["count"], 1)

    def test_remove_query_sin_match(self):
        self._fill_queue()
        out = music.remove_from_queue(query="cancion inexistente")
        self.assertFalse(out["ok"])
        self.assertEqual(music.get_queue()["data"]["count"], 2)

    def test_remove_sin_parametros(self):
        self._fill_queue()
        out = music.remove_from_queue()
        self.assertFalse(out["ok"])
        self.assertEqual(music.get_queue()["data"]["count"], 2)


class QueueWatcherTest(unittest.TestCase):
    """Avance rapido de PLAY_QUEUE al terminar la pista actual."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in ("Son of Robot.flac", "Here Comes The Winner.flac"):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        self._old_poll = os.environ.get("MUSIC_QUEUE_POLL_S")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"  # los tests manuales no compiten con el watcher
        os.environ.pop("MUSIC_QUEUE_POLL_S", None)
        self._index_patch = patch.object(music, "_index_path", return_value=self.root / "index.json")
        self._index_patch.start()
        music.build_index(force=True)
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None
        music._QUEUE_WATCHER["thread"] = None
        music._QUEUE_LAST_START["ts"] = 0.0

    def tearDown(self):
        os.environ["MUSIC_QUEUE"] = "0"
        self._index_patch.stop()
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
            music._PLAY_HISTORY.clear()
        music._CURRENT_SONG["path"] = None
        music._QUEUE_CURRENT_START["path"] = None
        music._QUEUE_CURRENT_START["ts"] = 0.0
        music._QUEUE_LAST_START["ts"] = 0.0
        music._QUEUE_WATCHER["thread"] = None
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

    def test_poll_por_defecto_rapido(self):
        self.assertEqual(music._queue_poll_s(), 0.25)
        # Nuevo valor por defecto en rango 1500-2000 ms (antes 400 ms)
        self.assertIn(music.QUEUE_END_MARGIN_MS, (1500, 1800, 2000))

    def test_track_finished_por_margen_fin(self):
        current = str(self.root / "Son of Robot.flac")
        near_end = {"position": 199_700, "duration": 200_000, "state": "playing"}
        mid = {"position": 100_000, "duration": 200_000, "state": "playing"}
        with patch.object(music, "_aimp_running", return_value=True), \
                patch.object(music, "_remote_request", return_value=(True, near_end)), \
                patch.object(music, "_remote_track_path", return_value=None):
            self.assertTrue(music._track_finished(current))
        with patch.object(music, "_aimp_running", return_value=True), \
                patch.object(music, "_remote_request", return_value=(True, mid)), \
                patch.object(music, "_remote_track_path", return_value=None):
            self.assertFalse(music._track_finished(current))

    def test_track_finished_si_aimp_salto_a_otra_pista(self):
        current = str(self.root / "Son of Robot.flac")
        state = {"position": 10_000, "duration": 200_000, "state": "playing"}
        music._QUEUE_LAST_START["ts"] = time.monotonic() - 10
        with patch.object(music, "_aimp_running", return_value=True), \
                patch.object(music, "_remote_request", return_value=(True, state)), \
                patch.object(music, "_remote_track_path", return_value=str(self.root / "Here Comes The Winner.flac")):
            self.assertTrue(music._track_finished(current))

    def test_watcher_avanza_rapido(self):
        os.environ["MUSIC_QUEUE"] = "1"
        os.environ["MUSIC_QUEUE_POLL_S"] = "0.1"
        played = []
        with patch.object(music, "_track_finished", return_value=True), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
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
            time.sleep(0.15)  # deja terminar el watcher dentro del patch
        self.assertEqual(len(played), 1)
        self.assertTrue(played[0].endswith("Here Comes The Winner.flac"))
        self.assertEqual(music.get_queue()["data"]["count"], 0)
        self.assertLessEqual(time.monotonic(), deadline + 0.5)

    def test_track_finished_detecta_reinicio_por_repeat(self):
        """Si la pista salta de cerca-del-final a cerca-del-inicio, se considera terminada."""
        current = str(self.root / "Son of Robot.flac")
        dur = 200_000
        # Primera llamada: posicion cerca del final PERO FUERA del margen (nuevo margen 1800ms)
        # 200000 - 1800 = 198200, usamos 198000 que está FUERA del margen
        near_end = {"position": 198_000, "duration": dur, "state": "playing"}
        # Segunda llamada: posicion cerca del inicio (reinicio por repeat)
        near_start = {"position": 500, "duration": dur, "state": "playing"}
        music._TRACK_LAST_POS.clear()
        with patch.object(music, "_aimp_running", return_value=True), \
                patch.object(music, "_remote_request", side_effect=[(True, near_end), (True, near_start)]), \
                patch.object(music, "_remote_track_path", return_value=None):
            # Primera comprobacion: NO terminada (esta cerca del final pero fuera del margen)
            self.assertFalse(music._track_finished(current))
            # Segunda comprobacion: TERMINADA (salto de final a inicio)
            self.assertTrue(music._track_finished(current))

    def test_watcher_avanza_si_hay_cola_y_pista_se_reinicia(self):
        """Watcher avanza a la siguiente en cola aunque la pista se reinicie (repeat ON)."""
        os.environ["MUSIC_QUEUE"] = "1"
        os.environ["MUSIC_QUEUE_POLL_S"] = "0.1"
        played = []
        current = str(self.root / "Son of Robot.flac")
        dur = 200_000
        # Simulamos secuencia: cerca del final (fuera del margen 1800ms) -> cerca del inicio (reinicio)
        # 200000 - 1800 = 198200, usamos 198000 que está FUERA del margen
        states = [
            {"position": 198_000, "duration": dur, "state": "playing"},  # cerca del final, fuera margen
            {"position": 500, "duration": dur, "state": "playing"},      # reinicio
        ]
        call_idx = {"i": 0}
        def fake_request(method, path, data=None, timeout=1.0):
            if path == "/player/state":
                state = states[call_idx["i"]]
                call_idx["i"] = min(call_idx["i"] + 1, len(states) - 1)
                return True, state
            return False, "no"
        music._TRACK_LAST_POS.clear()
        with patch.object(music, "_aimp_running", return_value=True), \
                patch.object(music, "_remote_request", side_effect=fake_request), \
                patch.object(music, "_remote_track_path", return_value=None), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None):
            with music._QUEUE_LOCK:
                music.PLAY_QUEUE.append({
                    "path": str(self.root / "Here Comes The Winner.flac"),
                    "title": "Here Comes The Winner",
                    "ext": "flac",
                })
            music._CURRENT_SONG["path"] = current
            music._QUEUE_WATCHER["thread"] = None
            music._start_queue_watcher()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and music.get_queue()["data"]["count"] > 0:
                time.sleep(0.02)
            time.sleep(0.15)
        self.assertEqual(len(played), 1)
        self.assertTrue(played[0].endswith("Here Comes The Winner.flac"))
        self.assertEqual(music.get_queue()["data"]["count"], 0)

    def test_cola_fifo_orden_y_primera_cancion(self):
        """La cola es FIFO: la primera encolada es la siguiente en sonar (index 1)."""
        with patch.object(music, "_aimp_now_playing", return_value={"playing": True, "path": None, "position_ms": None}):
            out = music.enqueue_tracks([
                "son of robot",
                "here comes the winner",
            ])
        self.assertTrue(out["ok"], out)
        queue_titles = [e["title"] for e in out["data"]["queue"]]
        # En este test setup, los archivos son "Son of Robot.flac" y "Here Comes The Winner.flac"
        # sin prefijo de artista, entonces el titulo es solo el stem del archivo.
        self.assertEqual(queue_titles, [
            "Son of Robot",
            "Here Comes The Winner",
        ])
        # next_track debe ser la primera encolada
        now = music.get_now_playing()
        self.assertEqual(now["data"]["next_track"], "Son of Robot")
        self.assertEqual(now["data"]["queue_count"], 2)

        # Avanzar una vez: debe reproducir la primera (Son of Robot)
        played = []
        with patch.object(music, "_track_finished", return_value=True), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None):
            nxt = music._queue_advance_once(force=True)
        self.assertIsNotNone(nxt)
        self.assertEqual(nxt["title"], "Son of Robot")
        self.assertEqual(len(played), 1)
        self.assertIn("Son of Robot", played[0])

        # Cola restante: Here Comes The Winner
        remaining = [e["title"] for e in music.get_queue()["data"]["queue"]]
        self.assertEqual(remaining, ["Here Comes The Winner"])

    def test_cola_fifo_dos_elementos_orden_exacto(self):
        """Dos elementos encolados: A suena primero, luego B."""
        with patch.object(music, "_aimp_now_playing", return_value={"playing": True, "path": None, "position_ms": None}):
            out = music.enqueue_tracks(["son of robot", "here comes the winner"])
        self.assertTrue(out["ok"], out)
        queue_titles = [e["title"] for e in out["data"]["queue"]]
        self.assertEqual(queue_titles, ["Son of Robot", "Here Comes The Winner"])

        # Primer avance: debe sonar A (Son of Robot)
        played = []
        with patch.object(music, "_track_finished", return_value=True), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None):
            nxt = music._queue_advance_once(force=True)
        self.assertIsNotNone(nxt)
        self.assertEqual(nxt["title"], "Son of Robot")
        self.assertEqual(len(played), 1)

        # Cola restante: solo B
        remaining = [e["title"] for e in music.get_queue()["data"]["queue"]]
        self.assertEqual(remaining, ["Here Comes The Winner"])

        # Segundo avance: debe sonar B (Here Comes The Winner)
        played.clear()
        with patch.object(music, "_track_finished", return_value=True), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None):
            nxt = music._queue_advance_once(force=True)
        self.assertIsNotNone(nxt)
        self.assertEqual(nxt["title"], "Here Comes The Winner")
        self.assertEqual(len(played), 1)
        self.assertEqual(music.get_queue()["data"]["count"], 0)

    def test_queue_advance_no_consume_si_falla_play(self):
        """Si _play_file falla, el elemento NO se consume de la cola (reintento)."""
        with patch.object(music, "_aimp_now_playing", return_value={"playing": True, "path": None, "position_ms": None}):
            out = music.enqueue_tracks(["son of robot"])
        self.assertTrue(out["ok"])
        self.assertEqual(music.get_queue()["data"]["count"], 1)

        # Simular fallo en _play_file
        with patch.object(music, "_track_finished", return_value=True), \
                patch.object(music, "_play_file", return_value=False), \
                patch.object(music, "record_play", lambda p: None):
            nxt = music._queue_advance_once(force=True)
        self.assertIsNone(nxt)
        # Cola sigue intacta
        self.assertEqual(music.get_queue()["data"]["count"], 1)
        self.assertEqual(music.get_queue()["data"]["queue"][0]["title"], "Son of Robot")

        # Reintento con exito
        played = []
        with patch.object(music, "_track_finished", return_value=True), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None):
            nxt = music._queue_advance_once(force=True)
        self.assertIsNotNone(nxt)
        self.assertEqual(nxt["title"], "Son of Robot")
        self.assertEqual(len(played), 1)
        self.assertEqual(music.get_queue()["data"]["count"], 0)


class SkipWithQueueTest(unittest.TestCase):
    """Saltar pista (music_skip / music.skip) con cola y con repeat activo."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in (
            "Hail The Sun - Falling On Deaf Ears.flac",
            "Hail The Sun - The Fun in Dysfunction.flac",
        ):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"  # sin watcher en tests
        self._index_patch = patch.object(music, "_index_path", return_value=self.root / "index.json")
        self._index_patch.start()
        music.build_index(force=True)
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None
        music._QUEUE_CURRENT_START["path"] = None
        music._QUEUE_WATCHER["thread"] = None
        music._TRACK_LAST_POS.clear()
        music._TRACK_FINISH_COUNTER.clear()

    def tearDown(self):
        os.environ["MUSIC_QUEUE"] = "0"
        self._index_patch.stop()
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None
        music._TRACK_LAST_POS.clear()
        music._TRACK_FINISH_COUNTER.clear()
        for key, old in (("MUSIC_DIR", self._old_dir), ("MUSIC_QUEUE", self._old_queue)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    def _current(self):
        return str(self.root / "Hail The Sun - Falling On Deaf Ears.flac")

    def _next_path(self):
        return str(self.root / "Hail The Sun - The Fun in Dysfunction.flac")

    def _enqueue_next(self):
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.append({
                "path": self._next_path(),
                "title": "Hail The Sun - The Fun in Dysfunction",
                "ext": "flac",
                "retries": 0,
            })

    def _fill_queue(self):
        """Llena la cola con 2 pistas para tests de queue_play."""
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.extend([
                {"path": str(self.root / "Hail The Sun - Falling On Deaf Ears.flac"), "title": "Hail The Sun - Falling On Deaf Ears", "ext": "flac"},
                {"path": str(self.root / "Hail The Sun - The Fun in Dysfunction.flac"), "title": "Hail The Sun - The Fun in Dysfunction", "ext": "flac"},
            ])

    def test_skip_con_cola_reproduce_siguiente_y_consume(self):
        """Con cola, music.skip reproduce la siguiente pista y la consume."""
        current = self._current()
        music._CURRENT_SONG["path"] = current
        self._enqueue_next()
        played, skipped = [], []
        with patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "_disable_repeat", return_value=True) as dr, \
                patch.object(music, "_remote_available", return_value=False), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "record_skip", side_effect=lambda p: skipped.append(p)), \
                patch.object(music, "_record_track_completion", lambda *a, **k: None):
            out = music.skip()
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["via"], "queue")
        self.assertFalse(out["data"]["verified"])
        self.assertEqual(out["data"]["played"], "Hail The Sun - The Fun in Dysfunction")
        self.assertTrue(out["data"]["path"].endswith("The Fun in Dysfunction.flac"))
        self.assertEqual(len(played), 1)
        self.assertTrue(played[0].endswith("The Fun in Dysfunction.flac"))
        self.assertEqual(music.get_queue()["data"]["count"], 0)
        self.assertEqual(skipped, [current])
        dr.assert_called()

    def test_skip_con_cola_devuelve_pista_real_verificada(self):
        """Con remote disponible, skip verifica y devuelve la pista que suena."""
        next_path = self._next_path()
        next_title = "Hail The Sun - The Fun in Dysfunction"
        music._CURRENT_SONG["path"] = self._current()
        self._enqueue_next()
        with patch.object(music, "_play_file", return_value=True), \
                patch.object(music, "_disable_repeat", return_value=True), \
                patch.object(music, "_remote_available", return_value=True), \
                patch.object(music, "_aimp_now_playing", return_value={
                    "playing": True,
                    "path": next_path,
                    "title": next_title,
                    "status": "reproduciendo",
                }), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "record_skip", lambda p: None), \
                patch.object(music, "_record_track_completion", lambda *a, **k: None):
            out = music.skip()
        self.assertTrue(out["ok"], out)
        self.assertTrue(out["data"]["verified"])
        self.assertEqual(out["data"]["path"], next_path)
        self.assertEqual(out["data"]["played"], next_title)
        self.assertEqual(music.get_queue()["data"]["count"], 0)

    def test_skip_con_cola_falla_cambio_devuelve_error_real(self):
        """Si AIMP no cambia de pista, skip devuelve ok=False y NO consume la cola."""
        current_title = "Hail The Sun - Falling On Deaf Ears"
        music._CURRENT_SONG["path"] = self._current()
        self._enqueue_next()
        with patch.object(music, "_play_file", return_value=True), \
                patch.object(music, "_disable_repeat", return_value=True), \
                patch.object(music, "_remote_available", return_value=True), \
                patch.object(music, "_aimp_now_playing", return_value={
                    "playing": True,
                    "path": self._current(),
                    "title": current_title,
                    "status": "reproduciendo",
                }), \
                patch.object(music, "SKIP_VERIFY_TIMEOUT_S", 0.1), \
                patch.object(music, "SKIP_VERIFY_POLL_S", 0.01), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "record_skip", lambda p: None), \
                patch.object(music, "_record_track_completion", lambda *a, **k: None):
            out = music.skip()
        self.assertFalse(out["ok"], out)
        self.assertIn("no cambió", out["error"])
        self.assertEqual(out["data"]["expected"], "Hail The Sun - The Fun in Dysfunction")
        self.assertEqual(out["data"]["actual"], current_title)
        # La pista encolada permanece para reintentar
        self.assertEqual(music.get_queue()["data"]["count"], 1)
        self.assertEqual(
            music.get_queue()["data"]["queue"][0]["title"],
            "Hail The Sun - The Fun in Dysfunction",
        )

    def test_skip_con_cola_y_repeat_activo_desactiva_repeat(self):
        """Con repeat ON en AIMP, saltar debe desactivarlo y avanzar la cola."""
        music._CURRENT_SONG["path"] = self._current()
        self._enqueue_next()
        calls = []

        def fake_remote(method, path, data=None, timeout=2.0):
            calls.append((method, path, data))
            return True, {"ok": True}

        played = []
        with patch.object(music, "_remote_request", side_effect=fake_remote), \
                patch.object(music, "_remote_available", return_value=False), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "record_skip", lambda p: None), \
                patch.object(music, "_record_track_completion", lambda *a, **k: None):
            out = music.skip()
        self.assertTrue(out["ok"], out)
        # Se debió enviar POST /player/repeat con mode=0 (repeat OFF)
        repeat_off = [c for c in calls if c[1] == "/player/repeat" and (c[2] or {}).get("mode") == 0]
        self.assertTrue(repeat_off, "No se desactivó repeat antes de saltar")
        self.assertEqual(len(played), 1)
        self.assertTrue(played[0].endswith("The Fun in Dysfunction.flac"))
        self.assertEqual(music.get_queue()["data"]["count"], 0)

    def test_skip_con_cola_no_repite_track_de_aimp_next(self):
        """Saltar NO debe usar AIMP next cuando hay cola (evita repetir la anterior)."""
        music._CURRENT_SONG["path"] = self._current()
        self._enqueue_next()
        with patch.object(music, "control") as ctrl, \
                patch.object(music, "_play_file", return_value=True), \
                patch.object(music, "_disable_repeat", return_value=True), \
                patch.object(music, "_remote_available", return_value=False), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "record_skip", lambda p: None), \
                patch.object(music, "_record_track_completion", lambda *a, **k: None):
            out = music.skip()
        self.assertTrue(out["ok"], out)
        ctrl.assert_not_called()

    def test_skip_con_cola_falla_play_no_consume(self):
        """Si falla la reproducción de la siguiente, la cola queda intacta."""
        music._CURRENT_SONG["path"] = self._current()
        self._enqueue_next()
        with patch.object(music, "_play_file", return_value=False), \
                patch.object(music, "_disable_repeat", return_value=True), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "record_skip", lambda p: None), \
                patch.object(music, "_record_track_completion", lambda *a, **k: None):
            out = music.skip()
        self.assertFalse(out["ok"])
        self.assertEqual(music.get_queue()["data"]["count"], 1)
        self.assertEqual(
            music.get_queue()["data"]["queue"][0]["title"],
            "Hail The Sun - The Fun in Dysfunction",
        )

    def test_skip_sin_cola_usa_siguiente_de_aimp(self):
        """Sin cola, music.skip pide a AIMP la siguiente (con repeat OFF)."""
        music._CURRENT_SONG["path"] = self._current()
        with patch.object(
                music, "control",
                return_value={"ok": True, "data": {"action": "siguiente", "via": "remote"}, "error": None},
        ) as ctrl, \
                patch.object(music, "_disable_repeat", return_value=True) as dr, \
                patch.object(music, "record_skip", lambda p: None), \
                patch.object(music, "_aimp_now_playing", return_value={"playing": False}):
            out = music.skip()
        self.assertTrue(out["ok"], out)
        ctrl.assert_called_once_with("siguiente")
        dr.assert_called()

    def test_music_skip_tool_delega_en_music_skip(self):
        """La tool music_skip delega en music.skip() (sin duplicar lógica)."""
        sentinel = {"ok": True, "data": {"action": "skip", "via": "queue"}, "error": None}
        with patch.object(music, "skip", return_value=sentinel) as m:
            out = tools.music_skip()
        m.assert_called_once()
        self.assertEqual(out, sentinel)

    def test_music_skip_registrada_en_registry(self):
        """music_skip sigue registrada en TOOL_REGISTRY."""
        self.assertIn("music_skip", tools.TOOL_REGISTRY)
        self.assertTrue(callable(tools.TOOL_REGISTRY["music_skip"]["fn"]))

    # ------------------------------------------------------------------
    # Tests para music_queue_play
    # ------------------------------------------------------------------
    def test_queue_play_index_1_reproduce_primera_encolada(self):
        """queue_play(1) reproduce la primera pista encolada y descarta 0 anteriores."""
        self._fill_queue()  # Queue: [Falling On Deaf Ears, The Fun in Dysfunction]
        played = []
        with patch.object(music, "_track_finished", return_value=True), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "_verify_track_started", return_value=(True, {"path": self.root / "Hail The Sun - Falling On Deaf Ears.flac", "title": "Hail The Sun - Falling On Deaf Ears"})), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "_remote_available", return_value=True):
            out = music.queue_play(1)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["played"], "Hail The Sun - Falling On Deaf Ears")
        self.assertEqual(out["data"]["index"], 1)
        self.assertEqual(out["data"]["discarded_count"], 0)
        self.assertTrue(out["data"]["verified"])
        # Cola debe quedar con lo que quedaba despues del indice 1
        remaining = [e["title"] for e in out["data"]["queue"]]
        self.assertEqual(remaining, ["Hail The Sun - The Fun in Dysfunction"])

    def test_queue_play_index_2_reproduce_segunda_y_descarta_primera(self):
        """queue_play(2) reproduce la segunda pista y descarta la primera."""
        self._fill_queue()  # Queue: [Falling On Deaf Ears, The Fun in Dysfunction]
        played = []
        with patch.object(music, "_track_finished", return_value=True), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "_verify_track_started", return_value=(True, {"path": self.root / "Hail The Sun - The Fun in Dysfunction.flac", "title": "Hail The Sun - The Fun in Dysfunction"})), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "_remote_available", return_value=True):
            out = music.queue_play(2)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["played"], "Hail The Sun - The Fun in Dysfunction")
        self.assertEqual(out["data"]["index"], 2)
        self.assertEqual(out["data"]["discarded_count"], 1)
        # Cola debe quedar vacia (no habia mas despues del indice 2)
        self.assertEqual(out["data"]["count"], 0)

    def test_queue_play_indice_fuera_de_rango_devuelve_error(self):
        """Indice > len(queue) devuelve ok=False con error claro."""
        self._fill_queue()  # Queue: 2 elementos
        out = music.queue_play(3)
        self.assertFalse(out["ok"])
        self.assertIn("fuera de rango", out["error"])
        self.assertEqual(out["data"]["count"], 2)

    def test_queue_play_cola_vacia_devuelve_error(self):
        """Cola vacia devuelve ok=False con error claro."""
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        out = music.queue_play(1)
        self.assertFalse(out["ok"])
        self.assertIn("vacia", out["error"].lower())
        self.assertEqual(out["data"]["count"], 0)

    def test_queue_play_indice_invalido_cero_o_negativo(self):
        """Indice <= 0 devuelve ok=False con error claro."""
        self._fill_queue()
        out = music.queue_play(0)
        self.assertFalse(out["ok"])
        self.assertIn("invalido", out["error"].lower())
        out2 = music.queue_play(-1)
        self.assertFalse(out2["ok"])
        self.assertIn("invalido", out2["error"].lower())

    def test_queue_play_fallo_verificacion_aimp_no_consume_cola(self):
        """Si AIMP no confirma el cambio, la cola queda INTACTA (ok=False)."""
        self._fill_queue()  # Queue: [Falling On Deaf Ears, The Fun in Dysfunction]
        with patch.object(music, "_track_finished", return_value=True), \
                patch.object(music, "_play_file", return_value=True), \
                patch.object(music, "_verify_track_started", return_value=(False, {"path": "otra_cosa.mp3", "title": "Otra Cosa"})), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "_remote_available", return_value=True):
            out = music.queue_play(1)
        self.assertFalse(out["ok"])
        self.assertIn("no cambio", out["error"])
        # Cola debe seguir intacta (2 elementos)
        self.assertEqual(out["data"]["count"], 2)
        self.assertEqual(len(out["data"]["queue"]), 2)

    def test_queue_play_tool_registrada_en_registry(self):
        """music_queue_play registrada en TOOL_REGISTRY con schema correcto."""
        self.assertIn("music_queue_play", tools.TOOL_REGISTRY)
        spec = tools.TOOL_REGISTRY["music_queue_play"]
        self.assertTrue(callable(spec["fn"]))
        self.assertIn("index", spec["schema"]["properties"])
        self.assertEqual(spec["schema"]["properties"]["index"]["minimum"], 1)
        self.assertEqual(spec["schema"]["properties"]["index"]["default"], 1)

    def test_tool_music_queue_play_delega_en_music_queue_play(self):
        """La tool music_queue_play delega en music.queue_play()."""
        sentinel = {"ok": True, "data": {"action": "queue_play", "played": "Test", "index": 1, "discarded_count": 0, "verified": True, "queue": [], "count": 0}, "error": None}
        with patch.object(music, "queue_play", return_value=sentinel) as m:
            out = tools.music_queue_play(index=1)
        m.assert_called_once_with(1)
        self.assertEqual(out, sentinel)


class MusicSearchPhoneticTest(unittest.TestCase):
    """Busqueda tolerante pero con confianza: no devuelve otra cancion del artista."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in (
            "Hail The Sun - The Fun in Dysfunction.flac",
            "Hail The Sun - Missed Injections.flac",
            "Hail The Sun - Falling On Deaf Ears.flac",
        ):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"
        self._index_patch = patch.object(
            music, "_index_path", return_value=self.root / "index.json"
        )
        self._index_patch.start()
        music.build_index(force=True)

    def tearDown(self):
        self._index_patch.stop()
        for key, old in (("MUSIC_DIR", self._old_dir), ("MUSIC_QUEUE", self._old_queue)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    def test_devour_disfunction_elige_el_titulo_correcto(self):
        """'Devour Disfunction' debe puntuar 'The Fun in Dysfunction' por fonetica."""
        res = music.search("Hail The Sun - Devour Disfunction", limit=5)
        self.assertTrue(res, res)
        self.assertEqual(res[0]["title"], "Hail The Sun - The Fun in Dysfunction")
        self.assertNotEqual(res[0]["title"], "Hail The Sun - Missed Injections")

    def test_disfunction_sin_artista_tambien_resuelve(self):
        res = music.search("Devour Disfunction", limit=5)
        self.assertTrue(res, res)
        self.assertEqual(res[0]["title"], "Hail The Sun - The Fun in Dysfunction")

    def test_titulo_exacto_y_parcial(self):
        res = music.search("The Fun in Dysfunction", limit=5)
        self.assertTrue(res, res)
        self.assertEqual(res[0]["title"], "Hail The Sun - The Fun in Dysfunction")

        res2 = music.search("Hail The Sun - Missed Injection", limit=5)
        self.assertTrue(res2, res2)
        self.assertEqual(res2[0]["title"], "Hail The Sun - Missed Injections")

    def test_no_devuelve_otra_del_mismo_artista_si_titulo_no_coincide(self):
        """Artista exacto + titulo inexistente no debe caer en Missed Injections."""
        res = music.search("Hail The Sun - Devour", limit=5)
        self.assertEqual(res, [])


class AlbumSearchTest(unittest.TestCase):
    """Tests para búsqueda/filtrado por álbum."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # Crear estructura con álbumes simulados (usando nombres de archivo con tags simulados)
        for name in (
            "Hail The Sun - The Fun in Dysfunction.flac",
            "Hail The Sun - Missed Injections.flac",
            "Hail The Sun - Falling On Deaf Ears.flac",
            "Dance Gavin Dance - Son of Robot.flac",
            "Dance Gavin Dance - Death of a Strawberry.mp3",
            "Polyphia - Playing God.flac",
        ):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"
        self._index_patch = patch.object(
            music, "_index_path", return_value=self.root / "index.json"
        )
        self._index_patch.start()
        music.build_index(force=True)

    def tearDown(self):
        self._index_patch.stop()
        for key, old in (("MUSIC_DIR", self._old_dir), ("MUSIC_QUEUE", self._old_queue)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    def _mock_album_tags(self, album_map: dict, track_map: dict = None):
        """Helper: parchea mutagen para que devuelva albumes (y pistas) según el mapa.

        album_map: {track_title: album_name}
        track_map: {track_title: track_number}
        """
        track_map = track_map or {}
        # Crear un módulo mock para mutagen
        mock_mutagen = MagicMock()

        def _match(filename):
            for track_title in album_map:
                if track_title in filename or filename in track_title:
                    return track_title
            return None

        def mocked_file(path):
            # Determinar qué track es basado en el nombre del archivo
            filename = Path(path).stem
            matched = _match(filename)
            album_name = album_map.get(matched) if matched else None
            track_num = track_map.get(matched) if matched else None

            mock_audio = MagicMock()

            def _get(key, default=None):
                if key in ("album", "TALB", "©alb") and album_name:
                    return [album_name]
                if key in ("tracknumber", "track", "TRCK", "trkn") and track_num is not None:
                    return [track_num]
                return default

            mock_audio.get = _get
            return mock_audio

        mock_mutagen.File = mocked_file

        # Parchear sys.modules para que al hacer 'import mutagen' en music.py use nuestro mock
        return patch.dict('sys.modules', {'mutagen': mock_mutagen})

    def test_search_sin_album_filtro_funciona(self):
        """Búsqueda normal sin filtro de álbum sigue funcionando."""
        res = music.search("The Fun in Dysfunction", limit=5)
        self.assertTrue(res)
        self.assertEqual(res[0]["title"], "Hail The Sun - The Fun in Dysfunction")

    def test_search_con_album_filtro_coincide(self):
        """Filtrar por álbum existente devuelve solo pistas de ese álbum."""
        album_map = {
            "The Fun in Dysfunction": "Culture Scars",
            "Missed Injections": "Culture Scars",
            "Falling On Deaf Ears": "Wake",
        }
        with self._mock_album_tags(album_map):
            music.build_index(force=True)
            res = music.search("Hail The Sun", limit=10, album="Culture Scars")
            self.assertTrue(res)
            # Solo debe devolver las 2 pistas de "Culture Scars"
            self.assertEqual(len(res), 2)
            titles = [r["title"] for r in res]
            self.assertIn("Hail The Sun - The Fun in Dysfunction", titles)
            self.assertIn("Hail The Sun - Missed Injections", titles)
            self.assertNotIn("Hail The Sun - Falling On Deaf Ears", titles)

    def test_search_con_album_filtro_no_coincide_vacio(self):
        """Filtrar por álbum inexistente cuando las pistas tienen metadata de álbum las descarta."""
        album_map = {
            "The Fun in Dysfunction": "Culture Scars",
            "Missed Injections": "Culture Scars",
            "Falling On Deaf Ears": "Wake",
            "Son of Robot": "Artificial Selection",
            "Death of a Strawberry": "Instant Gratification",
            "Playing God": "Remember That You Will Die",
        }
        with self._mock_album_tags(album_map):
            music.build_index(force=True)
            res = music.search("Hail The Sun", limit=10, album="Album Inexistente")
            self.assertEqual(res, [])

    def test_search_album_parcial_coincide(self):
        """Coincidencia parcial de álbum (tokens) funciona."""
        album_map = {
            "The Fun in Dysfunction": "Culture Scars",
            "Missed Injections": "Culture Scars Vol. 2",
            "Falling On Deaf Ears": "Wake",
        }
        with self._mock_album_tags(album_map):
            music.build_index(force=True)
            res = music.search("Hail The Sun", limit=10, album="Culture Scars")
            self.assertEqual(len(res), 2)

    def test_tool_music_search_incluye_album_en_resultados(self):
        """La tool music_search devuelve campo album en resultados compactos."""
        out = tools.music_search(query="Hail The Sun", limit=5)
        self.assertTrue(out["ok"])
        for r in out["data"]["results"]:
            self.assertIn("album", r)  # Campo presente (puede ser None)
            self.assertIn("title", r)  # Campo de compatibilidad

    def test_search_mixto_con_album_real_es_estricto(self):
        """Con album real en el índice, las pistas SIN tag de album se excluyen."""
        album_map = {
            "Son of Robot": "The Disintegration Field",
        }
        with self._mock_album_tags(album_map):
            music.build_index(force=True)
            # "Filtrar por el album real" debe devolver SOLO la pista etiquetada,
            # no las pistas sin tag (aunque el artista coincida).
            res = music.search("Dance Gavin Dance", limit=10, album="The Disintegration Field")
        titles = [r["title"] for r in res]
        self.assertIn("Dance Gavin Dance - Son of Robot", titles)
        self.assertNotIn("Dance Gavin Dance - Death of a Strawberry", titles)

    def test_album_real_aisla_y_ordena_por_pista(self):
        """Filtrar por album devuelve únicamente sus pistas, ordenadas por track."""
        album_map = {
            "The Fun in Dysfunction": "Culture Scars",
            "Missed Injections": "Culture Scars",
            "Falling On Deaf Ears": "Wake",
            "Son of Robot": "Artificial Selection",
            "Playing God": "Remember That You Will Die",
        }
        track_map = {
            "The Fun in Dysfunction": 5,
            "Missed Injections": 2,
            "Falling On Deaf Ears": 1,
            "Son of Robot": 1,
            "Playing God": 3,
        }
        with self._mock_album_tags(album_map, track_map=track_map):
            music.build_index(force=True)
            res = music.search("Hill the Sun", limit=50, album="culture scars")
        titles = [r["title"] for r in res]
        # Solo las dos pistas del album Culture Scars, ordenadas 2 -> 5.
        self.assertEqual(titles, [
            "Hail The Sun - Missed Injections",
            "Hail The Sun - The Fun in Dysfunction",
        ])

    def test_album_filter_tolerante_typos_sin_tags(self):
        """Filtro por album funciona con typos aunque tracks no tengan tag de album."""
        # Simular tracks de Hail The Sun sin album tags (como en MUSICAPAPA real)
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        for name in (
            "Hail The Sun - Chunker.flac",
            "Hail The Sun - The Story Writes Itself.flac",
            "Hail The Sun - Little Song.flac",
            "Hail The Sun - Tithe.flac",
            "Hail The Sun - Other Track.flac",
        ):
            (root / name).write_bytes(b"\x00" * 16)
        old_dir = os.environ.get("MUSIC_DIR")
        os.environ["MUSIC_DIR"] = str(root)
        index_patch = patch.object(music, "_index_path", return_value=root / "index.json")
        index_patch.start()
        music.build_index(force=True)
        try:
            # Typos en artista y album: "Hill the Sun" / "divine Intertension"
            # Debe encontrar las 4 pistas del "album" (coincidencia por artista tolerante)
            res = music.search("Hill the Sun", limit=50, album="divine Intertension")
            titles = [r["title"] for r in res]
            # Debe encontrar al menos las 4 pistas conocidas
            self.assertGreaterEqual(len(titles), 4)
            for expected in ["Chunker", "The Story Writes Itself", "Little Song", "Tithe"]:
                self.assertTrue(any(expected in t for t in titles), f"Falta {expected} en {titles}")
        finally:
            index_patch.stop()
            if old_dir is None:
                os.environ.pop("MUSIC_DIR", None)
            else:
                os.environ["MUSIC_DIR"] = old_dir
            self.tmp.cleanup()

    def test_album_search_limite_alto_por_defecto(self):
        """music_search con album usa limite alto por defecto (50)."""
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        for i in range(12):
            (root / f"Artist - Track {i}.flac").write_bytes(b"\x00" * 16)
        old_dir = os.environ.get("MUSIC_DIR")
        os.environ["MUSIC_DIR"] = str(root)
        index_patch = patch.object(music, "_index_path", return_value=root / "index.json")
        index_patch.start()
        music.build_index(force=True)
        try:
            # Sin especificar limit, con album debe devolver hasta 50
            out = tools.music_search(query="Artist", album="Album Test")
            self.assertTrue(out["ok"])
            self.assertGreaterEqual(len(out["data"]["results"]), 10)
            # Si pedimos limit=3, debe respetar el limite bajo
            out2 = tools.music_search(query="Artist", album="Album Test", limit=3)
            self.assertEqual(len(out2["data"]["results"]), 3)
        finally:
            index_patch.stop()
            if old_dir is None:
                os.environ.pop("MUSIC_DIR", None)
            else:
                os.environ["MUSIC_DIR"] = old_dir
            self.tmp.cleanup()


class AlbumOnlySearchTest(unittest.TestCase):
    """Busqueda por album sin artista: 'el album X' devuelve el disco completo."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in (
            "Hail The Sun - The Fun in Dysfunction.flac",
            "Hail The Sun - Missed Injections.flac",
            "Hail The Sun - Falling On Deaf Ears.flac",
            "Dance Gavin Dance - Son of Robot.flac",
            "Dance Gavin Dance - Death of a Strawberry.mp3",
            "Polyphia - Playing God.flac",
        ):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"
        self._index_patch = patch.object(
            music, "_index_path", return_value=self.root / "index.json"
        )
        self._index_patch.start()

    def tearDown(self):
        self._index_patch.stop()
        for key, old in (("MUSIC_DIR", self._old_dir), ("MUSIC_QUEUE", self._old_queue)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    _ALBUM = "Meteora"
    _TRACKS = {
        "The Fun in Dysfunction": 3,
        "Missed Injections": 1,
        "Falling On Deaf Ears": 6,
        "Son of Robot": 2,
        "Death of a Strawberry": 5,
        "Playing God": 4,
    }

    def _build_meteora_index(self):
        """Index con las 6 pistas del album Meteora, numeros de pista desordenados."""
        album_map = {t: self._ALBUM for t in self._TRACKS}
        mock_mutagen = MagicMock()

        def mocked_file(path):
            stem = Path(path).stem
            matched = next((t for t in album_map if t in stem), None)
            audio = MagicMock()

            def _get(key, default=None):
                if matched and key in ("album", "TALB", "©alb"):
                    return [album_map[matched]]
                if matched and key in ("tracknumber", "track", "TRCK", "trkn"):
                    return [self._TRACKS[matched]]
                return default

            audio.get = _get
            return audio

        mock_mutagen.File = mocked_file
        with patch.dict("sys.modules", {"mutagen": mock_mutagen}):
            music.build_index(force=True)

    def test_album_sin_query_devuelve_disco_completo_por_pista(self):
        """music.search('', album='Meteora') -> 6 pistas ordenadas 1..6 (no trunca a 5)."""
        self._build_meteora_index()
        res = music.search("", album=self._ALBUM)
        self.assertEqual(len(res), 6, [r.get("title") for r in res])
        self.assertEqual([r.get("track") for r in res], [1, 2, 3, 4, 5, 6])

    def test_query_que_es_un_album_devuelve_disco_completo(self):
        """music.search('Meteora') sin album= detecta el album real y devuelve el disco."""
        self._build_meteora_index()
        res = music.search("Meteora")
        self.assertEqual(len(res), 6, [r.get("title") for r in res])
        self.assertEqual([r.get("track") for r in res], [1, 2, 3, 4, 5, 6])

    def test_album_con_typo_tambien_devuelve_disco(self):
        self._build_meteora_index()
        res = music.search("", album="Metora")
        self.assertEqual(len(res), 6, [r.get("title") for r in res])
        res2 = music.search("Metora")
        self.assertEqual(len(res2), 6, [r.get("title") for r in res2])
        self.assertEqual([r.get("track") for r in res2], [1, 2, 3, 4, 5, 6])

    def test_album_con_artista_mantiene_comportamiento_actual(self):
        """Con artista + album, el tag de album sigue mandando (orden por pista)."""
        self._build_meteora_index()
        res = music.search("Hail The Sun", limit=10, album=self._ALBUM)
        self.assertEqual([r.get("track") for r in res], [1, 2, 3, 4, 5, 6])
        # Un album que no existe en el indice sigue devolviendo vacio.
        self.assertEqual(music.search("Hail The Sun", limit=10, album="Wake"), [])

    def test_titulo_exacto_no_se_confunde_con_album(self):
        """Un titulo que coincide tal cual sigue resolviendo la cancion, no el disco."""
        self._build_meteora_index()
        res = music.search("Playing God")
        self.assertEqual([r["title"] for r in res], ["Polyphia - Playing God"])


class AlbumVoiceTypoTest(unittest.TestCase):
    """Caso real de voz: album 'Culture Scars' con transcripcion imperfecta."""

    _ALBUM = "Culture Scars"
    _TRACKS = {
        "Paranoia": 1,
        "Entertainment Lies": 2,
        "Body Damage": 3,
        "The Fun in Dysfunction": 5,
        "The People That Protect Us": 6,
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for title in self._TRACKS:
            (self.root / f"Hail The Sun - {title}.flac").write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"
        self._index_patch = patch.object(
            music, "_index_path", return_value=self.root / "index.json"
        )
        self._index_patch.start()

        mock_mutagen = MagicMock()

        def mocked_file(path):
            stem = Path(path).stem
            matched = next((t for t in self._TRACKS if t in stem), None)
            audio = MagicMock()

            def _get(key, default=None):
                if matched and key in ("album", "TALB", "©alb"):
                    return [self._ALBUM]
                if matched and key in ("tracknumber", "track", "TRCK", "trkn"):
                    return [self._TRACKS[matched]]
                return default

            audio.get = _get
            return audio

        mock_mutagen.File = mocked_file
        with patch.dict("sys.modules", {"mutagen": mock_mutagen}):
            music.build_index(force=True)

    def tearDown(self):
        self._index_patch.stop()
        for key, old in (("MUSIC_DIR", self._old_dir), ("MUSIC_QUEUE", self._old_queue)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    def test_asr_de_function_encuentra_dysfunction_en_el_album(self):
        """'Hill the Sun defying this function' + album con typo: acierta la pista."""
        for query in (
            "Hill the Sun defying this function",
            "de function de Hill the Sun",
            "Mac de Function de Hail the Sun",
        ):
            res = music.search(query, limit=5, album="Cultur Scars")
            self.assertTrue(res, query)
            self.assertIn("The Fun in Dysfunction", res[0]["title"], (query, [r["title"] for r in res]))

    def test_listar_album_mantiene_orden_de_disco(self):
        """Listar el album (artista + album) sigue en orden de pista, sin reordenar."""
        res = music.search("Hail The Sun", limit=50, album=self._ALBUM)
        self.assertEqual([r.get("track") for r in res], [1, 2, 3, 5, 6])
        self.assertEqual(len(res), 5)


class UnderscoreFileNameTest(unittest.TestCase):
    """Archivos con guiones bajos y plural/singular; rechazo de falsos positivos."""

    _HAIL = "Hail_The_Sun_Doing_the_Same_Thing_and_Expecting_Different_Results.flac"
    _AM = "Arctic Monkeys - Do I Wanna Know.mp3"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / self._HAIL).write_bytes(b"\x00" * 16)
        (self.root / self._AM).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"
        self._index_patch = patch.object(
            music, "_index_path", return_value=self.root / "index.json"
        )
        self._index_patch.start()

        # Album "AM" (corto) en el tema de Arctic Monkeys: reproduce el bug por
        # el que "doing the sAMe things..." devolvia el disco entero de AM.
        mock_mutagen = MagicMock()

        def mocked_file(path):
            stem = Path(path).stem
            audio = MagicMock()

            def _get(key, default=None):
                if "Arctic" in stem and key in ("album", "TALB", "©alb"):
                    return ["AM"]
                if "Arctic" in stem and key in ("tracknumber", "track", "TRCK", "trkn"):
                    return [1]
                if "Hail_The_Sun" in stem and key in ("album", "TALB", "©alb"):
                    return ["Culture Scars"]
                if "Hail_The_Sun" in stem and key in ("tracknumber", "track", "TRCK", "trkn"):
                    return [10]
                return default

            audio.get = _get
            return audio

        mock_mutagen.File = mocked_file
        with patch.dict("sys.modules", {"mutagen": mock_mutagen}):
            music.build_index(force=True)
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()

    def tearDown(self):
        self._index_patch.stop()
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        for key, old in (("MUSIC_DIR", self._old_dir), ("MUSIC_QUEUE", self._old_queue)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    def test_guiones_bajos_y_plural_encuentran_la_pista(self):
        """'things' (plural) debe encontrar el .flac con '_' y 'Thing' singular."""
        res = music.search("doing the same things and expecting different results", limit=5)
        self.assertTrue(res, res)
        title = music._normalize_text(res[0]["title"])
        self.assertIn("doing the same thing", title)
        self.assertIn("hail", title)

    def test_album_corto_am_no_secuestra_la_consulta(self):
        """Un album llamado 'AM' no debe convertir la consulta en 'el album AM'."""
        q = "doing the same things and expecting different results"
        self.assertFalse(music._query_is_album_only(q, music.build_index()))
        titles = [r["title"] for r in music.search(q, limit=50)]
        self.assertFalse(any("Arctic Monkeys" in t for t in titles), titles)

    def test_enqueue_guiones_bajos_encola_la_pista_correcta(self):
        q = "doing the same things and expecting different results"
        with patch.object(music, "_aimp_now_playing", return_value={
            "playing": True, "path": None, "position_ms": None,
        }):
            out = music.enqueue_tracks([q])
        self.assertTrue(out["ok"], out)
        added = [a["title"] for a in out["data"]["added"]]
        self.assertEqual(len(added), 1, added)
        self.assertIn("doing the same thing", music._normalize_text(added[0]))
        self.assertIn("Hail_The_Sun", out["data"]["added"][0]["path"])

    def test_enqueue_consulta_sin_match_no_encola_otra_cancion(self):
        """Consulta larga sin cobertura de titulo: not_found, nada de Arctic Monkeys."""
        with patch.object(music, "_aimp_now_playing", return_value={
            "playing": True, "path": None, "position_ms": None,
        }):
            out = music.enqueue_tracks(["purple elephant dancing in the rain"])
        self.assertFalse(out["ok"], out)
        self.assertEqual(out["data"].get("added", []), [])
        self.assertEqual(out["data"]["not_found"], ["purple elephant dancing in the rain"])
        self.assertEqual(music.get_queue()["data"]["count"], 0)


class ControlQueueSyncTest(unittest.TestCase):
    """control('next') respeta la cola y control('stop') no la avanza sola."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in (
            "Dance Gavin Dance - Son of Robot.flac",
            "Dance Gavin Dance - Carl Barker.flac",
            "Polyphia - Playing God.flac",
            "Dance Gavin Dance - Death of a Strawberry.mp3",
        ):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"
        self._index_patch = patch.object(
            music, "_index_path", return_value=self.root / "index.json"
        )
        self._index_patch.start()
        music.build_index(force=True)
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
            music._PLAY_HISTORY.clear()
        music._CURRENT_SONG["path"] = None
        music._QUEUE_PAUSED["flag"] = False

    def tearDown(self):
        self._index_patch.stop()
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
            music._PLAY_HISTORY.clear()
        music._CURRENT_SONG["path"] = None
        music._QUEUE_PAUSED["flag"] = False
        music._TRACK_LAST_POS.clear()
        music._TRACK_FINISH_COUNTER.clear()
        for key, old in (("MUSIC_DIR", self._old_dir), ("MUSIC_QUEUE", self._old_queue)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    def _queue_two(self):
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.extend([
                {"path": str(self.root / "Polyphia - Playing God.flac"),
                 "title": "Polyphia - Playing God", "ext": "flac", "retries": 0},
                {"path": str(self.root / "Dance Gavin Dance - Son of Robot.flac"),
                 "title": "Dance Gavin Dance - Son of Robot", "ext": "flac", "retries": 0},
            ])

    def test_control_next_con_cola_consume_la_primera(self):
        """'siguiente' con cola reproduce y consume PLAY_QUEUE (no salta en AIMP)."""
        self._queue_two()
        music._CURRENT_SONG["path"] = str(self.root / "Dance Gavin Dance - Carl Barker.flac")
        played = []
        with patch.object(music, "_aimp_now_playing", return_value={"playing": True, "path": None}), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "_remote_available", return_value=False), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "record_skip", lambda p: None), \
                patch.object(music, "_start_queue_watcher", lambda: None), \
                patch.object(music, "_disable_repeat", return_value=True), \
                patch.object(music, "_remote_request") as remote:
            out = music.control("siguiente")
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["action"], "siguiente")
        self.assertEqual(len(played), 1)
        self.assertIn("Playing God", played[0])
        remote.assert_not_called()
        self.assertEqual(
            [e["title"] for e in music.get_queue()["data"]["queue"]],
            ["Dance Gavin Dance - Son of Robot"],
        )

    def test_control_next_sin_cola_delega_en_aimp(self):
        played = []
        with patch.object(music, "_remote_available", return_value=True), \
                patch.object(music, "_remote_request", return_value=(True, {})) as remote, \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True):
            out = music.control("next")
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["via"], "remote")
        self.assertEqual(played, [])
        remote.assert_called_with("POST", "/player/next")

    def test_control_stop_no_avanza_la_cola(self):
        """Tras stop el watcher no debe tomar la parada como fin de pista."""
        self._queue_two()
        music._CURRENT_SONG["path"] = str(self.root / "Dance Gavin Dance - Carl Barker.flac")
        played = []
        with patch.object(music, "_remote_available", return_value=True), \
                patch.object(music, "_remote_request", return_value=(True, {})), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True):
            out = music.control("detener")
            self.assertTrue(out["ok"], out)
            self.assertTrue(out["data"]["queue_paused"])
            # Intentos de avance (watcher) no deben consumir la cola.
            self.assertIsNone(music._queue_advance_once())
            self.assertIsNone(music._queue_advance_once())
        self.assertEqual(played, [])
        self.assertEqual(music.get_queue()["data"]["count"], 2)

    def test_record_play_reactiva_la_cola_tras_stop(self):
        music._QUEUE_PAUSED["flag"] = True
        with patch.object(music, "_save_prefs", lambda d: None), \
                patch.object(music.db, "record_play_start", return_value=None), \
                patch.object(music.db, "update_preference_on_play", lambda *a, **k: None):
            music.record_play(str(self.root / "Polyphia - Playing God.flac"))
        self.assertFalse(music._QUEUE_PAUSED["flag"])


class QueueDedupeTest(unittest.TestCase):
    """Duplicados por artista+titulo normalizado y orden exacto de varios temas."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in (
            "Dance Gavin Dance - Son of Robot.flac",
            "Dance Gavin Dance - Carl Barker.flac",
            "Polyphia - Playing God.flac",
            "Dance Gavin Dance - Death of a Strawberry.mp3",
        ):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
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
        music._QUEUE_PAUSED["flag"] = False

    def tearDown(self):
        self._index_patch.stop()
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None
        music._QUEUE_PAUSED["flag"] = False
        for key, old in (("MUSIC_DIR", self._old_dir), ("MUSIC_QUEUE", self._old_queue)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    def _enqueue(self, queries):
        with patch.object(music, "_aimp_now_playing", return_value={
            "playing": True, "path": None, "position_ms": None,
        }):
            return music.enqueue_tracks(queries)

    def test_duplicado_por_artista_y_titulo_normalizados(self):
        """Mismo artista+titulo con ' - ', '_' y mayusculas no se encola dos veces."""
        first = self._enqueue(["playing god"])
        self.assertEqual(len(first["data"]["added"]), 1)
        second = self._enqueue(["Polyphia - Playing_God"])
        self.assertTrue(second["ok"], second)
        self.assertEqual(second["data"]["added"], [])
        self.assertEqual(len(second["data"]["duplicates"]), 1)
        self.assertEqual(second["data"]["results"][0]["status"], "duplicate")
        self.assertEqual(second["data"]["results"][0]["reason"], "in_queue")
        self.assertEqual(music.get_queue()["data"]["count"], 1)

    def test_mismo_titulo_otro_artista_si_se_encola(self):
        """Mismo titulo con otro artista no es duplicado (comparacion incluye artista)."""
        self._enqueue(["playing god"])
        (self.root / "Otra Banda - Playing God.flac").write_bytes(b"\x00" * 16)
        music.build_index(force=True)
        out = self._enqueue(["Otra Banda - Playing God"])
        self.assertTrue(out["ok"], out)
        self.assertEqual(len(out["data"]["added"]), 1, out["data"])
        self.assertIn("Otra Banda", out["data"]["added"][0]["title"])
        self.assertEqual(music.get_queue()["data"]["count"], 2)

    def test_orden_exacto_de_multiples_pistas(self):
        out = self._enqueue([
            "playing god",
            "son of robot",
            "carl barker",
            "death of a strawberry",
        ])
        self.assertTrue(out["ok"], out)
        self.assertEqual([r["status"] for r in out["data"]["results"]], ["added"] * 4)
        expected = [
            "Polyphia - Playing God",
            "Dance Gavin Dance - Son of Robot",
            "Dance Gavin Dance - Carl Barker",
            "Dance Gavin Dance - Death of a Strawberry",
        ]
        self.assertEqual([e["title"] for e in out["data"]["queue"]], expected)
        self.assertEqual([e["title"] for e in music.PLAY_QUEUE], expected)
        self.assertEqual(out["data"]["duplicates"], [])
        self.assertEqual(out["data"]["not_found"], [])

    def test_reporte_completo_added_duplicate_not_found(self):
        self._enqueue(["playing god"])
        out = self._enqueue([
            "son of robot",
            "playing god",
            "zzzz cancion inexistente",
        ])
        self.assertTrue(out["ok"], out)
        self.assertEqual(
            [r["status"] for r in out["data"]["results"]],
            ["added", "duplicate", "not_found"],
        )
        self.assertEqual([a["title"] for a in out["data"]["added"]],
                         ["Dance Gavin Dance - Son of Robot"])
        self.assertEqual(out["data"]["not_found"], ["zzzz cancion inexistente"])


class IndexCacheTest(unittest.TestCase):
    """El indice se cachea en memoria y solo se relee si cambia mtime/tamano."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in ("A - Uno.flac", "B - Dos.flac"):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        os.environ["MUSIC_DIR"] = str(self.root)
        self._index_patch = patch.object(
            music, "_index_path", return_value=self.root / "index.json"
        )
        self._index_patch.start()
        music._INDEX_CACHE.update({"path": None, "sig": None, "items": None})
        music.build_index(force=True)

    def tearDown(self):
        self._index_patch.stop()
        music._INDEX_CACHE.update({"path": None, "sig": None, "items": None})
        if self._old_dir is None:
            os.environ.pop("MUSIC_DIR", None)
        else:
            os.environ["MUSIC_DIR"] = self._old_dir
        self.tmp.cleanup()

    def test_cache_no_relee_si_no_cambia_el_archivo(self):
        music._INDEX_CACHE.update({"path": None, "sig": None, "items": None})
        with patch.object(music.json, "loads", wraps=json.loads) as m:
            primera = music._load_index()
            segunda = music._load_index()
            self.assertIs(primera, segunda)  # mismo objeto cacheado
            self.assertEqual(m.call_count, 1, "no debe releer sin cambios")
            # Reescribir el indice cambia tamano/mtime: debe releer.
            (self.root / "index.json").write_text(json.dumps(primera), encoding="utf-8")
            tercera = music._load_index()
            self.assertEqual(m.call_count, 2)
        self.assertEqual(len(tercera), len(primera))

    def test_search_usa_cache(self):
        with patch.object(music.json, "loads", wraps=json.loads) as m:
            music.search("uno")
            music.search("dos")
            music.search("uno")
        self.assertEqual(m.call_count, 0, "con cache caliente no debe leer el json")


class PlayLogStatsTest(unittest.TestCase):
    """Log real de escuchas (JSONL) y estadísticas por período."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in (
            "Hail The Sun - Paranoia.flac",
            "Polyphia - Playing God.flac",
        ):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"
        self._index_patch = patch.object(
            music, "_index_path", return_value=self.root / "index.json"
        )
        self._index_patch.start()
        music.build_index(force=True)
        self.log_path = self.root / "music_play_log.jsonl"
        self._log_patch = patch.object(music, "_PLAY_LOG_PATH", self.log_path)
        self._log_patch.start()
        self._old_log_env = os.environ.get("MUSIC_PLAY_LOG")
        os.environ["MUSIC_PLAY_LOG"] = "1"
        music._PLAY_LOG_LAST.update({"path": None, "ts": 0.0})
        self.paranoia = str(self.root / "Hail The Sun - Paranoia.flac")
        self.playing_god = str(self.root / "Polyphia - Playing God.flac")
        self._db_patch = patch.object(music.db, "get_music_stats", return_value={})
        self._db_patch.start()

    def tearDown(self):
        self._db_patch.stop()
        self._log_patch.stop()
        self._index_patch.stop()
        music._PLAY_LOG_LAST.update({"path": None, "ts": 0.0})
        os.environ["MUSIC_PLAY_LOG"] = self._old_log_env if self._old_log_env is not None else "0"
        for key, old in (("MUSIC_DIR", self._old_dir), ("MUSIC_QUEUE", self._old_queue)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    def _ts(self, days_ago: float) -> str:
        return (datetime.now().astimezone() - timedelta(days=days_ago)).isoformat(timespec="seconds")

    def _lines(self):
        if not self.log_path.exists():
            return []
        return [l for l in self.log_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _write_log(self, entries):
        self.log_path.write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
            encoding="utf-8",
        )

    def _entry(self, path, title, artist, album, days_ago):
        return {
            "timestamp": self._ts(days_ago),
            "title": title,
            "artist": artist,
            "album": album,
            "path": path,
        }

    # --- registro ---------------------------------------------------
    def test_log_registra_timestamp_titulo_artista_album_y_path(self):
        self.assertTrue(music._log_play(self.paranoia))
        lines = self._lines()
        self.assertEqual(len(lines), 1)
        entry = json.loads(lines[0])
        self.assertEqual(entry["path"], self.paranoia)
        self.assertEqual(entry["title"], "Paranoia")
        self.assertEqual(entry["artist"], "Hail The Sun")
        self.assertIn("timestamp", entry)
        ts = datetime.fromisoformat(entry["timestamp"])
        self.assertIsNotNone(ts.tzinfo)

    def test_log_no_cuenta_pausas_repetidas_de_la_misma_pista(self):
        self.assertTrue(music._log_play(self.paranoia))
        # Simula una pausa/reanudacion 10 s despues: no debe registrarse otra.
        music._PLAY_LOG_LAST["ts"] = time.monotonic() - 10
        self.assertFalse(music._log_play(self.paranoia))
        self.assertEqual(len(self._lines()), 1)
        # Pasada la ventana de dedupe, una nueva escucha real sí cuenta.
        music._PLAY_LOG_LAST["ts"] = time.monotonic() - (music.PLAY_LOG_DEDUPE_S + 5)
        self.assertTrue(music._log_play(self.paranoia))
        self.assertEqual(len(self._lines()), 2)

    def test_record_play_escribe_en_el_log(self):
        with patch.object(music, "_save_prefs", lambda d: None), \
                patch.object(music.db, "record_play_start", return_value=None), \
                patch.object(music.db, "update_preference_on_play", lambda *a, **k: None):
            music.record_play(self.playing_god)
        entries = [json.loads(l) for l in self._lines()]
        self.assertEqual([e["title"] for e in entries], ["Playing God"])

    # --- estadisticas por periodo -----------------------------------
    def _seed_mixed_log(self):
        self._write_log([
            self._entry(self.paranoia, "Paranoia", "Hail The Sun", "Culture Scars", 2),
            self._entry(self.paranoia, "Paranoia", "Hail The Sun", "Culture Scars", 2),
            self._entry(self.paranoia, "Paranoia", "Hail The Sun", "Culture Scars", 2),
            self._entry(self.playing_god, "Playing God", "Polyphia", "Remember", 10),
            self._entry(self.playing_god, "Playing God", "Polyphia", "Remember", 10),
            self._entry(self.paranoia, "Paranoia", "Hail The Sun", "Culture Scars", 40),
        ])

    def test_stats_week_solo_ultimos_7_dias(self):
        self._seed_mixed_log()
        data = music.music_stats("week")["data"]
        self.assertEqual(data["period"], "week")
        self.assertEqual(data["plays"], 3)
        self.assertEqual(data["top_track"]["title"], "Paranoia")
        self.assertEqual(data["top_track"]["plays"], 3)
        self.assertEqual([s["title"] for s in data["top_songs"]], ["Paranoia"])

    def test_stats_month_incluye_30_dias_y_ordena(self):
        self._seed_mixed_log()
        data = music.music_stats("month")["data"]
        self.assertEqual(data["plays"], 5)  # 3 (2d) + 2 (10d); la de 40d queda fuera
        self.assertEqual(
            [(s["title"], s["plays"]) for s in data["top_songs"]],
            [("Paranoia", 3), ("Playing God", 2)],
        )
        self.assertEqual(data["top_artists"][0], {"artist": "Hail The Sun", "plays": 3})
        self.assertEqual(data["top_albums"][0], {"album": "Culture Scars", "plays": 3})

    def test_stats_all_cuenta_todo_el_historial(self):
        self._seed_mixed_log()
        data = music.music_stats("all")["data"]
        self.assertEqual(data["plays"], 6)
        self.assertEqual(data["top_track"], {
            "title": "Paranoia", "artist": "Hail The Sun",
            "album": "Culture Scars", "plays": 4,
        })
        self.assertEqual(data["unique_tracks"], 2)

    def test_stats_sin_registros_en_el_periodo_lo_indica(self):
        self._seed_mixed_log()
        data = music.music_stats("day")["data"]
        self.assertEqual(data["plays"], 0)
        self.assertIsNone(data["top_track"])
        self.assertEqual(data["top_songs"], [])
        self.assertIn("No hay escuchas", data["message"])

    def test_stats_log_vacio_all(self):
        data = music.music_top("all")["data"]
        self.assertEqual(data["count"], 0)
        self.assertEqual(data["top_songs"], [])
        self.assertIn("no hay escuchas", data["message"].lower())

    def test_music_top_respeta_limit_y_periodo(self):
        self._seed_mixed_log()
        data = music.music_top("month", limit=1)["data"]
        self.assertEqual([s["title"] for s in data["top_songs"]], ["Paranoia"])
        self.assertEqual(data["top_songs"][0]["plays"], 3)
        data_week = music.music_top("week", limit=5)["data"]
        self.assertEqual(data_week["count"], 3)


class ArtistPhoneticTest(unittest.TestCase):
    """Variantes ASR del nombre de artista del índice y cola curada."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in (
            "Hail The Sun - Paranoia.flac",
            "Hail The Sun - Misfire.flac",
            "Hail The Sun - Little Song.flac",
            "Polyphia - Playing God.flac",
            "Dance Gavin Dance - Son of Robot.flac",
        ):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"  # sin watcher real en tests
        self._index_patch = patch.object(
            music, "_index_path", return_value=self.root / "index.json"
        )
        self._index_patch.start()
        music.build_index(force=True)
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
            music._PLAY_HISTORY.clear()
        music._CURRENT_SONG["path"] = None

    def tearDown(self):
        self._index_patch.stop()
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
            music._PLAY_HISTORY.clear()
        music._CURRENT_SONG["path"] = None
        for key, old in (("MUSIC_DIR", self._old_dir), ("MUSIC_QUEUE", self._old_queue)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    def test_variantes_foneticas_resuelven_al_artista_real(self):
        for query in ("Hell the Sun", "Hell the Son", "health", "He alth"):
            res = music.search(query, limit=5)
            self.assertTrue(res, f"{query!r} no resolve")
            self.assertTrue(
                all(it.get("title", "").startswith("Hail The Sun") for it in res),
                f"{query!r} -> {[it.get('title') for it in res]}",
            )

    def test_consulta_sin_match_no_inventa_artista(self):
        self.assertEqual(music.search("zzzz", limit=5), [])
        self.assertEqual(music.search("zzzz cancion inexistente", limit=5), [])

    def test_cola_curada_con_artista_mal_transcrito(self):
        with patch.object(music, "_aimp_now_playing",
                          return_value={"playing": True, "path": None}):
            out = music.enqueue_tracks(
                ["Hell the Sun - Paranoia", "Polyphia - Playing God"]
            )
        self.assertTrue(out["ok"], out)
        self.assertEqual([r["status"] for r in out["data"]["results"]],
                         ["added", "added"])
        self.assertEqual(
            [e["title"] for e in out["data"]["queue"]],
            ["Hail The Sun - Paranoia", "Polyphia - Playing God"],
        )

    def test_cola_por_artista_solo_resuelto(self):
        with patch.object(music, "_aimp_now_playing",
                          return_value={"playing": True, "path": None}):
            out = music.enqueue_tracks(["Hell the Sun"])
        self.assertTrue(out["ok"], out)
        self.assertEqual([r["status"] for r in out["data"]["results"]], ["added"])
        self.assertTrue(out["data"]["added"][0]["title"].startswith("Hail The Sun"))


class SamePathTest(unittest.TestCase):
    """Tests para _same_path() con normalización de rutas."""

    def test_misma_ruta_absoluta(self):
        self.assertTrue(music._same_path("C:\\Music\\a.mp3", "C:\\Music\\a.mp3"))

    def test_distinta_capitalizacion_windows(self):
        # En Windows normcase lower-casea; Path.resolve() en ambos lados también
        self.assertTrue(music._same_path("C:\\MUSIC\\a.mp3", "c:\\music\\a.mp3"))

    def test_barras_distintas(self):
        self.assertTrue(music._same_path("C:\\Music\\a.mp3", "C:/Music/a.mp3"))

    def test_rutas_diferentes(self):
        self.assertFalse(music._same_path("C:\\Music\\a.mp3", "C:\\Music\\b.mp3"))

    def test_fallback_cadenas_invalidas(self):
        # Cadenas vacías/None no deben lanzar excepción ni resolver al CWD
        self.assertFalse(music._same_path("", "x"))
        self.assertFalse(music._same_path("x", ""))
        self.assertFalse(music._same_path(None, "x"))
        self.assertFalse(music._same_path(None, None))
        self.assertFalse(music._same_path("", ""))
        self.assertTrue(music._same_path("a", "a"))


class RestartTest(unittest.TestCase):
    """Tests para restart=True en music.play()."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in ("Son of Robot.flac",):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        os.environ["MUSIC_DIR"] = str(self.root)
        self._index_patch = patch.object(music, "_index_path", return_value=self.root / "index.json")
        self._index_patch.start()
        music.build_index(force=True)
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None
        music._TRACK_LAST_POS.clear()
        music._TRACK_FINISH_COUNTER.clear()

    def tearDown(self):
        self._index_patch.stop()
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None
        music._TRACK_LAST_POS.clear()
        music._TRACK_FINISH_COUNTER.clear()
        if self._old_dir is None:
            os.environ.pop("MUSIC_DIR", None)
        else:
            os.environ["MUSIC_DIR"] = self._old_dir
        self.tmp.cleanup()

    def test_restart_true_forza_stop_y_play(self):
        """restart=True: stop + play aunque ya esté sonando."""
        played, stopped = [], []
        with patch.object(music, "control", side_effect=lambda a: stopped.append(a) or {"ok": True}), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "_queue_enabled", return_value=False), \
                patch.object(music, "_aimp_now_playing", return_value={
                    "playing": True, "status": "reproduciendo",
                    "path": str(self.root / "Son of Robot.flac"),
                    "title": "Son of Robot", "artist": None, "position_ms": 50000,
                }):
            out = music.play("son of robot", restart=True)
        self.assertTrue(out["ok"], out)
        self.assertIn("stop", stopped)
        self.assertEqual(len(played), 1)

    def test_restart_false_no_forza_reinicio(self):
        """restart=False (default): ya sonando -> already_playing, sin stop/play."""
        played, stopped = [], []
        with patch.object(music, "control", side_effect=lambda a: stopped.append(a) or {"ok": True}), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "_queue_enabled", return_value=False), \
                patch.object(music, "_aimp_now_playing", return_value={
                    "playing": True, "status": "reproduciendo",
                    "path": str(self.root / "Son of Robot.flac"),
                    "title": "Son of Robot", "artist": None, "position_ms": 50000,
                }):
            out = music.play("son of robot")
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["status"], "already_playing")
        self.assertEqual(played, [])
        self.assertEqual(stopped, [])

    def test_restart_string_false_no_reinicia(self):
        """restart='false' (string) se coacciona a False: no reinicia."""
        played, stopped = [], []
        with patch.object(music, "control", side_effect=lambda a: stopped.append(a) or {"ok": True}), \
                patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "_queue_enabled", return_value=False), \
                patch.object(music, "_aimp_now_playing", return_value={
                    "playing": True, "status": "reproduciendo",
                    "path": str(self.root / "Son of Robot.flac"),
                    "title": "Son of Robot", "artist": None, "position_ms": 50000,
                }):
            out = music.play("son of robot", restart="false")
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["status"], "already_playing")
        self.assertEqual(played, [])
        self.assertEqual(stopped, [])

    def test_as_bool_coacciona_cadenas(self):
        self.assertFalse(music._as_bool("false"))
        self.assertFalse(music._as_bool("0"))
        self.assertFalse(music._as_bool("off"))
        self.assertTrue(music._as_bool("true"))
        self.assertTrue(music._as_bool("1"))
        self.assertTrue(music._as_bool(True))

    def test_restart_limpia_tracking_de_pista(self):
        """restart=True limpia _TRACK_LAST_POS/_TRACK_FINISH_COUNTER (anterior y objetivo)."""
        target = str(self.root / "Son of Robot.flac")
        previous = str(self.root / "Otra - Pista.flac")
        music._CURRENT_SONG["path"] = previous
        music._TRACK_LAST_POS[previous] = 198_000
        music._TRACK_FINISH_COUNTER[previous] = {"sustained": 2, "positions": [198_000]}
        music._TRACK_LAST_POS[target] = 199_000
        music._TRACK_FINISH_COUNTER[target] = {"sustained": 2, "positions": [199_000]}
        with patch.object(music, "control", return_value={"ok": True}), \
                patch.object(music, "_play_file", return_value=True), \
                patch.object(music, "record_play", lambda p: None), \
                patch.object(music, "_queue_enabled", return_value=False), \
                patch.object(music, "_aimp_now_playing", return_value={
                    "playing": True, "status": "reproduciendo",
                    "path": previous, "title": "Otra - Pista", "artist": None,
                    "position_ms": 50000,
                }):
            out = music.play("son of robot", restart=True)
        self.assertTrue(out["ok"], out)
        self.assertNotIn(previous, music._TRACK_LAST_POS)
        self.assertNotIn(previous, music._TRACK_FINISH_COUNTER)
        self.assertNotIn(target, music._TRACK_LAST_POS)
        self.assertNotIn(target, music._TRACK_FINISH_COUNTER)


class MutagenFallbackTest(unittest.TestCase):
    """build_index tolera archivos corruptos / mutagen fallando sin romper."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "Corrupt.mp3").write_bytes(b"not a real mp3")
        (self.root / "NoTags.flac").write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        os.environ["MUSIC_DIR"] = str(self.root)
        self._index_patch = patch.object(music, "_index_path", return_value=self.root / "index.json")
        self._index_patch.start()

    def tearDown(self):
        self._index_patch.stop()
        if self._old_dir is None:
            os.environ.pop("MUSIC_DIR", None)
        else:
            os.environ["MUSIC_DIR"] = self._old_dir
        self.tmp.cleanup()

    def test_build_index_con_mutagen_malformado_no_explode(self):
        mock_mutagen = MagicMock()
        # Simular mutagen.File lanzando excepción (archivo corrupto)
        mock_mutagen.File = MagicMock(side_effect=Exception("corrupt"))
        with patch.dict("sys.modules", {"mutagen": mock_mutagen}):
            items = music.build_index(force=True)
        self.assertEqual(len(items), 2)
        # Fallback al nombre del archivo (stem)
        titles = {it["title"] for it in items}
        self.assertIn("Corrupt", titles)
        self.assertIn("NoTags", titles)

    def test_build_index_con_mutagen_sin_tags(self):
        mock_mutagen = MagicMock()
        audio = MagicMock()
        audio.get = MagicMock(return_value=None)
        mock_mutagen.File = MagicMock(return_value=audio)
        with patch.dict("sys.modules", {"mutagen": mock_mutagen}):
            items = music.build_index(force=True)
        self.assertEqual(len(items), 2)
        for it in items:
            self.assertIsNone(it["artist"])
            self.assertIsNone(it["album"])


class ArtistInQueryTest(unittest.TestCase):
    """Consultas con el artista embebido ('... de Dance Gavin Dance')."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in (
            "Dance Gavin Dance - Son of Robot.flac",
            "Dance Gavin Dance - Carl Barker.flac",
            "Dance Gavin Dance - Young Robot.flac",
            "Young Robot   Dance Gavin Dance.m4a",
        ):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"
        self._index_patch = patch.object(music, "_index_path", return_value=self.root / "index.json")
        self._index_patch.start()
        music.build_index(force=True)
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None

    def tearDown(self):
        self._index_patch.stop()
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None
        for key, old in (("MUSIC_DIR", self._old_dir), ("MUSIC_QUEUE", self._old_queue)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    def test_son_of_a_robot_resuelve_son_of_robot(self):
        res = music.search("Son of a robot de Dance Gavin Dance", limit=3)
        self.assertTrue(res, res)
        self.assertEqual(res[0]["title"], "Dance Gavin Dance - Son of Robot")

    def test_car_bomber_resuelve_carl_barker_y_no_young_robot(self):
        res = music.search("Car Bomber de Dance Gavin Dance", limit=5)
        self.assertTrue(res, res)
        titles = [r["title"] for r in res]
        self.assertEqual(res[0]["title"], "Dance Gavin Dance - Carl Barker")
        self.assertNotIn("Young Robot   Dance Gavin Dance", titles)

    def test_busqueda_no_confunde_titulo_parcial_con_otra_cancion(self):
        """'Son of a robot' no debe devolver 'Young Robot' como acierto."""
        res = music.search("Son of a robot", limit=5)
        titles = [r["title"] for r in res]
        self.assertTrue(res, res)
        self.assertEqual(res[0]["title"], "Dance Gavin Dance - Son of Robot")
        self.assertFalse(any("Young Robot" in t for t in titles), titles)
        # "Car Bomber" sin artista tampoco debe caer en Young Robot.
        self.assertFalse(
            any("Young Robot" in r["title"] for r in music.search("Car Bomber", limit=5))
        )

    def test_enqueue_usa_titulos_correctos_sin_duplicados(self):
        with patch.object(music, "_aimp_now_playing", return_value={"playing": True, "path": None, "position_ms": None}):
            out = music.enqueue_tracks([
                "Son of a robot de Dance Gavin Dance",
                "Car Bomber de Dance Gavin Dance",
            ])
        self.assertTrue(out["ok"], out)
        titles = [e["title"] for e in out["data"]["queue"]]
        self.assertEqual(titles, [
            "Dance Gavin Dance - Son of Robot",
            "Dance Gavin Dance - Carl Barker",
        ])
        self.assertEqual(out["data"]["duplicates"], [])
        self.assertEqual(out["data"]["not_found"], [])

    def test_enqueue_no_duplica_pista_ya_en_cola(self):
        with patch.object(music, "_aimp_now_playing", return_value={"playing": True, "path": None, "position_ms": None}):
            first = music.enqueue_tracks(["Son of a robot de Dance Gavin Dance"])
            second = music.enqueue_tracks(["Son of a robot de Dance Gavin Dance"])
        self.assertTrue(first["ok"], first)
        self.assertTrue(second["ok"], second)
        self.assertEqual(second["data"]["added"], [])
        self.assertEqual(len(second["data"]["duplicates"]), 1)
        result = second["data"]["results"][0]
        self.assertEqual(result["status"], "duplicate")
        self.assertEqual(result["reason"], "in_queue")
        self.assertEqual(music.get_queue()["data"]["count"], 1)

    def test_enqueue_omite_pista_que_esta_sonando(self):
        """Una pista que ya suena no se vuelve a insertar en la cola."""
        path = str(self.root / "Dance Gavin Dance - Son of Robot.flac")
        with patch.object(music, "_aimp_now_playing", return_value={
            "playing": True, "status": "reproduciendo", "path": path, "position_ms": 30000,
        }):
            out = music.enqueue_tracks(["Son of a robot de Dance Gavin Dance"])
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["added"], [])
        self.assertEqual(out["data"]["results"][0]["status"], "duplicate")
        self.assertEqual(out["data"]["results"][0]["reason"], "playing")
        self.assertEqual(music.get_queue()["data"]["count"], 0)

    def test_enqueue_reporta_estado_por_consulta(self):
        """La respuesta distingue añadida, duplicada/omitida y no encontrada."""
        with patch.object(music, "_aimp_now_playing", return_value={"playing": True, "path": None, "position_ms": None}):
            music.enqueue_tracks(["Son of a robot de Dance Gavin Dance"])
            out = music.enqueue_tracks([
                "Son of a robot de Dance Gavin Dance",
                "Car Bomber de Dance Gavin Dance",
                "cancion inexistente xyz",
            ])
        self.assertTrue(out["ok"], out)
        statuses = [r["status"] for r in out["data"]["results"]]
        self.assertEqual(statuses, ["duplicate", "added", "not_found"])
        self.assertEqual(out["data"]["not_found"], ["cancion inexistente xyz"])

    def test_enqueue_deduplica_dentro_del_mismo_lote(self):
        with patch.object(music, "_aimp_now_playing", return_value={"playing": True, "path": None, "position_ms": None}):
            out = music.enqueue_tracks([
                "Car Bomber de Dance Gavin Dance",
                "Car Bomber de Dance Gavin Dance",
            ])
        self.assertTrue(out["ok"], out)
        self.assertEqual(len(out["data"]["added"]), 1)
        self.assertEqual(len(out["data"]["duplicates"]), 1)
        self.assertEqual(music.get_queue()["data"]["count"], 1)


class PreviousTest(unittest.TestCase):
    """Tests para control('previous') usando historial de cola y delegando a AIMP."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name in (
            "Dance Gavin Dance - Son of Robot.flac",
            "Dance Gavin Dance - Death of a Strawberry.mp3",
            "Polyphia - Playing God.flac",
            "Willowcrest - Buddy Rich.flac",
        ):
            (self.root / name).write_bytes(b"\x00" * 16)
        self._old_dir = os.environ.get("MUSIC_DIR")
        self._old_queue = os.environ.get("MUSIC_QUEUE")
        os.environ["MUSIC_DIR"] = str(self.root)
        os.environ["MUSIC_QUEUE"] = "0"
        self._index_patch = patch.object(music, "_index_path", return_value=self.root / "index.json")
        self._index_patch.start()
        music.build_index(force=True)
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
        music._CURRENT_SONG["path"] = None
        music._QUEUE_CURRENT_START["path"] = None
        music._QUEUE_WATCHER["thread"] = None
        with music._QUEUE_LOCK:
            music._PLAY_HISTORY.clear()

    def tearDown(self):
        self._index_patch.stop()
        with music._QUEUE_LOCK:
            music.PLAY_QUEUE.clear()
            music._PLAY_HISTORY.clear()
        music._CURRENT_SONG["path"] = None
        music._CURRENT_SONG["title"] = None
        music._QUEUE_CURRENT_START["path"] = None
        music._QUEUE_CURRENT_START["ts"] = 0.0
        music._QUEUE_LAST_START["ts"] = 0.0
        music._QUEUE_WATCHER["thread"] = None
        music._TRACK_LAST_POS.clear()
        music._TRACK_FINISH_COUNTER.clear()
        for key, old in (("MUSIC_DIR", self._old_dir), ("MUSIC_QUEUE", self._old_queue)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self.tmp.cleanup()

    def _enqueue(self, names):
        with music._QUEUE_LOCK:
            for name in names:
                path = str(self.root / name)
                music.PLAY_QUEUE.append({"path": path, "title": name.replace(".flac", "").replace(".mp3", ""), "ext": Path(path).suffix.lstrip("."), "retries": 0})

    def test_previous_con_historial_tras_skip(self):
        """previous tras skip usa el historial y pone la actual al frente de la cola."""
        # Estado inicial: Son of Robot sonando, cola con 2 pistas
        music._CURRENT_SONG["path"] = str(self.root / "Dance Gavin Dance - Son of Robot.flac")
        self._enqueue([
            "Dance Gavin Dance - Death of a Strawberry.mp3",
            "Polyphia - Playing God.flac",
        ])

        # Skip a la siguiente (Death of a Strawberry) -> entra al historial
        played = []
        with patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "_disable_repeat", return_value=True), \
                patch.object(music, "_remote_available", return_value=False), \
                patch.object(music, "record_skip", lambda p: None), \
                patch.object(music, "_record_track_completion", lambda *a, **k: None):
            out = music.skip()
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["played"], "Dance Gavin Dance - Death of a Strawberry")
        # skip() llama a record_play que actualiza _CURRENT_SONG; como no mockeamos
        # record_play en este test, el estado interno se actualiza correctamente.

        # Ahora current = Death of a Strawberry, historial = [Son of Robot]
        # previous debe volver a Son of Robot y poner Death of a Strawberry al frente de la cola
        with patch.object(music, "_play_file", return_value=True), \
                patch.object(music, "_disable_repeat", return_value=True):
            out = music.control("previous")
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["via"], "history")
        self.assertEqual(out["data"]["played"], "Dance Gavin Dance - Son of Robot")
        # Cola: Death of a Strawberry (actual) al frente, luego Polyphia
        queue = [e["title"] for e in music.get_queue()["data"]["queue"]]
        self.assertEqual(queue, ["Dance Gavin Dance - Death of a Strawberry", "Polyphia - Playing God"])

    def test_previous_sin_historial_delega_a_aimp(self):
        """Sin historial en la cola, previous delega a AIMP WebControl."""
        # Sin historial ni cola
        with patch.object(music, "_remote_available", return_value=True), \
                patch.object(music, "_remote_request", return_value=(True, {"ok": True})) as mock_req, \
                patch.object(music, "_aimp_now_playing", return_value={
                    "playing": True, "path": str(self.root / "Willowcrest - Buddy Rich.flac"),
                    "title": "Willowcrest - Buddy Rich", "status": "reproduciendo"
                }):
            out = music.control("previous")
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["via"], "remote")
        mock_req.assert_called_with("POST", "/player/previous")

    def test_previous_alias_anterior(self):
        """Alias 'anterior' funciona igual que 'previous'."""
        music._CURRENT_SONG["path"] = str(self.root / "Dance Gavin Dance - Son of Robot.flac")
        self._enqueue(["Polyphia - Playing God.flac"])
        played = []
        with patch.object(music, "_play_file", side_effect=lambda p: played.append(p) or True), \
                patch.object(music, "_disable_repeat", return_value=True), \
                patch.object(music, "_remote_available", return_value=False), \
                patch.object(music, "record_skip", lambda p: None), \
                patch.object(music, "_record_track_completion", lambda *a, **k: None):
            music.skip()
        with patch.object(music, "_play_file", return_value=True), \
                patch.object(music, "_disable_repeat", return_value=True):
            out = music.control("anterior")
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["data"]["via"], "history")


if __name__ == "__main__":
    unittest.main()
