"""Tests de la cola de reproduccion musical (PLAY_QUEUE).

Cubre: resolucion de multiples canciones en MUSICAPAPA, orden de la cola,
avance automatico al terminar la pista, limpieza y tools del registro.
"""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import music
import tools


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

    def _mock_album_tags(self, album_map: dict):
        """Helper: parchea mutagen para que devuelva albumes según el mapa {track_title: album_name}."""
        # Crear un módulo mock para mutagen
        mock_mutagen = MagicMock()
        
        def mocked_file(path):
            # Determinar qué track es basado en el nombre del archivo
            filename = Path(path).stem
            # Buscar en el mapa por coincidencia parcial en el título
            album_name = None
            for track_title, alb in album_map.items():
                if track_title in filename or filename in track_title:
                    album_name = alb
                    break
            
            mock_audio = MagicMock()
            if album_name:
                mock_audio.get = lambda key, default=None: (
                    [album_name] if key in ("album", "TALB", "©alb") else default
                )
            else:
                mock_audio.get = lambda key, default=None: default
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
        """Filtrar por álbum inexistente devuelve lista vacía."""
        album_map = {
            "The Fun in Dysfunction": "Culture Scars",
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


if __name__ == "__main__":
    unittest.main()
