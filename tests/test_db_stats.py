"""Tests para la persistencia SQLite y las nuevas herramientas: stats, favoritos, agenda."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import db
import music
import tools
import agenda


class DBInitTest(unittest.TestCase):
    """Verifica que la BD se inicializa correctamente."""

    def setUp(self):
        # Usar BD temporal
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self._old_db_path = db.DB_PATH
        db.DB_PATH = Path(self.tmp.name)
        db.reset_shared_conn()
        db.init_db()

    def tearDown(self):
        db.reset_shared_conn()
        db.DB_PATH = self._old_db_path
        try:
            os.unlink(self.tmp.name)
        except OSError:
            pass

    def test_tablas_creadas(self):
        with db._tx() as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            names = {r["name"] for r in tables}
            self.assertIn("music_plays", names)
            self.assertIn("music_preferences", names)
            self.assertIn("agenda_items", names)

    def test_wal_mode(self):
        with db._tx() as conn:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(mode.upper(), "WAL")


class MusicStatsTest(unittest.TestCase):
    """Tests de estadísticas musicales (music_plays)."""

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self._old_db_path = db.DB_PATH
        db.DB_PATH = Path(self.tmp.name)
        db.reset_shared_conn()
        db.init_db()

    def tearDown(self):
        db.reset_shared_conn()
        db.DB_PATH = self._old_db_path
        try:
            os.unlink(self.tmp.name)
        except OSError:
            pass

    def test_record_play_start_y_update(self):
        play_id = db.record_play_start("/fake/song.flac", title="Test Song", artist="Test Artist")
        self.assertIsInstance(play_id, int)
        db.record_play_update(play_id, listened_ms=5000, completed=False)
        db.record_play_update(play_id, listened_ms=180000, completed=True)

        with db._tx() as conn:
            row = conn.execute("SELECT * FROM music_plays WHERE id = ?", (play_id,)).fetchone()
            self.assertEqual(row["path"], "/fake/song.flac")
            self.assertEqual(row["title"], "Test Song")
            self.assertEqual(row["artist"], "Test Artist")
            self.assertEqual(row["listened_ms"], 180000)
            self.assertEqual(row["completed"], 1)

    def test_update_preference_on_play(self):
        db.update_preference_on_play("/fake/song1.flac", title="Song 1", artist="Artist 1")
        db.update_preference_on_play("/fake/song1.flac")  # segunda vez

        with db._tx() as conn:
            row = conn.execute("SELECT * FROM music_preferences WHERE path = ?", ("/fake/song1.flac",)).fetchone()
            self.assertEqual(row["play_count"], 2)
            self.assertEqual(row["title"], "Song 1")
            self.assertEqual(row["artist"], "Artist 1")

    def test_update_preference_on_skip(self):
        db.update_preference_on_play("/fake/song.flac")
        db.update_preference_on_skip("/fake/song.flac")

        with db._tx() as conn:
            row = conn.execute("SELECT * FROM music_preferences WHERE path = ?", ("/fake/song.flac",)).fetchone()
            self.assertEqual(row["play_count"], 1)
            self.assertEqual(row["skip_count"], 1)

    def test_toggle_favorite(self):
        db.toggle_favorite("/fake/song.flac", favorite=True)
        with db._tx() as conn:
            row = conn.execute("SELECT favorite FROM music_preferences WHERE path = ?", ("/fake/song.flac",)).fetchone()
            self.assertEqual(row["favorite"], 1)

        db.toggle_favorite("/fake/song.flac", favorite=False)
        with db._tx() as conn:
            row = conn.execute("SELECT favorite FROM music_preferences WHERE path = ?", ("/fake/song.flac",)).fetchone()
            self.assertEqual(row["favorite"], 0)

    def test_get_favorites(self):
        db.update_preference_on_play("/fake/fav1.flac", title="Fav 1")
        db.toggle_favorite("/fake/fav1.flac", favorite=True)
        db.update_preference_on_play("/fake/fav2.flac", title="Fav 2")
        db.toggle_favorite("/fake/fav2.flac", favorite=True)
        db.update_preference_on_play("/fake/nofav.flac", title="No Fav")

        favs = db.get_favorites()
        self.assertEqual(len(favs), 2)
        paths = {f["path"] for f in favs}
        self.assertEqual(paths, {"/fake/fav1.flac", "/fake/fav2.flac"})

    def test_score_tracks_for_favorite_play(self):
        # Canción con muchos plays y favorita
        db.update_preference_on_play("/fake/temazo.flac", title="Temazo")
        for _ in range(10):
            db.update_preference_on_play("/fake/temazo.flac")
        db.toggle_favorite("/fake/temazo.flac", favorite=True)

        # Canción con pocos plays y skips
        db.update_preference_on_play("/fake/skipper.flac", title="Skipper")
        db.update_preference_on_skip("/fake/skipper.flac")
        db.update_preference_on_skip("/fake/skipper.flac")

        scored = db.score_tracks_for_favorite_play()
        self.assertGreater(len(scored), 0)
        # El temazo debe tener score más alto
        top = scored[0]
        self.assertEqual(top["path"], "/fake/temazo.flac")
        self.assertGreater(top["score"], 0)

    def test_get_music_stats_periods(self):
        now = db._now_utc_ms()
        # Insertar plays en diferentes momentos
        with db._tx() as conn:
            conn.execute(
                "INSERT INTO music_plays (path, title, artist, started_at, listened_ms, completed) VALUES (?, ?, ?, ?, ?, ?)",
                ("/fake/a.flac", "A", "Art", now - 3600_000, 180_000, 1),  # hace 1h
            )
            conn.execute(
                "INSERT INTO music_plays (path, title, artist, started_at, listened_ms, completed) VALUES (?, ?, ?, ?, ?, ?)",
                ("/fake/b.flac", "B", "Art", now - 86400_000, 120_000, 1),  # hace 1 día
            )
            conn.execute(
                "INSERT INTO music_plays (path, title, artist, started_at, listened_ms, completed) VALUES (?, ?, ?, ?, ?, ?)",
                ("/fake/c.flac", "C", "Art2", now - 172800_000, 200_000, 0),  # hace 2 días
            )

        # today (últimas 24h en zona Lima)
        stats_today = db.get_music_stats("today")
        self.assertEqual(stats_today["period"], "today")
        self.assertGreater(stats_today["total_listened_ms"], 0)

        # week
        stats_week = db.get_music_stats("week")
        self.assertEqual(stats_week["period"], "week")

        # month
        stats_month = db.get_music_stats("month")
        self.assertEqual(stats_month["period"], "month")

        # all
        stats_all = db.get_music_stats("all")
        self.assertEqual(stats_all["period"], "all")
        self.assertEqual(stats_all["total_listened_ms"], 500_000)


class AgendaTest(unittest.TestCase):
    """Tests de agenda/pendientes."""

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self._old_db_path = db.DB_PATH
        db.DB_PATH = Path(self.tmp.name)
        db.reset_shared_conn()
        db.init_db()

    def tearDown(self):
        db.reset_shared_conn()
        db.DB_PATH = self._old_db_path
        try:
            os.unlink(self.tmp.name)
        except OSError:
            pass

    def test_agenda_add_y_list(self):
        r = agenda.agenda_add("Comprar leche", due="mañana")
        self.assertTrue(r["ok"])
        self.assertIn("id", r["data"])

        r = agenda.agenda_list()
        self.assertTrue(r["ok"])
        self.assertEqual(len(r["data"]), 1)
        self.assertEqual(r["data"][0]["text"], "Comprar leche")
        self.assertIsNotNone(r["data"][0]["due_ts"])

    def test_agenda_add_sin_fecha(self):
        r = agenda.agenda_add("Tarea sin fecha")
        self.assertTrue(r["ok"])
        r = agenda.agenda_list()
        self.assertEqual(len(r["data"]), 1)
        self.assertIsNone(r["data"][0]["due_ts"])

    def test_agenda_complete(self):
        agenda.agenda_add("Tarea 1")
        agenda.agenda_add("Tarea 2")
        items = agenda.agenda_list()["data"]
        id1 = items[0]["id"]

        r = agenda.agenda_complete(id1)
        self.assertTrue(r["ok"])

        # Por defecto agenda_list solo muestra incompletas
        items = agenda.agenda_list()["data"]
        self.assertEqual(len(items), 1)  # solo la tarea 2

        # Con include_completed=True se ven todas
        items_all = agenda.agenda_list(include_completed=True)["data"]
        self.assertEqual(len(items_all), 2)
        completed = [i for i in items_all if i["completed"] == 1]
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["id"], id1)

    def test_agenda_delete(self):
        agenda.agenda_add("Para borrar")
        items = agenda.agenda_list()["data"]
        id1 = items[0]["id"]

        r = agenda.agenda_delete(id1)
        self.assertTrue(r["ok"])

        items = agenda.agenda_list()["data"]
        self.assertEqual(len(items), 0)

    def test_parse_relative_dates(self):
        # Probar parsing de fechas relativas via agenda_add
        r = agenda.agenda_add("Hoy", due="hoy")
        self.assertTrue(r["ok"])
        self.assertIsNotNone(r["data"]["due_ts"])

        r = agenda.agenda_add("Mañana", due="mañana")
        self.assertTrue(r["ok"])
        self.assertIsNotNone(r["data"]["due_ts"])

        r = agenda.agenda_add("Lunes", due="lunes")
        self.assertTrue(r["ok"])
        self.assertIsNotNone(r["data"]["due_ts"])

        r = agenda.agenda_add("ISO", due="2025-12-25")
        self.assertTrue(r["ok"])
        self.assertIsNotNone(r["data"]["due_ts"])


class ToolsIntegrationTest(unittest.TestCase):
    """Tests de integración de las herramientas en TOOL_REGISTRY."""

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self._old_db_path = db.DB_PATH
        db.DB_PATH = Path(self.tmp.name)
        db.reset_shared_conn()
        db.init_db()

    def tearDown(self):
        db.reset_shared_conn()
        db.DB_PATH = self._old_db_path
        try:
            os.unlink(self.tmp.name)
        except OSError:
            pass

    def test_music_stats_tool(self):
        # Insertar datos de prueba
        db.update_preference_on_play("/fake/song.flac", title="Song", artist="Artist")
        for _ in range(5):
            db.update_preference_on_play("/fake/song.flac")
        with db._tx() as conn:
            conn.execute(
                "INSERT INTO music_plays (path, title, artist, started_at, listened_ms, completed) VALUES (?, ?, ?, ?, ?, ?)",
                ("/fake/song.flac", "Song", "Artist", db._now_utc_ms() - 3600_000, 180_000, 1),
            )

        result = tools.music_stats(period="today")
        self.assertTrue(result["ok"])
        self.assertIn("total_listened_ms", result["data"])
        self.assertIn("top_tracks", result["data"])

    def test_music_play_favorite_tool(self):
        db.update_preference_on_play("/fake/fav.flac", title="Fav Song")
        for _ in range(10):
            db.update_preference_on_play("/fake/fav.flac")
        db.toggle_favorite("/fake/fav.flac", favorite=True)

        # Mock _play_file para no lanzar AIMP real
        with patch.object(music, "_play_file", return_value=True):
            result = tools.music_play_favorite(limit=5)
        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["path"], "/fake/fav.flac")

    def test_agenda_tools(self):
        r = tools.agenda_add("Test tarea", due="hoy")
        self.assertTrue(r["ok"])
        item_id = r["data"]["id"]

        r = tools.agenda_list()
        self.assertTrue(r["ok"])
        self.assertEqual(len(r["data"]), 1)

        r = tools.agenda_complete(item_id)
        self.assertTrue(r["ok"])

        r = tools.agenda_list(include_completed=True)
        self.assertTrue(r["ok"])
        self.assertEqual(r["data"][0]["completed"], 1)

        r = tools.agenda_delete(item_id)
        self.assertTrue(r["ok"])

        r = tools.agenda_list()
        self.assertTrue(r["ok"])
        self.assertEqual(len(r["data"]), 0)

    def test_tools_en_registro(self):
        for name in ("music_stats", "music_play_favorite", "agenda_add", "agenda_list", "agenda_complete", "agenda_delete"):
            self.assertIn(name, tools.TOOL_REGISTRY, f"Falta {name} en TOOL_REGISTRY")


if __name__ == "__main__":
    unittest.main()