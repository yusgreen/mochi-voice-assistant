"""Tests para memory.py usando unittest stdlib."""
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path

import config
import memory


class MemoryTests(unittest.TestCase):
    def setUp(self):
        # Controlar env para deterministicidad (env > config)
        os.environ["HISTORY_WINDOW"] = "20"
        os.environ["MAX_TOOL_ITERATIONS"] = "5"
        os.environ["MAX_ITERATIONS"] = "5"

        self.tmpdir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmpdir.name) / "data"
        self.memory_json = self.data_dir / "memory.json"
        self.workspace_dir = Path(self.tmpdir.name) / "workspace"

        self._orig_data_dir = config.DATA_DIR
        self._orig_memory_json = config.MEMORY_JSON
        self._orig_workspace_dir = config.WORKSPACE_DIR
        config.DATA_DIR = self.data_dir
        config.MEMORY_JSON = self.memory_json
        config.WORKSPACE_DIR = self.workspace_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)

        logging.disable(logging.CRITICAL)

    def tearDown(self):
        config.DATA_DIR = self._orig_data_dir
        config.MEMORY_JSON = self._orig_memory_json
        config.WORKSPACE_DIR = self._orig_workspace_dir
        self.tmpdir.cleanup()
        logging.disable(logging.NOTSET)
        os.environ.pop("HISTORY_WINDOW", None)
        os.environ.pop("MAX_TOOL_ITERATIONS", None)
        os.environ.pop("MAX_ITERATIONS", None)

    def test_load_default_when_missing(self):
        data = memory.load()
        self.assertEqual(data["user"]["name"], None)
        self.assertEqual(data["history"], [])
        self.assertEqual(data["notes"], [])

    def test_load_corrupt_returns_default(self):
        self.memory_json.write_text("{not valid json", encoding="utf-8")
        data = memory.load()
        self.assertEqual(data["user"]["name"], None)
        self.assertEqual(data["history"], [])
        self.assertEqual(data["notes"], [])

    def test_save_atomic_no_tmp_left(self):
        data = {"user": {"name": "Test"}, "history": [], "notes": []}
        memory.save(data)
        self.assertTrue(self.memory_json.exists())
        tmps = list(self.data_dir.glob("*.tmp"))
        self.assertEqual(len(tmps), 0)
        loaded = memory.load()
        self.assertEqual(loaded["user"]["name"], "Test")

    def test_save_cierra_fd_antes_de_replace(self):
        import json as _json
        from unittest.mock import patch

        self.memory_json.write_text(
            _json.dumps({"user": {"name": "OLD"}, "history": [], "notes": []}),
            encoding="utf-8",
        )
        with patch("os.replace") as mock_replace:
            mock_replace.side_effect = PermissionError("denied")
            with self.assertRaises(PermissionError):
                memory.save({"user": {"name": "NEW"}, "history": [], "notes": []})
            mock_replace.assert_called_once()
        tmps = list(self.data_dir.glob("*.tmp"))
        self.assertEqual(len(tmps), 0)
        self.assertEqual(memory.load()["user"]["name"], "OLD")

    def test_append_history_and_truncate_25_to_20(self):
        for i in range(25):
            memory.append_history("user", f"u{i}")
            memory.append_history("assistant", f"a{i}")
        hist = memory.get_history()
        self.assertEqual(len(hist), 40)
        self.assertEqual(hist[0]["content"], "u5")
        self.assertEqual(hist[1]["content"], "a5")

    def test_append_history_preserves_orphan_user(self):
        for i in range(20):
            memory.append_history("user", f"u{i}")
            memory.append_history("assistant", f"a{i}")
        memory.append_history("user", "orphan")
        hist = memory.get_history()
        self.assertEqual(len(hist), 41)
        self.assertEqual(hist[-1]["content"], "orphan")
        self.assertEqual(hist[-1]["role"], "user")

    def test_truncate_never_leaves_assistant_first(self):
        data = memory.load()
        for i in range(21):
            data["history"].append({"role": "user", "content": f"u{i}"})
            data["history"].append({"role": "assistant", "content": f"a{i}"})
        memory.save(data)
        hist = memory.get_history()
        self.assertEqual(hist[0]["role"], "user")

    def test_notes_crud(self):
        note = memory.add_note("comprar leche")
        self.assertIn("id", note)
        self.assertEqual(note["texto"], "comprar leche")
        notes = memory.list_notes()
        self.assertEqual(len(notes), 1)
        found = memory.search_notes("leche")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["texto"], "comprar leche")
        found2 = memory.search_notes("LECHE")
        self.assertEqual(len(found2), 1)
        found3 = memory.search_notes("compr")
        self.assertEqual(len(found3), 1)
        ok = memory.delete_note(note["id"])
        self.assertTrue(ok)
        self.assertEqual(len(memory.list_notes()), 0)
        ok2 = memory.delete_note("noexiste")
        self.assertFalse(ok2)

    def test_search_notes_empty_query(self):
        memory.add_note("test")
        self.assertEqual(memory.search_notes(""), [])
        self.assertEqual(memory.search_notes(None), [])

    def test_set_user_name_strips(self):
        memory.set_user_name("  Ana  ")
        self.assertEqual(memory.get_user_name(), "Ana")

    def test_set_user_name_empty_raises(self):
        with self.assertRaises(ValueError):
            memory.set_user_name("")
        with self.assertRaises(ValueError):
            memory.set_user_name("   ")

    def test_add_note_empty_raises(self):
        with self.assertRaises(ValueError):
            memory.add_note("")
        with self.assertRaises(ValueError):
            memory.add_note("   ")

    def test_history_window_configurable(self):
        os.environ["HISTORY_WINDOW"] = "5"
        for i in range(10):
            memory.append_history("user", f"u{i}")
            memory.append_history("assistant", f"a{i}")
        hist = memory.get_history()
        self.assertEqual(len(hist), 10)
        self.assertEqual(hist[0]["content"], "u5")


if __name__ == "__main__":
    unittest.main()
