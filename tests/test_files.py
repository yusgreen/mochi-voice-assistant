import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
import tools


class FileSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        (self.root / "tarea.txt").write_text("a", encoding="utf-8")
        (self.root / "tarea5.docx").write_text("b", encoding="utf-8")
        (self.root / "notas.txt").write_text("c", encoding="utf-8")
        os.environ["FILE_SEARCH_ROOTS"] = str(self.root)

    def tearDown(self):
        self.tmpdir.cleanup()
        os.environ.pop("FILE_SEARCH_ROOTS", None)

    def test_search_finds_matches(self):
        res = tools.search_files("tarea", root=str(self.root))
        self.assertTrue(res["ok"])
        names = [f["name"] for f in res["data"]["files"]]
        self.assertIn("tarea.txt", names)
        self.assertIn("tarea5.docx", names)

    def test_search_no_match(self):
        res = tools.search_files("zzzzz")
        self.assertTrue(res["ok"])
        self.assertEqual(res["data"]["count"], 0)

    def test_search_empty_query(self):
        res = tools.search_files("")
        self.assertFalse(res["ok"])

    def test_path_traversal_blocked(self):
        res = tools.open_file("C:\\Windows\\System32\\notepad.exe")
        self.assertFalse(res["ok"])

    def test_open_file_allowed(self):
        target = self.root / "tarea.txt"
        with patch("os.startfile") as mock_start:
            res = tools.open_file(str(target))
        self.assertTrue(res["ok"])
        mock_start.assert_called_once()

    def test_inspect_text_file(self):
        target = self.root / "tarea.txt"
        res = tools.inspect_file(str(target))
        self.assertTrue(res["ok"])
        self.assertEqual(res["data"]["format"], "text")

    def test_read_document_text(self):
        target = self.root / "tarea.txt"
        res = tools.read_document(str(target))
        self.assertTrue(res["ok"])
        self.assertIn("chars", res["data"])

    def test_edit_document_replace(self):
        target = self.root / "tarea.txt"
        target.write_text("hola mundo", encoding="utf-8")
        res = tools.edit_document(str(target), "replace", old="mundo", new="Pipo")
        self.assertTrue(res["ok"])
        self.assertEqual(target.read_text(encoding="utf-8"), "hola Pipo")


if __name__ == "__main__":
    unittest.main()