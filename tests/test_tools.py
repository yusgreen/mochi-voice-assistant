"""Tests para tools.py usando unittest stdlib."""
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import config
import tools
import memory


class ToolsTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmpdir.name) / "data"
        self.workspace_dir = Path(self.tmpdir.name) / "workspace"
        self.memory_json = self.data_dir / "memory.json"
        self.apps_json = self.data_dir / "apps.json"

        # Apps whitelist de prueba
        test_apps = {
            "bloc de notas": {
                "alias": ["bloc", "notepad"],
                "cmd": "notepad.exe",
                "args": [],
                "path_required": False,
                "notes": ""
            },
            "edge": {
                "alias": ["edge", "microsoft edge"],
                "cmd": "msedge.exe",
                "args": [],
                "path_required": False,
                "notes": ""
            }
        }
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.apps_json.write_text(json.dumps(test_apps, ensure_ascii=False), encoding="utf-8")
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

        # Monkeypatch config
        self._orig_data_dir = config.DATA_DIR
        self._orig_workspace_dir = config.WORKSPACE_DIR
        self._orig_apps_json = config.APPS_JSON
        config.DATA_DIR = self.data_dir
        config.WORKSPACE_DIR = self.workspace_dir
        config.APPS_JSON = self.apps_json
        config.MEMORY_JSON = self.memory_json

        # Reset memory state
        memory.save({"user": {"name": None}, "history": [], "notes": []})

        logging.disable(logging.CRITICAL)

    def tearDown(self):
        config.DATA_DIR = self._orig_data_dir
        config.WORKSPACE_DIR = self._orig_workspace_dir
        config.APPS_JSON = self._orig_apps_json
        self.tmpdir.cleanup()
        logging.disable(logging.NOTSET)

    # open_app tests
    @patch("tools.subprocess.Popen")
    def test_open_app_whitelisted(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        result = tools.open_app("bloc")
        self.assertTrue(result["ok"])
        mock_run.assert_called_once()
        args, kwargs = mock_run.call_args
        self.assertEqual(args[0], ["notepad.exe"])
        self.assertFalse(kwargs.get("shell", True))

    @patch("tools.subprocess.Popen")
    def test_open_app_alias_case_insensitive(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        result = tools.open_app("BLOC")
        self.assertTrue(result["ok"])
        result2 = tools.open_app("Notepad")
        self.assertTrue(result2["ok"])

    def test_open_app_not_in_whitelist(self):
        result = tools.open_app("app_inexistente")
        self.assertFalse(result["ok"])
        self.assertIn("whitelist", result["error"])

    def test_open_app_unknown_alias_not_opened(self):
        result = tools.open_app("wasa")
        self.assertFalse(result["ok"])

    @patch("tools.subprocess.Popen")
    def test_open_app_store_uses_explorer(self, mock_popen):
        mock_popen.return_value = MagicMock(returncode=0)
        store_apps = {
            "whatsapp": {
                "alias": ["whatsapp"],
                "app_id": "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App",
                "cmd": "explorer.exe",
                "args": []
            }
        }
        self.apps_json.write_text(json.dumps(store_apps, ensure_ascii=False), encoding="utf-8")
        result = tools.open_app("whatsapp")
        self.assertTrue(result["ok"])
        mock_popen.assert_called_once_with(
            ["explorer.exe", "shell:AppsFolder\\5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"],
            shell=False,
        )

    @patch("tools.subprocess.Popen")
    def test_open_app_file_not_found(self, mock_run):
        mock_run.side_effect = FileNotFoundError("not found")
        result = tools.open_app("bloc")
        self.assertFalse(result["ok"])
        self.assertIn("ejecutable", result["error"].lower())

    @patch("tools.subprocess.Popen")
    def test_open_app_nonblocking(self, mock_popen):
        result = tools.open_app("bloc")
        self.assertTrue(result["ok"])
        mock_popen.assert_called_once()

    # list_apps
    def test_list_apps(self):
        result = tools.list_apps()
        self.assertTrue(result["ok"])
        self.assertIn("bloc", result["data"])
        self.assertIn("edge", result["data"])

    # create_file sandbox tests
    def test_create_file_inside_sandbox(self):
        result = tools.create_file("subdir/archivo.txt", "hola")
        self.assertTrue(result["ok"])
        target = self.workspace_dir / "subdir" / "archivo.txt"
        self.assertTrue(target.exists())
        self.assertEqual(target.read_text(encoding="utf-8"), "hola")

    def test_create_file_traversal_dotdot(self):
        result = tools.create_file("../evil.txt", "x")
        self.assertFalse(result["ok"])
        self.assertTrue(("sandbox" in result["error"].lower()) or ("permitida" in result["error"].lower()))

    def test_create_file_traversal_absolute(self):
        result = tools.create_file("C:\\Windows\\x.txt", "x")
        self.assertFalse(result["ok"])
        self.assertTrue(("sandbox" in result["error"].lower()) or ("permitida" in result["error"].lower()))

    def test_create_file_traversal_multiple(self):
        result = tools.create_file("../../etc/passwd", "x")
        self.assertFalse(result["ok"])
        self.assertTrue(("sandbox" in result["error"].lower()) or ("permitida" in result["error"].lower()))

    # read_file
    def test_read_file_outside_sandbox(self):
        result = tools.read_file("../evil.txt")
        self.assertFalse(result["ok"])

    def test_read_file_not_exists(self):
        result = tools.read_file("noexiste.txt")
        self.assertFalse(result["ok"])
        self.assertIn("existe", result["error"].lower())

    # delete_file
    def test_delete_file_not_exists(self):
        result = tools.delete_file("noexiste.txt")
        self.assertFalse(result["ok"])
        self.assertIn("existe", result["error"].lower())

    # list_files
    def test_list_files_returns_relative(self):
        (self.workspace_dir / "a.txt").write_text("a", encoding="utf-8")
        (self.workspace_dir / "sub").mkdir(parents=True, exist_ok=True)
        (self.workspace_dir / "sub" / "b.txt").write_text("b", encoding="utf-8")
        result = tools.list_files()
        self.assertTrue(result["ok"])
        paths = [f["path"] for f in result["data"]]
        self.assertIn("a.txt", paths)
        self.assertIn("sub/b.txt", paths)
        # Verificar que no son absolutas
        for p in paths:
            self.assertFalse(os.path.isabs(p))

    # time/date format
    def test_get_time_format(self):
        result = tools.get_time()
        self.assertTrue(result["ok"])
        self.assertRegex(result["data"]["time"], r"^\d{2}:\d{2}:\d{2}$")

    def test_get_date_format(self):
        result = tools.get_date()
        self.assertTrue(result["ok"])
        self.assertRegex(result["data"]["date"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertIn(result["data"]["weekday"],
                      ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"])

    # notes delegation
    def test_add_note_delegates(self):
        result = tools.add_note("test nota")
        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["texto"], "test nota")

    def test_delete_note_sensitive(self):
        # Añadir nota via memory
        note = memory.add_note("para borrar")
        result = tools.delete_note(note["id"])
        self.assertTrue(result["ok"])
        # Verificar que ya no está
        notes = memory.list_notes()
        self.assertEqual(len(notes), 0)

    # Contract validation: all tools return {ok, data, error}
    def test_all_tools_return_contract(self):
        skip = {"youtube_auth", "youtube_my_playlists", "youtube_playlist_items",
                "browser_action", "system_power", "system_volume", "window_action",
                "window_target", "close_tab_by_title", "close_tabs_except",
                "close_tabs", "open_tab", "open_file", "inspect_file",
                "read_document", "edit_document", "run_script"}
        for name, reg in tools.TOOL_REGISTRY.items():
            if name in skip:
                continue
            fn = reg["fn"]
            # Llamar con args mínimos para verificar estructura (puede fallar por args, pero contrato debe existir)
            try:
                # Intentar llamar con args por defecto
                if name == "open_app":
                    with patch("tools.subprocess.run") as mock_run2:
                        mock_run2.return_value = MagicMock(returncode=0)
                        res = fn("bloc")
                elif name == "create_file":
                    res = fn("test.txt", "x")
                elif name == "read_file":
                    res = fn("test.txt")
                elif name == "delete_file":
                    res = fn("test.txt")
                elif name == "add_note":
                    res = fn("x")
                elif name == "search_notes":
                    res = fn("x")
                elif name == "delete_note":
                    res = fn("x")
                elif name == "set_user_name":
                    res = fn("x")
                else:
                    res = fn()
                self.assertIsInstance(res, dict, f"{name}: no es dict")
                self.assertIn("ok", res, f"{name}: falta ok")
                self.assertIn("data", res, f"{name}: falta data")
                self.assertIn("error", res, f"{name}: falta error")
                if res["ok"]:
                    self.assertIsNone(res["error"], f"{name}: ok pero error no None")
                else:
                    self.assertIsNotNone(res["error"], f"{name}: not ok pero error None")
                    self.assertIsNone(res["data"], f"{name}: not ok pero data no None")
            except TypeError:
                # Si la firma requiere args que no dimos, saltar (ya testeamos arriba)
                pass

    def test_registry_has_13_tools(self):
        self.assertEqual(len(tools.TOOL_REGISTRY), 53)
        expected = {
            "open_app", "list_apps", "create_file", "read_file", "delete_file",
            "list_files", "add_note", "list_notes", "search_notes", "delete_note",
            "get_time", "get_date", "set_user_name", "search_files", "youtube_search", "youtube_auth", "youtube_my_playlists", "youtube_playlist_items", "open_file", "close_app", "inspect_file", "run_script", "read_document", "edit_document", "system_power", "system_volume", "window_action", "window_target", "close_tab_by_title", "close_tabs_except", "close_tabs", "open_tab", "browser_action", "append_file",
            "music_search", "music_play", "music_control", "music_rebuild_index", "music_recommend",
            "music_like", "music_dislike", "music_favorites", "music_current", "music_skip", "music_reset_prefs", "music_seek",
            "music_volume", "music_track_info",
            "playlist_create", "playlist_add", "playlist_list", "playlist_play", "playlist_delete"
        }
        self.assertEqual(set(tools.TOOL_REGISTRY.keys()), expected)

    def test_sensitive_tools(self):
        sensitive = [k for k, v in tools.TOOL_REGISTRY.items() if v["sensitive"]]
        self.assertEqual(set(sensitive), {"create_file", "delete_file", "delete_note", "close_app", "run_script", "edit_document", "system_power", "window_action", "window_target", "close_tab_by_title", "close_tabs_except", "close_tabs", "browser_action", "append_file"})

    def test_schemas_valid(self):
        for name, reg in tools.TOOL_REGISTRY.items():
            schema = reg["schema"]
            self.assertEqual(schema.get("type"), "object")
            self.assertIn("properties", schema)
            # required puede faltar si no hay propiedades requeridas
            if "required" in schema:
                self.assertIsInstance(schema["required"], list)
            # Máximo 8 propiedades
            self.assertLessEqual(len(schema.get("properties", {})), 8)
            # required puede ser vacío si todos los parámetros son opcionales


    def test_sandbox_create_file_escape_etc_passwd(self):
        result = tools.create_file("../../etc/passwd", "x")
        self.assertFalse(result["ok"])
        self.assertTrue(("sandbox" in result["error"].lower()) or ("permitida" in result["error"].lower()))

    def test_sandbox_create_file_absolute_evil(self):
        result = tools.create_file("C:\\Windows\\evil.txt", "x")
        self.assertFalse(result["ok"])
        self.assertTrue(("sandbox" in result["error"].lower()) or ("permitida" in result["error"].lower()))

    def test_sandbox_create_file_empty_path(self):
        result = tools.create_file("", "x")
        self.assertFalse(result["ok"])
        self.assertTrue(("sandbox" in result["error"].lower()) or ("permitida" in result["error"].lower()) or ("vac" in result["error"].lower()))

    def test_sandbox_create_file_home(self):
        result = tools.create_file("~/evil.txt", "x")
        self.assertFalse(result["ok"])
        self.assertTrue(("sandbox" in result["error"].lower()) or ("permitida" in result["error"].lower()))

    def test_sandbox_read_file_escape(self):
        result = tools.read_file("../secret.txt")
        self.assertFalse(result["ok"])
        self.assertTrue(("sandbox" in result["error"].lower()) or ("permitida" in result["error"].lower()))

    def test_sandbox_delete_file_absolute(self):
        result = tools.delete_file("C:\\Windows\\system32\\x")
        self.assertFalse(result["ok"])
        self.assertTrue(("sandbox" in result["error"].lower()) or ("permitida" in result["error"].lower()))

    def test_create_file_nested_ok(self):
        result = tools.create_file("sub/dir/file.txt", "x")
        self.assertTrue(result["ok"])
        self.assertTrue((self.workspace_dir / "sub" / "dir" / "file.txt").exists())

    def test_create_file_subdir_dotdot_ok(self):
        result = tools.create_file("sub/../ok.txt", "x")
        self.assertTrue(result["ok"])
        self.assertTrue((self.workspace_dir / "ok.txt").exists())

    def test_create_file_subdir_dotdot_escape(self):
        result = tools.create_file("sub/../../evil.txt", "x")
        self.assertFalse(result["ok"])
        self.assertTrue(("sandbox" in result["error"].lower()) or ("permitida" in result["error"].lower()))


if __name__ == "__main__":
    unittest.main()