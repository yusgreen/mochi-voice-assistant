import os
import tempfile
import time
import unittest
import urllib.parse
from pathlib import Path
from unittest.mock import patch, MagicMock

import agent
import config
import memory
from tools import TOOL_REGISTRY


def _resp(content=None, tool_calls=None, ok=True, finish="stop"):
    return {"ok": ok, "content": content, "tool_calls": tool_calls,
            "finish_reason": finish, "error": None, "usage": None}


class FastPathsTests(unittest.TestCase):
    def setUp(self):
        os.environ["HISTORY_WINDOW"] = "20"
        os.environ["MAX_TOOL_ITERATIONS"] = "5"
        os.environ["MAX_ITERATIONS"] = "5"
        os.environ["FAST_PATHS"] = "1"

        self.tmpdir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmpdir.name) / "data"
        self.memory_json = self.data_dir / "memory.json"
        self.workspace_dir = Path(self.tmpdir.name) / "workspace"
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self._orig_data_dir = config.DATA_DIR
        self._orig_memory_json = config.MEMORY_JSON
        self._orig_workspace_dir = config.WORKSPACE_DIR
        config.DATA_DIR = self.data_dir
        config.MEMORY_JSON = self.memory_json
        config.WORKSPACE_DIR = self.workspace_dir
        memory.save({"user": {"name": None}, "history": [], "notes": []})

    def tearDown(self):
        config.DATA_DIR = self._orig_data_dir
        config.MEMORY_JSON = self._orig_memory_json
        config.WORKSPACE_DIR = self._orig_workspace_dir
        self.tmpdir.cleanup()
        for k in ("HISTORY_WINDOW", "MAX_TOOL_ITERATIONS", "MAX_ITERATIONS", "FAST_PATHS",
                  "BROWSER_AUTOMATION", "SYSTEM_POWER"):
            os.environ.pop(k, None)

    def test_fast_open_no_llm(self):
        with patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("abre el bloc de notas")
        self.assertIn("Abriendo", out)
        mock_chat.assert_not_called()

    def test_fast_open_blog_de_notas(self):
        with patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("ahora necesito que abras el blog de notas")
        self.assertIn("Abriendo", out)
        mock_chat.assert_not_called()

    def test_fast_open_espero_que_abras_youtube(self):
        with patch.dict(os.environ, {"BROWSER_AUTOMATION": "1"}), \
                patch("agent._find_app", return_value={"cmd": "x", "args": []}), \
                patch("agent._cdp_available", return_value=True):
            fake_ba = MagicMock(return_value={"ok": True, "data": "Navegado", "error": None})
            with patch.dict(agent.TOOL_REGISTRY, {"browser_action": {"fn": fake_ba, "sensitive": True, "schema": {}}}), \
                    patch("agent.llm.chat") as mock_chat:
                out = agent.procesar("Espero que abras youtube.")
        self.assertEqual(out, "Abriendo youtube.")
        fake_ba.assert_called_once_with(action="navigate", url="https://www.youtube.com")
        mock_chat.assert_not_called()

    def test_fast_open_quiero_que_abras_bloc_de_notas(self):
        fake = MagicMock(return_value={"ok": True, "data": None, "error": None})
        with patch.dict(agent.TOOL_REGISTRY, {"open_app": {"fn": fake, "sensitive": False, "schema": {}}}), \
                patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("quiero que abras el bloc de notas")
        self.assertEqual(out, "Abriendo bloc de notas.")
        fake.assert_called_once_with(name="bloc de notas")
        mock_chat.assert_not_called()

    def test_fast_open_por_favor_whatsapp(self):
        fake = MagicMock(return_value={"ok": True, "data": None, "error": None})
        with patch.dict(agent.TOOL_REGISTRY, {"open_app": {"fn": fake, "sensitive": False, "schema": {}}}), \
                patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("por favor abre whatsapp")
        self.assertEqual(out, "Abriendo whatsapp.")
        fake.assert_called_once_with(name="whatsapp")
        mock_chat.assert_not_called()

    def test_fast_open_mochi_youtube(self):
        with patch.dict(os.environ, {"BROWSER_AUTOMATION": "1"}), \
                patch("agent._find_app", return_value={"cmd": "x", "args": []}), \
                patch("agent._cdp_available", return_value=True):
            fake_ba = MagicMock(return_value={"ok": True, "data": "Navegado", "error": None})
            with patch.dict(agent.TOOL_REGISTRY, {"browser_action": {"fn": fake_ba, "sensitive": True, "schema": {}}}), \
                    patch("agent.llm.chat") as mock_chat:
                out = agent.procesar("Mochi, abre youtube")
        self.assertEqual(out, "Abriendo youtube.")
        fake_ba.assert_called_once_with(action="navigate", url="https://www.youtube.com")
        mock_chat.assert_not_called()

    def test_get_time_one_llm_call(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.side_effect = [
                _resp(content=None, tool_calls=[{"id": "t1", "name": "get_time", "arguments": "{}"}]),
            ]
            out = agent.procesar("qué hora es")
        # direct response, only one LLM call
        self.assertEqual(mock_chat.call_count, 1)
        self.assertIn("Son las", out)

    def test_get_date_direct(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.side_effect = [
                _resp(content=None, tool_calls=[{"id": "t1", "name": "get_date", "arguments": "{}"}]),
            ]
            out = agent.procesar("qué día es")
        self.assertEqual(mock_chat.call_count, 1)
        self.assertIn("Hoy es", out)

    def test_fast_power_ignores_video(self):
        os.environ["SYSTEM_POWER"] = "1"
        self.assertIsNone(agent._fast_power("reinicia el video"))
        self.assertIsNone(agent._fast_power("apaga el video"))
        self.assertEqual(agent._fast_power("reinicia")[0], "restart")

    def test_fast_video_requires_browser_automation(self):
        os.environ["BROWSER_AUTOMATION"] = "0"
        self.assertIsNone(agent._fast_video("pausa el video"))
        os.environ["BROWSER_AUTOMATION"] = "1"
        self.assertEqual(agent._fast_video("pausa la música"), None)

    def test_fast_video_pause_no_llm(self):
        os.environ["BROWSER_AUTOMATION"] = "1"
        fake = MagicMock(return_value={"ok": True, "data": {"accion": "pausar"}})
        with patch.dict(agent.TOOL_REGISTRY, {"browser_action": {"fn": fake, "sensitive": True, "schema": {}}}), \
                patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("pausa el video")
        self.assertEqual(out, "Video pausado.")
        fake.assert_called_once()
        mock_chat.assert_not_called()

    def test_fast_system_volume_no_llm(self):
        fake = MagicMock(return_value={"ok": True, "data": "Volumen subido (5 pasos, ~10%).", "error": None})
        with patch.dict(agent.TOOL_REGISTRY, {"system_volume": {"fn": fake, "sensitive": False, "schema": {}}}), \
                patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("sube el volumen")
        self.assertIn("Volumen subido", out)
        fake.assert_called_once_with(action="up", steps=5)
        mock_chat.assert_not_called()

    def test_fast_system_volume_not_confused_with_video(self):
        os.environ["BROWSER_AUTOMATION"] = "1"
        fake_vol = MagicMock(return_value={"ok": True, "data": "Volumen subido (5 pasos, ~10%).", "error": None})
        fake_ba = MagicMock(return_value={"ok": True, "data": {"accion": "subir volumen"}, "error": None})
        reg = {
            "system_volume": {"fn": fake_vol, "sensitive": False, "schema": {}},
            "browser_action": {"fn": fake_ba, "sensitive": True, "schema": {}},
        }
        with patch.dict(agent.TOOL_REGISTRY, reg, clear=False), patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("sube el volumen del video")
        self.assertIn("Subiendo el volumen", out)
        fake_ba.assert_called_once()

    def test_fast_youtube_search_no_llm(self):
        with patch("agent._cdp_available", return_value=False), patch("webbrowser.open") as mock_wb, patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("busca gatos en youtube")
        self.assertEqual(out, "Buscando gatos en YouTube.")
        mock_wb.assert_called_once_with("https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus("gatos"))
        mock_chat.assert_not_called()

    def test_fast_youtube_search_pon(self):
        with patch("agent._cdp_available", return_value=False), patch("webbrowser.open") as mock_wb, patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("pon musica en youtube")
        self.assertEqual(out, "Buscando musica en YouTube.")
        mock_wb.assert_called_once()
        mock_chat.assert_not_called()

    def test_fast_media_keys_pause_no_llm(self):
        os.environ["BROWSER_AUTOMATION"] = "0"
        with patch("ctypes.windll.user32.keybd_event") as mock_key, patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("pausa")
        self.assertEqual(out, "Pausado.")
        self.assertEqual(mock_key.call_count, 2)
        mock_chat.assert_not_called()

    def test_fast_media_keys_long_phrase_not_triggered(self):
        os.environ["BROWSER_AUTOMATION"] = "0"
        with patch("ctypes.windll.user32.keybd_event") as mock_key, patch("agent.llm.chat") as mock_chat:
            mock_chat.return_value = _resp(content="ok")
            agent.procesar("pausa la descarga del archivo grande de ayer")
        mock_key.assert_not_called()

    def test_fast_youtube_search_does_not_wait_for_slow_search(self):
        import time

        def slow_yt(**kw):
            time.sleep(2)
            return {"ok": True, "data": {"results": []}, "error": None}

        os.environ["BROWSER_AUTOMATION"] = "0"
        reg = {"youtube_search": {"fn": slow_yt, "sensitive": False, "schema": {}}}
        with patch.dict(agent.TOOL_REGISTRY, reg, clear=False), \
             patch("agent._cdp_available", return_value=False), \
             patch("webbrowser.open"), \
             patch("agent.llm.chat") as mock_chat:
            t0 = time.monotonic()
            out = agent.procesar("busca gatos en youtube")
            elapsed = time.monotonic() - t0
        self.assertEqual(out, "Buscando gatos en YouTube.")
        self.assertLess(elapsed, 0.5)
        mock_chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()