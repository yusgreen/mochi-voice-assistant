"""Tests para agent.py (orquestador) con llm.chat mockeado."""
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import agent
import config
import memory
from tools import TOOL_REGISTRY


def _resp(content=None, tool_calls=None, ok=True, finish="stop"):
    return {
        "ok": ok,
        "content": content,
        "tool_calls": tool_calls,
        "finish_reason": finish,
        "error": None,
        "usage": None,
    }


class AgentTests(unittest.TestCase):
    def setUp(self):
        os.environ["HISTORY_WINDOW"] = "20"
        os.environ["MAX_TOOL_ITERATIONS"] = "5"
        os.environ["MAX_ITERATIONS"] = "5"
        os.environ["FAST_PATHS"] = "0"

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
        os.environ.pop("FAST_PATHS", None)

    def test_flow_simple_no_tools(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.return_value = _resp(content="Hola, ¿en qué ayudo?")
            out = agent.procesar("hola")
        self.assertEqual(out, "Hola, ¿en qué ayudo?")
        hist = memory.get_history()
        self.assertEqual(len(hist), 2)
        self.assertEqual(hist[0]["role"], "user")
        self.assertEqual(hist[0]["content"], "hola")
        self.assertEqual(hist[1]["role"], "assistant")
        self.assertEqual(hist[1]["content"], "Hola, ¿en qué ayudo?")

    def test_flow_get_time_tool(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.side_effect = [
                _resp(content=None, tool_calls=[{"id": "t1", "name": "get_time", "arguments": "{}"}]),
                _resp(content="Son las 14:30"),
            ]
            out = agent.procesar("qué hora es")
        self.assertEqual(out, "Son las 14:30")
        hist = memory.get_history()
        self.assertEqual(len(hist), 2)
        msgs2 = mock_chat.call_args_list[1].args[0]
        tool_msgs = [m for m in msgs2 if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("ok", tool_msgs[0]["content"])

    def test_flow_multi_tool(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.side_effect = [
                _resp(content=None, tool_calls=[
                    {"id": "t1", "name": "get_time", "arguments": "{}"},
                    {"id": "t2", "name": "get_date", "arguments": "{}"},
                ]),
                _resp(content="Ya sé"),
            ]
            out = agent.procesar("hora y fecha")
        self.assertEqual(out, "Ya sé")
        calls = mock_chat.call_args_list
        msgs2 = calls[1].args[0]
        tool_msgs = [m for m in msgs2 if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 2)

    def test_tool_unknown(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.side_effect = [
                _resp(content=None, tool_calls=[{"id": "t1", "name": "inventada", "arguments": "{}"}]),
                _resp(content="Lo siento"),
            ]
            out = agent.procesar("haz algo raro")
        self.assertEqual(out, "Lo siento")
        msgs2 = mock_chat.call_args_list[1].args[0]
        tool_msgs = [m for m in msgs2 if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("inventada", tool_msgs[0]["content"])

    def test_args_invalid(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.side_effect = [
                _resp(content=None, tool_calls=[{"id": "t1", "name": "get_time", "arguments": "{no json"}]),
                _resp(content="Lo siento"),
            ]
            out = agent.procesar("hora")
        self.assertEqual(out, "Lo siento")

    def test_confirm_rechazada(self):
        reg_copy = {k: dict(v) for k, v in TOOL_REGISTRY.items()}
        mock_del = MagicMock(return_value={"ok": True, "data": "borro", "error": None})
        reg_copy["delete_note"] = {
            "fn": mock_del,
            "sensitive": True,
            "schema": TOOL_REGISTRY["delete_note"]["schema"],
        }
        with patch("agent.llm.chat") as mock_chat, patch("agent.TOOL_REGISTRY", reg_copy):
            mock_chat.side_effect = [
                _resp(content=None, tool_calls=[{"id": "t1", "name": "delete_note", "arguments": '{"note_id":"abc"}'}]),
                _resp(content="Entendido"),
            ]
            out = agent.procesar("borra la nota abc", confirm_fn=lambda p: False)
        self.assertEqual(out, "Entendido")
        mock_del.assert_not_called()

    def test_confirm_aceptada(self):
        reg_copy = {k: dict(v) for k, v in TOOL_REGISTRY.items()}
        mock_del = MagicMock(return_value={"ok": True, "data": "borro", "error": None})
        reg_copy["delete_note"] = {
            "fn": mock_del,
            "sensitive": True,
            "schema": TOOL_REGISTRY["delete_note"]["schema"],
        }
        with patch("agent.llm.chat") as mock_chat, patch("agent.TOOL_REGISTRY", reg_copy):
            mock_chat.side_effect = [
                _resp(content=None, tool_calls=[{"id": "t1", "name": "delete_note", "arguments": '{"note_id":"abc"}'}]),
                _resp(content="Borré"),
            ]
            out = agent.procesar("borra la nota abc", confirm_fn=lambda p: True)
        self.assertEqual(out, "Borré")
        mock_del.assert_called_once()

    def test_browser_video_control_no_confirm(self):
        reg_copy = {k: dict(v) for k, v in TOOL_REGISTRY.items()}
        mock_ba = MagicMock(return_value={"ok": True, "data": {"accion": "pausar"}, "error": None})
        reg_copy["browser_action"] = {
            "fn": mock_ba,
            "sensitive": True,
            "schema": TOOL_REGISTRY["browser_action"]["schema"],
        }
        with patch("agent.llm.chat") as mock_chat, patch("agent.TOOL_REGISTRY", reg_copy):
            mock_chat.side_effect = [
                _resp(content=None, tool_calls=[{"id": "t1", "name": "browser_action", "arguments": '{"action":"video_control","text":"pause"}'}]),
                _resp(content="Pausado"),
            ]
            out = agent.procesar("pausa el video", confirm_fn=lambda p: False)
        self.assertEqual(out, "Pausado")
        mock_ba.assert_called_once()

    def test_max_iterations(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.return_value = _resp(content=None, tool_calls=[{"id": "t1", "name": "get_time", "arguments": "{}"}])
            out = agent.procesar("repetir")
        self.assertTrue("Me enredé" in out)
        self.assertEqual(mock_chat.call_count, 5)
        hist = memory.get_history()
        self.assertEqual(len(hist), 1)

    def test_api_error(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.return_value = {
                "ok": False,
                "content": None,
                "tool_calls": None,
                "finish_reason": None,
                "error": "boom",
                "usage": None,
            }
            out = agent.procesar("hola")
        self.assertTrue("No pude contactar" in out)
        hist = memory.get_history()
        self.assertEqual(len(hist), 1)

    def test_open_app_canonical_name(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.side_effect = [
                _resp(content=None, tool_calls=[{"id": "t1", "name": "open_app", "arguments": '{"name":"whatsapp"}'}]),
                _resp(content="Abriendo WhatsApp"),
            ]
            out = agent.procesar("abre wasa")
        self.assertEqual(out, "Abriendo WhatsApp")

    def test_content_none_no_tools(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.return_value = _resp(content=None, tool_calls=None)
            out = agent.procesar("algo raro")
        self.assertTrue("repetirlo" in out)


if __name__ == "__main__":
    unittest.main()
