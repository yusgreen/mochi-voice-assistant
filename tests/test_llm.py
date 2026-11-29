"""Tests para llm.py (cliente OpenAI-compatible) con mock."""
import json
import logging
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import llm
from tools import TOOL_REGISTRY


def _msg(content=None, tool_calls=None, finish_reason="stop"):
    m = MagicMock()
    m.content = content
    m.tool_calls = tool_calls
    return MagicMock(
        choices=[
            MagicMock(
                role="assistant",
                finish_reason=finish_reason,
                message=m,
            )
        ]
    )


def _ok_result(content="ok", tool_calls=None, finish="stop"):
    return {
        "ok": True,
        "content": content,
        "tool_calls": tool_calls,
        "finish_reason": finish,
        "error": None,
        "usage": None,
    }


class LLMTests(unittest.TestCase):
    def test_build_system_prompt(self):
        p = llm.build_system_prompt()
        self.assertIn("espa", p.lower())
        self.assertIn("tools", p.lower())
        self.assertRegex(p, r"\d{4}-\d{2}-\d{2}")
        self.assertRegex(p, r"\d{2}:\d{2}:\d{2}")

    def test_tools_to_openai(self):
        out = llm.tools_to_openai(TOOL_REGISTRY)
        self.assertEqual(len(out), len(TOOL_REGISTRY))
        for t in out:
            self.assertEqual(t["type"], "function")
            self.assertIn(t["function"]["name"], TOOL_REGISTRY)
            self.assertEqual(t["function"]["parameters"], TOOL_REGISTRY[t["function"]["name"]]["schema"])

    def test_chat_ok_content(self):
        client = MagicMock()
        client.chat.completions.create.return_value = _msg(content="hola mundo")
        with patch("llm._clients", {"OPENAI": client, "NVIDIA": client}):
            res = llm.chat([{"role": "user", "content": "hola"}], [])
        self.assertTrue(res["ok"])
        self.assertEqual(res["content"], "hola mundo")
        self.assertIsNone(res["tool_calls"])
        self.assertEqual(res["finish_reason"], "stop")
        self.assertIsNone(res["error"])

    def test_chat_tool_calls(self):
        tc = MagicMock()
        tc.id = "call_1"
        tc.function.name = "get_time"
        tc.function.arguments = '{"x": 1}'
        client = MagicMock()
        client.chat.completions.create.return_value = _msg(
            content=None, tool_calls=[tc], finish_reason="tool_calls"
        )
        with patch("llm._clients", {"OPENAI": client, "NVIDIA": client}):
            res = llm.chat([{"role": "user", "content": "hora"}], [])
        self.assertTrue(res["ok"])
        self.assertIsNone(res["content"])
        self.assertEqual(len(res["tool_calls"]), 1)
        self.assertEqual(res["tool_calls"][0]["name"], "get_time")
        self.assertEqual(res["tool_calls"][0]["arguments"], '{"x": 1}')

    def test_chat_error_connection(self):
        from openai import APIConnectionError

        client = MagicMock()
        client.chat.completions.create.side_effect = APIConnectionError(message="boom", request=MagicMock())
        with patch("llm._clients", {"OPENAI": client, "NVIDIA": client}):
            res = llm.chat([], [])
        self.assertFalse(res["ok"])
        self.assertIsNotNone(res["error"])

    def test_chat_missing_api_key(self):
        import os

        with patch("config.get_pref", return_value="openai"), patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            res = llm.chat([], [])
        self.assertFalse(res["ok"])
        self.assertIn("OPENAI_API_KEY", res["error"])

    def test_chat_finish_reason_length_warning(self):
        client = MagicMock()
        client.chat.completions.create.return_value = _msg(content=None, finish_reason="length")
        with patch("llm._clients", {"OPENAI": client, "NVIDIA": client}):
            with self.assertLogs(level="WARNING") as cm:
                res = llm.chat([], [])
        self.assertTrue(res["ok"])
        self.assertIn("length", "".join(cm.output))

    # ---------- Fase 3: dispatcher de proveedor + cliente Ollama ----------

    def test_dispatcher_openai_provider_sin_key(self):
        with patch("config.get_pref", return_value="openai"), patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            res = llm.chat([{"role": "user", "content": "hola"}], [])
        self.assertFalse(res["ok"])
        self.assertIn("OPENAI_API_KEY", res["error"])

    def test_dispatcher_ollama_provider(self):
        with patch("config.get_pref", return_value="ollama"), patch("llm._chat_ollama") as mock_ollama:
            mock_ollama.return_value = _ok_result(content="Hola desde ollama")
            res = llm.chat([{"role": "user", "content": "hola"}], [])
        self.assertTrue(res["ok"])
        self.assertEqual(res["content"], "Hola desde ollama")
        mock_ollama.assert_called_once()

    def test_dispatcher_auto_con_key_usa_openai(self):
        with patch("config.get_pref", return_value="auto"), patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test", "NVIDIA_API_KEY": ""}, clear=False), patch("llm._chat_openai") as mock_openai, patch("llm._ollama_available") as mock_ollama:
            mock_openai.return_value = _ok_result(content="Hola")
            res = llm.chat([], [])
        self.assertTrue(res["ok"])
        self.assertEqual(res["content"], "Hola")
        mock_openai.assert_called_once()
        mock_ollama.assert_not_called()

    def test_dispatcher_auto_sin_key_usa_ollama(self):
        with patch("config.get_pref", return_value="auto"), patch.dict(os.environ, {"OPENAI_API_KEY": "", "NVIDIA_API_KEY": ""}, clear=False), patch("llm._ollama_available", return_value=True), patch("llm._chat_ollama", return_value=_ok_result(content="Hola ollama")) as mock_ollama:
            res = llm.chat([], [])
        self.assertTrue(res["ok"])
        self.assertEqual(res["content"], "Hola ollama")
        mock_ollama.assert_called_once()

    def test_dispatcher_auto_sin_key_sin_ollama(self):
        with patch("config.get_pref", return_value="auto"), patch.dict(os.environ, {"OPENAI_API_KEY": "", "NVIDIA_API_KEY": ""}, clear=False), patch("llm._ollama_available", return_value=False):
            res = llm.chat([], [])
        self.assertFalse(res["ok"])
        self.assertIn("Ni NVIDIA_API_KEY ni OPENAI_API_KEY ni Ollama", res["error"])

    def test_dispatcher_provider_desconocido(self):
        with patch("config.get_pref", return_value="gibberish"):
            res = llm.chat([], [])
        self.assertFalse(res["ok"])
        self.assertIn("desconocido", res["error"])

    def _fake_ollama_module(self, chat_return=None, chat_raises=None):
        client = MagicMock()
        if chat_raises is not None:
            client.chat.side_effect = chat_raises
        else:
            client.chat.return_value = chat_return
        client.list.return_value = {}
        mod = MagicMock()
        mod.Client.return_value = client
        return mod

    def test_ollama_normaliza_tool_calls(self):
        ollama_resp = {"message": {"content": "", "tool_calls": [{"id": "call_1", "function": {"name": "get_time", "arguments": {"x": 1}}}]}}
        fake = self._fake_ollama_module(chat_return=ollama_resp)
        prefs = {"ollama_model": "qwen2.5:3b", "ollama_enable_tools": False, "ollama_timeout": 60}
        with patch.dict(sys.modules, {"ollama": fake}), patch("config.get_pref", side_effect=lambda k, d=None: prefs.get(k, d)):
            res = llm._chat_ollama([{"role": "user", "content": "hora"}], [])
        self.assertTrue(res["ok"])
        self.assertEqual(res["tool_calls"], [{"id": "call_0", "name": "get_time", "arguments": '{"x": 1}'}])
        self.assertEqual(res["finish_reason"], "tool_calls")

    def test_ollama_enable_tools_false_no_pasa_tools(self):
        fake = self._fake_ollama_module(chat_return={"message": {"content": "Hola"}})
        prefs = {"ollama_model": "qwen2.5:3b", "ollama_enable_tools": False, "ollama_timeout": 60}
        with patch.dict(sys.modules, {"ollama": fake}), patch("config.get_pref", side_effect=lambda k, d=None: prefs.get(k, d)), patch("llm._warn_ollama_no_tools_once") as mock_warn:
            res = llm._chat_ollama([], [])
        self.assertTrue(res["ok"])
        client = fake.Client.return_value
        client.chat.assert_called_once()
        self.assertNotIn("tools", client.chat.call_args.kwargs)
        mock_warn.assert_called_once()

    def test_ollama_enable_tools_true_pasa_tools(self):
        tools = [{"type": "function", "function": {"name": "get_time", "description": "d", "parameters": {}}}]
        fake = self._fake_ollama_module(chat_return={"message": {"content": "Hola"}})
        prefs = {"ollama_model": "qwen2.5:3b", "ollama_enable_tools": True, "ollama_timeout": 60}
        with patch.dict(sys.modules, {"ollama": fake}), patch("config.get_pref", side_effect=lambda k, d=None: prefs.get(k, d)):
            res = llm._chat_ollama([], tools)
        self.assertTrue(res["ok"])
        client = fake.Client.return_value
        self.assertIn("tools", client.chat.call_args.kwargs)

    def test_ollama_connection_error(self):
        fake = self._fake_ollama_module(chat_raises=Exception("connection refused"))
        prefs = {"ollama_model": "qwen2.5:3b", "ollama_enable_tools": False, "ollama_timeout": 60}
        with patch.dict(sys.modules, {"ollama": fake}), patch("config.get_pref", side_effect=lambda k, d=None: prefs.get(k, d)):
            res = llm._chat_ollama([], [])
        self.assertFalse(res["ok"])
        self.assertIn("Ollama", res["error"])


if __name__ == "__main__":
    unittest.main()
