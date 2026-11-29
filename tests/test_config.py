"""Tests para config.py: aislamiento de rutas y defaults."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config


_CLEAN_ENV_KEYS = (
    "HISTORY_WINDOW",
    "MAX_ITERATIONS",
    "MAX_TOOL_ITERATIONS",
    "LLM_PROVIDER",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
)


class ConfigIsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_config = Path(self.tmp.name) / "config.json"
        config.set_config_path_override(self.tmp_config)
        self._saved_env = {}
        for k in _CLEAN_ENV_KEYS:
            if k in os.environ:
                self._saved_env[k] = os.environ.pop(k)

    def tearDown(self):
        config.set_config_path_override(None)
        self.tmp.cleanup()
        for k, v in self._saved_env.items():
            os.environ[k] = v

    def test_get_pref_sin_config_devuelve_default(self):
        self.assertEqual(config.get_pref("llm_provider"), "nvidia")
        self.assertEqual(config.get_pref("history_window"), 20)
        self.assertEqual(config.get_pref("max_tool_iterations"), 5)
        self.assertIs(config.get_pref("ollama_enable_tools"), False)

    def test_set_pref_escribe_en_tmp_no_en_real(self):
        config.set_pref("llm_provider", "ollama")
        self.assertTrue(self.tmp_config.exists())
        real_path = config.DATA_DIR / "config.json"
        self.assertFalse(real_path.exists())

    def test_get_pref_lee_de_tmp_tras_set(self):
        config.set_pref("history_window", 42)
        self.assertEqual(config.get_pref("history_window"), 42)

    def test_env_gana_sobre_config(self):
        config.set_pref("history_window", 42)
        with patch.dict(os.environ, {"HISTORY_WINDOW": "7"}):
            self.assertEqual(config.get_pref("history_window"), 7)


if __name__ == "__main__":
    unittest.main()
