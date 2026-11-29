"""Tests de selección de proveedores cloud (mocks, sin red ni credenciales)."""
import os
import unittest
from unittest.mock import patch, MagicMock

import config
import llm
import voice


class ProviderSelectionTests(unittest.TestCase):
    def test_nvidia_provider_missing_key_error(self):
        with patch("config.get_pref", return_value="nvidia"), patch.dict(os.environ, {"NVIDIA_API_KEY": "", "OPENAI_API_KEY": ""}):
            res = llm.chat([], [])
        self.assertFalse(res["ok"])
        self.assertIn("NVIDIA_API_KEY", res["error"])

    def test_nvidia_provider_with_key_calls_nvidia(self):
        with patch("config.get_pref", return_value="nvidia"), \
             patch.dict(os.environ, {"NVIDIA_API_KEY": "nv-test", "NVIDIA_MODEL": "nvidia/nemotron-3.5-lightning-30b-a3b"}), \
             patch("llm._chat_nvidia") as mock_nv:
            mock_nv.return_value = {"ok": True, "content": "hi", "tool_calls": None, "finish_reason": "stop", "error": None, "usage": None}
            res = llm.chat([], [])
        self.assertTrue(res["ok"])
        mock_nv.assert_called_once()

    def test_groq_failure_does_not_fallback_local_by_default(self):
        import tempfile, os as _os
        fd, path = tempfile.mkstemp(suffix=".wav")
        _os.close(fd)
        try:
            with patch.dict(os.environ, {"STT_FALLBACK_MODE": "cloud_only", "GROQ_API_KEY": "gsk-test"}):
                backend = voice.CloudSTT()
                with patch("openai.OpenAI") as mock_openai:
                    mock_client = MagicMock()
                    mock_openai.return_value = mock_client
                    mock_client.audio.transcriptions.create.side_effect = RuntimeError("boom")
                    text, err = backend.transcribe(path)
            self.assertIsNone(text)
            self.assertIn("boom", err or "")
        finally:
            _os.remove(path)

    def test_tts_failure_no_local_fallback_by_default(self):
        with patch.dict(os.environ, {"TTS_LOCAL_FALLBACK": "false"}):
            with patch("voice.get_tts_backend") as mock_get:
                primary = MagicMock()
                primary.speak.return_value = (False, "primary fail")
                mock_get.return_value = primary
                with patch("voice.Pyttsx3TTS.speak") as mock_fb:
                    voice.speak_text("hola")
                    mock_fb.assert_not_called()


if __name__ == "__main__":
    unittest.main()
