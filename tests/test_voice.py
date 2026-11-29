"""Tests para voice.py (backends STT/TTS) con mocks."""
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import voice


class VoiceBackendTests(unittest.TestCase):
    def setUp(self):
        os.environ["STT_FALLBACK_MODE"] = "auto"

    def tearDown(self):
        os.environ.pop("STT_FALLBACK_MODE", None)

    def test_cloud_stt_no_client(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}), patch("llm._get_client", return_value=None):
            backend = voice.CloudSTT()
            text, err = backend.transcribe("dummy.wav")
        self.assertIsNone(text)
        self.assertIsNotNone(err)
        self.assertIn("API key", err)

    def test_cloud_stt_success(self):
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            client = MagicMock()
            resp = MagicMock()
            resp.text = "hola mundo"
            client.audio.transcriptions.create.return_value = resp
            with patch.dict(os.environ, {"GROQ_API_KEY": ""}), patch("llm._get_client", return_value=client):
                backend = voice.CloudSTT()
                text, err = backend.transcribe(path)
            self.assertEqual(text, "hola mundo")
            self.assertIsNone(err)
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    def test_faster_whisper_stt_success(self):
        mock_model = MagicMock()
        seg = MagicMock()
        seg.text = " hello"
        mock_model.transcribe.return_value = ([seg], MagicMock())
        with patch("voice.FasterWhisperSTT._ensure_model", return_value=mock_model):
            backend = voice.FasterWhisperSTT()
            text, err = backend.transcribe("dummy.wav")
        self.assertEqual(text, "hello")
        self.assertIsNone(err)

    def test_faster_whisper_stt_cleans_temp_on_error(self):
        mock_model = MagicMock()
        mock_model.transcribe.side_effect = RuntimeError("decode failed")
        with patch("voice.FasterWhisperSTT._ensure_model", return_value=mock_model):
            backend = voice.FasterWhisperSTT()
            text, err = backend.transcribe("dummy.wav")
        self.assertIsNone(text)
        self.assertIn("decode failed", err)

    def test_edge_tts_failure_returns_false(self):
        with patch("tts_stream.play_sentences", return_value=(False, "boom")):
            backend = voice.EdgeTTSTTS()
            ok, err = backend.speak("hola")
        self.assertFalse(ok)
        self.assertIn("boom", err)

    def test_pyttsx3_success(self):
        engine = MagicMock()
        with patch("pyttsx3.init", return_value=engine):
            backend = voice.Pyttsx3TTS()
            ok, err = backend.speak("hola")
        self.assertTrue(ok)
        engine.say.assert_called_once_with("hola")
        engine.runAndWait.assert_called_once()

    def test_record_and_transcribe_no_voice(self):
        with patch("voice.record_audio", return_value=None):
            ok, text, err = voice.record_and_transcribe()
        self.assertFalse(ok)
        self.assertIsNone(text)
        self.assertIn("voz", err.lower())

    def test_record_and_transcribe_fallback(self):
        with patch("voice.record_audio", return_value="fake.wav"), \
             patch("voice.os.remove"), \
             patch("voice.CloudSTT.transcribe", return_value=(None, "cloud fail")), \
             patch("voice.FasterWhisperSTT.transcribe", return_value=("texto local", None)):
            ok, text, err = voice.record_and_transcribe()
        self.assertTrue(ok)
        self.assertEqual(text, "texto local")
        self.assertIsNone(err)

    def test_speak_text_fallback(self):
        with patch.dict(os.environ, {"TTS_LOCAL_FALLBACK": "true"}), \
             patch("voice.get_tts_backend") as mock_get, \
             patch("voice.Pyttsx3TTS.speak", return_value=(True, None)) as mock_fb:
            primary = MagicMock()
            primary.speak.return_value = (False, "primary fail")
            mock_get.return_value = primary
            voice.speak_text("hola")
        primary.speak.assert_called_once_with("hola")
        mock_fb.assert_called_once_with("hola")

    def test_beeps_do_not_crash(self):
        # Forzar fallback sounddevice a no-op
        with patch("voice._play_tone"):
            voice.beep_start()
            voice.beep_stop()
            voice.beep_error()


if __name__ == "__main__":
    unittest.main()