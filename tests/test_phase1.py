import os
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import voice
import config


class FakeOutputStream:
    """OutputStream falso que no bloquea: active=False desde el inicio."""
    def __init__(self, *a, **k):
        self.active = False

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        pass

    def write(self, *a, **k):
        pass


class ParseYesNoTests(unittest.TestCase):
    def test_negatives(self):
        for txt in ("no lo hagas", "hoy no", "no, mejor no sigas"):
            self.assertFalse(voice.parse_yes_no(txt), txt)

    def test_affirmatives(self):
        for txt in ("sí", "claro, bórralo"):
            self.assertTrue(voice.parse_yes_no(txt), txt)

    def test_unknown(self):
        self.assertIsNone(voice.parse_yes_no("mmm"))


class HallucinationTests(unittest.TestCase):
    def test_phrases(self):
        for phrase in ("gracias por ver", "suscríbete", "subtítulos por", "amara.org", "subtitulado por"):
            self.assertTrue(voice.is_hallucination(phrase))

    def test_short(self):
        self.assertTrue(voice.is_hallucination(""))
        self.assertTrue(voice.is_hallucination("a"))


class CloudSTTPromptTests(unittest.TestCase):
    def test_prompt_includes_aliases(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk-test"}):
            backend = voice.CloudSTT()
            with patch("openai.OpenAI") as mock_openai:
                mock_client = MagicMock()
                mock_openai.return_value = mock_client
                mock_resp = MagicMock()
                mock_resp.text = "ok"
                mock_client.audio.transcriptions.create.return_value = mock_resp
                fd, path = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                try:
                    backend.transcribe(path)
                finally:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                call = mock_client.audio.transcriptions.create.call_args
                self.assertIsNotNone(call)
                prompt = call.kwargs.get("prompt")
                self.assertIsNotNone(prompt)
                # apps.json aliases should be present
                self.assertIn("bloc de notas", prompt.lower())


class NoiseRejectionTests(unittest.TestCase):
    def test_short_noise_rejected(self):
        # 3 frames de voz, rms bajo -> None
        import numpy as np

        frames = []
        t = np.arange(480)
        for _ in range(3):
            frames.append((np.ones(480, dtype=np.int16) * 5).reshape(-1, 1))
        for _ in range(30):
            frames.append((np.ones(480, dtype=np.int16) * 5).reshape(-1, 1))

        class FakeStream:
            def __init__(self):
                self._idx = 0

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def start(self):
                pass

            def stop(self):
                pass

            def close(self):
                pass

            def read(self, n):
                if self._idx < len(frames):
                    d = frames[self._idx]
                    self._idx += 1
                    return d, None
                return None, None

        fake = FakeStream()
        with patch("sounddevice.InputStream", return_value=fake), \
             patch("voice.time.sleep"), \
             patch.dict(os.environ, {"MIN_AUDIO_RMS": "150", "MIN_SPEECH_FRAMES": "5"}):
            res = voice.record_audio()
        self.assertIsNone(res)


class PlaySentencesTotalFailureTests(unittest.TestCase):
    def test_total_failure_returns_false(self):
        with patch.dict("os.environ", {"TTS_BACKEND": "edge-tts"}), \
             patch("tts_stream._synth_piper", return_value=None), \
             patch("tts_stream._synth_one", return_value=None), \
             patch("sounddevice.OutputStream", FakeOutputStream):
            ok, err = __import__("tts_stream").play_sentences(["hola.", "adios."], "v", "+0%", lambda: False)
        self.assertFalse(ok)
        self.assertIn("fall", err or "")

    def test_speak_text_fallback_on_total_failure(self):
        with patch.dict(os.environ, {"TTS_LOCAL_FALLBACK": "true"}), \
             patch("voice.get_tts_backend") as mock_get, \
             patch("voice.Pyttsx3TTS.speak", return_value=(True, None)) as mock_fb, \
             patch("tts_stream.play_sentences", return_value=(False, "edge-tts falló")):
            primary = MagicMock()
            primary.speak.return_value = (False, "primary fail")
            mock_get.return_value = primary
            voice.speak_text("hola")
            mock_fb.assert_called_once()


if __name__ == "__main__":
    unittest.main()