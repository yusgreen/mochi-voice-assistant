import os
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import numpy as np

import voice


class VoiceCaptureTests(unittest.TestCase):
    def _make_stream(self, speech_pattern):
        frames = []
        t = np.arange(480)
        for is_sp in speech_pattern:
            if is_sp:
                # sine wave ~ 440Hz, amplitude high => likely speech
                data = (np.sin(2 * np.pi * 440 * t / 16000) * 5000).astype(np.int16).reshape(-1, 1)
            else:
                data = (np.ones(480, dtype=np.int16) * 5).reshape(-1, 1)
            frames.append(data)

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

        return FakeStream()

    def test_brief_word_hola_accepted(self):
        pattern = [True] * 6 + [False] * 30
        fake = self._make_stream(pattern)
        with patch("sounddevice.InputStream", return_value=fake), \
             patch("voice.time.sleep"), \
             patch.dict(os.environ, {"MIN_AUDIO_RMS": "10"}):
            res = voice.record_audio()
        self.assertIsNotNone(res)
        if res:
            try:
                os.remove(res)
            except OSError:
                pass

    def test_silence_with_noise_rejected(self):
        pattern = [False] * 60
        fake = self._make_stream(pattern)
        with patch("sounddevice.InputStream", return_value=fake), \
             patch("voice.time.sleep"):
            res = voice.record_audio()
        self.assertIsNone(res)


if __name__ == "__main__":
    unittest.main()
