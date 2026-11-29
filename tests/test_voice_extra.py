"""Tests adicionales de voz: estados del reproductor, timeout, captura silenciosa."""
import os
import time
import unittest
from unittest.mock import patch, MagicMock

import voice


class VoiceExtraTests(unittest.TestCase):
    def test_play_mp3_does_not_stop_on_initial_stopped(self):
        # Simula playState: primero 1 (stopped) unas veces, luego 3 (playing), luego 1 (stopped)
        states = [1, 1, 3, 3, 1]
        it = iter(states)

        def get_state():
            try:
                return next(it)
            except StopIteration:
                return 1

        player = MagicMock()
        player.playState = property(lambda self: get_state()) if False else None
        # Simpler: make playState a MagicMock with side_effect
        type(player).playState = property(lambda self: get_state())
        with patch("win32com.client.Dispatch", return_value=player), patch("time.sleep"):
            voice._play_mp3("fake.mp3")
        player.controls.play.assert_called_once()

    def test_record_audio_rejects_silence(self):
        # record_audio returns None when no voiced frames
        with patch("sounddevice.InputStream") as mock_stream:
            mock_stream.return_value.__enter__ = MagicMock(return_value=mock_stream.return_value)
            mock_stream.return_value.__exit__ = MagicMock(return_value=False)
            mock_stream.return_value.read.return_value = (None, None)
            res = voice.record_audio()
        self.assertIsNone(res)

    def test_min_voice_frames_constant(self):
        self.assertGreaterEqual(voice.MIN_VOICE_FRAMES, 8)


if __name__ == "__main__":
    unittest.main()
