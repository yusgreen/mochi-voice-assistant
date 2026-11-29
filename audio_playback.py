"""Reproduccion de MP3 sin depender de Windows Media Player COM."""
import os
import time

import numpy as np


def play_mp3(path: str) -> None:
    # Intento 1: PyAV + sounddevice
    try:
        import av
        import sounddevice as sd

        container = av.open(path)
        stream = container.streams.audio[0]
        samplerate = stream.rate
        chunks = []
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray()
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            chunks.append(arr)
        container.close()
        if not chunks:
            raise RuntimeError("El MP3 no produjo frames de audio.")
        audio = np.concatenate(chunks, axis=1).T
        if audio.ndim == 2 and audio.shape[1] == 1:
            audio = audio.reshape(-1)
        duration = audio.shape[0] / float(samplerate)
        sd.play(audio, samplerate=samplerate)
        deadline = time.time() + duration + 1.0
        while time.time() < deadline:
            import voice as _v
            if _v._tts_cancel["value"]:
                sd.stop()
                break
            try:
                if not sd.get_stream().active:
                    break
            except Exception:
                break
            time.sleep(0.05)
        sd.stop()
        return
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning("PyAV/sounddevice fallo: %s; intentando WMP.", e)

    # Intento 2: WMP COM
    try:
        import win32com.client
        player = win32com.client.Dispatch("WMPlayer.OCX")
        player.URL = path
        player.controls.play()
        time.sleep(0.3)
        try:
            size = os.path.getsize(path)
        except OSError:
            size = 0
        estimated = max(5.0, min(90.0, size / 20000.0 + 3.0))
        deadline = time.time() + estimated
        while time.time() < deadline:
            import voice as _v
            if _v._tts_cancel["value"]:
                try:
                    player.controls.stop()
                except Exception:
                    pass
                break
            try:
                state = player.playState
            except Exception:
                break
            if state in (1, 8):
                break
            time.sleep(0.1)
        try:
            player.controls.stop()
        except Exception:
            pass
    except Exception as e:
        import logging
        logging.getLogger(__name__).error("WMP fallo: %s", e)
