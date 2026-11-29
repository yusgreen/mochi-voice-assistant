"""Diagnóstico de micrófono: lista dispositivos y prueba VAD/RMS localmente (sin Groq)."""
import os
import time

import numpy as np
import sounddevice as sd
import webrtcvad

import voice
from voice import _resolve_input_device


def main():
    print("Dispositivos de entrada:")
    try:
        devs = sd.query_devices()
        for i, d in enumerate(devs):
            if d.get("max_input_channels", 0) > 0:
                print(f"  [{i}] {d['name']} (inputs={d['max_input_channels']}, sr={d['default_samplerate']})")
    except Exception as e:
        print("  error listando:", e)

    mic_raw = os.environ.get("MIC_DEVICE")
    print(f"\nMIC_DEVICE={mic_raw!r}")
    mic = _resolve_input_device(mic_raw)
    print(f"Resuelto a índice: {mic}")
    try:
        print("Seleccionado:", sd.query_devices(mic).get("name") if mic is not None else "default")
    except Exception as e:
        print("  error:", e)

    sr = 16000
    if mic is not None and str(mic).strip() != "":
        try:
            dev_info = sd.query_devices(int(mic) if str(mic).isdigit() else mic)
            native_sr = int(dev_info.get("default_samplerate") or sr)
            if native_sr in (8000, 16000, 32000, 48000):
                sr = native_sr
        except Exception:
            pass
    duration = 3.0
    frame_min_rms = float(os.environ.get("FRAME_MIN_RMS") or 150)
    print(f"Grabando {duration}s para VAD/RMS (habla 'Hola')... (frame_min_rms={frame_min_rms})")
    frames = []
    speech = 0
    total = 0
    vad = webrtcvad.Vad(2)
    frame_size = int(sr * voice.VAD_FRAME_MS / 1000)
    n_frames = int(duration * 1000 / voice.VAD_FRAME_MS)
    stream = sd.InputStream(samplerate=sr, channels=1, dtype="int16", blocksize=frame_size, device=mic)
    stream.start()
    try:
        for _ in range(n_frames):
            data, _ = stream.read(frame_size)
            if data is None or data.shape[0] < frame_size:
                break
            total += 1
            frame_rms = float(np.sqrt(np.mean(data.astype(np.float32) ** 2)))
            try:
                vad_speech = vad.is_speech(data.astype("int16").tobytes(), sr)
            except Exception:
                vad_speech = False
            is_speech = vad_speech and frame_rms >= frame_min_rms
            if is_speech:
                speech += 1
            frames.append((data, frame_rms, is_speech))
    finally:
        stream.stop()
        stream.close()

    if frames:
        audio = np.concatenate([f[0] for f in frames]).astype(np.float32)
        rms = float((audio ** 2).mean() ** 0.5)
    else:
        rms = 0.0
    print(f"total_frames={total} speech_frames={speech} rms_global={rms:.1f}")
    # show distribution
    rms_vals = [f[1] for f in frames]
    if rms_vals:
        print(f"frame_rms min={min(rms_vals):.1f} max={max(rms_vals):.1f} mean={sum(rms_vals)/len(rms_vals):.1f}")
    print("Si speech_frames es casi igual a total_frames, hay ruido constante o loopback; sube FRAME_MIN_RMS o cambia MIC_DEVICE.")


if __name__ == "__main__":
    main()
