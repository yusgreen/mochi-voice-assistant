"""Prueba de humo de TTS: reproduce una frase corta con la config real.

Uso:
    python smoke_tts.py
    LOG_LEVEL=DEBUG python smoke_tts.py

Requiere parlantes/auriculares. En entornos sin audio (p. ej. OpenCode) no se
verificara sonido real; solo tiempos y errores.
"""
import os
import time

import config
config.setup_logging()
import voice


def main():
    phrase = "Hola, esto es una prueba de audio de Mochi."
    print("Sintetizando y reproduciendo:", phrase)
    t0 = time.time()
    voice.speak_text(phrase)
    total = time.time() - t0
    print(f"Total speak_text: {total:.2f}s")
    print("Si no escuchaste audio, revisa logs (TTS synth/playback elapsed) y TTS_BACKEND.")


if __name__ == "__main__":
    main()
