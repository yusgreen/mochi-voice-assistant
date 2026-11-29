import os

# Evita cargas reales de Piper durante la suite; los tests que prueban Piper
# activan TTS_BACKEND=piper explícitamente con patch.dict.
os.environ.setdefault("TTS_BACKEND", "edge-tts")