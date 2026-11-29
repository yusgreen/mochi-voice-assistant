"""CLI mínima del agente (texto + modo voz con --voice)."""
import argparse

import agent
import config
config.setup_logging()

BANNER = "Mochi v2 — Asistente. Escribe 'salir' para terminar. Usa --voice para modo voz."

AYUDA = """\
Comandos especiales:
  /ayuda, /help    Esta ayuda
  salir, exit, quit  Terminar

Ejemplos de lo que puedes pedir:
  - "¿qué hora es?"
  - "abre el bloc de notas"
  - "apunta: comprar pan"
  - "lista mis notas"
  - "busca en mis notas pan"
  - "llámame Ángel"
  - "qué archivos tengo"
  - "crea un archivo ideas.txt con: ..."

Modo voz: python main.py --voice
  - Graba 5s, transcribe, procesa y responde por voz.
"""


def _stream_print(text):
    streamed = {"any": False}

    def on_token(tok):
        if not streamed["any"]:
            print("Mochi: ", end="", flush=True)
            streamed["any"] = True
        print(tok, end="", flush=True)

    out = agent.procesar(text, stream=True, on_chunk=on_token)
    if streamed["any"]:
        print()
    else:
        print(f"Mochi: {out}")
    return out



def _voice_confirm(prompt: str) -> bool:
    """Confirmación por voz en modo --voice. Rechaza si no se entiende."""
    try:
        import voice as _v
        return bool(_v.confirm_by_voice(prompt))
    except Exception as e:
        print(f"[confirm] {e}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Mochi - asistente personal")
    parser.add_argument("--voice", action="store_true", help="Activar modo voz (STT+TTS)")
    parser.add_argument("--continuous", action="store_true", help="Activar modo continuo JARVIS (wake word)")
    args = parser.parse_args()

    if args.voice or args.continuous:
        import os
        os.environ.setdefault("HISTORY_WINDOW", "6")

    print(BANNER)
    voice_mod = None
    if args.voice or args.continuous:
        try:
            import voice as voice_mod
            print("Modo voz activado. Ctrl+C para salir.")
        except Exception as e:
            print(f"No se pudo cargar el módulo de voz: {e}")
            args.voice = False
            args.continuous = False

    if args.continuous:
        try:
            import continuous_agent

            ca = continuous_agent.ContinuousAgent()
            ca.run()
            return
        except Exception as e:
            print(f"Error en modo continuo: {e}")
            return

    while True:
        try:
            if args.voice and voice_mod is not None:
                voice_mod.beep_start()
                ok, text, err = voice_mod.record_and_transcribe()
                voice_mod.beep_stop()
                if not ok:
                    if "voz" in (err or "").lower():
                        voice_mod.beep_error()
                    print(f"[voz] {err}")
                    continue
                print(f"Tú (voz): {text}")
                line = text
            else:
                line = input("> ")
        except (EOFError, KeyboardInterrupt):
            break
        if not line.strip():
            continue
        if line.strip().lower() in {"/ayuda", "/help", "ayuda", "help"}:
            print(AYUDA)
            continue
        if line.strip().lower() in {"salir", "exit", "quit"}:
            break
        if args.voice and voice_mod is not None:
            out = agent.procesar(line, confirm_fn=_voice_confirm if args.voice else None)
            print(f"Mochi: {out}")
            try:
                voice_mod.speak_text(out)
            except Exception as e:
                print(f"[tts] {e}")
        else:
            _stream_print(line)


if __name__ == "__main__":
    main()