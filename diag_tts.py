"""Diagnóstico de audio/TTS. Ejecutar: python diag_tts.py"""
import asyncio
import os
import time

import edge_tts
import winsound


async def synth(path):
    communicate = edge_tts.Communicate("Hola, esto es una prueba de audio de Mochi.", "es-ES-AlvaroNeural")
    await communicate.save(path)


def main():
    print("1) Beep de prueba (deberías oír un pitido)...")
    try:
        winsound.Beep(880, 300)
        print("   beep OK")
    except Exception as e:
        print("   beep FAIL:", e)

    path = os.path.abspath("debug_tts.mp3")
    print("2) Sintetizando a", path)
    t0 = time.time()
    asyncio.run(synth(path))
    print(f"   sintesis: {time.time()-t0:.2f}s, size={os.path.getsize(path)} bytes")

    print("3) Intentando reproducir con WMP COM...")
    try:
        import win32com.client
        player = win32com.client.Dispatch("WMPlayer.OCX")
        player.URL = path
        player.controls.play()
        time.sleep(0.5)
        print("   playState inicial:", player.playState)
        for i in range(50):
            time.sleep(0.1)
            st = player.playState
            if st in (1, 8):
                print("   terminado en playState", st, "tras", i*0.1+0.5, "s")
                break
        else:
            print("   no terminó en 5s, playState=", player.playState)
        player.controls.stop()
    except Exception as e:
        print("   WMP FAIL:", repr(e))

    print("4) Abriendo con el reproductor por defecto del sistema...")
    try:
        os.startfile(path)
        print("   os.startfile OK (debería abrirse un reproductor)")
    except Exception as e:
        print("   os.startfile FAIL:", repr(e))


if __name__ == "__main__":
    main()
