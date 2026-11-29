import asyncio, time, edge_tts

async def medir(texto):
    t0 = time.perf_counter()
    primero = None
    async for c in edge_tts.Communicate(texto, "es-ES-AlvaroNeural").stream():
        if c["type"] == "audio" and primero is None:
            primero = time.perf_counter() - t0
    return primero, time.perf_counter() - t0

async def main():
    for s in ["Hola.",
              "Son las dos y media de la tarde.",
              "Claro, puedo ayudarte con eso. Dime qué necesitas y lo hacemos ahora mismo."]:
        p, total = await medir(s)
        print(f"{len(s):3d} car | primer audio {p:.2f}s | total {total:.2f}s")

asyncio.run(main())