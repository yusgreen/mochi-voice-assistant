# bench_schema.py
import time, statistics, llm, agent
from tools import TOOL_REGISTRY

core = {k: v for k, v in TOOL_REGISTRY.items()
        if k in {"open_app","get_time","get_date","add_note","list_notes",
                 "search_notes","set_user_name","system_volume"}}
msgs = [{"role": "system", "content": llm.build_system_prompt()},
        {"role": "user", "content": "hola, ¿cómo estás?"}]

for nombre, reg in (("completo", TOOL_REGISTRY), ("núcleo", core)):
    t = []
    for _ in range(5):
        t0 = time.perf_counter()
        llm.chat(msgs, tools=llm.tools_to_openai(reg), stream=False)
        t.append(time.perf_counter() - t0)
    print(nombre, len(reg), "tools", "mediana %.2fs" % statistics.median(t))