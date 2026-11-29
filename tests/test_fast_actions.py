"""Regresiones para las cuatro mejoras de respuesta rápida."""
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import agent
import config
import continuous_agent
import llm
import memory
import tools
import tts_stream
from tools import TOOL_REGISTRY


def _resp(content=None, tool_calls=None):
    return {"ok": True, "content": content, "tool_calls": tool_calls,
            "finish_reason": "stop", "error": None, "usage": None}


_YT_RESULTS = [
    {"title": "Uno", "url": "https://www.youtube.com/watch?v=uno", "views": "100"},
    {"title": "Dos", "url": "https://www.youtube.com/watch?v=dos", "views": "500"},
    {"title": "Tres", "url": "https://www.youtube.com/watch?v=tres", "views": "200"},
]


class _FakePage:
    def __init__(self):
        self.url = "about:blank"
        self.goto_calls = []

    def goto(self, url, **kwargs):
        self.goto_calls.append((url, kwargs))
        self.url = url

    def wait_for_load_state(self, *args, **kwargs):
        pass

    def evaluate(self, *args, **kwargs):
        return False


class _FakeContext:
    def __init__(self):
        self.pages = [_FakePage()]
        self.new_pages = []

    def new_page(self):
        page = _FakePage()
        self.new_pages.append(page)
        self.pages.append(page)
        return page


class _FakeBrowser:
    def __init__(self, ctx):
        self.contexts = [ctx]
        self.closed = False

    def close(self):
        self.closed = True


class _FakePW:
    def __init__(self, browser):
        self.chromium = MagicMock()
        self.chromium.connect_over_cdp.return_value = browser

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FastActionsTests(unittest.TestCase):
    def setUp(self):
        os.environ["FAST_PATHS"] = "1"
        os.environ["BROWSER_AUTOMATION"] = "0"
        os.environ["HISTORY_WINDOW"] = "20"
        os.environ["MAX_TOOL_ITERATIONS"] = "5"
        os.environ["TOOL_SUBSET"] = "1"
        agent._LAST_YT_RESULTS = []
        agent._TOOL_GROUP_STATE = {"groups": set(), "turns": 0}
        tools._MOCHI_PAGES.clear()

        self.tmpdir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmpdir.name) / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._orig_data_dir = config.DATA_DIR
        self._orig_memory_json = config.MEMORY_JSON
        self._orig_workspace_dir = config.WORKSPACE_DIR
        config.DATA_DIR = self.data_dir
        config.MEMORY_JSON = self.data_dir / "memory.json"
        config.WORKSPACE_DIR = Path(self.tmpdir.name) / "workspace"
        memory.save({"user": {"name": None}, "history": [], "notes": []})

    def tearDown(self):
        config.DATA_DIR = self._orig_data_dir
        config.MEMORY_JSON = self._orig_memory_json
        config.WORKSPACE_DIR = self._orig_workspace_dir
        self.tmpdir.cleanup()
        agent._LAST_YT_RESULTS = []
        agent._TOOL_GROUP_STATE = {"groups": set(), "turns": 0}
        tools._MOCHI_PAGES.clear()
        for k in ("FAST_PATHS", "BROWSER_AUTOMATION", "HISTORY_WINDOW", "MAX_TOOL_ITERATIONS",
                  "YOUTUBE_API_KEY", "TOOL_SUBSET"):
            os.environ.pop(k, None)

    def _volume_registry(self, fake):
        return {
            "system_volume": {"fn": fake, "sensitive": False,
                              "schema": TOOL_REGISTRY["system_volume"]["schema"]},
            "browser_action": {"fn": MagicMock(return_value={"ok": True, "data": {}, "error": None}),
                              "sensitive": True,
                              "schema": TOOL_REGISTRY["browser_action"]["schema"]},
        }

    # 1. Navegador instantáneo
    def test_navigate_uses_domcontentloaded(self):
        ctx = _FakeContext()
        browser = _FakeBrowser(ctx)
        os.environ["BROWSER_AUTOMATION"] = "1"
        with patch("playwright.sync_api.sync_playwright", return_value=_FakePW(browser)):
            res = tools.browser_action(action="navigate", url="https://www.youtube.com/watch?v=uno")
        self.assertTrue(res.get("ok"), res)
        self.assertEqual(len(ctx.new_pages), 1)
        url, kwargs = ctx.new_pages[0].goto_calls[0]
        self.assertEqual(url, "https://www.youtube.com/watch?v=uno")
        self.assertEqual(kwargs.get("wait_until"), "domcontentloaded")
        self.assertLessEqual(kwargs.get("timeout", 99999), 15000)

    # 2. Atajo "pon el primero"
    def test_youtube_pick_first_without_llm(self):
        agent._LAST_YT_RESULTS = _YT_RESULTS
        fake = MagicMock(return_value={"ok": True, "data": "Navegado", "error": None})
        os.environ["BROWSER_AUTOMATION"] = "1"
        reg = {"browser_action": {"fn": fake, "sensitive": True, "schema": {}}}
        with patch("agent._cdp_available", return_value=True), patch.dict(agent.TOOL_REGISTRY, reg, clear=False), patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("pon el primero")
        self.assertEqual(out, "Abriendo el primero.")
        fake.assert_called_once_with(action="navigate", url=_YT_RESULTS[0]["url"])
        mock_chat.assert_not_called()

    def test_youtube_pick_most_viewed(self):
        agent._LAST_YT_RESULTS = _YT_RESULTS
        fake = MagicMock(return_value={"ok": True, "data": "Navegado", "error": None})
        os.environ["BROWSER_AUTOMATION"] = "1"
        reg = {"browser_action": {"fn": fake, "sensitive": True, "schema": {}}}
        with patch("agent._cdp_available", return_value=True), patch.dict(agent.TOOL_REGISTRY, reg, clear=False), patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("pon el de más vistas")
        self.assertEqual(out, "Abriendo el de más vistas.")
        fake.assert_called_once_with(action="navigate", url=_YT_RESULTS[1]["url"])
        mock_chat.assert_not_called()

    def test_youtube_pick_last(self):
        agent._LAST_YT_RESULTS = _YT_RESULTS
        fake = MagicMock(return_value={"ok": True, "data": "Navegado", "error": None})
        os.environ["BROWSER_AUTOMATION"] = "1"
        reg = {"browser_action": {"fn": fake, "sensitive": True, "schema": {}}}
        with patch("agent._cdp_available", return_value=True), patch.dict(agent.TOOL_REGISTRY, reg, clear=False), patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("abre el último vídeo")
        self.assertEqual(out, "Abriendo el último.")
        fake.assert_called_once_with(action="navigate", url=_YT_RESULTS[-1]["url"])
        mock_chat.assert_not_called()

    def test_youtube_pick_falls_back_to_webbrowser(self):
        agent._LAST_YT_RESULTS = _YT_RESULTS
        os.environ["BROWSER_AUTOMATION"] = "0"
        reg = {"browser_action": {"fn": MagicMock(), "sensitive": True, "schema": {}}}
        with patch.dict(agent.TOOL_REGISTRY, reg, clear=False), \
                patch("webbrowser.open") as mock_wb, patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("pon el segundo")
        self.assertEqual(out, "Abriendo el segundo.")
        mock_wb.assert_called_once_with(_YT_RESULTS[1]["url"])
        mock_chat.assert_not_called()

    def test_youtube_results_remembered_from_tool(self):
        fake = MagicMock(return_value={
            "ok": True,
            "data": {"query": "gatos", "count": 3, "results": _YT_RESULTS},
            "error": None,
        })
        reg = {"youtube_search": {"fn": fake, "sensitive": False,
                                  "schema": TOOL_REGISTRY["youtube_search"]["schema"]}}
        with patch.dict(agent.TOOL_REGISTRY, reg, clear=False), patch("agent.llm.chat") as mock_chat:
            mock_chat.side_effect = [
                _resp(tool_calls=[{"id": "t1", "name": "youtube_search",
                                   "arguments": '{"query":"gatos"}'}]),
                _resp(content="¿Cuál quieres ver?"),
            ]
            agent.procesar("busca videos de gatos")
        self.assertEqual(agent._LAST_YT_RESULTS, _YT_RESULTS)

    def test_youtube_pick_without_results_message(self):
        with patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("pon el primero")
        self.assertEqual(out, "No tengo resultados a la vista. Primero pídeme una búsqueda.")
        mock_chat.assert_not_called()

    def test_navigate_reuses_same_tab(self):
        ctx = _FakeContext()
        browser = _FakeBrowser(ctx)
        os.environ["BROWSER_AUTOMATION"] = "1"
        tools._MOCHI_PAGES.clear()
        with patch("playwright.sync_api.sync_playwright", return_value=_FakePW(browser)):
            r1 = tools.browser_action(action="navigate", url="https://a")
            r2 = tools.browser_action(action="navigate", url="https://b")
        self.assertTrue(r1.get("ok"), r1)
        self.assertTrue(r2.get("ok"), r2)
        self.assertEqual(len(ctx.new_pages), 1)
        self.assertEqual(ctx.new_pages[0].goto_calls[-1][0], "https://b")

    def test_fast_search_then_put_first(self):
        agent._LAST_YT_RESULTS = []
        os.environ["BROWSER_AUTOMATION"] = "0"
        fake_yt = MagicMock(return_value={
            "ok": True,
            "data": {"results": [{"title": "Gato", "url": "https://youtu.be/1", "views": "10"}]},
            "error": None,
        })
        reg = {"youtube_search": {"fn": fake_yt, "sensitive": False, "schema": {}}}
        with patch.dict(agent.TOOL_REGISTRY, reg, clear=False), patch("webbrowser.open") as mock_wb:
            out1 = agent.procesar("busca gatos en youtube")
            self.assertEqual(out1, "Buscando gatos en YouTube.")
            fake_yt.assert_called_once_with(query="gatos", max_results=3)
            with patch("agent.llm.chat") as mock_chat:
                out2 = agent.procesar("pon el primero")
            self.assertEqual(out2, "Abriendo el primero.")
            mock_wb.assert_called_with("https://youtu.be/1")

    def test_fast_search_cdp_down_falls_back(self):
        os.environ["BROWSER_AUTOMATION"] = "1"
        with patch("agent._cdp_available", return_value=False), patch("webbrowser.open") as mock_wb:
            out = agent.procesar("busca gatos en youtube")
        self.assertEqual(out, "Buscando gatos en YouTube.")
        mock_wb.assert_called_once()

    def test_fast_open_youtube_cdp_down_falls_back(self):
        os.environ["BROWSER_AUTOMATION"] = "1"
        fake_app = MagicMock()
        with patch("agent._find_app", return_value={"name": "youtube"}), \
             patch("agent._cdp_available", return_value=False), \
             patch.dict(agent.TOOL_REGISTRY, {"open_app": {"fn": fake_app, "sensitive": False, "schema": {}}}, clear=False), \
             patch("webbrowser.open") as mock_wb:
            out = agent.procesar("abre youtube")
        self.assertEqual(out, "Abriendo youtube.")
        fake_app.assert_not_called()
        mock_wb.assert_called_once_with("https://www.youtube.com")

    def test_fast_youtube_pick_from_page_with_cdp(self):
        os.environ["BROWSER_AUTOMATION"] = "1"
        agent._LAST_YT_RESULTS = []
        fake_ba = MagicMock(return_value={"ok": True, "data": {}, "error": None})
        reg = {"browser_action": {"fn": fake_ba, "sensitive": True, "schema": {}}}
        with patch("agent._cdp_available", return_value=True), patch.dict(agent.TOOL_REGISTRY, reg, clear=False), patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("pon el primero")
        self.assertEqual(out, "Abriendo el primero.")
        fake_ba.assert_called_once_with(action="click", selector="ytd-video-renderer a#video-title", index=0)
        mock_chat.assert_not_called()

    def test_fast_youtube_pick_no_cdp_message(self):
        os.environ["BROWSER_AUTOMATION"] = "1"
        agent._LAST_YT_RESULTS = []
        with patch("agent._cdp_available", return_value=False), patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("pon el primero")
        self.assertEqual(out, "No tengo resultados a la vista. Primero pídeme una búsqueda.")
        mock_chat.assert_not_called()

    def test_ensure_cdp_already_open(self):
        with patch("tools._cdp_available", return_value=True), patch("tools._find_msedge") as mock_find, patch("subprocess.Popen") as mock_popen:
            self.assertTrue(tools._ensure_cdp())
        mock_find.assert_not_called()
        mock_popen.assert_not_called()

    def test_ensure_cdp_launches_edge_when_closed(self):
        with patch.dict(os.environ, {"BROWSER_AUTO_LAUNCH": "1", "CDP_PORT": "9222"}), patch("tools._cdp_available", side_effect=[False, True]), patch("tools._find_msedge", return_value="C:/Edge/msedge.exe"), patch("subprocess.Popen") as mock_popen, patch("time.sleep"):
            self.assertTrue(tools._ensure_cdp())
        mock_popen.assert_called_once()

    def test_ensure_cdp_no_auto_launch(self):
        with patch.dict(os.environ, {"BROWSER_AUTO_LAUNCH": "0"}), patch("tools._cdp_available", return_value=False), patch("tools._find_msedge") as mock_find, patch("subprocess.Popen") as mock_popen:
            self.assertFalse(tools._ensure_cdp())
        mock_find.assert_not_called()
        mock_popen.assert_not_called()

    def test_ensure_cdp_no_msedge(self):
        with patch("tools._cdp_available", return_value=False), patch("tools._find_msedge", return_value=None), patch("subprocess.Popen") as mock_popen:
            self.assertFalse(tools._ensure_cdp())
        mock_popen.assert_not_called()

    def test_three_youtube_commands_one_tab(self):
        os.environ["BROWSER_AUTOMATION"] = "1"
        agent._LAST_YT_RESULTS = _YT_RESULTS
        ctx = _FakeContext()
        browser = _FakeBrowser(ctx)
        fake_ba = MagicMock(return_value={"ok": True, "data": "Navegado", "error": None})
        reg = {"browser_action": {"fn": fake_ba, "sensitive": True, "schema": {}}}
        with patch("agent._cdp_available", return_value=True), patch("playwright.sync_api.sync_playwright", return_value=_FakePW(browser)), patch.dict(agent.TOOL_REGISTRY, reg, clear=False):
            agent.procesar("abre youtube")
            agent.procesar("busca gatos en youtube")
            agent.procesar("pon el primero")
        self.assertLessEqual(len(ctx.new_pages), 1)

    # 3. Despertar estando despierta
    def test_wake_when_awake_detection(self):
        for text in ("Mochi, despierta", "despierta", "oye mochi, despiértate",
                     "arriba", "mochi ya puedes escuchar", "Despierta."):
            with self.subTest(text=text):
                self.assertTrue(continuous_agent._is_wake_when_awake(text), text)
        for text in ("levanta el volumen", "mochi levanta el volumen",
                     "arriba la música", "mochi, abre youtube", "hola"):
            with self.subTest(text=text):
                self.assertFalse(continuous_agent._is_wake_when_awake(text), text)

    # 4. Volumen "todo" / "bajes"
    def test_volume_todo_no_llm(self):
        fake = MagicMock(return_value={"ok": True, "data": "Volumen bajado (50 pasos, ~100%).",
                                       "error": None})
        with patch.dict(agent.TOOL_REGISTRY, self._volume_registry(fake), clear=False), \
                patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("baja todo el volumen")
        self.assertIn("50 pasos", out)
        fake.assert_called_once_with(action="down", steps=50)
        mock_chat.assert_not_called()

    def test_volume_bajes_todo_no_llm(self):
        fake = MagicMock(return_value={"ok": True, "data": "Volumen bajado (50 pasos, ~100%).",
                                       "error": None})
        with patch.dict(agent.TOOL_REGISTRY, self._volume_registry(fake), clear=False), \
                patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("dije que bajes todo")
        self.assertIn("50 pasos", out)
        fake.assert_called_once_with(action="down", steps=50)
        mock_chat.assert_not_called()

    def test_volume_baja_mas_is_down(self):
        fake = MagicMock(return_value={"ok": True, "data": "Volumen bajado (5 pasos, ~10%).",
                                       "error": None})
        with patch.dict(agent.TOOL_REGISTRY, self._volume_registry(fake), clear=False), \
                patch("agent.llm.chat") as mock_chat:
            agent.procesar("baja más el volumen")
        fake.assert_called_once_with(action="down", steps=5)
        mock_chat.assert_not_called()

    def test_volume_video_still_not_hijacked(self):
        os.environ["BROWSER_AUTOMATION"] = "1"
        vol = MagicMock(return_value={"ok": True, "data": "Volumen bajado", "error": None})
        with patch.dict(agent.TOOL_REGISTRY, self._volume_registry(vol), clear=False), \
                patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("baja todo el volumen del video")
        self.assertNotIn("50 pasos", out)
        vol.assert_not_called()


    # Tanda 2: precarga ordenada y silenciosa
    def test_preload_loads_model_before_phrases(self):
        fake = MagicMock()
        fake._tts_backend_name.return_value = "piper"
        with patch("continuous_agent.tts_stream", fake):
            continuous_agent._preload_tts(["Listo."])
        names = [c[0] for c in fake.mock_calls if c[0] in
                 ("_tts_backend_name", "_get_piper_voice", "preload_phrases")]
        self.assertEqual(names, ["_tts_backend_name", "_get_piper_voice", "preload_phrases"])

    def test_preload_logs_go_to_debug(self):
        def fake_cache(text, voice=None, rate=None):
            tts_stream._log_synth("sintetizando %s", text)

        with patch("tts_stream.cache_phrase", side_effect=fake_cache):
            with self.assertLogs("tts_stream", level="DEBUG") as cm:
                tts_stream.preload_phrases(["Listo."])
        self.assertTrue(cm.records)
        self.assertTrue(all(r.levelno == logging.DEBUG for r in cm.records))
        with self.assertLogs("tts_stream", level="INFO") as cm2:
            tts_stream._log_synth("síntesis normal")
        self.assertTrue(any(r.levelno == logging.INFO for r in cm2.records))

    # Tanda 2: solo 3 resultados de YouTube
    def test_youtube_search_defaults_to_three(self):
        os.environ["YOUTUBE_API_KEY"] = "fake"

        class _Resp:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(self.payload).encode("utf-8")

        calls = []

        def fake_urlopen(req, timeout=None):
            calls.append(req.full_url)
            if "search" in req.full_url:
                items = [{
                    "id": {"videoId": "v%d" % i},
                    "snippet": {"title": "T%d" % i, "channelTitle": "C",
                                "publishedAt": "2024-01-01T00:00:00Z"},
                } for i in range(5)]
                return _Resp({"items": items})
            return _Resp({"items": []})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = tools.youtube_search("gatos")
        self.assertTrue(res.get("ok"), res)
        self.assertEqual(res["data"]["count"], 3)
        self.assertIn("maxResults=3", calls[0])
        self.assertEqual(
            tools.TOOL_REGISTRY["youtube_search"]["schema"]["properties"]["max_results"]["default"],
            3,
        )

    def test_prompt_limits_spoken_youtube_results(self):
        self.assertIn("3 primeros resultados", llm.build_system_prompt())

    # Tanda 2: "omite el vídeo" = siguiente
    def test_omit_video_goes_to_next(self):
        os.environ["BROWSER_AUTOMATION"] = "1"
        fake = MagicMock(return_value={"ok": True, "data": {}, "error": None})
        reg = {"browser_action": {"fn": fake, "sensitive": True, "schema": {}}}
        with patch.dict(agent.TOOL_REGISTRY, reg, clear=False), patch("agent.llm.chat") as mock_chat:
            out = agent.procesar("quiero que omitas el vídeo")
        self.assertEqual(out, "Siguiente video.")
        fake.assert_called_once_with(action="video_control", text="next")
        mock_chat.assert_not_called()

    def test_omit_ad_still_uses_skip_ad(self):
        os.environ["BROWSER_AUTOMATION"] = "1"
        self.assertIsNone(agent._fast_video("omite el anuncio del video"))
        fake = MagicMock(return_value={"ok": True, "data": {}, "error": None})
        reg = {"browser_action": {"fn": fake, "sensitive": True, "schema": {}}}
        with patch.dict(agent.TOOL_REGISTRY, reg, clear=False), patch("agent.llm.chat") as mock_chat:
            mock_chat.side_effect = [
                _resp(tool_calls=[{"id": "t1", "name": "browser_action",
                                   "arguments": '{"action":"skip_ad"}'}]),
                _resp(content="Anuncio omitido."),
            ]
            out = agent.procesar("omite el anuncio del video")
        self.assertEqual(out, "Anuncio omitido.")
        fake.assert_called_once_with(action="skip_ad")


def _tool_names(call):
    tools = None
    if hasattr(call, "kwargs"):
        tools = call.kwargs.get("tools")
    if tools is None and hasattr(call, "args") and len(call.args) > 1:
        tools = call.args[1]
    names = []
    for t in (tools or []):
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and "name" in fn:
            names.append(fn["name"])
    return names


class ToolSubsetTests(unittest.TestCase):
    def setUp(self):
        os.environ["FAST_PATHS"] = "1"
        os.environ["TOOL_SUBSET"] = "1"
        os.environ["HISTORY_WINDOW"] = "20"
        os.environ["MAX_TOOL_ITERATIONS"] = "5"
        agent._LAST_YT_RESULTS = []
        agent._TOOL_GROUP_STATE = {"groups": set(), "turns": 0}
        tools._MOCHI_PAGES.clear()

        self.tmpdir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmpdir.name) / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._orig_data_dir = config.DATA_DIR
        self._orig_memory_json = config.MEMORY_JSON
        self._orig_workspace_dir = config.WORKSPACE_DIR
        config.DATA_DIR = self.data_dir
        config.MEMORY_JSON = self.data_dir / "memory.json"
        config.WORKSPACE_DIR = Path(self.tmpdir.name) / "workspace"
        memory.save({"user": {"name": None}, "history": [], "notes": []})

    def tearDown(self):
        config.DATA_DIR = self._orig_data_dir
        config.MEMORY_JSON = self._orig_memory_json
        config.WORKSPACE_DIR = self._orig_workspace_dir
        self.tmpdir.cleanup()
        for k in ("FAST_PATHS", "TOOL_SUBSET", "HISTORY_WINDOW", "MAX_TOOL_ITERATIONS"):
            os.environ.pop(k, None)
        agent._TOOL_GROUP_STATE = {"groups": set(), "turns": 0}

    def test_subset_excludes_youtube_for_time(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.return_value = _resp(content="Son las 10:00.")
            agent.procesar("qué hora es")
        names = _tool_names(mock_chat.call_args)
        self.assertNotIn("youtube_search", names)
        self.assertIn("get_time", names)

    def test_subset_includes_youtube_for_search(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.return_value = _resp(content="ok")
            agent.procesar("encuentra videos de gatos")
        names = _tool_names(mock_chat.call_args)
        self.assertIn("youtube_search", names)

    def test_subset_keeps_youtube_after_previous_search(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.return_value = _resp(content="ok")
            agent.procesar("encuentra videos de gatos")
            agent.procesar("ponlo")
        names = _tool_names(mock_chat.call_args_list[-1])
        self.assertIn("youtube_search", names)

    def test_subset_retries_on_unknown_tool_once(self):
        with patch("agent.llm.chat") as mock_chat:
            mock_chat.side_effect = [
                _resp(tool_calls=[{"id": "t1", "name": "foo_tool", "arguments": "{}"}]),
                _resp(content="Listo."),
            ]
            out = agent.procesar("haz algo")
        self.assertEqual(out, "Listo.")
        self.assertEqual(mock_chat.call_count, 2)
        first = _tool_names(mock_chat.call_args_list[0])
        second = _tool_names(mock_chat.call_args_list[1])
        self.assertLess(len(first), len(second))
        self.assertIn("run_script", second)

    def test_subset_union_covers_all_tools(self):
        chosen = set(agent._CORE_TOOLS)
        for _kw, tools in agent._TOOL_GROUPS.values():
            chosen |= set(tools)
        self.assertEqual(chosen, set(agent.TOOL_REGISTRY.keys()))

    def test_delete_note_is_sent(self):
        with patch("agent.llm.chat") as mock_chat, patch("memory.delete_note", return_value=True):
            mock_chat.side_effect = [
                _resp(tool_calls=[{"id": "t1", "name": "delete_note", "arguments": '{"note_id":"abc"}'}]),
                _resp(content="Nota borrada."),
            ]
            out = agent.procesar("borra la nota abc", confirm_fn=lambda p: True)
        self.assertEqual(out, "Nota borrada.")
        names = _tool_names(mock_chat.call_args_list[0])
        self.assertIn("delete_note", names)


if __name__ == "__main__":
    unittest.main()
