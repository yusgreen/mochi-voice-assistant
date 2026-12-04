"""Tests del flujo de navegador y de los mensajes de error amigables."""
from unittest.mock import MagicMock, patch

import tools


class _FakePage:
    def __init__(self, url="https://example.com"):
        self.url = url
        self.goto_calls = []

    def goto(self, url, **kwargs):
        self.goto_calls.append(url)
        self.url = url

    def wait_for_load_state(self, *args, **kwargs):
        pass

    def evaluate(self, *args, **kwargs):
        return False


class _FakeContext:
    def __init__(self, page):
        self.page = page
        self.pages = [page]

    def new_page(self):
        return self.page


class _FakeBrowser:
    def __init__(self, ctx):
        self.contexts = [ctx]

    def close(self):
        pass


class _FakePW:
    def __init__(self, browser=None, connect_error=None):
        self.chromium = MagicMock()
        if connect_error is not None:
            self.chromium.connect_over_cdp.side_effect = connect_error
        else:
            self.chromium.connect_over_cdp.return_value = browser

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _run(page, action, connect_error=None, **kwargs):
    browser = _FakeBrowser(_FakeContext(page))
    pw = _FakePW(browser=browser, connect_error=connect_error)
    with patch("playwright.sync_api.sync_playwright", return_value=pw):
        return tools.browser_action(action=action, **kwargs)


def test_open_tab_rejects_file_url_before_opening():
    with patch("webbrowser.open_new_tab") as mock_open:
        res = tools.open_tab("file:///C:/x")
    assert res["ok"] is False, res
    assert "Esquema de URL no permitido" in res["error"]
    mock_open.assert_not_called()


def test_open_tab_without_url_uses_ctrl_t():
    with patch("ctypes.windll.user32.keybd_event") as mock_key, \
            patch("webbrowser.open_new_tab") as mock_open, \
            patch("tools.time.sleep"):
        res = tools.open_tab()
    assert res["ok"] is True, res
    assert mock_key.call_count == 4
    mock_open.assert_not_called()


def test_type_timeout_returns_friendly_error(monkeypatch):
    monkeypatch.setenv("BROWSER_AUTOMATION", "1")
    page = _FakePage()
    page.fill = MagicMock(
        side_effect=TimeoutError("Timeout 15000ms exceeded. Call log: locator('#user')")
    )
    res = _run(page, "type", selector="#user", text="hola")
    assert res["ok"] is False, res
    assert res["error"] == (
        "No pude interactuar con la pagina. Puede que no haya terminado de cargar "
        "o que el elemento no exista."
    )
    assert "Timeout" not in res["error"]
    assert "locator" not in res["error"]


def test_navigate_cdp_connection_error_is_friendly(monkeypatch):
    monkeypatch.setenv("BROWSER_AUTOMATION", "1")
    page = _FakePage()
    res = _run(
        page,
        "navigate",
        connect_error=ConnectionError(
            "connect ECONNREFUSED --remote-debugging-port=9222 C:\\Users\\x"
        ),
        url="https://example.com",
    )
    assert res["ok"] is False, res
    assert res["error"] == (
        "No pude conectar al navegador. Verifica que Edge este abierto con "
        "depuracion remota."
    )
    assert "Traceback" not in res["error"]
    assert "--remote" not in res["error"]


def test_click_generic_error_is_friendly(monkeypatch):
    monkeypatch.setenv("BROWSER_AUTOMATION", "1")
    page = _FakePage()
    page.click = MagicMock(
        side_effect=RuntimeError("Traceback ... selector=#secreto C:\\Users\\x")
    )
    res = _run(page, "click", selector="#secreto")
    assert res["ok"] is False, res
    assert res["error"] == "Ocurrio un error al automatizar el navegador."
    assert "Traceback" not in res["error"]
    assert "#secreto" not in res["error"]
