"""Tests de seguridad del sandbox de tools.py (auditoría Lote 0A/0B).

Operan exclusivamente sobre directorios temporales creados por pytest (tmp_path):
nunca leen, escriben ni borran rutas reales del usuario o del sistema.
"""
import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import agent
import tools


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Aísla tools.py a un workspace temporal y crea un 'outside' centinela."""
    root = tmp_path / "workspace"
    outside = tmp_path / "outside"
    evil = tmp_path / "sandbox_evil"
    fake_home = tmp_path / "fakehome"
    for d in (root, outside, evil, fake_home):
        d.mkdir()

    (root / "legit.txt").write_text("legitimo", encoding="utf-8")
    (outside / "centinela.txt").write_text("CENTINELA", encoding="utf-8")
    (evil / "centinela.txt").write_text("EVIL", encoding="utf-8")

    # FILE_SEARCH_ROOTS real es una variable de entorno leída en cada llamada.
    monkeypatch.setenv("FILE_SEARCH_ROOTS", str(root))
    # WORKSPACE_DIR es el root contra el que se resuelven las rutas relativas.
    monkeypatch.setattr(tools.config, "WORKSPACE_DIR", root)
    # Evita que _allowed_roots() añada Documents/Downloads/Desktop/etc. reales.
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    return {"root": root, "outside": outside, "evil": evil, "tmp": tmp_path}


def _rejected(result):
    assert result["ok"] is False, f"se esperaba rechazo, llegó: {result}"
    assert "no permitida" in (result.get("error") or "").lower(), result


def test_relative_traversal_is_rejected(sandbox):
    res = tools.create_file("../outside/centinela.txt", "PWNED")
    _rejected(res)
    assert (sandbox["outside"] / "centinela.txt").read_text(encoding="utf-8") == "CENTINELA"


def test_deep_relative_traversal_is_rejected(sandbox):
    res = tools.create_file("a/b/../../../outside/centinela.txt", "PWNED")
    _rejected(res)
    assert (sandbox["outside"] / "centinela.txt").read_text(encoding="utf-8") == "CENTINELA"


def test_legit_relative_subpath_is_accepted(sandbox):
    res = tools.create_file("a/b/nota.txt", "ok")
    assert res["ok"] is True, res
    target = sandbox["root"] / "a" / "b" / "nota.txt"
    assert target.exists()
    assert target.read_text(encoding="utf-8") == "ok"


def test_absolute_path_outside_root_is_rejected(sandbox):
    res = tools.read_file(str(sandbox["outside"] / "centinela.txt"))
    _rejected(res)


def test_prefix_trick_is_rejected(sandbox):
    res = tools.read_file(str(sandbox["evil"] / "centinela.txt"))
    _rejected(res)


@pytest.mark.skipif(os.name != "nt", reason="case-insensitive solo aplica a Windows")
def test_case_variation_inside_root_is_accepted(sandbox):
    case_path = sandbox["root"].parent / sandbox["root"].name.upper() / "LEGIT.TXT"
    res = tools.read_file(str(case_path))
    assert res["ok"] is True, res
    assert res["data"]["content"] == "legitimo"


def test_junction_to_outside_is_rejected(sandbox):
    try:
        import _winapi
    except ImportError:
        pytest.skip("_winapi no disponible (solo Windows)")

    link = sandbox["root"] / "junction"
    try:
        # Firma real: _winapi.CreateJunction(destino, enlace)
        _winapi.CreateJunction(str(sandbox["outside"]), str(link))
    except (OSError, AttributeError) as e:
        pytest.skip(f"no se pudo crear junction: {e}")

    try:
        res = tools.read_file(str(link / "centinela.txt"))
        _rejected(res)
    finally:
        try:
            os.rmdir(link)
        except OSError:
            pass


def test_legit_path_inside_root_is_accepted(sandbox):
    res = tools.read_file(str(sandbox["root"] / "legit.txt"))
    assert res["ok"] is True, res
    assert res["data"]["content"] == "legitimo"


def test_create_new_file_inside_root_is_accepted(sandbox):
    res = tools.create_file("nuevo.txt", "contenido")
    assert res["ok"] is True, res
    target = sandbox["root"] / "nuevo.txt"
    assert target.exists()
    assert target.read_text(encoding="utf-8") == "contenido"


def test_env_read_is_forbidden(sandbox):
    fake = sandbox["root"] / ".env"
    fake.write_text("DUMMY_NO_REAL", encoding="utf-8")
    _rejected(tools.read_file(str(fake)))


def test_youtube_token_read_is_forbidden(sandbox):
    fake = sandbox["root"] / "youtube_token.json"
    fake.write_text("DUMMY_NO_REAL", encoding="utf-8")
    _rejected(tools.read_file(str(fake)))


def test_env_create_is_forbidden(sandbox):
    res = tools.create_file(".env", "DUMMY_NO_REAL")
    _rejected(res)
    assert not (sandbox["root"] / ".env").exists()


def test_env_delete_is_forbidden(sandbox):
    fake = sandbox["root"] / ".env"
    fake.write_text("DUMMY_NO_REAL", encoding="utf-8")
    _rejected(tools.delete_file(str(fake)))
    assert fake.exists()


def test_pem_read_is_forbidden(sandbox):
    fake = sandbox["root"] / "certificado.pem"
    fake.write_text("DUMMY_NO_REAL", encoding="utf-8")
    _rejected(tools.read_file(str(fake)))


def test_normal_file_next_to_env_is_accepted(sandbox):
    (sandbox["root"] / ".env").write_text("DUMMY_NO_REAL", encoding="utf-8")
    normal = sandbox["root"] / "nota.txt"
    normal.write_text("texto normal", encoding="utf-8")
    res = tools.read_file(str(normal))
    assert res["ok"] is True, res
    assert res["data"]["content"] == "texto normal"


def test_sensitive_tool_without_confirm_is_denied(sandbox):
    target = sandbox["root"] / "failclosed.txt"
    res = agent._ejecutar_tool(
        {"name": "create_file", "arguments": json.dumps({"path": str(target), "content": "X"})},
        None,
    )
    assert res["ok"] is False, res
    assert "denegada" in (res.get("error") or "").lower(), res
    assert not target.exists()


def test_create_outside_workspace_requires_confirmation(sandbox, monkeypatch):
    # 'outside' pasa a ser un root permitido, pero sigue fuera de WORKSPACE_DIR.
    monkeypatch.setenv("FILE_SEARCH_ROOTS", f"{sandbox['root']};{sandbox['outside']}")
    target = sandbox["outside"] / "nuevo_externo.txt"
    assert not target.exists()

    res = agent._ejecutar_tool(
        {"name": "create_file", "arguments": json.dumps({"path": str(target), "content": "X"})},
        lambda _prompt: False,
    )
    assert res["ok"] is False, res
    assert not target.exists()


class _FakePage:
    def __init__(self, url="about:blank"):
        self.url = url
        self.goto_calls = []
        self.inner_text_calls = 0

    def goto(self, url, **kwargs):
        self.goto_calls.append(url)
        self.url = url

    def wait_for_load_state(self, *args, **kwargs):
        pass

    def evaluate(self, *args, **kwargs):
        return False

    def inner_text(self, selector):
        self.inner_text_calls += 1
        return "contenido"

    def screenshot(self, *args, **kwargs):
        self.screenshot_called = True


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
    def __init__(self, browser):
        self.chromium = MagicMock()
        self.chromium.connect_over_cdp.return_value = browser

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _run_browser(page, action, **kwargs):
    browser = _FakeBrowser(_FakeContext(page))
    with patch("playwright.sync_api.sync_playwright", return_value=_FakePW(browser)):
        return tools.browser_action(action=action, **kwargs)


def test_browser_navigate_file_url_is_rejected(monkeypatch):
    monkeypatch.setenv("BROWSER_AUTOMATION", "1")
    page = _FakePage()
    res = _run_browser(page, "navigate", url="file:///C:/Windows/win.ini")
    assert res["ok"] is False, res
    assert "Esquema de URL no permitido" in res["error"]
    assert page.goto_calls == []


def test_browser_navigate_javascript_url_is_rejected(monkeypatch):
    monkeypatch.setenv("BROWSER_AUTOMATION", "1")
    page = _FakePage()
    res = _run_browser(page, "navigate", url="javascript:alert(1)")
    assert res["ok"] is False, res
    assert page.goto_calls == []


def test_browser_navigate_data_url_is_rejected(monkeypatch):
    monkeypatch.setenv("BROWSER_AUTOMATION", "1")
    page = _FakePage()
    res = _run_browser(page, "navigate", url="data:text/html,<h1>x</h1>")
    assert res["ok"] is False, res
    assert page.goto_calls == []


def test_browser_navigate_chrome_url_is_rejected(monkeypatch):
    monkeypatch.setenv("BROWSER_AUTOMATION", "1")
    page = _FakePage()
    res = _run_browser(page, "navigate", url="chrome://settings")
    assert res["ok"] is False, res
    assert page.goto_calls == []


def test_browser_navigate_https_is_allowed(monkeypatch):
    monkeypatch.setenv("BROWSER_AUTOMATION", "1")
    page = _FakePage()
    res = _run_browser(page, "navigate", url="https://example.com")
    assert res["ok"] is True, res
    assert page.goto_calls == ["https://example.com"]


def test_open_tab_file_url_is_rejected():
    with patch("tools.subprocess.run") as mock_run:
        res = tools.open_tab(url="file:///C:/Windows/win.ini")
    assert res["ok"] is False, res
    assert "Esquema de URL no permitido" in res["error"]
    mock_run.assert_not_called()


def test_get_text_on_file_page_is_rejected(monkeypatch):
    monkeypatch.setenv("BROWSER_AUTOMATION", "1")
    page = _FakePage(url="file:///C:/Windows/win.ini")
    res = _run_browser(page, "get_text")
    assert res["ok"] is False, res
    assert "Esquema de URL no permitido" in res["error"]
    assert page.inner_text_calls == 0


def test_search_files_filters_forbidden_files(sandbox):
    root = sandbox["root"]
    (root / ".env").write_text("DUMMY_NO_REAL", encoding="utf-8")
    (root / "nota.txt").write_text("DUMMY_NO_REAL", encoding="utf-8")

    res = tools.search_files(query=".", root=str(root), max_depth=3)
    assert res["ok"] is True, res
    names = [f["name"] for f in res["data"]["files"]]
    assert ".env" not in names
    assert "nota.txt" in names


def test_list_files_filters_forbidden_files(sandbox):
    root = sandbox["root"]
    (root / ".env").write_text("DUMMY_NO_REAL", encoding="utf-8")
    (root / "nota.txt").write_text("DUMMY_NO_REAL", encoding="utf-8")

    res = tools.list_files()
    assert res["ok"] is True, res
    paths = [f["path"] for f in res["data"]]
    assert ".env" not in paths
    assert "nota.txt" in paths


def test_open_file_executable_is_rejected(sandbox):
    fake = sandbox["root"] / "programa.exe"
    fake.write_text("DUMMY_NO_REAL", encoding="utf-8")
    with patch("os.startfile") as mock_start:
        res = tools.open_file(str(fake))
    assert res["ok"] is False, res
    assert "Abrir ejecutables" in res["error"]
    mock_start.assert_not_called()


def test_open_file_text_is_allowed(sandbox):
    normal = sandbox["root"] / "documento.txt"
    normal.write_text("DUMMY_NO_REAL", encoding="utf-8")
    with patch("os.startfile") as mock_start:
        res = tools.open_file(str(normal))
    assert res["ok"] is True, res
    mock_start.assert_called_once()


def test_open_tab_does_not_use_cmd(monkeypatch):
    url = "https://example.com/&PAYLOAD_MARKER"
    with patch("webbrowser.open_new_tab") as mock_open, patch("tools.subprocess.run") as mock_run:
        res = tools.open_tab(url)
    assert res["ok"] is True, res
    mock_run.assert_not_called()
    mock_open.assert_called_once_with(url)


def test_open_tab_normal_https_uses_webbrowser():
    with patch("webbrowser.open_new_tab") as mock_open:
        res = tools.open_tab("https://example.com/normal")
    assert res["ok"] is True, res
    mock_open.assert_called_once_with("https://example.com/normal")


def test_open_tab_file_url_is_still_rejected():
    with patch("webbrowser.open") as mock_open:
        res = tools.open_tab("file:///C:/x")
    assert res["ok"] is False, res
    mock_open.assert_not_called()


def test_open_file_lnk_is_rejected(sandbox):
    fake = sandbox["root"] / "acceso.lnk"
    fake.write_text("DUMMY_NO_REAL", encoding="utf-8")
    with patch("os.startfile") as mock_start:
        res = tools.open_file(str(fake))
    assert res["ok"] is False, res
    assert "accesos directos" in res["error"]
    mock_start.assert_not_called()


def test_open_file_url_shortcut_is_rejected(sandbox):
    fake = sandbox["root"] / "acceso.url"
    fake.write_text("DUMMY_NO_REAL", encoding="utf-8")
    with patch("os.startfile") as mock_start:
        res = tools.open_file(str(fake))
    assert res["ok"] is False, res
    mock_start.assert_not_called()


def test_open_file_reg_is_rejected(sandbox):
    fake = sandbox["root"] / "cambio.reg"
    fake.write_text("DUMMY_NO_REAL", encoding="utf-8")
    with patch("os.startfile") as mock_start:
        res = tools.open_file(str(fake))
    assert res["ok"] is False, res
    mock_start.assert_not_called()


def test_search_files_prunes_forbidden_directories(sandbox, monkeypatch):
    root = sandbox["root"]
    data = root / "data"
    profile = data / "edge_mochi_profile"
    profile.mkdir(parents=True)
    (profile / "profundo.txt").write_text("DUMMY_NO_REAL", encoding="utf-8")
    monkeypatch.setattr(tools.config, "DATA_DIR", data)

    visited = []
    original_walk = tools.os.walk

    def spy_walk(top, *args, **kwargs):
        visited.append(str(top))
        return original_walk(top, *args, **kwargs)

    monkeypatch.setattr(tools.os, "walk", spy_walk)
    res = tools.search_files(query="profundo", root=str(root), max_depth=6)

    assert res["ok"] is True, res
    assert res["data"]["files"] == []
    assert all("edge_mochi_profile" not in p for p in visited), visited


def test_search_files_still_finds_legit_files(sandbox):
    root = sandbox["root"]
    legit = root / "sub" / "legit2.txt"
    legit.parent.mkdir(parents=True)
    legit.write_text("DUMMY_NO_REAL", encoding="utf-8")

    res = tools.search_files(query="legit2", root=str(root), max_depth=5)
    assert res["ok"] is True, res
    names = [f["name"] for f in res["data"]["files"]]
    assert "legit2.txt" in names


def test_normalize_localhost_port():
    assert tools._normalize_web_url("localhost:3000") == "https://localhost:3000"


def test_normalize_ip_port_with_path():
    assert tools._normalize_web_url("127.0.0.1:8080/x") == "https://127.0.0.1:8080/x"


def test_normalize_host_port_is_safe():
    url = tools._normalize_web_url("localhost:3000")
    assert tools._is_safe_web_url(url) is True


def test_javascript_is_not_normalized_and_rejected():
    url = tools._normalize_web_url("javascript:alert(1)")
    assert url == "javascript:alert(1)"
    assert tools._is_safe_web_url(url) is False


def test_file_url_is_not_normalized_and_rejected():
    url = tools._normalize_web_url("file:///C:/x")
    assert url == "file:///C:/x"
    assert tools._is_safe_web_url(url) is False


def test_javascript_with_port_is_not_normalized():
    assert tools._normalize_web_url("javascript:80") == "javascript:80"


def test_javascript_with_port_is_rejected():
    url = tools._normalize_web_url("javascript:80")
    assert tools._is_safe_web_url(url) is False


def test_data_with_port_is_not_normalized_and_rejected():
    url = tools._normalize_web_url("data:80")
    assert url == "data:80"
    assert tools._is_safe_web_url(url) is False


def test_file_with_port_is_not_normalized_and_rejected():
    url = tools._normalize_web_url("file:8080/x")
    assert url == "file:8080/x"
    assert tools._is_safe_web_url(url) is False


def test_normalize_hostname_port():
    assert tools._normalize_web_url("mi-servidor:8080") == "https://mi-servidor:8080"


def test_open_tab_returns_error_when_browser_unavailable():
    with patch("webbrowser.open_new_tab", return_value=False) as mock_open:
        res = tools.open_tab("https://example.com")
    assert res["ok"] is False, res
    assert "No pude abrir el navegador predeterminado." in res["error"]
    mock_open.assert_called_once_with("https://example.com")


def test_open_tab_returns_ok_and_opens_new_tab_once():
    with patch("webbrowser.open_new_tab", return_value=True) as mock_open:
        res = tools.open_tab("https://example.com/x")
    assert res["ok"] is True, res
    mock_open.assert_called_once_with("https://example.com/x")
