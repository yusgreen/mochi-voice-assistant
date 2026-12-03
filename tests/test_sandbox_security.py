"""Tests de seguridad del sandbox de tools.py (auditoría Lote 0A/0B).

Operan exclusivamente sobre directorios temporales creados por pytest (tmp_path):
nunca leen, escriben ni borran rutas reales del usuario o del sistema.
"""
import json
import os
from pathlib import Path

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
