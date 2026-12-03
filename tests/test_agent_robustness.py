"""Tests de robustez del agente: confirmacion de energia y snapshot de YouTube."""
import threading
from unittest.mock import MagicMock, patch

import agent


def _power_reg(fake):
    return {"system_power": {"fn": fake, "sensitive": True, "schema": {}}}


def test_fast_power_denied_by_confirm():
    fake = MagicMock(return_value={"ok": True, "data": "x", "error": None})
    with patch.dict(agent.TOOL_REGISTRY, _power_reg(fake), clear=False):
        out = agent._run_fast_power("shutdown", "Apagando en 30 s.", lambda _prompt: False)
    assert out == "Acción cancelada."
    fake.assert_not_called()


def test_fast_power_denied_without_confirm_fn():
    fake = MagicMock(return_value={"ok": True, "data": "x", "error": None})
    with patch.dict(agent.TOOL_REGISTRY, _power_reg(fake), clear=False):
        out = agent._run_fast_power("shutdown", "Apagando en 30 s.", None)
    assert out == "Acción cancelada."
    fake.assert_not_called()


def test_fast_power_confirmed_runs_once():
    fake = MagicMock(return_value={"ok": True, "data": "x", "error": None})
    confirm = MagicMock(return_value=True)
    with patch.dict(agent.TOOL_REGISTRY, _power_reg(fake), clear=False):
        out = agent._run_fast_power("shutdown", "Apagando en 30 s.", confirm)
    assert out == "Apagando en 30 s."
    assert confirm.call_count == 1
    fake.assert_called_once_with(action="shutdown")


def test_text_mode_fast_power_does_not_use_voice(monkeypatch):
    monkeypatch.setenv("SYSTEM_POWER", "1")
    fake = MagicMock(return_value={"ok": True, "data": "x", "error": None})
    with patch.dict(agent.TOOL_REGISTRY, _power_reg(fake), clear=False), \
            patch("builtins.input", return_value="s"), \
            patch("voice.confirm_by_voice", side_effect=AssertionError("no debe usarse voz")), \
            patch("agent.memory.append_history"):
        out = agent.procesar("apaga el equipo")
    assert out == "Apagando en 30 s."
    fake.assert_called_once_with(action="shutdown")


def test_remember_youtube_results_rebinds():
    before = agent._LAST_YT_RESULTS
    agent._remember_youtube_results(
        {"ok": True, "data": {"results": [{"url": "https://example.com/v"}]}}
    )
    assert agent._LAST_YT_RESULTS is not before
    assert id(agent._LAST_YT_RESULTS) != id(before)
    assert [r["url"] for r in agent._LAST_YT_RESULTS] == ["https://example.com/v"]


def test_concurrent_reads_see_complete_snapshots():
    agent._LAST_YT_RESULTS = [{"url": "https://example.com/init"}]
    errors = []
    reads = []

    def writer():
        for i in range(500):
            agent._LAST_YT_RESULTS = [{"url": "https://example.com/%d" % i}]

    def reader():
        for _ in range(500):
            try:
                results = agent._LAST_YT_RESULTS
                assert isinstance(results, list)
                assert len(results) == 1
                assert isinstance(results[0], dict)
                reads.append(len(results))
            except Exception as e:
                errors.append(e)

    t1 = threading.Thread(target=writer)
    t2 = threading.Thread(target=reader)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert errors == []
    assert len(reads) == 500
    assert all(n == 1 for n in reads)
