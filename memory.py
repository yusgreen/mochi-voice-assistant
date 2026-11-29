"""Persistencia JSON con escritura atómica."""
import json
import logging
import os
import tempfile
import uuid
from datetime import datetime, timezone

import config

logger = logging.getLogger(__name__)


def _default_data() -> dict:
    return {"user": {"name": None}, "history": [], "notes": []}


def _memory_json_path():
    return config.MEMORY_JSON


def _data_dir():
    return config.DATA_DIR


def load() -> dict:
    """Carga MEMORY_JSON. Nunca lanza; devuelve default si falta/corrupto."""
    mem_path = _memory_json_path()
    if not mem_path.exists():
        return _default_data()
    try:
        data = json.loads(mem_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("memory.json corrupto o ilegible: %s", e)
        return _default_data()
    if not isinstance(data, dict):
        logger.warning("memory.json no es un objeto; usando default.")
        return _default_data()
    data.setdefault("user", {"name": None})
    if not isinstance(data["user"], dict):
        data["user"] = {"name": None}
    data["user"].setdefault("name", None)
    data.setdefault("history", [])
    data.setdefault("notes", [])
    if not isinstance(data["history"], list):
        data["history"] = []
    if not isinstance(data["notes"], list):
        data["notes"] = []
    return data


def save(data: dict) -> None:
    """Escritura atómica a MEMORY_JSON."""
    data_dir = _data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=data_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, _memory_json_path())
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        logger.exception("Error guardando memory.json")
        raise


def _truncate_history(data: dict) -> None:
    """Trunca historial a HISTORY_WINDOW turnos (user+assistant)."""
    history = data.get("history", [])
    if not isinstance(history, list):
        data["history"] = []
        return
    window = int(config.get_pref("history_window", 20))
    # Separar huérfano user final
    orphan = None
    core = history
    if len(history) > 0 and history[-1].get("role") == "user":
        orphan = history[-1]
        core = history[:-1]
    # Agrupar pares (user, assistant) desde el final
    groups = []
    i = len(core) - 1
    while i >= 1:
        if core[i].get("role") == "assistant" and core[i - 1].get("role") == "user":
            groups.append((i - 1, i))
            i -= 2
        else:
            break
    groups.reverse()
    if len(groups) <= window:
        # Conservar todo (incluido huérfano si existía)
        return
    keep = groups[-window:]
    first_keep_start = keep[0][0]
    new_core = core[first_keep_start:]
    new_history = new_core
    if orphan is not None:
        new_history = new_history + [orphan]
    data["history"] = new_history


def append_history(role: str, content: str) -> None:
    if role not in {"user", "assistant"}:
        raise ValueError(f"role inválido: {role}")
    data = load()
    data["history"].append({"role": role, "content": content})
    _truncate_history(data)
    save(data)


def get_history() -> list:
    return [dict(m) for m in load().get("history", [])]


def clear_history() -> None:
    data = load()
    data["history"] = []
    save(data)


def add_note(texto: str) -> dict:
    if not texto or not str(texto).strip():
        raise ValueError("texto vacío")
    note = {
        "id": uuid.uuid4().hex[:8],
        "texto": texto,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    data = load()
    data["notes"].append(note)
    save(data)
    return dict(note)


def list_notes() -> list:
    notes = load().get("notes", [])
    return sorted([dict(n) for n in notes], key=lambda n: n.get("ts", ""), reverse=True)


def search_notes(query: str) -> list:
    if not query:
        return []
    q = query.lower()
    return [dict(n) for n in load().get("notes", []) if q in str(n.get("texto", "")).lower()]


def delete_note(note_id: str) -> bool:
    data = load()
    notes = data.get("notes", [])
    before = len(notes)
    data["notes"] = [n for n in notes if n.get("id") != note_id]
    if len(data["notes"]) == before:
        return False
    save(data)
    return True


def set_user_name(name: str) -> None:
    if not name or not str(name).strip():
        raise ValueError("nombre vacío")
    data = load()
    data["user"]["name"] = str(name).strip()
    save(data)


def get_user_name():
    return load().get("user", {}).get("name")