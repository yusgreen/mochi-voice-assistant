"""Reproductor de música local con AIMP: índice, búsqueda, reproducción y playlists."""
import json
import logging
import os
import re
import subprocess
from pathlib import Path

import config

logger = logging.getLogger(__name__)

AUDIO_EXTS = {".mp3", ".flac", ".wav", ".m4a", ".ogg", ".aac", ".wma", ".opus"}

_CURRENT_SONG = {"path": None}
_PREFS_PATH = config.DATA_DIR / "music_prefs.json"


def _load_prefs() -> dict:
    if _PREFS_PATH.exists():
        try:
            data = json.loads(_PREFS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("favorites", [])
                data.setdefault("disliked", [])
                data.setdefault("play_counts", {})
                data.setdefault("skip_counts", {})
                data.setdefault("mood_map", {})
                return data
        except Exception:
            pass
    return {"favorites": [], "disliked": [], "play_counts": {}, "skip_counts": {}, "mood_map": {}}


def _save_prefs(data: dict) -> None:
    try:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        _PREFS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        logger.warning("No se pudo guardar prefs: %s", e)


def record_play(path: str) -> None:
    data = _load_prefs()
    pc = data.get("play_counts", {})
    pc[path] = pc.get(path, 0) + 1
    data["play_counts"] = pc
    _CURRENT_SONG["path"] = path
    _save_prefs(data)


def record_skip(path: str) -> None:
    data = _load_prefs()
    sc = data.get("skip_counts", {})
    sc[path] = sc.get(path, 0) + 1
    data["skip_counts"] = sc
    _save_prefs(data)


def like(path: str = None) -> dict:
    path = path or _CURRENT_SONG.get("path")
    if not path:
        return {"ok": False, "data": None, "error": "No hay canción sonando. Di 'pon ...' primero."}
    data = _load_prefs()
    favs = data.get("favorites", [])
    if path not in favs:
        favs.append(path)
    data["favorites"] = favs
    # quitar de disliked si estaba
    data["disliked"] = [p for p in data.get("disliked", []) if p != path]
    _save_prefs(data)
    return {"ok": True, "data": {"path": path, "liked": True}, "error": None}


def dislike(path: str = None) -> dict:
    path = path or _CURRENT_SONG.get("path")
    if not path:
        return {"ok": False, "data": None, "error": "No hay canción sonando."}
    data = _load_prefs()
    dis = data.get("disliked", [])
    if path not in dis:
        dis.append(path)
    data["disliked"] = dis
    data["favorites"] = [p for p in data.get("favorites", []) if p != path]
    _save_prefs(data)
    return {"ok": True, "data": {"path": path, "disliked": True}, "error": None}


def favorites() -> dict:
    data = _load_prefs()
    favs = data.get("favorites", [])
    # resolver títulos
    items = _load_index()
    idx = {it["path"]: it for it in items}
    out = []
    for p in favs:
        it = idx.get(p)
        out.append({"path": p, "title": it["title"] if it else Path(p).stem})
    return {"ok": True, "data": {"favorites": out, "count": len(out)}, "error": None}


def current_song() -> dict:
    p = _CURRENT_SONG.get("path")
    if not p:
        return {"ok": False, "data": None, "error": "No hay canción sonando."}
    items = _load_index()
    idx = {it["path"]: it for it in items}
    it = idx.get(p)
    title = it["title"] if it else Path(p).stem
    return {"ok": True, "data": {"path": p, "title": title}, "error": None}


def track_info() -> dict:
    if not _remote_available():
        return current_song()
    ok, info = _remote_request("GET", "/track/info")
    if ok and isinstance(info, dict):
        return {"ok": True, "data": info, "error": None}
    return current_song()


def volume(delta: int) -> dict:
    if _remote_available():
        ok, state = _remote_request("GET", "/player/state")
        if ok and isinstance(state, dict):
            try:
                cur = int(state.get("volume", 50))
            except Exception:
                cur = 50
            new = max(0, min(100, cur + int(delta)))
            ok2, _ = _remote_request("POST", "/player/volume", {"volume": new})
            if ok2:
                return {"ok": True, "data": {"from": cur, "to": new}, "error": None}
    # fallback CLI
    arg = "/VOLUP" if delta > 0 else "/VOLDOWN"
    ok = _aimp_cmd(arg)
    return {"ok": ok, "data": {"delta": delta, "via": "cli"}, "error": None if ok else "AIMP no disponible"}


def seek(seconds: int) -> dict:
    if not _remote_available():
        return {"ok": False, "data": None, "error": "AIMP Remote no disponible. Instala el plugin WebControl (puerto 3553) para adelantar/retroceder."}
    ok, state = _remote_request("GET", "/player/state")
    current_ms = 0
    if ok and isinstance(state, dict):
        current_ms = state.get("position") or 0
    try:
        current_ms = int(current_ms)
    except Exception:
        current_ms = 0
    new_ms = max(0, current_ms + int(seconds) * 1000)
    ok2, _ = _remote_request("POST", "/player/seek", {"position": new_ms})
    if ok2:
        return {"ok": True, "data": {"from_ms": current_ms, "to_ms": new_ms, "seconds": seconds}, "error": None}
    return {"ok": False, "data": None, "error": "No se pudo adelantar/retroceder."}


def reset_prefs() -> dict:
    try:
        if _PREFS_PATH.exists():
            _PREFS_PATH.unlink()
        _CURRENT_SONG["path"] = None
        return {"ok": True, "data": {"reset": True}, "error": None}
    except Exception as e:
        return {"ok": False, "data": None, "error": str(e)}


def _remote_base() -> str:
    import os
    url = os.environ.get("AIMP_REMOTE_URL") or config.get_env("AIMP_REMOTE_URL") or "http://127.0.0.1:3553"
    return url.rstrip("/")


def _remote_request(method: str, path: str, data=None, timeout: float = 2.0):
    import urllib.request
    import json as _json
    url = _remote_base() + path
    try:
        if data is None:
            req = urllib.request.Request(url, method=method)
        else:
            body = _json.dumps(data).encode("utf-8")
            req = urllib.request.Request(url, data=body, method=method, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = _json.loads(raw) if raw.strip() else None
            except Exception:
                parsed = raw
            return True, parsed
    except Exception as e:
        return False, str(e)


def _remote_available() -> bool:
    ok, _ = _remote_request("GET", "/player/state")
    if ok:
        return True
    ok, _ = _remote_request("GET", "/track/info")
    return ok


def _aimp_running() -> bool:
    try:
        import subprocess
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq AIMP.exe"], capture_output=True, text=True, timeout=5)
        return "AIMP.exe" in (out.stdout or "")
    except Exception:
        return False


def _play_file(path: str) -> bool:
    aimp = _find_aimp()
    if not aimp:
        logger.warning("AIMP no encontrado.")
        return False
    try:
        # Si AIMP ya está abierto, el switch reproduce/añade a la instancia existente.
        subprocess.Popen([aimp, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception as e:
        logger.warning("Error lanzando AIMP: %s", e)
        return False


def _aimp_cmd(arg: str) -> bool:
    aimp = _find_aimp()
    if not aimp:
        logger.warning("AIMP no encontrado.")
        return False
    try:
        subprocess.Popen([aimp, arg], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception as e:
        logger.warning("Error AIMP cmd %s: %s", arg, e)
        return False

_DEFAULT_MUSIC_DIR = Path.home() / "Desktop" / "MUSICAPAPA"
PLAYLIST_DIR = config.DATA_DIR / "playlists"


def music_dir() -> Path:
    raw = os.environ.get("MUSIC_DIR") or config.get_env("MUSIC_DIR")
    if raw:
        return Path(raw).expanduser()
    return _DEFAULT_MUSIC_DIR


def _index_path() -> Path:
    return config.DATA_DIR / "music_index.json"


def _find_aimp() -> str | None:
    candidates = [
        Path("C:/Program Files/AIMP/AIMP.exe"),
        Path("C:/Program Files (x86)/AIMP/AIMP.exe"),
    ]
    # Buscar en PATH
    for name in ("AIMP.exe", "aimp.exe"):
        # shutil.which
        import shutil
        w = shutil.which(name)
        if w:
            return w
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def build_index(force: bool = False) -> list:
    """Construye (o carga) el índice de canciones. Devuelve lista de dicts."""
    idx_path = _index_path()
    mdir = music_dir()
    if not force and idx_path.exists():
        try:
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    items = []
    if not mdir.exists():
        logger.warning("Carpeta de música no existe: %s", mdir)
        return items
    for root, _dirs, files in os.walk(mdir):
        for f in files:
            p = Path(root) / f
            if p.suffix.lower() in AUDIO_EXTS:
                items.append({
                    "path": str(p),
                    "title": p.stem,
                    "folder": str(Path(root).relative_to(mdir)) if root != str(mdir) else "",
                })
    try:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        idx_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        logger.warning("No se pudo guardar índice: %s", e)
    return items


def _load_index() -> list:
    idx_path = _index_path()
    if idx_path.exists():
        try:
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return build_index(force=False)


def search(query: str, limit: int = 5) -> list:
    if not query:
        return []
    q = query.lower().strip()
    items = _load_index()
    if not items:
        items = build_index(force=True)
    scored = []
    for it in items:
        title = it.get("title", "").lower()
        path = it.get("path", "").lower()
        score = 0
        if q in title:
            score += 100
        if q in path:
            score += 50
        # fuzzy
        import difflib
        ratio = difflib.SequenceMatcher(None, q, title).ratio()
        score += int(ratio * 40)
        if score > 0:
            scored.append((score, it))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [it for _s, it in scored[:limit]]


def _play_file(path: str) -> bool:
    aimp = _find_aimp()
    if not aimp:
        return False
    try:
        subprocess.Popen([aimp, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception as e:
        logger.warning("Error lanzando AIMP: %s", e)
        return False


def _aimp_cmd(arg: str) -> bool:
    aimp = _find_aimp()
    if not aimp:
        return False
    try:
        subprocess.Popen([aimp, arg], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception as e:
        logger.warning("Error AIMP cmd %s: %s", arg, e)
        return False


def play(query_or_path: str) -> dict:
    p = Path(query_or_path)
    if p.exists() and p.is_file():
        ok = _play_file(str(p))
        if ok:
            record_play(str(p))
        return {"ok": ok, "data": {"path": str(p)}, "error": None if ok else "No se pudo abrir AIMP"}
    res = search(query_or_path, limit=1)
    if not res:
        return {"ok": False, "data": None, "error": f"No encontré '{query_or_path}' en la biblioteca."}
    chosen = res[0]
    ok = _play_file(chosen["path"])
    if ok:
        record_play(chosen["path"])
    return {"ok": ok, "data": {"path": chosen["path"], "title": chosen["title"]}, "error": None if ok else "No se pudo abrir AIMP"}


def control(action: str) -> dict:
    action = (action or "").lower().strip()
    # Intentar API remota primero (AIMP WebControl)
    if _remote_available():
        if action in ("siguiente", "next"):
            ok, _ = _remote_request("POST", "/player/next")
            if ok:
                return {"ok": True, "data": {"action": action, "via": "remote"}, "error": None}
        if action in ("anterior", "prev"):
            ok, _ = _remote_request("POST", "/player/previous")
            if ok:
                return {"ok": True, "data": {"action": action, "via": "remote"}, "error": None}
        if action in ("pausa", "pause", "play", "reanuda"):
            ok, _ = _remote_request("POST", "/player/playpause")
            if ok:
                return {"ok": True, "data": {"action": action, "via": "remote"}, "error": None}
        if action in ("stop", "detener"):
            ok, _ = _remote_request("POST", "/player/stop")
            if ok:
                return {"ok": True, "data": {"action": action, "via": "remote"}, "error": None}
        if action in ("repetir", "repeat", "loop"):
            ok, _ = _remote_request("POST", "/player/repeat", {"mode": 1})
            if ok:
                return {"ok": True, "data": {"action": action, "via": "remote"}, "error": None}
    # Fallback CLI
    mapping = {
        "siguiente": "/NEXT",
        "next": "/NEXT",
        "anterior": "/PREV",
        "prev": "/PREV",
        "pausa": "/PAUSE",
        "pause": "/PAUSE",
        "play": "/PLAY",
        "reanuda": "/PLAY",
        "stop": "/STOP",
        "detener": "/STOP",
        "salir": "/QUIT",
        "quit": "/QUIT",
        "repetir": "/REPEAT",
        "repeat": "/REPEAT",
        "loop": "/REPEAT",
    }
    if action not in mapping:
        return {"ok": False, "data": None, "error": f"Acción desconocida: {action}"}
    ok = _aimp_cmd(mapping[action])
    return {"ok": ok, "data": {"action": action, "via": "cli"}, "error": None if ok else "AIMP no disponible"}


def _ensure_playlist_dir():
    PLAYLIST_DIR.mkdir(parents=True, exist_ok=True)


def playlist_path(name: str) -> Path:
    safe = re.sub(r'[\\/*?:"<>|]', "_", name).strip()
    if not safe:
        safe = "playlist"
    return PLAYLIST_DIR / f"{safe}.m3u"


def playlist_create(name: str, songs: list | None = None) -> dict:
    _ensure_playlist_dir()
    p = playlist_path(name)
    lines = ["#EXTM3U"]
    if songs:
        for s in songs:
            # s puede ser query o path
            sp = Path(s)
            if sp.exists() and sp.is_file():
                lines.append(str(sp))
            else:
                res = search(s, limit=1)
                if res:
                    lines.append(res[0]["path"])
    try:
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"ok": True, "data": {"name": name, "path": str(p), "count": len(lines) - 1}, "error": None}
    except Exception as e:
        return {"ok": False, "data": None, "error": str(e)}


def playlist_add(name: str, query_or_path: str) -> dict:
    p = playlist_path(name)
    if not p.exists():
        # crear nueva
        playlist_create(name, [])
    path_to_add = None
    sp = Path(query_or_path)
    if sp.exists() and sp.is_file():
        path_to_add = str(sp)
    else:
        res = search(query_or_path, limit=1)
        if res:
            path_to_add = res[0]["path"]
    if not path_to_add:
        return {"ok": False, "data": None, "error": f"No encontré '{query_or_path}'."}
    try:
        content = p.read_text(encoding="utf-8")
        if path_to_add in content:
            return {"ok": True, "data": {"name": name, "added": False, "reason": "ya existe"}, "error": None}
        with p.open("a", encoding="utf-8") as f:
            f.write(path_to_add + "\n")
        return {"ok": True, "data": {"name": name, "added": True, "path": path_to_add}, "error": None}
    except Exception as e:
        return {"ok": False, "data": None, "error": str(e)}


def playlist_list() -> dict:
    _ensure_playlist_dir()
    names = [p.stem for p in PLAYLIST_DIR.glob("*.m3u")]
    return {"ok": True, "data": {"playlists": names}, "error": None}


def playlist_play(name: str) -> dict:
    p = playlist_path(name)
    if not p.exists():
        return {"ok": False, "data": None, "error": f"No existe la playlist '{name}'."}
    ok = _play_file(str(p))
    return {"ok": ok, "data": {"name": name, "path": str(p)}, "error": None if ok else "No se pudo abrir AIMP"}


def playlist_delete(name: str) -> dict:
    p = playlist_path(name)
    if not p.exists():
        return {"ok": False, "data": None, "error": f"No existe la playlist '{name}'."}
    try:
        p.unlink()
        return {"ok": True, "data": {"name": name, "deleted": True}, "error": None}
    except Exception as e:
        return {"ok": False, "data": None, "error": str(e)}


def recommend(mood: str = None, smart: bool = True) -> dict:
    import random
    items = _load_index()
    if not items:
        items = build_index(force=True)
    if not items:
        return {"ok": False, "data": None, "error": "Biblioteca vacía."}
    prefs = _load_prefs()
    favs = set(prefs.get("favorites", []))
    disliked = set(prefs.get("disliked", []))
    pc = prefs.get("play_counts", {})
    sc = prefs.get("skip_counts", {})
    mood_map = prefs.get("mood_map", {})
    # Candidatos base: quitar disliked
    candidates = [it for it in items if it["path"] not in disliked]
    if not candidates:
        candidates = items
    # Si hay mood, intentar usar mood_map aprendido (favoritas asociadas a ese mood)
    mood_key = (mood or "").lower().strip()
    mood_paths = set(mood_map.get(mood_key, [])) if mood_key else set()
    scored = []
    for it in candidates:
        p = it["path"]
        score = 0.0
        if p in favs:
            score += 50
        if p in mood_paths:
            score += 30
        score += pc.get(p, 0) * 2
        score -= sc.get(p, 0) * 3
        # afinidad por mood en título/carpeta
        if mood_key and mood_key in (it.get("title", "") + " " + it.get("folder", "")).lower():
            score += 10
        # exploración: un poco de ruido
        if smart:
            score += random.random() * 5
        scored.append((score, it))
    scored.sort(key=lambda x: x[0], reverse=True)
    # elegir entre top 3 para variedad
    top = scored[:3] if len(scored) >= 3 else scored
    chosen = random.choice(top)[1] if top else scored[0][1]
    ok = _play_file(chosen["path"])
    if ok:
        record_play(chosen["path"])
        # aprender asociación mood -> canción si el usuario la marcó favorita después (se hace en like)
    return {"ok": ok, "data": {"title": chosen["title"], "path": chosen["path"], "mood": mood}, "error": None if ok else "No se pudo abrir AIMP"}


def rebuild_index() -> dict:
    items = build_index(force=True)
    return {"ok": True, "data": {"count": len(items)}, "error": None}
