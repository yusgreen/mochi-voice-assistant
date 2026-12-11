"""Reproductor de música local con AIMP: índice, búsqueda, reproducción y playlists."""
import json
import difflib
import logging
import os
import random
import re
import subprocess
import threading
import time
import unicodedata
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import config
import db  # persistencia SQLite

logger = logging.getLogger(__name__)

AUDIO_EXTS = {".mp3", ".flac", ".wav", ".m4a", ".ogg", ".aac", ".wma", ".opus"}

_CURRENT_SONG = {"path": None}
_PREFS_PATH = config.DATA_DIR / "music_prefs.json"

# Track the current play_id for updating listened_ms/completed on finish
_CURRENT_PLAY_ID = {"id": None}

# Lock global para proteger TODO el estado compartido entre watcher + Live thread
_MUSIC_STATE_LOCK = threading.RLock()

# Constantes para retry en cola
MAX_QUEUE_RETRIES = 3
BASE_RETRY_DELAY_S = 0.5  # backoff exponencial: 0.5s, 1s, 2s


def _as_bool(value, default: bool = False) -> bool:
    """Convierte valores de tool calls (bool, 'true'/'false', 1/0, etc.) a bool."""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "si", "sí", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", ""}:
        return False
    return default


def _normalize_text(text: str) -> str:
    """Normaliza: minúsculas, sin acentos, sin guiones, solo alfanumérico y espacios."""
    if not text:
        return ""
    # Quitar acentos
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    # Minúsculas
    text = text.lower()
    # Reemplazar guiones, guiones bajos, paréntesis, corchetes por espacios
    text = re.sub(r"[\-_\(\)\[\]\{\}]", " ", text)
    # Quitar caracteres no alfanuméricos (excepto espacios)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    # Colapsar espacios múltiples
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenize(text: str) -> list[str]:
    """Divide texto normalizado en tokens (palabras)."""
    norm = _normalize_text(text)
    return [t for t in norm.split() if len(t) > 1]  # tokens > 1 char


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
    """Registra inicio de reproducción. Limpia _CURRENT_PLAY_ID en caso de error.
    
    Protege el estado global con _MUSIC_STATE_LOCK.
    """
    data = _load_prefs()
    pc = data.get("play_counts", {})
    pc[path] = pc.get(path, 0) + 1
    data["play_counts"] = pc
    
    # Proteger estado global (orden de lock: _MUSIC_STATE_LOCK)
    with _MUSIC_STATE_LOCK:
        _CURRENT_SONG["path"] = path
        _QUEUE_CURRENT_START["path"] = path
        _QUEUE_CURRENT_START["ts"] = time.monotonic()
        _QUEUE_LAST_START["ts"] = time.monotonic()
    # Algo empezo a sonar: la cola vuelve a estar activa (p.ej. tras un stop).
    _QUEUE_PAUSED["flag"] = False
    # Log real de escuchas (con dedupe de pausas/reanudaciones).
    try:
        _log_play(path)
    except Exception as e:
        logger.debug("_log_play fallo: %s", e)
    
    _save_prefs(data)

    # SQLite: registrar inicio de reproducción y actualizar preferencias
    play_id = None
    try:
        idx = {it["path"]: it for it in _load_index()}
        it = idx.get(path)
        title = it.get("title") if it else Path(path).stem
        artist = None
        if it and " - " in it.get("title", ""):
            artist = it["title"].split(" - ")[0].strip()
        play_id = db.record_play_start(path, title=title, artist=artist, source="queue")
        with _MUSIC_STATE_LOCK:
            _CURRENT_PLAY_ID["id"] = play_id
        db.update_preference_on_play(path, title=title, artist=artist)
    except Exception as e:
        logger.debug("DB record_play fallo: %s", e)
    finally:
        # Si falló la creación del play_id, asegurar que no quede basura
        if play_id is None:
            with _MUSIC_STATE_LOCK:
                _CURRENT_PLAY_ID["id"] = None


def record_skip(path: str) -> None:
    data = _load_prefs()
    sc = data.get("skip_counts", {})
    sc[path] = sc.get(path, 0) + 1
    data["skip_counts"] = sc
    _save_prefs(data)

    # SQLite: registrar skip en preferencias (con title/artist si disponibles)
    try:
        idx = {it["path"]: it for it in _load_index()}
        it = idx.get(path)
        title = it.get("title") if it else None
        artist = None
        if it and " - " in it.get("title", ""):
            artist = it["title"].split(" - ")[0].strip()
        db.update_preference_on_skip(path, title=title, artist=artist)
    except Exception as e:
        logger.debug("DB record_skip fallo: %s", e)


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

    # SQLite: marcar favorito
    try:
        db.toggle_favorite(path, favorite=True)
    except Exception as e:
        logger.debug("DB like fallo: %s", e)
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

    # SQLite: desmarcar favorito
    try:
        db.toggle_favorite(path, favorite=False)
    except Exception as e:
        logger.debug("DB dislike fallo: %s", e)
    return {"ok": True, "data": {"path": path, "disliked": True}, "error": None}


# --- Log real de escuchas (data/music_play_log.jsonl) --------------------
_PLAY_LOG_PATH = config.DATA_DIR / "music_play_log.jsonl"
_PLAY_LOG_LOCK = threading.Lock()
_PLAY_LOG_LAST = {"path": None, "ts": 0.0}
PLAY_LOG_DEDUPE_S = 120  # pausas/reanudaciones sobre la misma pista no cuentan
_PERIOD_DAYS = {"day": 1, "week": 7, "month": 30}
_PERIOD_ALIASES = {
    "today": "day", "hoy": "day", "dia": "day", "día": "day", "1d": "day",
    "semana": "week", "7d": "week", "last_week": "week",
    "mes": "month", "30d": "month", "last_month": "month",
    "all": "all", "todo": "all", "todo_el_tiempo": "all", "siempre": "all",
}


def _play_log_path() -> Path:
    return _PLAY_LOG_PATH


def _play_log_enabled() -> bool:
    """Log activo por defecto; MUSIC_PLAY_LOG=0 lo desactiva (tests/CI)."""
    raw = os.environ.get("MUSIC_PLAY_LOG")
    if raw is None:
        raw = config.get_env("MUSIC_PLAY_LOG")
    value = str(raw if raw is not None else "1").strip().lower()
    return value not in ("0", "off", "false", "no", "disabled")


def _normalize_period(period) -> str:
    """Normaliza el período a day|week|month|all."""
    raw = (period or "week").strip().lower()
    value = _PERIOD_ALIASES.get(raw, raw)
    return value if value in ("day", "week", "month", "all") else "week"


def _period_cutoff(period: str):
    """Inicio de la ventana móvil (24h / 7d / 30d) como datetime con tz; None = todo."""
    days = _PERIOD_DAYS.get(period)
    if not days:
        return None
    return datetime.now().astimezone() - timedelta(days=days)


def _track_meta(path: str) -> dict:
    """título/artista/álbum del índice para registrar la escucha."""
    try:
        idx = {it.get("path"): it for it in _load_index()}
    except Exception:
        idx = {}
    it = idx.get(path) or {}
    title = it.get("title_clean") or it.get("title") or Path(path).stem
    return {
        "title": title,
        "artist": it.get("artist") or None,
        "album": it.get("album") or None,
    }


def _log_play(path: str, title: str = None, artist: str = None, album: str = None) -> bool:
    """Registra UNA escucha efectiva en el log JSONL (dedupe por pista/ventana).

    Evita contar pausas repetidas sobre la misma pista dentro de
    PLAY_LOG_DEDUPE_S. Nunca lanza: un fallo de escritura solo se loguea.
    """
    if not path or not _play_log_enabled():
        return False
    now_mono = time.monotonic()
    with _PLAY_LOG_LOCK:
        last_path = _PLAY_LOG_LAST.get("path")
        if (last_path and _same_path(last_path, path)
                and (now_mono - float(_PLAY_LOG_LAST.get("ts") or 0.0)) < PLAY_LOG_DEDUPE_S):
            return False
        meta = _track_meta(path)
        entry = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "title": title or meta["title"],
            "artist": artist if artist is not None else meta["artist"],
            "album": album if album is not None else meta["album"],
            "path": path,
        }
        log_path = _play_log_path()
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.debug("No se pudo escribir music_play_log: %s", e)
            return False
        _PLAY_LOG_LAST["path"] = path
        _PLAY_LOG_LAST["ts"] = now_mono
    return True


def _read_play_log(period: str = "all"):
    """Lee el log y devuelve (entradas_del_periodo, since_iso_o_None)."""
    p = _normalize_period(period)
    cutoff = _period_cutoff(p)
    since = cutoff.isoformat(timespec="seconds") if cutoff else None
    log_path = _play_log_path()
    if not log_path.exists():
        return [], since
    try:
        lines = log_path.read_text(encoding="utf-8").splitlines()
    except Exception as e:
        logger.debug("No se pudo leer music_play_log: %s", e)
        return [], since
    entries = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except Exception:
            continue
        if not isinstance(entry, dict):
            continue
        try:
            ts = datetime.fromisoformat(str(entry.get("timestamp") or ""))
        except Exception:
            continue
        if ts.tzinfo is None:
            ts = ts.astimezone()
        if cutoff is not None and ts < cutoff:
            continue
        entry["_ts"] = ts
        entries.append(entry)
    return entries, since


def _top_from_log(entries: list, fields: tuple, limit: int) -> list:
    """Agrupa las escuchas por los campos dados y devuelve el top por reproducciones."""
    counts = Counter()
    for e in entries:
        key = tuple((e.get(f) or "").strip() for f in fields)
        if not any(key):
            continue
        counts[key] += 1
    max_n = limit if isinstance(limit, int) and limit > 0 else 10
    return [
        {**dict(zip(fields, key)), "plays": n}
        for key, n in counts.most_common(max_n)
    ]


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


def music_stats(period: str = "today", limit: int = 10) -> dict:
    """Estadísticas de escucha reales (log JSONL) + legacy de SQLite.

    period: day|today|week|month|all (ventanas moviles: 24h / 7d / 30d / todo).
    Devuelve top_track, top_songs, top_artists y top_albums del log, y si no
    hay escuchas en el período lo indica en `message` sin inventar datos.
    """
    p = _normalize_period(period)
    entries, since = _read_play_log(p)
    plays = len(entries)
    data = {}
    # Datos legacy de SQLite (compatibilidad: total_listened_ms, top_tracks...).
    try:
        legacy = db.get_music_stats(period)
        if isinstance(legacy, dict):
            data.update(legacy)
    except Exception as e:
        logger.debug("music_stats legacy (db) no disponible: %s", e)

    top_songs = _top_from_log(entries, ("title", "artist", "album"), limit)
    data.update({
        "period": p,
        "since": since,
        "plays": plays,
        "unique_tracks": len({e.get("path") for e in entries}),
        "top_track": top_songs[0] if top_songs else None,
        "top_songs": top_songs,
        "top_artists": _top_from_log(entries, ("artist",), limit),
        "top_albums": _top_from_log(entries, ("album",), limit),
        "log_path": str(_play_log_path()),
    })
    if not plays:
        data["message"] = (
            f"No hay escuchas registradas en el período '{p}'."
            if p != "all" else "Todavía no hay escuchas registradas."
        )
    return {"ok": True, "data": data, "error": None}


def music_top(period: str = "week", limit: int = 10) -> dict:
    """Top N de canciones/artistas/álbumes escuchados en el período."""
    p = _normalize_period(period)
    entries, since = _read_play_log(p)
    songs = _top_from_log(entries, ("title", "artist", "album"), limit)
    return {
        "ok": True,
        "data": {
            "period": p,
            "since": since,
            "count": len(entries),
            "top_songs": songs,
            "top_artists": _top_from_log(entries, ("artist",), limit),
            "top_albums": _top_from_log(entries, ("album",), limit),
            "message": None if songs else (
                f"No hay escuchas registradas en el período '{p}'."
                if p != "all" else "Todavía no hay escuchas registradas."
            ),
        },
        "error": None,
    }


def music_play_favorite(limit: int = 5) -> dict:
    """Reproduce o encola un 'temazo' basado en historial + favoritos - skips."""
    try:
        scored = db.score_tracks_for_favorite_play()
        if not scored:
            return {"ok": False, "data": None, "error": "No hay historial para elegir temazos."}
        # Tomar uno de los top `limit` con aleatoriedad
        top = scored[:max(1, limit)]
        chosen = random.choice(top)
        path = chosen["path"]
        # Reproducir directamente
        ok = _play_file(path)
        if ok:
            record_play(path)
            if _queue_enabled():
                _start_queue_watcher()
            return {"ok": True, "data": {"path": path, "title": chosen.get("title"), "score": chosen["score"]}, "error": None}
        return {"ok": False, "data": None, "error": "No se pudo reproducir el temazo."}
    except Exception as e:
        logger.error("music_play_favorite fallo: %s", e)
        return {"ok": False, "data": None, "error": str(e)}


def current_song() -> dict:
    p = _CURRENT_SONG.get("path")
    state = {}
    if not p:
        # Arranque en frio: AIMP puede tener una pista cargada aunque Mochi
        # aun no haya registrado nada (p. ej. pausada por el usuario).
        try:
            state = _aimp_now_playing()
        except Exception:
            state = {}
        if state.get("playing"):
            _adopt_aimp_track(state)
            p = _CURRENT_SONG.get("path")
        if not p:
            p = state.get("path")
    if not p:
        return {"ok": False, "data": None, "error": "No hay canción sonando."}
    if p == _AIMP_ADOPTED:
        # AIMP tiene algo cargado pero su plugin no expone la ruta.
        return {
            "ok": True,
            "data": {
                "path": None,
                "title": state.get("title") or "AIMP",
                "artist": state.get("artist"),
                "status": state.get("status") or "reproduciendo",
            },
            "error": None,
        }
    items = _load_index()
    idx = {it["path"]: it for it in items}
    it = idx.get(p)
    title = it["title"] if it else (state.get("title") or Path(p).stem)
    data = {"path": p, "title": title}
    if state.get("artist"):
        data["artist"] = state["artist"]
    if state.get("status"):
        data["status"] = state["status"]
    return {"ok": True, "data": data, "error": None}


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


def _parse_track_number(raw) -> int | None:
    """Convierte un tag de numero de pista variado ('3', '3/12', 3, (3,12)) a int."""
    try:
        if isinstance(raw, (list, tuple)):
            raw = raw[0] if raw else None
        if raw is None:
            return None
        text = str(raw).strip()
        if not text:
            return None
        # Formatos tipo "3/12" o "03"
        text = text.split("/")[0].strip()
        return int(text) if text.isdigit() else None
    except Exception:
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
                # Intentar leer metadatos con mutagen
                file_title = p.stem
                title = file_title
                artist = None
                album = None
                track_num = None
                try:
                    import mutagen
                    audio = mutagen.File(str(p))
                    if audio is not None:
                        # Título desde tags
                        for key in ("title", "TIT2", "©nam"):
                            val = audio.get(key)
                            if val:
                                title = str(val[0]) if isinstance(val, list) else str(val)
                                break
                        # Artista desde tags
                        for key in ("artist", "TPE1", "©ART", "albumartist", "TPE2"):
                            val = audio.get(key)
                            if val:
                                artist = str(val[0]) if isinstance(val, list) else str(val)
                                break
                        # Álbum desde tags
                        for key in ("album", "TALB", "©alb"):
                            val = audio.get(key)
                            if val:
                                album = str(val[0]) if isinstance(val, list) else str(val)
                                break
                        # Número de pista desde tags (FLAC/MP3/MP4)
                        for key in ("tracknumber", "track", "TRCK", "trkn"):
                            val = audio.get(key)
                            if val:
                                raw_num = val[0] if isinstance(val, list) else val
                                track_num = _parse_track_number(raw_num)
                                if track_num is not None:
                                    break
                except Exception:
                    pass  # Fallback al nombre de archivo

                # Si no hay artista en tags, intentar extraer del nombre "Artist - Title"
                if not artist and " - " in file_title:
                    artist, maybe_title = file_title.split(" - ", 1)
                    artist = artist.strip()
                    if maybe_title.strip():
                        title = maybe_title.strip()

                # Construir title_display para compatibilidad: "Artist - Title" si hay artista
                if artist:
                    title_display = f"{artist} - {title}"
                else:
                    title_display = title

                items.append({
                    "path": str(p),
                    "title": title_display,  # Para compatibilidad: "Artist - Title"
                    "title_clean": title,     # Solo título limpio
                    "artist": artist,
                    "album": album,
                    "track": track_num,
                    "title_norm": _normalize_text(title_display),
                    "title_tokens": _tokenize(title_display),
                    "title_clean_norm": _normalize_text(title),
                    "title_clean_tokens": _tokenize(title),
                    "artist_norm": _normalize_text(artist) if artist else "",
                    "artist_tokens": _tokenize(artist) if artist else [],
                    "album_norm": _normalize_text(album) if album else "",
                    "album_tokens": _tokenize(album) if album else [],
                    "folder": str(Path(root).relative_to(mdir)) if root != str(mdir) else "",
                    "ext": p.suffix.lower().lstrip("."),
                })
    try:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        idx_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        _remember_index(idx_path, items)
    except Exception as e:
        logger.warning("No se pudo guardar índice: %s", e)
    return items


_INDEX_CACHE = {"path": None, "sig": None, "items": None}


def _index_signature(idx_path: Path):
    """Firma (mtime, tamano) del indice en disco; None si no existe."""
    try:
        st = idx_path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _remember_index(idx_path: Path, items: list) -> None:
    _INDEX_CACHE["path"] = str(idx_path)
    _INDEX_CACHE["sig"] = _index_signature(idx_path)
    _INDEX_CACHE["items"] = items


def _load_index() -> list:
    """Carga el indice con cache en memoria; solo relee si cambia mtime/tamano."""
    idx_path = _index_path()
    sig = _index_signature(idx_path)
    if (sig is not None
            and _INDEX_CACHE["items"] is not None
            and _INDEX_CACHE["path"] == str(idx_path)
            and _INDEX_CACHE["sig"] == sig):
        return _INDEX_CACHE["items"]
    if sig is not None:
        try:
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                _remember_index(idx_path, data)
                return data
        except Exception:
            pass
    return build_index(force=False)


def _best_fuzzy_ratio(q_compact: str, title_tokens: list, title_compact: str) -> float:
    """Mejor similitud entre la consulta sin espacios y el titulo.

    Compara contra el titulo completo, cada token y pares de tokens unidos
    (para 'Carl Barker' -> 'carlbarker' y errores tipo 'Carbarker').
    """
    if not q_compact:
        return 0.0
    candidates = [title_compact] + list(title_tokens)
    candidates += [a + b for a, b in zip(title_tokens, title_tokens[1:])]
    best = 0.0
    for cand in candidates:
        if not cand:
            continue
        ratio = difflib.SequenceMatcher(None, q_compact, cand).ratio()
        if ratio > best:
            best = ratio
    return best


_SEARCH_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "and", "or",
    "de", "del", "la", "el", "los", "las", "un", "una", "al", "y", "e",
    "with", "feat", "ft", "for", "por", "para",
}
MIN_SEARCH_CONFIDENCE = 0.40


def _core_tokens(tokens: list[str]) -> list[str]:
    """Tokens significativos: sin articulos/preposiciones comunes."""
    return [t for t in tokens if t not in _SEARCH_STOPWORDS]


def _phonetic_key(token: str) -> str:
    """Esqueleto consonante para variantes tipo dysfunction/disfunction."""
    t = token.replace("ph", "f").replace("ck", "k").replace("qu", "k")
    t = t.replace("x", "ks").replace("y", "i")
    t = re.sub(r"(.)\1+", r"\1", t)
    return re.sub(r"[aeiou]", "", t)


def _token_similarity(query_token: str, title_token: str) -> float:
    """Similitud 0..1 tolerando plurales, errores y fonetica comun."""
    if query_token == title_token:
        return 1.0
    if len(query_token) >= 4 and len(title_token) >= 4:
        q_key = _phonetic_key(query_token)
        t_key = _phonetic_key(title_token)
        if q_key and q_key == t_key and len(q_key) >= 3:
            return 1.0
    ratio = difflib.SequenceMatcher(None, query_token, title_token).ratio()
    return ratio if ratio >= 0.78 else 0.0


def _has_distinctive_match(query_tokens: list[str], title_tokens: list[str]) -> bool:
    """True si un token largo/foneticamente distintivo de la consulta coincide.

    Permite coberturas parciales solo cuando el token que coincide es
    especifico (p.ej. 'disfunction' -> 'dysfunction'), no palabras genericas
    como 'robot' que harian que 'Son of a robot' cayera en 'Young Robot'.
    """
    for qt in query_tokens:
        if len(qt) < 7 and len(_phonetic_key(qt)) < 4:
            continue
        for tt in title_tokens:
            if _token_similarity(qt, tt) >= 0.99:
                return True
    return False


def _token_looks_like_variant(query_token: str, title_token: str) -> bool:
    """True si dos tokens parecen la misma palabra cortada/mal transcrita.

    Cubre 'car' -> 'carl' (prefijo) y 'bomber' -> 'barker' (misma inicial y
    final). Evita que 'son' -> 'young' cuele como parecido solo por ratio.
    """
    if _token_similarity(query_token, title_token) >= 0.99:
        return True
    if abs(len(query_token) - len(title_token)) <= 2:
        if query_token.startswith(title_token) or title_token.startswith(query_token):
            return True
        if query_token[:1] == title_token[:1] and query_token[-1:] == title_token[-1:]:
            return difflib.SequenceMatcher(None, query_token, title_token).ratio() >= 0.45
    return False


def _tokens_partially_match(query_tokens: list[str], title_tokens: list[str]) -> bool:
    """True si CADA token de la consulta parece una variante de alguno del titulo.

    Se usa para no aceptar coincidencias parciales donde una palabra de la
    consulta no tiene nada que ver (p.ej. 'Son of a robot' -> 'Young Robot').
    """
    if not query_tokens or not title_tokens:
        return False
    return all(
        any(_token_looks_like_variant(qt, tt) for tt in title_tokens)
        for qt in query_tokens
    )


def _album_similarity(query_album: str, item_album: str) -> float:
    """Similitud estricta entre albumes, tolerante a typos y prefijos.

    Compara la cadena compacta (sin espacios/acentos) para evitar falsos
    positivos por tokens cortos parecidos (p.ej. 'scars' ~ 'cares').
    Devuelve 0.0 si no hay coincidencia suficiente.
    """
    if not query_album or not item_album:
        return 0.0
    q = _normalize_text(query_album).replace(" ", "")
    t = _normalize_text(item_album).replace(" ", "")
    if not q or not t:
        return 0.0
    if q == t or q in t or t in q:
        return 1.0
    ratio = difflib.SequenceMatcher(None, q, t).ratio()
    return ratio if ratio >= 0.85 else 0.0


def _token_coverage(query_tokens: list[str], title_tokens: list[str]) -> float:
    """Fraccion de tokens de la consulta que aparecen en el titulo (sin reuso)."""
    if not query_tokens:
        return 0.0
    available = list(range(len(title_tokens)))
    total = 0.0
    for qt in query_tokens:
        best = 0.0
        best_i = None
        for i in available:
            sim = _token_similarity(qt, title_tokens[i])
            if sim > best:
                best, best_i = sim, i
        if best_i is not None and best > 0:
            available.remove(best_i)
            total += best
    return total / len(query_tokens)


def _split_search_parts(text: str) -> tuple[str, str]:
    """Separa 'Artista - Titulo' respetando guiones dentro del titulo."""
    raw = (text or "").strip()
    parts = re.split(r"\s+[-\u2013\u2014]\s+", raw, maxsplit=1)
    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
        return parts[0].strip(), parts[1].strip()
    return "", raw


def _relaxed_token_similarity(a: str, b: str) -> float:
    """Similitud para NOMBRES DE ARTISTA, tolerante a ASR (hell/hail, health/hail).

    Mas laxa que _token_similarity: acepta esqueletos de consonantes cortos
    (hl == hl) y prefijos del esqueleto (hl -> hlth). Solo se usa para resolver
    artistas del indice, nunca para el titulo de una pista.
    """
    if not a or not b:
        return 0.0
    sim = _token_similarity(a, b)
    if sim > 0:
        return sim
    if len(a) < 3 or len(b) < 3:
        return 0.0
    q_key, t_key = _phonetic_key(a), _phonetic_key(b)
    if len(q_key) >= 2 and len(t_key) >= 2:
        if q_key == t_key:
            return 0.95
        short, long_key = (q_key, t_key) if len(q_key) <= len(t_key) else (t_key, q_key)
        if len(short) >= 2 and long_key.startswith(short):
            return 0.85
    if a[0] == b[0]:
        ratio = difflib.SequenceMatcher(None, a, b).ratio()
        if ratio >= 0.65:
            return ratio
        if a in b or b in a:
            return 0.75
    return 0.0


def _coverage_relaxed(query_tokens: list[str], target_tokens: list[str]) -> float:
    """Cobertura (sin reuso) usando similitud relajada de artista."""
    if not query_tokens or not target_tokens:
        return 0.0
    available = list(range(len(target_tokens)))
    total = 0.0
    for qt in query_tokens:
        best, best_i = 0.0, None
        for i in available:
            sim = _relaxed_token_similarity(qt, target_tokens[i])
            if sim > best:
                best, best_i = sim, i
        if best_i is not None and best > 0:
            available.remove(best_i)
            total += best
    return total / len(query_tokens)


def _query_token_variants(query: str) -> list[list[str]]:
    """Variantes de tokens de la consulta: original y palabras pegadas/cortadas.

    Cubre ASR que separa una palabra ('he alth' -> 'health') ademas de la
    transcripcion literal.
    """
    tokens = _core_tokens(_tokenize(query))
    if not tokens:
        return []
    variants = [list(tokens)]
    if len(tokens) >= 2:
        for i in range(len(tokens) - 1):
            variants.append(tokens[:i] + [tokens[i] + tokens[i + 1]] + tokens[i + 2:])
        variants.append(["".join(tokens)])
    seen, out = set(), []
    for v in variants:
        key = tuple(v)
        if key not in seen:
            seen.add(key)
            out.append(v)
    return out


def _resolve_artist_query(query: str, items: list = None):
    """Resuelve variantes ASR del nombre de un artista del indice.

    Devuelve (artista_real, score) o None. Exige que el PRIMER token del
    artista coincida (evita que 'sun' suelto resuelva a 'Hail The Sun') y que
    al menos la mitad de la consulta encaje, con margen sobre el segundo
    candidato para no adivinar entre artistas parecidos.
    """
    variants = _query_token_variants(query)
    if not variants:
        return None
    if items is None:
        items = _load_index()
    artists: dict = {}
    for it in items:
        name = it.get("artist")
        if name is None:
            name = _split_search_parts(it.get("title") or "")[0]
        name = (name or "").strip()
        if name:
            artists[name] = artists.get(name, 0) + 1
    if not artists:
        return None

    q_compact = _normalize_text(query).replace(" ", "")
    candidates = []
    for name in artists:
        a_tokens = _core_tokens(_tokenize(name))
        if not a_tokens:
            continue
        if q_compact and q_compact == _normalize_text(name).replace(" ", ""):
            candidates.append((name, 1.0))
            continue
        for q_tokens in variants:
            if not q_tokens:
                continue
            q_cov = _coverage_relaxed(q_tokens, a_tokens)
            a_cov = _coverage_relaxed(a_tokens, q_tokens)
            first_sim = max(_relaxed_token_similarity(a_tokens[0], qt) for qt in q_tokens)
            if q_cov < 0.5 or a_cov < 0.4 or first_sim < 0.70:
                continue
            candidates.append((name, 0.6 * q_cov + 0.4 * a_cov))
    if not candidates:
        return None
    candidates.sort(key=lambda c: (-c[1], c[0]))
    best_name, best_score = candidates[0]
    runner_up = next((s for n, s in candidates[1:] if n != best_name), 0.0)
    if best_score < 0.55 or (best_score - runner_up) < 0.08:
        return None
    return best_name, best_score


def _artist_results(artist_name: str, items: list, limit: int) -> list:
    """Pistas de un artista resuelto, en orden de album/pista."""
    target = _normalize_text(artist_name)
    picked = []
    for it in items:
        name = it.get("artist")
        if name is None:
            name = _split_search_parts(it.get("title") or "")[0]
        if _normalize_text(name or "") == target:
            picked.append(it)
    picked.sort(key=lambda it: (
        _normalize_text(it.get("album") or ""),
        it.get("track") is None,
        it.get("track") if it.get("track") is not None else 0,
        it.get("title", ""),
    ))
    return picked[:limit]


def _compact_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _album_results(album_query: str, items: list, limit: int = None) -> list:
    """Todas las pistas de un album real del indice, ordenadas por numero de pista.

    Se usa cuando la consulta es solo el album (sin artista): "el album X".
    Tolera typos en el nombre del album via _album_similarity().
    """
    scored = []
    for it in items:
        item_album = it.get("album")
        if not item_album:
            continue
        sim = _album_similarity(album_query, item_album)
        if sim > 0:
            scored.append((sim, it))
    scored.sort(key=lambda x: (
        x[1].get("track") is None,
        x[1].get("track") if x[1].get("track") is not None else 0,
        x[1].get("title", ""),
    ))
    out = [it for _sim, it in scored]
    return out[:limit] if limit else out


def _album_mode_limit(limit) -> int | None:
    """Limite efectivo para busqueda por album.

    El default de search() (5) se interpreta como "album completo"; un limite
    explicito distinto se respeta. <=0 o None tambien significa sin limite.
    """
    try:
        value = int(limit)
    except (TypeError, ValueError):
        return None
    if value <= 0 or value == 5:
        return None
    return value


def _album_name_matches_query(query: str, album: str) -> bool:
    """Comparacion estricta consulta<->album para inferir "la consulta ES un album".

    Mas estricta que _album_similarity(): no acepta que un album corto ("AM")
    aparezca dentro de una consulta larga ("doing the sAMe things...").
    """
    q = _normalize_text(query).replace(" ", "")
    t = _normalize_text(album).replace(" ", "")
    if not q or not t:
        return False
    if q == t:
        return True
    if len(t) < 5:
        return False  # albumes muy cortos: solo por igualdad exacta
    if q.startswith(t) or t.startswith(q):
        return True
    return difflib.SequenceMatcher(None, q, t).ratio() >= 0.85


def _query_is_album_only(query: str, items: list) -> bool:
    """True si la consulta es el nombre de un album real y no un titulo exacto.

    Permite que "Meteora" devuelva el disco entero en lugar de 0 resultados,
    sin secuestrar busquedas de canciones cuyo titulo coincide tal cual ni
    consultas largas que solo contienen un album corto por casualidad.
    """
    compact = _normalize_text(query).replace(" ", "")
    if not compact:
        return False
    for it in items:
        title = it.get("title_clean") or it.get("title") or ""
        if _normalize_text(title).replace(" ", "") == compact:
            return False
    return any(_album_name_matches_query(query, it.get("album")) for it in items)


def search(query: str, limit: int = 5, album: str = None) -> list:
    """Busqueda con confianza minima por titulo/artista/album.

    Tolera errores foneticos (dysfunction/disfunction), palabras pegadas
    (Carbarker/Carl Barker), articulos omitidos y orden libre. La coincidencia
    del artista por si sola NO basta: hace falta cubrir parte del titulo, salvo
    que la consulta sea solo el artista.

    Args:
        query: Texto de busqueda (ej. "Hail The Sun - Culture Scars" o "Culture Scars").
        limit: Maximo numero de resultados (default 5).
        album: Filtro opcional por nombre de album (coincidencia parcial tolerante).
    """
    query = (query or "").strip()
    album = (album or "").strip() or None
    items = _load_index()
    if not items:
        items = build_index(force=True)

    # Album sin artista: devolver el disco completo por numero de pista.
    if not query and album:
        return _album_results(album, items, _album_mode_limit(limit))
    if not query:
        return []
    if album is None and _query_is_album_only(query, items):
        return _album_results(query, items, _album_mode_limit(limit))
    q_artist, q_song = _split_search_parts(query)
    if q_artist:
        q_artist_core = _core_tokens(_tokenize(q_artist))
        q_song_core = _core_tokens(_tokenize(q_song))
    else:
        q_artist_core = []
        q_song_core = _core_tokens(_tokenize(query))
    q_full_compact = _normalize_text(query).replace(" ", "")
    if not q_song_core and not q_full_compact:
        return []

    # Album filter opcional
    q_album_core = _core_tokens(_tokenize(album)) if album else []

    # ¿La biblioteca tiene tags de album reales que coincidan con el filtro?
    # Si es así, el album actúa como filtro estricto (solo sus pistas).
    strict_album = False
    if q_album_core:
        for it in items:
            a = it.get("album")
            if a and _album_similarity(album, a) > 0:
                strict_album = True
                break

    scored = []
    for it in items:
        # Usar metadatos del índice si están disponibles, si no fallback a split del título
        item_artist = it.get("artist")
        item_title = it.get("title", "")
        item_title_clean = it.get("title_clean", item_title)
        if item_artist is None:
            item_artist, item_song = _split_search_parts(item_title)
        else:
            item_song = item_title_clean
        item_artist_core = _core_tokens(_tokenize(item_artist)) if item_artist else []
        item_song_core = _core_tokens(_tokenize(item_song))
        item_album = it.get("album")
        item_album_core = _core_tokens(_tokenize(item_album)) if item_album else []

        # Filtro por album real (tag). Se aplica antes de la heuristica de
        # titulo/artista: si el album coincide, la pista pertenece al filtro.
        album_cov = 0.0
        has_album_tag = False
        album_by_artist = False
        if q_album_core:
            if item_album_core:
                has_album_tag = True
                album_cov = _album_similarity(album, item_album)
                if album_cov == 0:
                    continue  # Album distinto: descartar
            else:
                # Pista sin tag de album. Si la biblioteca tiene el album real,
                # esta pista no pertenece al filtro: excluirla.
                if strict_album:
                    continue

        # Compact strings for fuzzy matching
        item_full_compact = _normalize_text(f"{item_artist} {item_song}").replace(" ", "") if item_artist else _normalize_text(item_song).replace(" ", "")
        item_song_compact = _normalize_text(item_song).replace(" ", "")
        full_ratio = _compact_ratio(q_full_compact, item_full_compact)
        song_ratio = _compact_ratio(q_full_compact, item_song_compact)
        best_ratio = max(full_ratio, song_ratio)

        if q_artist:
            # Consulta explicita "Artista - Titulo": exige ambos lados.
            title_cov = _token_coverage(q_song_core, item_song_core)
            artist_cov = _token_coverage(q_artist_core, item_artist_core)
            if title_cov < 0.5 or artist_cov < 0.5:
                continue
            confidence = 0.68 * title_cov + 0.27 * artist_cov + 0.05 * full_ratio
            title_match = title_cov
        else:
            # Consulta libre: puede ser titulo, titulo+artista o solo artista.
            artist_cov = _token_coverage(q_song_core, item_artist_core)
            title_cov = _token_coverage(q_song_core, item_song_core)
            title_match = 0.0

            # La consulta puede incluir al artista ("... de Dance Gavin Dance").
            # Quitarlo del lado del titulo evita que sus palabras inflen la
            # cobertura y que dos canciones del mismo artista empaten.
            rest = list(q_song_core)
            rest_item = list(item_song_core)
            embedded_artist = item_artist_core
            if embedded_artist:
                removed = 0
                for token in embedded_artist:
                    if token in rest:
                        rest.remove(token)
                        removed += 1
                if item_artist_core and removed == len(item_artist_core):
                    # El artista de la consulta esta completo: cuenta como match.
                    artist_cov = 1.0
            else:
                # Sin tags ni " - ": detectar sufijo "Titulo   Artista" y
                # comparar solo la parte del titulo.
                max_suffix = min(len(rest), len(rest_item))
                for size in range(max_suffix, 1, -1):
                    if rest[-size:] == rest_item[-size:]:
                        embedded_artist = rest[-size:]
                        del rest[-size:]
                        del rest_item[-size:]
                        break
            if rest and rest_item:
                rest_cov = _token_coverage(rest, rest_item)
                if rest_cov > title_cov or (embedded_artist and not item_artist_core):
                    title_cov = rest_cov
                if embedded_artist and not item_artist_core:
                    artist_cov = 1.0
            else:
                rest_cov = 0.0
            # Tokens del titulo que sobran tras quitar el artista: sirven para
            # desempatar dentro de un album (el disco entero comparte confianza).
            title_match = rest_cov

            # Fallback de album solo cuando el item NO tiene tag de album:
            # intento de coincidencia tolerante contra titulo+artista.
            if q_album_core and not has_album_tag and album_cov == 0:
                item_full_core = _core_tokens(_tokenize(f"{item_artist} {item_song}"))
                album_cov = _token_coverage(q_album_core, item_full_core)
                # Si tampoco hay match en titulo+artista, pero el artista de la
                # consulta coincide bien con el del track, se usa como proxy
                # ("album de este artista") para bibliotecas sin tags.
                if album_cov == 0 and artist_cov >= 0.5:
                    album_by_artist = True
                    album_cov = artist_cov

            # Umbral algo mas laxo solo si el artista coincide y el titulo que
            # queda es corto (errores tipo "Car Bomber" -> "Carl Barker").
            # Si hay coincidencia de album (incluso fallback), bajamos el umbral.
            tagged_artist_exact = bool(item_artist_core and artist_cov >= 0.99)
            required = 0.5
            if tagged_artist_exact and len(rest) <= 2:
                required = 0.4
            # Con album match: umbral mas bajo para permitir typos en artista/titulo
            if album_cov > 0:
                required = min(required, 0.35)

            # Coincidencia debil: si el titulo solo cubre parte de la consulta,
            # exigir que TODAS las palabras restantes se parezcan algo al titulo,
            # o un token distintivo, o similitud global alta. Asi "Son of a robot"
            # no cae en "Young Robot" pero "Car Bomber" si puede llegar a
            # "Carl Barker".
            # Con album match: saltamos esta comprobacion estricta.
            if album_cov == 0 and (title_cov < 0.65
                    and best_ratio < 0.86
                    and rest and rest_item
                    and not _tokens_partially_match(rest, rest_item)
                    and not _has_distinctive_match(rest, rest_item)):
                continue

            if strict_album and has_album_tag:
                # Album real coincide: es la senal autoritativa. Incluir la pista
                # aunque el titulo/artista tengan typos de voz.
                confidence = 0.55 + 0.35 * album_cov
            elif title_cov >= required:
                confidence = (
                    0.72 * title_cov + 0.13 * artist_cov + 0.15 * best_ratio
                )
            elif best_ratio >= 0.86:
                # Palabras pegadas/errores fuertes: "Carbarker" -> "Carl Barker".
                confidence = max(0.55, best_ratio)
            elif artist_cov >= 0.99 and q_song_core:
                # Solo artista: devuelve su repertorio, con confianza baja.
                confidence = 0.40
            elif album_cov > 0 and artist_cov >= 0.5 and q_song_core:
                # Album match + artista parcial: permite buscar album con typos en artista.
                # Confianza suficiente para pasar MIN_SEARCH_CONFIDENCE (0.40).
                confidence = 0.42
            else:
                continue

        # Aplicar boost de album a la confianza final
        if q_album_core and album_cov > 0 and not (strict_album and has_album_tag):
            boost = 0.20 if has_album_tag else 0.10
            confidence = min(1.0, confidence + boost * album_cov)

        if q_full_compact and q_full_compact in {item_full_compact, item_song_compact}:
            confidence = 1.0
            title_match = 1.0
        if confidence >= MIN_SEARCH_CONFIDENCE:
            scored.append((confidence, it, title_match))
    if not scored and not q_artist and not q_album_core and not album:
        # Variante fonetica del artista ("Hell the Sun", "health", "he alth"):
        # resolver contra los artistas reales del indice y devolver su repertorio.
        resolved = _resolve_artist_query(query, items)
        if resolved:
            logger.info("Artista resuelto por fonetica: %r -> %s", query, resolved[0])
            return _artist_results(resolved[0], items, limit)
    if strict_album:
        # Dentro de un album real todas las pistas empatan en confianza: primero
        # las que coinciden con el titulo pedido y luego por numero de pista
        # (asi "de function" gana a las demas y "el album X" queda en orden).
        scored.sort(key=lambda x: (
            -x[2],
            x[1].get("track") is None,
            x[1].get("track") if x[1].get("track") is not None else 0,
            x[1].get("title", ""),
        ))
    else:
        scored.sort(key=lambda x: (-x[0], x[1].get("title", "")))
    return [it for _s, it, _m in scored[:limit]]


# --- Cola de reproduccion (PLAY_QUEUE) ---------------------------------
# Permite "despues de esta cancion pon X, y luego Y" sin cortar la pista
# actual: las canciones se encolan y el watcher las reproduce en orden
# cuando la pista en curso termina.
# Cada entrada: {"path", "title", "ext", "query", "retries": int}
PLAY_QUEUE: list = []
_QUEUE_LOCK = threading.RLock()
_QUEUE_WATCHER = {"thread": None}
_QUEUE_CURRENT_START = {"path": None, "ts": 0.0}
_QUEUE_LAST_START = {"ts": 0.0}
# Marca "cola suspendida": tras un stop explicito el watcher no debe tomar la
# parada como fin de pista ni avanzar a la siguiente encolada.
_QUEUE_PAUSED = {"flag": False}
# Historial breve de pistas reproducidas (para "previous" en la cola).
# Entradas: {"path", "title", "ts"}. Máx. 50 para no crecer indefinidamente.
_PLAY_HISTORY: list = []
_MAX_HISTORY = 50
# Margen de fin de cola configurable: posición actual >= duracion - QUEUE_END_MARGIN_MS ms
# Rango recomendado: 1500–2000 ms para evitar cambios de pista prematuros.
# Se lee también del entorno MUSIC_QUEUE_END_MARGIN_MS si se desea sobreescribir.
_QUEUE_END_MARGIN_MS_ENV = os.environ.get("MUSIC_QUEUE_END_MARGIN_MS")
if _QUEUE_END_MARGIN_MS_ENV is not None:
    try:
        QUEUE_END_MARGIN_MS = max(100, min(5000, int(float(_QUEUE_END_MARGIN_MS_ENV))))
    except (TypeError, ValueError):
        pass  # Mantiene el valor por defecto a continuación
else:
    # Valor por defecto al rango recomendado (1500-2000 ms)
    QUEUE_END_MARGIN_MS = 1800

QUEUE_START_GRACE_S = 3.0        # evita falsos "otra pista" al arrancar


def _queue_enabled() -> bool:
    raw = os.environ.get("MUSIC_QUEUE") or config.get_env("MUSIC_QUEUE") or "1"
    return str(raw).lower() in {"1", "true", "yes", "on"}


def _queue_poll_s() -> float:
    raw = os.environ.get("MUSIC_QUEUE_POLL_S") or config.get_env("MUSIC_QUEUE_POLL_S") or "0.25"
    try:
        return max(0.1, float(raw))
    except (TypeError, ValueError):
        return 0.25


def _to_ms(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _estimate_duration_s(path: str):
    """Duracion en segundos si se puede obtener sin dependencias duras."""
    ext = Path(path).suffix.lower()
    try:
        if ext == ".wav":
            import wave

            with wave.open(path, "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate() or 1
                return frames / float(rate)
        import mutagen  # type: ignore

        audio = mutagen.File(path)
        if audio is not None and getattr(audio, "info", None) is not None:
            length = getattr(audio.info, "length", None)
            if length:
                return float(length)
    except Exception:
        return None
    return None


def _remote_track_path():
    """Ruta que AIMP reporta como pista actual (remote), o None."""
    for endpoint, keys in (
        ("/track/info", ("path", "file", "filename", "url")),
        ("/player/state", ("path", "file", "filename")),
    ):
        ok, payload = _remote_request("GET", endpoint, timeout=1.0)
        if ok and isinstance(payload, dict):
            for key in keys:
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    # El plugin real no siempre envia la ruta: resolver por titulo/artista
    # contra el indice de MUSICAPAPA.
    info = _remote_track_info()
    if info.get("title"):
        return _index_path_for_title(info["title"], info.get("artist"))
    return None


def _index_path_for_title(title: str, artist: str = None) -> str | None:
    """Busca en el indice de MUSICAPAPA la ruta de un titulo/artista externos."""
    if not title:
        return None
    full = ("%s %s" % (artist, title)) if artist else title
    target = _normalize_text(full).replace(" ", "")
    target_tokens = _tokenize(full)
    title_tokens = _tokenize(title)
    if not target:
        return None
    best_path = None
    best_score = 0.0
    for it in _load_index():
        tt = it.get("title_tokens", [])
        compact = (it.get("title_norm") or "").replace(" ", "")
        if target and target in compact:
            return it["path"]
        if target_tokens and all(t in tt for t in target_tokens):
            return it["path"]
        if title_tokens and all(t in tt for t in title_tokens):
            return it["path"]
        score = max(
            _best_fuzzy_ratio(target, tt, compact),
            _best_fuzzy_ratio(_normalize_text(title).replace(" ", ""), tt, compact),
        )
        if score > best_score:
            best_score, best_path = score, it["path"]
    return best_path if best_score >= 0.75 else None


def _same_path(a: str, b: str) -> bool:
    # Guarda temprana: rutas vacías/None no se resuelven (Path("") == CWD) ni
    # provocan I/O innecesario en el watcher.
    if not a or not b:
        return False
    try:
        pa = Path(a).resolve()
        pb = Path(b).resolve()
        return pa == pb or os.path.normcase(str(pa)) == os.path.normcase(str(pb))
    except Exception:
        try:
            return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))
        except Exception:
            return a == b


_AIMP_ADOPTED = "<aimp-en-curso>"


def _remote_track_info() -> dict:
    """Metadatos que reporta AIMP (`/track/info`): titulo, artista, ruta."""
    ok, info = _remote_request("GET", "/track/info", timeout=1.0)
    if not ok or not isinstance(info, dict):
        return {}
    out = {}
    for key in ("title", "track", "name", "song"):
        value = info.get(key)
        if isinstance(value, str) and value.strip():
            out["title"] = value.strip()
            break
    for key in ("artist", "performer", "author", "albumartist"):
        value = info.get(key)
        if isinstance(value, str) and value.strip():
            out["artist"] = value.strip()
            break
    for key in ("path", "file", "filename", "url"):
        value = info.get(key)
        if isinstance(value, str) and value.strip():
            out["path"] = value.strip()
            break
    return out


def _split_artist_title(title: str):
    """'Dance Gavin Dance - Carl Barker' -> ('Dance Gavin Dance', 'Carl Barker')."""
    if title and " - " in title:
        artist, song = title.split(" - ", 1)
        return artist.strip() or None, song.strip() or title
    return None, title


def _remote_matches_internal(track: dict) -> bool:
    """True si los metadatos remotos parecen ser la pista interna actual.

    Se usa para respaldar `_CURRENT_SONG["path"]` solo cuando AIMP no reporta
    ruta pero el título/artista remotos coinciden con la pista interna. Así no
    se confunde una pista externa distinta con la última reproducida por Mochi.
    """
    internal = _CURRENT_SONG.get("path")
    if not internal or internal == _AIMP_ADOPTED:
        return False
    r_title = _normalize_text((track or {}).get("title") or "")
    r_artist = _normalize_text((track or {}).get("artist") or "")
    if not r_title:
        return False
    try:
        idx = {it["path"]: it for it in _load_index()}
        item = idx.get(internal)
    except Exception:
        item = None
    if item:
        i_title = item.get("title_clean_norm") or item.get("title_norm") or ""
        i_artist = item.get("artist_norm") or ""
    else:
        i_title = _normalize_text(Path(internal).stem)
        i_artist = ""
    r_compact = r_title.replace(" ", "")
    i_compact = (i_title or "").replace(" ", "")
    if not r_compact or not i_compact:
        return False
    if r_compact != i_compact and _compact_ratio(r_compact, i_compact) < 0.9:
        return False
    if r_artist and i_artist:
        ra, ia = r_artist.replace(" ", ""), i_artist.replace(" ", "")
        if ra != ia and _compact_ratio(ra, ia) < 0.8 and ra not in ia and ia not in ra:
            return False
    return True


def _aimp_now_playing() -> dict:
    """Estado real de AIMP: si ya reproduce algo, aunque no lo lanzara Mochi.

    Devuelve {"playing", "status", "path", "title", "artist",
    "position_ms", "duration_ms"}. Usa la API remote si esta disponible;
    si no, el proceso AIMP en ejecucion se considera ocupado para no cortar
    la pista que el usuario puso a mano.
    """
    info = {
        "playing": False,
        "status": "detenido",
        "path": None,
        "title": None,
        "artist": None,
        "position_ms": None,
        "duration_ms": None,
    }
    ok, state = _remote_request("GET", "/player/state", timeout=1.0)
    if ok and isinstance(state, dict):
        pos = _to_ms(state.get("position"))
        dur = _to_ms(state.get("duration") or state.get("length"))
        info["position_ms"] = pos
        info["duration_ms"] = dur
        raw = state.get("state") or state.get("status")
        st = str(raw).strip().lower() if raw is not None else ""
        if st in {"2", "playing", "play"} or state.get("playing") is True:
            info["playing"] = True
            info["status"] = "reproduciendo"
        elif st in {"1", "paused", "pause"} or state.get("paused") is True:
            info["playing"] = True
            info["status"] = "pausado"
        elif st in {"0", "stopped", "stop", "finished", "ended"}:
            info["playing"] = False
            info["status"] = "detenido"
        elif pos and pos > 0:
            info["playing"] = True
            info["status"] = "reproduciendo"
        if info["playing"]:
            track = _remote_track_info()
            info["path"] = track.get("path")
            info["title"] = track.get("title")
            info["artist"] = track.get("artist")
            if not info["path"]:
                info["path"] = _remote_track_path()
            if not info["path"] and _remote_matches_internal(track):
                info["path"] = _CURRENT_SONG.get("path")
        return info
    if _aimp_running():
        info["playing"] = True
        info["status"] = "reproduciendo"
    return info


def _adopt_aimp_track(state: dict) -> None:
    """Sincroniza el estado interno/watcher con la pista que AIMP ya reproduce.
    
    Si la pista es nueva, registra su inicio en BD (record_play) para que
    las reproducciones manuales en AIMP también queden en estadísticas.
    """
    path = (state or {}).get("path")
    # Proteger estado global con _MUSIC_STATE_LOCK (orden: state -> queue)
    with _MUSIC_STATE_LOCK:
        current = _CURRENT_SONG.get("path")
        if path and current and _same_path(path, current):
            return
        if not path and current:
            return
        adopted = path or _AIMP_ADOPTED
        _CURRENT_SONG["path"] = adopted
        _QUEUE_CURRENT_START["path"] = adopted
        pos_ms = (state or {}).get("position_ms") or 0
        _QUEUE_CURRENT_START["ts"] = time.monotonic() - (float(pos_ms) / 1000.0)
        _QUEUE_LAST_START["ts"] = time.monotonic()
        logger.info("AIMP ya estaba en curso; no se corta: %s", adopted)
    
    # Registrar en BD si es una pista real (no el marcador _AIMP_ADOPTED)
    # record_play usa su propia lógica de lock interno
    if path and path != _AIMP_ADOPTED:
        try:
            record_play(path)
        except Exception as e:
            logger.debug("DB record_play en _adopt_aimp_track fallo: %s", e)


def _disable_repeat() -> bool:
    """Desactiva repeat/bucle en AIMP (modo off = 0)."""
    ok, _ = _remote_request("POST", "/player/repeat", {"mode": 0}, timeout=1.0)
    return ok


def _track_finished(current: str) -> bool:
    """True si la pista `current` ya termino (o AIMP se fue a otra pista).

    Detecta:
    - posicion >= duracion - margen (final natural)
    - estado 'stopped/finished/ended'
    - AIMP saltando a otra pista distinta
    - REINICIO de la misma pista (posicion salta de cerca-del-final a cerca-del-inicio),
      tipico cuando AIMP tiene repeat activado.
    - Repeat heuristic: >= 90% de duracion sostenida durante 2 polls consecutivos.
    """
    if not current:
        return True

    ok, state = _remote_request("GET", "/player/state", timeout=1.0)
    if ok and isinstance(state, dict):
        pos = _to_ms(state.get("position"))
        dur = _to_ms(state.get("duration") or state.get("length"))
        st = str(state.get("state") or state.get("status") or "").strip().lower()

        # Estado de parada explicita
        if st in {"0", "stopped", "stop", "finished", "ended"}:
            return True

        # Deteccion por posicion: final natural (margen inmediato)
        if pos is not None and dur and dur > 0:
            if pos >= dur - QUEUE_END_MARGIN_MS:
                # Resetear contador de repeat al terminar naturalmente
                _TRACK_FINISH_COUNTER.pop(current, None)
                return True

            # Heurística de repeat >= 90% de duracion: trackea polls consecutivos
            key = current
            if key not in _TRACK_FINISH_COUNTER:
                _TRACK_FINISH_COUNTER[key] = {"sustained": 0, "positions": []}
            counter = _TRACK_FINISH_COUNTER[key]
            pos_90 = pos >= dur * 0.9  # >= 90% de duracion
            counter["positions"].append(pos)
            # Mantener solo los ultimos 2 positions
            if len(counter["positions"]) > 2:
                counter["positions"] = counter["positions"][-2:]
            # Check 1: ambos ultimos polls >= 90% (stuck at end with repeat ON)
            if len(counter["positions"]) == 2:
                if all(p >= dur * 0.9 for p in counter["positions"]):
                    # Sostenida 2 polls consecutivas >= 90%
                    _TRACK_FINISH_COUNTER.pop(current, None)
                    return True
                # Check 2: reinicio - primera cerca del final, segunda cerca del inicio
                pos_a, pos_b = counter["positions"][0], counter["positions"][1]
                near_end_a = pos_a >= dur - QUEUE_END_MARGIN_MS - 2000
                near_start_b = pos_b < 2000
                if near_end_a and near_start_b:
                    _TRACK_LAST_POS.pop(current, None)
                    _TRACK_FINISH_COUNTER.pop(current, None)
                    return True
            # Resetear if not sustained (pero solo si no hicimos detección de reinicio)
            if not pos_90:
                counter["sustained"] = 0
                counter["positions"] = []
            else:
                counter["sustained"] += 1
            _TRACK_LAST_POS[current] = pos

        # AIMP avanzo por su cuenta a otra pista (fuera de nuestra cola).
        remote_path = _remote_track_path()
        if remote_path and not _same_path(remote_path, current):
            elapsed = time.monotonic() - float(_QUEUE_LAST_START.get("ts") or 0.0)
            if elapsed >= QUEUE_START_GRACE_S:
                _TRACK_LAST_POS.pop(current, None)
                _TRACK_FINISH_COUNTER.pop(current, None)
                return True
        return False

    # Sin API remote: comprobar proceso y usar duracion estimada.
    if not _aimp_running():
        return True
    dur_s = _estimate_duration_s(current)
    if dur_s and _QUEUE_CURRENT_START.get("path") == current:
        started = float(_QUEUE_CURRENT_START.get("ts") or 0.0)
        if started > 0:
            return (time.monotonic() - started) >= (dur_s + 1.8)
    return False


_TRACK_LAST_POS = {}  # current_path -> ultima posicion (ms) conocida
_TRACK_FINISH_COUNTER = {}  # current_path -> {"sustained": int, "last_pos": int} counter for repeat heuristic >= 90%


def _record_track_completion(current_path: str, completed: bool) -> None:
    """Registra la finalización de la pista actual en SQLite.
    
    Protege el estado global con _MUSIC_STATE_LOCK.
    """
    if not current_path:
        return
    with _MUSIC_STATE_LOCK:
        play_id = _CURRENT_PLAY_ID["id"]
    if play_id is None:
        # Fallback: estimar listened_ms desde _QUEUE_CURRENT_START
        with _MUSIC_STATE_LOCK:
            started = _QUEUE_CURRENT_START.get("ts")
        if started:
            listened_ms = int((time.monotonic() - started) * 1000)
            try:
                db.record_play_end(current_path, listened_ms, completed)
            except Exception as e:
                logger.debug("DB record_play_end fallo: %s", e)
        return
    # Calcular listened_ms desde el inicio real
    with _MUSIC_STATE_LOCK:
        started = _QUEUE_CURRENT_START.get("ts")
    listened_ms = int((time.monotonic() - started) * 1000) if started else 0
    try:
        db.record_play_update(play_id, listened_ms, completed)
    except Exception as e:
        logger.debug("DB record_play_update fallo: %s", e)
    finally:
        with _MUSIC_STATE_LOCK:
            _CURRENT_PLAY_ID["id"] = None


def _queue_advance_once(force: bool = False):
    """Reproduce la siguiente pista de la cola si la actual terminó.

    Operación atómica bajo lock: peek → disable_repeat → _play_file → pop.
    Si falla _play_file: incrementa retries, backoff exponencial, no consume.
    Tras MAX_QUEUE_RETRIES: loggea error, descarta la pista (dead-letter).
    """
    # Chequeo rápido sin lock para el caso común (pista en curso no terminó)
    if not force and _QUEUE_PAUSED["flag"]:
        # stop explicito: no interpretar la parada como fin de pista.
        return None
    current = _CURRENT_SONG.get("path")
    if not force and current and not _track_finished(current):
        return None

    # Registrar finalización de la pista anterior (si la había)
    # completed=True solo si la pista terminó naturalmente (no force)
    if current:
        _record_track_completion(current, completed=not force)

    with _QUEUE_LOCK:
        # Guardia de atomicidad (solo watcher/no forzado): si otra ruta ya
        # cambió la pista actual (p.ej. music_skip), abortar para no saltar
        # dos pistas seguidas por una condición de carrera.
        if not force and _CURRENT_SONG.get("path") != current:
            return None
        if not PLAY_QUEUE:
            return None
        
        nxt = PLAY_QUEUE[0]  # peek
        path = nxt["path"]
        title = nxt.get("title", "")
        retries = nxt.get("retries", 0)

        # Asegurar que repeat está OFF al avanzar la cola
        _disable_repeat()
        
        ok = _play_file(path)
        
        if not ok:
            # Fallo de reproducción: incrementar retries y aplicar backoff
            nxt["retries"] = retries + 1
            if nxt["retries"] >= MAX_QUEUE_RETRIES:
                # Demasiados reintentos: dead-letter, descartar pista
                logger.error("Pista descartada tras %d reintentos fallidos: %s", MAX_QUEUE_RETRIES, path)
                PLAY_QUEUE.pop(0)
                _TRACK_LAST_POS.pop(path, None)  # limpiar estado de tracking
                _TRACK_FINISH_COUNTER.pop(path, None)  # limpiar contador de repeat
            else:
                delay = BASE_RETRY_DELAY_S * (2 ** retries)  # 0.5s, 1s, 2s...
                logger.warning("Reintento %d/%d en %.1fs para: %s", 
                              nxt["retries"], MAX_QUEUE_RETRIES, delay, path)
            return None
        
        # Éxito: consumir la pista de la cola
        if PLAY_QUEUE and _same_path(PLAY_QUEUE[0]["path"], path):
            # Añadir la pista actual (la que termina) al historial ANTES de avanzar
            if current and current != _AIMP_ADOPTED:
                current_title = _CURRENT_SONG.get("title") or Path(current).stem
                _add_to_history(current, current_title)
            PLAY_QUEUE.pop(0)
            _TRACK_FINISH_COUNTER.pop(path, None)  # limpiar contador de repeat
        else:
            logger.warning("Cola cambiada antes de consumir; no se avanza: %s", path)
            return None
        
    # Fuera del lock: actualizar timestamps y registrar reproducción
    _QUEUE_LAST_START["ts"] = time.monotonic()
    record_play(path)
    logger.info("Cola: reproduciendo %s", title)
    return nxt


def _queue_watcher_loop():
    while True:
        try:
            if not _queue_enabled():
                time.sleep(0.5)
                continue
            with _QUEUE_LOCK:
                empty = not PLAY_QUEUE
            if empty:
                time.sleep(1.0)
                continue
            # 0.25 s: reaccion inmediata al final de pista (pos >= dur - 0.4 s,
            # AIMP detenido o AIMP saltando a otra pista por su cuenta).
            time.sleep(_queue_poll_s())
            _queue_advance_once()
        except Exception:
            logger.exception("Error en watcher de cola de musica")
            time.sleep(0.5)


def _start_queue_watcher():
    if not _queue_enabled():
        return
    with _QUEUE_LOCK:
        t = _QUEUE_WATCHER.get("thread")
        if t is not None and t.is_alive():
            return
        t = threading.Thread(target=_queue_watcher_loop, name="music-queue", daemon=True)
        _QUEUE_WATCHER["thread"] = t
        t.start()


def _queue_public() -> list:
    with _QUEUE_LOCK:
        return [
            {
                "title": it.get("title"),
                "path": it.get("path"),
                "format": it.get("ext", ""),
            }
            for it in PLAY_QUEUE
        ]


def _add_to_history(path: str, title: str = None) -> None:
    """Añade una pista al historial de reproducción (para 'previous')."""
    if not path:
        return
    entry = {"path": path, "title": title or Path(path).stem, "ts": time.monotonic()}
    with _QUEUE_LOCK:
        _PLAY_HISTORY.append(entry)
        if len(_PLAY_HISTORY) > _MAX_HISTORY:
            _PLAY_HISTORY.pop(0)


def get_queue() -> dict:
    queue = _queue_public()
    return {"ok": True, "data": {"queue": queue, "count": len(queue)}, "error": None}


def clear_queue() -> dict:
    with _QUEUE_LOCK:
        removed = len(PLAY_QUEUE)
        PLAY_QUEUE.clear()
    return {"ok": True, "data": {"cleared": removed}, "error": None}


ENQUEUE_MIN_TITLE_COV = 0.30  # cobertura minima del titulo para encolar


def _title_coverage_for_query(query: str, item: dict) -> float:
    """Cobertura del titulo de la pista respecto a la consulta (sin el artista).

    Sirve de red de seguridad en enqueue_tracks(): si la consulta no cubre
    nada del titulo devuelve ~0 y la pista se trata como no encontrada, en
    lugar de encolar una cancion totalmente distinta.
    """
    _q_artist, q_song = _split_search_parts(query)
    q_tokens = _core_tokens(_tokenize(q_song)) if q_song else []
    if not q_tokens:
        return 1.0  # consulta vacia: nada que exigir
    item_title = item.get("title_clean") or item.get("title") or ""
    item_tokens = _core_tokens(_tokenize(item_title))
    item_artist = item.get("artist")
    if item_artist:
        artist_tokens = _core_tokens(_tokenize(item_artist))
    else:
        artist_tokens = _core_tokens(_tokenize(_split_search_parts(item.get("title") or "")[0]))
    rest = [
        t for t in q_tokens
        if not any(
            t == at or _relaxed_token_similarity(t, at) >= 0.70
            for at in artist_tokens
        )
    ]
    if not rest:
        return 1.0  # la consulta era (una variante de) el artista
    return _token_coverage(rest, item_tokens)


def _is_semantic_duplicate(item: dict, entry_title: str, entry_artist: str = None) -> bool:
    """True si la pista del indice y la entrada de cola son la misma cancion.

    Compara artista + titulo normalizados (sin guiones bajos, puntuacion,
    mayusculas ni tildes). Si el artista no coincide, no se considera duplicado
    (mismo titulo de otro artista si puede encolarse). No confunde versiones
    distintas ('(Live)', 'Remix') porque exige titulo igual, no contenido.
    """
    a1 = _normalize_text(item.get("artist") or "")
    t1 = _normalize_text(item.get("title_clean") or item.get("title") or "")
    if entry_artist is not None:
        a2, t2 = _normalize_text(entry_artist), _normalize_text(entry_title)
        if a2 and t2.startswith(a2):
            t2 = t2[len(a2):].strip()
    else:
        a2, t2 = _split_search_parts(entry_title)
        a2, t2 = _normalize_text(a2), _normalize_text(t2)
    if not t1 or not t2:
        return False
    if a1 and a2 and a1 != a2:
        return False
    if t1 == t2:
        return True
    # Entrada sin "Artista - " (p.ej. nombre de archivo con '_'): aceptar
    # contencion solo si el artista del indice aparece tambien en la entrada.
    if not a2 and len(t1) >= 8 and t1 in t2:
        entry_norm = _normalize_text(entry_title)
        if not a1 or a1 in entry_norm:
            return True
    return False


def enqueue_tracks(queries) -> dict:
    """Busca cada query y la encola EN ORDEN, sin cortar la actual.

    Evita duplicados: si la pista ya esta en PLAY_QUEUE o sonando, no se
    vuelve a insertar. `data["results"]` devuelve el estado por consulta
    (added | duplicate | not_found) para que el asistente no lea una pista
    omitida como si fuera otra cancion. Una coincidencia con cobertura de
    titulo muy baja se trata como not_found (evita falsos positivos).
    """
    if isinstance(queries, str):
        queries = [queries]
    if not queries:
        return {"ok": False, "data": {"queue": _queue_public()}, "error": "Lista de canciones vacia."}

    added, not_found, duplicates, results = [], [], [], []
    state = _aimp_now_playing()
    playing_path = state.get("path") if state.get("playing") else None
    if not playing_path and state.get("playing"):
        fallback = _CURRENT_SONG.get("path")
        if fallback and fallback != _AIMP_ADOPTED:
            playing_path = fallback

    for q in queries:
        q = (q or "").strip()
        if not q:
            continue
        res = search(q, limit=1)
        if res and _title_coverage_for_query(q, res[0]) < ENQUEUE_MIN_TITLE_COV:
            # Coincidencia demasiado debil: mejor not_found que encolar otra cancion.
            res = []
        if not res:
            not_found.append(q)
            results.append({"query": q, "status": "not_found", "title": None})
            continue
        it = res[0]
        path = it["path"]
        title = it.get("title") or Path(path).stem

        if playing_path and _same_path(playing_path, path):
            duplicates.append(title)
            results.append({
                "query": q,
                "status": "duplicate",
                "title": title,
                "reason": "playing",
            })
            continue
        # Misma cancion sonando aunque la ruta difiera (otra copia/otro tag).
        if state.get("playing") and state.get("title") and _is_semantic_duplicate(
            it, state.get("title"), state.get("artist")
        ):
            duplicates.append(title)
            results.append({
                "query": q,
                "status": "duplicate",
                "title": title,
                "reason": "playing",
            })
            continue

        entry = {
            "path": path,
            "title": title,
            "ext": it.get("ext") or Path(path).suffix.lower().lstrip("."),
            "query": q,
            "retries": 0,  # contador de reintentos para backoff
        }
        with _QUEUE_LOCK:
            existing = next(
                (
                    e for e in PLAY_QUEUE
                    if _same_path(e.get("path"), path)
                    or _is_semantic_duplicate(it, e.get("title") or "")
                ),
                None,
            )
            if existing is not None:
                existing_title = existing.get("title") or title
                duplicates.append(existing_title)
                results.append({
                    "query": q,
                    "status": "duplicate",
                    "title": existing_title,
                    "reason": "in_queue",
                })
                continue
            PLAY_QUEUE.append(entry)
        added.append(entry)
        results.append({"query": q, "status": "added", "title": title})

    if not added:
        if duplicates:
            # Todo lo pedido ya estaba en cola o sonando: no es un fallo.
            return {
                "ok": True,
                "data": {
                    "added": [],
                    "duplicates": duplicates,
                    "not_found": not_found,
                    "results": results,
                    "queue": _queue_public(),
                },
                "error": None,
            }
        return {
            "ok": False,
            "data": {
                "queue": _queue_public(),
                "not_found": not_found,
                "duplicates": duplicates,
                "results": results,
            },
            "error": "No encontre ninguna de esas canciones en MUSICAPAPA.",
        }
    _start_queue_watcher()
    if state.get("playing"):
        # Hay una pista previa en AIMP (posiblemente puesta por el usuario):
        # encolar sin pisarla y sincronizar el watcher con esa pista.
        _adopt_aimp_track(state)
    else:
        _queue_advance_once(force=True)
    return {
        "ok": True,
        "data": {
            "added": [{"title": a["title"], "path": a["path"], "format": a["ext"]} for a in added],
            "duplicates": duplicates,
            "not_found": not_found,
            "results": results,
            "queue": _queue_public(),
        },
        "error": None,
    }


def get_now_playing() -> dict:
    """Pista actual (venga de Mochi o de AIMP), estado y resumen de cola."""
    state = _aimp_now_playing()
    current = _CURRENT_SONG.get("path")
    if state.get("playing"):
        remote_path = state.get("path")
        if remote_path and (not current or not _same_path(remote_path, current)):
            _adopt_aimp_track(state)
        elif not current:
            _adopt_aimp_track(state)
        current = _CURRENT_SONG.get("path")

    path_out = state.get("path") if state.get("playing") else None
    resolved = current if current and current != _AIMP_ADOPTED else path_out
    if not resolved and current == _AIMP_ADOPTED:
        resolved = None

    title = state.get("title") if state.get("playing") else None
    artist = state.get("artist") if state.get("playing") else None
    if resolved:
        if not title:
            idx = {it["path"]: it for it in _load_index()}
            it = idx.get(resolved)
            title = it["title"] if it else Path(resolved).stem
        if title and not artist:
            split_artist, split_title = _split_artist_title(title)
            if split_artist:
                artist = split_artist
                title = split_title

    status = state.get("status") if state.get("playing") else "detenido"
    queue = _queue_public()
    return {
        "ok": True,
        "data": {
            "path": resolved,
            "title": title,
            "artist": artist,
            "status": status,
            "position_ms": state.get("position_ms"),
            "duration_ms": state.get("duration_ms"),
            "queue_count": len(queue),
            "next_track": queue[0]["title"] if queue else None,
        },
        "error": None,
    }


def _queue_match_score(query: str, title: str) -> float:
    """Confianza de que `query` identifique la pista `title` dentro de la cola."""
    q_core = _core_tokens(_tokenize(query))
    if not q_core:
        return 0.0
    _artist, song = _split_search_parts(title)
    title_core = _core_tokens(_tokenize(song))
    title_cov = _token_coverage(q_core, title_core)
    if title_cov >= 0.5:
        return 0.6 + 0.4 * title_cov
    q_compact = _normalize_text(query).replace(" ", "")
    t_compact = _normalize_text(title).replace(" ", "")
    ratio = _compact_ratio(q_compact, t_compact)
    return ratio if ratio >= 0.86 else 0.0


def _removed_queue_response(removed: dict) -> dict:
    queue = _queue_public()
    return {
        "ok": True,
        "data": {
            "removed": {
                "title": removed.get("title"),
                "path": removed.get("path"),
                "format": removed.get("ext", ""),
            },
            "queue": queue,
            "count": len(queue),
        },
        "error": None,
    }


def _queue_remove_index(index) -> dict:
    try:
        pos = int(index)
    except (TypeError, ValueError):
        return {"ok": False, "data": {"queue": _queue_public()}, "error": "Indice invalido."}
    with _QUEUE_LOCK:
        if pos < 1 or pos > len(PLAY_QUEUE):
            queue = list(PLAY_QUEUE)
            return {
                "ok": False,
                "data": {"queue": _queue_public(), "count": len(queue)},
                "error": f"Indice {pos} fuera de rango (cola de {len(queue)}).",
            }
        removed = PLAY_QUEUE.pop(pos - 1)
    return _removed_queue_response(removed)


def _queue_remove_last() -> dict:
    with _QUEUE_LOCK:
        if not PLAY_QUEUE:
            return {
                "ok": False,
                "data": {"queue": [], "count": 0},
                "error": "La cola esta vacia.",
            }
        removed = PLAY_QUEUE.pop()
    return _removed_queue_response(removed)


def remove_from_queue(index: int = None, query: str = None) -> dict:
    """Quita un item de PLAY_QUEUE por indice (1-based) o por titulo."""
    if index is None and not (query or "").strip():
        return {"ok": False, "data": {"queue": _queue_public()}, "error": "Indica 'index' o 'query'."}

    if index is not None:
        return _queue_remove_index(index)

    q_tokens = _tokenize(query)
    if not q_tokens:
        return {"ok": False, "data": {"queue": _queue_public()}, "error": "Consulta vacia."}

    removed = None
    with _QUEUE_LOCK:
        best_score = 0.0
        best_i = None
        for i, it in enumerate(PLAY_QUEUE):
            score = _queue_match_score(query, it.get("title", ""))
            if score > best_score:
                best_score, best_i = score, i
        if best_i is not None and best_score >= 0.85:
            removed = PLAY_QUEUE.pop(best_i)
    if removed is None:
        return {
            "ok": False,
            "data": {"queue": _queue_public()},
            "error": f"No encontre '{query}' en la cola.",
        }
    return _removed_queue_response(removed)


def queue_remove(query_or_index=None) -> dict:
    """Quita una pista puntual de la cola sin vaciarla.

    - None, vacio, "ultima"/"last"/"final" o -1: quita la ultima anadida.
    - int o cadena numerica: posicion 1-based (1 = la siguiente).
    - texto: titulo o parte del titulo de la pista a quitar.
    """
    if query_or_index is None or isinstance(query_or_index, bool):
        return _queue_remove_last() if query_or_index is None else {
            "ok": False,
            "data": {"queue": _queue_public()},
            "error": "Indicador invalido.",
        }
    if isinstance(query_or_index, int):
        return _queue_remove_index(query_or_index)

    text = str(query_or_index).strip()
    if not text:
        return _queue_remove_last()
    norm = _normalize_text(text)
    if norm in {"-1", "ultima", "ultimo", "last", "final"} or \
            norm.startswith("ultima") or norm.startswith("last"):
        return _queue_remove_last()
    if re.fullmatch(r"\d+", text):
        return _queue_remove_index(int(text))
    return remove_from_queue(query=text)





def play(query_or_path: str, restart: bool = False) -> dict:
    """Reproduce una pista directamente, deteniendo la actual si existe.

    No altera la cola PLAY_QUEUE: es para reproducción directa bajo demanda.

    Si la pista solicitada ya está cargada en AIMP:
    - Si está sonando y restart=False: devuelve status "already_playing" sin reiniciar.
    - Si está en pausa y restart=False: reanuda y devuelve status "resumed".
    Si restart=True, detiene y fuerza el inicio de la pista.
    """
    restart = _as_bool(restart)

    # 1. Resolver la ruta destino (path a reproducir)
    target_path = None
    target_title = None

    p = Path(query_or_path)
    if p.exists() and p.is_file():
        target_path = str(p)
        target_title = p.stem
    else:
        res = search(query_or_path, limit=1)
        if not res:
            return {"ok": False, "data": None, "error": f"No encontré '{query_or_path}' en la biblioteca."}
        chosen = res[0]
        target_path = chosen["path"]
        target_title = chosen.get("title", target_path)

    # 2. Consultar estado actual de AIMP
    try:
        current = _aimp_now_playing()
    except Exception:
        current = {"playing": False, "status": "detenido", "path": None, "title": None}

    # 3. Si ya es la misma pista cargada y no se pidió reinicio explícito
    if not restart and current.get("path") and _same_path(current["path"], target_path):
        status = current.get("status", "detenido")
        if status == "reproduciendo":
            # Ya está sonando → no reiniciar
            return {
                "ok": True,
                "data": {
                    "status": "already_playing",
                    "title": current.get("title") or target_title,
                    "path": target_path,
                    "artist": current.get("artist"),
                },
                "error": None,
            }
        elif status == "pausado":
            # En pausa → reanudar
            try:
                control("play")
            except Exception:
                pass
            return {
                "ok": True,
                "data": {
                    "status": "resumed",
                    "title": current.get("title") or target_title,
                    "path": target_path,
                    "artist": current.get("artist"),
                },
                "error": None,
            }
        # Otros estados (detenido, etc.) → caer al flujo normal

    # 4. Pista distinta o reinicio explícito → detener y arrancar de nuevo.
    # Limpiar el tracking de la pista anterior y de la objetivo para que
    # _track_finished() no dispare por posiciones residuales (p.ej. restart).
    for stale in {p for p in (current.get("path"), target_path) if p}:
        _TRACK_LAST_POS.pop(stale, None)
        _TRACK_FINISH_COUNTER.pop(stale, None)

    try:
        control("stop")
    except Exception:
        pass

    ok = _play_file(target_path)
    if ok:
        record_play(target_path)
        if _queue_enabled():
            _start_queue_watcher()
    return {"ok": ok, "data": {"path": target_path, "title": target_title}, "error": None if ok else "No se pudo abrir AIMP"}


def _pause_queue_after_stop() -> None:
    """Suspende la cola tras un stop explicito (no cuenta como fin de pista)."""
    _QUEUE_PAUSED["flag"] = True
    current = _CURRENT_SONG.get("path")
    if current:
        _TRACK_LAST_POS.pop(current, None)
        _TRACK_FINISH_COUNTER.pop(current, None)


def control(action: str) -> dict:
    action = (action or "").lower().strip()
    # Normalizar sinonimos (incluye 'resume'/'toggle', que usa el asistente).
    aliases = {
        "siguiente": "next", "next": "next",
        "anterior": "prev", "prev": "prev", "previous": "prev",
        "pausa": "pause", "pause": "pause",
        "play": "play",
        "resume": "resume", "reanudar": "resume", "reanuda": "resume",
        "continuar": "resume", "continue": "resume",
        "toggle": "toggle", "alternar": "toggle", "playpause": "toggle",
        "play_pause": "toggle", "play-pause": "toggle",
        "stop": "stop", "detener": "stop",
        "quit": "quit", "salir": "quit",
        "repetir": "repeat", "repeat": "repeat", "loop": "repeat",
    }
    cmd = aliases.get(action, action)

    # previous: primero intenta historial de cola; si no hay, delega a AIMP.
    if cmd == "prev":
        # 1. Usar historial interno de la cola si existe.
        with _QUEUE_LOCK:
            if _PLAY_HISTORY:
                prev_entry = _PLAY_HISTORY.pop()
                prev_path = prev_entry["path"]
                prev_title = prev_entry.get("title")
                # La pista actual (si hay) va al frente de la cola para poder volver.
                current = _CURRENT_SONG.get("path")
                if current and current != _AIMP_ADOPTED and current != prev_path:
                    # Evitar duplicados en la cola
                    exists = any(_same_path(e.get("path"), current) for e in PLAY_QUEUE)
                    if not exists:
                        PLAY_QUEUE.insert(0, {"path": current, "title": _CURRENT_SONG.get("title") or Path(current).stem, "ext": Path(current).suffix.lower().lstrip("."), "retries": 0})
                # Reproducir la anterior
                _disable_repeat()
                ok = _play_file(prev_path)
                if ok:
                    record_play(prev_path)
                    _QUEUE_LAST_START["ts"] = time.monotonic()
                    return {
                        "ok": True,
                        "data": {
                            "action": action,
                            "via": "history",
                            "played": prev_title or Path(prev_path).stem,
                            "path": prev_path,
                        },
                        "error": None,
                    }
                return {"ok": False, "data": {"action": action}, "error": "No se pudo reproducir la pista anterior."}
        # 2. Sin historial: delegar a AIMP WebControl.
        if _remote_available():
            ok, _ = _remote_request("POST", "/player/previous")
            if ok:
                # Adoptar la nueva pista que AIMP reporta
                try:
                    state = _aimp_now_playing()
                    if state.get("playing") and state.get("path"):
                        _adopt_aimp_track(state)
                except Exception:
                    pass
                return {"ok": True, "data": {"action": action, "via": "remote"}, "error": None}

    # next: si hay pistas encoladas, consumirlas (misma ruta que skip()).
    # Asi 'siguiente' respeta PLAY_QUEUE e historial en vez de saltar en AIMP.
    if cmd == "next":
        with _QUEUE_LOCK:
            has_queue = bool(PLAY_QUEUE)
        if has_queue:
            res = skip()
            if isinstance(res.get("data"), dict):
                res["data"]["action"] = action
            return res

    # Intentar API remota primero (AIMP WebControl) para el resto de acciones.
    if _remote_available():
        if cmd == "next":
            ok, _ = _remote_request("POST", "/player/next")
            if ok:
                return {"ok": True, "data": {"action": action, "via": "remote"}, "error": None}
        if cmd in ("resume", "play", "pause", "toggle"):
            if cmd in ("resume", "play", "pause"):
                # /player/playpause es un toggle: comprobar el estado real para
                # que 'resume' no pause lo que ya suena ni 'pause' lo reanude.
                try:
                    state = _aimp_now_playing()
                except Exception:
                    state = {}
                status = state.get("status")
                if cmd in ("resume", "play") and status == "reproduciendo":
                    return {
                        "ok": True,
                        "data": {"action": action, "status": "already_playing", "via": "remote"},
                        "error": None,
                    }
                if cmd == "pause" and status == "pausado":
                    return {
                        "ok": True,
                        "data": {"action": action, "status": "already_paused", "via": "remote"},
                        "error": None,
                    }
                if not state.get("playing") and not state.get("path"):
                    return {
                        "ok": False,
                        "data": {"action": action},
                        "error": "No hay ninguna canción cargada en AIMP.",
                    }
            ok, _ = _remote_request("POST", "/player/playpause")
            if ok:
                return {"ok": True, "data": {"action": action, "via": "remote"}, "error": None}
        if cmd == "stop":
            ok, _ = _remote_request("POST", "/player/stop")
            if ok:
                _pause_queue_after_stop()
                return {
                    "ok": True,
                    "data": {"action": action, "via": "remote", "queue_paused": True},
                    "error": None,
                }
        if cmd == "repeat":
            ok, _ = _remote_request("POST", "/player/repeat", {"mode": 1})
            if ok:
                return {"ok": True, "data": {"action": action, "via": "remote"}, "error": None}
    # Fallback CLI
    mapping = {
        "next": "/NEXT",
        "prev": "/PREV",
        "pause": "/PAUSE",
        "play": "/PLAY",
        "resume": "/PLAY",
        "toggle": "/PLAYPAUSE",
        "stop": "/STOP",
        "quit": "/QUIT",
        "repeat": "/REPEAT",
    }
    if cmd not in mapping:
        return {"ok": False, "data": None, "error": f"Acción desconocida: {action}"}
    ok = _aimp_cmd(mapping[cmd])
    if ok and cmd == "stop":
        _pause_queue_after_stop()
        return {"ok": True, "data": {"action": action, "via": "cli", "queue_paused": True}, "error": None}
    return {"ok": ok, "data": {"action": action, "via": "cli"}, "error": None if ok else "AIMP no disponible"}


SKIP_VERIFY_TIMEOUT_S = 3.0   # espera maxima a que AIMP reporte la pista nueva
SKIP_VERIFY_POLL_S = 0.15     # intervalo de sondeo durante la verificacion


def _verify_track_started(expected_path: str) -> tuple[bool, dict]:
    """Espera a que AIMP reporte como actual la pista `expected_path`.

    Devuelve (True, estado) si AIMP confirma el cambio dentro de
    SKIP_VERIFY_TIMEOUT_S; (False, ultimo_estado) si no.
    """
    deadline = time.monotonic() + SKIP_VERIFY_TIMEOUT_S
    last = {}
    while True:
        try:
            state = _aimp_now_playing()
        except Exception:
            state = {}
        if isinstance(state, dict):
            last = state
            cur = state.get("path")
            if cur and _same_path(cur, expected_path):
                return True, state
        if time.monotonic() >= deadline:
            return False, last
        time.sleep(SKIP_VERIFY_POLL_S)


def skip() -> dict:
    """Salta la pista actual y, si hay cola, reproduce la SIGUIENTE encolada.

    Deterministico con cola: hace peek → reproduce → verifica contra AIMP
    (si el remote esta disponible) → solo entonces consume la cola. Si AIMP
    no cambia de pista, la entrada permanece en la cola y se devuelve ok=False
    con el error real (que pista sigue sonando).

    Además activa el watcher de cola para que los avances naturales posteriores
    funcionen tambien cuando se usan tools de musica (p.ej. live_spike).
    """
    current = _CURRENT_SONG.get("path")
    if current and current != _AIMP_ADOPTED:
        try:
            record_skip(current)
        except Exception as e:
            logger.debug("record_skip fallo en skip(): %s", e)

    # Asegurar watcher activo para avances naturales posteriores.
    if _queue_enabled():
        _start_queue_watcher()

    # Repeat OFF siempre antes de saltar (con o sin cola).
    _disable_repeat()

    # ¿Hay cola pendiente? Peek sin consumir hasta confirmar el cambio real.
    queued = None
    expected_path = None
    title = None
    verified = False
    state = {}
    with _QUEUE_LOCK:
        if PLAY_QUEUE:
            queued = PLAY_QUEUE[0]
            expected_path = queued["path"]
            title = queued.get("title") or Path(expected_path).stem

            ok = _play_file(expected_path)
            if not ok:
                return {
                    "ok": False,
                    "data": {"action": "skip", "via": "queue", "queue": _queue_public()},
                    "error": "AIMP no disponible o no se pudo lanzar la pista.",
                }

            # Verificar que AIMP realmente cambió (si el remote responde).
            remote_on = False
            try:
                remote_on = _remote_available()
            except Exception:
                remote_on = False
            if remote_on:
                verified, state = _verify_track_started(expected_path)
                if not verified:
                    actual = (state or {}).get("title") or (state or {}).get("path")
                    msg = f"AIMP no cambió a '{title}'"
                    if actual:
                        msg += f"; sigue sonando: {actual}"
                    return {
                        "ok": False,
                        "data": {
                            "action": "skip",
                            "via": "queue",
                            "expected": title,
                            "expected_path": expected_path,
                            "actual": actual,
                            "queue": _queue_public(),
                        },
                        "error": msg,
                    }

            # Éxito (verificado o sin remote): consumir la entrada.
            if PLAY_QUEUE and _same_path(PLAY_QUEUE[0]["path"], expected_path):
                PLAY_QUEUE.pop(0)
            else:
                return {
                    "ok": False,
                    "data": {"action": "skip", "via": "queue", "queue": _queue_public()},
                    "error": "La cola cambió antes de confirmar el salto.",
                }
            _TRACK_FINISH_COUNTER.pop(expected_path, None)

    if queued is not None:
        # Fuera del lock: cerrar la reproducción anterior y registrar la nueva.
        if current:
            # Añadir la pista actual (la que se salta) al historial
            current_title = _CURRENT_SONG.get("title") or (Path(current).stem if current else "")
            _add_to_history(current, current_title)
            _TRACK_LAST_POS.pop(current, None)
            _TRACK_FINISH_COUNTER.pop(current, None)
            _record_track_completion(current, completed=False)
        _QUEUE_LAST_START["ts"] = time.monotonic()
        record_play(expected_path)

        actual_title = (state or {}).get("title") or title
        actual_path = (state or {}).get("path") or expected_path

        return {
            "ok": True,
            "data": {
                "action": "skip",
                "via": "queue",
                "played": actual_title,
                "path": actual_path,
                "verified": bool(verified),
                "queue_count": len(_queue_public()),
            },
            "error": None,
        }

    # Sin cola: siguiente de AIMP (repeat ya desactivado arriba).
    res = control("siguiente")
    if res.get("ok"):
        if current:
            _TRACK_LAST_POS.pop(current, None)
            _TRACK_FINISH_COUNTER.pop(current, None)
        # Sincronizar el estado interno con la pista que AIMP reproduzca ahora.
        try:
            state = _aimp_now_playing()
            if state.get("playing"):
                _adopt_aimp_track(state)
        except Exception as e:
            logger.debug("sync tras skip sin cola fallo: %s", e)
    if isinstance(res.get("data"), dict):
        res["data"].setdefault("action", "skip")
    else:
        res["data"] = {"action": "skip"}
    return res


def queue_play(index: int = 1) -> dict:
    """Reproduce la pista en la posicion `index` (1-based) de la cola PLAY_QUEUE.

    Comportamiento:
    - index=1: reproduce la primera pista encolada (la siguiente que sonaria tras la actual).
    - index=N: reproduce la N-esima pista encolada.
    - Las pistas ANTERIORES a `index` en la cola se DESCARTAN (se eliminan de PLAY_QUEUE).
    - La pista elegida se reproduce via _play_file() y se verifica contra AIMP
      (misma logica que skip(): _verify_track_started con timeout).
    - Si AIMP confirma el cambio: la pista elegida se registra como reproducida,
      las anteriores ya fueron descartadas, y la cola queda con las pistas POSTERIORES
      a `index`.
    - Si AIMP NO confirma: devuelve ok=False con error claro; la cola queda INTACTA
      (ni la elegida ni las anteriores se consumen).

    Args:
        index: Posicion 1-based en la cola (default=1).

    Returns:
        dict con ok, data (action, played, path, verified, discarded_count, queue),
        y error si falla.
    """
    if index < 1:
        return {
            "ok": False,
            "data": {"queue": _queue_public(), "count": len(_queue_public())},
            "error": f"Indice invalido: {index} (debe ser >= 1).",
        }

    # Peek bajo lock: validar indice, obtener la pista elegida y las anteriores a descartar
    with _QUEUE_LOCK:
        if not PLAY_QUEUE:
            return {
                "ok": False,
                "data": {"queue": [], "count": 0},
                "error": "La cola esta vacia.",
            }
        if index > len(PLAY_QUEUE):
            return {
                "ok": False,
                "data": {"queue": _queue_public(), "count": len(PLAY_QUEUE)},
                "error": f"Indice {index} fuera de rango (cola de {len(PLAY_QUEUE)}).",
            }
        # Pista elegida (peek, no consumir todavia)
        chosen = PLAY_QUEUE[index - 1]
        expected_path = chosen["path"]
        title = chosen.get("title") or Path(expected_path).stem
        # Pistas anteriores a descartar (se eliminan de la cola si AIMP confirma)
        discarded_count = index - 1

        # Desactivar repeat antes de reproducir
        _disable_repeat()

        ok = _play_file(expected_path)
        if not ok:
            return {
                "ok": False,
                "data": {"action": "queue_play", "queue": _queue_public(), "count": len(PLAY_QUEUE)},
                "error": "AIMP no disponible o no se pudo lanzar la pista.",
            }

        # Verificar que AIMP realmente cambio a la pista elegida
        remote_on = False
        try:
            remote_on = _remote_available()
        except Exception:
            remote_on = False

        if remote_on:
            verified, state = _verify_track_started(expected_path)
            if not verified:
                actual = (state or {}).get("title") or (state or {}).get("path")
                msg = f"AIMP no cambio a '{title}' (indice {index})"
                if actual:
                    msg += f"; sigue sonando: {actual}"
                return {
                    "ok": False,
                    "data": {
                        "action": "queue_play",
                        "expected": title,
                        "expected_path": expected_path,
                        "index": index,
                        "discarded_count": discarded_count,
                        "actual": actual,
                        "queue": _queue_public(),
                        "count": len(PLAY_QUEUE),
                    },
                    "error": msg,
                }
        else:
            verified = False
            state = {}

        # AIMP confirmo (o no hay remote): CONSUMIR la cola
        # Eliminar las pistas anteriores a index + la pista elegida
        # Reconstruir la cola manteniendo solo las pistas POSTERIORES a index
        with _QUEUE_LOCK:
            # Validar que la cola no cambio mientras esperabamos
            if len(PLAY_QUEUE) < index or not _same_path(PLAY_QUEUE[index - 1]["path"], expected_path):
                return {
                    "ok": False,
                    "data": {"action": "queue_play", "queue": _queue_public(), "count": len(PLAY_QUEUE)},
                    "error": "La cola cambio antes de confirmar la reproduccion.",
                }
            # Eliminar indices 0..index-1 (las anteriores + la elegida)
            discarded_titles = [
                (e.get("title") or Path(e.get("path") or "").stem)
                for e in PLAY_QUEUE[:index - 1]
            ]
            for _ in range(index):
                if PLAY_QUEUE:
                    PLAY_QUEUE.pop(0)
            # Limpiar contadores de la pista elegida
            _TRACK_FINISH_COUNTER.pop(expected_path, None)

    # Fuera del lock: registrar reproduccion y limpiar estado de la pista anterior
    current = _CURRENT_SONG.get("path")
    if current:
        _TRACK_LAST_POS.pop(current, None)
        _TRACK_FINISH_COUNTER.pop(current, None)
        _record_track_completion(current, completed=False)

    _QUEUE_LAST_START["ts"] = time.monotonic()
    record_play(expected_path)

    actual_title = (state or {}).get("title") or title
    actual_path = (state or {}).get("path") or expected_path
    return {
        "ok": True,
        "data": {
            "action": "queue_play",
            "played": actual_title,
            "path": actual_path,
            "index": index,
            "discarded_count": discarded_count,
            "discarded": discarded_titles,
            "note": (
                f"Se descartaron {discarded_count} pista(s) anterior(es) de la cola"
                if discarded_count else "Se reprodujo la primera pista de la cola"
            ),
            "verified": bool(verified),
            "queue": _queue_public(),
            "count": len(_queue_public()),
        },
        "error": None,
    }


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
