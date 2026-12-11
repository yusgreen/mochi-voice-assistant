"""Tools ejecutables con contrato uniforme."""
import json
import logging
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import config
import memory
import music
import agenda

logger = logging.getLogger(__name__)


def _contract(ok: bool, data: Any = None, error: str = None) -> Dict:
    return {"ok": ok, "data": data, "error": error}


_load_apps_cache = {"mtime": None, "data": None}


def _load_apps() -> dict:
    try:
        mtime = config.APPS_JSON.stat().st_mtime_ns if config.APPS_JSON.exists() else None
    except OSError:
        mtime = None
    if _load_apps_cache["mtime"] == mtime and _load_apps_cache["data"] is not None:
        return _load_apps_cache["data"]
    if not config.APPS_JSON.exists():
        _load_apps_cache["mtime"] = mtime
        _load_apps_cache["data"] = {}
        return {}
    try:
        data = json.loads(config.APPS_JSON.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        validated = {}
        for key, app in data.items():
            if not isinstance(app, dict):
                continue
            cmd = app.get("cmd")
            app_id = app.get("app_id")
            if isinstance(app_id, str) and app_id.strip():
                if not (isinstance(cmd, str) and cmd.strip()):
                    cmd = "explorer.exe"
            else:
                if not isinstance(cmd, str) or not cmd.strip():
                    continue
            aliases = app.get("alias", [])
            if not isinstance(aliases, list):
                aliases = []
            args = app.get("args", [])
            if not isinstance(args, list):
                args = []
            if isinstance(app_id, str) and app_id.strip() and cmd == "explorer.exe" and not any(str(a).startswith("shell:AppsFolder") for a in args):
                args = ["shell:AppsFolder\\" + app_id.strip()] + list(args)
            process = app.get("process")
            if not isinstance(process, str) or not process.strip():
                process = None
            validated[key] = {"alias": aliases, "cmd": cmd, "args": args, "app_id": (app_id.strip() if isinstance(app_id, str) else None), "process": process}
        for app in validated.values():
            low_aliases = [str(a).lower() for a in app.get("alias", [])]
            if "bloc de notas" in low_aliases and "blog de notas" not in low_aliases:
                app["alias"] = list(app.get("alias", [])) + ["blog de notas"]
        _load_apps_cache["mtime"] = mtime
        _load_apps_cache["data"] = validated
        return validated
    except (json.JSONDecodeError, OSError):
        logger.exception("Error leyendo apps.json")
        _load_apps_cache["mtime"] = mtime
        _load_apps_cache["data"] = {}
        return {}


def _find_app(name: str) -> tuple[str, list] | None:
    """Busca app por alias case-insensitive. Devuelve (cmd, args) o None.

    Incluye coincidencia aproximada (fuzzy) para tolerar typos como
    "blog de notas" -> "bloc de notas".
    """
    import difflib

    apps = _load_apps()
    name_lower = name.strip().lower()
    # 1) coincidencia exacta
    for app_data in apps.values():
        for alias in app_data.get("alias", []):
            if alias.strip().lower() == name_lower:
                return app_data.get("cmd", ""), app_data.get("args", [])
    # 2) coincidencia aproximada
    alias_map = {}
    for app_data in apps.values():
        for alias in app_data.get("alias", []):
            alias_map[alias.strip().lower()] = app_data
    matches = difflib.get_close_matches(name_lower, list(alias_map.keys()), n=2, cutoff=0.85)
    if len(matches) == 1:
        app_data = alias_map[matches[0]]
        return app_data.get("cmd", ""), app_data.get("args", [])

    return None


def _available_apps_str() -> str:
    apps = _load_apps()
    primary = [next(iter(app.get("alias", [k]))) for k, app in apps.items()]
    return ", ".join(sorted(primary))


def open_app(name: str) -> Dict:
    """Abre una app de la whitelist."""
    try:
        match = _find_app(name)
        if not match:
            return _contract(False, error=(
                f"La app '{name}' no está en la whitelist. "
                f"Apps disponibles: {_available_apps_str()}"
            ))
        cmd, args = match
        subprocess.Popen([cmd, *args], shell=False)
        return _contract(True, data=f"Abriendo {name}")
    except FileNotFoundError:
        return _contract(False, error=f"No se encontró el ejecutable para '{name}'")
    except subprocess.TimeoutExpired:
        return _contract(False, error=f"Timeout abriendo '{name}'")
    except Exception as e:
        logger.exception("Error abriendo app %s", name)
        return _contract(False, error=f"Error abriendo '{name}': {e}")


def list_apps() -> Dict:
    apps = _load_apps()
    primary = [next(iter(app.get("alias", [k]))) for k, app in apps.items()]
    return _contract(True, data=sorted(primary))


def _sandbox_path(path: str) -> Path | None:
    """Valida y resuelve path dentro del sandbox WORKSPACE_DIR."""
    try:
        p = str(path)
        if p.startswith("~"):
            return None
        target = (config.WORKSPACE_DIR / p).resolve()
        workspace_resolved = config.WORKSPACE_DIR.resolve()
        # Python 3.9+: is_relative_to
        if hasattr(target, "is_relative_to"):
            if not target.is_relative_to(workspace_resolved):
                return None
        else:
            # Fallback para <3.9
            try:
                if os.path.commonpath([str(target), str(workspace_resolved)]) != str(workspace_resolved):
                    return None
            except ValueError:
                return None
        if _is_forbidden_path(target):
            return None
        return target
    except Exception:
        return None


def create_file(path: str, content: str = "") -> Dict:
    try:
        if not path or not str(path).strip():
            return _contract(False, error="Ruta vacía")
        target = _resolve_allowed_path(path)
        if target is None:
            return _contract(False, error="Ruta no permitida (fuera del sandbox)")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return _contract(True, data=f"Archivo creado: {path}")
    except Exception as e:
        logger.exception("Error creando archivo %s", path)
        return _contract(False, error=f"Error creando archivo: {e}")


def read_file(path: str) -> Dict:
    try:
        target = _resolve_allowed_path(path)
        if target is None:
            return _contract(False, error="Ruta no permitida (fuera del sandbox)")
        if not target.exists():
            return _contract(False, error=f"No existe: {path}")
        max_bytes = int(os.environ.get("READ_FILE_MAX_BYTES") or config.get_env("READ_FILE_MAX_BYTES") or 1024 * 1024)
        size = target.stat().st_size
        if size > max_bytes:
            return _contract(False, error=f"Archivo demasiado grande ({size} bytes > {max_bytes})")
        content = target.read_text(encoding="utf-8")
        return _contract(True, data={"content": content, "size": size})
    except Exception as e:
        logger.exception("Error leyendo archivo %s", path)
        return _contract(False, error=f"Error leyendo archivo: {e}")


def delete_file(path: str) -> Dict:
    try:
        target = _resolve_allowed_path(path)
        if target is None:
            return _contract(False, error="Ruta no permitida (fuera del sandbox)")
        if not target.exists() and not target.is_symlink():
            return _contract(False, error=f"No existe: {path}")
        # Evitar borrar carpetas
        if target.is_dir() and not target.is_symlink():
            return _contract(False, error="No se pueden borrar carpetas")
        target.unlink()
        return _contract(True, data=f"Archivo borrado: {path}")
    except Exception as e:
        logger.exception("Error borrando archivo %s", path)
        return _contract(False, error=f"Error borrando archivo: {e}")


def list_files() -> Dict:
    try:
        files = []
        for p in config.WORKSPACE_DIR.rglob("*"):
            if p.is_file() and not _is_forbidden_path(p):
                rel = p.relative_to(config.WORKSPACE_DIR)
                files.append({"path": rel.as_posix(), "size": p.stat().st_size})
        return _contract(True, data=sorted(files, key=lambda x: x["path"]))
    except Exception as e:
        logger.exception("Error listando archivos")
        return _contract(False, error=f"Error listando archivos: {e}")


def add_note(texto: str) -> Dict:
    try:
        note = memory.add_note(texto)
        return _contract(True, data=note)
    except ValueError as e:
        return _contract(False, error=str(e))
    except Exception as e:
        logger.exception("Error añadiendo nota")
        return _contract(False, error=f"Error añadiendo nota: {e}")


def list_notes() -> Dict:
    try:
        notes = memory.list_notes()
        return _contract(True, data=notes)
    except Exception as e:
        logger.exception("Error listando notas")
        return _contract(False, error=f"Error listando notas: {e}")


def search_notes(query: str) -> Dict:
    try:
        notes = memory.search_notes(query)
        return _contract(True, data=notes)
    except Exception as e:
        logger.exception("Error buscando notas")
        return _contract(False, error=f"Error buscando notas: {e}")


def delete_note(note_id: str) -> Dict:
    try:
        ok = memory.delete_note(note_id)
        if not ok:
            return _contract(False, error=f"Nota no encontrada: {note_id}")
        return _contract(True, data=f"Nota borrada: {note_id}")
    except Exception as e:
        logger.exception("Error borrando nota")
        return _contract(False, error=f"Error borrando nota: {e}")


_FORBIDDEN_NAMES = (
    ".env",
    "youtube_token.json",
    "credentials.json",
    "secrets.json",
    "token.json",
    "id_rsa",
    "id_ed25519",
)
_FORBIDDEN_EXTENSIONS = (".pem", ".key", ".pfx", ".p12")
_EXECUTABLE_EXTENSIONS = (
    ".exe", ".bat", ".cmd", ".ps1", ".msi", ".scr", ".vbs", ".vbe", ".js",
    ".jse", ".wsf", ".wsh", ".com", ".pif", ".hta", ".cpl", ".jar", ".msix",
    ".appx",
    # .lnk y .url son lanzadores: pueden apuntar fuera de los roots.
    ".lnk", ".url", ".reg", ".inf", ".msc", ".dll", ".sys", ".application",
    ".appref-ms", ".gadget", ".settingcontent-ms", ".psm1", ".ps2", ".job",
)


def _is_forbidden_path(target: Path) -> bool:
    """Bloquea credenciales y datos de sesion aunque esten bajo un root permitido."""
    try:
        resolved = target.resolve()
    except Exception:
        resolved = target
    name = resolved.name.lower()
    if name == ".env" or name.startswith(".env."):
        return True
    if name in _FORBIDDEN_NAMES:
        return True
    if resolved.suffix.lower() in _FORBIDDEN_EXTENSIONS:
        return True
    try:
        resolved.relative_to((config.DATA_DIR / "edge_mochi_profile").resolve())
        return True
    except ValueError:
        pass
    except Exception:
        pass
    try:
        resolved.relative_to(config.DATA_DIR.resolve())
        if "token" in name:
            return True
    except ValueError:
        pass
    except Exception:
        pass
    return False


def _allowed_roots() -> list:
    roots = [config.WORKSPACE_DIR]
    home = Path.home()
    for sub in ("Documents", "Downloads", "Desktop", "Pictures", "Music", "Videos"):
        p = home / sub
        if p.exists():
            roots.append(p)
    env = os.environ.get("FILE_SEARCH_ROOTS")
    if env:
        for part in env.split(";"):
            p = Path(part.strip()).expanduser()
            if p.exists():
                roots.append(p)
    return roots


def _is_allowed_path(path) -> bool:
    try:
        target = Path(path).expanduser().resolve()
    except Exception:
        return False
    if _is_forbidden_path(target):
        return False
    for r in _allowed_roots():
        try:
            if target.is_relative_to(r.resolve()):
                return True
        except Exception:
            continue
    return False


def _resolve_allowed_path(path) -> Path | None:
    """Resuelve una ruta: relativas se sandboxean a workspace; absolutas/~ deben estar en carpetas permitidas."""
    p = str(path)
    if os.path.isabs(p) or p.startswith("~"):
        target = Path(p).expanduser().resolve()
        return target if _is_allowed_path(target) else None
    return _sandbox_path(p)


def is_inside_workspace(path) -> bool:
    """True si la ruta resuelta queda dentro de WORKSPACE_DIR."""
    p = str(path)
    try:
        if os.path.isabs(p) or p.startswith("~"):
            target = Path(p).expanduser().resolve()
            p = target.relative_to(config.WORKSPACE_DIR.resolve()).as_posix()
        return _sandbox_path(p) is not None
    except Exception:
        return False


_HOST_PORT_RE = re.compile(r"^[A-Za-z0-9._-]+:\d+(?:[/?#].*)?$")
_BLOCKED_URL_SCHEMES = ("javascript", "data", "file", "vbscript",
                        "blob", "filesystem", "view-source", "chrome", "edge", "about",
                        "resource", "moz-extension", "chrome-extension", "devtools", "jar")


def _normalize_web_url(url: str) -> str:
    """Antepone https:// si la URL no trae esquema."""
    from urllib.parse import urlparse

    s = str(url or "").strip()
    if not s:
        return s
    m_scheme = re.match(r"^([A-Za-z][A-Za-z0-9+.\-]*):", s)
    if m_scheme and m_scheme.group(1).lower() in _BLOCKED_URL_SCHEMES:
        # Un esquema bloqueado nunca debe convertirse en http(s).
        return s
    if _HOST_PORT_RE.match(s):
        return "https://" + s
    try:
        if not urlparse(s).scheme:
            s = "https://" + s
    except Exception:
        pass
    return s


def _is_safe_web_url(url: str) -> bool:
    """Solo permite http y https; bloquea file, data, javascript y esquemas de navegador."""
    from urllib.parse import urlparse

    try:
        s = str(url or "").strip()
        if not s:
            return False
        scheme = urlparse(s).scheme.lower()
        return scheme in ("http", "https")
    except Exception:
        return False


def search_files(query: str = "", root: str = None, max_results: int = 50, max_depth: int = 6, sort: str = "created",
                created_after: str = None, created_before: str = None, name_contains: str = None, kind: str = "files") -> Dict:
    """Busca archivos y/o carpetas por nombre (contiene) en carpetas permitidas."""
    query = (query or "").strip()
    term = (name_contains or query).strip().lower()
    if not term and created_after is None and created_before is None:
        return _contract(False, error="Falta el término de búsqueda o un filtro de fecha")
    try:
        max_results = int(max_results)
        max_depth = int(max_depth)
    except (TypeError, ValueError):
        max_results = 20
        max_depth = 4
    max_results = max(1, min(max_results, 100))
    max_depth = max(1, min(max_depth, 12))
    kind = (kind or "files").strip().lower()
    if kind not in {"files", "dirs", "both"}:
        kind = "files"
    want_files = kind in {"files", "both"}
    want_dirs = kind in {"dirs", "both"}

    roots = _allowed_roots()
    if root:
        r = Path(root).expanduser()
        if not r.exists() or not _is_allowed_path(r):
            return _contract(False, error="Carpeta no permitida o inexistente")
        roots = [r]

    # Parsear filtros de fecha
    def _parse_date(s):
        if not s:
            return None
        s = str(s).strip().lower()
        if s in ("hoy", "today"):
            from datetime import date
            return date.today()
        if s in ("ayer", "yesterday"):
            from datetime import date, timedelta
            return date.today() - timedelta(days=1)
        if s in ("semana pasada", "last week"):
            from datetime import date, timedelta
            return date.today() - timedelta(days=7)
        if s in ("mes pasado", "last month"):
            from datetime import date, timedelta
            return date.today() - timedelta(days=30)
        try:
            from datetime import date
            return date.fromisoformat(s)
        except ValueError:
            return None

    after = _parse_date(created_after)
    before = _parse_date(created_before)

    results = []
    seen = set()
    heavy = {"node_modules", "__pycache__", ".git", ".venv", "venv"}
    for rootdir in roots:
        try:
            for dirpath, dirnames, filenames in os.walk(rootdir):
                try:
                    rel = Path(dirpath).relative_to(rootdir.resolve())
                except Exception:
                    rel = Path(dirpath).relative_to(rootdir)
                if len(rel.parts) > max_depth:
                    dirnames[:] = []
                    continue
                dirnames[:] = [
                    d for d in dirnames
                    if not d.startswith(".") and d not in heavy
                    and not _is_forbidden_path(Path(dirpath) / d)
                ]
                if want_dirs:
                    for dn in dirnames:
                        if term and term not in dn.lower():
                            continue
                        p = Path(dirpath) / dn
                        if _is_forbidden_path(p):
                            continue
                        key = str(p)
                        if key in seen:
                            continue
                        seen.add(key)
                        try:
                            st = p.stat()
                            created_date = datetime.fromtimestamp(st.st_ctime).date()
                            if after is not None and created_date < after:
                                continue
                            if before is not None and created_date > before:
                                continue
                            results.append({
                                "path": str(p),
                                "name": dn,
                                "type": "dir",
                                "modified": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                                "created": datetime.fromtimestamp(st.st_ctime).isoformat(timespec="seconds"),
                            })
                        except Exception:
                            results.append({"path": str(p), "name": dn, "type": "dir"})
                        if len(results) >= max_results:
                            break
                if len(results) >= max_results:
                    break
                if want_files:
                    for fn in filenames:
                        if term and term not in fn.lower():
                            continue
                        p = Path(dirpath) / fn
                        if _is_forbidden_path(p):
                            continue
                        key = str(p)
                        if key in seen:
                            continue
                        seen.add(key)
                        try:
                            st = p.stat()
                            created_date = datetime.fromtimestamp(st.st_ctime).date()
                            if after is not None and created_date < after:
                                continue
                            if before is not None and created_date > before:
                                continue
                            results.append({
                                "path": str(p),
                                "name": fn,
                                "type": "file",
                                "size": st.st_size,
                                "modified": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                                "created": datetime.fromtimestamp(st.st_ctime).isoformat(timespec="seconds"),
                            })
                        except Exception:
                            results.append({"path": str(p), "name": fn, "type": "file"})
                        if len(results) >= max_results:
                            break
                if len(results) >= max_results:
                    break
        except Exception as e:
            logger.exception("Error buscando en %s", rootdir)
        if len(results) >= max_results:
            break

    key_map = {
        "name": lambda f: f.get("name", "").lower(),
        "created": lambda f: f.get("created", ""),
        "modified": lambda f: f.get("modified", ""),
        "size": lambda f: f.get("size", 0),
    }
    sk = (sort or "name").lower()
    if sk not in key_map:
        sk = "name"
    reverse = sk in ("created", "modified", "size")
    try:
        results.sort(key=key_map[sk], reverse=reverse)
    except Exception:
        pass

    return _contract(True, data={"query": query, "count": len(results), "files": results})


def _parse_iso8601_duration(s: str) -> str:
    """Convierte PT1H2M3S a formato legible (1:02:03)."""
    if not s or not isinstance(s, str):
        return ""
    if s in ("P0D", "PT0S"):
        return "EN VIVO"
    m = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$", s)
    if not m:
        return s
    h = int(m.group(1) or 0)
    mi = int(m.group(2) or 0)
    sec = int(m.group(3) or 0)
    if h:
        return f"{h}:{mi:02d}:{sec:02d}"
    return f"{mi}:{sec:02d}"


def youtube_search(query: str, max_results: int = 3) -> Dict:
    """Busca videos en YouTube usando la YouTube Data API v3 (requiere YOUTUBE_API_KEY).

    Por defecto devuelve solo 3 resultados para no leer listas largas en voz alta.
    """
    import urllib.request
    import urllib.parse
    import urllib.error

    query = (query or "").strip()
    if not query:
        return _contract(False, error="Falta el término de búsqueda")
    api_key = (os.environ.get("YOUTUBE_API_KEY") or config.get_env("YOUTUBE_API_KEY") or "").strip()
    if not api_key:
        return _contract(False, error="Falta YOUTUBE_API_KEY en .env")
    try:
        max_results = int(max_results)
    except Exception:
        max_results = 3
    max_results = max(1, min(max_results, 10))

    def _get_json(url: str):
        req = urllib.request.Request(url, headers={"User-Agent": "Mochi/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        params = {
            "part": "snippet",
            "q": query,
            "type": "video",
            "maxResults": str(max_results),
            "key": api_key,
        }
        search_url = "https://www.googleapis.com/youtube/v3/search?" + urllib.parse.urlencode(params)
        data = _get_json(search_url)
        items = data.get("items") or []
        video_ids = []
        for it in items[:max_results]:
            vid = (((it.get("id") or {}).get("videoId")) or "").strip()
            if vid:
                video_ids.append(vid)
        durations = {}
        if video_ids:
            vparams = {
                "part": "contentDetails,statistics",
                "id": ",".join(video_ids),
                "key": api_key,
            }
            vurl = "https://www.googleapis.com/youtube/v3/videos?" + urllib.parse.urlencode(vparams)
            vdata = _get_json(vurl)
            for vit in (vdata.get("items") or []):
                vid = vit.get("id")
                cd = vit.get("contentDetails") or {}
                st = vit.get("statistics") or {}
                durations[vid] = {
                    "duration": _parse_iso8601_duration(cd.get("duration", "")),
                    "views": st.get("viewCount"),
                }
        results = []
        for it in items[:max_results]:
            vid = (((it.get("id") or {}).get("videoId")) or "").strip()
            sn = it.get("snippet") or {}
            if not vid:
                continue
            info = durations.get(vid, {})
            results.append({
                "title": sn.get("title", ""),
                "channel": sn.get("channelTitle", ""),
                "video_id": vid,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "duration": info.get("duration", ""),
                "views": info.get("views"),
                "publishedAt": sn.get("publishedAt", ""),
            })
        return _contract(True, data={"query": query, "count": len(results), "results": results})
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="ignore")[:200]
        except Exception:
            pass
        logger.exception("Error HTTP en youtube_search")
        return _contract(False, error=f"Error YouTube API ({e.code}): {body or e.reason}")
    except Exception as e:
        logger.exception("Error en youtube_search")
        return _contract(False, error=f"Error buscando en YouTube: {e}")


# --- YouTube OAuth (playlists/cuenta propia) ---

_YT_SCOPES = "https://www.googleapis.com/auth/youtube.readonly"
_YT_TOKEN_FILE = config.DATA_DIR / "youtube_token.json"


def _yt_load_token() -> dict:
    if _YT_TOKEN_FILE.exists():
        try:
            return json.loads(_YT_TOKEN_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _yt_save_token(token: dict) -> None:
    _YT_TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    _YT_TOKEN_FILE.write_text(json.dumps(token, ensure_ascii=False, indent=2), encoding="utf-8")


def _yt_refresh_token(token: dict) -> dict:
    import urllib.request, urllib.parse, urllib.error
    client_id = (os.environ.get("YOUTUBE_CLIENT_ID") or config.get_env("YOUTUBE_CLIENT_ID") or "").strip()
    client_secret = (os.environ.get("YOUTUBE_CLIENT_SECRET") or config.get_env("YOUTUBE_CLIENT_SECRET") or "").strip()
    rt = token.get("refresh_token")
    if not (client_id and client_secret and rt):
        return token
    body = urllib.parse.urlencode({
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": rt,
        "grant_type": "refresh_token",
    }).encode("utf-8")
    req = urllib.request.Request("https://oauth2.googleapis.com/token", data=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    token["access_token"] = data.get("access_token", token.get("access_token"))
    if data.get("expires_in"):
        token["expires_at"] = int(time.time()) + int(data["expires_in"]) - 30
    _yt_save_token(token)
    return token


def _yt_get_access_token() -> str | None:
    token = _yt_load_token()
    if not token.get("access_token"):
        return None
    if int(token.get("expires_at") or 0) <= int(time.time()):
        try:
            token = _yt_refresh_token(token)
        except Exception:
            logger.exception("Error refrescando token de YouTube")
            return None
    return token.get("access_token")


def _yt_api_get(url: str, access_token: str) -> dict:
    import urllib.request, urllib.error
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {access_token}", "User-Agent": "Mochi/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def youtube_auth() -> Dict:
    """Inicia OAuth de YouTube (abre navegador, captura callback local) y guarda el token."""
    import urllib.parse, urllib.request, urllib.error
    import webbrowser
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading

    client_id = (os.environ.get("YOUTUBE_CLIENT_ID") or config.get_env("YOUTUBE_CLIENT_ID") or "").strip()
    client_secret = (os.environ.get("YOUTUBE_CLIENT_SECRET") or config.get_env("YOUTUBE_CLIENT_SECRET") or "").strip()
    if not client_id or not client_secret:
        return _contract(False, error="Faltan YOUTUBE_CLIENT_ID/YOUTUBE_CLIENT_SECRET en .env (OAuth Client ID tipo Desktop app en Google Cloud).")
    try:
        port = int(os.environ.get("YOUTUBE_OAUTH_PORT") or config.get_env("YOUTUBE_OAUTH_PORT") or 8765)
    except Exception:
        port = 8765
    redirect_uri = f"http://localhost:{port}/callback"
    state = str(int(time.time() * 1000))
    auth_params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": _YT_SCOPES,
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
    }
    auth_url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode(auth_params)
    code_box = {"code": None, "error": None}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path != "/callback":
                self.send_response(404)
                self.end_headers()
                return
            if qs.get("state", [""])[0] != state:
                code_box["error"] = "state inválido"
            elif "error" in qs:
                code_box["error"] = qs.get("error", ["error"])[0]
            else:
                code_box["code"] = qs.get("code", [None])[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            msg = "Autorización completada. Puedes cerrar esta pestaña." if code_box["code"] else f"Error: {code_box['error']}"
            self.wfile.write(f"<html><body><h3>{msg}</h3></body></html>".encode("utf-8"))

        def log_message(self, format, *args):
            return

    try:
        server = HTTPServer(("localhost", port), Handler)
    except Exception as e:
        return _contract(False, error=f"No pude iniciar servidor OAuth en localhost:{port}: {e}")
    t = threading.Thread(target=server.handle_request, daemon=True)
    t.start()
    try:
        webbrowser.open(auth_url)
    except Exception:
        pass
    t.join(timeout=180)
    try:
        server.server_close()
    except Exception:
        pass
    if code_box["error"]:
        return _contract(False, error=f"OAuth cancelado/falló: {code_box['error']}")
    if not code_box["code"]:
        return _contract(False, error="No se recibió código OAuth (timeout o cancelado).")
    try:
        body = urllib.parse.urlencode({
            "client_id": client_id,
            "client_secret": client_secret,
            "code": code_box["code"],
            "grant_type": "authorization_code",
            "redirect_uri": redirect_uri,
        }).encode("utf-8")
        req = urllib.request.Request("https://oauth2.googleapis.com/token", data=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            tok = json.loads(resp.read().decode("utf-8"))
        token = {
            "access_token": tok.get("access_token"),
            "refresh_token": tok.get("refresh_token"),
            "scope": tok.get("scope"),
            "token_type": tok.get("token_type"),
            "expires_at": int(time.time()) + int(tok.get("expires_in", 3600)) - 30,
        }
        _yt_save_token(token)
        return _contract(True, data="YouTube autorizado correctamente. Ya puedo leer tus playlists.")
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="ignore")[:200]
        except Exception:
            pass
        return _contract(False, error=f"Error canjeando token OAuth: {body or e.reason}")
    except Exception as e:
        logger.exception("Error en youtube_auth")
        return _contract(False, error=f"Error en OAuth de YouTube: {e}")


def youtube_my_playlists(max_results: int = 10) -> Dict:
    """Lista las playlists de la cuenta de YouTube autorizada (requiere youtube_auth)."""
    import urllib.parse, urllib.error
    token = _yt_get_access_token()
    if not token:
        return _contract(False, error="No hay autorización de YouTube. Di 'autoriza YouTube' o ejecuta youtube_auth primero.")
    try:
        max_results = max(1, min(int(max_results), 25))
    except Exception:
        max_results = 10
    try:
        params = {"part": "snippet,contentDetails", "mine": "true", "maxResults": str(max_results)}
        url = "https://www.googleapis.com/youtube/v3/playlists?" + urllib.parse.urlencode(params)
        data = _yt_api_get(url, token)
        items = []
        for it in (data.get("items") or []):
            sn = it.get("snippet") or {}
            cd = it.get("contentDetails") or {}
            items.append({
                "id": it.get("id"),
                "title": sn.get("title", ""),
                "description": (sn.get("description") or "")[:120],
                "count": cd.get("itemCount"),
                "publishedAt": sn.get("publishedAt", ""),
            })
        return _contract(True, data={"count": len(items), "playlists": items})
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="ignore")[:200]
        except Exception:
            pass
        return _contract(False, error=f"Error YouTube API ({e.code}): {body or e.reason}")
    except Exception as e:
        logger.exception("Error en youtube_my_playlists")
        return _contract(False, error=f"Error obteniendo playlists: {e}")


def youtube_playlist_items(playlist_id: str, max_results: int = 10) -> Dict:
    """Lista videos de una playlist de YouTube (requiere youtube_auth para playlists privadas)."""
    import urllib.parse, urllib.error
    playlist_id = (playlist_id or "").strip()
    if not playlist_id:
        return _contract(False, error="Falta playlist_id")
    token = _yt_get_access_token()
    if not token:
        return _contract(False, error="No hay autorización de YouTube. Di 'autoriza YouTube' o ejecuta youtube_auth primero.")
    try:
        max_results = max(1, min(int(max_results), 25))
    except Exception:
        max_results = 10
    try:
        params = {"part": "snippet,contentDetails", "playlistId": playlist_id, "maxResults": str(max_results)}
        url = "https://www.googleapis.com/youtube/v3/playlistItems?" + urllib.parse.urlencode(params)
        data = _yt_api_get(url, token)
        items = []
        for it in (data.get("items") or []):
            sn = it.get("snippet") or {}
            cd = it.get("contentDetails") or {}
            vid = cd.get("videoId") or ((sn.get("resourceId") or {}).get("videoId"))
            items.append({
                "title": sn.get("title", ""),
                "video_id": vid,
                "url": f"https://www.youtube.com/watch?v={vid}" if vid else "",
                "position": sn.get("position"),
                "channel": sn.get("videoOwnerChannelTitle", ""),
            })
        return _contract(True, data={"playlist_id": playlist_id, "count": len(items), "items": items})
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="ignore")[:200]
        except Exception:
            pass
        return _contract(False, error=f"Error YouTube API ({e.code}): {body or e.reason}")
    except Exception as e:
        logger.exception("Error en youtube_playlist_items")
        return _contract(False, error=f"Error obteniendo videos de playlist: {e}")


def open_file(path: str) -> Dict:
    """Abre un archivo con la aplicación por defecto de Windows."""
    if not path or not str(path).strip():
        return _contract(False, error="Ruta vacía")
    target = _resolve_allowed_path(path)
    if target is None:
        return _contract(False, error="Ruta no permitida (fuera del sandbox)")
    # La apertura de aplicaciones tiene su propia via dedicada (open_app).
    if target.suffix.lower() in _EXECUTABLE_EXTENSIONS:
        return _contract(False, error="Abrir ejecutables o accesos directos no esta permitido aqui; usa la apertura de apps.")
    if not target.exists():
        return _contract(False, error=f"No existe: {path}")
    try:
        os.startfile(str(target))
        return _contract(True, data=f"Abriendo {target.name}")
    except Exception as e:
        logger.exception("Error abriendo archivo %s", path)
        return _contract(False, error=f"Error abriendo archivo: {e}")


def _find_app_data(name: str) -> dict | None:
    apps = _load_apps()
    name_lower = name.strip().lower()
    for app_data in apps.values():
        for alias in app_data.get("alias", []):
            if alias.strip().lower() == name_lower:
                return app_data
    import difflib

    alias_map = {}
    for app_data in apps.values():
        for alias in app_data.get("alias", []):
            alias_map[alias.strip().lower()] = app_data
    matches = difflib.get_close_matches(name_lower, list(alias_map.keys()), n=2, cutoff=0.85)
    if len(matches) == 1:
        return alias_map[matches[0]]
    return None


def close_app(name: str) -> Dict:
    """Cierra (best-effort) una app de la whitelist."""
    app = _find_app_data(name)
    if not app:
        return _contract(False, error=(
            f"La app '{name}' no está en la whitelist. "
            f"Apps disponibles: {_available_apps_str()}"
        ))
    proc = app.get("process")
    if not proc:
        cmd = str(app.get("cmd", ""))
        base = os.path.basename(cmd).lower()
        if base.endswith(".exe") and base not in ("cmd.exe", "explorer.exe"):
            proc = base
    if not proc:
        return _contract(False, error=(
            f"No puedo cerrar '{name}' automáticamente (se lanza vía {app.get('cmd')}). "
            "Ciérrala manualmente."
        ))
    try:
        r = subprocess.run(["taskkill", "/IM", proc, "/T", "/F"],
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            return _contract(True, data=f"Cerrando {name}.")
        msg = (r.stderr or r.stdout or "").strip()
        return _contract(False, error=msg or f"No se pudo cerrar {name}.")
    except Exception as e:
        logger.exception("Error cerrando app %s", name)
        return _contract(False, error=f"Error cerrando {name}: {e}")


def inspect_file(path: str) -> Dict:
    """Inspecciona un archivo y devuelve metadatos/estructura (hojas, tablas, imágenes, páginas)."""
    if not path or not str(path).strip():
        return _contract(False, error="Ruta vacía")
    target = _resolve_allowed_path(path)
    if target is None:
        return _contract(False, error="Ruta no permitida (fuera del sandbox)")
    if not target.exists():
        return _contract(False, error=f"No existe: {path}")
    suffix = target.suffix.lower()
    try:
        if suffix in (".xlsx", ".xlsm", ".xls"):
            try:
                import openpyxl
            except ImportError:
                return _contract(False, error="Falta dependencia: openpyxl (pip install openpyxl)")
            wb = openpyxl.load_workbook(str(target), read_only=True, data_only=True)
            sheets = []
            for ws in wb.worksheets:
                sheets.append({"name": ws.title, "rows": ws.max_row, "cols": ws.max_column})
            wb.close()
            return _contract(True, data={"format": "excel", "sheets": len(sheets), "detail": sheets})
        if suffix == ".docx":
            try:
                import docx
            except ImportError:
                return _contract(False, error="Falta dependencia: python-docx (pip install python-docx)")
            d = docx.Document(str(target))
            # Contar imágenes embebidas
            img_count = 0
            try:
                for rel in d.part.rels.values():
                    if "image" in rel.reltype:
                        img_count += 1
            except Exception:
                pass
            return _contract(True, data={
                "format": "docx",
                "paragraphs": len(d.paragraphs),
                "tables": len(d.tables),
                "images": img_count,
            })
        if suffix == ".pdf":
            # Intentar pypdf, luego pdfplumber
            try:
                from pypdf import PdfReader
            except ImportError:
                try:
                    from PyPDF2 import PdfReader
                except ImportError:
                    PdfReader = None
            if PdfReader is not None:
                reader = PdfReader(str(target))
                return _contract(True, data={"format": "pdf", "pages": len(reader.pages)})
            try:
                import pdfplumber
            except ImportError:
                return _contract(False, error="Falta dependencia: pypdf o pdfplumber")
            with pdfplumber.open(str(target)) as pdf:
                return _contract(True, data={"format": "pdf", "pages": len(pdf.pages)})
        if suffix in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tiff"):
            try:
                from PIL import Image
            except ImportError:
                return _contract(False, error="Falta dependencia: Pillow (pip install Pillow)")
            with Image.open(str(target)) as im:
                return _contract(True, data={"format": "image", "width": im.width, "height": im.height, "mode": im.mode})
        # Texto plano
        if suffix in (".txt", ".md", ".csv", ".json", ".py", ".log"):
            try:
                content = target.read_text(encoding="utf-8", errors="replace")
                return _contract(True, data={"format": "text", "chars": len(content), "lines": content.count(chr(10)) + 1})
            except Exception as e:
                return _contract(False, error=f"Error leyendo: {e}")
        return _contract(False, error=f"Formato no soportado: {suffix}")
    except Exception as e:
        logger.exception("Error inspeccionando archivo %s", path)
        return _contract(False, error=f"Error inspeccionando: {e}")


def run_script(path: str) -> Dict:
    """Ejecuta un script .py dentro de workspace/ con confirmación previa."""
    import subprocess
    import py_compile
    import sys

    enabled = (os.environ.get("EXECUTE_SCRIPTS") or config.get_env("EXECUTE_SCRIPTS") or "0").lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return _contract(False, error="Ejecución de scripts desactivada (EXECUTE_SCRIPTS=0). Actívala en .env si lo deseas.")

    if not path or not str(path).strip():
        return _contract(False, error="Ruta vacía")
    target = _resolve_allowed_path(path)
    if target is None:
        return _contract(False, error="Ruta no permitida (fuera del sandbox)")
    if not target.exists():
        return _contract(False, error=f"No existe: {path}")
    # Solo scripts dentro de workspace para mayor seguridad
    try:
        if not target.resolve().is_relative_to(config.WORKSPACE_DIR.resolve()):
            return _contract(False, error="Solo se ejecutan scripts dentro de workspace/")
    except Exception:
        return _contract(False, error="Ruta no permitida")
    if target.suffix.lower() != ".py":
        return _contract(False, error="Solo archivos .py")
    # Verificar sintaxis
    try:
        py_compile.compile(str(target), doraise=True)
    except py_compile.PyCompileError as e:
        return _contract(False, error=f"Error de sintaxis: {e}")
    except Exception as e:
        return _contract(False, error=f"Error verificando script: {e}")

    timeout = 30
    try:
        timeout = int(os.environ.get("SCRIPT_TIMEOUT") or config.get_env("SCRIPT_TIMEOUT") or 30)
    except (TypeError, ValueError):
        timeout = 30
    try:
        r = subprocess.run(
            [sys.executable, str(target)],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(config.WORKSPACE_DIR),
        )
        out = (r.stdout or "").strip()
        err = (r.stderr or "").strip()
        if r.returncode != 0:
            return _contract(False, error=f"El script falló (código {r.returncode}): {err or out}")
        msg = out if out else "Script ejecutado correctamente."
        if err:
            msg += "\nStderr: " + err
        return _contract(True, data=msg)
    except subprocess.TimeoutExpired:
        return _contract(False, error=f"El script excedió el timeout de {timeout} s.")
    except Exception as e:
        logger.exception("Error ejecutando script %s", path)
        return _contract(False, error=f"Error ejecutando script: {e}")


def read_document(path: str, max_chars: int = 8000) -> Dict:
    """Extrae texto de un documento para resumirlo o responder preguntas."""
    if not path or not str(path).strip():
        return _contract(False, error="Ruta vacía")
    target = _resolve_allowed_path(path)
    if target is None:
        return _contract(False, error="Ruta no permitida (fuera del sandbox)")
    if not target.exists():
        return _contract(False, error=f"No existe: {path}")
    suffix = target.suffix.lower()
    text = ""
    try:
        if suffix in (".txt", ".md", ".csv", ".json", ".py", ".log", ".ini", ".yaml", ".yml"):
            text = target.read_text(encoding="utf-8", errors="replace")
        elif suffix == ".docx":
            try:
                import docx
            except ImportError:
                return _contract(False, error="Falta dependencia: python-docx (pip install python-docx)")
            d = docx.Document(str(target))
            parts = [p.text for p in d.paragraphs if p.text.strip()]
            for t in d.tables:
                for row in t.rows:
                    parts.append(" | ".join(c.text for c in row.cells))
            text = "\n".join(parts)
        elif suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                try:
                    from PyPDF2 import PdfReader
                except ImportError:
                    PdfReader = None
            if PdfReader is not None:
                reader = PdfReader(str(target))
                pages = []
                for pg in reader.pages:
                    pages.append(pg.extract_text() or "")
                text = "\n".join(pages)
            else:
                try:
                    import pdfplumber
                except ImportError:
                    return _contract(False, error="Falta dependencia: pypdf o pdfplumber")
                with pdfplumber.open(str(target)) as pdf:
                    pages = [pg.extract_text() or "" for pg in pdf.pages]
                text = "\n".join(pages)
        elif suffix in (".xlsx", ".xlsm", ".xls"):
            try:
                import openpyxl
            except ImportError:
                return _contract(False, error="Falta dependencia: openpyxl (pip install openpyxl)")
            wb = openpyxl.load_workbook(str(target), read_only=True, data_only=True)
            parts = []
            for ws in wb.worksheets:
                parts.append(f"=== Hoja: {ws.title} ===")
                for row in ws.iter_rows(values_only=True):
                    vals = [str(c) if c is not None else "" for c in row]
                    if any(v.strip() for v in vals):
                        parts.append(" | ".join(vals))
            wb.close()
            text = "\n".join(parts)
        elif suffix == ".pptx":
            try:
                import pptx
            except ImportError:
                return _contract(False, error="Falta dependencia: python-pptx (pip install python-pptx)")
            prs = pptx.Presentation(str(target))
            parts = []
            for i, slide in enumerate(prs.slides, 1):
                parts.append(f"=== Slide {i} ===")
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        parts.append(shape.text)
            text = "\n".join(parts)
        else:
            return _contract(False, error=f"Formato no soportado para lectura: {suffix}")
    except Exception as e:
        logger.exception("Error leyendo documento %s", path)
        return _contract(False, error=f"Error leyendo documento: {e}")

    if not text or not text.strip():
        return _contract(True, data={"path": path, "chars": 0, "text": "(sin texto extraíble)"})
    original_len = len(text)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n... (truncado)"
    return _contract(True, data={"path": path, "chars": original_len, "text": text})


def edit_document(path: str, action: str, old: str = None, new: str = None,
                  sheet: str = None, cell: str = None, value=None,
                  backup: bool = True) -> Dict:
    """Edita un documento de forma precisa: reemplazar texto, borrar párrafo, modificar celda Excel."""
    if not path or not str(path).strip():
        return _contract(False, error="Ruta vacía")
    target = _resolve_allowed_path(path)
    if target is None:
        return _contract(False, error="Ruta no permitida (fuera del sandbox)")
    if not target.exists():
        return _contract(False, error=f"No existe: {path}")
    action = (action or "").strip().lower()
    if action not in ("replace", "delete_paragraph", "set_cell"):
        return _contract(False, error="Acción inválida. Usa: replace, delete_paragraph, set_cell")

    # Backup
    if backup:
        try:
            import shutil
            bak = target.with_suffix(target.suffix + ".bak")
            shutil.copy2(target, bak)
        except Exception:
            pass

    suffix = target.suffix.lower()
    try:
        if suffix in (".txt", ".md", ".csv", ".json", ".py", ".log", ".ini", ".yaml", ".yml"):
            if action == "replace":
                if old is None:
                    return _contract(False, error="Falta 'old'")
                content = target.read_text(encoding="utf-8", errors="replace")
                count = content.count(old)
                content = content.replace(old, new if new is not None else "")
                target.write_text(content, encoding="utf-8")
                return _contract(True, data=f"Reemplazadas {count} ocurrencias.")
            if action == "delete_paragraph":
                if old is None:
                    return _contract(False, error="Falta 'old'")
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
                new_lines = [ln for ln in lines if old not in ln]
                removed = len(lines) - len(new_lines)
                target.write_text("".join(new_lines), encoding="utf-8")
                return _contract(True, data=f"Eliminadas {removed} líneas.")
            return _contract(False, error="Acción no soportada para texto plano")

        if suffix == ".docx":
            try:
                import docx
            except ImportError:
                return _contract(False, error="Falta dependencia: python-docx (pip install python-docx)")
            d = docx.Document(str(target))
            if action == "replace":
                if old is None:
                    return _contract(False, error="Falta 'old'")
                count = 0
                for p in d.paragraphs:
                    if old in p.text:
                        # Reemplazar preservando runs: reconstruir texto
                        full = p.text
                        new_text = full.replace(old, new if new is not None else "")
                        # Limpiar runs y poner texto nuevo
                        for run in p.runs:
                            run.text = ""
                        if p.runs:
                            p.runs[0].text = new_text
                        else:
                            p.add_run(new_text)
                        count += full.count(old)
                for t in d.tables:
                    for row in t.rows:
                        for cell in row.cells:
                            if old in cell.text:
                                for p in cell.paragraphs:
                                    if old in p.text:
                                        full = p.text
                                        new_text = full.replace(old, new if new is not None else "")
                                        for run in p.runs:
                                            run.text = ""
                                        if p.runs:
                                            p.runs[0].text = new_text
                                        else:
                                            p.add_run(new_text)
                                        count += full.count(old)
                d.save(str(target))
                return _contract(True, data=f"Reemplazadas {count} ocurrencias en docx.")
            if action == "delete_paragraph":
                if old is None:
                    return _contract(False, error="Falta 'old'")
                to_remove = []
                for p in d.paragraphs:
                    if old in p.text:
                        to_remove.append(p)
                for p in to_remove:
                    p._element.getparent().remove(p._element)
                d.save(str(target))
                return _contract(True, data=f"Eliminados {len(to_remove)} párrafos.")
            return _contract(False, error="Acción no soportada para docx")

        if suffix in (".xlsx", ".xlsm", ".xls"):
            try:
                import openpyxl
            except ImportError:
                return _contract(False, error="Falta dependencia: openpyxl (pip install openpyxl)")
            if action != "set_cell":
                return _contract(False, error="Para Excel usa action=set_cell con sheet, cell y value")
            if not cell:
                return _contract(False, error="Falta 'cell' (ej. A1)")
            wb = openpyxl.load_workbook(str(target))
            if sheet:
                if sheet not in wb.sheetnames:
                    wb.close()
                    return _contract(False, error=f"Hoja no encontrada: {sheet}")
                ws = wb[sheet]
            else:
                ws = wb.active
            ws[cell] = value
            wb.save(str(target))
            wb.close()
            return _contract(True, data=f"Celda {cell} actualizada en hoja '{ws.title}'.")

        return _contract(False, error=f"Formato no soportado para edición: {suffix}")
    except Exception as e:
        logger.exception("Error editando documento %s", path)
        # Restaurar backup si falló
        if backup:
            try:
                bak = target.with_suffix(target.suffix + ".bak")
                if bak.exists():
                    import shutil
                    shutil.copy2(bak, target)
            except Exception:
                pass
        return _contract(False, error=f"Error editando documento: {e}")


def system_power(action: str) -> Dict:
    """Control de energía del sistema (bloquear, suspender, apagar, reiniciar)."""
    enabled = (os.environ.get("SYSTEM_POWER") or config.get_env("SYSTEM_POWER") or "0").lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return _contract(False, error="Control de energia desactivado. Para activarlo, pon SYSTEM_POWER=1 en el archivo .env y reinicia Mochi.")
    action = (action or "").strip().lower()
    try:
        if action == "lock":
            subprocess.run(["rundll32.exe", "user32.dll,LockWorkStation"], timeout=10)
            return _contract(True, data="Sesión bloqueada.")
        if action == "sleep":
            subprocess.run(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"], timeout=10)
            return _contract(True, data="Suspendiendo el equipo.")
        if action == "shutdown":
            subprocess.run(["shutdown", "/s", "/t", "30"], timeout=10)
            return _contract(True, data="Apagando en 30 s. Para cancelar: 'shutdown /a' o di 'cancela el apagado'.")
        if action == "restart":
            subprocess.run(["shutdown", "/r", "/t", "30"], timeout=10)
            return _contract(True, data="Reiniciando en 30 s. Para cancelar: 'shutdown /a'.")
        if action == "cancel":
            subprocess.run(["shutdown", "/a"], timeout=10)
            return _contract(True, data="Apagado/reinicio cancelado.")
        return _contract(False, error="Acción inválida. Usa: lock, sleep, shutdown, restart, cancel.")
    except Exception as e:
        logger.exception("Error en system_power %s", action)
        return _contract(False, error=f"Error en control de energía: {e}")


def system_volume(action: str = "up", steps: int = 5) -> Dict:
    """Sube/baja/silencia el volumen del sistema Windows con teclas multimedia."""
    import ctypes

    action = (action or "").strip().lower()
    aliases = {
        "subir": "up", "aumentar": "up", "volumen_up": "up",
        "bajar": "down", "reducir": "down", "volumen_down": "down",
        "silenciar": "mute", "mudo": "mute", "mutea": "mute",
        "activar": "unmute", "quitar_silencio": "unmute", "desmutear": "unmute",
    }
    action = aliases.get(action, action)
    if action not in {"up", "down", "mute", "unmute"}:
        return _contract(False, error="Acción inválida. Usa: up, down, mute, unmute.")
    if os.name != "nt":
        return _contract(False, error="Solo disponible en Windows.")
    try:
        steps = int(steps)
    except Exception:
        steps = 5
    steps = max(1, min(steps, 50))

    VK_VOLUME_MUTE = 0xAD
    VK_VOLUME_DOWN = 0xAE
    VK_VOLUME_UP = 0xAF
    KEYUP = 0x0002

    def press(vk, times=1):
        for _ in range(times):
            ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
            ctypes.windll.user32.keybd_event(vk, 0, KEYUP, 0)
            time.sleep(0.03)

    try:
        if action == "up":
            press(VK_VOLUME_UP, steps)
            return _contract(True, data=f"Volumen subido ({steps} pasos, ~{steps * 2}%).")
        if action == "down":
            press(VK_VOLUME_DOWN, steps)
            return _contract(True, data=f"Volumen bajado ({steps} pasos, ~{steps * 2}%).")
        if action == "mute":
            press(VK_VOLUME_MUTE)
            return _contract(True, data="Silencio alternado (mute).")
        # Para desmutear sin subir el volumen neto: subir 1 y bajar 1
        press(VK_VOLUME_UP, 1)
        press(VK_VOLUME_DOWN, 1)
        return _contract(True, data="Silencio desactivado (volumen neto sin cambio).")
    except Exception as e:
        logger.exception("Error en system_volume %s", action)
        return _contract(False, error=f"Error controlando el volumen: {e}")


def window_action(action: str) -> Dict:
    """Acciones de ventana: minimize_all, snap_left, snap_right, maximize, close_active."""
    import ctypes
    import time

    action = (action or "").strip().lower()
    VK_LWIN = 0x5B
    VK_LEFT = 0x25
    VK_RIGHT = 0x27
    VK_UP = 0x26
    VK_D = 0x44
    VK_MENU = 0x12
    VK_F4 = 0x73
    KEYUP = 0x0002

    def combo(*keys):
        for k in keys:
            ctypes.windll.user32.keybd_event(k, 0, 0, 0)
        time.sleep(0.05)
        for k in reversed(keys):
            ctypes.windll.user32.keybd_event(k, 0, KEYUP, 0)
        time.sleep(0.1)

    try:
        if action in ("minimize_all", "show_desktop", "minimizar_todo"):
            combo(VK_LWIN, VK_D)
            return _contract(True, data="Minimizando todas las ventanas.")
        if action in ("snap_left", "izquierda"):
            combo(VK_LWIN, VK_LEFT)
            return _contract(True, data="Ventana ajustada a la izquierda.")
        if action in ("snap_right", "derecha"):
            combo(VK_LWIN, VK_RIGHT)
            return _contract(True, data="Ventana ajustada a la derecha.")
        if action in ("maximize", "maximizar"):
            combo(VK_LWIN, VK_UP)
            return _contract(True, data="Ventana maximizada.")
        if action in ("close_active", "cerrar_ventana"):
            combo(VK_MENU, VK_F4)
            return _contract(True, data="Cerrando ventana activa.")
        if action in ("close_tab", "cerrar_pestaña", "cerrar_pestana"):
            # Ctrl+W (cerrar pestaña activa en navegadores)
            VK_CONTROL = 0x11
            VK_W = 0x57
            combo(VK_CONTROL, VK_W)
            return _contract(True, data="Cerrando pestaña activa.")
        return _contract(False, error="Acción inválida. Usa: minimize_all, snap_left, snap_right, maximize, close_active, close_tab.")
    except Exception as e:
        logger.exception("Error en window_action %s", action)
        return _contract(False, error=f"Error en acción de ventana: {e}")


def window_target(action: str, name: str) -> Dict:
    """Minimiza/maximiza/restaura/enfoca/cierra una ventana por nombre (título)."""
    import ctypes

    action = (action or "").strip().lower()
    name = (name or "").strip()
    if not name:
        return _contract(False, error="Falta el nombre de la ventana")
    if action not in ("minimize", "maximize", "restore", "focus", "close"):
        return _contract(False, error="Acción inválida. Usa: minimize, maximize, restore, focus, close")

    SW_MINIMIZE = 6
    SW_MAXIMIZE = 3
    SW_RESTORE = 9
    user32 = ctypes.windll.user32
    found = {"hwnd": None, "title": None}

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def enum_proc(hwnd, lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length == 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        if name.lower() in title.lower():
            found["hwnd"] = hwnd
            found["title"] = title
            return False
        return True

    try:
        user32.EnumWindows(enum_proc, 0)
    except Exception as e:
        return _contract(False, error=f"Error enumerando ventanas: {e}")

    hwnd = found["hwnd"]
    if not hwnd:
        return _contract(False, error=f"No se encontró una ventana que contenga '{name}'.")

    try:
        if action == "minimize":
            user32.ShowWindow(hwnd, SW_MINIMIZE)
            return _contract(True, data=f"Minimizada: {found['title']}")
        if action == "maximize":
            user32.ShowWindow(hwnd, SW_MAXIMIZE)
            return _contract(True, data=f"Maximizada: {found['title']}")
        if action == "restore":
            user32.ShowWindow(hwnd, SW_RESTORE)
            return _contract(True, data=f"Restaurada: {found['title']}")
        if action == "focus":
            user32.SetForegroundWindow(hwnd)
            return _contract(True, data=f"Enfocada: {found['title']}")
        if action == "close":
            user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
            return _contract(True, data=f"Cerrando: {found['title']}")
    except Exception as e:
        logger.exception("Error en window_target %s %s", action, name)
        return _contract(False, error=f"Error: {e}")


def _set_clipboard(text: str) -> bool:
    try:
        import ctypes
        CF_UNICODETEXT = 13
        GMEM_MOVEABLE = 0x0002
        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32
        if not user32.OpenClipboard(0):
            return False
        user32.EmptyClipboard()
        data = text.encode("utf-16-le") + b"\x00\x00"
        h = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
        if not h:
            user32.CloseClipboard()
            return False
        p = kernel32.GlobalLock(h)
        ctypes.memmove(p, data, len(data))
        kernel32.GlobalUnlock(h)
        user32.SetClipboardData(CF_UNICODETEXT, h)
        user32.CloseClipboard()
        return True
    except Exception:
        return False


def close_tab_by_title(title: str) -> Dict:
    """Cierra una pestaña de navegador por su título usando UI Automation (PowerShell)."""
    if not title or not str(title).strip():
        return _contract(False, error="Falta el título de la pestaña")
    title = str(title).strip()

    ps_script = r'''
param([string]$Title)
Add-Type -AssemblyName UIAutomationClient
$root = [System.Windows.Automation.AutomationElement]::RootElement
$windows = $root.FindAll([System.Windows.Automation.TreeScope]::Children, [System.Windows.Automation.Condition]::TrueCondition)
foreach ($w in $windows) {
    if ($w.Current.Name -match 'Edge|Chrome|Brave|Firefox') {
        $tabCond = [System.Windows.Automation.PropertyCondition]::new([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::TabItem)
        $tabs = $w.FindAll([System.Windows.Automation.TreeScope]::Descendants, $tabCond)
        foreach ($t in $tabs) {
            if ($t.Current.Name -match [regex]::Escape($Title)) {
                $btnCond = [System.Windows.Automation.PropertyCondition]::new([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::Button)
                $btns = $t.FindAll([System.Windows.Automation.TreeScope]::Descendants, $btnCond)
                foreach ($b in $btns) {
                    if ($b.Current.Name -match 'Cerrar|Close') {
                        $inv = $b.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern)
                        $inv.Invoke()
                        Write-Output "CLOSED: $($t.Current.Name)"
                        exit 0
                    }
                }
            }
        }
    }
}
Write-Output "NOTFOUND"
'''
    import tempfile, os, subprocess
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".ps1", delete=False, encoding="utf-8") as f:
            f.write(ps_script)
            ps_path = f.name
        try:
            r = subprocess.run(
                ["powershell", "-ExecutionPolicy", "Bypass", "-File", ps_path, "-Title", title],
                capture_output=True, text=True, timeout=15,
            )
            out = (r.stdout or "").strip()
            err = (r.stderr or "").strip()
            if "CLOSED:" in out:
                return _contract(True, data=f"Pestaña cerrada: {out.replace('CLOSED: ', '')}")
            if "NOTFOUND" in out:
                return _contract(False, error=f"No se encontró una pestaña que contenga '{title}'.")
            return _contract(False, error=err or out or "Error desconocido al cerrar la pestaña.")
        finally:
            try:
                os.remove(ps_path)
            except OSError:
                pass
    except Exception as e:
        logger.exception("Error en close_tab_by_title %s", title)
        return _contract(False, error=f"Error: {e}")


def close_tabs_except(keep: str) -> Dict:
    """Cierra todas las pestañas de navegador excepto las que contengan 'keep' en el título."""
    if not keep or not str(keep).strip():
        return _contract(False, error="Falta el título de la pestaña a conservar")
    keep = str(keep).strip()

    ps_script = r'''
param([string]$Keep)
Add-Type -AssemblyName UIAutomationClient
$root = [System.Windows.Automation.AutomationElement]::RootElement
$windows = $root.FindAll([System.Windows.Automation.TreeScope]::Children, [System.Windows.Automation.Condition]::TrueCondition)
$closed = 0
foreach ($w in $windows) {
    if ($w.Current.Name -match 'Edge|Chrome|Brave|Firefox') {
        $tabCond = [System.Windows.Automation.PropertyCondition]::new([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::TabItem)
        $tabs = $w.FindAll([System.Windows.Automation.TreeScope]::Descendants, $tabCond)
        foreach ($t in $tabs) {
            if ($t.Current.Name -notmatch [regex]::Escape($Keep)) {
                $btnCond = [System.Windows.Automation.PropertyCondition]::new([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::Button)
                $btns = $t.FindAll([System.Windows.Automation.TreeScope]::Descendants, $btnCond)
                foreach ($b in $btns) {
                    if ($b.Current.Name -match 'Cerrar|Close') {
                        try {
                            $inv = $b.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern)
                            $inv.Invoke()
                            $closed++
                            Start-Sleep -Milliseconds 300
                        } catch {}
                        break
                    }
                }
            }
        }
    }
}
Write-Output "CLOSED:$closed"
'''
    import tempfile, os, subprocess
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".ps1", delete=False, encoding="utf-8") as f:
            f.write(ps_script)
            ps_path = f.name
        try:
            r = subprocess.run(
                ["powershell", "-ExecutionPolicy", "Bypass", "-File", ps_path, "-Keep", keep],
                capture_output=True, text=True, timeout=60,
            )
            out = (r.stdout or "").strip()
            err = (r.stderr or "").strip()
            if out.startswith("CLOSED:"):
                n = out.replace("CLOSED:", "").strip()
                return _contract(True, data=f"Cerradas {n} pestañas (conservando las que contienen '{keep}').")
            return _contract(False, error=err or out or "Error desconocido.")
        finally:
            try:
                os.remove(ps_path)
            except OSError:
                pass
    except Exception as e:
        logger.exception("Error en close_tabs_except %s", keep)
        return _contract(False, error=f"Error: {e}")


def close_tabs(titles: list) -> Dict:
    """Cierra varias pestañas de navegador por sus títulos (UI Automation)."""
    if not titles or not isinstance(titles, list):
        return _contract(False, error="Falta la lista de títulos")
    titles = [str(t).strip() for t in titles if str(t).strip()]
    if not titles:
        return _contract(False, error="Lista vacía")

    ps_script = r'''
param([string]$Titles)
$keep = $Titles -split "\|\|"
Add-Type -AssemblyName UIAutomationClient
$root = [System.Windows.Automation.AutomationElement]::RootElement
$windows = $root.FindAll([System.Windows.Automation.TreeScope]::Children, [System.Windows.Automation.Condition]::TrueCondition)
$closed = 0
$notFound = @()
foreach ($title in $keep) {
    $title = $title.Trim()
    if (-not $title) { continue }
    $found = $false
    foreach ($w in $windows) {
        if ($w.Current.Name -match 'Edge|Chrome|Brave|Firefox') {
            $tabCond = [System.Windows.Automation.PropertyCondition]::new([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::TabItem)
            $tabs = $w.FindAll([System.Windows.Automation.TreeScope]::Descendants, $tabCond)
            foreach ($t in $tabs) {
                if ($t.Current.Name -match [regex]::Escape($title)) {
                    $btnCond = [System.Windows.Automation.PropertyCondition]::new([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::Button)
                    $btns = $t.FindAll([System.Windows.Automation.TreeScope]::Descendants, $btnCond)
                    foreach ($b in $btns) {
                        if ($b.Current.Name -match 'Cerrar|Close') {
                            try {
                                $inv = $b.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern)
                                $inv.Invoke()
                                $closed++
                                $found = $true
                                Start-Sleep -Milliseconds 400
                            } catch {}
                            break
                        }
                    }
                    if ($found) { break }
                }
            }
            if ($found) { break }
        }
    }
    if (-not $found) { $notFound += $title }
}
Write-Output "CLOSED:$closed"
if ($notFound.Count -gt 0) { Write-Output "NOTFOUND:$($notFound -join ',')" }
'''
    import tempfile, os, subprocess
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".ps1", delete=False, encoding="utf-8") as f:
            f.write(ps_script)
            ps_path = f.name
        try:
            r = subprocess.run(
                ["powershell", "-ExecutionPolicy", "Bypass", "-File", ps_path, "-Titles", "||".join(titles)],
                capture_output=True, text=True, timeout=60,
            )
            out = (r.stdout or "").strip()
            err = (r.stderr or "").strip()
            closed_n = 0
            not_found = []
            for line in out.splitlines():
                if line.startswith("CLOSED:"):
                    try:
                        closed_n = int(line.replace("CLOSED:", "").strip())
                    except ValueError:
                        pass
                if line.startswith("NOTFOUND:"):
                    not_found = [x.strip() for x in line.replace("NOTFOUND:", "").split(",") if x.strip()]
            msg = f"Cerradas {closed_n} pestaña(s)."
            if not_found:
                msg += f" No encontradas: {', '.join(not_found)}."
            if closed_n == 0 and not not_found:
                return _contract(False, error=err or out or "No se cerró ninguna pestaña.")
            return _contract(True, data=msg)
        finally:
            try:
                os.remove(ps_path)
            except OSError:
                pass
    except Exception as e:
        logger.exception("Error en close_tabs %s", titles)
        return _contract(False, error=f"Error: {e}")


def open_tab(url: str = None) -> Dict:
    """Abre una nueva pestaña en el navegador. Si se da URL, la abre en la pestaña."""
    import ctypes, time

    if url and str(url).strip():
        url = _normalize_web_url(url)
        if not _is_safe_web_url(url):
            return _contract(False, error="Esquema de URL no permitido: usa http o https.")
        try:
            # Se evita cmd.exe: reparsing de la linea permite inyeccion con '&'.
            import webbrowser
            if not webbrowser.open_new_tab(url):
                return _contract(False, error="No pude abrir el navegador predeterminado.")
            return _contract(True, data=f"Abriendo {url} en una nueva pestaña.")
        except Exception as e:
            logger.exception("Error abriendo URL %s", url)
            return _contract(False, error=f"Error abriendo URL: {e}")

    # Sin URL: enviar Ctrl+T a la ventana activa de navegador
    try:
        user32 = ctypes.windll.user32
        VK_CONTROL = 0x11
        VK_T = 0x54
        KEYUP = 0x0002
        user32.keybd_event(VK_CONTROL, 0, 0, 0)
        time.sleep(0.05)
        user32.keybd_event(VK_T, 0, 0, 0)
        time.sleep(0.05)
        user32.keybd_event(VK_T, 0, KEYUP, 0)
        time.sleep(0.05)
        user32.keybd_event(VK_CONTROL, 0, KEYUP, 0)
        return _contract(True, data="Nueva pestaña abierta.")
    except Exception as e:
        logger.exception("Error abriendo pestaña")
        return _contract(False, error=f"Error: {e}")


def _try_skip_youtube_ad(page, wait_s: float = 8.0) -> bool:
    """Intenta omitir un anuncio de YouTube. Devuelve True si logró hacer clic en 'Omitir'."""
    import time as _time
    selectors = (
        ".ytp-ad-skip-button",
        ".ytp-ad-skip-button-modern",
        ".ytp-skip-ad-button",
        ".ytp-ad-skip-button-container button",
        "button.ytp-ad-skip-button",
    )
    start = _time.time()
    deadline = start + wait_s
    clicked = False
    while _time.time() < deadline and not clicked:
        for sel in selectors:
            try:
                loc = page.locator(sel).first
                if loc.is_visible():
                    loc.click(timeout=3000)
                    clicked = True
                    break
            except Exception:
                continue
        if not clicked:
            for txt in ("Omitir anuncio", "Omitir", "Skip Ad", "Skip"):
                try:
                    loc = page.get_by_text(txt, exact=False).first
                    if loc.is_visible():
                        loc.click(timeout=3000)
                        clicked = True
                        break
                except Exception:
                    continue
        if clicked:
            break
        # Si tras unos segundos no hay anuncio en reproducción, dejar de esperar
        try:
            ad_showing = page.locator(".ad-showing").count() > 0
        except Exception:
            ad_showing = False
        if not ad_showing and (_time.time() - start) >= 3:
            break
        _time.sleep(1)
    return clicked


# Pestañas abiertas por Mochi (navigate) para no acumularlas indefinidamente.
_MOCHI_PAGES = []


def _cdp_available() -> bool:
    port = os.environ.get("CDP_PORT") or config.get_env("CDP_PORT") or "9222"
    try:
        import urllib.request

        with urllib.request.urlopen("http://localhost:%s/json/version" % port, timeout=1) as resp:
            return getattr(resp, "status", 200) == 200
    except Exception:
        return False


def _find_msedge() -> str | None:
    import os as _os
    import shutil

    edge = shutil.which("msedge") or shutil.which("msedge.exe")
    if edge:
        return edge
    for base in (
        _os.environ.get("ProgramFiles"),
        _os.environ.get("ProgramFiles(x86)"),
        _os.environ.get("LOCALAPPDATA"),
    ):
        if not base:
            continue
        cand = _os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe")
        if _os.path.exists(cand):
            return cand
    return None


def _ensure_cdp() -> bool:
    if _cdp_available():
        return True
    auto = (os.environ.get("BROWSER_AUTO_LAUNCH") or config.get_env("BROWSER_AUTO_LAUNCH") or "1").lower() in {
        "1", "true", "yes", "on"
    }
    if not auto:
        logger.info("CDP no disponible; usando navegador por defecto")
        return False
    edge = _find_msedge()
    if not edge:
        logger.info("CDP no disponible; msedge.exe no encontrado; usando navegador por defecto")
        return False
    profile = config.DATA_DIR / "edge_mochi_profile"
    try:
        profile.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    port = os.environ.get("CDP_PORT") or config.get_env("CDP_PORT") or "9222"
    try:
        import subprocess

        subprocess.Popen(
            [edge, "--remote-debugging-port=%s" % port, "--user-data-dir=%s" % str(profile)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        logger.info("CDP no disponible; no se pudo lanzar Edge: %s", e)
        return False
    import time as _time

    deadline = _time.monotonic() + 6.0
    while _time.monotonic() < deadline:
        if _cdp_available():
            return True
        _time.sleep(0.2)
    logger.info("CDP no disponible; usando navegador por defecto")
    return False


def _friendly_browser_error(exc) -> str:
    """Traduce una excepcion de Playwright a un mensaje corto para el usuario."""
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if "timeout" in name or "timeout" in text:
        return "No pude interactuar con la pagina. Puede que no haya terminado de cargar o que el elemento no exista."
    if "connect" in text or "cdp" in text or "websocket" in text or "econnrefused" in text:
        return "No pude conectar al navegador. Verifica que Edge este abierto con depuracion remota."
    return "Ocurrio un error al automatizar el navegador."


def browser_action(action: str, url: str = None, selector: str = None, text: str = None, index: int = None, key: str = None) -> Dict:
    """Automatización de navegador vía CDP (Chrome/Edge con --remote-debugging-port)."""
    try:
        if text is None and key is not None:
            text = key
        from playwright.sync_api import sync_playwright
    except ImportError:
        return _contract(False, error="Falta dependencia: playwright (pip install playwright && playwright install chromium)")

    enabled = (os.environ.get("BROWSER_AUTOMATION") or config.get_env("BROWSER_AUTOMATION") or "0").lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return _contract(False, error="Automatización de navegador desactivada (BROWSER_AUTOMATION=0). Actívala en .env.")

    port = os.environ.get("CDP_PORT") or config.get_env("CDP_PORT") or "9222"
    action = (action or "").strip().lower()

    if action == "navigate":
        if not url:
            return _contract(False, error="Falta url")
        url = _normalize_web_url(url)
        if not _is_safe_web_url(url):
            return _contract(False, error="Esquema de URL no permitido: usa http o https.")

    def _try_connect(pw):
        try:
            return pw.chromium.connect_over_cdp(f"http://localhost:{port}")
        except Exception:
            return None

    browser = None
    try:
        with sync_playwright() as p:
            browser = _try_connect(p)
            if browser is None:
                return _contract(
                    False,
                    error="No pude conectar al navegador. Verifica que Edge este abierto con depuracion remota.",
                )
            contexts = browser.contexts
            if not contexts:
                browser.close()
                return _contract(False, error="No hay contextos de navegador abiertos.")
            ctx = contexts[0]
            pages = ctx.pages
            if not pages:
                page = ctx.new_page()
            elif action in ("video_control", "skip_ad"):
                # Preferir la pestaña de YouTube aunque no sea la activa
                yt_pages = [pg for pg in pages if "youtube.com" in (pg.url or "")]
                page = yt_pages[-1] if yt_pages else pages[-1]
            else:
                page = pages[-1]

            if action == "list_pages":
                titles = [pg.title() for pg in pages]
                browser.close()
                return _contract(True, data={"pages": titles})

            if action == "switch_tab":
                target_page = None
                if index is not None:
                    idx = int(index)
                    if 0 <= idx < len(pages):
                        target_page = pages[idx]
                if target_page is None and text:
                    t = text.lower()
                    for pg in pages:
                        try:
                            if t in (pg.title() or "").lower() or t in (pg.url or "").lower():
                                target_page = pg
                                break
                        except Exception:
                            continue
                if target_page is None:
                    browser.close()
                    return _contract(False, error="No encontré la pestaña (usa index o text).")
                try:
                    target_page.bring_to_front()
                except Exception:
                    pass
                title = ""
                try:
                    title = target_page.title()
                except Exception:
                    pass
                browser.close()
                return _contract(True, data=f"Pestaña activa: {title or '(sin título)'}")

            if action == "navigate":
                if not url:
                    browser.close()
                    return _contract(False, error="Falta url")
                # Preferir una pestaña de YouTube ya abierta si vamos a YouTube,
                # para no acumular pestañas ni perder el foco de la sesion actual.
                page = None
                is_youtube = "youtube.com" in url
                if is_youtube:
                    yt_pages = [pg for pg in ctx.pages if "youtube.com" in (pg.url or "")]
                    if yt_pages:
                        page = yt_pages[-1]
                if page is None:
                    # Reutilizar la pestaña de Mochi si sigue viva.
                    for pg in _MOCHI_PAGES:
                        if pg in ctx.pages:
                            page = pg
                            break
                if page is None:
                    for pg in ctx.pages:
                        try:
                            if getattr(pg, "evaluate", None) and pg.evaluate("() => window.__mochi_tab === true"):
                                page = pg
                                break
                        except Exception:
                            pass
                if page is None:
                    page = ctx.new_page()
                try:
                    page.goto(url, timeout=15000, wait_until="domcontentloaded")
                    try:
                        page.wait_for_load_state("domcontentloaded", timeout=5000)
                    except Exception:
                        pass
                except Exception as e:
                    # Si falla domcontentloaded, intentar con commit (mas tolerante)
                    # solo si no hemos cerrado ya la pagina.
                    if "timeout" in str(e).lower() or "TimeoutError" in type(e).__name__:
                        try:
                            page.goto(url, timeout=20000, wait_until="commit")
                            # No esperar load_state tras commit; la pagina seguira cargando
                        except Exception as e2:
                            for _old in list(_MOCHI_PAGES):
                                if _old is not page:
                                    try:
                                        _old.close()
                                    except Exception:
                                        pass
                            try:
                                browser.close()
                            except Exception:
                                pass
                            logger.warning("browser_action navigate timeout commit: %s", e2)
                            return _contract(False, error="La pagina tarda demasiado en responder; intentelo de nuevo o use otra URL.")
                    else:
                        for _old in list(_MOCHI_PAGES):
                            if _old is not page:
                                try:
                                    _old.close()
                                except Exception:
                                    pass
                        try:
                            browser.close()
                        except Exception:
                            pass
                        logger.exception("browser_action %s", action)
                        return _contract(False, error=_friendly_browser_error(e))
                for _old in list(_MOCHI_PAGES):
                    if _old is not page:
                        try:
                            _old.close()
                        except Exception:
                            pass
                try:
                    page.evaluate("() => { window.__mochi_tab = true; }")
                except Exception:
                    pass
                _MOCHI_PAGES[:] = [page]
                browser.close()
                return _contract(True, data=f"Navegado a {url}")

            if action == "get_text":
                if not _is_safe_web_url(page.url):
                    browser.close()
                    return _contract(False, error="Esquema de URL no permitido: usa http o https.")
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=5000)
                except Exception:
                    pass
                txt = page.inner_text("body")[:4000]
                browser.close()
                return _contract(True, data={"text": txt})

            if action == "click":
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=5000)
                except Exception:
                    pass
                prev_url = page.url
                if index is not None and selector:
                    page.locator(selector).nth(int(index)).click(timeout=15000)
                elif text and selector:
                    page.locator(selector).filter(has_text=text).first.click(timeout=15000)
                elif text:
                    page.get_by_text(text, exact=False).first.click(timeout=15000)
                elif selector:
                    page.click(selector, timeout=15000)
                else:
                    browser.close()
                    return _contract(False, error="Falta text o selector")
                # Auto-omitir anuncios al abrir un video de YouTube
                auto_skip = str(os.environ.get("AUTO_SKIP_ADS", "1")).strip().lower() not in ("0", "false", "no", "off")
                skipped = False
                # Esperar brevemente a que la navegación cambie la URL (p.ej. a /watch)
                if "youtube.com" in (prev_url or ""):
                    end_wait = time.time() + 4
                    while time.time() < end_wait and page.url == prev_url:
                        time.sleep(0.25)
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=5000)
                except Exception:
                    pass
                if auto_skip and "youtube.com/watch" in (page.url or ""):
                    skipped = _try_skip_youtube_ad(page, wait_s=8.0)
                browser.close()
                return _contract(True, data="Clic realizado." + (" Anuncio omitido." if skipped else ""))

            if action == "type":
                if not selector or text is None:
                    browser.close()
                    return _contract(False, error="Faltan selector y text")
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=5000)
                except Exception:
                    pass
                page.fill(selector, text, timeout=15000)
                browser.close()
                return _contract(True, data="Texto escrito.")

            if action == "press_key":
                if not text:
                    browser.close()
                    return _contract(False, error="Falta la tecla (text)")
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=5000)
                except Exception:
                    pass
                page.keyboard.press(text)
                browser.close()
                return _contract(True, data=f"Tecla '{text}' enviada.")

            if action == "screenshot":
                if not _is_safe_web_url(page.url):
                    browser.close()
                    return _contract(False, error="Esquema de URL no permitido: usa http o https.")
                import tempfile
                path = os.path.join(tempfile.gettempdir(), "mochi_screenshot.png")
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=5000)
                except Exception:
                    pass
                page.screenshot(path=path, timeout=15000)
                browser.close()
                return _contract(True, data=f"Captura guardada en {path}")

            if action == "skip_ad":
                clicked = _try_skip_youtube_ad(page, wait_s=10.0)
                browser.close()
                if clicked:
                    return _contract(True, data="Anuncio omitido.")
                return _contract(False, error="No hay anuncio omitible en este momento (puede ser un anuncio no saltable o no haber anuncio).")

            if action == "video_control":
                cmd = (text or "").strip().lower()
                aliases = {
                    "reanudar": "play", "reproducir": "play", "continuar": "play",
                    "pausar": "pause", "detener": "pause",
                    "pausa": "toggle", "play_pause": "toggle", "alternar": "toggle",
                    "siguiente": "next", "proximo": "next", "próximo": "next",
                    "anterior": "prev", "previous": "prev",
                    "subir_volumen": "volume_up", "bajar_volumen": "volume_down",
                    "silenciar": "mute", "quitar_sonido": "mute",
                    "activar_sonido": "unmute",
                    "pantalla_completa": "fullscreen",
                    "adelantar": "seek_forward", "retroceder": "seek_back",
                    "reiniciar": "restart", "estado": "status",
                }
                cmd = aliases.get(cmd, cmd)
                valid = {"play", "pause", "toggle", "next", "prev", "volume_up", "volume_down",
                         "mute", "unmute", "fullscreen", "seek_forward", "seek_back", "restart", "status"}
                if cmd not in valid:
                    browser.close()
                    return _contract(False, error=f"Comando de video inválido: {text}. Usa play, pause, toggle, next, prev, volume_up, volume_down, mute, unmute, fullscreen, seek_forward, seek_back, restart o status.")
                try:
                    info = page.evaluate("() => { const v = document.querySelector('video'); if (!v) return null; return {paused: v.paused, muted: v.muted, volume: v.volume, currentTime: v.currentTime, duration: v.duration}; }")
                    if info is None and cmd != "status":
                        browser.close()
                        return _contract(False, error="No hay ningún video en la página actual.")
                    data = {}
                    if cmd in ("play", "pause", "toggle"):
                        should_play = cmd == "play" or (cmd == "toggle" and info["paused"])
                        if cmd == "toggle" or should_play != (not info["paused"]):
                            clicked = page.evaluate("() => { const b = document.querySelector('.ytp-play-button'); if (b) { b.click(); return true; } return false; }")
                            if not clicked:
                                page.evaluate("(p) => { const v = document.querySelector('video'); if (v) { p ? v.play() : v.pause(); } }", should_play)
                        data["accion"] = "reproducir" if should_play else "pausar"
                    elif cmd in ("next", "prev"):
                        sel = ".ytp-next-button" if cmd == "next" else ".ytp-prev-button"
                        prev_url_before = page.url
                        current_t = float(info.get("currentTime") or 0)
                        clicked = page.evaluate("(s) => { const b = document.querySelector(s); if (b) { b.click(); return true; } return false; }", sel)
                        if not clicked:
                            browser.close()
                            return _contract(False, error="No encontré el botón de siguiente/anterior (¿es una página de video de YouTube?).")
                        # En YouTube, si llevas >3s, "anterior" reinicia el video; si eso pasó, hacer segundo clic.
                        if cmd == "prev" and current_t > 3:
                            time.sleep(0.7)
                            try:
                                now_t = page.evaluate("() => { const v=document.querySelector('video'); return v ? v.currentTime : null; }")
                            except Exception:
                                now_t = None
                            same_url = page.url == prev_url_before
                            if same_url and now_t is not None and float(now_t) < 3:
                                page.evaluate("(s) => { const b = document.querySelector(s); if (b) { b.click(); } }", sel)
                        data["accion"] = "siguiente video" if cmd == "next" else "video anterior"
                    elif cmd in ("volume_up", "volume_down"):
                        delta = 0.1 if cmd == "volume_up" else -0.1
                        info2 = page.evaluate("(d) => { const v = document.querySelector('video'); if (!v) return null; v.muted = false; v.volume = Math.min(1, Math.max(0, v.volume + d)); return {volume: Math.round(v.volume * 100) / 100, muted: v.muted}; }", delta)
                        data.update(info2 or {})
                        data["accion"] = "subir volumen" if cmd == "volume_up" else "bajar volumen"
                    elif cmd in ("mute", "unmute"):
                        info2 = page.evaluate("(m) => { const v = document.querySelector('video'); if (!v) return null; v.muted = m; return {muted: v.muted}; }", cmd == "mute")
                        data.update(info2 or {})
                        data["accion"] = "silenciar" if cmd == "mute" else "activar sonido"
                    elif cmd == "fullscreen":
                        clicked = page.evaluate("() => { const b = document.querySelector('.ytp-fullscreen-button'); if (b) { b.click(); return true; } return false; }")
                        if not clicked:
                            browser.close()
                            return _contract(False, error="No encontré el botón de pantalla completa.")
                        data["accion"] = "pantalla completa"
                    elif cmd in ("seek_forward", "seek_back"):
                        delta = 10 if cmd == "seek_forward" else -10
                        info2 = page.evaluate("(d) => { const v = document.querySelector('video'); if (!v) return null; const dur = isFinite(v.duration) ? v.duration : v.currentTime + Math.abs(d); v.currentTime = Math.max(0, Math.min(dur, v.currentTime + d)); return {currentTime: Math.round(v.currentTime), duration: v.duration}; }", delta)
                        data.update(info2 or {})
                        data["accion"] = "adelantar 10 s" if cmd == "seek_forward" else "retroceder 10 s"
                    elif cmd == "restart":
                        info2 = page.evaluate("() => { const v = document.querySelector('video'); if (!v) return null; v.currentTime = 0; v.play(); return {currentTime: 0}; }")
                        data.update(info2 or {})
                        data["accion"] = "reiniciar video"
                    elif cmd == "status":
                        if info is None:
                            browser.close()
                            return _contract(False, error="No hay ningún video en la página actual.")
                        data.update({
                            "paused": info["paused"],
                            "muted": info["muted"],
                            "volume": round(info["volume"], 2),
                            "currentTime": round(info["currentTime"]),
                            "duration": round(info["duration"]) if info["duration"] and info["duration"] < 1e9 else None,
                        })
                        data["accion"] = "estado"
                    browser.close()
                    return _contract(True, data=data)
                except Exception as e:
                    browser.close()
                    logger.exception("browser_action %s", action)
                    return _contract(False, error=_friendly_browser_error(e))

            browser.close()
            return _contract(False, error=f"Acción inválida: {action}")
    except Exception as e:
        logger.exception("browser_action %s", action)
        return _contract(False, error=_friendly_browser_error(e))
    finally:
        try:
            if browser is not None:
                browser.close()
        except Exception:
            pass


def append_file(path: str, content: str = "") -> Dict:
    """Añade texto al final de un archivo (creándolo si no existe)."""
    if not path or not str(path).strip():
        return _contract(False, error="Ruta vacía")
    target = _resolve_allowed_path(path)
    if target is None:
        return _contract(False, error="Ruta no permitida (fuera del sandbox)")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8") as f:
            f.write(content)
        return _contract(True, data=f"Texto añadido a: {path}")
    except Exception as e:
        logger.exception("Error añadiendo a archivo %s", path)
        return _contract(False, error=f"Error añadiendo texto: {e}")


def get_time() -> Dict:
    try:
        now = datetime.now()
        return _contract(True, data={"time": now.strftime("%H:%M:%S")})
    except Exception as e:
        logger.exception("Error obteniendo hora")
        return _contract(False, error=f"Error obteniendo hora: {e}")


def get_date() -> Dict:
    try:
        now = datetime.now()
        weekdays = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
        return _contract(True, data={
            "date": now.strftime("%Y-%m-%d"),
            "weekday": weekdays[now.weekday()]
        })
    except Exception as e:
        logger.exception("Error obteniendo fecha")
        return _contract(False, error=f"Error obteniendo fecha: {e}")


def set_user_name(name: str) -> Dict:
    try:
        memory.set_user_name(name)
        return _contract(True, data=f"Nombre cambiado a: {name}")
    except ValueError as e:
        return _contract(False, error=str(e))
    except Exception as e:
        logger.exception("Error cambiando nombre")
        return _contract(False, error=f"Error cambiando nombre: {e}")


# JSON Schemas para function calling (OpenAI compatible)
SCHEMA_OPEN_APP = {
    "type": "object",
    "properties": {"name": {"type": "string", "description": "Nombre o alias de la app"}},
    "required": ["name"],
}
SCHEMA_LIST_APPS = {"type": "object", "properties": {}}
SCHEMA_CREATE_FILE = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "Ruta relativa dentro del workspace"},
        "content": {"type": "string", "description": "Contenido del archivo", "default": ""}
    },
    "required": ["path"],
}
SCHEMA_READ_FILE = {
    "type": "object",
    "properties": {"path": {"type": "string", "description": "Ruta relativa dentro del workspace"}},
    "required": ["path"],
}
SCHEMA_DELETE_FILE = {
    "type": "object",
    "properties": {"path": {"type": "string", "description": "Ruta relativa dentro del workspace"}},
    "required": ["path"],
}
SCHEMA_LIST_FILES = {"type": "object", "properties": {}}
SCHEMA_ADD_NOTE = {
    "type": "object",
    "properties": {"texto": {"type": "string", "description": "Contenido de la nota"}},
    "required": ["texto"],
}
SCHEMA_LIST_NOTES = {"type": "object", "properties": {}}
SCHEMA_SEARCH_NOTES = {
    "type": "object",
    "properties": {"query": {"type": "string", "description": "Término de búsqueda"}},
    "required": ["query"],
}
SCHEMA_DELETE_NOTE = {
    "type": "object",
    "properties": {"note_id": {"type": "string", "description": "ID de la nota a borrar"}},
    "required": ["note_id"],
}
SCHEMA_GET_TIME = {"type": "object", "properties": {}}
SCHEMA_GET_DATE = {"type": "object", "properties": {}}
SCHEMA_SET_USER_NAME = {
    "type": "object",
    "properties": {"name": {"type": "string", "description": "Nuevo nombre del usuario"}},
    "required": ["name"],
}
SCHEMA_SEARCH_FILES = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Texto a buscar en el nombre del archivo"},
        "root": {"type": "string", "description": "Carpeta raiz opcional (debe estar permitida)"},
        "max_results": {"type": "integer", "description": "Maximo de resultados (1-100)", "default": 20},
        "max_depth": {"type": "integer", "description": "Profundidad maxima de busqueda (1-12)", "default": 4},
        "sort": {"type": "string", "description": "Orden: name, created, modified o size (default created desc para 'ultimo')", "default": "created"},
        "created_after": {"type": "string", "description": "Filtrar archivos creados después de esta fecha (YYYY-MM-DD o 'semana pasada'/'mes pasado'/'hoy'/'ayer')"},
        "created_before": {"type": "string", "description": "Filtrar archivos creados antes de esta fecha (YYYY-MM-DD)"},
        "kind": {"type": "string", "description": "Qué buscar: files, dirs o both (default files)", "enum": ["files", "dirs", "both"]},
    },
    "required": ["query"],
}
SCHEMA_YOUTUBE_SEARCH = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Término de búsqueda en YouTube"},
        "max_results": {"type": "integer", "description": "Cantidad de resultados (1-10); usa 3 salvo que pidan más", "default": 3},
    },
    "required": ["query"],
}
SCHEMA_YOUTUBE_AUTH = {"type": "object", "properties": {}, "required": []}
SCHEMA_YOUTUBE_MY_PLAYLISTS = {
    "type": "object",
    "properties": {"max_results": {"type": "integer", "description": "Cantidad de playlists (1-25)", "default": 10}},
    "required": [],
}
SCHEMA_YOUTUBE_PLAYLIST_ITEMS = {
    "type": "object",
    "properties": {
        "playlist_id": {"type": "string", "description": "ID de la playlist de YouTube"},
        "max_results": {"type": "integer", "description": "Cantidad de videos (1-25)", "default": 10},
    },
    "required": ["playlist_id"],
}
SCHEMA_OPEN_FILE = {
    "type": "object",
    "properties": {"path": {"type": "string", "description": "Ruta completa del archivo a abrir"}},
    "required": ["path"],
}
SCHEMA_INSPECT_FILE = {
    "type": "object",
    "properties": {"path": {"type": "string", "description": "Ruta completa del archivo a inspeccionar"}},
    "required": ["path"],
}
SCHEMA_RUN_SCRIPT = {
    "type": "object",
    "properties": {"path": {"type": "string", "description": "Ruta del script .py dentro de workspace/"}},
    "required": ["path"],
}
SCHEMA_SYSTEM_POWER = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "description": "Acción: lock, sleep, shutdown, restart o cancel", "enum": ["lock", "sleep", "shutdown", "restart", "cancel"]},
    },
    "required": ["action"],
}
SCHEMA_SYSTEM_VOLUME = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "description": "Acción: up (subir), down (bajar), mute (silenciar/alternar), unmute (quitar silencio)", "enum": ["up", "down", "mute", "unmute"]},
        "steps": {"type": "integer", "description": "Pasos de ~2% cada uno (default 5 ≈ 10%). Solo para up/down."},
    },
    "required": ["action"],
}
SCHEMA_WINDOW_ACTION = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "description": "Acción: minimize_all, snap_left, snap_right, maximize, close_active, close_tab", "enum": ["minimize_all", "snap_left", "snap_right", "maximize", "close_active", "close_tab"]},
    },
    "required": ["action"],
}
SCHEMA_WINDOW_TARGET = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "description": "Acción: minimize, maximize, restore, focus, close", "enum": ["minimize", "maximize", "restore", "focus", "close"]},
        "name": {"type": "string", "description": "Nombre (o parte del título) de la ventana"},
    },
    "required": ["action", "name"],
}
SCHEMA_CLOSE_TAB_BY_TITLE = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "description": "Texto del título de la pestaña a cerrar"},
    },
    "required": ["title"],
}
SCHEMA_CLOSE_TABS = {
    "type": "object",
    "properties": {
        "titles": {"type": "array", "items": {"type": "string"}, "description": "Lista de textos de títulos de pestañas a cerrar"},
    },
    "required": ["titles"],
}
SCHEMA_OPEN_TAB = {
    "type": "object",
    "properties": {
        "url": {"type": "string", "description": "URL a abrir en la nueva pestaña (opcional)"},
    },
    "required": [],
}
SCHEMA_APPEND_FILE = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "Ruta del archivo"},
        "content": {"type": "string", "description": "Texto a añadir (usa \\n para saltos de línea)"},
    },
    "required": ["path", "content"],
}
SCHEMA_BROWSER_ACTION = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "description": "Acción: list_pages, switch_tab, navigate, get_text, click, type, press_key, screenshot, skip_ad, video_control", "enum": ["list_pages", "switch_tab", "navigate", "get_text", "click", "type", "press_key", "screenshot", "skip_ad", "video_control"]},
        "url": {"type": "string", "description": "URL para navigate"},
        "selector": {"type": "string", "description": "Selector CSS para click/type"},
        "text": {"type": "string", "description": "Texto para click/type. Para press_key: nombre de tecla (ej. Enter). Para switch_tab: texto del título/URL. Para video_control: play, pause, toggle, next, prev, volume_up, volume_down, mute, unmute, fullscreen, seek_forward, seek_back, restart, status"},
        "key": {"type": "string", "description": "Alias de text para press_key (ej. Enter)"},
        "index": {"type": "integer", "description": "Índice (0-based). Para click con selector: N-ésimo elemento. Para switch_tab: N-ésima pestaña."},
    },
    "required": ["action"],
}
SCHEMA_CLOSE_TABS_EXCEPT = {
    "type": "object",
    "properties": {
        "keep": {"type": "string", "description": "Texto del título de la pestaña a conservar (cierra todas las demás)"},
    },
    "required": ["keep"],
}
SCHEMA_EDIT_DOCUMENT = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "Ruta completa del documento a editar"},
        "action": {"type": "string", "description": "Acción: replace, delete_paragraph o set_cell"},
        "old": {"type": "string", "description": "Texto a buscar/reemplazar o párrafo a borrar"},
        "new": {"type": "string", "description": "Texto de reemplazo (para replace)"},
        "sheet": {"type": "string", "description": "Nombre de la hoja (para set_cell en Excel)"},
        "cell": {"type": "string", "description": "Celda (ej. A1) para set_cell"},
        "value": {"description": "Valor a escribir en la celda"},
        "backup": {"type": "boolean", "description": "Crear copia .bak antes de editar (default true)", "default": True},
    },
    "required": ["path", "action"],
}
SCHEMA_READ_DOCUMENT = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "Ruta completa del documento a leer"},
        "max_chars": {"type": "integer", "description": "Máximo de caracteres a extraer", "default": 8000},
    },
    "required": ["path"],
}
SCHEMA_CLOSE_APP = {
    "type": "object",
    "properties": {"name": {"type": "string", "description": "Nombre o alias de la app a cerrar"}},
    "required": ["name"],
}

# --- Música (AIMP) --- wrappers delgados sobre music.py ---
def music_search(query: str, limit: int = 5, album: str = None):
    # Si se filtra por album y NO se especifico limit explicitamente (usa default 5),
    # usar limite alto (50) para obtener el album completo. limit=0 o negativo = sin limite.
    effective_limit = limit
    if album and limit == 5:  # solo si es el default
        effective_limit = 50
    elif album and limit <= 0:
        effective_limit = 0  # sin limite
    res = music.search(query, effective_limit, album)
    if not res:
        return _contract(False, data={"results": []}, error=f"No encontré '{query}'.")
    # Compactar: solo título, ruta, formato y álbum si está disponible
    compact = [{
        "title": it.get("title"),
        "path": it.get("path"),
        "format": it.get("ext", ""),
        "album": it.get("album"),
    } for it in res]
    return _contract(True, data={"results": compact}, error=None)


def music_play(query_or_path: str, restart: bool = False):
    return music.play(query_or_path, restart=music._as_bool(restart))


def music_queue(queries: list):
    return music.enqueue_tracks(queries)


def music_queue_list():
    return music.get_queue()


def music_queue_clear():
    return music.clear_queue()


def music_now_playing():
    return music.get_now_playing()


def music_queue_remove(query_or_index=None, index: int = None, query: str = None):
    """Quita una pista puntual de la cola (nombre/posicion/ultima)."""
    target = query_or_index
    if target is None:
        target = index if index is not None else query
    return music.queue_remove(target)


def music_control(action: str):
    return music.control(action)


def music_rebuild_index():
    return music.rebuild_index()


def music_recommend(mood: str = None):
    return music.recommend(mood)


def music_like(song: str = None):
    return music.like(song)


def music_dislike(song: str = None):
    return music.dislike(song)


def music_favorites():
    return music.favorites()


def music_stats(period: str = "today", limit: int = 10):
    return music.music_stats(period, limit)


def music_top(period: str = "week", limit: int = 10):
    return music.music_top(period, limit)


def music_play_favorite(limit: int = 5):
    return music.music_play_favorite(limit)


def music_current():
    return music.current_song()


def music_skip():
    """Salta la canción ACTUAL y reproduce la SIGUIENTE encolada (orden FIFO).

    NO reproduce la "primera de la cola" si ya hay una canción sonando; solo avanza
    a la siguiente pista encolada. Para forzar una pista concreta de la cola,
    usa music_queue_play(index).
    """
    return music.skip()


def music_queue_play(index: int = 1):
    """Reproduce la pista en la posicion `index` (1-based) de la cola PLAY_QUEUE.

    - index=1: reproduce la primera pista encolada (la siguiente que sonaria).
    - index=N: reproduce la N-esima pista encolada.
    - Las pistas ANTERIORES a index se DESCARTAN de la cola.
    - Verifica contra AIMP (timeout 3s); si no confirma, la cola queda INTACTA.
    """
    return music.queue_play(index)


def music_reset_prefs():
    return music.reset_prefs()


def music_seek(seconds: int):
    return music.seek(seconds)


def music_volume(delta: int):
    return music.volume(delta)


def music_track_info():
    return music.track_info()


def playlist_create(name: str, songs: list = None):
    return music.playlist_create(name, songs)


def playlist_add(playlist: str, song: str):
    return music.playlist_add(playlist, song)


def playlist_list():
    return music.playlist_list()


def playlist_play(name: str):
    return music.playlist_play(name)


def playlist_delete(name: str):
    return music.playlist_delete(name)


# ---- Agenda / Calendar tools ----
def agenda_add(text: str, due: str = None):
    return agenda.agenda_add(text, due)


def agenda_list(include_completed: bool = False, due_before: str = None):
    return agenda.agenda_list(include_completed, due_before)


def agenda_complete(item_id: int):
    return agenda.agenda_complete(item_id)


def agenda_delete(item_id: int):
    return agenda.agenda_delete(item_id)


def confirm_action(token: str):
    """Ejecuta la acción sensible pendiente descrita por el token.
    
    Esta tool es llamada por el modelo después de que el usuario confirme oralmente
    (ej. "sí", "adelante", "confirmo"). El token fue devuelto por una tool sensible
    que quedó pendiente de confirmación.
    """
    # El token se resuelve en LiveToolBridge._resolve_token
    # Aquí solo mantenemos la interfaz para el registro
    return {"ok": False, "data": None, "error": "confirm_action debe ejecutarse vía LiveToolBridge, no directamente"}


TOOL_REGISTRY = {
    "open_app": {"fn": open_app, "sensitive": False, "schema": SCHEMA_OPEN_APP},
    "list_apps": {"fn": list_apps, "sensitive": False, "schema": SCHEMA_LIST_APPS},
    "create_file": {"fn": create_file, "sensitive": True, "schema": SCHEMA_CREATE_FILE},
    "append_file": {"fn": append_file, "sensitive": True, "schema": SCHEMA_APPEND_FILE},
    "read_file": {"fn": read_file, "sensitive": False, "schema": SCHEMA_READ_FILE},
    "delete_file": {"fn": delete_file, "sensitive": True, "schema": SCHEMA_DELETE_FILE},
    "list_files": {"fn": list_files, "sensitive": False, "schema": SCHEMA_LIST_FILES},
    "add_note": {"fn": add_note, "sensitive": False, "schema": SCHEMA_ADD_NOTE},
    "list_notes": {"fn": list_notes, "sensitive": False, "schema": SCHEMA_LIST_NOTES},
    "search_notes": {"fn": search_notes, "sensitive": False, "schema": SCHEMA_SEARCH_NOTES},
    "delete_note": {"fn": delete_note, "sensitive": True, "schema": SCHEMA_DELETE_NOTE},
    "get_time": {"fn": get_time, "sensitive": False, "schema": SCHEMA_GET_TIME},
    "get_date": {"fn": get_date, "sensitive": False, "schema": SCHEMA_GET_DATE},
    "set_user_name": {"fn": set_user_name, "sensitive": False, "schema": SCHEMA_SET_USER_NAME},
    "search_files": {"fn": search_files, "sensitive": False, "schema": SCHEMA_SEARCH_FILES},
    "youtube_search": {"fn": youtube_search, "sensitive": False, "schema": SCHEMA_YOUTUBE_SEARCH},
    "youtube_auth": {"fn": youtube_auth, "sensitive": False, "schema": SCHEMA_YOUTUBE_AUTH},
    "youtube_my_playlists": {"fn": youtube_my_playlists, "sensitive": False, "schema": SCHEMA_YOUTUBE_MY_PLAYLISTS},
    "youtube_playlist_items": {"fn": youtube_playlist_items, "sensitive": False, "schema": SCHEMA_YOUTUBE_PLAYLIST_ITEMS},
    "open_file": {"fn": open_file, "sensitive": False, "schema": SCHEMA_OPEN_FILE},
    "close_app": {"fn": close_app, "sensitive": True, "schema": SCHEMA_CLOSE_APP},
    "inspect_file": {"fn": inspect_file, "sensitive": False, "schema": SCHEMA_INSPECT_FILE},
    "run_script": {"fn": run_script, "sensitive": True, "schema": SCHEMA_RUN_SCRIPT},
    "read_document": {"fn": read_document, "sensitive": False, "schema": SCHEMA_READ_DOCUMENT},
    "edit_document": {"fn": edit_document, "sensitive": True, "schema": SCHEMA_EDIT_DOCUMENT},
    "system_power": {"fn": system_power, "sensitive": True, "schema": SCHEMA_SYSTEM_POWER},
    "system_volume": {"fn": system_volume, "sensitive": False, "schema": SCHEMA_SYSTEM_VOLUME},
    "window_action": {"fn": window_action, "sensitive": True, "schema": SCHEMA_WINDOW_ACTION},
    "window_target": {"fn": window_target, "sensitive": True, "schema": SCHEMA_WINDOW_TARGET},
    "close_tab_by_title": {"fn": close_tab_by_title, "sensitive": True, "schema": SCHEMA_CLOSE_TAB_BY_TITLE},
    "close_tabs_except": {"fn": close_tabs_except, "sensitive": True, "schema": SCHEMA_CLOSE_TABS_EXCEPT},
    "close_tabs": {"fn": close_tabs, "sensitive": True, "schema": SCHEMA_CLOSE_TABS},
    "open_tab": {"fn": open_tab, "sensitive": False, "schema": SCHEMA_OPEN_TAB},
    "browser_action": {"fn": browser_action, "sensitive": True, "schema": SCHEMA_BROWSER_ACTION},
    "music_search": {"fn": music_search, "sensitive": False, "schema": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "description": "Maximo de resultados (default 5; si se usa album, default 50 para obtener el album completo; 0 = sin limite)"}, "album": {"type": "string", "description": "Filtro opcional por nombre de album (coincidencia parcial tolerante, funciona aunque los tracks no tengan tag de album)"}}, "required": ["query"]}},
    "music_play": {"fn": music_play, "sensitive": False, "schema": {"type": "object", "properties": {"query_or_path": {"type": "string"}, "restart": {"type": "boolean", "default": False, "description": "Si es True, fuerza el reinicio de la pista aunque ya esté sonando/cargada"}}, "required": ["query_or_path"]}},
    "music_queue": {"fn": music_queue, "sensitive": False, "schema": {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}, "description": "Titulos en el orden en que deben sonar despues de la cancion actual"}}, "required": ["queries"]}},
    "music_queue_list": {"fn": music_queue_list, "sensitive": False, "schema": {"type": "object", "properties": {}}},
    "music_queue_clear": {"fn": music_queue_clear, "sensitive": False, "schema": {"type": "object", "properties": {}}},
    "music_now_playing": {"fn": music_now_playing, "sensitive": False, "schema": {"type": "object", "properties": {}}},
    "music_queue_remove": {"fn": music_queue_remove, "sensitive": False, "schema": {"type": "object", "properties": {"query_or_index": {"type": "string", "description": "Titulo o parte del titulo, posicion 1-based como texto, o 'ultima' para la ultima anadida"}, "index": {"type": "integer", "description": "Posicion 1-based en la cola (1 = la siguiente)"}, "query": {"type": "string", "description": "Titulo o palabras de la cancion a quitar"}}}},
    "music_queue_play": {"fn": music_queue_play, "sensitive": False, "schema": {"type": "object", "properties": {"index": {"type": "integer", "minimum": 1, "default": 1, "description": "Posicion 1-based en la cola (1 = primera encolada). Con index>1 se DESCARTAN las pistas anteriores y se devuelven en 'discarded'."}}, "required": []}},
    "music_control": {"fn": music_control, "sensitive": False, "schema": {"type": "object", "properties": {"action": {"type": "string", "enum": ["play", "pause", "toggle", "resume", "next", "previous", "prev", "anterior", "siguiente", "stop", "detener", "repeat", "repetir", "loop"], "description": "Accion de control: play/pause/toggle/resume (reanuda), next/siguiente (consume la cola si hay pistas encoladas; si no, siguiente de AIMP), previous/prev/anterior (historial de cola), stop/detener (detiene y suspende el avance automatico de la cola), repeat/repetir/loop (alternar bucle)."}}, "required": ["action"]}},
    "music_rebuild_index": {"fn": music_rebuild_index, "sensitive": False, "schema": {"type": "object", "properties": {}}},
    "music_recommend": {"fn": music_recommend, "sensitive": False, "schema": {"type": "object", "properties": {"mood": {"type": "string"}}}},
    "music_like": {"fn": music_like, "sensitive": False, "schema": {"type": "object", "properties": {"song": {"type": "string"}}}},
    "music_dislike": {"fn": music_dislike, "sensitive": False, "schema": {"type": "object", "properties": {"song": {"type": "string"}}}},
    "music_favorites": {"fn": music_favorites, "sensitive": False, "schema": {"type": "object", "properties": {}}},
    "music_stats": {"fn": music_stats, "sensitive": False, "schema": {"type": "object", "properties": {"period": {"type": "string", "enum": ["day", "today", "week", "month", "all"], "default": "today", "description": "Ventana movil: day/today (24h), week (7 dias), month (30 dias), all (todo)"}, "limit": {"type": "integer", "default": 10, "description": "Cuantas canciones/artistas/albumes devolver en cada top"}}}},
    "music_top": {"fn": music_top, "sensitive": False, "schema": {"type": "object", "properties": {"period": {"type": "string", "enum": ["day", "today", "week", "month", "all"], "default": "week"}, "limit": {"type": "integer", "default": 10}}, "required": []}},
    "music_play_favorite": {"fn": music_play_favorite, "sensitive": False, "schema": {"type": "object", "properties": {"limit": {"type": "integer", "default": 5}}}},
    "music_current": {"fn": music_current, "sensitive": False, "schema": {"type": "object", "properties": {}}},
    "music_skip": {
        "fn": music_skip,
        "sensitive": False,
        "schema": {
            "type": "object",
            "properties": {},
            "description": "Salta la cancion ACTUAL y reproduce la SIGUIENTE encolada (FIFO). NO reproduce la 'primera de la cola' si hay cancion sonando; solo avanza a la siguiente. Para forzar una pista concreta usa music_queue_play(index)."
        }
    },
    "music_reset_prefs": {"fn": music_reset_prefs, "sensitive": False, "schema": {"type": "object", "properties": {}}},
    "music_seek": {"fn": music_seek, "sensitive": False, "schema": {"type": "object", "properties": {"seconds": {"type": "integer"}}, "required": ["seconds"]}},
    "music_volume": {"fn": music_volume, "sensitive": False, "schema": {"type": "object", "properties": {"delta": {"type": "integer"}}, "required": ["delta"]}},
    "music_track_info": {"fn": music_track_info, "sensitive": False, "schema": {"type": "object", "properties": {}}},
    "playlist_create": {"fn": playlist_create, "sensitive": False, "schema": {"type": "object", "properties": {"name": {"type": "string"}, "songs": {"type": "array", "items": {"type": "string"}}}, "required": ["name"]}},
    "playlist_add": {"fn": playlist_add, "sensitive": False, "schema": {"type": "object", "properties": {"playlist": {"type": "string"}, "song": {"type": "string"}}, "required": ["playlist", "song"]}},
    "playlist_list": {"fn": playlist_list, "sensitive": False, "schema": {"type": "object", "properties": {}}},
    "playlist_play": {"fn": playlist_play, "sensitive": False, "schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    "playlist_delete": {"fn": playlist_delete, "sensitive": False, "schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    "agenda_add": {"fn": agenda_add, "sensitive": False, "schema": {"type": "object", "properties": {"text": {"type": "string"}, "due": {"type": "string"}}, "required": ["text"]}},
    "agenda_list": {"fn": agenda_list, "sensitive": False, "schema": {"type": "object", "properties": {"include_completed": {"type": "boolean", "default": False}, "due_before": {"type": "string"}}}},
    "agenda_complete": {"fn": agenda_complete, "sensitive": False, "schema": {"type": "object", "properties": {"item_id": {"type": "integer"}}, "required": ["item_id"]}},
    "agenda_delete": {"fn": agenda_delete, "sensitive": False, "schema": {"type": "object", "properties": {"item_id": {"type": "integer"}}, "required": ["item_id"]}},
    "confirm_action": {"fn": confirm_action, "sensitive": False, "schema": {"type": "object", "properties": {"token": {"type": "string"}}, "required": ["token"]}},
}