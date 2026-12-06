"""Orquestador del agente con tool calling real."""
import json
import logging
import os
import re
import threading

import config
import llm
import memory
import tools
from tools import TOOL_REGISTRY, _find_app

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 5


def _build_confirm_prompt(name: str, args: dict) -> str:
    if name == "delete_file":
        return f"¿Borro '{args.get('path', '')}' del workspace? [s/n] "
    if name == "delete_note":
        return f"¿Borro la nota {args.get('note_id', '')}? [s/n] "
    if name == "create_file":
        return f"¿Sobrescribir '{args.get('path', '')}'? [s/n] "
    return f"¿Ejecuto {name} con {args}? [s/n] "


def _file_exists(path: str) -> bool:
    try:
        from pathlib import Path

        target = (config.WORKSPACE_DIR / str(path)).resolve()
        return target.exists()
    except Exception:
        return False


# Acciones de navegador ya habilitadas por BROWSER_AUTOMATION: no requieren
# confirmacion adicional (misma politica que la cascada).
BROWSER_AUTO_ACTIONS = {
    "video_control",
    "skip_ad",
    "get_text",
    "list_pages",
    "screenshot",
    "switch_tab",
    "navigate",
    "type",
    "press_key",
    "click",
}

# Acciones de energia que se ejecutan SIN confirmacion (el usuario las pide
# explicitamente con verbo directo: "bloquea", "suspende").
# shutdown/restart siguen requiriendo confirmacion por ser destructivas.
SYSTEM_POWER_AUTO_ACTIONS = {"lock", "sleep"}


def is_sensitive_call(name: str, args: dict) -> bool:
    """True si la llamada necesita confirmacion explicita del usuario."""
    tool = TOOL_REGISTRY.get(name)
    if not tool or not tool.get("sensitive", False):
        return False
    if name == "browser_action":
        action = str((args or {}).get("action", "")).strip().lower()
        if action in BROWSER_AUTO_ACTIONS:
            return False
    if name == "system_power":
        action = str((args or {}).get("action", "")).strip().lower()
        if action in SYSTEM_POWER_AUTO_ACTIONS:
            return False
    return True


def execute_tool(name: str, args: dict, confirm_fn=None) -> dict:
    """Ejecuta una tool del registro con `args` ya parseado. Nunca lanza.

    Punto de despacho unico para la cascada (`_ejecutar_tool`) y para
    Gemini Live (`live_tools`), sin duplicar la politica de confirmacion.
    """
    name = str(name or "")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return {
            "ok": False,
            "data": None,
            "error": "Argumentos inválidos (se esperaba un objeto JSON)",
        }

    tool = TOOL_REGISTRY.get(name)
    if tool is None:
        return {
            "ok": False,
            "data": None,
            "error": f"Tool desconocida: '{name}'. Tools válidas: {', '.join(sorted(TOOL_REGISTRY))}",
        }

    sensitive = bool(tool.get("sensitive", False))
    # Automatización de navegador: el usuario ya habilitó BROWSER_AUTOMATION; evitar confirmaciones molestas.
    if name == "browser_action" and str(args.get("action", "")).strip().lower() in {
        "video_control", "skip_ad", "get_text", "list_pages", "screenshot", "switch_tab",
        "navigate", "type", "press_key", "click",
    }:
        sensitive = False
    # Acciones de energía auto-ejecutables: lock, sleep (suspend)
    if name == "system_power" and str(args.get("action", "")).strip().lower() in SYSTEM_POWER_AUTO_ACTIONS:
        sensitive = False
    approved = True
    if sensitive:
        if not callable(confirm_fn):
            return {"ok": False, "data": None, "error": "Confirmación requerida y no disponible; acción denegada."}
        if name == "create_file":
            path = str(args.get("path", ""))
            if not _file_exists(path) and tools.is_inside_workspace(path):
                approved = True
            else:
                approved = confirm_fn(_build_confirm_prompt(name, args))
        else:
            approved = confirm_fn(_build_confirm_prompt(name, args))
        if not approved:
            return {"ok": False, "data": None, "error": "Acción cancelada por el usuario."}

    try:
        result = tool["fn"](**args)
        try:
            log_args = json.dumps(args, ensure_ascii=False, default=str)
        except Exception:
            log_args = repr(args)
        logger.info("Tool %s args=%s -> ok=%s error=%s", name, log_args, result.get("ok"), result.get("error"))
        return result
    except Exception as e:
        logger.exception("Error ejecutando tool %s", name)
        logger.info("Tool %s args=%s -> ok=False error=%s", name, args, e)
        return {"ok": False, "data": None, "error": f"Error ejecutando {name}: {e}"}


def _ejecutar_tool(tc: dict, confirm_fn) -> dict:
    """Wrapper de compatibilidad: recibe el `tool_call` estilo OpenAI."""
    name = tc.get("name")
    raw_args = tc.get("arguments") or "{}"
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
    except Exception:
        return {"ok": False, "data": None, "error": "Argumentos inválidos (JSON malformado)"}
    return execute_tool(name, args, confirm_fn)


def _confirm_console(prompt: str) -> bool:
    try:
        answer = input(prompt).strip().lower()
    except Exception:
        return False
    return answer in {"s", "si", "sí", "y", "yes"}


DEFAULT_CONFIRM_FN = _confirm_console

_FAST_OPEN_PREFIX = (
    r"(?:"
    r"(?:quiero|espero|necesito)\s+que\s+"
    r"|puedes\s+"
    r"|podr[ií]as\s+"
    r"|por\s+favor\s*[,:]?\s*"
    r"|oye\s*[,:]?\s*"
    r"|mochi\s*[,:]?\s*"
    r"|ahora\s+"
    r")*"
)

_FAST_OPEN_RE = re.compile(
    r"^\s*[¿¡]?\s*" + _FAST_OPEN_PREFIX +
    r"(?:abre|abra|abras|abrir|lanza|ejecuta)\s+"
    r"(?:el|la|los|las|un|una)?\s*"
    r"(?:aplicaci[oó]n|app\s+de)?\s*"
    r"(.+?)\s*[\.\?!]*\s*$",
    re.IGNORECASE,
)

def _fast_power(texto: str):
    enabled = (os.environ.get("SYSTEM_POWER") or config.get_env("SYSTEM_POWER") or "0").lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return None
    if not config.get_pref("fast_paths", True):
        return None
    t = (texto or "").lower()
    # Seguridad: "reinicia el video" o "apaga el video" no deben afectar al PC
    if "video" in t or "youtube" in t:
        return None
    if "cancel" in t and ("apag" in t or "reinic" in t):
        return ("cancel", "Cancelando apagado/reinicio.")
    if "bloque" in t:
        return ("lock", "Bloqueando la sesión.")
    if any(w in t for w in ("duerm", "dorm", "suspend", "sleep")):
        return ("sleep", "Suspendiendo el equipo.")
    if any(w in t for w in ("apag", "shutdown")):
        return ("shutdown", "Apagando en 30 s.")
    if any(w in t for w in ("reinic", "restart")):
        return ("restart", "Reiniciando en 30 s.")
    return None


def _run_fast_power(action: str, msg: str, confirm_fn):
    """Ejecuta energia por el dispatcher: una sola confirmacion y sin voz propia."""
    tc = {"name": "system_power", "arguments": json.dumps({"action": action})}
    res = _ejecutar_tool(tc, confirm_fn)
    if isinstance(res, dict) and res.get("ok"):
        return msg
    err = (res.get("error") if isinstance(res, dict) else str(res)) or "No se pudo ejecutar."
    if err.startswith(("Acción cancelada", "Confirmación requerida")):
        return "Acción cancelada."
    return err


def _fast_system_volume(texto: str):
    """Control de volumen del sistema Windows sin LLM."""
    if not config.get_pref("fast_paths", True):
        return None
    t = (texto or "").strip().lower()
    # Evitar confundir con volumen del video
    if "video" in t or "vídeo" in t or "youtube" in t or "reproductor" in t:
        return None
    has_volume = "volumen" in t
    # "baja todo", "dije que bajes todo": sin la palabra "volumen".
    short_volume = re.match(
        r"^\s*[¿¡]?\s*(?:oye[,\s]+)?(?:mochi[,\s]+)?(?:dije\s+(?:que\s+)?)?"
        r"(?:b[aá]ja(?:le|lo|r)?|bajes)\s+(?:todo(?:\s+el\s+volumen)?)\s*[.!?]*\s*$",
        t,
    )
    if not has_volume and not short_volume and not any(
        w in t for w in ("silencia el pc", "silencia la pc", "silencia el equipo", "mutea el pc")
    ):
        return None
    # El orden importa: "baja más el volumen" debe bajar, no subir.
    if any(w in t for w in ("activa el sonido", "unmute", "quita el silencio")):
        action = "unmute"
    elif any(w in t for w in ("silencia", "mutea", "mute", "sin sonido", "quita el sonido")):
        action = "mute"
    elif any(w in t for w in ("baja", "bajar", "bajes", "bájale", "bajale", "bájalo", "bajalo", "reduce", "reducir", "menos", "bajo")):
        action = "down"
    elif any(w in t for w in ("sube", "subir", "súbele", "subele", "aumenta", "aumentar", "más", "mas", "alto")):
        action = "up"
    else:
        return None
    # Extraer cantidad: dígitos o palabras comunes en español
    steps = 5
    matched_number = False
    word_nums = {
        "cinco": 5, "diez": 10, "quince": 15, "veinte": 20, "treinta": 30,
        "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70,
        "ochenta": 80, "noventa": 90, "cien": 100,
    }
    is_percent = "%" in t or "por ciento" in t or "porciento" in t
    m = re.search(r"(\d+)", t)
    if m:
        matched_number = True
        try:
            n = int(m.group(1))
            steps = max(1, min(50, round(n / 2) if is_percent else n))
        except Exception:
            pass
    else:
        for w, n in word_nums.items():
            if w in t:
                matched_number = True
                steps = max(1, min(50, round(n / 2) if is_percent else n))
                break
    # "todo" / "al mínimo" / "cero" sin número explícito: bajar/subicar al 100%.
    if not matched_number and any(
        w in t for w in ("todo", "completo", "completa", "cero", "nada", "al mínimo", "al minimo")
    ):
        steps = 50
    try:
        res = TOOL_REGISTRY["system_volume"]["fn"](action=action, steps=steps)
    except Exception:
        return None
    if not (isinstance(res, dict) and res.get("ok")):
        return None
    data = res.get("data") or ""
    return data if isinstance(data, str) else "Volumen ajustado."


# Última lista devuelta por youtube_search en esta sesión (para "pon el primero").
_LAST_YT_RESULTS = []


def _fold(text: str) -> str:
    import unicodedata

    return "".join(
        c for c in unicodedata.normalize("NFD", (text or "").lower())
        if unicodedata.category(c) != "Mn"
    )


# --- Subconjunto de tools por intención (X) ---
_TOOL_SUBSET_ENABLED = (os.environ.get("TOOL_SUBSET") or config.get_env("TOOL_SUBSET") or "1").lower() in {"1", "true", "yes", "on"}

_CORE_TOOLS = {
    "open_app", "list_apps", "close_app", "get_time", "get_date", "add_note", "list_notes",
    "search_notes", "set_user_name", "system_volume",
}

_WA_TOOLS = {"browser_action"}
for _t in ("whatsapp_prefill", "whatsapp_send_file"):
    if _t in TOOL_REGISTRY:
        _WA_TOOLS.add(_t)

_TOOL_GROUPS = {
    "youtube": (
        {"youtube", "video", "musica", "cancion", "playlist", "canal", "yutub"},
        {"youtube_search", "youtube_auth", "youtube_my_playlists", "youtube_playlist_items", "browser_action"},
    ),
    "browser": (
        {"navegador", "pestana", "tab", "click", "escribe", "captura", "pantalla", "navega"},
        {"browser_action", "window_target", "open_tab", "close_tab_by_title", "close_tabs", "close_tabs_except", "window_action"},
    ),
    "files": (
        {"archivo", "carpeta", "documento", "leer", "crear", "borrar", "abrirarchivo", "nota", "script", "workspace"},
        {"search_files", "read_file", "create_file", "append_file", "delete_file", "open_file", "inspect_file", "read_document", "edit_document", "run_script", "list_files", "delete_note"},
    ),
    "power": (
        {"apaga", "reinicia", "suspender", "hibernar", "bloquea", "energia"},
        {"system_power", "window_action"},
    ),
    "whatsapp": (
        {"whatsapp", "mensaje", "mensajes", "enviar"},
        set(_WA_TOOLS),
    ),
    "music": (
        {"musica", "cancion", "canción", "playlist", "tema", "reproductor", "aimp"},
        {"music_search", "music_play", "music_control", "music_rebuild_index", "music_recommend",
         "music_like", "music_dislike", "music_favorites", "music_current", "music_skip", "music_reset_prefs", "music_seek",
         "music_volume", "music_track_info",
         "playlist_create", "playlist_add", "playlist_list", "playlist_play", "playlist_delete"},
    ),
}

_TOOL_GROUP_STATE = {"groups": set(), "turns": 0}


def _select_tools(texto: str):
    """Devuelve (registro, disparados, activos). Respeta TOOL_SUBSET y memoria de 3 turnos."""
    if not _TOOL_SUBSET_ENABLED:
        return dict(TOOL_REGISTRY), set(), set()
    norm = _fold(texto)
    triggered = set()
    for group, (keywords, _tools) in _TOOL_GROUPS.items():
        if any(kw in norm for kw in keywords):
            triggered.add(group)
    state = _TOOL_GROUP_STATE
    active = set(state["groups"]) if state.get("turns", 0) > 0 else set()
    if triggered:
        active |= triggered
        state["groups"] = set(active)
        state["turns"] = 3
    else:
        if state.get("turns", 0) > 0:
            state["turns"] -= 1
            if state["turns"] == 0:
                state["groups"] = set()
                active = set()
    chosen = set(_CORE_TOOLS)
    for g in active:
        chosen |= _TOOL_GROUPS[g][1]
    subset = {name: TOOL_REGISTRY[name] for name in chosen if name in TOOL_REGISTRY}
    if not subset:
        subset = dict(TOOL_REGISTRY)
    return subset, triggered, active


def _remember_youtube_results(result):
    """Guarda los resultados de youtube_search para resolver 'el primero' al instante."""
    global _LAST_YT_RESULTS
    try:
        data = result.get("data") if isinstance(result, dict) else None
        results = data.get("results") if isinstance(data, dict) else None
        if isinstance(results, list):
            new_results = [
                r for r in results
                if isinstance(r, dict) and isinstance(r.get("url"), str) and r["url"]
            ]
            # Rebind atomico: los lectores trabajan sobre un snapshot local.
            _LAST_YT_RESULTS = new_results
    except Exception:
        pass


_YT_PICK_RE = re.compile(
    r"^\s*[¿¡]?\s*"
    r"(?:oye\s*[,:]?\s*)?(?:mochi\s*[,:]?\s*)?(?:por\s+favor\s*[,:]?\s*)?"
    r"(?:(?:quiero|quisiera)\s+(?:ver|escuchar|o[ií]r)\s+)?"
    r"(?:pon(?:me)?|[aá]bre(?:me)?|reproduce|dale(?:\s+play\s+(?:a|al))?)\s+"
    r"(?:el|la|los|las|al)?\s*(?:v[ií]deo\s+)?(?:n[uú]mero\s+)?"
    r"(?P<sel>primero|primera|primer|uno|1(?:ro|er)?|"
    r"segundo|segunda|dos|2(?:do|da)?|"
    r"tercero|tercera|tercer|tres|3(?:ro|er)?|"
    r"cuarto|cuarta|cuatro|4(?:to|ta)?|"
    r"quinto|quinta|cinco|5(?:to|ta)?|"
    r"[uú]ltimo|[uú]ltima|"
    r"de\s+m[aá]s\s+vistas|"
    r"mas\s+visto(?:s)?|mas\s+popular(?:es)?)"
    r"(?:\s+v[ií]deo)?\s*[.!?]*\s*$",
    re.IGNORECASE,
)

# texto normalizado -> (índice en la lista o "views", etiqueta hablada)
_YT_PICKS = {
    "primero": (0, "primero"), "primera": (0, "primero"), "primer": (0, "primero"),
    "uno": (0, "primero"), "1": (0, "primero"), "1ro": (0, "primero"), "1er": (0, "primero"),
    "segundo": (1, "segundo"), "segunda": (1, "segundo"), "dos": (1, "segundo"),
    "2": (1, "segundo"), "2do": (1, "segundo"), "2da": (1, "segundo"),
    "tercero": (2, "tercero"), "tercera": (2, "tercero"), "tercer": (2, "tercero"),
    "tres": (2, "tercero"), "3": (2, "tercero"), "3ro": (2, "tercero"), "3er": (2, "tercero"),
    "cuarto": (3, "cuarto"), "cuarta": (3, "cuarto"), "cuatro": (3, "cuarto"),
    "4": (3, "cuarto"), "4to": (3, "cuarto"), "4ta": (3, "cuarto"),
    "quinto": (4, "quinto"), "quinta": (4, "quinto"), "cinco": (4, "quinto"),
    "5": (4, "quinto"), "5to": (4, "quinto"), "5ta": (4, "quinto"),
    "ultimo": (-1, "último"), "ultima": (-1, "último"),
    "de mas vistas": ("views", "de más vistas"),
    "mas visto": ("views", "de más vistas"), "mas vistos": ("views", "de más vistas"),
    "mas popular": ("views", "de más vistas"), "mas populares": ("views", "de más vistas"),
}


def _views_as_int(value) -> int:
    try:
        return int(float(str(value).replace(",", "")))
    except Exception:
        return 0


def _open_youtube_url(url: str) -> bool:
    """Abre el vídeo en el navegador CDP si está activo; si no, en el por defecto."""
    enabled = (os.environ.get("BROWSER_AUTOMATION") or config.get_env("BROWSER_AUTOMATION") or "0").lower() in {"1", "true", "yes", "on"}
    if enabled:
        if not _cdp_available():
            logger.info("CDP no disponible; usando navegador por defecto")
        else:
            try:
                res = TOOL_REGISTRY["browser_action"]["fn"](action="navigate", url=url)
                if isinstance(res, dict) and res.get("ok"):
                    return True
            except Exception:
                logger.exception("Error abriendo vídeo por CDP")
            logger.info("CDP no disponible; usando navegador por defecto")
    try:
        import webbrowser

        webbrowser.open(url)
        return True
    except Exception:
        logger.exception("Error abriendo URL de YouTube")
        return False


def _fast_youtube_pick(texto: str):
    """'Pon el primero/segundo...' usa la última lista sin volver a buscar."""
    if not config.get_pref("fast_paths", True):
        return None
    m = _YT_PICK_RE.match((texto or "").strip())
    if not m:
        return None
    # Snapshot local: el escritor hace rebind atomico y no muta la lista en sitio.
    results = _LAST_YT_RESULTS
    if not results:
        enabled = (os.environ.get("BROWSER_AUTOMATION") or config.get_env("BROWSER_AUTOMATION") or "0").lower() in {"1", "true", "yes", "on"}
        if not enabled or not _cdp_available():
            return "No tengo resultados a la vista. Primero pídeme una búsqueda."
        try:
            res = TOOL_REGISTRY["browser_action"]["fn"](action="click", selector="ytd-video-renderer a#video-title", index=0)
            if isinstance(res, dict) and res.get("ok"):
                return "Abriendo el primero."
        except Exception:
            pass
        return "No tengo resultados a la vista. Primero pídeme una búsqueda."
    pick = _YT_PICKS.get(_fold(m.group("sel")))
    if pick is None:
        return None
    which, label = pick
    if which == "views":
        best = max(results, key=lambda r: _views_as_int(r.get("views")))
    elif which == -1:
        best = results[-1]
    else:
        if which >= len(results):
            return None
        best = results[which]
    url = best.get("url")
    if not url or not _open_youtube_url(url):
        return None
    return "Abriendo el %s." % label


def _fast_video(texto: str):
    """Control de reproducción de video (YouTube) sin pasar por el LLM."""
    if not config.get_pref("fast_paths", True):
        return None
    enabled = (os.environ.get("BROWSER_AUTOMATION") or config.get_env("BROWSER_AUTOMATION") or "0").lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return None
    t = (texto or "").strip().lower()
    if not any(w in t for w in ("video", "vídeo", "youtube", "reproductor")):
        return None
    cmd = None
    msg = None
    if any(w in t for w in ("reanuda", "reanudar", "continúa", "continua", "dale play", "resume")):
        cmd, msg = "play", "Reproduciendo."
    elif any(w in t for w in ("siguiente video", "próximo video", "proximo video", "video siguiente", "pasa al siguiente")):
        cmd, msg = "next", "Siguiente video."
    # "Omite/salta el video" = pasar al siguiente; "omitir el anuncio" sigue siendo skip_ad.
    elif re.search(r"\b(?:omit|salt)", t) and not any(
        w in t for w in ("anuncio", "publicidad", "propaganda")
    ):
        cmd, msg = "next", "Siguiente video."
    elif any(w in t for w in ("video anterior", "anterior video", "vuelve al anterior")):
        cmd, msg = "prev", "Video anterior."
    elif ("volumen" in t and any(w in t for w in ("sube", "subir", "aumenta", "aumentar", "más", "mas", "alto"))):
        cmd, msg = "volume_up", "Subiendo el volumen."
    elif ("volumen" in t and any(w in t for w in ("todo", "completo", "cero", "al mínimo", "al minimo")) and any(w in t for w in ("baja", "bajar", "bájale", "bajale", "bájalo", "bajalo", "quita", "quitar", "silencia", "mutea"))):
        cmd, msg = "mute", "Video silenciado."
    elif ("volumen" in t and any(w in t for w in ("baja", "bajar", "reduce", "reducir", "menos", "bajo"))):
        cmd, msg = "volume_down", "Bajando el volumen."
    elif any(w in t for w in ("silencia", "silenciar", "mutea", "quita el sonido", "sin sonido")):
        cmd, msg = "mute", "Silenciado."
    elif any(w in t for w in ("activar sonido", "quita el silencio", "unmute", "con sonido")):
        cmd, msg = "unmute", "Sonido activado."
    elif any(w in t for w in ("pantalla completa", "fullscreen")):
        cmd, msg = "fullscreen", "Pantalla completa."
    elif any(w in t for w in ("adelanta", "adelantar")):
        cmd, msg = "seek_forward", "Adelantando 10 segundos."
    elif any(w in t for w in ("retrocede", "retroceder", "atrasa")):
        cmd, msg = "seek_back", "Retrocediendo 10 segundos."
    elif any(w in t for w in ("reinicia el video", "desde el principio")):
        cmd, msg = "restart", "Reiniciando el video."
    elif any(w in t for w in ("estado del video", "cómo va el video", "como va el video")):
        cmd, msg = "status", ""
    elif any(w in t for w in ("pausa", "pausar", "detén", "deten", "detener")):
        cmd, msg = "pause", "Video pausado."
    if not cmd:
        return None
    try:
        res = TOOL_REGISTRY["browser_action"]["fn"](action="video_control", text=cmd)
    except Exception:
        return None
    if not (isinstance(res, dict) and res.get("ok")):
        return None
    if cmd == "status":
        d = res.get("data") or {}
        estado = "pausado" if d.get("paused") else "en reproducción"
        try:
            vol = int(round(float(d.get("volume", 0)) * 100))
        except Exception:
            vol = 0
        return f"El video está {estado}, volumen {vol}%."
    return msg


def _cdp_available() -> bool:
    # Delegar en tools._ensure_cdp (que puede auto-lanzar Edge).
    return bool(tools._ensure_cdp())


def _fast_media_keys(texto: str):
    """Teclas multimedia globales sin LLM (frases cortas)."""
    if not config.get_pref("fast_paths", True):
        return None
    if os.name != "nt":
        return None
    t = (texto or "").strip().lower()
    if not t or len(t) > 30:
        return None
    vk = None
    msg = None
    if t.startswith(("pausa", "pausar", "pon pausa", "play")):
        if t.startswith(("reanuda", "continúa", "continua", "play")):
            vk, msg = 0xB3, "Reanudando."
        else:
            vk, msg = 0xB3, "Pausado."
    elif t.startswith(("reanuda", "continúa", "continua", "play")):
        vk, msg = 0xB3, "Reanudando."
    elif t.startswith("siguiente"):
        vk, msg = 0xB0, "Siguiente."
    elif t.startswith("anterior"):
        vk, msg = 0xB1, "Anterior."
    if vk is None:
        return None
    try:
        import ctypes
        ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
        ctypes.windll.user32.keybd_event(vk, 0, 0x0002, 0)
    except Exception:
        return None
    return msg


def _fast_open(texto: str):
    if not config.get_pref("fast_paths", True):
        return None
    t = (texto or "").strip()
    m = re.match(r"^\s*(?:busca|pon)\s+(.+?)\s+en\s+youtube\s*[.?!]*\s*$", t, re.IGNORECASE)
    if m:
        import urllib.parse

        q = m.group(1).strip(" .,!?")
        if q:
            url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(q)
            # Poblar resultados para "pon el primero" sin depender del LLM ni bloquear.
            def _bg():
                try:
                    res = TOOL_REGISTRY["youtube_search"]["fn"](query=q, max_results=3)
                    _remember_youtube_results(res)
                except Exception:
                    pass
            threading.Thread(target=_bg, daemon=True).start()
            # Usar el mismo navegador (CDP) que el resto del flujo de YouTube
            # para no abrir pestañas en navegadores distintos.
            _open_youtube_url(url)
            return "Buscando %s en YouTube." % q
    m = _FAST_OPEN_RE.match(t)
    if not m:
        return None
    name = m.group(1).strip(" .,!?")
    if not name:
        return None
    if _find_app(name) is None:
        return None
    # YouTube: usar el navegador CDP (misma pestaña) en vez de open_app.
    if name.lower() in ("youtube", "yt"):
        _open_youtube_url("https://www.youtube.com")
        return "Abriendo %s." % name
    res = None
    try:
        res = TOOL_REGISTRY["open_app"]["fn"](name=name)
    except Exception:
        res = None
    if not (isinstance(res, dict) and res.get("ok")):
        return None
    return "Abriendo %s." % name


def _fast_music(texto: str):
    if not config.get_pref("fast_paths", True):
        return None
    import music as _music
    t = (texto or "").strip().lower()
    if not t:
        return None
    # Activación de modo música / poner música genérica
    if any(k in t for k in ("vamos a escuchar musica", "vamos a escuchar música", "modo musica", "modo música", "pon musica", "pon música", "ponme musica", "ponme música")):
        res = _music.play("") if False else None
        # si no especifica canción, solo abrir AIMP o índice
        try:
            _music.build_index(force=False)
        except Exception:
            pass
        aimp = _music._find_aimp()
        if aimp:
            try:
                import subprocess
                subprocess.Popen([aimp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass
        return "Modo música activado. Dime qué canción o playlist quieres."
    # Repetir canción actual
    if any(k in t for k in ("pon de nuevo esa canción", "pon de nuevo esa cancion", "repite esta canción", "repite esta cancion", "replay")):
        p = None
        try:
            import music as _m
            p = _m._CURRENT_SONG.get("path")
        except Exception:
            p = None
        if p:
            r = TOOL_REGISTRY["music_play"]["fn"](query_or_path=p)
            if isinstance(r, dict) and r.get("ok"):
                return "Reproduciendo de nuevo."
        return "No hay canción sonando."
    # Loop
    if any(k in t for k in ("pon en loop", "loop esta canción", "loop esta cancion", "repetir en bucle", "modo bucle")):
        r = TOOL_REGISTRY["music_control"]["fn"](action="repetir")
        if isinstance(r, dict) and r.get("ok"):
            return "Modo bucle activado."
        return (r.get("error") if isinstance(r, dict) else "No se pudo.") or "No se pudo."
    # Adelantar / retroceder
    if any(k in t for k in ("adelanta la canción", "adelanta la cancion", "adelantar", "forward")):
        r = TOOL_REGISTRY["music_seek"]["fn"](seconds=10)
        if isinstance(r, dict) and r.get("ok"):
            return "Adelantando 10 segundos."
        return (r.get("error") if isinstance(r, dict) else "No se pudo.") or "No se pudo."
    if any(k in t for k in ("retrocede la canción", "retrocede la cancion", "retroceder")):
        r = TOOL_REGISTRY["music_seek"]["fn"](seconds=-10)
        if isinstance(r, dict) and r.get("ok"):
            return "Retrocediendo 10 segundos."
        return (r.get("error") if isinstance(r, dict) else "No se pudo.") or "No se pudo."
    # Siguiente / anterior / pausa
    if t in ("siguiente canción", "siguiente cancion", "next song", "siguiente", "anterior canción", "anterior cancion", "prev song", "anterior"):
        if "anterior" in t:
            r = TOOL_REGISTRY["music_control"]["fn"](action="anterior")
        else:
            r = TOOL_REGISTRY["music_control"]["fn"](action="siguiente")
        return (r.get("error") if isinstance(r, dict) and not r.get("ok") else ("Siguiente." if "siguiente" in t or "next" in t else "Anterior."))
    if t in ("pausa la musica", "pausa la música", "pausa musica", "pausa música", "pausar musica"):
        r = TOOL_REGISTRY["music_control"]["fn"](action="pausa")
        return "Pausado." if (isinstance(r, dict) and r.get("ok")) else (r.get("error") if isinstance(r, dict) else None)
    if t in ("reanuda la musica", "reanuda la música", "play musica", "play música"):
        r = TOOL_REGISTRY["music_control"]["fn"](action="play")
        return "Reanudando." if (isinstance(r, dict) and r.get("ok")) else (r.get("error") if isinstance(r, dict) else None)
    # Crear playlist
    m = re.match(r"^(?:crea|crear)\s+(?:la\s+)?playlist\s+(.+)$", t, re.IGNORECASE)
    if m:
        name = m.group(1).strip(" .,!?")
        if name:
            r = TOOL_REGISTRY["playlist_create"]["fn"](name=name)
            if isinstance(r, dict) and r.get("ok"):
                return "Playlist '%s' creada." % name
            return (r.get("error") if isinstance(r, dict) else "No se pudo crear.") or "No se pudo crear."
    # Reproducir playlist
    m = re.match(r"^(?:pon|poner|reproduce)\s+(?:la\s+)?playlist\s+(.+)$", t, re.IGNORECASE)
    if m:
        name = m.group(1).strip(" .,!?")
        if name:
            r = TOOL_REGISTRY["playlist_play"]["fn"](name=name)
            if isinstance(r, dict) and r.get("ok"):
                return "Reproduciendo playlist '%s'." % name
            return (r.get("error") if isinstance(r, dict) else "No se pudo reproducir.") or "No se pudo reproducir."
    # Listar playlists
    if t in ("qué playlists tengo", "que playlists tengo", "listar playlists", "mis playlists"):
        r = TOOL_REGISTRY["playlist_list"]["fn"]()
        data = r.get("data") if isinstance(r, dict) else None
        names = data.get("playlists", []) if isinstance(data, dict) else []
        if not names:
            return "No tienes playlists creadas."
        return "Playlists: " + ", ".join(names) + "."
    # Recomendación por estado de ánimo
    if any(k in t for k in ("recomienda", "recomiéndame", "recomiendame", "sugiere", "sugiéreme")) and ("cancion" in t or "canción" in t or "musica" in t or "música" in t or "tema" in t):
        mood = None
        for m in ("triste", "feliz", "alegre", "relajado", "relajada", "enojado", "calmado", "animado"):
            if m in t:
                mood = m
                break
        r = TOOL_REGISTRY["music_recommend"]["fn"](mood=mood)
        if isinstance(r, dict) and r.get("ok"):
            data = r.get("data") or {}
            title = data.get("title") or "una canción"
            if mood:
                return "Porque estás %s, te recomiendo %s." % (mood, title)
            return "Te recomiendo %s." % title
        return (r.get("error") if isinstance(r, dict) else "No se pudo recomendar.") or "No se pudo recomendar."
    # Feedback de gustos
    if any(k in t for k in ("me gusta esta", "me gusta esa", "me encanta", "favorita", "añadir a favoritas", "agregar a favoritas")):
        r = TOOL_REGISTRY["music_like"]["fn"]()
        if isinstance(r, dict) and r.get("ok"):
            return "Añadida a tus favoritas."
        return (r.get("error") if isinstance(r, dict) else "No se pudo.") or "No se pudo."
    if any(k in t for k in ("no me gusta", "quita de favoritas", "eliminar de favoritas", "dislike")):
        r = TOOL_REGISTRY["music_dislike"]["fn"]()
        if isinstance(r, dict) and r.get("ok"):
            return "Quitada de favoritas."
        return (r.get("error") if isinstance(r, dict) else "No se pudo.") or "No se pudo."
    if any(k in t for k in ("olvida mis gustos", "resetear gustos", "borra preferencias musicales", "reinicia gustos")):
        r = TOOL_REGISTRY["music_reset_prefs"]["fn"]()
        if isinstance(r, dict) and r.get("ok"):
            return "Olvidé tus gustos musicales."
        return "No se pudo resetear."
    if t in ("mis favoritas", "canciones favoritas", "qué favoritas tengo", "que favoritas tengo"):
        r = TOOL_REGISTRY["music_favorites"]["fn"]()
        data = r.get("data") if isinstance(r, dict) else None
        favs = data.get("favorites", []) if isinstance(data, dict) else []
        if not favs:
            return "Aún no tienes favoritas."
        titles = [f.get("title", "?") for f in favs[:10]]
        return "Tus favoritas: " + ", ".join(titles) + "."
    if t in ("qué canción suena", "que canción suena", "qué está sonando", "que está sonando", "canción actual"):
        r = TOOL_REGISTRY["music_track_info"]["fn"]()
        if isinstance(r, dict) and r.get("ok"):
            d = r.get("data") or {}
            title = d.get("title") or "una canción"
            artist = d.get("artist")
            return "Está sonando %s%s." % (title, (" de " + artist) if artist else "")
        return "No hay canción sonando."
    if any(k in t for k in ("sube el volumen de la música", "sube el volumen de la musica", "baja el volumen de la música", "baja el volumen de la musica")):
        delta = 10 if "sube" in t else -10
        r = TOOL_REGISTRY["music_volume"]["fn"](delta=delta)
        if isinstance(r, dict) and r.get("ok"):
            return "Volumen de la música ajustado."
        return (r.get("error") if isinstance(r, dict) else "No se pudo.") or "No se pudo."
    if t in ("salta esta", "salta esta canción", "siguiente, no me gusta", "skip"):
        r = TOOL_REGISTRY["music_skip"]["fn"]()
        if isinstance(r, dict) and r.get("ok"):
            return "Saltando."
        return (r.get("error") if isinstance(r, dict) else "No se pudo.") or "No se pudo."
    # Recomendación inteligente (aprende de gustos)
    if any(k in t for k in ("recomiéndame algo que me guste", "recomiendame algo que me guste", "ponme algo que me guste", "algo que me guste")):
        r = TOOL_REGISTRY["music_recommend"]["fn"](mood=None, smart=True)
        if isinstance(r, dict) and r.get("ok"):
            data = r.get("data") or {}
            title = data.get("title") or "una canción"
            return "Según tus gustos, te recomiendo %s." % title
        return (r.get("error") if isinstance(r, dict) else "No se pudo.") or "No se pudo."
    # Poner canción específica
    m = re.match(r"^(?:pon|poner|reproduce|reproducir)\s+(?:la\s+)?(?:canción|cancion|música|música|musica|tema)\s+(.+)$", t, re.IGNORECASE)
    if not m:
        m = re.match(r"^(?:pon|poner)\s+(.+)$", t, re.IGNORECASE)
    # evitar capturar "pon musica" ya manejado
    if m:
        q = m.group(1).strip(" .,!?")
        if q and q not in ("musica", "música"):
            r = TOOL_REGISTRY["music_play"]["fn"](query_or_path=q)
            if isinstance(r, dict) and r.get("ok"):
                data = r.get("data") or {}
                title = data.get("title") or data.get("path") or q
                return "Reproduciendo %s." % title
            return (r.get("error") if isinstance(r, dict) else "No se pudo reproducir.") or "No se pudo reproducir."
    return None


def procesar(texto: str, confirm_fn=None, stream: bool = False, on_chunk=None) -> str:
    """Punto de entrada único del agente. NUNCA lanza."""
    if confirm_fn is None:
        confirm_fn = _confirm_console
    try:
        logger.info("Agent procesando: %s", texto)
        # Atajo determinista: abrir apps sin LLM
        if config.get_pref("fast_paths", True):
            fast = _fast_open(texto)
            if fast is not None:
                memory.append_history("user", texto)
                memory.append_history("assistant", fast)
                return fast
            fv = _fast_video(texto)
            if fv is not None:
                memory.append_history("user", texto)
                memory.append_history("assistant", fv)
                return fv
            fmk = _fast_media_keys(texto)
            if fmk is not None:
                memory.append_history("user", texto)
                memory.append_history("assistant", fmk)
                return fmk
            fyp = _fast_youtube_pick(texto)
            if fyp is not None:
                memory.append_history("user", texto)
                memory.append_history("assistant", fyp)
                return fyp
            fm = _fast_music(texto)
            if fm is not None:
                memory.append_history("user", texto)
                memory.append_history("assistant", fm)
                return fm
            fsv = _fast_system_volume(texto)
            if fsv is not None:
                memory.append_history("user", texto)
                memory.append_history("assistant", fsv)
                return fsv
            fp = _fast_power(texto)
            if fp is not None:
                action, msg = fp
                memory.append_history("user", texto)
                out = _run_fast_power(action, msg, confirm_fn)
                memory.append_history("assistant", out)
                return out
        history = memory.get_history()
        messages = [{"role": "system", "content": llm.build_system_prompt()}] + history
        messages.append({"role": "user", "content": texto})
        memory.append_history("user", texto)

        # Subconjunto de tools para reducir el schema enviado al LLM.
        subset_enabled = _TOOL_SUBSET_ENABLED
        if subset_enabled:
            subset_registry, _triggered, _active = _select_tools(texto)
        else:
            subset_registry = TOOL_REGISTRY
        current_registry = subset_registry
        retried_full = False

        llm_calls = 0
        max_iter = int(config.get_pref("max_tool_iterations", MAX_ITERATIONS))
        for _ in range(max_iter):
            res = llm.chat(messages, tools=llm.tools_to_openai(current_registry),
                           stream=stream, on_chunk=on_chunk)
            llm_calls += 1
            if not res.get("ok"):
                err = (res.get("error") or "").lower()
                logger.error("LLM error: %s", res.get("error"))
                partial = res.get("content")
                if "tardado" in err or "timeout" in err:
                    msg = "La conexión ha tardado demasiado. Intenta de nuevo en un momento."
                else:
                    msg = "No pude contactar al modelo ahora mismo. ¿Puedes reformular o intentar de nuevo en un momento?"
                if partial:
                    return f"{partial}\n\n({msg})"
                return msg
            if res.get("content") and not res.get("tool_calls"):
                memory.append_history("assistant", res["content"])
                return res["content"]
            if res.get("tool_calls"):
                tool_calls = res.get("tool_calls") or []
                messages.append(
                    {
                        "role": "assistant",
                        "content": res.get("content"),
                        "tool_calls": [
                            {
                                "id": tc.get("id"),
                                "type": "function",
                                "function": {"name": tc.get("name"), "arguments": tc.get("arguments")},
                            }
                            for tc in tool_calls
                        ],
                    }
                )
                resultados = []
                all_ok = True
                nombres = []
                for tc in tool_calls:
                    resultado = _ejecutar_tool(tc, confirm_fn)
                    if tc.get("name") == "youtube_search":
                        _remember_youtube_results(resultado)
                    resultados.append((tc, resultado))
                    nombres.append(tc.get("name"))
                    if not (isinstance(resultado, dict) and resultado.get("ok")):
                        all_ok = False
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id"),
                            "content": json.dumps(resultado, ensure_ascii=False),
                        }
                    )
                # Fallo de conexión CDP: no reintentar con otras tools ni abrir otra app.
                for tc, resultado in resultados:
                    if tc.get("name") != "browser_action":
                        continue
                    if not (isinstance(resultado, dict) and not resultado.get("ok")):
                        continue
                    err = str(resultado.get("error") or "")
                    low = err.lower()
                    if "cdp" in low or "remote-debugging" in low:
                        msg = err.strip() or (
                            "No pude conectar con el navegador (CDP). "
                            "Abre 'Edge (Mochi)' y verifica el puerto de depuración remota."
                        )
                        memory.append_history("assistant", msg)
                        return msg
                # Reintento único con schema completo si el LLM usó una tool desconocida.
                if (subset_enabled and not retried_full and current_registry is not TOOL_REGISTRY
                        and any(tc.get("name") not in current_registry for tc in tool_calls)):
                    retried_full = True
                    current_registry = TOOL_REGISTRY
                    messages.append({"role": "user", "content": "Reintenta usando el conjunto completo de herramientas."})
                    continue
                # Respuesta directa para tools simples (sin segunda llamada al LLM)
                simples = {"open_app", "get_time", "get_date", "add_note", "set_user_name",
                           "system_volume", "list_apps", "list_notes"}
                if (config.get_pref("fast_paths", True) and all_ok and nombres
                        and all(n in simples for n in nombres)):
                    parts = []
                    for tc, resultado in resultados:
                        name = tc.get("name")
                        try:
                            args = json.loads(tc.get("arguments") or "{}")
                        except Exception:
                            args = {}
                        data = resultado.get("data") if isinstance(resultado, dict) else None
                        if name == "open_app":
                            parts.append("Abriendo %s." % args.get("name", ""))
                        elif name == "get_time":
                            parts.append("Son las %s." % (data.get("time", "") if isinstance(data, dict) else ""))
                        elif name == "get_date":
                            if isinstance(data, dict):
                                parts.append("Hoy es %s, %s." % (data.get("weekday", ""), data.get("date", "")))
                            else:
                                parts.append("Hoy es %s." % data)
                        elif name == "add_note":
                            parts.append("Anotado.")
                        elif name == "set_user_name":
                            parts.append("Listo, te llamaré %s." % args.get("name", ""))
                        elif name == "system_volume":
                            if isinstance(data, str) and data.strip():
                                parts.append(data.strip())
                            else:
                                parts.append("Volumen ajustado.")
                        elif name == "list_apps":
                            if isinstance(data, list):
                                parts.append("Apps disponibles: %s." % ", ".join(str(x) for x in data))
                            elif isinstance(data, str) and data.strip():
                                parts.append(data.strip())
                        elif name == "list_notes":
                            if isinstance(data, list):
                                if not data:
                                    parts.append("No tienes notas.")
                                else:
                                    items = []
                                    for n in data[:10]:
                                        txt = str(n.get("texto", "") if isinstance(n, dict) else n).strip()
                                        if len(txt) > 60:
                                            txt = txt[:57] + "..."
                                        nid = n.get("id", "") if isinstance(n, dict) else ""
                                        items.append(("%s: %s" % (nid, txt)).strip(": "))
                                    msg = "Tienes %d notas." % len(data)
                                    if items:
                                        msg = msg + " " + "; ".join(items) + "."
                                    if len(data) > 10:
                                        msg = msg + " (y %d más.)" % (len(data) - 10)
                                    parts.append(msg)
                            elif isinstance(data, str) and data.strip():
                                parts.append(data.strip())
                    resp = " ".join(p for p in parts if p.strip())
                    if resp:
                        memory.append_history("assistant", resp)
                        return resp
                continue
            return "No entendí bien, ¿puedes repetirlo de otra forma?"

        logger.warning("Agent agotó MAX_ITERATIONS tras %d llamadas", llm_calls)
        return "Me enredé intentando resolverlo. ¿Puedes decirme paso a paso qué necesitas?"
    except Exception as e:
        logger.exception("Error en agent.procesar: %s", e)
        return "No pude procesar tu petición. ¿Puedes repetirla?"
