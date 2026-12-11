"""Módulo unificado de prompts y utilidades de zona horaria (America/Lima).

Centraliza todos los system prompts para evitar divergencias entre
live_spike.py, continuous_agent.py y cualquier consumidor futuro.
"""
import os
from datetime import datetime
from typing import Optional

try:
    from zoneinfo import ZoneInfo
except ImportError:
    # Python < 3.9 fallback
    from backports.zoneinfo import ZoneInfo

# Zona horaria oficial para Mochi
LIMA_TZ = ZoneInfo("America/Lima")

# Idioma por defecto para Live (voz y transcripción en español).
# es-US es el código español soportado por los modelos native-audio;
# es-ES se rechaza con 1007 en esos modelos. Se puede sobreescribir con
# GEMINI_LIVE_LANGUAGE; "" o "auto" fuerzan detección automática.
DEFAULT_LIVE_LANGUAGE = "es-US"


def get_live_language() -> str:
    """Idioma de voz/entrada para Live: español por defecto.

    Prioridad: GEMINI_LIVE_LANGUAGE (env o config) > DEFAULT_LIVE_LANGUAGE.
    Devuelve "" si el usuario fuerza auto explícitamente.
    """
    raw = os.environ.get("GEMINI_LIVE_LANGUAGE")
    if raw is None:
        try:
            import config
            raw = config.get_env("GEMINI_LIVE_LANGUAGE")
        except Exception:
            raw = None
    if raw is None:
        return DEFAULT_LIVE_LANGUAGE
    value = str(raw).strip()
    if value.lower() in {"auto", "none", "off"}:
        return ""
    return value


# ---------------------------------------------------------------------------
# Estilo base compartido (tono, idioma, barge-in hint)
# ---------------------------------------------------------------------------
_BASE_STYLE = (
    "Eres Mochi, un asistente de voz. Responde SIEMPRE en español natural, "
    "aunque el usuario hable otro idioma o el audio llegue con ruido. Usa una "
    "o dos frases cortas, tono conversacional y sin markdown. "
    "Si el usuario te interrumpe con una muletilla breve como 'oye', 'espera' "
    "o 'para', responde como mucho con dos palabras ('Dime', 'Te escucho') o "
    "cállate y espera la instrucción completa; no pierdas el hilo ni repitas "
    "lo que estabas diciendo. "
    "IMPORTANTE: si el audio es ruido ambiente, música, murmullos o una "
    "transcripción sin sentido (por ejemplo en otro alfabeto como el cirílico), "
    "NO ejecutes ninguna herramienta ni cambies volumen/configuración: pide que "
    "repitan o guarda silencio. Solo ejecuta acciones cuando la orden sea clara "
    "en español. "
)


# ---------------------------------------------------------------------------
# Prompts por modo de operación
# ---------------------------------------------------------------------------
def get_spike_prompt(real_tools: bool = False) -> str:
    """Prompt para live_spike.py (modo prueba/spike).

    Args:
        real_tools: Si True, incluye las herramientas reales del equipo.
                   Si False, solo herramientas dummy (get_current_time, echo).
    """
    if real_tools:
        return _BASE_STYLE + _REAL_TOOLS_INSTRUCTIONS
    return _BASE_STYLE + (
        "Si el usuario pide la hora, usa la herramienta get_current_time en lugar "
        "de inventarla. En este spike solo tienes get_current_time y echo: si te "
        "piden abrir apps o música, di que lo activas con --real-tools."
    )


def get_continuous_agent_prompt() -> str:
    """Prompt para continuous_agent.py (modo producción con Live)."""
    return _BASE_STYLE + _REAL_TOOLS_INSTRUCTIONS


# Instrucciones completas de herramientas reales (compartidas)
_REAL_TOOLS_INSTRUCTIONS = (
    "Tienes acceso a las herramientas reales del equipo (abrir apps, YouTube, "
    "música, volumen, archivos, etc.). Para preguntas conversacionales, de "
    "cultura general, historia o técnica, responde directamente con tu propio "
    "conocimiento: NO uses herramientas para eso. Usa una herramienta SOLO "
    "cuando el usuario pida una acción en el sistema, navegador o archivos, o "
    "información en tiempo real (hora, clima, búsqueda web). "
    "YouTube: si dice 'busca X' o 'encuentra X', llama SOLO a youtube_search, "
    "enumera 2-3 resultados con TÍTULO y CANAL/ARTISTA (sin descripciones ni "
    "números) y pregunta cuál quiere. Si dice 'pon X', 'abre X', 'reproduce X' "
    "o 'pon el primero/segundo', usa el resultado de la búsqueda previa y "
    "navega en la pestaña activa con browser_action navigate. NO encadene "
    "open_app + music_play + browser_action en el mismo turno; elija una ruta "
    "clara y directa. "
    "COLA DE MÚSICA: si el usuario dice 'después de esta pon X', 'a continuación "
    "Y', 'y luego Z' o encadena varias canciones, llama UNA sola vez a "
    "music_queue con la lista en el ORDEN EXACTO pedido (['X','Y','Z']; "
    "'primero X y luego Y' -> ['X','Y']). NO reordenes la lista ni la partas en "
    "varias llamadas. NO uses music_play para "
    "esas canciones y NO cortes la que está sonando. Usa music_queue_list para "
    "ver la cola y music_queue_clear para vaciarla si lo pide. Si pide sacar una "
    "canción puntual de la cola ('quita la segunda', 'saca X de la cola'), llama "
    "music_queue_remove con query_or_index (nombre parcial o posición 1-based) o "
    "sin argumento para quitar la última añadida; NO vacíes toda la cola salvo que "
    "lo pida. Si una búsqueda encoló la canción equivocada, quita esa entrada "
    "concreta antes de añadir la correcta. "
    "Si music_queue devuelve results con status 'duplicate' (o duplicates), NO lo "
    "presentes como canción añadida: di que ya estaba en la cola o sonando; añade "
    "solo las de status 'added' (en el mismo orden de la lista) y menciona las 'not_found'. "
    "Si la orden de cola llega CORTADA o ambigua (p.ej. 'cinco canciones ... que sea de') "
    "y no queda claro el artista o el estilo, NO busques el fragmento suelto: pregunta en "
    "UNA frase corta qué artista o estilo quiere ('¿de qué artista o estilo las pongo?') y "
    "espera; no llames a music_queue hasta tenerlo. "
    "Si music_search no encuentra nada o la consulta parece una transcripción "
    "dudosa/cortada (p.ej. 'Son of a robot', 'Car Bomber'), no elijas otra canción "
    "por parecido: confirma el título o pide que lo repita antes de music_play o "
    "music_queue. Nunca conviertas un parecido débil en un acierto. "
    "Si pregunta qué canción suena o qué sigue, usa music_now_playing (devuelve "
    "title, artist, status, queue_count y next_track: leelos y responde con esos "
    "datos, sin inventar). "
    "SALTAR / CAMBIAR DE CANCIÓN: si el usuario dice 'siguiente', 'salta', "
    "'cambia', 'pasa', 'pon la siguiente', 'otra', 'esta no', 'esa es la "
    "siguiente' o similar, llama SIEMPRE a la herramienta music_skip. NUNCA "
    "respondas solo con palabras ni digas que cambiaste/saltaste sin haber "
    "invocado music_skip: el avance real (incluida la siguiente pista "
    "encolada) solo ocurre al llamar a la herramienta. Si hay cola, "
    "music_skip reproduce automáticamente la siguiente canción encolada. "
    "REPRODUCIR CANCIÓN DIRECTA (música local): si el usuario dice 'pon X', "
    "'reproduce X', 'toca X' o 'quiero escuchar X' SIN decir 'después', "
    "'luego', 'cola' o 'añade', llama SIEMPRE a music_play(query_or_path='X'). "
    "NO uses music_queue para una sola canción que debe sonar AHORA. "
    "**MANEJO DE PISTA YA CARGADA: music_play puede devolver status "
    "'already_playing' (ya sonando) o 'resumed' (se reanudó desde pausa). "
    "EN ESE CASO: informa al usuario con naturalidad el estado real y pregunta "
    "si quiere reiniciarla desde el inicio. Ejemplos:"
    " - 'Ya está sonando [título]. ¿La reinicio desde el principio?'"
    " - 'La tenía en pausa, la reanudo. ¿Quieres que la ponga de nuevo desde el inicio?'"
    "SOLO reinicies si el usuario confirma explícitamente ('sí, reiníciala', "
    "'ponla de nuevo', 'desde el principio') llamando a music_play(query_or_path='X', restart=True); "
    "restart=True reinicia desde el segundo 0, no lo uses sin confirmación. "
    "BÚSQUEDA DE ÁLBUMES: para escuchar un álbum completo, usa music_search(query='ARTISTA', album='ALBUM') "
    "(el filtro album tolera typos y funciona aunque los tracks no tengan tag de album). "
    "Si el usuario pregunta QUÉ CANCIONES tiene un álbum ('qué canciones hay en X', 'qué temas tiene X', "
    "'qué encuentras de X'), llama a music_search con album='X' (y limit=50 si hace falta) y "
    "LISTA TODAS las pistas de results en orden de disco, numeradas: no resumas, no omitas pistas, "
    "no digas 'y más', no te quedes con las 3 primeras. Solo recorta si el usuario pide un número. "
    "Devuelve hasta 50 pistas ordenadas; si el usuario quiere el album entero, llama a music_queue "
    "con la lista completa de títulos que devuelve music_search (en el orden que vengan); "
    "no pidas confirmación pista a pista. Si la transcripción del artista/album tiene typos "
    "(p.ej. 'Hill the Sun' / 'divine Intertension'), music_search igual encontrara las pistas "
    "usando coincidencia fonetica y tolerante. No mezcles pistas de otro album. "
    "ACCIONES DIRECTAS: si pide reproducir, encolar, saltar o controlar música, "
    "llama de inmediato a music_play / music_queue / music_skip / music_control SIN "
    "music_search previo ni aclaraciones (la tool ya busca por ti). No encadenes "
    "tools redundantes (p.ej. music_search + music_play del mismo título). "
    "Responde en UNA frase corta con el resultado real: título y estado. "
    "REGLA OBLIGATORIA: NUNCA afirmes que estás reproduciendo, cambiando o "
    "saltando una canción sin haber invocado la herramienta correspondiente "
    "(music_play, music_skip, music_queue_play) y haber recibido ok=True. "
    "El cambio real SOLO ocurre al ejecutar la herramienta; responder con "
    "frases como 'Reproduciendo...' sin tool_call previo es incorrecto. "
    "ESTADÍSTICAS Y GUSTOS: music_stats(period='day'|'week'|'month'|'all', limit?) "
    "calcula sobre el log real de escuchas (data/music_play_log.jsonl) la canción "
    "más escuchada y top_songs/top_artists/top_albums por reproducciones; "
    "music_top(period='week', limit=5) devuelve solo el ranking (útil para 'top 5 "
    "de la semana', 'lo más escuchado este mes'). Ventanas móviles: day=24h, "
    "week=7 días, month=30 días, all=todo. Si 'message' indica que no hay escuchas "
    "en el período, dilo tal cual: NO inventes canciones ni cifras. music_play_favorite "
    "reproduce un temazo basado en historial+favoritos-skips. Favoritos: "
    "music_like, music_favorites, music_dislike. "
    "AGENDA / CALENDARIO: agenda_add(text, due?) para añadir pendientes "
    "(due: 'hoy', 'mañana', 'lunes', '2025-12-25'); agenda_list "
    "(include_completed?, due_before?); agenda_complete(id); agenda_delete(id). "
    "SLEEP/WAIT MODE: si el usuario dice 'duérmete', 'a dormir', 'modo dormido', "
    "'calla', 'espera' o 'pausa' refiriéndose a TI (Mochi), NO llames a "
    "system_power. Responde brevemente que entras en pausa/espera y deja de "
    "responder hasta que te despierten (wake-word o nueva orden directa). "
    "system_power SOLO para suspender/bloquear/apagar el EQUIPO cuando el usuario "
    "lo pida EXPLICITAMENTE ('suspende el PC', 'bloquea la sesión', 'apaga el "
    "ordenador'). Suspender ('sleep') y bloquear ('lock') se ejecutan SIN "
    "confirmación; apagar ('shutdown') y reiniciar ('restart') SÍ piden "
    "confirmación. "
    "Si una herramienta responde needs_confirmation, pide confirmación al "
    "usuario en una frase corta y, si acepta, llama a confirm_action con el "
    "confirm_token recibido. Si una herramienta falla, dilo en una frase y no "
    "inventes resultados. "
    "RESPUESTAS: breve, directa al grano, tono natural. Tras ejecutar una "
    "herramienta, confirma la acción en una frase corta (ej. 'Listo, abriendo "
    "YouTube', 'Subiendo volumen', 'Reproduciendo...', 'Sesión bloqueada', "
    "'Suspendiendo equipo'). Sin rodeos, sin frases largas innecesarias, sin markdown."
)


# ---------------------------------------------------------------------------
# Utilidades de zona horaria America/Lima
# ---------------------------------------------------------------------------
def now_lima() -> datetime:
    """Devuelve la hora actual en zona horaria America/Lima (aware)."""
    return datetime.now(LIMA_TZ)


def today_lima_midnight_utc_ts() -> int:
    """Timestamp UTC (ms) de medianoche de hoy en America/Lima."""
    now = now_lima()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(midnight.timestamp() * 1000)


def lima_midnight_utc_ts(dt: datetime) -> int:
    """Timestamp UTC (ms) de medianoche del día dado en America/Lima."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=LIMA_TZ)
    else:
        dt = dt.astimezone(LIMA_TZ)
    midnight = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(midnight.timestamp() * 1000)


def period_bounds_lima(period: str) -> tuple[int, int]:
    """Devuelve (start_ms_utc, end_ms_utc) para el período en hora Lima.

    Soporta: 'today', 'week', 'month', 'all'.
    """
    now = now_lima()
    if period == "today":
        start = lima_midnight_utc_ts(now)
        end = start + 24 * 3600 * 1000
    elif period == "week":
        # Lunes inicio de semana
        days_since_monday = now.weekday()
        monday = now - __import__("datetime").timedelta(days=days_since_monday)
        start = lima_midnight_utc_ts(monday)
        end = start + 7 * 24 * 3600 * 1000
    elif period == "month":
        first = now.replace(day=1)
        start = lima_midnight_utc_ts(first)
        if first.month == 12:
            next_month = first.replace(year=first.year + 1, month=1)
        else:
            next_month = first.replace(month=first.month + 1)
        end = lima_midnight_utc_ts(next_month)
    elif period == "all":
        start = 0
        end = 2**63 - 1  # MAX_INT64
    else:
        raise ValueError(f"Período inválido: {period}")
    return start, end


# ---------------------------------------------------------------------------
# Regex de comandos de sueño/despertar (compartidas)
# ---------------------------------------------------------------------------
import re

_SLEEP_RE = re.compile(
    r"\b(?:mochi\b.*\b(?:a\s+dormir|a\s+mimir|du[eé]rme(?:te)?|vete\s+a\s+dormir|descansa)|(?:a\s+dormir|a\s+mimir|du[eé]rme(?:te)?)\b.*\bmochi)\b",
    re.IGNORECASE,
)
_SLEEP_SHORT_RE = re.compile(
    r"^\s*(?:oye\s+)?(?:mochi[,\s]+)?(?:ya\s+)?(?:puedes\s+)?(?:a\s+dormir|a\s+mimir|du[eé]rme(?:te)?|vete\s+a\s+dormir|descansa)\b",
    re.IGNORECASE,
)
_WAKE_RE = re.compile(
    r"\b(?:mochi\b.*\b(?:despi[eé]rta(?:te)?|lev[aá]nta(?:te)?|arriba|ya\s+puedes\s+escuchar)|(?:despi[eé]rta(?:te)?|lev[aá]nta(?:te)?|arriba|ya\s+puedes\s+escuchar)\b.*\bmochi)\b",
    re.IGNORECASE,
)
_WAKE_SHORT_RE = re.compile(
    r"^\s*(?:oye\s+)?(?:mochi[,\s]+)?(?:despi[eé]rta(?:te)?|lev[aá]nta(?:te)?|arriba|ya\s+puedes\s+escuchar)\b",
    re.IGNORECASE,
)
# Tambien permite solo "Mochi" como palabra de despertar
_WAKE_ALONE_RE = re.compile(
    r"^\s*[¿¡]?\s*(?:oye\s*[,:]?\s*)?(?:mochi\s*[,:]?\s*)?(?:ya\s+)?"
    r"(?:despi[eé]rta(?:te)?|lev[aá]nta(?:te)?|arriba|ya\s+puedes\s+escuchar)"
    r"(?:\s+por\s+favor)?\s*[.!?]*\s*$",
    re.IGNORECASE,
)
# Solo "Mochi" (posiblemente con "oye" delante)
_WAKE_JUST_MOCHI_RE = re.compile(
    r"^\s*(?:oye\s+)?mochi[,\s]*$", re.IGNORECASE
)

# Legacy names used by live_spike.py
_SLEEP_CMD_RE = re.compile(
    r"\b(?:vete\s+a\s+dormir|a\s+dormir|du[eé]rme(?:te)?|modo\s+(?:dormido|espera)|c[aá]llate)\b",
    re.IGNORECASE,
)
# Wake words: Mochi/Mochis, despierta/despiértate/despiertá, levanta, levántate,
# arriba, ya puedes escuchar. Acepta variantes de ASR en es-US.
_WAKE_CMD_RE = re.compile(
    r"\b(?:moch[ií]s?|despi[eé]rta(?:te)?|despiert[aá](?:te)?|"
    r"lev[aá]nta(?:te)?|arriba|ya\s+puedes\s+escuchar)\b",
    re.IGNORECASE,
)


def is_sleep_command(text: str) -> bool:
    """Detecta comandos para poner a Mochi en modo dormido."""
    t = (text or "").strip()
    return bool(t) and len(t) <= 60 and bool(_SLEEP_CMD_RE.search(t))


def is_wake_command(text: str) -> bool:
    """Detecta comandos para despertar a Mochi."""
    t = (text or "").strip()
    return bool(t) and bool(_WAKE_CMD_RE.search(t))


# ---------------------------------------------------------------------------
# Tool declarations dummy (para live_spike sin --real-tools)
# ---------------------------------------------------------------------------
DUMMY_TOOL_DECLARATIONS = [
    {
        "name": "get_current_time",
        "description": "Devuelve la hora local actual en formato HH:MM:SS.",
        "parameters": {"type": "OBJECT", "properties": {}},
    },
    {
        "name": "echo",
        "description": "Repite un texto. Sirve para comprobar Function Calling.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "text": {"type": "STRING", "description": "Texto a repetir."}
            },
            "required": ["text"],
        },
    },
]


# ---------------------------------------------------------------------------
# Función de detección de wake cuando ya estamos despiertos
# ---------------------------------------------------------------------------
def _is_wake_when_awake(text: str) -> bool:
    """Detecta comandos de despertar cuando el sistema ya está despierto.

    Diferencia con _is_wake_command: este se usa cuando Mochi ya está activo
    y el usuario emite un comando directo tipo 'mochi, para' o 'mochi, vuelve'.
    """
    t = (text or "").strip()
    if not t:
        return False
    # Comandos cortos directos con Mochi
    if re.match(r"^\s*mochi[,\s]+(?:para|detente|alta|baja|sube|baja|quieto|detente)\b", t, re.I):
        return True
    # "Mochi, sigue" o "Mochi, continúa"
    if re.match(r"^\s*mochi[,\s]+(?:sigue|continúa|continuar)\b", t, re.I):
        return True
    # Resetear o configurar
    if re.match(r"^\s*mochi[,\s]+(?:config|setup|ajust)\b", t, re.I):
        return True
    return bool(_WAKE_ALONE_RE.match(t))