"""Capa de persistencia SQLite (WAL, timeout=10s, lock de hilo) para Mochi.

Tablas:
- music_plays: estadísticas de reproducción (inicio, listened_ms, completed)
- music_preferences: gustos aprendidos (play_count, skip_count, favorite, last_played)
- agenda_items: calendario/pendientes (fecha, texto, completado)

Zona horaria: America/Lima (usada para rangos "today/week/month/all").
"""
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Configuración de la BD
# ---------------------------------------------------------------------------
DB_PATH = Path(__file__).resolve().parent / "mochi.db"
_DB_LOCK = threading.RLock()  # RLock para permitir reentrada desde watcher + Live

# Conexión compartida (check_same_thread=False) para evitar crear conexiones por transacción
_SHARED_CONN: Optional[sqlite3.Connection] = None
_SHARED_CONN_INIT = threading.Lock()


def _get_shared_conn() -> sqlite3.Connection:
    """Obtiene la conexión compartida SQLite (singleton por proceso)."""
    global _SHARED_CONN
    if _SHARED_CONN is not None:
        return _SHARED_CONN
    with _SHARED_CONN_INIT:
        if _SHARED_CONN is not None:
            return _SHARED_CONN
        conn = sqlite3.connect(
            str(DB_PATH),
            timeout=10.0,
            check_same_thread=False,  # compartimos entre hilos con _DB_LOCK
        )
        conn.row_factory = sqlite3.Row
        # WAL: lecturas concurrentes no bloquean escrituras y viceversa
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")  # 10s en ms
        conn.execute("PRAGMA foreign_keys=ON;")
        _SHARED_CONN = conn
        return conn


def reset_shared_conn() -> None:
    """Cierra y resetea la conexión compartida (útil para tests)."""
    global _SHARED_CONN
    with _SHARED_CONN_INIT:
        if _SHARED_CONN is not None:
            try:
                _SHARED_CONN.close()
            except Exception:
                pass
            _SHARED_CONN = None


@contextmanager
def _tx() -> sqlite3.Connection:
    """Transacción con lock global de hilo usando conexión compartida."""
    with _DB_LOCK:
        conn = _get_shared_conn()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


# ---------------------------------------------------------------------------
# Inicialización de tablas
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS music_plays (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    title TEXT,
    artist TEXT,
    started_at INTEGER NOT NULL,          -- epoch ms (UTC)
    listened_ms INTEGER DEFAULT 0,        -- ms realmente escuchados
    completed INTEGER DEFAULT 0,          -- 1 si terminó la pista
    source TEXT DEFAULT 'queue'           -- 'queue' | 'play' | 'skip' | 'manual'
);

CREATE INDEX IF NOT EXISTS idx_music_plays_started ON music_plays(started_at);
CREATE INDEX IF NOT EXISTS idx_music_plays_path ON music_plays(path);

CREATE TABLE IF NOT EXISTS music_preferences (
    path TEXT PRIMARY KEY,
    title TEXT,
    artist TEXT,
    play_count INTEGER DEFAULT 0,
    skip_count INTEGER DEFAULT 0,
    favorite INTEGER DEFAULT 0,           -- 1 = favorito
    last_played_at INTEGER,               -- epoch ms (UTC)
    updated_at INTEGER NOT NULL           -- epoch ms (UTC)
);

CREATE TABLE IF NOT EXISTS agenda_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    due_ts INTEGER,                       -- epoch ms (UTC), NULL = sin fecha
    completed INTEGER DEFAULT 0,
    created_at INTEGER NOT NULL,          -- epoch ms (UTC)
    completed_at INTEGER                  -- epoch ms (UTC)
);

CREATE INDEX IF NOT EXISTS idx_agenda_due ON agenda_items(due_ts);
CREATE INDEX IF NOT EXISTS idx_agenda_completed ON agenda_items(completed);
"""


def init_db() -> None:
    """Crea tablas e índices si no existen."""
    with _tx() as conn:
        conn.executescript(SCHEMA)


# ---------------------------------------------------------------------------
# Utilidades de zona horaria (America/Lima = UTC-5, sin DST)
# ---------------------------------------------------------------------------
LIMA_OFFSET = timedelta(hours=-5)  # Perú no usa horario de verano


def _now_utc_ms() -> int:
    return int(time.time() * 1000)


def _lima_now() -> datetime:
    """Fecha/hora actual en zona America/Lima (naive, sin tzinfo)."""
    return datetime.utcnow() + LIMA_OFFSET


def _lima_midnight_utc_ms(dt: datetime) -> int:
    """Medianoche de `dt` (en hora Lima) convertida a epoch ms UTC."""
    midnight = datetime(dt.year, dt.month, dt.day, 0, 0, 0)
    # midnight está en hora Lima; para pasar a UTC le restamos el offset
    utc_midnight = midnight - LIMA_OFFSET
    return int(utc_midnight.timestamp() * 1000)


def _period_bounds(period: str) -> Tuple[int, int]:
    """Devuelve (start_ms_utc, end_ms_utc) para el período en hora Lima."""
    now_lima = _lima_now()
    if period == "today":
        start = _lima_midnight_utc_ms(now_lima)
        end = start + 24 * 3600 * 1000
    elif period == "week":
        # Lunes inicio de semana
        days_since_monday = now_lima.weekday()
        monday = now_lima - timedelta(days=days_since_monday)
        start = _lima_midnight_utc_ms(monday)
        end = start + 7 * 24 * 3600 * 1000
    elif period == "month":
        first = now_lima.replace(day=1)
        start = _lima_midnight_utc_ms(first)
        # primer día del mes siguiente
        if first.month == 12:
            next_month = first.replace(year=first.year + 1, month=1)
        else:
            next_month = first.replace(month=first.month + 1)
        end = _lima_midnight_utc_ms(next_month)
    elif period == "all":
        start = 0
        # MAX_INT64 para incluir todo el historial sin límite superior
        end = 2**63 - 1
    else:
        raise ValueError(f"Período inválido: {period}")
    return start, end


# ---------------------------------------------------------------------------
# API: music_plays
# ---------------------------------------------------------------------------
def record_play_start(path: str, title: str = None, artist: str = None, source: str = "queue") -> int:
    """Registra inicio de reproducción. Devuelve play_id."""
    with _tx() as conn:
        cur = conn.execute(
            """
            INSERT INTO music_plays (path, title, artist, started_at, listened_ms, completed, source)
            VALUES (?, ?, ?, ?, 0, 0, ?)
            """,
            (path, title, artist, _now_utc_ms(), source),
        )
        return cur.lastrowid


def record_play_update(play_id: int, listened_ms: int, completed: bool = False) -> None:
    """Actualiza ms escuchados y/o completed de una reproducción en curso."""
    with _tx() as conn:
        if completed:
            conn.execute(
                "UPDATE music_plays SET listened_ms = ?, completed = 1 WHERE id = ?",
                (listened_ms, play_id),
            )
        else:
            conn.execute(
                "UPDATE music_plays SET listened_ms = ? WHERE id = ?",
                (listened_ms, play_id),
            )


def record_play_end(path: str, listened_ms: int, completed: bool) -> None:
    """Registro simplificado para casos sin play_id previo (fallback)."""
    with _tx() as conn:
        conn.execute(
            """
            INSERT INTO music_plays (path, title, artist, started_at, listened_ms, completed, source)
            VALUES (?, ?, ?, ?, ?, ?, 'manual')
            """,
            (path, None, None, _now_utc_ms() - listened_ms, listened_ms, 1 if completed else 0),
        )


def get_music_stats(period: str = "today") -> Dict[str, Any]:
    """Estadísticas agregadas para el período (zona Lima)."""
    start, end = _period_bounds(period)
    with _tx() as conn:
        # Total escuchado (ms)
        row = conn.execute(
            "SELECT COALESCE(SUM(listened_ms), 0) AS total_ms FROM music_plays WHERE started_at >= ? AND started_at < ?",
            (start, end),
        ).fetchone()
        total_ms = row["total_ms"] or 0

        # Top canciones por tiempo escuchado
        top_tracks = conn.execute(
            """
            SELECT path, title, artist, SUM(listened_ms) AS total_ms, COUNT(*) AS plays,
                   MAX(completed) AS any_completed
            FROM music_plays
            WHERE started_at >= ? AND started_at < ?
            GROUP BY path, title, artist
            ORDER BY total_ms DESC
            LIMIT 10
            """,
            (start, end),
        ).fetchall()

        # Top artistas por tiempo escuchado
        top_artists = conn.execute(
            """
            SELECT artist, SUM(listened_ms) AS total_ms, COUNT(*) AS plays
            FROM music_plays
            WHERE started_at >= ? AND started_at < ? AND artist IS NOT NULL AND artist != ''
            GROUP BY artist
            ORDER BY total_ms DESC
            LIMIT 10
            """,
            (start, end),
        ).fetchall()

        # Canción más escuchada (por plays completados)
        most_played = conn.execute(
            """
            SELECT path, title, artist, COUNT(*) AS completed_plays
            FROM music_plays
            WHERE started_at >= ? AND started_at < ? AND completed = 1
            GROUP BY path, title, artist
            ORDER BY completed_plays DESC
            LIMIT 1
            """,
            (start, end),
        ).fetchone()

    def _fmt_ms(ms: int) -> str:
        h = ms // 3_600_000
        m = (ms % 3_600_000) // 60_000
        s = (ms % 60_000) // 1_000
        if h:
            return f"{h}h {m}m {s}s"
        if m:
            return f"{m}m {s}s"
        return f"{s}s"

    return {
        "period": period,
        "total_listened_ms": total_ms,
        "total_listened_human": _fmt_ms(total_ms),
        "most_played": dict(most_played) if most_played else None,
        "top_tracks": [dict(r) for r in top_tracks],
        "top_artists": [dict(r) for r in top_artists],
    }


# ---------------------------------------------------------------------------
# API: music_preferences
# ---------------------------------------------------------------------------
def update_preference_on_play(path: str, title: str = None, artist: str = None) -> None:
    """Incrementa play_count y actualiza last_played_at."""
    now = _now_utc_ms()
    with _tx() as conn:
        conn.execute(
            """
            INSERT INTO music_preferences (path, title, artist, play_count, skip_count, favorite, last_played_at, updated_at)
            VALUES (?, ?, ?, 1, 0, 0, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                play_count = play_count + 1,
                last_played_at = excluded.last_played_at,
                updated_at = excluded.updated_at,
                title = COALESCE(excluded.title, title),
                artist = COALESCE(excluded.artist, artist)
            """,
            (path, title, artist, now, now),
        )


def update_preference_on_skip(path: str, title: str = None, artist: str = None) -> None:
    """Incrementa skip_count y actualiza title/artist si se proveen."""
    now = _now_utc_ms()
    with _tx() as conn:
        conn.execute(
            """
            INSERT INTO music_preferences (path, title, artist, play_count, skip_count, favorite, last_played_at, updated_at)
            VALUES (?, ?, ?, 0, 1, 0, NULL, ?)
            ON CONFLICT(path) DO UPDATE SET
                skip_count = skip_count + 1,
                updated_at = excluded.updated_at,
                title = COALESCE(excluded.title, title),
                artist = COALESCE(excluded.artist, artist)
            """,
            (path, title or '', artist or '', now),
        )


def toggle_favorite(path: str, favorite: bool) -> None:
    """Marca/desmarca favorito."""
    now = _now_utc_ms()
    with _tx() as conn:
        conn.execute(
            """
            INSERT INTO music_preferences (path, title, artist, play_count, skip_count, favorite, last_played_at, updated_at)
            VALUES (?, '', '', 0, 0, ?, NULL, ?)
            ON CONFLICT(path) DO UPDATE SET
                favorite = excluded.favorite,
                updated_at = excluded.updated_at
            """,
            (path, 1 if favorite else 0, now),
        )


def get_favorites(limit: int = 50) -> List[Dict[str, Any]]:
    """Lista de favoritos ordenados por última reproducción."""
    with _tx() as conn:
        rows = conn.execute(
            """
            SELECT path, title, artist, play_count, skip_count, favorite, last_played_at
            FROM music_preferences
            WHERE favorite = 1
            ORDER BY (last_played_at IS NULL), last_played_at DESC, play_count DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def score_tracks_for_favorite_play() -> List[Dict[str, Any]]:
    """Calcula score = play_count * 2 + favorite * 10 - skip_count * 3 + noise.

    Devuelve lista ordenada por score descendente con algo de aleatoriedad controlada.
    """
    import random

    with _tx() as conn:
        rows = conn.execute(
            """
            SELECT path, title, artist, play_count, skip_count, favorite, last_played_at
            FROM music_preferences
            WHERE play_count > 0 OR favorite = 1
            """
        ).fetchall()

    scored = []
    for r in rows:
        d = dict(r)
        base = d["play_count"] * 2 + (10 if d["favorite"] else 0) - d["skip_count"] * 3
        # Ruido pequeño para variedad (±1.5)
        noise = random.uniform(-1.5, 1.5)
        # Penalizar si se reprodujo muy recientemente (última hora)
        if d["last_played_at"] and (_now_utc_ms() - d["last_played_at"]) < 3_600_000:
            base -= 5
        d["score"] = base + noise
        scored.append(d)

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored


# ---------------------------------------------------------------------------
# API: agenda_items
# ---------------------------------------------------------------------------
def _parse_relative_date(text: str) -> Optional[int]:
    """Convierte 'hoy', 'mañana', 'lunes', 'esta semana', etc. a epoch ms UTC (medianoche Lima)."""
    text = (text or "").strip().lower()
    if not text:
        return None
    now = _lima_now()

    # Palabras clave
    if text in ("hoy", "today"):
        return _lima_midnight_utc_ms(now)
    if text in ("mañana", "manana", "tomorrow"):
        return _lima_midnight_utc_ms(now + timedelta(days=1))
    if text in ("pasado mañana", "pasado manana", "overmorrow"):
        return _lima_midnight_utc_ms(now + timedelta(days=2))

    # Días de la semana (español)
    weekdays = {
        "lunes": 0, "martes": 1, "miércoles": 2, "miercoles": 2,
        "jueves": 3, "viernes": 4, "sábado": 5, "sabado": 5,
        "domingo": 6,
    }
    for name, wd in weekdays.items():
        if text == name or text.startswith(name + " "):
            days_ahead = (wd - now.weekday()) % 7
            if days_ahead == 0:
                days_ahead = 7  # próximo lunes, no hoy
            target = now + timedelta(days=days_ahead)
            return _lima_midnight_utc_ms(target)

    # "esta semana" -> lunes de esta semana
    if text in ("esta semana", "this week"):
        monday = now - timedelta(days=now.weekday())
        return _lima_midnight_utc_ms(monday)

    # "próxima semana" / "proxima semana" -> lunes de la semana que viene
    if text in ("próxima semana", "proxima semana", "next week"):
        monday = now - timedelta(days=now.weekday()) + timedelta(weeks=1)
        return _lima_midnight_utc_ms(monday)

    # Intentar parsear ISO YYYY-MM-DD
    try:
        dt = datetime.strptime(text, "%Y-%m-%d")
        return _lima_midnight_utc_ms(dt)
    except ValueError:
        pass

    # Intentar DD/MM/YYYY o DD-MM-YYYY
    for fmt in ("%d/%m/%Y", "%d-%m-%Y"):
        try:
            dt = datetime.strptime(text, fmt)
            return _lima_midnight_utc_ms(dt)
        except ValueError:
            pass

    return None


def agenda_add(text: str, due: str = None) -> Dict[str, Any]:
    """Añade un pendiente. `due` puede ser relativo ('mañana', 'lunes', '2025-12-25')."""
    due_ts = _parse_relative_date(due) if due else None
    now = _now_utc_ms()
    with _tx() as conn:
        cur = conn.execute(
            "INSERT INTO agenda_items (text, due_ts, completed, created_at) VALUES (?, ?, 0, ?)",
            (text, due_ts, now),
        )
        return {"ok": True, "data": {"id": cur.lastrowid, "text": text, "due_ts": due_ts}, "error": None}


def agenda_list(include_completed: bool = False, due_before: str = None) -> Dict[str, Any]:
    """Lista pendientes. `due_before` filtra items con fecha <= ese día (relativo o ISO)."""
    where = ["completed = 0"] if not include_completed else []
    params = []
    if due_before:
        ts = _parse_relative_date(due_before)
        if ts:
            where.append("due_ts IS NOT NULL AND due_ts <= ?")
            params.append(ts)
    where_sql = "WHERE " + " AND ".join(where) if where else ""
    with _tx() as conn:
        rows = conn.execute(
            f"SELECT id, text, due_ts, completed, created_at, completed_at FROM agenda_items {where_sql} ORDER BY (due_ts IS NULL), due_ts, created_at",
            params,
        ).fetchall()
    return {"ok": True, "data": [dict(r) for r in rows], "error": None}


def agenda_complete(item_id: int) -> Dict[str, Any]:
    """Marca un pendiente como completado."""
    now = _now_utc_ms()
    with _tx() as conn:
        cur = conn.execute(
            "UPDATE agenda_items SET completed = 1, completed_at = ? WHERE id = ? AND completed = 0",
            (now, item_id),
        )
        if cur.rowcount == 0:
            return {"ok": False, "data": None, "error": "No encontrado o ya completado"}
    return {"ok": True, "data": {"id": item_id}, "error": None}


def agenda_delete(item_id: int) -> Dict[str, Any]:
    """Elimina un pendiente."""
    with _tx() as conn:
        cur = conn.execute("DELETE FROM agenda_items WHERE id = ?", (item_id,))
        if cur.rowcount == 0:
            return {"ok": False, "data": None, "error": "No encontrado"}
    return {"ok": True, "data": {"id": item_id}, "error": None}


# ---------------------------------------------------------------------------
# Inicialización automática al importar
# ---------------------------------------------------------------------------
init_db()