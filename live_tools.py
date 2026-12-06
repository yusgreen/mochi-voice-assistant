"""Fase 3: puente entre TOOL_REGISTRY y Gemini Live.

No importa nada de `live_session.py` ni de `live_spike.py`: solo necesita un
callable para devolver el resultado al servidor.

    bridge = LiveToolBridge(session.send_tool_result)
    ...
    on_tool_call=bridge.on_tool_call

Cada llamada se ejecuta en un hilo propio para no bloquear el hilo de audio
del SDK. Las tools sensibles (`agent.is_sensitive_call`) no se ejecutan: se
guarda la accion con un `confirm_token` de un solo uso (TTL 60 s) y el modelo
debe pedir confirmacion al usuario. Cuando el usuario dice "si", el modelo
llama a la tool sintetica `confirm_action` con ese token.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from typing import Any, Callable, Optional

import agent
import llm
from tools import TOOL_REGISTRY

logger = logging.getLogger(__name__)

CONFIRM_TOOL = "confirm_action"
DEFAULT_CONFIRM_TTL = 60.0
DEFAULT_MAX_RESULT_CHARS = 600

_CONFIRM_DECLARATION = {
    "name": CONFIRM_TOOL,
    "description": (
        "Ejecuta la accion sensible pendiente descrita por el token. Usala SOLO "
        "despues de que el usuario confirme oralmente (por ejemplo 'si', "
        "adelante', 'confirmo'). No inventes tokens."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "token": {
                "type": "STRING",
                "description": "Token devuelto por la tool sensible que quedo pendiente.",
            }
        },
        "required": ["token"],
    },
}


def tool_declarations(include_confirm: bool = True) -> list:
    """Declaraciones Gemini a partir del registro real (53 tools)."""
    declarations = llm.tools_to_gemini(TOOL_REGISTRY)
    if include_confirm:
        declarations.append(dict(_CONFIRM_DECLARATION))
    return declarations


class LiveToolBridge:
    """Despacha Function Calls del modelo hacia las tools locales."""

    def __init__(
        self,
        send_tool_result: Callable[[str, str, Any], Any],
        *,
        confirm_ttl: float = DEFAULT_CONFIRM_TTL,
        max_result_chars: int = DEFAULT_MAX_RESULT_CHARS,
        execute_fn: Optional[Callable[[str, dict, Any], dict]] = None,
        include_confirm: bool = True,
        log: Callable[[str], None] = print,
    ):
        self._send = send_tool_result
        self.confirm_ttl = float(confirm_ttl)
        self.max_result_chars = int(max_result_chars)
        self._execute_fn = execute_fn or agent.execute_tool
        self._log = log
        self._lock = threading.Lock()
        self._pending: dict[str, dict] = {}
        self._closed = threading.Event()
        self.declarations = tool_declarations(include_confirm=include_confirm)
        # Serializar acciones de navegador: varias browser_action concurrentes
        # sobre CDP pueden pisarse o abrir pestañas duplicadas.
        self._browser_lock = threading.Lock()

    # ------------------------------------------------------------------
    # API para LiveSession / spike
    # ------------------------------------------------------------------
    def on_tool_call(self, name: str, args: dict, call_id: str = "") -> None:
        """Callback de LiveSession: nunca bloquea el hilo de audio."""
        args = dict(args or {})
        threading.Thread(
            target=self._dispatch_guarded,
            args=(str(name or ""), args, call_id),
            name=f"live-tool-{name or 'unknown'}",
            daemon=True,
        ).start()

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            self._pending.clear()

    @property
    def pending_count(self) -> int:
        with self._lock:
            self._purge_expired_locked()
            return len(self._pending)

    # ------------------------------------------------------------------
    # Interno
    # ------------------------------------------------------------------
    def _dispatch_guarded(self, name: str, args: dict, call_id: str) -> None:
        try:
            self._dispatch(name, args, call_id)
        except Exception as exc:  # nunca dejar al modelo sin respuesta
            logger.exception("Tool Live %s fallo", name)
            self._reply(call_id, name, {"ok": False, "error": f"Error en {name}: {exc}"})

    def _dispatch(self, name: str, args: dict, call_id: str) -> None:
        if self._closed.is_set():
            return

        if name == CONFIRM_TOOL:
            self._reply(call_id, name, self._resolve_token(args.get("token")))
            return

        if name not in TOOL_REGISTRY:
            self._reply(
                call_id,
                name,
                {"ok": False, "error": f"Tool desconocida: {name}"},
            )
            return

        if agent.is_sensitive_call(name, args):
            token = self._park_sensitive(name, args)
            self._reply(
                call_id,
                name,
                {
                    "ok": False,
                    "needs_confirmation": True,
                    "confirm_token": token,
                    "message": (
                        f"La accion '{name}' es sensible. Confirma oralmente "
                        f"('si', 'adelante') y llamare a confirm_action con "
                        f"este token: {token}"
                    ),
                },
            )
            return

        if name == "browser_action":
            # Serializar navegador: varias browser_action concurrentes sobre
            # CDP pueden abrir pestañas duplicadas o pisarse el foco.
            with self._browser_lock:
                result = self._execute(name, args, None)
        else:
            result = self._execute(name, args, None)
        # Compactar resultados de youtube_search antes de recortar.
        if name == "youtube_search" and isinstance(result, dict) and result.get("ok"):
            result = self._compact_youtube_results(result)
        self._reply(call_id, name, result)

    def _execute(self, name: str, args: dict, confirm_fn) -> dict:
        try:
            result = self._execute_fn(name, args, confirm_fn)
        except Exception as exc:
            logger.exception("Error ejecutando %s", name)
            result = {"ok": False, "data": None, "error": f"Error ejecutando {name}: {exc}"}
        if not isinstance(result, dict):
            result = {"ok": True, "data": result}
        return self._shrink(result)

    # -- confirmaciones -------------------------------------------------
    def _park_sensitive(self, name: str, args: dict) -> str:
        token = uuid.uuid4().hex[:12]
        with self._lock:
            self._purge_expired_locked()
            self._pending[token] = {
                "name": name,
                "args": dict(args),
                "expires": time.monotonic() + self.confirm_ttl,
            }
        self._safe_log(f"[CONFIRM] pendiente {name} token={token} ttl={self.confirm_ttl:.0f}s")
        return token

    def _resolve_token(self, token: Any) -> dict:
        token = str(token or "").strip()
        with self._lock:
            self._purge_expired_locked()
            entry = self._pending.pop(token, None)
        if entry is None:
            return {
                "ok": False,
                "error": "Token invalido, caducado o ya utilizado. Vuelve a pedir la accion.",
            }
        name = entry["name"]
        args = entry["args"]
        self._safe_log(f"[CONFIRM] confirmado {name} token={token}")
        return self._execute(name, args, lambda _prompt: True)

    def _purge_expired_locked(self) -> None:
        now = time.monotonic()
        expired = [tok for tok, item in self._pending.items() if item["expires"] <= now]
        for tok in expired:
            self._pending.pop(tok, None)

    # -- salida ---------------------------------------------------------
    def _reply(self, call_id: str, name: str, payload: Any) -> None:
        if self._closed.is_set():
            return
        if not isinstance(payload, (dict, list)):
            payload = {"ok": True, "data": payload}
        self._safe_log(f"[TOOL<-] {name} ok={payload.get('ok') if isinstance(payload, dict) else '?'}")
        try:
            self._send(call_id, name, payload)
        except Exception:
            logger.exception("No pude enviar el resultado de %s", name)

    def _compact_youtube_results(self, result: dict) -> dict:
        """Reduce youtube_search a campos clave: titulo, canal, url/id."""
        data = result.get("data")
        if not isinstance(data, list):
            return result
        compact = []
        for item in data[:3]:
            if isinstance(item, dict):
                compact.append({
                    "title": item.get("title") or item.get("titulo") or "",
                    "channel": item.get("channel") or item.get("canal") or item.get("author") or "",
                    "url": item.get("url") or item.get("video_url") or "",
                    "video_id": item.get("video_id") or item.get("id") or "",
                })
        return {**result, "data": compact}

    def _shrink(self, result: dict) -> dict:
        """Recorta respuestas largas (listados, busquedas) sin romper el JSON."""
        limit = self.max_result_chars
        try:
            dumped = json.dumps(result, ensure_ascii=False, default=str)
        except Exception:
            return {"ok": bool(result.get("ok")), "data": str(result)[:limit]}
        if len(dumped) <= limit:
            return result

        meta = {k: v for k, v in result.items() if k != "data"}
        data = result.get("data")
        if isinstance(data, list):
            kept = []
            for item in data:
                trial = {**meta, "data": kept + [item]}
                if len(json.dumps(trial, ensure_ascii=False, default=str)) > limit - 120:
                    break
                kept.append(item)
            meta["data"] = kept
            meta["truncated"] = True
            meta["total_items"] = len(data)
            meta["note"] = f"Mostrando {len(kept)} de {len(data)} elementos."
            return meta

        snippet = dumped[: max(0, limit - 100)]
        meta["data"] = data if data is not None else snippet
        meta["truncated"] = True
        meta["note"] = "Respuesta recortada."
        try:
            if len(json.dumps(meta, ensure_ascii=False, default=str)) > limit:
                meta["data"] = snippet
        except Exception:
            meta["data"] = snippet
        return meta

    def _safe_log(self, text: str) -> None:
        try:
            self._log(text)
        except Exception:
            pass
