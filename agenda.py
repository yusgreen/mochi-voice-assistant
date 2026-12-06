"""Calendario y pendientes (agenda) con fechas en zona horaria America/Lima.

Herramientas:
- agenda_add(text, due?) -> añade pendiente (due: 'hoy', 'mañana', 'lunes', '2025-12-25', etc.)
- agenda_list(include_completed?, due_before?) -> lista pendientes
- agenda_complete(id) -> marca completado
- agenda_delete(id) -> elimina
"""
import db


def agenda_add(text: str, due: str = None) -> dict:
    return db.agenda_add(text, due)


def agenda_list(include_completed: bool = False, due_before: str = None) -> dict:
    return db.agenda_list(include_completed, due_before)


def agenda_complete(item_id: int) -> dict:
    return db.agenda_complete(item_id)


def agenda_delete(item_id: int) -> dict:
    return db.agenda_delete(item_id)