"""Configuración centralizada del proyecto."""
import json
import logging
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
WORKSPACE_DIR = ROOT / "workspace"
LOGS_DIR = ROOT / "logs"
LOG_FILE = LOGS_DIR / "app.log"

APPS_JSON = DATA_DIR / "apps.json"
# DEPRECATED: usar get_config_path(). Mantenido por compatibilidad, no para lógica nueva.
CONFIG_FILE = DATA_DIR / "config.json"
MEMORY_JSON = DATA_DIR / "memory.json"

_config_file_override = None


def get_config_path() -> Path:
    """Ruta efectiva de config.json. Override inyectable para tests."""
    if _config_file_override is not None:
        return Path(_config_file_override)
    return DATA_DIR / "config.json"


def set_config_path_override(path) -> None:
    """Tests: inyecta ruta alternativa para config.json. None = reset."""
    global _config_file_override
    _config_file_override = Path(path) if path is not None else None


load_dotenv(ROOT / ".env")

HISTORY_WINDOW = 20
MAX_ITERATIONS = 5

OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL_DEFAULT = "qwen2.5:3b"

DEFAULTS = {
    "llm_provider": "nvidia",
    "history_window": HISTORY_WINDOW,
    "max_tool_iterations": MAX_ITERATIONS,
    "voice_enabled": False,
    "stt_fallback_mode": "cloud_only",
    "stt_local_model": "tiny",
    "stt_local_device": "cpu",
    "fast_paths": True,
    "echo_filter": False,
    "echo_window_s": 2.0,
    "continuous_tts": True,
}

DEFAULTS.update({
    "llm_provider": "nvidia",
    "ollama_model": OLLAMA_MODEL_DEFAULT,
    "ollama_enable_tools": False,
    "ollama_timeout": 60,
})

_logging_initialized = False
_COERCE_FAILED = object()


def _ensure_dirs() -> None:
    for d in (DATA_DIR, WORKSPACE_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _coerce(key, value):
    """Convierte value al tipo del default si key está en DEFAULTS."""
    if key not in DEFAULTS:
        return value
    target_type = type(DEFAULTS[key])
    log = logging.getLogger(__name__)
    if target_type is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            low = value.strip().lower()
            if low in {"true", "1", "yes", "y", "on"}:
                return True
            if low in {"false", "0", "no", "n", "off", ""}:
                return False
        try:
            return bool(value)
        except (ValueError, TypeError):
            log.warning("No se pudo convertir %r a bool para %s; usando default.", value, key)
            return _COERCE_FAILED
    try:
        return target_type(value)
    except (ValueError, TypeError):
        log.warning(
            "No se pudo convertir %r a %s para %s; usando default.",
            value, target_type.__name__, key,
        )
        return _COERCE_FAILED


def setup_logging() -> None:
    """Inicializa logging una sola vez (idempotente). Solo consola en v1."""
    global _logging_initialized
    if _logging_initialized:
        return
    _ensure_dirs()
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(level)
    if not root.handlers:
        root.addHandler(handler)
    _logging_initialized = True
    # TODO(#v2): añadir FileHandler(LOG_FILE) para log a fichero.


def get_pref(key: str, default=None):
    _ensure_dirs()
    # Precedencia: variables de entorno > data/config.json > DEFAULTS
    env_keys = [key.upper()]
    if key == "max_tool_iterations":
        env_keys.append("MAX_ITERATIONS")
    for env_key in env_keys:
        env_val = os.environ.get(env_key)
        if env_val is not None:
            coerced = _coerce(key, env_val)
            if coerced is not _COERCE_FAILED:
                return coerced
    config_path = get_config_path()
    if config_path.exists():
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
            if key in data:
                coerced = _coerce(key, data[key])
                if coerced is not _COERCE_FAILED:
                    return coerced
        except (json.JSONDecodeError, OSError):
            pass
    return DEFAULTS.get(key, default)


def set_pref(key: str, value) -> None:
    _ensure_dirs()
    config_path = get_config_path()
    data = {}
    if config_path.exists():
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            data = {}
    data[key] = value
    config_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def get_env(key: str, default=None):
    return os.environ.get(key, default)


_ensure_dirs()