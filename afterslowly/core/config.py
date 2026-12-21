"""Instance-directory-aware configuration and live-tunable thresholds for After Slowly.

Configuration precedence (highest to lowest):
1. Explicit keyword arguments passed to ``AppConfig(...)``.
2. Explicit environment variables (``DUPLEX_*``, e.g. ``DUPLEX_TTS_SPEED``,
   ``DUPLEX_THRESHOLDS__BARGE_IN_THRESHOLD``, ``DUPLEX_CONFIG_FILE``).
3. Sibling ``.env`` variables in the instance directory (loaded via
   ``os.environ.setdefault``; never overwrites explicit environment variables).
4. Persisted JSON config file:
   explicit path / ``DUPLEX_CONFIG_FILE`` > ``./config.json`` > read-only legacy
   fallback ``~/.config/duplex-voice/config.json``.
5. Model defaults on ``AppConfig`` and ``DuplexThresholds``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

logger = logging.getLogger(__name__)

CONFIG_SCHEMA_VERSION = 2
RESTART_REQUEST_FILENAME = ".restart-request.json"
_TTS_SPEED_MIN = 0.6
_TTS_SPEED_MAX = 2.0
_CONFIG_SAVE_LOCK = threading.Lock()

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INLINE_COMMENT_RE = re.compile(r"\s+#")

_FORBIDDEN_SECRET_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "secret",
        "secret_key",
        "token",
        "access_token",
        "auth_token",
        "bearer_token",
        "password",
    }
)

_AGENT_PLUGIN_ALIASES: dict[str, str] = {
    "openai": "openai-compatible",
    "openai_compat": "openai-compatible",
    "openai-compat": "openai-compatible",
    "openai_compatible": "openai-compatible",
    "openai-compatible": "openai-compatible",
    "ollama": "openai-compatible",
    "lmstudio": "openai-compatible",
    "lm-studio": "openai-compatible",
    "lm_studio": "openai-compatible",
    "deepseek": "openai-compatible",
    "groq": "openai-compatible",
    "vllm": "openai-compatible",
    "openrouter": "openai-compatible",
}


def _legacy_xdg_config_file() -> Path:
    """Return the legacy v2 XDG config path (read-only migration fallback)."""
    xdg_home = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg_home).expanduser() if xdg_home else (Path.home() / ".config")
    return base / "duplex-voice" / "config.json"


LEGACY_XDG_CONFIG_FILE = _legacy_xdg_config_file()


def resolve_active_instance_file() -> Path:
    """Return the active-instance pointer file path.

    Resolution order:
    1. ``AFTERSLOWLY_ACTIVE_INSTANCE_FILE`` environment variable (for tests/overrides).
    2. ``$XDG_CONFIG_HOME/afterslowly/active-instance`` if ``XDG_CONFIG_HOME`` is set.
    3. ``~/.config/afterslowly/active-instance``.
    """
    override = os.environ.get("AFTERSLOWLY_ACTIVE_INSTANCE_FILE", "").strip()
    if override:
        return Path(override).expanduser()
    xdg_home = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg_home).expanduser() if xdg_home else (Path.home() / ".config")
    return base / "afterslowly" / "active-instance"


def read_active_instance(pointer_file: Path | str | None = None) -> Path | None:
    """Read the single-line UTF-8 active instance directory path, if present."""
    target = (
        Path(pointer_file).expanduser()
        if pointer_file is not None
        else resolve_active_instance_file()
    )
    if not target.is_file():
        return None
    try:
        raw = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("active_instance_read_failed path=%s error=%s", target, exc)
        return None
    for line in raw.splitlines():
        cleaned = line.strip()
        if cleaned:
            return Path(cleaned).expanduser()
    return None


def write_active_instance(
    instance_dir: Path | str,
    *,
    pointer_file: Path | str | None = None,
) -> Path:
    """Atomically write ``<resolved_instance_dir>\\n`` to the active-instance pointer file."""
    target = (
        Path(pointer_file).expanduser()
        if pointer_file is not None
        else resolve_active_instance_file()
    )
    resolved_dir = Path(instance_dir).expanduser().resolve()
    payload = f"{resolved_dir}\n"

    with _CONFIG_SAVE_LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        except Exception:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise

    logger.debug("active_instance_written pointer=%s instance=%s", target, resolved_dir)
    return target


def sanitize_restart_announce(raw: str | None, *, max_len: int = 200) -> str | None:
    """Normalize an optional one-shot post-restart TTS announcement phrase."""
    if not isinstance(raw, str):
        return None
    cleaned = " ".join(raw.split()).strip()
    if not cleaned:
        return None
    return cleaned[:max_len].rstrip()


def write_restart_request(
    logs_dir: Path | str,
    *,
    reason: str = "config_updated",
    source: str = "cli_self_restart",
    announce: str | None = None,
) -> Path:
    """Atomically write ``<logs_dir>/.restart-request.json`` using the shared v1 schema."""
    target_dir = Path(logs_dir).expanduser().resolve()
    target = target_dir / RESTART_REQUEST_FILENAME
    payload: dict[str, Any] = {
        "version": 1,
        "requested_at": time.time(),
        "reason": str(reason or "config_updated"),
        "source": str(source or "cli_self_restart"),
    }
    cleaned_announce = sanitize_restart_announce(announce)
    if cleaned_announce is not None:
        payload["announce"] = cleaned_announce
    serialized = json.dumps(payload, ensure_ascii=False) + "\n"

    with _CONFIG_SAVE_LOCK:
        target_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target_dir),
            prefix=f".{target.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        except Exception:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise

    return target


def read_restart_request(path: Path | str) -> dict[str, Any] | None:
    """Safely read a ``.restart-request.json`` payload, returning ``None`` on error."""
    target = Path(path).expanduser()
    if not target.is_file():
        return None
    try:
        parsed = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def find_raw_secrets(obj: Any, prefix: str = "") -> list[str]:
    """Recursively return dotted paths of forbidden raw secret keys with non-empty values."""
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            path = f"{prefix}.{key_str}" if prefix else key_str
            if key_str.strip().lower() in _FORBIDDEN_SECRET_KEYS and v not in (None, ""):
                found.append(path)
            elif isinstance(v, (dict, list)):
                found.extend(find_raw_secrets(v, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                found.extend(find_raw_secrets(item, f"{prefix}[{idx}]"))
    return found


def validate_config_file(config_path: Path | str) -> tuple[bool, list[str]]:
    """Validate an existing ``config.json`` strictly (JSON syntax, schema, zero raw secrets)."""
    resolved = Path(config_path).expanduser()
    if not resolved.exists():
        return True, []
    try:
        raw_text = resolved.read_text(encoding="utf-8")
        raw = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, [f"Invalid JSON in {resolved}: {exc}"]

    if not isinstance(raw, dict):
        return False, [f"Root of {resolved} must be a JSON object, got {type(raw).__name__}."]

    errors: list[str] = []
    secret_paths = find_raw_secrets(raw)
    if secret_paths:
        errors.append(
            f"Raw secret keys are forbidden in config.json ({', '.join(secret_paths)}); move secrets to ./.env."
        )

    if "tts_speed" in raw and raw["tts_speed"] is not None:
        val = raw["tts_speed"]
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(float(val))
            or not (_TTS_SPEED_MIN <= float(val) <= _TTS_SPEED_MAX)
        ):
            errors.append(f"Invalid tts_speed {val!r}: expected float in [0.6, 2.0].")

    if "reconnect_greeting" in raw and raw["reconnect_greeting"] is not None:
        if not isinstance(raw["reconnect_greeting"], bool):
            errors.append(
                f"Invalid reconnect_greeting {raw['reconnect_greeting']!r}: expected boolean."
            )

    if "reconnect_greeting_text" in raw and raw["reconnect_greeting_text"] is not None:
        if not isinstance(raw["reconnect_greeting_text"], str):
            errors.append("Invalid reconnect_greeting_text: expected string or null.")

    for section, model_cls in (
        ("thresholds", DuplexThresholds),
        ("coordinator_agent", CoordinatorAgentConfig),
        ("worker_agent", WorkerAgentConfig),
        ("backends", BackendsConfig),
    ):
        if section in raw and raw[section] is not None:
            if not isinstance(raw[section], dict):
                errors.append(f"Section {section!r} must be a JSON object.")
                continue
            try:
                model_cls.model_validate(raw[section])
            except ValidationError as exc:
                errors.append(f"Invalid {section}: {exc.errors()[0].get('msg', str(exc))}")

    return (len(errors) == 0), errors


def normalize_agent_plugin_id(
    raw: str | None,
    *,
    default: str = "openai-compatible",
) -> str:
    """Normalize shorthand agent plugin identifiers while preserving ``module:Class`` specs."""
    text = (raw or "").strip()
    if not text:
        return default
    if ":" in text:
        return text
    lowered = text.lower()
    return _AGENT_PLUGIN_ALIASES.get(lowered, lowered)


def _strip_secret_keys(mapping: dict[str, Any]) -> dict[str, Any]:
    """Return a copy recursively excluding raw secret keys so secrets never reach config.json."""
    cleaned: dict[str, Any] = {}
    for key, value in mapping.items():
        key_str = str(key)
        if key_str.strip().lower() in _FORBIDDEN_SECRET_KEYS:
            continue
        if isinstance(value, dict):
            cleaned[key_str] = _strip_secret_keys(value)
        else:
            cleaned[key_str] = value
    return cleaned


def _parse_dotenv_line(line: str) -> tuple[str, str] | None:
    """Parse a single ``KEY=VALUE`` line from a ``.env`` file (pure stdlib)."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export ") or stripped.startswith("export\t"):
        stripped = stripped[6:].lstrip()
    if "=" not in stripped:
        return None

    key_part, raw_val = stripped.split("=", 1)
    key = key_part.strip()
    if not key or not _ENV_KEY_RE.match(key):
        return None

    val = raw_val.strip()
    if not val:
        return key, ""

    if val[0] == '"':
        chars: list[str] = []
        i = 1
        n = len(val)
        while i < n:
            ch = val[i]
            if ch == "\\" and i + 1 < n:
                nxt = val[i + 1]
                escape_map = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
                chars.append(escape_map.get(nxt, nxt))
                i += 2
                continue
            if ch == '"':
                break
            chars.append(ch)
            i += 1
        return key, "".join(chars)

    if val[0] == "'":
        end_idx = val.find("'", 1)
        if end_idx != -1:
            return key, val[1:end_idx]
        return key, val[1:]

    val = _INLINE_COMMENT_RE.split(val, maxsplit=1)[0].strip()
    return key, val


def resolve_config_path(
    raw: str | Path | None = None,
    *,
    cwd: Path | str | None = None,
) -> Path:
    """Resolve persisted JSON config path:

    1. Explicit ``raw`` path argument
    2. ``DUPLEX_CONFIG_FILE`` environment variable
    3. Current instance directory ``./config.json``
    """
    if raw is not None:
        text = str(raw).strip()
        if text:
            return Path(text).expanduser()
    env_raw = os.environ.get("DUPLEX_CONFIG_FILE", "").strip()
    if env_raw:
        return Path(env_raw).expanduser()
    base_dir = Path(cwd).expanduser() if cwd is not None else Path.cwd()
    return base_dir / "config.json"


def resolve_instance_dir(
    config_path: str | Path | None = None,
    *,
    cwd: Path | str | None = None,
) -> Path:
    """Resolve the After Slowly instance root directory.

    If ``config_path`` is an existing directory, returns it directly; otherwise
    resolves the active config file path and returns its parent directory.
    """
    if config_path is not None:
        text = str(config_path).strip()
        if text:
            candidate = Path(text).expanduser()
            if candidate.is_dir():
                return candidate.resolve()
            return candidate.resolve().parent
    return resolve_config_path(None, cwd=cwd).resolve().parent


def resolve_sessions_dir(
    config_path: str | Path | None = None,
    *,
    cwd: Path | str | None = None,
) -> Path:
    """Return the instance ``sessions/`` directory path."""
    return resolve_instance_dir(config_path, cwd=cwd) / "sessions"


def resolve_logs_dir(
    config_path: str | Path | None = None,
    *,
    cwd: Path | str | None = None,
) -> Path:
    """Return the instance ``logs/`` directory path."""
    return resolve_instance_dir(config_path, cwd=cwd) / "logs"


def load_dotenv_if_present(
    dotenv_path: Path | str | None = None,
    *,
    cwd: Path | str | None = None,
) -> dict[str, str]:
    """Load key=value pairs from a ``.env`` file into ``os.environ`` via ``setdefault``.

    Existing explicit environment variables are NEVER overwritten.
    Returns a mapping of keys newly populated into ``os.environ``.
    """
    if dotenv_path is None:
        target = resolve_instance_dir(cwd=cwd) / ".env"
    else:
        candidate = Path(dotenv_path).expanduser()
        target = (candidate / ".env") if candidate.is_dir() else candidate

    if not target.is_file():
        return {}

    try:
        content = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("dotenv_load_failed path=%s error=%s", target, exc)
        return {}

    loaded: dict[str, str] = {}
    for line in content.splitlines():
        parsed = _parse_dotenv_line(line)
        if parsed is None:
            continue
        key, value = parsed
        if key not in os.environ:
            os.environ.setdefault(key, value)
            loaded[key] = value

    if loaded:
        logger.debug("dotenv_loaded path=%s keys=%d", target, len(loaded))
    return loaded


def load_persisted_config(
    path: Path | str | None = None,
    *,
    cwd: Path | str | None = None,
) -> dict[str, Any]:
    """Load persisted v2 runtime config from JSON safely.

    Resolution priority:
    1. Explicit ``path`` or ``DUPLEX_CONFIG_FILE``
    2. Current instance directory ``./config.json`` (auto-loading sibling ``./.env``)
    3. Read-only legacy fallback ``~/.config/duplex-voice/config.json``

    Missing, unreadable, corrupt, or partially invalid files never raise;
    valid fields are returned and invalid/unknown keys are skipped with a warning.
    """
    explicit = (path is not None and bool(str(path).strip())) or bool(
        os.environ.get("DUPLEX_CONFIG_FILE", "").strip()
    )
    resolved = resolve_config_path(path, cwd=cwd)
    # Auto-load sibling .env from the target instance directory (never overwriting env vars).
    load_dotenv_if_present(resolved.parent / ".env")

    if not resolved.exists():
        if not explicit:
            legacy = _legacy_xdg_config_file()
            if legacy.exists():
                logger.info(
                    "config_legacy_fallback target=%s reading_legacy=%s",
                    resolved,
                    legacy,
                )
                resolved = legacy
            else:
                return {}
        else:
            return {}

    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning(
            "config_load_failed path=%s error=%s; falling back to defaults",
            resolved,
            exc,
        )
        return {}

    if not isinstance(raw, dict):
        logger.warning(
            "config_load_invalid_root path=%s type=%s; falling back to defaults",
            resolved,
            type(raw).__name__,
        )
        return {}

    result: dict[str, Any] = {}
    ignored_keys: list[str] = []
    invalid_fields: list[str] = []

    if "thresholds" in raw and raw["thresholds"] is not None:
        raw_thresholds = raw["thresholds"]
        if isinstance(raw_thresholds, dict):
            valid_thresholds: dict[str, Any] = {}
            known_fields = DuplexThresholds.model_fields
            for key, value in raw_thresholds.items():
                if key not in known_fields:
                    ignored_keys.append(str(key))
                    continue
                if value is None:
                    continue
                try:
                    validated = DuplexThresholds.model_validate({key: value})
                    valid_thresholds[key] = getattr(validated, key)
                except ValidationError:
                    invalid_fields.append(f"thresholds.{key}")
            if valid_thresholds:
                result["thresholds"] = valid_thresholds
        else:
            invalid_fields.append("thresholds")

    if "tts_speed" in raw and raw["tts_speed"] is not None:
        raw_speed = raw["tts_speed"]
        if isinstance(raw_speed, bool):
            invalid_fields.append("tts_speed")
        else:
            try:
                speed_val = float(raw_speed)
                if math.isfinite(speed_val) and _TTS_SPEED_MIN <= speed_val <= _TTS_SPEED_MAX:
                    result["tts_speed"] = round(speed_val, 3)
                else:
                    invalid_fields.append("tts_speed")
            except (TypeError, ValueError):
                invalid_fields.append("tts_speed")

    if "reconnect_greeting" in raw and raw["reconnect_greeting"] is not None:
        if isinstance(raw["reconnect_greeting"], bool):
            result["reconnect_greeting"] = raw["reconnect_greeting"]
        else:
            invalid_fields.append("reconnect_greeting")

    if "reconnect_greeting_text" in raw:
        raw_greeting = raw["reconnect_greeting_text"]
        if raw_greeting is None:
            result["reconnect_greeting_text"] = None
        elif isinstance(raw_greeting, str):
            cleaned_greeting = raw_greeting.strip()
            result["reconnect_greeting_text"] = cleaned_greeting or None
        else:
            invalid_fields.append("reconnect_greeting_text")

    def _load_validated_submodel(
        section_name: str,
        model_cls: type[BaseModel],
    ) -> None:
        if section_name not in raw or raw[section_name] is None:
            return
        raw_section = raw[section_name]
        if not isinstance(raw_section, dict):
            invalid_fields.append(section_name)
            return
        valid_fields: dict[str, Any] = {}
        known_fields = model_cls.model_fields
        for key, value in raw_section.items():
            if key not in known_fields:
                ignored_keys.append(f"{section_name}.{key}")
                continue
            if value is None and known_fields[key].default is not None:
                continue
            try:
                validated = model_cls.model_validate({key: value})
                valid_fields[key] = getattr(validated, key)
            except ValidationError:
                invalid_fields.append(f"{section_name}.{key}")
        if valid_fields:
            result[section_name] = valid_fields

    _load_validated_submodel("coordinator_agent", CoordinatorAgentConfig)
    _load_validated_submodel("worker_agent", WorkerAgentConfig)
    _load_validated_submodel("backends", BackendsConfig)

    if "verified_agent_capabilities" in raw and raw["verified_agent_capabilities"] is not None:
        raw_vcaps = raw["verified_agent_capabilities"]
        if isinstance(raw_vcaps, dict):
            result["verified_agent_capabilities"] = _strip_secret_keys(raw_vcaps)
        else:
            invalid_fields.append("verified_agent_capabilities")

    if ignored_keys or invalid_fields:
        logger.warning(
            "config_loaded_with_skipped_fields path=%s ignored_keys=%s invalid_fields=%s",
            resolved,
            ignored_keys,
            invalid_fields,
        )

    if result:
        logger.info(
            "config_loaded path=%s tts_speed=%s threshold_overrides=%d coordinator_agent=%s worker_agent=%s",
            resolved,
            result.get("tts_speed"),
            len(result.get("thresholds", {})),
            result.get("coordinator_agent", {}).get("plugin"),
            result.get("worker_agent", {}).get("plugin"),
        )

    return result


def save_persisted_config(
    path: Path | str | None,
    *,
    thresholds: DuplexThresholds,
    tts_speed: float,
    coordinator_agent: CoordinatorAgentConfig | None = None,
    worker_agent: WorkerAgentConfig | None = None,
    backends: BackendsConfig | None = None,
    verified_agent_capabilities: dict[str, Any] | None = None,
    reconnect_greeting_text: str | None = None,
) -> Path:
    """Atomically persist runtime config (thresholds, speed, dual-agent config) to JSON.

    Secrets (raw API keys/tokens/passwords) are stripped before serialization;
    only environment-variable references such as ``api_key_env`` are persisted.
    """
    resolved = resolve_config_path(path)
    payload: dict[str, Any] = {
        "version": CONFIG_SCHEMA_VERSION,
        "tts_speed": round(float(tts_speed), 3),
        "thresholds": thresholds.model_dump(),
        "updated_at": time.time(),
    }
    if coordinator_agent is not None:
        payload["coordinator_agent"] = coordinator_agent.to_persisted_dict()
    if worker_agent is not None:
        payload["worker_agent"] = worker_agent.to_persisted_dict()
    if backends is not None:
        payload["backends"] = backends.model_dump()
    if verified_agent_capabilities is not None:
        payload["verified_agent_capabilities"] = _strip_secret_keys(
            verified_agent_capabilities
        )
    if reconnect_greeting_text is not None:
        cleaned = reconnect_greeting_text.strip()
        if cleaned:
            payload["reconnect_greeting_text"] = cleaned

    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    with _CONFIG_SAVE_LOCK:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(resolved.parent),
            prefix=f".{resolved.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, resolved)
        except Exception:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise

    logger.info(
        "config_saved path=%s tts_speed=%.3f",
        resolved,
        payload["tts_speed"],
    )
    return resolved


class _PersistedConfigSettingsSource(PydanticBaseSettingsSource):
    """Settings source loading persisted JSON config below init/env and above defaults."""

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        raw_path = self.current_state.get("config_file")
        return load_persisted_config(raw_path)


class _LegacyEnvSettingsSource(PydanticBaseSettingsSource):
    """Map legacy flat env vars (e.g. ``DUPLEX_AGENT_BACKEND``) into structured config."""

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        legacy_backend = os.environ.get("DUPLEX_AGENT_BACKEND", "").strip()
        if (
            legacy_backend
            and not os.environ.get("DUPLEX_COORDINATOR_AGENT__PLUGIN", "").strip()
        ):
            return {
                "coordinator_agent": {
                    "plugin": normalize_agent_plugin_id(legacy_backend),
                }
            }
        return {}


class CoordinatorAgentConfig(BaseModel):
    """Configuration for the real-time voice dialogue (coordinator) agent."""

    model_config = ConfigDict(extra="ignore")

    plugin: str = Field(
        default="openai-compatible",
        description="Plugin ID or 'module:Class' spec for the dialogue coordinator agent.",
    )
    provider: str | None = Field(
        default=None,
        description="Optional upstream provider name (e.g. 'openai', 'ollama', 'openrouter').",
    )
    model: str | None = Field(
        default=None,
        description="Optional model identifier override for the coordinator agent.",
    )
    base_url: str | None = Field(
        default=None,
        description="Optional HTTP API base URL (e.g. 'https://api.openai.com/v1').",
    )
    api_key_env: str | None = Field(
        default=None,
        description="Environment variable name holding the API key (raw secrets are never persisted).",
    )
    options: list[str] = Field(
        default_factory=list,
        description="Adapter-specific key=value model options.",
    )
    extra: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional non-secret adapter-specific configuration options.",
    )

    @field_validator("plugin", mode="before")
    @classmethod
    def _validate_plugin(cls, value: Any) -> str:
        return normalize_agent_plugin_id(str(value) if value is not None else None)

    @field_validator("provider", "model", "base_url", "api_key_env", mode="before")
    @classmethod
    def _clean_optional_str(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @field_validator("extra", mode="before")
    @classmethod
    def _sanitize_extra(cls, value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("extra must be a mapping")
        return _strip_secret_keys(value)

    def to_persisted_dict(self) -> dict[str, Any]:
        data = self.model_dump()
        data["extra"] = _strip_secret_keys(data.get("extra") or {})
        return data

    def to_plugin_config(self) -> dict[str, Any]:
        """Build kwargs/config dict passed to ``PluginRegistry.create('agent', ...)``."""
        cfg: dict[str, Any] = dict(self.extra)
        if self.provider is not None:
            cfg["provider"] = self.provider
        if self.model is not None:
            cfg["model"] = self.model
        if self.base_url is not None:
            cfg["base_url"] = self.base_url
        if self.api_key_env is not None:
            cfg["api_key_env"] = self.api_key_env
        if self.options:
            cfg["options"] = list(self.options)
        return cfg


class WorkerAgentConfig(BaseModel):
    """Explicit configuration for the optional asynchronous background worker agent."""

    model_config = ConfigDict(extra="ignore")

    enabled: bool = Field(
        default=False,
        description="Whether background worker delegation is enabled.",
    )
    mode: Literal["async_delegate", "inline", "disabled"] = Field(
        default="disabled",
        description="Heavy-task execution mode: 'async_delegate', 'inline', or 'disabled'.",
    )
    plugin: str = Field(
        default="none",
        description="Worker plugin ID or 'connectors.xxx:Class' spec (or 'none').",
    )
    provider: str | None = Field(
        default=None,
        description="Optional provider target for delegated background worker tasks.",
    )
    model: str | None = Field(
        default=None,
        description="Optional model target for delegated background worker tasks.",
    )
    options: list[str] = Field(
        default_factory=list,
        description="Optional worker-specific model options.",
    )
    isolation: str | None = Field(
        default=None,
        description="Optional workspace isolation mode for delegated tasks (e.g. 'worktree').",
    )
    extra: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional non-secret worker configuration options.",
    )

    @field_validator("plugin", mode="before")
    @classmethod
    def _validate_plugin(cls, value: Any) -> str:
        text = (str(value) if value is not None else "").strip()
        if not text:
            return "none"
        if ":" in text:
            return text
        return _AGENT_PLUGIN_ALIASES.get(text.lower(), text.lower())

    @field_validator("provider", "model", "isolation", mode="before")
    @classmethod
    def _clean_optional_str(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @field_validator("extra", mode="before")
    @classmethod
    def _sanitize_extra(cls, value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("extra must be a mapping")
        return _strip_secret_keys(value)

    @property
    def is_active_delegation(self) -> bool:
        return (
            bool(self.enabled)
            and self.mode == "async_delegate"
            and self.plugin != "none"
        )

    def to_persisted_dict(self) -> dict[str, Any]:
        data = self.model_dump()
        data["extra"] = _strip_secret_keys(data.get("extra") or {})
        return data

    def to_plugin_config(self) -> dict[str, Any]:
        """Build kwargs/config dict passed to ``PluginRegistry.create('worker', ...)``."""
        cfg: dict[str, Any] = dict(self.extra)
        if self.provider is not None:
            cfg["provider"] = self.provider
        if self.model is not None:
            cfg["model"] = self.model
        if self.options:
            cfg["options"] = list(self.options)
        if self.isolation is not None:
            cfg["isolation"] = self.isolation
        return cfg

    def describe_for_prompt(self) -> str | None:
        """Return a concise delegation-target summary for coordinator system prompts."""
        if not self.enabled or self.mode == "disabled" or self.plugin == "none":
            return None
        parts: list[str] = []
        if self.plugin:
            parts.append(f"harness={self.plugin}")
        if self.provider:
            parts.append(f"provider={self.provider}")
        if self.model:
            parts.append(f"model={self.model}")
        if self.options:
            parts.append(f"options={', '.join(self.options)}")
        if self.isolation:
            parts.append(f"isolation={self.isolation}")
        if not parts:
            return None
        return ", ".join(parts)


class BackendsConfig(BaseModel):
    """Plugin IDs for the audio pipeline stages (ASR, turn detector, TTS)."""

    model_config = ConfigDict(extra="ignore")

    asr: str = Field(default="qwen3-mlx", description="ASR backend plugin ID.")
    turn_detector: str = Field(
        default="qwen-jev-mlx",
        description="Turn detector backend plugin ID.",
    )
    tts: str = Field(default="qwen3-mlx", description="TTS backend plugin ID.")
    remote_url: str | None = Field(
        default=None,
        description="Optional remote inference worker base URL (DUPLEX_BACKENDS__REMOTE_URL).",
    )
    remote_timeout_s: float = Field(
        default=15.0,
        gt=0.0,
        le=300.0,
        description="HTTP timeout in seconds for remote inference worker calls.",
    )
    remote_token_env: str | None = Field(
        default=None,
        description="Optional environment variable name holding the remote worker Bearer token.",
    )

    @field_validator("asr", "turn_detector", "tts", mode="before")
    @classmethod
    def _clean_plugin(cls, value: Any) -> str:
        text = (str(value) if value is not None else "").strip()
        if not text:
            raise ValueError("backend plugin id cannot be empty")
        return text

    @field_validator("remote_url", mode="before")
    @classmethod
    def _clean_remote_url(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip().rstrip("/")
        return text or None

    @field_validator("remote_token_env", mode="before")
    @classmethod
    def _clean_remote_token_env(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None


class DuplexThresholds(BaseModel):
    """Runtime timing and detection thresholds for the full-duplex voice FSM."""

    model_config = ConfigDict(extra="ignore")

    turn_complete_threshold: float = Field(
        default=0.65,
        ge=0.05,
        le=0.99,
        description="Turn-detector turn_complete_prob required to finalize a user turn.",
    )
    turn_complete_high_threshold: float = Field(
        default=0.95,
        ge=0.05,
        le=0.99,
        description="High-confidence turn completion threshold (still requires >=1 non-speech step).",
    )
    turn_complete_confirm_steps: int = Field(
        default=2,
        ge=1,
        le=10,
        description="Consecutive steps >= turn_complete_threshold required.",
    )
    barge_in_threshold: float = Field(
        default=0.45,
        ge=0.05,
        le=0.99,
        description="Turn-detector barge_in_prob required to interrupt assistant playback.",
    )
    barge_in_high_threshold: float = Field(
        default=0.68,
        ge=0.05,
        le=0.99,
        description="Single-step high-confidence barge-in threshold (used when confirm_steps > 1).",
    )
    barge_in_confirm_steps: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Consecutive steps >= barge_in_threshold required.",
    )
    speech_start_threshold: float = Field(
        default=0.45,
        ge=0.05,
        le=0.99,
        description="Turn-detector speech_prob threshold to transition IDLE -> LISTENING.",
    )
    rms_energy_floor: float = Field(
        default=0.008,
        ge=0.0005,
        le=0.2,
        description="Minimum RMS amplitude considered active speech energy.",
    )
    min_speech_ms: int = Field(
        default=240,
        ge=80,
        le=2000,
        description="Minimum speech duration before turn-complete can trigger.",
    )
    silence_fallback_ms: int = Field(
        default=1800,
        ge=400,
        le=10000,
        description="Fallback silence duration to finalize turn if detector stays uncertain.",
    )
    barge_in_grace_ms: int = Field(
        default=100,
        ge=0,
        le=1500,
        description="Brief grace window right after entering SPEAKING to ignore transient pops.",
    )
    asr_partial_interval_ms: int = Field(
        default=320,
        ge=160,
        le=2000,
        description="Interval between incremental ASR updates while LISTENING.",
    )
    proactive_idle_grace_ms: int = Field(
        default=600,
        ge=0,
        le=5000,
        description="Pause after returning to IDLE before speaking a queued proactive report.",
    )


class AppConfig(BaseSettings):
    """Application-level configuration for an After Slowly instance."""

    model_config = SettingsConfigDict(
        env_prefix="DUPLEX_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    config_file: Path = Field(
        default_factory=resolve_config_path,
        description="Path to persisted JSON config file (overridable via DUPLEX_CONFIG_FILE).",
    )

    host: str = "127.0.0.1"
    port: int = 8765
    cors_origins: str = Field(
        default="",
        description="Optional comma-separated extra allowed CORS origins (DUPLEX_CORS_ORIGINS).",
    )

    input_sample_rate: int = 16000
    jev_step_ms: int = 160
    pre_speech_buffer_ms: int = 800
    max_utterance_seconds: float = 30.0

    # Proactive reporting scheduling
    proactive_idle_settle_ms: int = 250
    proactive_buffer_ttl_seconds: float = 120.0
    proactive_buffer_max_items: int = 16

    # One-shot post-restart return greeting (spoken once on first ready WS
    # reconnect after a planned restart; never triggered on cold launch or
    # transient network-blip reconnects).
    reconnect_greeting: bool = True
    reconnect_greeting_text: str | None = None
    reconnect_greeting_delay_ms: int = 350

    # Clause chunking for streaming LLM -> TTS
    first_clause_min_chars: int = 6
    clause_min_chars: int = 12
    clause_max_chars: int = 80

    # Backend options
    preload_models: bool = True
    asr_language: str | None = None
    tts_voice: str | None = None
    tts_language: str | None = None
    tts_speed: float = Field(
        default=1.2,
        ge=0.6,
        le=2.0,
        description="Pitch-preserving spoken playback speed multiplier (0.6x–2.0x).",
    )

    # Dual-agent architecture configuration
    coordinator_agent: CoordinatorAgentConfig = Field(
        default_factory=CoordinatorAgentConfig,
        description="Dialogue coordinator agent handling real-time voice turns.",
    )
    worker_agent: WorkerAgentConfig = Field(
        default_factory=WorkerAgentConfig,
        description="Optional background execution worker agent for heavy tasks.",
    )
    backends: BackendsConfig = Field(
        default_factory=BackendsConfig,
        description="Plugin IDs for ASR, turn detection, and TTS.",
    )
    verified_agent_capabilities: dict[str, Any] | None = Field(
        default=None,
        description="Latest verified capability summary produced by probe.",
    )

    thresholds: DuplexThresholds = Field(default_factory=DuplexThresholds)

    def __init__(self, **values: Any) -> None:
        # Load sibling .env BEFORE pydantic-settings evaluates env_settings
        # so .env values act as defaults without ever overwriting explicit env vars.
        resolved = resolve_config_path(values.get("config_file"))
        load_dotenv_if_present(resolved.parent / ".env")
        super().__init__(**values)

    @field_validator("config_file", mode="before")
    @classmethod
    def _normalize_config_file(cls, value: Any) -> Path:
        return resolve_config_path(value)

    @field_validator("reconnect_greeting_text", mode="before")
    @classmethod
    def _normalize_greeting_text(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _normalize_cors_origins(cls, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, (list, tuple, set)):
            return ",".join(str(item).strip() for item in value if str(item).strip())
        return str(value).strip()

    def extra_cors_origins(self) -> list[str]:
        """Parse optional comma-separated ``DUPLEX_CORS_ORIGINS`` into normalized origins."""
        if not self.cors_origins:
            return []
        origins: list[str] = []
        for raw in self.cors_origins.split(","):
            cleaned = raw.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
        return origins

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            _LegacyEnvSettingsSource(settings_cls),
            _PersistedConfigSettingsSource(settings_cls),
            dotenv_settings,
            file_secret_settings,
        )

    def save_persisted(self, path: Path | str | None = None) -> Path:
        """Atomically save current thresholds, ``tts_speed``, and dual-agent config to disk."""
        target = self.config_file if path is None else path
        return save_persisted_config(
            target,
            thresholds=self.thresholds,
            tts_speed=self.tts_speed,
            coordinator_agent=self.coordinator_agent,
            worker_agent=self.worker_agent,
            backends=self.backends,
            verified_agent_capabilities=self.verified_agent_capabilities,
            reconnect_greeting_text=self.reconnect_greeting_text,
        )

    @property
    def instance_dir(self) -> Path:
        return self.config_file.expanduser().resolve().parent

    @property
    def sessions_dir(self) -> Path:
        return self.instance_dir / "sessions"

    @property
    def logs_dir(self) -> Path:
        return self.instance_dir / "logs"

    @property
    def jev_step_samples(self) -> int:
        return int(self.input_sample_rate * self.jev_step_ms / 1000)

    @property
    def pre_speech_samples(self) -> int:
        return int(self.input_sample_rate * self.pre_speech_buffer_ms / 1000)


__all__ = [
    "AppConfig",
    "BackendsConfig",
    "CONFIG_SCHEMA_VERSION",
    "CoordinatorAgentConfig",
    "DuplexThresholds",
    "LEGACY_XDG_CONFIG_FILE",
    "RESTART_REQUEST_FILENAME",
    "WorkerAgentConfig",
    "_FORBIDDEN_SECRET_KEYS",
    "find_raw_secrets",
    "load_dotenv_if_present",
    "load_persisted_config",
    "normalize_agent_plugin_id",
    "read_active_instance",
    "read_restart_request",
    "resolve_active_instance_file",
    "resolve_config_path",
    "resolve_instance_dir",
    "resolve_logs_dir",
    "resolve_sessions_dir",
    "sanitize_restart_announce",
    "save_persisted_config",
    "validate_config_file",
    "write_active_instance",
    "write_restart_request",
]
