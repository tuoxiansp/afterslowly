"""Agent-First CLI for After Slowly (``afterslowly``, compat alias ``duplex``).

Design principles:
- Default non-interactive everywhere (never hangs on ``input()``; ``--interactive`` opt-in only).
- Unified ``--json`` envelope across EVERY subcommand and error path:
  ``{"ok", "command", "data", "error_code", "reason", "next_action"}``
  with zero stray non-JSON stderr when ``--json`` is set.
- Deterministic exit codes: ``0`` = ok, ``1`` = runtime/probe/timeout failure,
  ``2`` = argument or config schema error.
- ``start --daemon`` and ``worker --daemon`` wait by default for readiness
  (``GET /health`` / ``GET /v1/health``) and exit cleanly so Agent shell tools never hang.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NoReturn

from pydantic import ValidationError

from afterslowly.core.config import (
    AppConfig,
    BackendsConfig,
    CoordinatorAgentConfig,
    DuplexThresholds,
    WorkerAgentConfig,
    load_dotenv_if_present,
    normalize_agent_plugin_id,
    read_active_instance,
    resolve_active_instance_file,
    resolve_config_path,
    sanitize_restart_announce,
    validate_config_file,
    write_active_instance,
    write_restart_request,
)
from afterslowly.core.registry import PluginRegistry, get_default_registry
from afterslowly.runtime.probe import (
    AgentCapabilityProbe,
    ProbeReport,
    discover_environment,
    ensure_instance_dir_on_sys_path,
)

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_ARG_ERROR = 2

_VALID_WORKER_MODES: tuple[str, ...] = ("async_delegate", "inline", "disabled")
_KNOWN_COMMANDS: frozenset[str] = frozenset(
    {
        "init",
        "discover",
        "probe",
        "doctor",
        "start",
        "serve",
        "restart",
        "stop",
        "status",
        "worker",
        "guide",
    }
)

_COORDINATOR_PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "openai": {
        "plugin": "openai-compatible",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
    },
    "ollama": {
        "plugin": "openai-compatible",
        "provider": "ollama",
        "model": "qwen2.5:7b",
        "base_url": "http://127.0.0.1:11434/v1",
        "api_key_env": None,
    },
    "lmstudio": {
        "plugin": "openai-compatible",
        "provider": "lmstudio",
        "model": "local-model",
        "base_url": "http://127.0.0.1:1234/v1",
        "api_key_env": None,
    },
    "lm-studio": {
        "plugin": "openai-compatible",
        "provider": "lmstudio",
        "model": "local-model",
        "base_url": "http://127.0.0.1:1234/v1",
        "api_key_env": None,
    },
    "lm_studio": {
        "plugin": "openai-compatible",
        "provider": "lmstudio",
        "model": "local-model",
        "base_url": "http://127.0.0.1:1234/v1",
        "api_key_env": None,
    },
    "deepseek": {
        "plugin": "openai-compatible",
        "provider": "deepseek",
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "openrouter": {
        "plugin": "openai-compatible",
        "provider": "openrouter",
        "model": "openai/gpt-4o-mini",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "groq": {
        "plugin": "openai-compatible",
        "provider": "groq",
        "model": "llama-3.3-70b-versatile",
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
    },
}

_KNOWN_PERSISTED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "version",
        "updated_at",
        "tts_speed",
        "thresholds",
        "reconnect_greeting",
        "reconnect_greeting_text",
        "coordinator_agent",
        "worker_agent",
        "backends",
        "verified_agent_capabilities",
    }
)

_ENV_ONLY_APP_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "tts_voice",
        "tts_language",
        "asr_language",
        "host",
        "port",
        "preload_models",
        "cors_origins",
    }
)

_COORDINATOR_EXTRA_HINT_KEYS: frozenset[str] = frozenset(
    {
        "system_prompt_append",
        "system_prompt",
        "temperature",
        "max_tokens",
        "timeout_s",
        "connect_timeout_s",
        "extra_headers",
        "max_history_turns",
        "max_tool_rounds",
    }
)


class _CLIArgumentError(Exception):
    """Raised by ``_AgentArgumentParser`` instead of printing to stderr and exiting."""

    def __init__(self, message: str, *, command: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.command = command


class _ConfigSchemaError(Exception):
    """Raised when an existing ``config.json`` cannot be parsed or fails schema validation."""

    def __init__(self, message: str, *, details: list[str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or []


class _AgentArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises structured exceptions instead of printing to stderr."""

    def error(self, message: str) -> NoReturn:
        raise _CLIArgumentError(message)

    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        if status == 0:
            if message:
                sys.stdout.write(message)
            raise SystemExit(0)
        raise _CLIArgumentError((message or "Invalid CLI arguments.").strip())


@contextlib.contextmanager
def _silence_logging_for_json(enabled: bool) -> Iterator[None]:
    """Suppress stdlib logging (including ``logging.lastResort``) while emitting ``--json``."""
    if not enabled:
        yield
        return
    root_logger = logging.getLogger()
    prev_disable = root_logger.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        yield
    finally:
        logging.disable(prev_disable)


def _envelope(
    *,
    ok: bool,
    command: str,
    data: dict[str, Any] | None = None,
    error_code: str | None = None,
    reason: str | None = None,
    next_action: str | None = None,
) -> dict[str, Any]:
    return {
        "ok": bool(ok),
        "command": command,
        "data": data if data is not None else {},
        "error_code": error_code,
        "reason": reason,
        "next_action": next_action,
    }


def _emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    sys.stdout.flush()


def _detect_command_from_argv(argv: Sequence[str]) -> str:
    for token in argv:
        if token.startswith("-"):
            continue
        if token in _KNOWN_COMMANDS:
            return token
        return token
    return "cli"


def _probe_host(bind_host: str) -> str:
    cleaned = (bind_host or "127.0.0.1").strip()
    if cleaned in ("0.0.0.0", "::", "", "*"):
        return "127.0.0.1"
    return cleaned


def _is_source_repo_root(directory: Path) -> bool:
    """Return True when ``directory`` is the After Slowly source repo root without ``./config.json``."""
    return (directory / "afterslowly" / "__init__.py").is_file() and not (
        directory / "config.json"
    ).exists()


def _recommended_init_command(config_path: Path) -> str:
    """Avoid suggesting ``init .`` inside a source repository checkout."""
    if _is_source_repo_root(config_path.expanduser().resolve().parent):
        return "afterslowly init ~/my-afterslowly --json"
    return "afterslowly init . --json"


def _inspect_config_warnings(config_path: Path) -> list[str]:
    """Inspect raw ``config.json`` keys and report unknown or misplaced settings."""
    if not config_path.is_file():
        return []
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return []
    if not isinstance(raw, dict):
        return []

    warnings: list[str] = []
    for key in raw:
        key_str = str(key)
        if key_str in _KNOWN_PERSISTED_TOP_LEVEL_KEYS:
            continue
        if key_str in _ENV_ONLY_APP_CONFIG_KEYS:
            warnings.append(
                f"Top-level key '{key_str}' in config.json is ignored by config loader; "
                f"set DUPLEX_{key_str.upper()} in ./.env instead."
            )
        elif key_str in _COORDINATOR_EXTRA_HINT_KEYS:
            warnings.append(
                f"Top-level key '{key_str}' in config.json is ignored; "
                f"move it to 'coordinator_agent.extra.{key_str}'."
            )
        else:
            warnings.append(f"Unknown top-level key '{key_str}' in config.json is ignored.")

    raw_coord = raw.get("coordinator_agent")
    if isinstance(raw_coord, dict):
        coord_fields = set(CoordinatorAgentConfig.model_fields.keys())
        for key in raw_coord:
            key_str = str(key)
            if key_str in coord_fields:
                continue
            if key_str in _COORDINATOR_EXTRA_HINT_KEYS:
                warnings.append(
                    f"Move coordinator_agent.{key_str} -> coordinator_agent.extra.{key_str} "
                    "(currently ignored)."
                )
            else:
                warnings.append(
                    f"Unknown key 'coordinator_agent.{key_str}' in config.json is ignored."
                )
        raw_extra = raw_coord.get("extra")
        if isinstance(raw_extra, dict) and raw_extra.get("system_prompt"):
            warnings.append(
                "Key 'coordinator_agent.extra.system_prompt' replaces the built-in voice, "
                "[SILENT], and worker-tool prompts; prefer 'coordinator_agent.extra.system_prompt_append' for style tweaks."
            )

    raw_worker = raw.get("worker_agent")
    if isinstance(raw_worker, dict):
        worker_fields = set(WorkerAgentConfig.model_fields.keys())
        for key in raw_worker:
            key_str = str(key)
            if key_str in worker_fields:
                continue
            if key_str == "cwd":
                warnings.append(
                    "Move worker_agent.cwd -> worker_agent.extra.cwd (currently ignored)."
                )
            else:
                warnings.append(
                    f"Unknown key 'worker_agent.{key_str}' in config.json is ignored."
                )

    for section_name, model_cls in (
        ("backends", BackendsConfig),
        ("thresholds", DuplexThresholds),
    ):
        raw_section = raw.get(section_name)
        if isinstance(raw_section, dict):
            known_fields = set(model_cls.model_fields.keys())
            for key in raw_section:
                key_str = str(key)
                if key_str not in known_fields:
                    warnings.append(
                        f"Unknown key '{section_name}.{key_str}' in config.json is ignored."
                    )

    return warnings


_validate_config_file = validate_config_file


def _resolve_operational_config_file(
    raw_config_file: str | None,
    *,
    is_worker: bool = False,
) -> str | Path | None:
    """Resolve config path for operational commands (probe/doctor/status/stop/restart).

    Falls back to ``AFTERSLOWLY_INSTANCE_DIR`` or ``active-instance`` only when
    ``--config-file``, ``DUPLEX_CONFIG_FILE``, ``./config.json``, and a local
    PID file in ``./logs/`` are all absent.
    """
    if raw_config_file is not None and str(raw_config_file).strip():
        return raw_config_file
    if os.environ.get("DUPLEX_CONFIG_FILE", "").strip():
        return None
    cwd = Path.cwd()
    if (cwd / "config.json").exists():
        return None
    pid_name = "worker.pid" if is_worker else "runtime.pid"
    if (cwd / "logs" / pid_name).exists():
        return None
    env_inst = os.environ.get("AFTERSLOWLY_INSTANCE_DIR", "").strip()
    if env_inst:
        candidate = Path(env_inst).expanduser().resolve() / "config.json"
        if candidate.is_file():
            return candidate
    active_dir = read_active_instance()
    if active_dir is not None:
        candidate = active_dir.expanduser().resolve() / "config.json"
        if candidate.is_file():
            return candidate
    return None


def _load_app_config(
    config_file: str | Path | None,
    *,
    strict: bool = True,
) -> AppConfig:
    resolved = resolve_config_path(config_file)
    if strict and resolved.exists():
        ok, errs = _validate_config_file(resolved)
        if not ok:
            raise _ConfigSchemaError("; ".join(errs), details=errs)
    if config_file is not None:
        return AppConfig(config_file=Path(config_file))
    return AppConfig()


# ---------------------------------------------------------------------------
# User-space 8-item scaffold templates (Blueprint §3 & §4.3)
# ---------------------------------------------------------------------------


def _slugify_project_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", name.strip().lower()).strip("-_")
    return slug or "my-afterslowly"


def _render_instance_pyproject(dir_name: str, *, use_mlx: bool) -> str:
    pkg_name = _slugify_project_name(dir_name)
    dep = "afterslowly[mlx]" if use_mlx else "afterslowly"
    return (
        "[project]\n"
        f'name = "{pkg_name}"\n'
        'version = "0.1.0"\n'
        'requires-python = ">=3.11,<3.13"\n'
        "# Optional dependencies for custom connectors in ./connectors/.\n"
        f'# Install the CLI globally via: uv tool install --python 3.12 "{dep} @ git+https://github.com/tuoxiansp/afterslowly.git"\n'
        "dependencies = []\n"
    )


_ENV_TEMPLATE = (
    "# After Slowly local secrets (0600, NEVER commit this file to Git)\n"
    "# OPENAI_API_KEY=\n"
    "# DEEPSEEK_API_KEY=\n"
    "# OPENROUTER_API_KEY=\n"
    "# GROQ_API_KEY=\n"
    "# DUPLEX_WORKER_TOKEN=\n"
)

_GITIGNORE_TEMPLATE = (
    ".env\n"
    "sessions/\n"
    "logs/\n"
    ".venv/\n"
    "__pycache__/\n"
    "*.pyc\n"
)

_CONNECTORS_INIT_TEMPLATE = (
    '"""User-space After Slowly plugins loaded via ``connectors.<module>:<Class>``."""\n'
)

# Self-contained ~45-line 1-page Agent guide (UX Audit P1-10 / P1-11)
_AGENTS_MD_TEMPLATE = """# AGENTS.md — After Slowly Instance Guide

## Layout
- `config.json` — runtime & dual-agent config (env var names only, NEVER raw secrets)
- `.env` — local API keys / worker tokens (`0600`, gitignored)
- `connectors/` — custom Python plugins (`connectors.<mod>:<Class>`)
- `sessions/` — JSONL logs (`dialogue.jsonl`, `tasks.jsonl`) | `logs/` — `runtime.log`, `runtime.pid`
- `pyproject.toml`, `.gitignore` — optional custom connector deps & git hygiene

## Golden Loop (Always Pass `--json`, Never Block Shell)
1. Inspect: `afterslowly guide --json` | `afterslowly discover --json`
2. Verify:  `afterslowly doctor --json` | `afterslowly probe --plugin <id> --json`
3. Run:     `afterslowly start --daemon --json` | `afterslowly status --json`
4. Restart: `afterslowly restart --daemon --json` | Stop: `afterslowly stop --json`
5. Desktop: `open -a AfterSlowly` (`AfterSlowly.app` connects to `http://127.0.0.1:8765`, reads `~/.config/afterslowly/active-instance`)

## Common Tuning (`config.json`, then `afterslowly restart --daemon --json`)
- `tts_speed`: `0.6`–`2.0` (default `1.2`)
- `coordinator_agent.extra.system_prompt_append`: safely append tone/persona instructions
- `coordinator_agent.extra.{temperature,max_tokens,timeout_s,extra_headers}`: LLM parameters
- WARNING: do NOT overwrite `coordinator_agent.extra.system_prompt` (replaces built-in voice, `[SILENT]`, and 4-tool prompts)
- Note: built-in `openai-compatible` speaks OpenAI Chat Completions only (not Anthropic Messages); use a gateway or custom connector for Claude/Gemini

## Custom Connectors (`afterslowly.core.interfaces`)
```python
class MyAgent(DialogueAgent):  # afterslowly probe --plugin connectors.<mod>:MyAgent --json
    async def start(self) -> None: self._loaded = True  # REQUIRED so health_check() passes
    async def chat_stream(self, user_text: str, cancel_event=None): yield AgentChunk(text="...", is_final=True)
    def reset_history(self) -> None: self._history.clear()

class MyWorker(WorkerBackend):  # afterslowly probe --kind worker --plugin connectors.<mod>:MyWorker --json
    async def submit(self, task_id: str, prompt: str, *, cwd: str | None = None) -> None: ...
    async def cancel(self, task_id: str) -> bool: ...
    async def updates(self): yield TaskUpdate(task_id="...", title="...", status="done", summary="...")
```

## Rules
- NEVER write raw API keys or tokens into `config.json`; store secrets only in `.env`.
- NEVER run foreground `afterslowly start` in a blocking Agent shell tool; use `--daemon --json`.
- Exit codes: `0` = ok, `1` = runtime/probe/timeout failure, `2` = argument/config schema error.
"""


# ---------------------------------------------------------------------------
# PID, daemon & HTTP health helpers
# ---------------------------------------------------------------------------


def _read_pid_and_port(pid_file: Path) -> tuple[int | None, int | None]:
    """Read ``(pid, port)`` from a PID file (backward-compatible with single-line PID)."""
    if not pid_file.is_file():
        return None, None
    try:
        lines = [
            line.strip()
            for line in pid_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not lines:
            return None, None
        pid = int(lines[0])
        if pid <= 0:
            return None, None
        port: int | None = None
        if len(lines) >= 2:
            raw_port = lines[1].removeprefix("port=").strip()
            with contextlib.suppress(ValueError):
                parsed_port = int(raw_port)
                if 1 <= parsed_port <= 65535:
                    port = parsed_port
        return pid, port
    except (OSError, ValueError):
        return None, None


def _read_pid_file(pid_file: Path) -> int | None:
    pid, _port = _read_pid_and_port(pid_file)
    return pid


def _is_pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _tail_log_file(log_file: Path, *, max_lines: int = 8) -> str:
    if not log_file.is_file():
        return ""
    try:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    tail = [line.strip() for line in lines[-max_lines:] if line.strip()]
    return " | ".join(tail)[-400:]


def _fetch_http_json(
    url: str,
    *,
    timeout_s: float = 1.5,
    headers: dict[str, str] | None = None,
) -> tuple[int | None, dict[str, Any] | None, str | None]:
    """Perform a single short HTTP GET expecting a JSON object."""
    import httpx

    try:
        with httpx.Client(timeout=timeout_s, trust_env=False) as client:
            resp = client.get(url, headers=headers)
        try:
            body = resp.json()
        except Exception:
            body = None
        return resp.status_code, body if isinstance(body, dict) else None, None
    except Exception as exc:
        return None, None, str(exc)


def _wait_for_daemon_ready(
    *,
    proc: subprocess.Popen[Any],
    health_url: str,
    timeout_s: float,
    is_ready: Callable[[int, dict[str, Any]], bool],
    is_fatal: Callable[[int, dict[str, Any]], str | None],
    headers: dict[str, str] | None = None,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Poll ``health_url`` until ready, fatal error, premature process exit, or timeout."""
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    last_health: dict[str, Any] | None = None

    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            return False, f"DAEMON_EXITED_EARLY (exit_code={rc})", last_health

        status_code, payload, _err = _fetch_http_json(
            health_url, timeout_s=1.0, headers=headers
        )
        if status_code is not None and payload is not None:
            last_health = payload
            if is_ready(status_code, payload):
                return True, None, payload
            fatal_msg = is_fatal(status_code, payload)
            if fatal_msg is not None:
                return False, fatal_msg, payload

        time.sleep(0.1)

    return False, "START_TIMEOUT", last_health


def _spawn_daemon_process(
    *,
    cmd: list[str],
    cwd: Path,
    pid_file: Path,
    log_file: Path,
    env: dict[str, str],
    port: int | None = None,
) -> subprocess.Popen[Any]:
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "ab") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
            env=env,
        )
    pid_payload = f"{proc.pid}\n{int(port)}\n" if port is not None else f"{proc.pid}\n"
    pid_file.write_text(pid_payload, encoding="utf-8")
    return proc


def _get_parent_pid(pid: int) -> int | None:
    """Return the parent PID of ``pid``, or ``None`` if unavailable."""
    if pid <= 1:
        return None
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        try:
            text = proc_stat.read_text(encoding="utf-8", errors="replace")
            rparen = text.rfind(")")
            if rparen != -1:
                fields = text[rparen + 2 :].split()
                if len(fields) >= 2:
                    ppid = int(fields[1])
                    return ppid if ppid > 0 else None
        except (OSError, ValueError):
            return None
    try:
        res = subprocess.run(
            ["ps", "-o", "ppid=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if res.returncode != 0:
            return None
        raw = res.stdout.strip()
        if not raw:
            return None
        ppid = int(raw.splitlines()[0].strip())
        return ppid if ppid > 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _is_ancestor_pid(target_pid: int, *, max_hops: int = 32) -> bool:
    """Return True if ``target_pid`` is the current process or an ancestor within ``max_hops``."""
    if target_pid <= 0:
        return False
    if target_pid == os.getpid() or target_pid == os.getppid():
        return True
    curr = os.getppid()
    seen: set[int] = {os.getpid()}
    for _ in range(max_hops):
        if curr <= 1 or curr in seen:
            return False
        seen.add(curr)
        if curr == target_pid:
            return True
        nxt = _get_parent_pid(curr)
        if nxt is None:
            return False
        curr = nxt
    return False


_POST_RESTART_ENV = "AFTERSLOWLY_POST_RESTART"
_POST_RESTART_AT_ENV = "AFTERSLOWLY_POST_RESTART_AT"
_POST_RESTART_ANNOUNCE_ENV = "AFTERSLOWLY_POST_RESTART_ANNOUNCE"


def _pop_post_restart_handoff() -> tuple[bool, str | None, float | None]:
    """Consume one-shot post-restart handoff env vars so child processes never inherit them."""
    raw_flag = (os.environ.pop(_POST_RESTART_ENV, "") or "").strip().lower()
    raw_at = (os.environ.pop(_POST_RESTART_AT_ENV, "") or "").strip()
    raw_announce = os.environ.pop(_POST_RESTART_ANNOUNCE_ENV, None)
    if raw_flag not in ("1", "true", "yes"):
        return False, None, None
    parsed_at: float | None = None
    if raw_at:
        with contextlib.suppress(ValueError):
            parsed_at = float(raw_at)
    return True, sanitize_restart_announce(raw_announce), parsed_at


def _exec_self_restart(
    *,
    host: str,
    port: int,
    config_file: Path,
    loaded_dotenv_keys: Sequence[str] = (),
    announce: str | None = None,
) -> NoReturn:
    """Replace the current runtime process in-place (keeping the exact same PID)."""
    for key in loaded_dotenv_keys:
        os.environ.pop(key, None)
    resolved_cfg = str(config_file.expanduser().resolve())
    os.environ["DUPLEX_CONFIG_FILE"] = resolved_cfg
    os.environ[_POST_RESTART_ENV] = "1"
    os.environ[_POST_RESTART_AT_ENV] = f"{time.time():.6f}"
    cleaned_announce = sanitize_restart_announce(announce)
    if cleaned_announce is not None:
        os.environ[_POST_RESTART_ANNOUNCE_ENV] = cleaned_announce
    else:
        os.environ.pop(_POST_RESTART_ANNOUNCE_ENV, None)
    with contextlib.suppress(Exception):
        sys.stdout.flush()
    with contextlib.suppress(Exception):
        sys.stderr.flush()
    argv = [
        sys.executable,
        "-m",
        "afterslowly.runtime.cli",
        "start",
        "--host",
        str(host),
        "--port",
        str(port),
        "--config-file",
        resolved_cfg,
    ]
    os.execv(sys.executable, argv)


def _terminate_pid(
    pid: int,
    *,
    timeout_s: float = 10.0,
    force: bool = False,
    raise_on_permission_error: bool = False,
) -> bool:
    """Send SIGTERM (and optionally SIGKILL on timeout) and wait for exit."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    except PermissionError:
        if raise_on_permission_error:
            raise
        return not _is_pid_alive(pid)
    except OSError:
        return not _is_pid_alive(pid)

    deadline = time.monotonic() + max(0.5, float(timeout_s))
    while time.monotonic() < deadline:
        if not _is_pid_alive(pid):
            return True
        time.sleep(0.05)

    if force:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)
        kill_deadline = time.monotonic() + 2.0
        while time.monotonic() < kill_deadline:
            if not _is_pid_alive(pid):
                return True
            time.sleep(0.05)
    return not _is_pid_alive(pid)


# ---------------------------------------------------------------------------
# Human-readable printers (when --json is not set)
# ---------------------------------------------------------------------------


def _status_badge(status: str) -> str:
    return {
        "pass": "[PASS]",
        "warn": "[WARN]",
        "fail": "[FAIL]",
        "skip": "[SKIP]",
    }.get(status, f"[{status.upper()}]")


def _print_discovery_human(report: dict[str, Any]) -> None:
    hw = report["hardware"]
    print("=== Hardware & Runtime ===")
    print(
        f"  Platform: {hw['platform_tag']} (Python {hw['python_version']}, "
        f"Apple Silicon={hw['is_apple_silicon']}, MLX={hw['mlx_available']}, CUDA={hw['cuda_available']})"
    )
    print("\n=== Local CLIs ===")
    for name, info in report["clis"].items():
        mark = "found" if info["found"] else "not found"
        path_part = f" ({info['path']})" if info.get("path") else ""
        print(f"  {name:10s}: {mark}{path_part}")
    print("\n=== API Key Env Vars (presence only) ===")
    for env_name, info in report["api_keys"].items():
        print(f"  {env_name:22s}: {'present' if info['present'] else 'not set'}")
    print("\n=== Local Endpoints ===")
    for name, info in report["local_endpoints"].items():
        print(
            f"  {name:10s}: {'reachable' if info['reachable'] else 'unreachable'} ({info['base_url']})"
        )
    print("\n=== Registered Plugins ===")
    for entry in report["plugins"]:
        status = "available" if entry["available"] else f"unavailable ({entry.get('reason')})"
        print(
            f"  [{entry['kind']:13s}] {entry['plugin_id']:20s} — {entry['display_name']} [{status}]"
        )
    preset = report["recommended_preset"]
    coord = preset["coordinator_agent"]
    backends = preset["backends"]
    print("\n=== Recommended Preset ===")
    print(
        f"  Coordinator : plugin={coord['plugin']} model={coord.get('model')} "
        f"base_url={coord.get('base_url')} api_key_env={coord.get('api_key_env')}"
    )
    print(
        f"  Speech      : asr={backends['asr']} turn_detector={backends['turn_detector']} tts={backends['tts']}"
    )
    if preset.get("hints"):
        print("\n=== Hints ===")
        for hint in preset["hints"]:
            print(f"  - {hint}")


def _print_probe_human(report: ProbeReport) -> None:
    overall = "PASSED" if report.passed else "FAILED"
    title = "Worker Backend Probe" if report.kind == "worker" else "Agent Capability Probe"
    print(f"=== {title}: {overall} ===")
    print(
        f"  Plugin: {report.plugin_id or '<instance>'}  |  Model: {report.model_id or '<unknown>'}  "
        f"|  Duration: {report.total_duration_ms:.1f} ms"
    )
    m = report.metrics
    if report.kind == "worker":
        print(
            f"  Metrics: submit={m.get('submit_ms')} ms, cancel={m.get('cancel_ms')} ms, "
            f"updates={m.get('updates_observed')}"
        )
    else:
        print(
            f"  Metrics: start={m.get('start_ms')} ms, ttft={m.get('ttft_ms')} ms, "
            f"chunks={m.get('chunk_count')}, cancel={m.get('cancel_latency_ms')} ms"
        )
    print("\nChecks:")
    for c in report.checks:
        lat = f" ({c.latency_ms:.1f} ms)" if c.latency_ms is not None else ""
        code_part = f" [{c.error_code}]" if c.error_code else ""
        print(
            f"  {_status_badge(c.status)} {c.id} [{c.tier:8s}] {c.name}{lat}{code_part} — {c.message}"
        )
        if c.next_action:
            print(f"         Next: {c.next_action}")


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _build_coordinator_from_args(
    args: argparse.Namespace,
    cfg: AppConfig,
) -> tuple[str, dict[str, Any]]:
    raw_plugin = getattr(args, "plugin", None)
    kind = getattr(args, "kind", "auto")
    if kind == "worker" and not raw_plugin:
        plugin_id = cfg.worker_agent.plugin
        plugin_cfg = cfg.worker_agent.to_plugin_config()
    elif raw_plugin:
        plugin_id = (
            raw_plugin.strip()
            if kind == "worker"
            else normalize_agent_plugin_id(raw_plugin, default=cfg.coordinator_agent.plugin)
        )
        plugin_cfg = {}
    else:
        plugin_id = cfg.coordinator_agent.plugin
        plugin_cfg = cfg.coordinator_agent.to_plugin_config()

    if getattr(args, "provider", None):
        plugin_cfg["provider"] = args.provider
    if getattr(args, "model", None):
        plugin_cfg["model"] = args.model
    if getattr(args, "base_url", None):
        plugin_cfg["base_url"] = args.base_url
    if getattr(args, "api_key_env", None):
        plugin_cfg["api_key_env"] = args.api_key_env
    if getattr(args, "option", None):
        plugin_cfg["options"] = list(args.option)
    return plugin_id, plugin_cfg


def _prompt_with_default(label: str, default: str | None) -> str:
    suffix = f" [{default}]" if default else ""
    try:
        raw = input(f"{label}{suffix}: ").strip()
    except EOFError:
        return default or ""
    return raw or (default or "")


def _prompt_choice(label: str, choices: tuple[str, ...], default: str) -> str:
    valid_default = default if default in choices else choices[-1]
    while True:
        suffix = f" [{valid_default}]" if valid_default else ""
        try:
            raw = input(f"{label}{suffix}: ").strip().lower()
        except EOFError:
            return valid_default
        selected = raw or valid_default
        if selected in choices:
            return selected
        print(f"Invalid choice {selected!r}. Expected one of: {', '.join(choices)}.")


def _cmd_guide(args: argparse.Namespace, _registry: PluginRegistry) -> int:
    guide_data = {
        "cli": "afterslowly",
        "compat_alias": "duplex",
        "layout": [
            "pyproject.toml",
            "config.json",
            ".env",
            ".gitignore",
            "AGENTS.md",
            "connectors/",
            "sessions/",
            "logs/",
        ],
        "golden_loop": [
            "afterslowly discover --json",
            "afterslowly init ~/my-afterslowly --json",
            "afterslowly doctor --json",
            "afterslowly start --daemon --json",
            "afterslowly status --json",
            "afterslowly restart --daemon --json",
            "afterslowly stop --json",
        ],
        "exit_codes": {
            "0": "ok",
            "1": "runtime_or_probe_or_timeout_failure",
            "2": "argument_or_config_schema_error",
        },
        "envelope": {
            "ok": "bool",
            "command": "str",
            "data": "object",
            "error_code": "string | null",
            "reason": "string | null",
            "next_action": "string | null",
        },
        "wire_protocol": {
            "http": ["GET /health"],
            "ws_v1": "/ws/duplex?v=1",
            "audio_in": "raw 16kHz mono pcm_s16le",
            "audio_out": "12-byte <III (turn_id, seq, sample_rate) + 24kHz mono pcm_s16le",
            "c2s_events": ["playback_done", "config", "reset", "text", "cancel"],
            "s2c_events": [
                "session",
                "state",
                "subtitle",
                "transcript",
                "tts_done",
                "audio_clear",
                "task",
                "error",
            ],
        },
        "connector_contract": {
            "location": "connectors/<module>.py",
            "reference_format": "connectors.<module>:<ClassName>",
            "base_classes": [
                "afterslowly.core.interfaces:DialogueAgent",
                "afterslowly.core.interfaces:WorkerBackend",
            ],
            "verify_command": "afterslowly probe --plugin connectors.<module>:<ClassName> --json",
            "verify_worker_command": "afterslowly probe --kind worker --plugin connectors.<module>:<ClassName> --json",
        },
        "desktop_shell": {
            "kind": "macos_swift_companion",
            "app_name": "AfterSlowly.app",
            "app_bundle": "/Applications/AfterSlowly.app",
            "launch_command": "open -a AfterSlowly",
            "active_instance_file": "~/.config/afterslowly/active-instance",
            "server_url": "http://127.0.0.1:8765",
        },
        "rules": [
            "Always pass --json in automated/Agent workflows.",
            "NEVER write raw API keys or tokens into config.json; store them only in ./.env.",
            "Always use `afterslowly start --daemon --json` (never foreground `start`) in non-streaming shells.",
        ],
    }
    if args.json:
        _emit_json(
            _envelope(
                ok=True,
                command="guide",
                data=guide_data,
                next_action="Run `afterslowly discover --json` to inspect this machine.",
            )
        )
    else:
        print(_AGENTS_MD_TEMPLATE.rstrip())
    return EXIT_OK


def _cmd_discover(args: argparse.Namespace, registry: PluginRegistry) -> int:
    cfg = _load_app_config(args.config_file, strict=False)
    ensure_instance_dir_on_sys_path(cfg.instance_dir)
    report = discover_environment(
        registry=registry,
        config=cfg,
        check_local_endpoints=not args.no_local_endpoints,
    )
    if args.json:
        init_cmd = _recommended_init_command(cfg.config_file)
        _emit_json(
            _envelope(
                ok=True,
                command="discover",
                data=report,
                next_action=(
                    f"Run `{init_cmd}` to scaffold an instance directory."
                    if report["config_status"]["needs_init"]
                    else "Run `afterslowly doctor --json` to verify configuration and readiness."
                ),
            )
        )
    else:
        _print_discovery_human(report)
    return EXIT_OK


def _cmd_probe(args: argparse.Namespace, registry: PluginRegistry) -> int:
    probe_kind = getattr(args, "kind", "auto")
    if (
        args.config_file is None
        and getattr(args, "plugin", None)
        and (Path.cwd() / "connectors").is_dir()
    ):
        op_config_file: str | Path | None = None
    else:
        op_config_file = _resolve_operational_config_file(
            args.config_file, is_worker=(probe_kind == "worker")
        )
    cfg = _load_app_config(op_config_file, strict=True)
    ensure_instance_dir_on_sys_path(cfg.instance_dir)
    plugin_id, plugin_cfg = _build_coordinator_from_args(args, cfg)
    probe = AgentCapabilityProbe(
        timeout_s=args.timeout,
        cancel_budget_ms=args.cancel_budget_ms,
        probe_tools=args.probe_tools,
        startup_only=bool(getattr(args, "startup_only", False)),
    )
    report = asyncio.run(
        probe.probe_plugin(
            plugin_id,
            plugin_cfg,
            kind=probe_kind,
            registry=registry,
            instance_dir=cfg.instance_dir,
        )
    )
    if args.json:
        first_fail = next(
            (c for c in report.checks if c.tier == "required" and c.status == "fail"),
            None,
        )
        _emit_json(
            _envelope(
                ok=report.passed,
                command="probe",
                data=report.to_dict(),
                error_code=report.error_code,
                reason=first_fail.message if first_fail else None,
                next_action=(
                    report.next_action
                    if not report.passed
                    else "Run `afterslowly doctor --json` or `afterslowly start --daemon --json`."
                ),
            )
        )
    else:
        _print_probe_human(report)
    return EXIT_OK if report.passed else EXIT_RUNTIME_ERROR


def _check_speech_backends(
    cfg: AppConfig,
    registry: PluginRegistry,
    *,
    timeout_s: float,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Validate configured ASR / TurnDetector / TTS backends and optional remote worker health."""
    issues: list[dict[str, str]] = []
    slots_info: dict[str, Any] = {}
    uses_remote = False

    for slot, plugin_id in (
        ("asr", cfg.backends.asr),
        ("turn_detector", cfg.backends.turn_detector),
        ("tts", cfg.backends.tts),
    ):
        norm = plugin_id.strip().lower()
        if norm in ("remote-http", "remote", "http"):
            uses_remote = True
        avail = registry.check_availability(slot, plugin_id)  # type: ignore[arg-type]
        slots_info[slot] = {
            "plugin": plugin_id,
            "available": avail.available,
            "reason": avail.reason,
            "hint": avail.hint,
        }
        if not avail.available:
            issues.append(
                {
                    "error_code": "SPEECH_BACKEND_UNAVAILABLE",
                    "reason": f"Speech backend {slot}={plugin_id!r} unavailable ({avail.reason or 'unknown'}).",
                    "next_action": (
                        avail.hint
                        or "Install Apple Silicon extra (`uv add 'afterslowly[mlx]'`) or configure `backends.remote_url` in config.json."
                    ),
                }
            )

    remote_health: dict[str, Any] | None = None
    if uses_remote:
        remote_url = cfg.backends.remote_url
        if not remote_url:
            issues.append(
                {
                    "error_code": "SPEECH_REMOTE_URL_UNSET",
                    "reason": "One or more speech backends use 'remote-http', but backends.remote_url is unset.",
                    "next_action": "Set `backends.remote_url` in config.json (e.g. `afterslowly init . --remote-url http://127.0.0.1:8766 --json`) or switch to local MLX backends.",
                }
            )
        else:
            health_url = f"{remote_url.rstrip('/')}/v1/health"
            headers: dict[str, str] = {}
            if cfg.backends.remote_token_env:
                token = os.environ.get(cfg.backends.remote_token_env, "").strip()
                if token:
                    headers["Authorization"] = f"Bearer {token}"
            status_code, payload, err = _fetch_http_json(
                health_url,
                timeout_s=min(float(timeout_s), 5.0),
                headers=headers or None,
            )
            remote_health = {
                "url": health_url,
                "status_code": status_code,
                "reachable": status_code is not None,
                "ready": bool(status_code == 200 and (payload or {}).get("ready", True)),
                "payload": payload,
                "error": err,
            }
            if status_code is None:
                issues.append(
                    {
                        "error_code": "SPEECH_WORKER_UNREACHABLE",
                        "reason": f"Remote speech worker {health_url} is unreachable ({err}).",
                        "next_action": f"Start the LAN speech worker (`afterslowly worker --daemon --json`) or fix `backends.remote_url` ({remote_url}).",
                    }
                )
            elif status_code in (401, 403):
                issues.append(
                    {
                        "error_code": "SPEECH_WORKER_AUTH_FAILED",
                        "reason": f"Remote speech worker {health_url} rejected credentials (HTTP {status_code}).",
                        "next_action": f"Set `{cfg.backends.remote_token_env or 'DUPLEX_WORKER_TOKEN'}` in ./.env to match the worker token.",
                    }
                )
            elif status_code != 200 or not (payload or {}).get("ready", True):
                issues.append(
                    {
                        "error_code": "SPEECH_WORKER_NOT_READY",
                        "reason": f"Remote speech worker {health_url} returned HTTP {status_code} (ready={(payload or {}).get('ready')}).",
                        "next_action": "Wait for the LAN speech worker to finish loading models and re-run `afterslowly doctor --json`.",
                    }
                )

    return {"slots": slots_info, "remote_worker": remote_health}, issues


def _cmd_doctor(args: argparse.Namespace, registry: PluginRegistry) -> int:
    op_config_file = _resolve_operational_config_file(args.config_file)
    resolved_cfg = resolve_config_path(op_config_file)
    config_exists = resolved_cfg.exists()
    config_ok, config_errors = _validate_config_file(resolved_cfg)
    config_warnings = _inspect_config_warnings(resolved_cfg) if config_exists else []
    cfg = _load_app_config(op_config_file, strict=False)
    ensure_instance_dir_on_sys_path(cfg.instance_dir)

    discovery = discover_environment(
        registry=registry,
        config=cfg,
        check_local_endpoints=not args.no_local_endpoints,
    )

    issues: list[dict[str, str]] = []
    if not config_exists:
        init_cmd = _recommended_init_command(resolved_cfg)
        issues.append(
            {
                "error_code": "CONFIG_MISSING",
                "reason": f"Config file not found at {resolved_cfg}.",
                "next_action": f"Run `{init_cmd}` to initialize an instance directory.",
            }
        )
    elif not config_ok:
        issues.append(
            {
                "error_code": "INVALID_CONFIG",
                "reason": "; ".join(config_errors),
                "next_action": (
                    f"Fix {resolved_cfg} or re-run `afterslowly init . --force --json` "
                    "(backs up broken config to config.json.bak)."
                ),
            }
        )

    speech_report, speech_issues = _check_speech_backends(
        cfg, registry, timeout_s=args.timeout
    )
    issues.extend(speech_issues)

    worker_check: dict[str, Any] = {
        "enabled": cfg.worker_agent.enabled,
        "plugin": cfg.worker_agent.plugin,
        "available": True,
    }
    if cfg.worker_agent.is_active_delegation:
        w_avail = registry.check_availability("worker", cfg.worker_agent.plugin)
        worker_check["available"] = w_avail.available
        worker_check["reason"] = w_avail.reason
        if not w_avail.available:
            issues.append(
                {
                    "error_code": "WORKER_PLUGIN_UNAVAILABLE",
                    "reason": f"Worker plugin {cfg.worker_agent.plugin!r} unavailable ({w_avail.reason}).",
                    "next_action": w_avail.hint
                    or "Fix `worker_agent.plugin` in config.json or set `worker_agent.enabled = false`.",
                }
            )

    probe_dict: dict[str, Any] | None = None
    probe_passed = True
    if not args.skip_probe:
        probe = AgentCapabilityProbe(
            timeout_s=args.timeout,
            probe_tools=args.probe_tools,
        )
        report = asyncio.run(
            probe.probe_plugin(
                cfg.coordinator_agent.plugin,
                cfg.coordinator_agent.to_plugin_config(),
                registry=registry,
                instance_dir=cfg.instance_dir,
            )
        )
        probe_dict = report.to_dict()
        probe_passed = report.passed
        if not probe_passed:
            first_fail = next(
                (c for c in report.checks if c.tier == "required" and c.status == "fail"),
                None,
            )
            probe_next = (
                report.next_action.replace("afterslowly probe --json", "afterslowly doctor --json")
                if report.next_action
                else "Run `afterslowly doctor --json` after fixing agent configuration."
            )
            issues.append(
                {
                    "error_code": report.error_code or "AGENT_PROBE_FAILED",
                    "reason": first_fail.message if first_fail else "Coordinator agent probe failed.",
                    "next_action": probe_next,
                }
            )

    healthy = (len(issues) == 0) and probe_passed
    first_issue = issues[0] if issues else None
    data = {
        "healthy": healthy,
        "config_file": str(cfg.config_file),
        "config_exists": config_exists,
        "config_valid": config_ok,
        "config_errors": config_errors,
        "warnings": config_warnings,
        "active_profile": {
            "coordinator_agent": cfg.coordinator_agent.to_persisted_dict(),
            "worker_agent": cfg.worker_agent.to_persisted_dict(),
            "backends": cfg.backends.model_dump(),
        },
        "speech": speech_report,
        "worker": worker_check,
        "discovery": discovery,
        "agent_probe": probe_dict,
        "issues": issues,
    }

    if args.json:
        _emit_json(
            _envelope(
                ok=healthy,
                command="doctor",
                data=data,
                error_code=first_issue["error_code"] if first_issue else None,
                reason=first_issue["reason"] if first_issue else None,
                next_action=(
                    first_issue["next_action"]
                    if first_issue
                    else "Run `afterslowly start --daemon --json` to start the runtime."
                ),
            )
        )
    else:
        _print_discovery_human(discovery)
        print(f"\n=== Doctor Summary: {'HEALTHY' if healthy else 'UNHEALTHY'} ===")
        for warn in config_warnings:
            print(f"  [WARN] {warn}")
        for issue in issues:
            print(f"  [FAIL] [{issue['error_code']}] {issue['reason']}")
            print(f"         Next: {issue['next_action']}")
    if config_exists and not config_ok:
        return EXIT_ARG_ERROR
    return EXIT_OK if healthy else EXIT_RUNTIME_ERROR


def _resolve_coordinator_preset(
    raw_coordinator: str | None,
    raw_provider: str | None,
) -> dict[str, Any] | None:
    """Resolve built-in OpenAI-compatible presets (ollama, lmstudio, deepseek, openrouter, groq, openai)."""
    if raw_coordinator is not None:
        key = raw_coordinator.strip().lower()
        if key in _COORDINATOR_PROVIDER_PRESETS:
            return dict(_COORDINATOR_PROVIDER_PRESETS[key])
        if raw_provider is not None and normalize_agent_plugin_id(raw_coordinator) == "openai-compatible":
            pkey = raw_provider.strip().lower()
            if pkey in _COORDINATOR_PROVIDER_PRESETS:
                return dict(_COORDINATOR_PROVIDER_PRESETS[pkey])
        return None
    if raw_provider is not None:
        pkey = raw_provider.strip().lower()
        if pkey in _COORDINATOR_PROVIDER_PRESETS:
            return dict(_COORDINATOR_PROVIDER_PRESETS[pkey])
    return None


def _cmd_init(args: argparse.Namespace, registry: PluginRegistry) -> int:
    raw_dir = getattr(args, "dir", None)
    if args.config_file and (raw_dir is None or raw_dir == "."):
        config_path = resolve_config_path(args.config_file)
        target_dir = config_path.expanduser().resolve().parent
    else:
        target_dir = Path(raw_dir or ".").expanduser().resolve()
        config_path = (
            resolve_config_path(args.config_file)
            if args.config_file
            else (target_dir / "config.json")
        )

    for flag_name, raw_env_name in (
        ("--api-key-env", args.api_key_env),
        ("--remote-token-env", args.remote_token_env),
    ):
        if raw_env_name is not None and raw_env_name.strip():
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", raw_env_name.strip()):
                raise _CLIArgumentError(
                    f"{flag_name} must be an environment variable name (e.g. OPENAI_API_KEY), never a raw secret."
                )

    target_dir.mkdir(parents=True, exist_ok=True)
    ensure_instance_dir_on_sys_path(target_dir)

    force = bool(args.force)
    config_existed = config_path.exists()
    backed_up_config: str | None = None
    if config_existed:
        cfg_ok, cfg_errs = _validate_config_file(config_path)
        if not cfg_ok:
            if force:
                backup_path = config_path.with_name(config_path.name + ".bak")
                backup_path.write_bytes(config_path.read_bytes())
                backed_up_config = str(backup_path)
                with contextlib.suppress(OSError):
                    config_path.unlink()
            else:
                raise _ConfigSchemaError("; ".join(cfg_errs), details=cfg_errs)

    cfg = _load_app_config(config_path, strict=False) if force else _load_app_config(config_path, strict=config_path.exists())
    discovery = discover_environment(
        registry=registry,
        config=cfg,
        config_file=config_path,
        check_local_endpoints=not args.no_local_endpoints,
    )
    preset = discovery["recommended_preset"]
    coord_preset = dict(preset["coordinator_agent"])
    worker_preset = dict(preset["worker_agent"])
    backends_preset = dict(preset["backends"])

    explicit_preset = _resolve_coordinator_preset(args.coordinator, args.coordinator_provider)
    coord_preset_canonical = normalize_agent_plugin_id(coord_preset.get("plugin"))
    preserve_existing_config = config_existed and not force

    interactive = bool(args.interactive) and sys.stdin.isatty() and (not args.json)

    coord_override_passed = any(
        v is not None
        for v in (
            args.coordinator,
            args.coordinator_provider,
            args.coordinator_model,
            args.coordinator_base_url,
            args.api_key_env,
        )
    )
    worker_override_passed = any(
        v is not None
        for v in (
            args.worker,
            args.worker_mode,
            args.worker_provider,
            args.worker_model,
            args.worker_isolation,
        )
    )
    backends_override_passed = any(
        v is not None
        for v in (
            args.remote_url,
            args.remote_token_env,
            args.asr,
            args.turn_detector,
            args.tts,
        )
    )

    if interactive:
        _print_discovery_human(discovery)
        print("\n=== Initialize After Slowly Instance ===")
        default_coord = explicit_preset or coord_preset
        coord_plugin = _prompt_with_default(
            "Coordinator agent plugin",
            (explicit_preset["plugin"] if explicit_preset else args.coordinator)
            or (cfg.coordinator_agent.plugin if preserve_existing_config else default_coord.get("plugin")),
        )
        coord_same = (
            explicit_preset is not None
            or (
                args.coordinator is None
                and normalize_agent_plugin_id(coord_plugin) == coord_preset_canonical
            )
        )
        coord_model = _prompt_with_default(
            "Coordinator model",
            args.coordinator_model
            or (cfg.coordinator_agent.model if (preserve_existing_config and explicit_preset is None) else None)
            or (default_coord.get("model") if coord_same else None)
            or "",
        )
        coord_base_url = _prompt_with_default(
            "Coordinator base_url (blank if not HTTP)",
            args.coordinator_base_url
            or (cfg.coordinator_agent.base_url if (preserve_existing_config and explicit_preset is None) else None)
            or (default_coord.get("base_url") if coord_same else None)
            or "",
        )
        coord_key_env = _prompt_with_default(
            "Coordinator API key env var name (NEVER raw secret)",
            args.api_key_env
            or (cfg.coordinator_agent.api_key_env if (preserve_existing_config and explicit_preset is None) else None)
            or (default_coord.get("api_key_env") if coord_same else None)
            or "",
        )
        worker_mode = _prompt_choice(
            "Worker agent mode (async_delegate / inline / disabled)",
            _VALID_WORKER_MODES,
            args.worker_mode
            or (cfg.worker_agent.mode if preserve_existing_config else None)
            or worker_preset.get("mode")
            or "disabled",
        )
        worker_plugin = (
            "none"
            if worker_mode == "disabled"
            else _prompt_with_default(
                "Worker plugin (e.g. connectors.my_worker:MyWorker)",
                args.worker or (cfg.worker_agent.plugin if preserve_existing_config else "none"),
            )
        )
        worker_model = (
            ""
            if worker_mode == "disabled"
            else _prompt_with_default(
                "Worker model (optional)",
                args.worker_model or (cfg.worker_agent.model if preserve_existing_config else "") or "",
            )
        )
        remote_url = _prompt_with_default(
            "Remote LAN speech worker URL (blank for local MLX)",
            args.remote_url or (cfg.backends.remote_url if preserve_existing_config else "") or "",
        )
        coord_override_passed = True
        worker_override_passed = True
        backends_override_passed = True
    else:
        if preserve_existing_config and not coord_override_passed:
            coord_plugin = cfg.coordinator_agent.plugin
            coord_model = cfg.coordinator_agent.model
            coord_base_url = cfg.coordinator_agent.base_url
            coord_key_env = cfg.coordinator_agent.api_key_env
        elif explicit_preset is not None:
            coord_plugin = explicit_preset["plugin"]
            coord_model = (
                args.coordinator_model
                if args.coordinator_model is not None
                else explicit_preset.get("model")
            )
            coord_base_url = (
                args.coordinator_base_url
                if args.coordinator_base_url is not None
                else explicit_preset.get("base_url")
            )
            coord_key_env = (
                args.api_key_env
                if args.api_key_env is not None
                else explicit_preset.get("api_key_env")
            )
        else:
            coord_plugin = args.coordinator or (
                cfg.coordinator_agent.plugin if preserve_existing_config else coord_preset["plugin"]
            )
            coord_model = (
                args.coordinator_model
                if args.coordinator_model is not None
                else (
                    cfg.coordinator_agent.model
                    if (preserve_existing_config and args.coordinator is None)
                    else (coord_preset.get("model") if args.coordinator is None else None)
                )
            )
            coord_base_url = (
                args.coordinator_base_url
                if args.coordinator_base_url is not None
                else (
                    cfg.coordinator_agent.base_url
                    if (preserve_existing_config and args.coordinator is None)
                    else (coord_preset.get("base_url") if args.coordinator is None else None)
                )
            )
            coord_key_env = (
                args.api_key_env
                if args.api_key_env is not None
                else (
                    cfg.coordinator_agent.api_key_env
                    if (preserve_existing_config and args.coordinator is None)
                    else (coord_preset.get("api_key_env") if args.coordinator is None else None)
                )
            )

        if preserve_existing_config and not worker_override_passed:
            worker_plugin = cfg.worker_agent.plugin
            worker_mode = cfg.worker_agent.mode
            worker_model = cfg.worker_agent.model
        else:
            worker_plugin = args.worker or (
                cfg.worker_agent.plugin if preserve_existing_config else worker_preset["plugin"]
            )
            if args.worker_mode is not None:
                worker_mode = args.worker_mode
            elif args.worker is not None and args.worker.strip().lower() in ("none", "disabled"):
                worker_mode = "disabled"
            elif args.worker is not None:
                worker_mode = "async_delegate"
            else:
                worker_mode = (
                    cfg.worker_agent.mode if preserve_existing_config else worker_preset["mode"]
                )
            worker_model = (
                args.worker_model
                if args.worker_model is not None
                else (
                    cfg.worker_agent.model
                    if (preserve_existing_config and args.worker is None)
                    else (worker_preset.get("model") if args.worker is None else None)
                )
            )

        if preserve_existing_config and not backends_override_passed:
            remote_url = cfg.backends.remote_url or ""
        else:
            remote_url = (
                args.remote_url
                if args.remote_url is not None
                else (cfg.backends.remote_url if preserve_existing_config else "")
                or ""
            )

    worker_mode = str(worker_mode or "disabled").strip().lower()
    if worker_mode not in _VALID_WORKER_MODES:
        raise _CLIArgumentError(
            f"Invalid --worker-mode {worker_mode!r}. Expected one of: {', '.join(_VALID_WORKER_MODES)}."
        )

    worker_enabled = worker_mode != "disabled" and worker_plugin.strip().lower() not in (
        "",
        "none",
        "disabled",
    )
    if not worker_enabled:
        worker_mode = "disabled"
        worker_plugin = "none"
        worker_model = ""

    coord_matches_preset = (
        not preserve_existing_config
        and args.coordinator is None
        and explicit_preset is None
        and normalize_agent_plugin_id(coord_plugin) == coord_preset_canonical
    )
    if not preserve_existing_config or coord_override_passed:
        resolved_provider = args.coordinator_provider or (
            explicit_preset.get("provider")
            if explicit_preset is not None
            else (
                cfg.coordinator_agent.provider
                if (preserve_existing_config and args.coordinator is None)
                else (coord_preset.get("provider") if coord_matches_preset else None)
            )
        )
        cfg.coordinator_agent = CoordinatorAgentConfig(
            plugin=coord_plugin,
            provider=resolved_provider,
            model=coord_model or None,
            base_url=coord_base_url or None,
            api_key_env=coord_key_env or None,
            options=(
                list(cfg.coordinator_agent.options)
                if (preserve_existing_config and args.coordinator is None and explicit_preset is None)
                else (list(coord_preset.get("options") or []) if coord_matches_preset else [])
            ),
            extra=dict(cfg.coordinator_agent.extra) if preserve_existing_config else {},
        )
    if not preserve_existing_config or worker_override_passed:
        cfg.worker_agent = WorkerAgentConfig(
            enabled=worker_enabled,
            mode=worker_mode,  # type: ignore[arg-type]
            plugin=worker_plugin,
            provider=(
                args.worker_provider
                if args.worker_provider is not None
                else (cfg.worker_agent.provider if preserve_existing_config else None)
            )
            if worker_enabled
            else None,
            model=worker_model or None,
            options=list(cfg.worker_agent.options) if (preserve_existing_config and worker_enabled) else [],
            isolation=(
                args.worker_isolation
                if args.worker_isolation is not None
                else (cfg.worker_agent.isolation if preserve_existing_config else None)
            )
            if worker_enabled
            else None,
            extra=dict(cfg.worker_agent.extra) if (preserve_existing_config and worker_enabled) else {},
        )

    clean_remote_url = remote_url.strip().rstrip("/") or None
    if not preserve_existing_config or backends_override_passed:
        if args.remote_url:
            asr_backend = args.asr or "remote-http"
            turn_backend = args.turn_detector or "remote-http"
            tts_backend = args.tts or "remote-http"
        elif preserve_existing_config:
            asr_backend = args.asr or cfg.backends.asr
            turn_backend = args.turn_detector or cfg.backends.turn_detector
            tts_backend = args.tts or cfg.backends.tts
        else:
            asr_backend = args.asr or backends_preset["asr"]
            turn_backend = args.turn_detector or backends_preset["turn_detector"]
            tts_backend = args.tts or backends_preset["tts"]

        cfg.backends = BackendsConfig(
            asr=asr_backend,
            turn_detector=turn_backend,
            tts=tts_backend,
            remote_url=clean_remote_url,
            remote_token_env=(
                args.remote_token_env
                if args.remote_token_env is not None
                else (cfg.backends.remote_token_env if preserve_existing_config else None)
            ),
        )
    else:
        asr_backend = cfg.backends.asr
        turn_backend = cfg.backends.turn_detector
        tts_backend = cfg.backends.tts

    # Scaffold the exact 8-item User Space idempotently
    created: list[str] = []
    preserved: list[str] = []
    use_mlx = any("mlx" in b.lower() for b in (asr_backend, turn_backend, tts_backend))

    def _write_if_needed(rel_path: str, content: str) -> None:
        full = target_dir / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        if full.exists() and not force:
            preserved.append(rel_path)
            return
        full.write_text(content, encoding="utf-8")
        created.append(rel_path)

    for rel_dir in ("connectors", "sessions", "logs"):
        d = target_dir / rel_dir
        if d.exists():
            preserved.append(f"{rel_dir}/")
        else:
            d.mkdir(parents=True, exist_ok=True)
            created.append(f"{rel_dir}/")

    _write_if_needed(
        "pyproject.toml", _render_instance_pyproject(target_dir.name, use_mlx=use_mlx)
    )
    _write_if_needed(".env", _ENV_TEMPLATE)
    env_path = target_dir / ".env"
    if env_path.is_file():
        with contextlib.suppress(OSError):
            os.chmod(env_path, 0o600)
    _write_if_needed(".gitignore", _GITIGNORE_TEMPLATE)
    _write_if_needed("AGENTS.md", _AGENTS_MD_TEMPLATE)
    _write_if_needed("connectors/__init__.py", _CONNECTORS_INIT_TEMPLATE)

    probe_dict: dict[str, Any] | None = None
    probe_passed = True
    probe_error_code: str | None = None
    probe_next_action: str | None = None
    if args.probe:
        probe = AgentCapabilityProbe(
            timeout_s=args.timeout,
            probe_tools=args.probe_tools,
        )
        report = asyncio.run(
            probe.probe_plugin(
                cfg.coordinator_agent.plugin,
                cfg.coordinator_agent.to_plugin_config(),
                registry=registry,
                instance_dir=target_dir,
            )
        )
        probe_dict = report.to_dict()
        probe_passed = report.passed
        probe_error_code = report.error_code
        probe_next_action = report.next_action
        cfg.verified_agent_capabilities = {
            "plugin": cfg.coordinator_agent.plugin,
            "verified_at": report.verified_at,
            "passed": report.passed,
            **report.verified_capabilities,
        }
        if not args.json:
            print()
            _print_probe_human(report)

    should_save_config = (
        not preserve_existing_config
        or coord_override_passed
        or worker_override_passed
        or backends_override_passed
        or bool(args.probe)
    )
    if should_save_config:
        saved_path = cfg.save_persisted(config_path)
        if config_existed and not force:
            preserved.append("config.json")
        else:
            created.append("config.json")
    else:
        saved_path = config_path
        preserved.append("config.json")

    active_instance_file: str | None = None
    if not bool(getattr(args, "no_set_active", False)):
        with contextlib.suppress(OSError):
            active_instance_file = str(write_active_instance(target_dir))

    data = {
        "instance_dir": str(target_dir),
        "config_file": str(saved_path),
        "active_instance_file": active_instance_file,
        "backed_up_config": backed_up_config,
        "created": created,
        "preserved": preserved,
        "coordinator_agent": cfg.coordinator_agent.to_persisted_dict(),
        "worker_agent": cfg.worker_agent.to_persisted_dict(),
        "backends": cfg.backends.model_dump(),
        "verified_agent_capabilities": cfg.verified_agent_capabilities,
        "probe": probe_dict,
    }
    if args.json:
        _emit_json(
            _envelope(
                ok=probe_passed,
                command="init",
                data=data,
                error_code=probe_error_code,
                reason="Coordinator agent probe failed during init." if not probe_passed else None,
                next_action=(
                    probe_next_action
                    if not probe_passed
                    else "Add any required API keys to ./.env, then run `afterslowly doctor --json`."
                ),
            )
        )
    else:
        print(f"Initialized After Slowly instance in: {target_dir}")
        print(f"  Config      : {saved_path}")
        print(
            f"  Coordinator : {cfg.coordinator_agent.plugin} (model={cfg.coordinator_agent.model})"
        )
        print(
            f"  Speech      : asr={cfg.backends.asr}, turn_detector={cfg.backends.turn_detector}, tts={cfg.backends.tts}"
        )
        print("Next step: put secrets in ./.env, then run `afterslowly doctor --json`.")
    return EXIT_OK if probe_passed else EXIT_RUNTIME_ERROR


def _uses_local_mlx(cfg: AppConfig) -> bool:
    return any(
        "mlx" in b.lower()
        for b in (cfg.backends.asr, cfg.backends.turn_detector, cfg.backends.tts)
    )


def _extract_health_error(health_payload: dict[str, Any] | None) -> str | None:
    if not isinstance(health_payload, dict):
        return None
    direct = health_payload.get("error")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    model_errors = health_payload.get("model_errors")
    if isinstance(model_errors, dict) and model_errors:
        parts = [f"{k}: {v}" for k, v in model_errors.items() if v]
        if parts:
            return "; ".join(parts)
    models = health_payload.get("models")
    if isinstance(models, dict):
        parts = [
            f"{k}: {info['error']}"
            for k, info in models.items()
            if isinstance(info, dict) and info.get("error")
        ]
        if parts:
            return "; ".join(parts)
    return None


def _launch_daemon_service(
    *,
    command: str,
    label: str,
    subcommand: str,
    cfg: AppConfig,
    host: str,
    port: int,
    pid_name: str,
    log_name: str,
    health_path: str,
    timeout_s: float,
    no_wait: bool,
    use_json: bool,
    is_ready: Callable[[int, dict[str, Any]], bool],
    is_fatal: Callable[[int, dict[str, Any]], str | None],
    headers: dict[str, str] | None = None,
    extra_data: dict[str, Any] | None = None,
    uses_local_mlx: bool = False,
    strip_env_keys: Sequence[str] = (),
    extra_env: dict[str, str] | None = None,
    stop_hint: str,
    status_hint: str,
    ready_next_action: str,
) -> int:
    """Spawn a detached daemon process, write PID/log files, and wait by default for readiness."""
    pid_file = cfg.logs_dir / pid_name
    log_file = cfg.logs_dir / log_name
    existing_pid = _read_pid_file(pid_file)
    if _is_pid_alive(existing_pid):
        data = {"pid": existing_pid, "pid_file": str(pid_file), "log_file": str(log_file)}
        if use_json:
            _emit_json(
                _envelope(
                    ok=False,
                    command=command,
                    data=data,
                    error_code="ALREADY_RUNNING",
                    reason=f"{label} daemon is already running with PID {existing_pid}.",
                    next_action=f"Run `{status_hint}` or `{stop_hint}` before starting again.",
                )
            )
        else:
            print(f"{label} daemon already running (PID {existing_pid}).")
        return EXIT_RUNTIME_ERROR
    if pid_file.exists():
        with contextlib.suppress(OSError):
            pid_file.unlink()

    env = dict(os.environ)
    for key in strip_env_keys:
        env.pop(key, None)
    env.pop(_POST_RESTART_ENV, None)
    env.pop(_POST_RESTART_AT_ENV, None)
    env.pop(_POST_RESTART_ANNOUNCE_ENV, None)
    if extra_env:
        env.update(extra_env)
    resolved_cfg = str(cfg.config_file.expanduser().resolve())
    env["DUPLEX_CONFIG_FILE"] = resolved_cfg
    child_cmd = [
        sys.executable,
        "-m",
        "afterslowly.runtime.cli",
        subcommand,
        "--host",
        host,
        "--port",
        str(port),
        "--config-file",
        resolved_cfg,
    ]
    proc = _spawn_daemon_process(
        cmd=child_cmd,
        cwd=cfg.instance_dir,
        pid_file=pid_file,
        log_file=log_file,
        env=env,
        port=port,
    )

    p_host = _probe_host(host)
    health_url = f"http://{p_host}:{port}{health_path}"
    base_data: dict[str, Any] = {
        "pid": proc.pid,
        "host": host,
        "port": port,
        "health_url": health_url,
        "pid_file": str(pid_file),
        "log_file": str(log_file),
        **(extra_data or {}),
    }

    if no_wait:
        data = {**base_data, "waited": False}
        if use_json:
            _emit_json(
                _envelope(
                    ok=True,
                    command=command,
                    data=data,
                    next_action=f"Poll `{status_hint}` until `ready` is true.",
                )
            )
        else:
            print(f"Started {label.lower()} daemon (PID {proc.pid}) without waiting. Health: {health_url}")
        return EXIT_OK

    ready_ok, err_tag, health_payload = _wait_for_daemon_ready(
        proc=proc,
        health_url=health_url,
        timeout_s=timeout_s,
        is_ready=is_ready,
        is_fatal=is_fatal,
        headers=headers,
    )
    data = {**base_data, "waited": True, "ready": ready_ok, "health": health_payload}
    if ready_ok:
        if use_json:
            _emit_json(
                _envelope(ok=True, command=command, data=data, next_action=ready_next_action)
            )
        else:
            print(f"{label} daemon ready (PID {proc.pid}) at http://{p_host}:{port}")
        return EXIT_OK

    log_tail = _tail_log_file(log_file)
    tail_suffix = f" Log tail: {log_tail}" if log_tail else ""
    if err_tag and err_tag.startswith("DAEMON_EXITED_EARLY"):
        error_code = "DAEMON_EXITED_EARLY"
        reason = f"{label} exited before becoming ready ({err_tag}).{tail_suffix}"
        with contextlib.suppress(OSError):
            if pid_file.exists():
                pid_file.unlink()
        next_action = f"Inspect {log_file} and run `afterslowly doctor --json`."
    elif err_tag and err_tag.endswith("_LOAD_ERROR"):
        error_code = err_tag
        # Clean up zombie daemon process & PID file immediately on fatal load failure
        _terminate_pid(proc.pid, timeout_s=5.0, force=True)
        with contextlib.suppress(OSError):
            if pid_file.exists():
                pid_file.unlink()
        health_err = _extract_health_error(health_payload)
        if health_err:
            reason = f"{label} failed to load backends: {health_err}"
        else:
            reason = f"{label} failed to load backends.{tail_suffix}"
        next_action = (
            f"Fix the backend error above (inspect {log_file} if needed) and run `afterslowly doctor --json`."
        )
    else:
        error_code = "START_TIMEOUT"
        dl_note = (
            " First-run local MLX speech models (~2 GB) may still be downloading in the background."
            if uses_local_mlx
            else " Models may still be downloading or loading in the background."
        )
        reason = (
            f"Timed out after {timeout_s:.1f}s waiting for {health_url} ready=true."
            f"{dl_note}{tail_suffix}"
        )
        next_action = (
            f"Models may still be downloading in the background — inspect {log_file}, "
            f"poll `{status_hint}`, or stop via `{stop_hint}` (PID {proc.pid})."
        )

    if use_json:
        _emit_json(
            _envelope(
                ok=False,
                command=command,
                data=data,
                error_code=error_code,
                reason=reason,
                next_action=next_action,
            )
        )
    else:
        print(f"Failed to start {label.lower()} daemon [{error_code}]: {reason}")
        print(f"Next: {next_action}")
    return EXIT_RUNTIME_ERROR


def _cmd_start(
    args: argparse.Namespace,
    _registry: PluginRegistry,
    *,
    command_override: str | None = None,
    extra_data_override: dict[str, Any] | None = None,
    preloaded_dotenv_keys: Sequence[str] | None = None,
    post_restart: bool = False,
    post_restart_announce: str | None = None,
) -> int:
    command_name = command_override or ("serve" if args.command == "serve" else "start")
    resolved_cfg_path = resolve_config_path(args.config_file)
    newly_loaded_dotenv_keys = list(
        load_dotenv_if_present(resolved_cfg_path.parent / ".env").keys()
    )
    loaded_dotenv_keys = list(
        dict.fromkeys([*(preloaded_dotenv_keys or ()), *newly_loaded_dotenv_keys])
    )
    cfg = _load_app_config(args.config_file, strict=True)
    if not cfg.config_file.exists() and _is_source_repo_root(cfg.instance_dir):
        init_cmd = _recommended_init_command(cfg.config_file)
        reason = f"No config.json found in source repository root {cfg.instance_dir}."
        next_action = f"Run `{init_cmd}` to initialize an instance directory."
        if getattr(args, "json", False):
            _emit_json(
                _envelope(
                    ok=False,
                    command=command_name,
                    data={"config_file": str(cfg.config_file), "instance_dir": str(cfg.instance_dir)},
                    error_code="CONFIG_MISSING",
                    reason=reason,
                    next_action=next_action,
                )
            )
        else:
            print(f"Error: {reason}\nNext: {next_action}")
        return EXIT_RUNTIME_ERROR

    host = args.host or cfg.host
    port = int(args.port if args.port is not None else cfg.port)
    cfg.host, cfg.port = host, port

    if not bool(getattr(args, "daemon", False)):
        import uvicorn

        from afterslowly.runtime.server import create_app

        resolved_cfg_str = str(cfg.config_file.expanduser().resolve())
        env_post_restart, env_post_announce, env_post_at = _pop_post_restart_handoff()
        effective_post_restart = bool(post_restart or env_post_restart)
        effective_post_announce = sanitize_restart_announce(post_restart_announce) or env_post_announce
        effective_post_at = env_post_at if env_post_restart else (time.time() if effective_post_restart else None)

        os.environ["AFTERSLOWLY_RUNTIME_PID"] = str(os.getpid())
        os.environ["AFTERSLOWLY_INSTANCE_DIR"] = str(cfg.instance_dir.resolve())
        os.environ["DUPLEX_CONFIG_FILE"] = resolved_cfg_str

        pid_file = cfg.logs_dir / "runtime.pid"
        cur_pid, cur_port = _read_pid_and_port(pid_file)
        if cur_pid is not None and cur_pid != os.getpid() and _is_pid_alive(cur_pid):
            owns_pid_file = False
        else:
            owns_pid_file = True
            if cur_pid != os.getpid() or cur_port != port:
                with contextlib.suppress(OSError):
                    pid_file.parent.mkdir(parents=True, exist_ok=True)
                    pid_file.write_text(f"{os.getpid()}\n{port}\n", encoding="utf-8")

        app = create_app(
            config=cfg,
            post_restart_pending=effective_post_restart,
            post_restart_announce=effective_post_announce,
            post_restart_at=effective_post_at,
        )
        uv_config = uvicorn.Config(
            app,
            host=host,
            port=port,
            ws_ping_interval=20,
            ws_ping_timeout=20,
            timeout_graceful_shutdown=3,
        )
        server = uvicorn.Server(uv_config)
        app.state.uvicorn_server = server
        try:
            server.run()
        finally:
            if (
                owns_pid_file
                and not getattr(app.state, "restart_requested", False)
                and _read_pid_file(pid_file) == os.getpid()
            ):
                with contextlib.suppress(OSError):
                    pid_file.unlink()
        if getattr(app.state, "restart_requested", False):
            _exec_self_restart(
                host=host,
                port=port,
                config_file=cfg.config_file,
                loaded_dotenv_keys=loaded_dotenv_keys,
                announce=getattr(app.state, "restart_announce", None),
            )
        return EXIT_OK

    uses_mlx = _uses_local_mlx(cfg)
    raw_timeout = getattr(args, "timeout", None)
    timeout_s = float(raw_timeout) if raw_timeout is not None else (180.0 if uses_mlx else 30.0)

    daemon_extra_env: dict[str, str] | None = None
    if post_restart:
        daemon_extra_env = {
            _POST_RESTART_ENV: "1",
            _POST_RESTART_AT_ENV: f"{time.time():.6f}",
        }
        cleaned_announce = sanitize_restart_announce(post_restart_announce)
        if cleaned_announce is not None:
            daemon_extra_env[_POST_RESTART_ANNOUNCE_ENV] = cleaned_announce

    p_host = _probe_host(host)
    extra_data = {"ws_url": f"ws://{p_host}:{port}/ws/duplex?v=1", **(extra_data_override or {})}
    return _launch_daemon_service(
        command=command_name,
        label="Runtime",
        subcommand="start",
        cfg=cfg,
        host=host,
        port=port,
        pid_name="runtime.pid",
        log_name="runtime.log",
        health_path="/health",
        timeout_s=timeout_s,
        no_wait=bool(args.no_wait),
        use_json=bool(args.json),
        is_ready=lambda code, p: code == 200 and p.get("ready") is True,
        is_fatal=lambda _c, p: "RUNTIME_LOAD_ERROR" if p.get("phase") == "error" else None,
        extra_data=extra_data,
        uses_local_mlx=uses_mlx,
        strip_env_keys=loaded_dotenv_keys,
        extra_env=daemon_extra_env,
        stop_hint="afterslowly stop --json",
        status_hint="afterslowly status --json",
        ready_next_action=f"Launch AfterSlowly.app (`open -a AfterSlowly` -> http://{p_host}:{port}) or check `afterslowly status --json`.",
    )


def _cmd_stop(args: argparse.Namespace, _registry: PluginRegistry) -> int:
    op_config_file = _resolve_operational_config_file(
        args.config_file, is_worker=bool(args.worker)
    )
    cfg = _load_app_config(op_config_file, strict=False)
    default_pid_name = "worker.pid" if args.worker else "runtime.pid"
    pid_file = Path(args.pid_file).expanduser() if args.pid_file else (cfg.logs_dir / default_pid_name)
    pid, pid_port = _read_pid_and_port(pid_file)

    if pid is None or not _is_pid_alive(pid):
        if pid_file.exists():
            with contextlib.suppress(OSError):
                pid_file.unlink()
        data = {
            "stopped": False,
            "was_running": False,
            "pid": pid,
            "port": pid_port,
            "pid_file": str(pid_file),
        }
        if not args.worker and _is_source_repo_root(cfg.instance_dir):
            stop_next = f"Run `{_recommended_init_command(cfg.config_file)}` to initialize an instance directory."
        elif args.worker:
            stop_next = "Run `afterslowly worker --daemon --json` to launch the speech worker."
        else:
            stop_next = "Run `afterslowly start --daemon --json` to launch the runtime."
        if args.json:
            _emit_json(
                _envelope(
                    ok=True,
                    command="stop",
                    data=data,
                    next_action=stop_next,
                )
            )
        else:
            print("No running daemon found.")
        return EXIT_OK

    stopped = _terminate_pid(pid, timeout_s=args.timeout, force=bool(args.force))
    if stopped and pid_file.exists():
        with contextlib.suppress(OSError):
            pid_file.unlink()

    data = {
        "stopped": stopped,
        "was_running": True,
        "pid": pid,
        "port": pid_port,
        "pid_file": str(pid_file),
    }
    if stopped:
        if args.json:
            _emit_json(
                _envelope(
                    ok=True,
                    command="stop",
                    data=data,
                )
            )
        else:
            print(f"Stopped daemon (PID {pid}).")
        return EXIT_OK

    next_action = f"Retry `afterslowly stop --force --json` to terminate PID {pid}."
    if args.json:
        _emit_json(
            _envelope(
                ok=False,
                command="stop",
                data=data,
                error_code="STOP_TIMEOUT",
                reason=f"Process {pid} did not exit within {args.timeout:.1f}s after SIGTERM.",
                next_action=next_action,
            )
        )
    else:
        print(f"Process {pid} did not stop in time. Next: {next_action}")
    return EXIT_RUNTIME_ERROR


def _cmd_restart(args: argparse.Namespace, registry: PluginRegistry) -> int:
    is_worker = bool(getattr(args, "worker", False))
    op_config_file = _resolve_operational_config_file(
        args.config_file, is_worker=is_worker
    )
    preloaded_dotenv_keys = list(
        load_dotenv_if_present(resolve_config_path(op_config_file).parent / ".env").keys()
    )
    cfg = _load_app_config(op_config_file, strict=not is_worker)
    if args.config_file is None and op_config_file is not None:
        args.config_file = str(op_config_file)
    if not is_worker and not cfg.config_file.exists() and _is_source_repo_root(cfg.instance_dir):
        init_cmd = _recommended_init_command(cfg.config_file)
        reason = f"No config.json found in source repository root {cfg.instance_dir}."
        next_action = f"Run `{init_cmd}` to initialize an instance directory."
        if args.json:
            _emit_json(
                _envelope(
                    ok=False,
                    command="restart",
                    data={"config_file": str(cfg.config_file), "instance_dir": str(cfg.instance_dir)},
                    error_code="CONFIG_MISSING",
                    reason=reason,
                    next_action=next_action,
                )
            )
        else:
            print(f"Error: {reason}\nNext: {next_action}")
        return EXIT_RUNTIME_ERROR

    default_pid_name = "worker.pid" if is_worker else "runtime.pid"
    pid_file = Path(args.pid_file).expanduser() if args.pid_file else (cfg.logs_dir / default_pid_name)
    existing_pid, existing_port = _read_pid_and_port(pid_file)
    was_running = _is_pid_alive(existing_pid)

    announce_text = sanitize_restart_announce(getattr(args, "announce", None))

    def _schedule_self_restart(source: str) -> int:
        trigger_file = write_restart_request(
            cfg.logs_dir,
            reason="config_updated",
            source=source,
            announce=announce_text,
        )
        data: dict[str, Any] = {
            "restarted": True,
            "was_running": True,
            "mode": "self_exec",
            "scheduled": True,
            "pid": existing_pid,
            "port": existing_port if existing_port is not None else cfg.port,
            "config_file": str(cfg.config_file),
            "trigger_file": str(trigger_file),
        }
        if announce_text is not None:
            data["announce"] = announce_text
        next_action = (
            "Briefly tell the user the service is restarting and will reconnect "
            "automatically in a few seconds, then end your turn."
        )
        if args.json:
            _emit_json(
                _envelope(
                    ok=True,
                    command="restart",
                    data=data,
                    next_action=next_action,
                )
            )
        else:
            print(
                f"Scheduled graceful in-place restart for runtime (PID {existing_pid}) via {trigger_file}."
            )
        return EXIT_OK

    if was_running and existing_pid is not None:
        if not is_worker:
            is_self_restart = (
                bool(getattr(args, "graceful", False))
                or os.environ.get("AFTERSLOWLY_RUNTIME_PID", "").strip() == str(existing_pid)
                or _is_ancestor_pid(existing_pid)
            )
            if is_self_restart:
                return _schedule_self_restart("cli_self_restart")

        try:
            stopped = _terminate_pid(
                existing_pid,
                timeout_s=float(getattr(args, "stop_timeout", 10.0)),
                force=bool(getattr(args, "force", False)),
                raise_on_permission_error=not is_worker,
            )
        except PermissionError:
            return _schedule_self_restart("cli_eperm_fallback")

        if not stopped:
            next_action = f"Retry `afterslowly stop {'--worker ' if is_worker else ''}--force --json` to terminate PID {existing_pid}."
            if args.json:
                _emit_json(
                    _envelope(
                        ok=False,
                        command="restart",
                        data={
                            "stopped": False,
                            "was_running": True,
                            "previous_pid": existing_pid,
                            "pid_file": str(pid_file),
                        },
                        error_code="STOP_TIMEOUT",
                        reason=f"Process {existing_pid} did not exit within {getattr(args, 'stop_timeout', 10.0):.1f}s after SIGTERM.",
                        next_action=next_action,
                    )
                )
            else:
                print(f"Process {existing_pid} did not stop in time. Next: {next_action}")
            return EXIT_RUNTIME_ERROR
        if pid_file.exists():
            with contextlib.suppress(OSError):
                pid_file.unlink()
    elif pid_file.exists():
        with contextlib.suppress(OSError):
            pid_file.unlink()

    if not is_worker and bool(getattr(args, "graceful", False)) and not was_running:
        reason = f"No running runtime daemon found (checked {pid_file})."
        next_action = "Run `afterslowly start --daemon --json` to launch the runtime."
        data = {
            "restarted": False,
            "was_running": False,
            "scheduled": False,
            "pid": existing_pid,
            "port": existing_port if existing_port is not None else cfg.port,
            "config_file": str(cfg.config_file),
            "pid_file": str(pid_file),
        }
        if args.json:
            _emit_json(
                _envelope(
                    ok=False,
                    command="restart",
                    data=data,
                    error_code="NOT_RUNNING",
                    reason=reason,
                    next_action=next_action,
                )
            )
        else:
            print(f"Error: {reason}\nNext: {next_action}")
        return EXIT_RUNTIME_ERROR

    if args.port is None and existing_port is not None:
        args.port = existing_port

    restart_meta = {
        "restarted": True,
        "was_running": was_running,
        "previous_pid": existing_pid,
    }
    if is_worker:
        if args.host is None:
            args.host = "0.0.0.0"
        if args.port is None:
            args.port = 8766
        if args.timeout is None:
            args.timeout = 30.0
        return _cmd_worker(
            args,
            registry,
            command_override="restart",
            extra_data_override=restart_meta,
        )
    return _cmd_start(
        args,
        registry,
        command_override="restart",
        extra_data_override=restart_meta,
        preloaded_dotenv_keys=preloaded_dotenv_keys,
        post_restart=was_running,
        post_restart_announce=announce_text if was_running else None,
    )


def _cmd_status(args: argparse.Namespace, _registry: PluginRegistry) -> int:
    is_worker = bool(args.worker)
    op_config_file = _resolve_operational_config_file(
        args.config_file, is_worker=is_worker
    )
    cfg = _load_app_config(op_config_file, strict=False)
    default_pid_name = "worker.pid" if is_worker else "runtime.pid"
    default_log_name = "worker.log" if is_worker else "runtime.log"
    pid_file = Path(args.pid_file).expanduser() if args.pid_file else (cfg.logs_dir / default_pid_name)
    log_file = cfg.logs_dir / default_log_name

    pid, pid_port = _read_pid_and_port(pid_file)
    pid_alive = _is_pid_alive(pid)

    host = args.host or ("127.0.0.1" if is_worker else cfg.host)
    if args.port is not None:
        port = int(args.port)
    elif pid_port is not None:
        port = int(pid_port)
    else:
        port = 8766 if is_worker else int(cfg.port)
    p_host = _probe_host(host)
    health_path = "/v1/health" if is_worker else "/health"
    health_url = f"http://{p_host}:{port}{health_path}"

    headers: dict[str, str] | None = None
    if is_worker:
        token = os.environ.get(
            cfg.backends.remote_token_env or "DUPLEX_WORKER_TOKEN", ""
        ).strip()
        if token:
            headers = {"Authorization": f"Bearer {token}"}

    status_code, health_payload, health_err = _fetch_http_json(
        health_url, timeout_s=args.timeout, headers=headers
    )
    reachable = status_code is not None and health_payload is not None
    ready = bool(status_code == 200 and (health_payload or {}).get("ready", False))
    running = pid_alive or reachable
    phase = (
        str(health_payload.get("phase"))
        if isinstance(health_payload, dict) and health_payload.get("phase") is not None
        else ("ready" if ready else ("starting" if pid_alive else "stopped"))
    )

    if ready:
        status_next_action: str | None = None
    elif running and phase == "error":
        status_next_action = (
            "Run `afterslowly stop --worker --json && afterslowly doctor --json`."
            if is_worker
            else "Run `afterslowly stop --json && afterslowly doctor --json`."
        )
    elif running and phase in ("loading", "starting"):
        status_next_action = (
            f"Wait for models to finish loading and re-check `afterslowly status"
            f"{' --worker' if is_worker else ''} --json` (or inspect {log_file})."
        )
    elif not is_worker and _is_source_repo_root(cfg.instance_dir):
        status_next_action = f"Run `{_recommended_init_command(cfg.config_file)}` to initialize an instance directory."
    elif is_worker:
        status_next_action = "Run `afterslowly worker --daemon --json` to start the speech worker."
    else:
        status_next_action = "Run `afterslowly start --daemon --json` to start the runtime."

    data = {
        "running": running,
        "ready": ready,
        "phase": phase,
        "pid": pid,
        "port": port,
        "pid_alive": pid_alive,
        "pid_file": str(pid_file),
        "log_file": str(log_file),
        "health_url": health_url,
        "reachable": reachable,
        "http_status": status_code,
        "health": health_payload,
        "health_error": health_err if not reachable else None,
    }
    if args.json:
        _emit_json(
            _envelope(
                ok=True,
                command="status",
                data=data,
                next_action=status_next_action,
            )
        )
    else:
        print(
            f"Status: running={running} ready={ready} phase={phase} pid={pid} ({health_url})"
        )
    return EXIT_OK


def _cmd_worker(
    args: argparse.Namespace,
    _registry: PluginRegistry,
    *,
    command_override: str | None = None,
    extra_data_override: dict[str, Any] | None = None,
) -> int:
    cfg = _load_app_config(args.config_file, strict=False)
    ensure_instance_dir_on_sys_path(cfg.instance_dir)
    host = args.host or "0.0.0.0"
    port = int(args.port)

    if not args.daemon:
        from afterslowly.speech.worker import run_worker

        run_worker(host=host, port=port)
        return EXIT_OK

    headers: dict[str, str] | None = None
    token = os.environ.get(
        cfg.backends.remote_token_env or "DUPLEX_WORKER_TOKEN", ""
    ).strip()
    if token:
        headers = {"Authorization": f"Bearer {token}"}

    def _worker_fatal(_code: int, payload: dict[str, Any]) -> str | None:
        if payload.get("status") == "error":
            return "WORKER_LOAD_ERROR"
        models = payload.get("models")
        if isinstance(models, dict) and any(
            isinstance(info, dict) and info.get("error") for info in models.values()
        ):
            return "WORKER_LOAD_ERROR"
        return None

    p_host = _probe_host(host)
    return _launch_daemon_service(
        command=command_override or "worker",
        label="Speech worker",
        subcommand="worker",
        cfg=cfg,
        host=host,
        port=port,
        pid_name="worker.pid",
        log_name="worker.log",
        health_path="/v1/health",
        timeout_s=args.timeout,
        no_wait=bool(args.no_wait),
        use_json=bool(args.json),
        is_ready=lambda code, p: code == 200 and p.get("ready") is True,
        is_fatal=_worker_fatal,
        headers=headers,
        extra_data=extra_data_override,
        stop_hint="afterslowly stop --worker --json",
        status_hint="afterslowly status --worker --json",
        ready_next_action=f"Point thin clients to `backends.remote_url = http://{p_host}:{port}`.",
    )


# ---------------------------------------------------------------------------
# Parser construction & entrypoint
# ---------------------------------------------------------------------------


def _add_json_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit structured JSON envelope to stdout (zero stray stderr).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _AgentArgumentParser(
        prog="afterslowly",
        description=(
            "After Slowly — Agent-First CLI for full-duplex voice runtime, "
            "capability probing, and LAN speech workers.\n\n"
            "Examples:\n"
            "  afterslowly guide --json\n"
            "  afterslowly init ./my-afterslowly --json\n"
            "  afterslowly start --daemon --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit structured JSON envelope to stdout (zero stray stderr).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # guide
    p_guide = subparsers.add_parser(
        "guide",
        help="Print concise machine-readable Agent cold-start contract.",
        description=(
            "Print the Agent cold-start workflow, layout, exit codes, and wire protocol.\n\n"
            "Examples:\n"
            "  afterslowly guide --json\n"
            "  afterslowly guide"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_json_flag(p_guide)

    # discover
    p_disc = subparsers.add_parser(
        "discover",
        help="Detect hardware, local CLIs, API-key presence, plugins, and recommended preset.",
        description=(
            "Read-only environment & plugin discovery (never exposes raw secrets).\n\n"
            "Examples:\n"
            "  afterslowly discover --json\n"
            "  afterslowly discover --no-local-endpoints --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_disc.add_argument("--config-file", default=None, help="Override config.json path.")
    p_disc.add_argument(
        "--no-local-endpoints",
        action="store_true",
        help="Skip local TCP checks for Ollama / LM Studio.",
    )
    _add_json_flag(p_disc)

    # init
    p_init = subparsers.add_parser(
        "init",
        help="Scaffold minimal 8-item User Space instance directory (non-interactive by default).",
        description=(
            "Scaffold pyproject.toml, config.json, .env, .gitignore, AGENTS.md, "
            "connectors/, sessions/, and logs/.\n\n"
            "Examples:\n"
            "  afterslowly init . --json\n"
            "  afterslowly init ./my-afterslowly --remote-url http://192.168.1.50:8766 --json\n"
            "  afterslowly init . --coordinator connectors.demo:DemoAgent --probe --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_init.add_argument(
        "dir",
        nargs="?",
        default=".",
        help="Target instance directory (default: current working directory).",
    )
    p_init.add_argument(
        "--interactive",
        action="store_true",
        help="Opt in to interactive stdin prompts (TTY only; non-interactive is default).",
    )
    p_init.add_argument(
        "--non-interactive",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    p_init.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing scaffold files and back up broken config.json to config.json.bak.",
    )
    p_init.add_argument(
        "--no-set-active",
        action="store_true",
        help="Do not update ~/.config/afterslowly/active-instance pointer.",
    )
    p_init.add_argument(
        "--coordinator",
        default=None,
        help="Coordinator preset/plugin ID (openai, ollama, lmstudio, deepseek, openrouter, groq, or connectors.mod:Class).",
    )
    p_init.add_argument("--coordinator-provider", default=None, help="Coordinator provider name.")
    p_init.add_argument("--coordinator-model", default=None, help="Coordinator model ID.")
    p_init.add_argument("--coordinator-base-url", default=None, help="Coordinator HTTP base URL.")
    p_init.add_argument("--api-key-env", default=None, help="Coordinator API key env var name (never raw secret).")
    p_init.add_argument("--worker", default=None, help="Worker plugin ID or connectors.mod:Class (or 'none').")
    p_init.add_argument(
        "--worker-mode",
        choices=_VALID_WORKER_MODES,
        default=None,
        help="Worker execution mode.",
    )
    p_init.add_argument("--worker-provider", default=None, help="Worker provider name.")
    p_init.add_argument("--worker-model", default=None, help="Worker model ID.")
    p_init.add_argument("--worker-isolation", default=None, help="Worker isolation mode (e.g. 'worktree').")
    p_init.add_argument("--remote-url", default=None, help="Remote LAN speech worker URL (sets speech backends to remote-http).")
    p_init.add_argument("--remote-token-env", default=None, help="Env var holding remote worker Bearer token.")
    p_init.add_argument("--asr", default=None, help="Override ASR plugin ID.")
    p_init.add_argument("--turn-detector", default=None, help="Override TurnDetector plugin ID.")
    p_init.add_argument("--tts", default=None, help="Override TTS plugin ID.")
    p_init.add_argument("--probe", action="store_true", help="Run isolated P1–P8 probe before saving.")
    p_init.add_argument("--probe-tools", action="store_true", help="Include read-only tool check (P8) with --probe.")
    p_init.add_argument("--timeout", type=float, default=15.0, help="Per-step probe timeout in seconds.")
    p_init.add_argument("--no-local-endpoints", action="store_true", help="Skip local TCP checks.")
    p_init.add_argument("--config-file", default=None, help="Override config.json path.")
    _add_json_flag(p_init)

    # probe
    p_probe = subparsers.add_parser(
        "probe",
        help="Run isolated P1–P8 capability self-check against a DialogueAgent or WorkerBackend plugin.",
        description=(
            "Run isolated agent (P1–P8) or worker smoke self-checks without touching ./sessions/.\n\n"
            "Examples:\n"
            "  afterslowly probe --json\n"
            "  afterslowly probe --plugin connectors.demo:DemoAgent --json\n"
            "  afterslowly probe --kind worker --plugin connectors.demo:DemoWorker --json\n"
            "  afterslowly probe --plugin openai-compatible --model gpt-4o-mini --api-key-env OPENAI_API_KEY --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_probe.add_argument(
        "--kind",
        choices=("auto", "agent", "worker"),
        default="auto",
        help="Plugin kind to probe: auto (default), agent (DialogueAgent), or worker (WorkerBackend).",
    )
    p_probe.add_argument("--plugin", default=None, help="Plugin ID or connectors.mod:Class.")
    p_probe.add_argument("--provider", default=None, help="Optional provider override.")
    p_probe.add_argument("--model", default=None, help="Optional model override.")
    p_probe.add_argument("--base-url", default=None, help="Optional HTTP base_url override.")
    p_probe.add_argument("--api-key-env", default=None, help="Optional API-key env var name.")
    p_probe.add_argument("--option", action="append", default=None, help="Adapter option (repeatable).")
    p_probe.add_argument("--probe-tools", action="store_true", help="Include read-only tool check (P8).")
    p_probe.add_argument(
        "--startup-only",
        action="store_true",
        help="Run only startup & health check (P1), skipping live LLM turns (P2–P8).",
    )
    p_probe.add_argument("--timeout", type=float, default=15.0, help="Per-step timeout in seconds.")
    p_probe.add_argument("--cancel-budget-ms", type=float, default=500.0, help="Ideal cancel latency budget in ms.")
    p_probe.add_argument("--config-file", default=None, help="Override config.json path.")
    _add_json_flag(p_probe)

    # doctor
    p_doc = subparsers.add_parser(
        "doctor",
        help="Run environment discovery, config validation, speech health, and optional live probe.",
        description=(
            "Single-command diagnostics for config, speech backends, LAN worker, and coordinator agent.\n\n"
            "Examples:\n"
            "  afterslowly doctor --json\n"
            "  afterslowly doctor --skip-probe --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_doc.add_argument("--skip-probe", action="store_true", help="Skip live coordinator agent P1–P8 probe.")
    p_doc.add_argument("--probe-tools", action="store_true", help="Include read-only tool check (P8).")
    p_doc.add_argument("--timeout", type=float, default=15.0, help="Per-step probe timeout in seconds.")
    p_doc.add_argument("--no-local-endpoints", action="store_true", help="Skip local TCP checks.")
    p_doc.add_argument("--config-file", default=None, help="Override config.json path.")
    _add_json_flag(p_doc)

    # start
    p_start = subparsers.add_parser(
        "start",
        help="Start the full-duplex voice runtime (:8765), foreground or --daemon.",
        description=(
            "Start the runtime server. Pass --daemon in Agent shells so it waits for "
            "GET /health ready=true and returns JSON cleanly.\n\n"
            "Examples:\n"
            "  afterslowly start --daemon --json\n"
            "  afterslowly start --daemon --port 8765 --timeout 30 --json\n"
            "  afterslowly start --host 127.0.0.1 --port 8765"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_start.add_argument("--host", default=None, help="Bind host (default from config: 127.0.0.1).")
    p_start.add_argument("--port", type=int, default=None, help="Bind port (default from config: 8765).")
    p_start.add_argument("--daemon", action="store_true", help="Run detached in background and write logs/runtime.pid.")
    p_start.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Readiness wait timeout in seconds (default 180 for local MLX, 30 otherwise).",
    )
    p_start.add_argument("--no-wait", action="store_true", help="Return immediately after spawning daemon without waiting for /health.")
    p_start.add_argument("--config-file", default=None, help="Override config.json path.")
    _add_json_flag(p_start)

    # restart
    p_restart = subparsers.add_parser(
        "restart",
        help="Stop any running runtime (or --worker) daemon and start a fresh instance.",
        description=(
            "Gracefully stop the existing daemon (if running) and launch a fresh process.\n\n"
            "Examples:\n"
            "  afterslowly restart --daemon --json\n"
            "  afterslowly restart --daemon --port 8765 --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_restart.add_argument("--host", default=None, help="Bind host (default from config: 127.0.0.1).")
    p_restart.add_argument("--port", type=int, default=None, help="Bind port (preserves previous daemon port if unset).")
    p_restart.add_argument("--daemon", action="store_true", help="Run detached in background and wait for readiness.")
    p_restart.add_argument(
        "--graceful",
        action="store_true",
        help="Schedule an in-place graceful self-restart via logs/.restart-request.json (waits for active turns, keeps same PID).",
    )
    p_restart.add_argument(
        "--announce",
        default=None,
        help="Optional short phrase spoken once via TTS on first reconnect after this restart.",
    )
    p_restart.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Readiness wait timeout in seconds (default 180 for local MLX, 30 otherwise).",
    )
    p_restart.add_argument("--stop-timeout", type=float, default=10.0, help="Graceful stop wait timeout in seconds.")
    p_restart.add_argument("--force", action="store_true", help="Send SIGKILL if SIGTERM times out while stopping.")
    p_restart.add_argument("--no-wait", action="store_true", help="Return immediately after spawning daemon without waiting for /health.")
    p_restart.add_argument("--worker", action="store_true", help="Restart speech worker daemon (logs/worker.pid).")
    p_restart.add_argument("--pid-file", default=None, help="Override PID file path.")
    p_restart.add_argument("--config-file", default=None, help="Override config.json path.")
    _add_json_flag(p_restart)

    # serve (hidden compat alias for foreground start, keeping `duplex serve` working)
    p_serve = subparsers.add_parser(
        "serve",
        help=argparse.SUPPRESS,
        description="Compatibility alias for foreground `afterslowly start`.",
    )
    p_serve.add_argument("--host", default=None, help="Bind host.")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port.")
    p_serve.add_argument("--config-file", default=None, help="Override config.json path.")
    _add_json_flag(p_serve)

    # stop
    p_stop = subparsers.add_parser(
        "stop",
        help="Gracefully stop a running runtime (or --worker) daemon via SIGTERM.",
        description=(
            "Stop daemon tracked by logs/runtime.pid (or logs/worker.pid with --worker).\n\n"
            "Examples:\n"
            "  afterslowly stop --json\n"
            "  afterslowly stop --worker --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_stop.add_argument("--worker", action="store_true", help="Stop speech worker daemon (logs/worker.pid).")
    p_stop.add_argument("--pid-file", default=None, help="Override PID file path.")
    p_stop.add_argument("--timeout", type=float, default=10.0, help="Graceful stop wait timeout in seconds.")
    p_stop.add_argument("--force", action="store_true", help="Send SIGKILL if SIGTERM times out.")
    p_stop.add_argument("--config-file", default=None, help="Override config.json path.")
    _add_json_flag(p_stop)

    # status
    p_status = subparsers.add_parser(
        "status",
        help="Inspect daemon PID liveness and live GET /health snapshot.",
        description=(
            "Combine logs/runtime.pid liveness with GET /health (or /v1/health with --worker).\n\n"
            "Examples:\n"
            "  afterslowly status --json\n"
            "  afterslowly status --port 8765 --json\n"
            "  afterslowly status --worker --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_status.add_argument("--host", default=None, help="Target host to probe.")
    p_status.add_argument("--port", type=int, default=None, help="Target port to probe.")
    p_status.add_argument("--worker", action="store_true", help="Inspect speech worker (logs/worker.pid + /v1/health).")
    p_status.add_argument("--pid-file", default=None, help="Override PID file path.")
    p_status.add_argument("--timeout", type=float, default=2.0, help="Health probe timeout in seconds.")
    p_status.add_argument("--config-file", default=None, help="Override config.json path.")
    _add_json_flag(p_status)

    # worker
    p_worker = subparsers.add_parser(
        "worker",
        help="Start the 4-endpoint LAN speech worker (:8766), foreground or --daemon.",
        description=(
            "Host ASR, TurnDetector, and TTS over the 4-endpoint LAN HTTP protocol.\n\n"
            "Examples:\n"
            "  afterslowly worker --daemon --json\n"
            "  afterslowly worker --host 0.0.0.0 --port 8766 --daemon --timeout 60 --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_worker.add_argument("--host", default="0.0.0.0", help="Bind host (default 0.0.0.0).")
    p_worker.add_argument("--port", type=int, default=8766, help="Bind port (default 8766).")
    p_worker.add_argument("--daemon", action="store_true", help="Run detached in background and write logs/worker.pid.")
    p_worker.add_argument("--timeout", type=float, default=30.0, help="Readiness wait timeout in seconds (default 30).")
    p_worker.add_argument("--no-wait", action="store_true", help="Return immediately without waiting for /v1/health.")
    p_worker.add_argument("--config-file", default=None, help="Override config.json path.")
    _add_json_flag(p_worker)

    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    registry: PluginRegistry | None = None,
) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    want_json = "--json" in raw_argv
    guessed_cmd = _detect_command_from_argv(raw_argv)

    parser = build_parser()
    with _silence_logging_for_json(want_json):
        try:
            args = parser.parse_args(raw_argv)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else EXIT_OK
            return code
        except _CLIArgumentError as exc:
            if want_json:
                _emit_json(
                    _envelope(
                        ok=False,
                        command=guessed_cmd,
                        data={},
                        error_code="INVALID_ARGUMENTS",
                        reason=exc.message,
                        next_action=f"Run `afterslowly {guessed_cmd} --help` to see valid flags."
                        if guessed_cmd in _KNOWN_COMMANDS
                        else "Run `afterslowly --help` to list valid commands.",
                    )
                )
            else:
                sys.stderr.write(f"Error: {exc.message}\n")
            return EXIT_ARG_ERROR

        use_json = bool(getattr(args, "json", False)) or want_json
        args.json = use_json
        cmd = str(args.command)

        handlers: dict[str, Callable[[argparse.Namespace, PluginRegistry], int]] = {
            "guide": _cmd_guide,
            "discover": _cmd_discover,
            "init": _cmd_init,
            "probe": _cmd_probe,
            "doctor": _cmd_doctor,
            "start": _cmd_start,
            "serve": _cmd_start,
            "restart": _cmd_restart,
            "stop": _cmd_stop,
            "status": _cmd_status,
            "worker": _cmd_worker,
        }

        try:
            reg = registry or get_default_registry()
            return handlers[cmd](args, reg)
        except _CLIArgumentError as exc:
            if use_json:
                _emit_json(
                    _envelope(
                        ok=False,
                        command=cmd,
                        data={},
                        error_code="INVALID_ARGUMENTS",
                        reason=exc.message,
                        next_action=f"Run `afterslowly {cmd} --help` to inspect valid options.",
                    )
                )
            else:
                sys.stderr.write(f"Error: {exc.message}\n")
            return EXIT_ARG_ERROR
        except _ConfigSchemaError as exc:
            if use_json:
                _emit_json(
                    _envelope(
                        ok=False,
                        command=cmd,
                        data={"errors": exc.details},
                        error_code="INVALID_CONFIG",
                        reason=exc.message,
                        next_action="Fix ./config.json syntax/schema or re-run `afterslowly init . --force --json` (backs up broken config to config.json.bak).",
                    )
                )
            else:
                sys.stderr.write(f"Config error: {exc.message}\n")
            return EXIT_ARG_ERROR
        except Exception as exc:
            if use_json:
                _emit_json(
                    _envelope(
                        ok=False,
                        command=cmd,
                        data={},
                        error_code="RUNTIME_ERROR",
                        reason=str(exc) or type(exc).__name__,
                        next_action="Run `afterslowly doctor --json` to diagnose the environment.",
                    )
                )
            else:
                sys.stderr.write(f"Error: {exc}\n")
            return EXIT_RUNTIME_ERROR


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
