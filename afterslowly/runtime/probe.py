"""Environment auto-discovery and isolated P1–P8 DialogueAgent capability probe.

Boundary rules:
- Depends ONLY on stdlib and ``afterslowly.core``.
- NEVER imports ``afterslowly.runtime.server``, ``afterslowly.speech``, ``backend.*``,
  or ``mlx*``.
- Strictly read-only & isolated: NEVER reads or writes ``./sessions/`` and NEVER
  exposes raw secret values.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import importlib.util
import inspect
import logging
import os
from pathlib import Path
import platform
import shutil
import socket
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from afterslowly.core.config import (
    LEGACY_XDG_CONFIG_FILE,
    AppConfig,
    load_dotenv_if_present,
    normalize_agent_plugin_id,
    resolve_config_path,
    resolve_instance_dir,
)
from afterslowly.core.interfaces import (
    AgentCapabilities,
    AvailabilityResult,
    DialogueAgent,
    TaskUpdate,
    WorkerBackend,
)
from afterslowly.core.registry import (
    PluginRegistry,
    PluginRegistryError,
    current_platform_tag,
    get_default_registry,
)
from afterslowly.core.spoken_text_filter import SILENT_REPLY_TOKEN, is_silent_token

logger = logging.getLogger(__name__)

ProbeStatus = Literal["pass", "warn", "fail", "skip"]
ProbeTier = Literal["required", "optional"]
ProbeKind = Literal["auto", "agent", "worker"]

DEFAULT_CLI_PROBES: tuple[str, ...] = (
    "uv",
    "ollama",
    "ffmpeg",
    "claude",
    "codex",
    "t3",
    "agy",
)

BUILTIN_OPENAI_COMPAT_KEY_ENVS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "GROQ_API_KEY",
)

EXTERNAL_PROVIDER_KEY_ENVS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
)

DEFAULT_API_KEY_ENVS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "DEEPSEEK_API_KEY",
    "GROQ_API_KEY",
    "DUPLEX_WORKER_TOKEN",
)

DEFAULT_LOCAL_ENDPOINTS: dict[str, tuple[str, int, str]] = {
    "ollama": ("127.0.0.1", 11434, "http://127.0.0.1:11434/v1"),
    "lm_studio": ("127.0.0.1", 1234, "http://127.0.0.1:1234/v1"),
}

_SILENT_TOKEN = SILENT_REPLY_TOKEN


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def ensure_instance_dir_on_sys_path(
    instance_dir: Path | str | None,
) -> Path | None:
    """Ensure the instance root directory is on ``sys.path`` for ``connectors.*`` imports."""
    if instance_dir is None:
        return None
    resolved = Path(instance_dir).expanduser().resolve()
    if not resolved.is_dir():
        return None
    resolved_str = str(resolved)
    if resolved_str not in sys.path:
        sys.path.insert(0, resolved_str)
    return resolved


def _redact_known_secrets(text: str, *, extra_envs: tuple[str, ...] = ()) -> str:
    """Scrub any non-empty known API-key env values if an upstream error echoes them."""
    if not text:
        return text
    redacted = text
    for env_name in (*DEFAULT_API_KEY_ENVS, *extra_envs):
        val = os.environ.get(env_name, "").strip()
        if len(val) >= 6 and val in redacted:
            redacted = redacted.replace(val, f"<REDACTED:{env_name}>")
    return redacted


def _resolve_cli_path(name: str) -> str | None:
    """Locate an executable on PATH or standard user/Homebrew locations."""
    candidates: list[str | None] = []
    if name == "uv":
        candidates.append(os.environ.get("UV_BIN"))
    elif name == "t3":
        candidates.append(os.environ.get("T3_BIN"))
    elif name == "agy":
        candidates.append(os.environ.get("AGY_CLI_PATH"))
        candidates.append(os.environ.get("DUPLEX_AGY_PATH"))

    candidates.extend(
        [
            shutil.which(name),
            str(Path.home() / ".local" / "bin" / name),
            f"/opt/homebrew/bin/{name}",
            f"/usr/local/bin/{name}",
        ]
    )
    for raw in candidates:
        if not raw:
            continue
        expanded = os.path.expanduser(raw)
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
    return None


def _tcp_reachable(host: str, port: int, timeout_s: float = 0.15) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def detect_hardware() -> dict[str, Any]:
    """Inspect local OS, CPU architecture, Python version, and MLX/CUDA availability."""
    tag = current_platform_tag()
    is_apple_silicon = tag == "darwin-arm64"
    mlx_available = _module_available("mlx")
    cuda_available = bool(shutil.which("nvidia-smi"))
    return {
        "platform_tag": tag,
        "os": platform.system(),
        "arch": platform.machine(),
        "python_version": platform.python_version(),
        "is_apple_silicon": is_apple_silicon,
        "mlx_available": mlx_available,
        "cuda_available": cuda_available,
        "recommended_compute": (
            "mlx"
            if (is_apple_silicon and mlx_available)
            else ("cuda" if cuda_available else "cpu")
        ),
    }


def detect_clis(
    cli_names: tuple[str, ...] = DEFAULT_CLI_PROBES,
) -> dict[str, dict[str, Any]]:
    """Probe availability of relevant local CLI executables."""
    result: dict[str, dict[str, Any]] = {}
    for name in cli_names:
        resolved = _resolve_cli_path(name)
        result[name] = {
            "found": resolved is not None,
            "path": resolved,
        }
    return result


def detect_api_key_envs(
    env_names: tuple[str, ...] = DEFAULT_API_KEY_ENVS,
) -> dict[str, dict[str, bool]]:
    """Report boolean presence of known API-key env vars without ever exposing values."""
    return {
        name: {
            "present": bool(os.environ.get(name, "").strip()),
            "builtin_openai_compat": name in BUILTIN_OPENAI_COMPAT_KEY_ENVS,
        }
        for name in env_names
    }


def detect_local_endpoints(
    *,
    timeout_s: float = 0.15,
    enabled: bool = True,
) -> dict[str, dict[str, Any]]:
    """Check whether local OpenAI-compatible inference servers are listening."""
    results: dict[str, dict[str, Any]] = {}
    for name, (host, port, base_url) in DEFAULT_LOCAL_ENDPOINTS.items():
        reachable = _tcp_reachable(host, port, timeout_s=timeout_s) if enabled else False
        results[name] = {
            "reachable": reachable,
            "base_url": base_url,
            "host": host,
            "port": port,
        }
    return results


def _build_recommended_preset(
    *,
    hardware: dict[str, Any],
    api_keys: dict[str, dict[str, bool]],
    local_endpoints: dict[str, dict[str, Any]],
    plugins_catalog: list[dict[str, Any]],
) -> dict[str, Any]:
    """Recommend a clean v3 dual-agent + speech preset with zero hardcoded external harnesses."""
    avail_by_slot: dict[tuple[str, str], bool] = {
        (entry["kind"], entry["plugin_id"]): bool(entry.get("available"))
        for entry in plugins_catalog
    }
    hints: list[str] = []

    mlx_ready = (
        bool(hardware.get("is_apple_silicon"))
        and bool(hardware.get("mlx_available"))
        and avail_by_slot.get(("asr", "qwen3-mlx"), True)
        and avail_by_slot.get(("turn_detector", "qwen-jev-mlx"), True)
        and avail_by_slot.get(("tts", "qwen3-mlx"), True)
    )
    if mlx_ready:
        backends: dict[str, Any] = {
            "asr": "qwen3-mlx",
            "turn_detector": "qwen-jev-mlx",
            "tts": "qwen3-mlx",
            "remote_url": None,
        }
    else:
        backends = {
            "asr": "remote-http",
            "turn_detector": "remote-http",
            "tts": "remote-http",
            "remote_url": None,
        }
        if hardware.get("is_apple_silicon"):
            hints.append(
                "MLX speech dependencies are not installed. Install `afterslowly[mlx]` for local Apple Silicon speech, or set `backends.remote_url` to a LAN speech worker."
            )
        else:
            hints.append(
                "Local MLX speech requires Apple Silicon macOS. Configure `backends.remote_url` pointing to an `afterslowly worker` node."
            )

    ollama_reachable = bool(local_endpoints.get("ollama", {}).get("reachable"))
    lm_studio_reachable = bool(local_endpoints.get("lm_studio", {}).get("reachable"))

    if ollama_reachable:
        coordinator: dict[str, Any] = {
            "plugin": "openai-compatible",
            "provider": "ollama",
            "model": "qwen2.5:7b",
            "base_url": "http://127.0.0.1:11434/v1",
            "api_key_env": None,
            "options": [],
        }
    elif lm_studio_reachable:
        coordinator = {
            "plugin": "openai-compatible",
            "provider": "lm-studio",
            "model": "local-model",
            "base_url": "http://127.0.0.1:1234/v1",
            "api_key_env": None,
            "options": [],
        }
    elif api_keys.get("OPENAI_API_KEY", {}).get("present"):
        coordinator = {
            "plugin": "openai-compatible",
            "provider": "openai",
            "model": "gpt-4o-mini",
            "base_url": "https://api.openai.com/v1",
            "api_key_env": "OPENAI_API_KEY",
            "options": [],
        }
    elif api_keys.get("OPENROUTER_API_KEY", {}).get("present"):
        coordinator = {
            "plugin": "openai-compatible",
            "provider": "openrouter",
            "model": "openai/gpt-4o-mini",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key_env": "OPENROUTER_API_KEY",
            "options": [],
        }
    elif api_keys.get("DEEPSEEK_API_KEY", {}).get("present"):
        coordinator = {
            "plugin": "openai-compatible",
            "provider": "deepseek",
            "model": "deepseek-chat",
            "base_url": "https://api.deepseek.com/v1",
            "api_key_env": "DEEPSEEK_API_KEY",
            "options": [],
        }
    elif api_keys.get("GROQ_API_KEY", {}).get("present"):
        coordinator = {
            "plugin": "openai-compatible",
            "provider": "groq",
            "model": "llama-3.3-70b-versatile",
            "base_url": "https://api.groq.com/openai/v1",
            "api_key_env": "GROQ_API_KEY",
            "options": [],
        }
    else:
        coordinator = {
            "plugin": "openai-compatible",
            "provider": "openai",
            "model": "gpt-4o-mini",
            "base_url": "https://api.openai.com/v1",
            "api_key_env": "OPENAI_API_KEY",
            "options": [],
        }
        detected_external = [
            name
            for name in EXTERNAL_PROVIDER_KEY_ENVS
            if api_keys.get(name, {}).get("present")
        ]
        if detected_external:
            ext_joined = ", ".join(detected_external)
            hints.append(
                f"Detected external provider key(s) ({ext_joined}), which are NOT directly compatible with the built-in `openai-compatible` plugin. "
                "Use an OpenAI-compatible gateway (e.g. OpenRouter/LiteLLM), add a custom DialogueAgent under `connectors/`, "
                "or set a built-in OpenAI-compatible key (OPENAI_API_KEY / DEEPSEEK_API_KEY / OPENROUTER_API_KEY / GROQ_API_KEY) or start Ollama (`ollama serve`)."
            )
        else:
            hints.append(
                "No local LLM server or built-in OpenAI-compatible API key env var detected. "
                "Add OPENAI_API_KEY (or DEEPSEEK_API_KEY / OPENROUTER_API_KEY / GROQ_API_KEY) to ./.env, "
                "start Ollama (`ollama serve`), or add a custom connector under connectors/."
            )

    worker: dict[str, Any] = {
        "enabled": False,
        "mode": "disabled",
        "plugin": "none",
        "provider": None,
        "model": None,
        "options": [],
        "isolation": None,
    }

    return {
        "coordinator_agent": coordinator,
        "worker_agent": worker,
        "backends": backends,
        "hints": hints,
    }


def discover_environment(
    *,
    registry: PluginRegistry | None = None,
    config: AppConfig | None = None,
    config_file: Path | str | None = None,
    cwd: Path | str | None = None,
    check_local_endpoints: bool = True,
    local_endpoint_timeout_s: float = 0.15,
    extra_api_key_envs: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Detect local hardware, CLIs, API-key env presence, plugins, and recommended preset.

    Strictly read-only and secret-safe: raw API key values are never returned.
    """
    t0 = time.perf_counter()
    resolved_cfg = (
        resolve_config_path(config_file, cwd=cwd)
        if config_file is not None
        else (config.config_file if config is not None else resolve_config_path(None, cwd=cwd))
    )
    instance_dir = resolve_instance_dir(resolved_cfg, cwd=cwd)
    # Auto-load sibling .env (setdefault only) so key presence reflects instance .env
    load_dotenv_if_present(instance_dir / ".env")

    reg = registry or get_default_registry()
    hardware = detect_hardware()
    clis = detect_clis()
    env_names = tuple(dict.fromkeys((*DEFAULT_API_KEY_ENVS, *extra_api_key_envs)))
    api_keys = detect_api_key_envs(env_names)
    local_endpoints = detect_local_endpoints(
        timeout_s=local_endpoint_timeout_s,
        enabled=check_local_endpoints,
    )
    plugins_catalog = reg.catalog()
    recommended = _build_recommended_preset(
        hardware=hardware,
        api_keys=api_keys,
        local_endpoints=local_endpoints,
        plugins_catalog=plugins_catalog,
    )

    legacy_exists = LEGACY_XDG_CONFIG_FILE.expanduser().exists()
    config_exists = resolved_cfg.exists()
    discovery_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    detected_builtin_keys = [
        name
        for name in BUILTIN_OPENAI_COMPAT_KEY_ENVS
        if api_keys.get(name, {}).get("present")
    ]
    detected_external_keys = [
        name
        for name in EXTERNAL_PROVIDER_KEY_ENVS
        if api_keys.get(name, {}).get("present")
    ]

    return {
        "detected_at": _utc_now_iso(),
        "discovery_ms": discovery_ms,
        "instance_dir": str(instance_dir),
        "hardware": hardware,
        "clis": clis,
        "api_keys": api_keys,
        "supported_builtin_keys": list(BUILTIN_OPENAI_COMPAT_KEY_ENVS),
        "detected_builtin_keys": detected_builtin_keys,
        "detected_external_keys": detected_external_keys,
        "local_endpoints": local_endpoints,
        "plugins": plugins_catalog,
        "config_status": {
            "config_file": str(resolved_cfg),
            "config_exists": config_exists,
            "legacy_config_exists": legacy_exists,
            "needs_init": not config_exists,
        },
        "recommended_preset": recommended,
    }


# ---------------------------------------------------------------------------
# Isolated Agent Capability Self-Check Probe (P1–P8)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ProbeCheckResult:
    """Result for one individual capability self-check."""

    id: str
    name: str
    capability: str
    tier: ProbeTier
    status: ProbeStatus
    latency_ms: float | None = None
    message: str = ""
    error_code: str | None = None
    next_action: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "capability": self.capability,
            "tier": self.tier,
            "status": self.status,
            "latency_ms": round(self.latency_ms, 2) if self.latency_ms is not None else None,
            "message": self.message,
            "error_code": self.error_code,
            "next_action": self.next_action,
            "details": dict(self.details),
        }


@dataclass(slots=True)
class ProbeReport:
    """Aggregated JSON-serializable report produced by :class:`AgentCapabilityProbe`."""

    passed: bool
    plugin_id: str | None
    model_id: str
    verified_at: str
    total_duration_ms: float
    declared_capabilities: dict[str, Any]
    verified_capabilities: dict[str, bool]
    metrics: dict[str, Any]
    checks: list[ProbeCheckResult]
    error_code: str | None = None
    next_action: str | None = None
    kind: Literal["agent", "worker"] = "agent"

    @property
    def summary(self) -> dict[str, int]:
        counts = {"pass": 0, "warn": 0, "fail": 0, "skip": 0, "required_failed": 0}
        for c in self.checks:
            counts[c.status] = counts.get(c.status, 0) + 1
            if c.tier == "required" and c.status in ("fail", "skip"):
                counts["required_failed"] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "passed": self.passed,
            "plugin_id": self.plugin_id,
            "model_id": self.model_id,
            "verified_at": self.verified_at,
            "total_duration_ms": round(self.total_duration_ms, 2),
            "error_code": self.error_code,
            "next_action": self.next_action,
            "summary": self.summary,
            "metrics": dict(self.metrics),
            "declared_capabilities": dict(self.declared_capabilities),
            "verified_capabilities": dict(self.verified_capabilities),
            "checks": [c.to_dict() for c in self.checks],
        }


def _categorize_connectivity_error(
    exc: Exception,
    plugin_id: str | None,
) -> tuple[str, str]:
    """Map raw startup/connectivity errors into ``(ERROR_CODE, next_action)``."""
    msg = _redact_known_secrets(str(exc))
    low = msg.lower()
    if isinstance(exc, PluginRegistryError):
        return (
            "PLUGIN_NOT_FOUND",
            (
                f"Verify plugin {plugin_id!r} exists (or place a module under ./connectors/) "
                "and run `afterslowly discover --json`."
            ),
        )
    if isinstance(exc, FileNotFoundError) or "missing_binary" in low or "no such file" in low:
        return (
            "MISSING_BINARY",
            (
                f"Install the required executable for {plugin_id or 'agent'} or switch to "
                "`openai-compatible` in config.json."
            ),
        )
    if (
        "401" in low
        or "403" in low
        or "auth" in low
        or "api key" in low
        or "api_key" in low
        or "unauthorized" in low
        or "login" in low
    ):
        return (
            "AUTH_REQUIRED",
            "Set the configured API key env var in ./.env (e.g. OPENAI_API_KEY) and re-run `afterslowly probe --json`.",
        )
    if (
        "connect" in low
        or "refused" in low
        or "unreachable" in low
        or "dns" in low
        or "name or service not known" in low
    ):
        return (
            "SERVER_UNREACHABLE",
            "Verify `base_url` and network connectivity (or start Ollama via `ollama serve`), then re-run `afterslowly probe --json`.",
        )
    if "404" in low or (
        "model" in low
        and ("not found" in low or "unavailable" in low or "does not exist" in low)
    ):
        return (
            "MODEL_UNAVAILABLE",
            "Verify the configured model name in config.json (or pull it locally), then re-run `afterslowly probe --json`.",
        )
    if isinstance(exc, TimeoutError):
        return (
            "PROBE_TIMEOUT",
            "Verify upstream endpoint responsiveness or re-run `afterslowly probe --timeout 30 --json`.",
        )
    return (
        "AGENT_START_FAILED",
        f"Fix agent startup error ({msg or type(exc).__name__}) and re-run `afterslowly probe --json`.",
    )


def _normalize_code_text(text: str) -> str:
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


def _is_silent_reply(text: str, stop_reason: str | None) -> bool:
    if (stop_reason or "").strip().lower() == "silent":
        return True
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    return is_silent_token(cleaned)


def _prepare_isolated_plugin_config(
    config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Ensure probing a plugin NEVER touches persisted user sessions under ``./sessions/``."""
    cfg = dict(config or {})
    for key in ("session_file", "sessions_dir", "thread_id"):
        cfg.pop(key, None)
    cfg["persist_session"] = False
    return cfg


def _detect_probe_kind(
    plugin_id: str,
    registry: PluginRegistry,
) -> Literal["agent", "worker"]:
    """Auto-detect whether ``plugin_id`` targets a :class:`WorkerBackend` or :class:`DialogueAgent`."""
    raw = (plugin_id or "").strip()
    if ":" in raw:
        module_name, _sep, attr_name = raw.partition(":")
        module_name = module_name.strip()
        attr_name = attr_name.strip()
        if module_name and attr_name:
            mod: Any = None
            try:
                mod = importlib.import_module(module_name)
            except ModuleNotFoundError:
                importlib.invalidate_caches()
                with contextlib.suppress(Exception):
                    mod = importlib.import_module(module_name)
            except Exception:
                mod = None
            if mod is not None:
                target: Any = mod
                for part in attr_name.split("."):
                    if not hasattr(target, part):
                        target = None
                        break
                    target = getattr(target, part)
                if inspect.isclass(target):
                    if issubclass(target, WorkerBackend):
                        return "worker"
                    if issubclass(target, DialogueAgent):
                        return "agent"
                elif getattr(target, "kind", None) == "worker":
                    return "worker"
        return "agent"

    if registry.has("worker", raw) and not registry.has("agent", raw):
        return "worker"
    return "agent"


class AgentCapabilityProbe:
    """Runs isolated P1–P8 capability self-checks against any :class:`DialogueAgent`."""

    def __init__(
        self,
        *,
        timeout_s: float = 15.0,
        cancel_budget_ms: float = 500.0,
        cancel_hard_budget_ms: float = 2000.0,
        probe_tools: bool = False,
        startup_only: bool = False,
    ) -> None:
        self.timeout_s = max(1.0, float(timeout_s))
        self.cancel_budget_ms = max(50.0, float(cancel_budget_ms))
        self.cancel_hard_budget_ms = max(self.cancel_budget_ms, float(cancel_hard_budget_ms))
        self.probe_tools = bool(probe_tools)
        self.startup_only = bool(startup_only)

    async def _collect_turn(
        self,
        agent: DialogueAgent,
        prompt: str,
        *,
        cancel_event: asyncio.Event | None = None,
        timeout_s: float | None = None,
    ) -> tuple[str, int, float | None, float]:
        """Run one turn and return ``(full_text, non_empty_chunk_count, ttft_ms, total_ms)``."""
        limit = timeout_s or self.timeout_s
        t0 = time.perf_counter()
        parts: list[str] = []
        chunk_count = 0
        ttft_ms: float | None = None

        async def _drain() -> None:
            nonlocal chunk_count, ttft_ms
            async for chunk in agent.chat_stream(prompt, cancel_event=cancel_event):
                text = getattr(chunk, "text", "") or ""
                if text:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunk_count += 1
                    parts.append(text)

        await asyncio.wait_for(_drain(), timeout=limit)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return "".join(parts), chunk_count, ttft_ms, total_ms

    async def probe_agent(
        self,
        agent: DialogueAgent,
        *,
        plugin_id: str | None = None,
        close_agent: bool = True,
        startup_only: bool | None = None,
    ) -> ProbeReport:
        """Execute P1–P8 (or P1-only when ``startup_only=True``) checks against a ``DialogueAgent``."""
        only_startup = self.startup_only if startup_only is None else bool(startup_only)
        overall_t0 = time.perf_counter()
        checks: list[ProbeCheckResult] = []
        verified: dict[str, bool] = {
            "connectivity": False,
            "incremental_streaming": False,
            "cooperative_cancel": False,
            "multi_turn_state": False,
            "session_reset": False,
            "silent_skip": False,
            "interruption_context": False,
            "proactive_reports": False,
            "tool_access": False,
        }
        metrics: dict[str, Any] = {
            "start_ms": None,
            "ttft_ms": None,
            "chunk_count": None,
            "cancel_latency_ms": None,
        }

        caps_obj = getattr(agent, "capabilities", None)
        caps = caps_obj if isinstance(caps_obj, AgentCapabilities) else AgentCapabilities()
        declared_caps = caps.to_dict()

        try:
            # P1: Connectivity, Lifecycle & Health Check (Required)
            p1 = await self._check_p1_connectivity(agent, plugin_id=plugin_id)
            checks.append(p1)
            metrics["start_ms"] = p1.latency_ms
            if p1.status in ("pass", "warn"):
                verified["connectivity"] = True
                if only_startup:
                    return self._finalize_report(
                        agent=agent,
                        plugin_id=plugin_id,
                        overall_t0=overall_t0,
                        declared_caps=declared_caps,
                        verified=verified,
                        metrics=metrics,
                        checks=checks,
                    )
            else:
                if only_startup:
                    return self._finalize_report(
                        agent=agent,
                        plugin_id=plugin_id,
                        overall_t0=overall_t0,
                        declared_caps=declared_caps,
                        verified=verified,
                        metrics=metrics,
                        checks=checks,
                    )
                for cid, name, cap_key, tier in (
                    ("P2", "Incremental Streaming & TTFT", "incremental_streaming", "required"),
                    ("P3", "Cooperative Barge-In Cancel", "cooperative_cancel", "required"),
                    ("P4", "Multi-Turn Context & Reset", "multi_turn_state", "required"),
                    ("P5", "Silent Skip ([SILENT])", "silent_skip", "optional"),
                    ("P6", "Interruption Context", "interruption_context", "optional"),
                    ("P7", "Proactive Reports", "proactive_reports", "optional"),
                    ("P8", "Read-Only Tool Access", "tool_access", "optional"),
                ):
                    checks.append(
                        ProbeCheckResult(
                            id=cid,
                            name=name,
                            capability=cap_key,
                            tier=tier,  # type: ignore[arg-type]
                            status="skip",
                            message="Skipped because P1 connectivity check failed.",
                        )
                    )
                return self._finalize_report(
                    agent=agent,
                    plugin_id=plugin_id,
                    overall_t0=overall_t0,
                    declared_caps=declared_caps,
                    verified=verified,
                    metrics=metrics,
                    checks=checks,
                )

            # P2: Incremental Streaming & TTFT (Required)
            p2 = await self._check_p2_streaming(agent)
            checks.append(p2)
            metrics["ttft_ms"] = p2.details.get("ttft_ms")
            metrics["chunk_count"] = p2.details.get("chunk_count")
            verified["incremental_streaming"] = p2.status == "pass"

            # P3: Cooperative Cancel / Barge-In & Recovery (Required)
            p3 = await self._check_p3_cancel(agent)
            checks.append(p3)
            metrics["cancel_latency_ms"] = p3.details.get("cancel_latency_ms")
            verified["cooperative_cancel"] = p3.status in ("pass", "warn")

            # P4: Multi-Turn State & History Reset (Required)
            p4, multi_ok, reset_ok = await self._check_p4_multi_turn_and_reset(agent)
            checks.append(p4)
            verified["multi_turn_state"] = multi_ok
            verified["session_reset"] = reset_ok

            # P5: Silent Skip (Optional)
            p5 = await self._check_p5_silent_skip(agent, caps)
            checks.append(p5)
            verified["silent_skip"] = p5.status == "pass"

            # P6: Interruption Context (Optional)
            p6 = await self._check_p6_interruption_context(agent, caps)
            checks.append(p6)
            verified["interruption_context"] = p6.status == "pass"

            # P7: Proactive Reports (Optional)
            p7 = await self._check_p7_proactive_reports(agent, caps)
            checks.append(p7)
            verified["proactive_reports"] = p7.status == "pass"

            # P8: Read-Only Tool Access (Optional, opt-in)
            p8 = await self._check_p8_tool_access(agent, caps)
            checks.append(p8)
            verified["tool_access"] = p8.status == "pass"

            return self._finalize_report(
                agent=agent,
                plugin_id=plugin_id,
                overall_t0=overall_t0,
                declared_caps=declared_caps,
                verified=verified,
                metrics=metrics,
                checks=checks,
            )
        finally:
            if close_agent:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(agent.close(), timeout=5.0)

    async def probe_worker(
        self,
        worker: WorkerBackend,
        *,
        plugin_id: str | None = None,
        close_worker: bool = True,
    ) -> ProbeReport:
        """Execute a fast isolated smoke probe against a :class:`WorkerBackend`."""
        overall_t0 = time.perf_counter()
        checks: list[ProbeCheckResult] = []
        verified: dict[str, bool] = {
            "worker_contract": False,
            "worker_submit": False,
            "worker_cancel": False,
            "worker_close": False,
        }
        metrics: dict[str, Any] = {
            "submit_ms": None,
            "cancel_ms": None,
            "updates_observed": 0,
        }
        model_label = getattr(worker, "model_id", "") or type(worker).__name__
        stream: Any = None
        closed_already = False

        try:
            # W1: Contract & updates() async iterator
            t1 = time.perf_counter()
            is_valid_type = isinstance(worker, WorkerBackend)
            has_methods = all(
                callable(getattr(worker, m, None)) for m in ("submit", "cancel", "updates")
            )
            if not (is_valid_type or has_methods):
                checks.append(
                    ProbeCheckResult(
                        id="W1",
                        name="Worker Contract & updates()",
                        capability="worker_contract",
                        tier="required",
                        status="fail",
                        latency_ms=(time.perf_counter() - t1) * 1000.0,
                        message=f"Object {type(worker).__name__} does not implement WorkerBackend (submit/cancel/updates).",
                        error_code="INVALID_WORKER_PLUGIN",
                        next_action="Subclass `afterslowly.core.interfaces.WorkerBackend` and implement `submit`, `cancel`, and `updates`.",
                    )
                )
            else:
                try:
                    stream = worker.updates()
                    is_async_iter = (
                        stream is not None
                        and hasattr(stream, "__aiter__")
                        and hasattr(stream, "__anext__")
                    )
                    w1_ms = (time.perf_counter() - t1) * 1000.0
                    if not is_async_iter:
                        checks.append(
                            ProbeCheckResult(
                                id="W1",
                                name="Worker Contract & updates()",
                                capability="worker_contract",
                                tier="required",
                                status="fail",
                                latency_ms=w1_ms,
                                message="updates() did not return an async iterator.",
                                error_code="WORKER_UPDATES_INVALID",
                                next_action="Implement `async def updates(self) -> AsyncIterator[TaskUpdate]` (async generator) on your WorkerBackend.",
                            )
                        )
                    else:
                        verified["worker_contract"] = True
                        checks.append(
                            ProbeCheckResult(
                                id="W1",
                                name="Worker Contract & updates()",
                                capability="worker_contract",
                                tier="required",
                                status="pass",
                                latency_ms=w1_ms,
                                message="WorkerBackend interface verified and updates() returned an async iterator.",
                            )
                        )
                except Exception as exc:
                    checks.append(
                        ProbeCheckResult(
                            id="W1",
                            name="Worker Contract & updates()",
                            capability="worker_contract",
                            tier="required",
                            status="fail",
                            latency_ms=(time.perf_counter() - t1) * 1000.0,
                            message=f"updates() raised an error: {_redact_known_secrets(str(exc)) or type(exc).__name__}",
                            error_code="WORKER_UPDATES_ERROR",
                            next_action="Fix `updates()` initialization and re-run `afterslowly probe --kind worker --json`.",
                        )
                    )

            if not verified["worker_contract"]:
                for cid, name, cap_key in (
                    ("W2", "Task Submit & Updates Smoke", "worker_submit"),
                    ("W3", "Task Cancel & Clean Close", "worker_cancel"),
                ):
                    checks.append(
                        ProbeCheckResult(
                            id=cid,
                            name=name,
                            capability=cap_key,
                            tier="required",
                            status="skip",
                            message="Skipped because W1 worker contract check failed.",
                        )
                    )
                return self._finalize_worker_report(
                    plugin_id=plugin_id,
                    model_id=model_label,
                    overall_t0=overall_t0,
                    verified=verified,
                    metrics=metrics,
                    checks=checks,
                )

            # W2: Isolated submit() + brief non-blocking updates() observation
            task_id = f"probe-{uuid.uuid4().hex[:8]}"
            t2 = time.perf_counter()
            observed_updates: list[TaskUpdate] = []
            stream_error: Exception | None = None

            async def _read_updates_briefly() -> None:
                nonlocal stream_error
                try:
                    async for item in stream:
                        if not isinstance(item, TaskUpdate):
                            raise TypeError(
                                f"updates() yielded {type(item).__name__}, expected TaskUpdate."
                            )
                        observed_updates.append(item)
                        if item.task_id == task_id and item.status in (
                            "done",
                            "failed",
                            "cancelled",
                        ):
                            break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    stream_error = exc

            reader_task = asyncio.create_task(_read_updates_briefly())
            try:
                await asyncio.wait_for(
                    worker.submit(task_id, "Probe connectivity check (no-op).", cwd=None),
                    timeout=self.timeout_s,
                )
                submit_ms = (time.perf_counter() - t2) * 1000.0
                metrics["submit_ms"] = round(submit_ms, 2)
                # Briefly allow any immediate updates emitted by submit() to drain
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(
                        asyncio.shield(reader_task),
                        timeout=min(0.2, self.timeout_s),
                    )
                if not reader_task.done():
                    reader_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await reader_task
                metrics["updates_observed"] = len(observed_updates)
                if stream_error is not None:
                    raise stream_error
                verified["worker_submit"] = True
                checks.append(
                    ProbeCheckResult(
                        id="W2",
                        name="Task Submit & Updates Smoke",
                        capability="worker_submit",
                        tier="required",
                        status="pass",
                        latency_ms=(time.perf_counter() - t2) * 1000.0,
                        message=(
                            f"submit() succeeded and observed {len(observed_updates)} TaskUpdate(s)."
                            if observed_updates
                            else "submit() succeeded and updates() async iterator remained healthy."
                        ),
                        details={
                            "task_id": task_id,
                            "updates_observed": len(observed_updates),
                            "statuses": [u.status for u in observed_updates],
                        },
                    )
                )
            except Exception as exc:
                if not reader_task.done():
                    reader_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await reader_task
                checks.append(
                    ProbeCheckResult(
                        id="W2",
                        name="Task Submit & Updates Smoke",
                        capability="worker_submit",
                        tier="required",
                        status="fail",
                        latency_ms=(time.perf_counter() - t2) * 1000.0,
                        message=f"Worker submit/updates failed: {_redact_known_secrets(str(exc)) or type(exc).__name__}",
                        error_code="WORKER_SUBMIT_FAILED",
                        next_action="Fix `submit()` / `updates()` (yielding `TaskUpdate` instances) and re-run `afterslowly probe --kind worker --json`.",
                    )
                )

            # W3: cancel() & close()
            t3 = time.perf_counter()
            try:
                cancelled = await asyncio.wait_for(
                    worker.cancel(task_id),
                    timeout=self.timeout_s,
                )
                cancel_ms = (time.perf_counter() - t3) * 1000.0
                metrics["cancel_ms"] = round(cancel_ms, 2)
                if not isinstance(cancelled, bool):
                    raise TypeError(
                        f"cancel() returned {type(cancelled).__name__}, expected bool."
                    )
                verified["worker_cancel"] = True

                if stream is not None and hasattr(stream, "aclose"):
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(stream.aclose(), timeout=1.0)
                    stream = None

                if close_worker:
                    await asyncio.wait_for(
                        worker.close(),
                        timeout=min(5.0, self.timeout_s),
                    )
                    closed_already = True
                verified["worker_close"] = True
                checks.append(
                    ProbeCheckResult(
                        id="W3",
                        name="Task Cancel & Clean Close",
                        capability="worker_cancel",
                        tier="required",
                        status="pass",
                        latency_ms=(time.perf_counter() - t3) * 1000.0,
                        message=f"cancel() returned {cancelled!r} and close() completed cleanly.",
                        details={"cancelled": cancelled},
                    )
                )
            except Exception as exc:
                checks.append(
                    ProbeCheckResult(
                        id="W3",
                        name="Task Cancel & Clean Close",
                        capability="worker_cancel",
                        tier="required",
                        status="fail",
                        latency_ms=(time.perf_counter() - t3) * 1000.0,
                        message=f"Worker cancel/close failed: {_redact_known_secrets(str(exc)) or type(exc).__name__}",
                        error_code="WORKER_CANCEL_CLOSE_FAILED",
                        next_action="Ensure `cancel(task_id) -> bool` and `close()` exit cleanly, then re-run `afterslowly probe --kind worker --json`.",
                    )
                )

            return self._finalize_worker_report(
                plugin_id=plugin_id,
                model_id=model_label,
                overall_t0=overall_t0,
                verified=verified,
                metrics=metrics,
                checks=checks,
            )
        finally:
            if stream is not None and hasattr(stream, "aclose"):
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(stream.aclose(), timeout=1.0)
            if close_worker and not closed_already:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(worker.close(), timeout=5.0)

    def _finalize_worker_report(
        self,
        *,
        plugin_id: str | None,
        model_id: str,
        overall_t0: float,
        verified: dict[str, bool],
        metrics: dict[str, Any],
        checks: list[ProbeCheckResult],
    ) -> ProbeReport:
        required_ok = all(
            c.status in ("pass", "warn") for c in checks if c.tier == "required"
        )
        first_failed = next(
            (c for c in checks if c.tier == "required" and c.status == "fail"),
            None,
        )
        return ProbeReport(
            passed=required_ok,
            plugin_id=plugin_id,
            model_id=model_id,
            verified_at=_utc_now_iso(),
            total_duration_ms=(time.perf_counter() - overall_t0) * 1000.0,
            declared_capabilities={},
            verified_capabilities=verified,
            metrics=metrics,
            checks=checks,
            error_code=first_failed.error_code if first_failed else None,
            next_action=first_failed.next_action if first_failed else None,
            kind="worker",
        )

    async def probe_plugin(
        self,
        plugin_id: str,
        config: dict[str, Any] | None = None,
        *,
        kind: ProbeKind = "auto",
        registry: PluginRegistry | None = None,
        instance_dir: Path | str | None = None,
        startup_only: bool | None = None,
    ) -> ProbeReport:
        """Instantiate an isolated agent or worker plugin via :class:`PluginRegistry` and probe it."""
        overall_t0 = time.perf_counter()
        if instance_dir is not None:
            ensure_instance_dir_on_sys_path(instance_dir)
        reg = registry or get_default_registry()
        raw_id = (plugin_id or "").strip()
        resolved_kind: Literal["agent", "worker"] = (
            _detect_probe_kind(raw_id, reg) if kind == "auto" else kind
        )
        isolated_cfg = _prepare_isolated_plugin_config(config)

        if resolved_kind == "worker":
            try:
                instance = reg.create("worker", raw_id, isolated_cfg)
            except Exception as exc:
                error_code, next_action = _categorize_connectivity_error(exc, raw_id)
                err_msg = _redact_known_secrets(str(exc)) or type(exc).__name__
                checks = [
                    ProbeCheckResult(
                        id="W1",
                        name="Worker Contract & updates()",
                        capability="worker_contract",
                        tier="required",
                        status="fail",
                        latency_ms=(time.perf_counter() - overall_t0) * 1000.0,
                        message=f"Could not instantiate worker plugin {raw_id!r}: {err_msg}",
                        error_code=error_code,
                        next_action=next_action,
                    )
                ]
                return ProbeReport(
                    passed=False,
                    plugin_id=raw_id,
                    model_id=str(isolated_cfg.get("model") or ""),
                    verified_at=_utc_now_iso(),
                    total_duration_ms=(time.perf_counter() - overall_t0) * 1000.0,
                    declared_capabilities={},
                    verified_capabilities={"worker_contract": False},
                    metrics={"submit_ms": None, "cancel_ms": None, "updates_observed": 0},
                    checks=checks,
                    error_code=error_code,
                    next_action=next_action,
                    kind="worker",
                )
            if isinstance(instance, DialogueAgent) and not isinstance(instance, WorkerBackend):
                checks = [
                    ProbeCheckResult(
                        id="W1",
                        name="Worker Contract & updates()",
                        capability="worker_contract",
                        tier="required",
                        status="fail",
                        latency_ms=(time.perf_counter() - overall_t0) * 1000.0,
                        message=f"Plugin {raw_id!r} is a DialogueAgent, not a WorkerBackend.",
                        error_code="INVALID_WORKER_PLUGIN",
                        next_action=f"Re-run with `afterslowly probe --kind agent --plugin {raw_id} --json`.",
                    )
                ]
                return self._finalize_worker_report(
                    plugin_id=raw_id,
                    model_id=getattr(instance, "model_id", "") or type(instance).__name__,
                    overall_t0=overall_t0,
                    verified={"worker_contract": False},
                    metrics={"submit_ms": None, "cancel_ms": None, "updates_observed": 0},
                    checks=checks,
                )
            return await self.probe_worker(instance, plugin_id=raw_id, close_worker=True)

        canonical_id = normalize_agent_plugin_id(raw_id, default=raw_id)

        try:
            agent = reg.create("agent", canonical_id, isolated_cfg)
        except Exception as exc:
            error_code, next_action = _categorize_connectivity_error(exc, canonical_id)
            err_msg = _redact_known_secrets(str(exc)) or type(exc).__name__
            checks = [
                ProbeCheckResult(
                    id="P1",
                    name="Connectivity & Health",
                    capability="connectivity",
                    tier="required",
                    status="fail",
                    latency_ms=(time.perf_counter() - overall_t0) * 1000.0,
                    message=f"Could not instantiate agent plugin {canonical_id!r}: {err_msg}",
                    error_code=error_code,
                    next_action=next_action,
                )
            ]
            return ProbeReport(
                passed=False,
                plugin_id=canonical_id,
                model_id=str(isolated_cfg.get("model") or ""),
                verified_at=_utc_now_iso(),
                total_duration_ms=(time.perf_counter() - overall_t0) * 1000.0,
                declared_capabilities={},
                verified_capabilities={"connectivity": False},
                metrics={
                    "start_ms": None,
                    "ttft_ms": None,
                    "chunk_count": None,
                    "cancel_latency_ms": None,
                },
                checks=checks,
                error_code=error_code,
                next_action=next_action,
                kind="agent",
            )

        if isinstance(agent, WorkerBackend) and not isinstance(agent, DialogueAgent):
            if kind == "auto":
                return await self.probe_worker(agent, plugin_id=raw_id, close_worker=True)
            checks = [
                ProbeCheckResult(
                    id="P1",
                    name="Connectivity & Health",
                    capability="connectivity",
                    tier="required",
                    status="fail",
                    latency_ms=(time.perf_counter() - overall_t0) * 1000.0,
                    message=f"Plugin {raw_id!r} is a WorkerBackend, not a DialogueAgent.",
                    error_code="INVALID_AGENT_PLUGIN",
                    next_action=f"Re-run with `afterslowly probe --kind worker --plugin {raw_id} --json`.",
                )
            ]
            return ProbeReport(
                passed=False,
                plugin_id=raw_id,
                model_id=getattr(agent, "model_id", "") or type(agent).__name__,
                verified_at=_utc_now_iso(),
                total_duration_ms=(time.perf_counter() - overall_t0) * 1000.0,
                declared_capabilities={},
                verified_capabilities={"connectivity": False},
                metrics={
                    "start_ms": None,
                    "ttft_ms": None,
                    "chunk_count": None,
                    "cancel_latency_ms": None,
                },
                checks=checks,
                error_code="INVALID_AGENT_PLUGIN",
                next_action=f"Re-run with `afterslowly probe --kind worker --plugin {raw_id} --json`.",
                kind="agent",
            )

        return await self.probe_agent(
            agent,
            plugin_id=canonical_id,
            close_agent=True,
            startup_only=startup_only,
        )

    # -----------------------------------------------------------------------
    # Individual checks P1..P8
    # -----------------------------------------------------------------------

    async def _check_p1_connectivity(
        self,
        agent: DialogueAgent,
        *,
        plugin_id: str | None,
    ) -> ProbeCheckResult:
        t0 = time.perf_counter()
        try:
            if not getattr(agent, "is_loaded", False):
                await asyncio.wait_for(agent.start(), timeout=self.timeout_s)
            health = await asyncio.wait_for(agent.health_check(), timeout=self.timeout_s)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(health, AvailabilityResult):
                avail = health.available
                reason = health.reason
                hint = health.hint
            else:
                avail = bool(health)
                reason = None if avail else "health_check_failed"
                hint = None

            if not avail or not getattr(agent, "is_loaded", False):
                fail_reason = reason or (
                    "agent_not_loaded"
                    if not getattr(agent, "is_loaded", False)
                    else "health_check_failed"
                )
                error_code = (
                    fail_reason.upper().replace("-", "_").replace(" ", "_")
                    if fail_reason
                    else "AGENT_HEALTH_FAILED"
                )
                next_action = _redact_known_secrets(
                    hint
                    or f"Fix agent readiness ({fail_reason}), check ./.env and config.json, then re-run `afterslowly probe --json`."
                )
                return ProbeCheckResult(
                    id="P1",
                    name="Connectivity & Health",
                    capability="connectivity",
                    tier="required",
                    status="fail",
                    latency_ms=elapsed_ms,
                    message=f"Health check failed ({fail_reason}).",
                    error_code=error_code,
                    next_action=next_action,
                    details={"is_loaded": bool(getattr(agent, "is_loaded", False))},
                )

            return ProbeCheckResult(
                id="P1",
                name="Connectivity & Health",
                capability="connectivity",
                tier="required",
                status="pass",
                latency_ms=elapsed_ms,
                message="Agent started and passed health_check().",
                details={"model_id": getattr(agent, "model_id", "") or type(agent).__name__},
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            error_code, next_action = _categorize_connectivity_error(exc, plugin_id)
            return ProbeCheckResult(
                id="P1",
                name="Connectivity & Health",
                capability="connectivity",
                tier="required",
                status="fail",
                latency_ms=elapsed_ms,
                message=_redact_known_secrets(str(exc)) or type(exc).__name__,
                error_code=error_code,
                next_action=next_action,
            )

    async def _check_p2_streaming(self, agent: DialogueAgent) -> ProbeCheckResult:
        prompt = "Reply in two short plain sentences counting from one to five."
        try:
            text, chunk_count, ttft_ms, total_ms = await self._collect_turn(agent, prompt)
            cleaned = text.strip()
            if not cleaned:
                return ProbeCheckResult(
                    id="P2",
                    name="Incremental Streaming & TTFT",
                    capability="incremental_streaming",
                    tier="required",
                    status="fail",
                    latency_ms=total_ms,
                    message="Agent returned an empty response.",
                    error_code="EMPTY_RESPONSE",
                    next_action="Ensure `chat_stream()` yields non-empty `AgentChunk(text=...)` deltas and re-run `afterslowly probe --json`.",
                    details={"ttft_ms": ttft_ms, "chunk_count": chunk_count},
                )

            preview = cleaned[:100] + ("..." if len(cleaned) > 100 else "")
            if chunk_count >= 2:
                return ProbeCheckResult(
                    id="P2",
                    name="Incremental Streaming & TTFT",
                    capability="incremental_streaming",
                    tier="required",
                    status="pass",
                    latency_ms=total_ms,
                    message=(
                        f"Streamed {chunk_count} chunks (TTFT {ttft_ms:.1f} ms)."
                        if ttft_ms is not None
                        else f"Streamed {chunk_count} chunks."
                    ),
                    details={
                        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
                        "chunk_count": chunk_count,
                        "response_preview": preview,
                    },
                )

            return ProbeCheckResult(
                id="P2",
                name="Incremental Streaming & TTFT",
                capability="incremental_streaming",
                tier="required",
                status="warn",
                latency_ms=total_ms,
                message="Agent returned a single buffered chunk instead of incremental streaming.",
                next_action="Enable token-by-token streaming in `chat_stream()` to reduce time-to-first-audio (TTFA).",
                details={
                    "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
                    "chunk_count": chunk_count,
                    "response_preview": preview,
                },
            )
        except Exception as exc:
            return ProbeCheckResult(
                id="P2",
                name="Incremental Streaming & TTFT",
                capability="incremental_streaming",
                tier="required",
                status="fail",
                message=f"Streaming probe failed: {_redact_known_secrets(str(exc)) or type(exc).__name__}",
                error_code="STREAMING_FAILED",
                next_action="Verify upstream streaming (`stream=true`) and `chat_stream()` chunk yields, then re-run `afterslowly probe --json`.",
            )

    async def _check_p3_cancel(self, agent: DialogueAgent) -> ProbeCheckResult:
        prompt = "Count slowly from 1 to 50 with a word after each number."
        cancel_event = asyncio.Event()
        cancel_set_ts: float | None = None
        cancel_latency_ms: float | None = None
        chunks_before_cancel = 0
        timed_out_after_cancel = False

        t0 = time.perf_counter()
        stream = agent.chat_stream(prompt, cancel_event=cancel_event)
        try:
            while True:
                if cancel_set_ts is None:
                    per_chunk_timeout = self.timeout_s
                else:
                    elapsed_since_cancel = time.perf_counter() - cancel_set_ts
                    remaining = (self.cancel_hard_budget_ms / 1000.0) - elapsed_since_cancel
                    if remaining <= 0:
                        timed_out_after_cancel = True
                        break
                    per_chunk_timeout = remaining
                try:
                    _chunk = await asyncio.wait_for(anext(stream), timeout=per_chunk_timeout)
                except StopAsyncIteration:
                    break
                except TimeoutError:
                    if cancel_set_ts is not None:
                        timed_out_after_cancel = True
                    else:
                        return ProbeCheckResult(
                            id="P3",
                            name="Cooperative Barge-In Cancel",
                            capability="cooperative_cancel",
                            tier="required",
                            status="fail",
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                            message="Timed out waiting for first chunk before triggering cancellation.",
                            error_code="FIRST_CHUNK_TIMEOUT",
                            next_action="Ensure `chat_stream()` yields chunks promptly and re-run `afterslowly probe --json`.",
                        )
                    break

                if cancel_set_ts is None:
                    chunks_before_cancel += 1
                    cancel_event.set()
                    cancel_set_ts = time.perf_counter()
        except Exception as exc:
            return ProbeCheckResult(
                id="P3",
                name="Cooperative Barge-In Cancel",
                capability="cooperative_cancel",
                tier="required",
                status="fail",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                message=f"Cancel probe raised an error: {_redact_known_secrets(str(exc)) or type(exc).__name__}",
                error_code="CANCEL_STREAM_ERROR",
                next_action="Handle `is_cancelled(cancel_event)` cleanly in `chat_stream()` without raising exceptions.",
            )
        finally:
            if hasattr(stream, "aclose"):
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(stream.aclose(), timeout=1.0)

        if cancel_set_ts is not None:
            cancel_latency_ms = (time.perf_counter() - cancel_set_ts) * 1000.0

        if timed_out_after_cancel:
            return ProbeCheckResult(
                id="P3",
                name="Cooperative Barge-In Cancel",
                capability="cooperative_cancel",
                tier="required",
                status="fail",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                message=f"Stream did not exit within {self.cancel_hard_budget_ms:.0f} ms after cancel_event.set().",
                error_code="CANCEL_TIMEOUT",
                next_action="Check `is_cancelled(cancel_event)` between chunks and abort upstream reads immediately on barge-in.",
                details={
                    "cancel_latency_ms": round(cancel_latency_ms, 2) if cancel_latency_ms is not None else None,
                    "chunks_before_cancel": chunks_before_cancel,
                },
            )

        try:
            followup_text, _, _, _ = await self._collect_turn(agent, "Say OK.")
        except Exception as exc:
            return ProbeCheckResult(
                id="P3",
                name="Cooperative Barge-In Cancel",
                capability="cooperative_cancel",
                tier="required",
                status="fail",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                message=f"Follow-up turn after cancel failed: {_redact_known_secrets(str(exc)) or type(exc).__name__}",
                error_code="CANCEL_RECOVERY_ERROR",
                next_action="Ensure cancelling `chat_stream()` leaves agent state clean for subsequent turns.",
                details={
                    "cancel_latency_ms": round(cancel_latency_ms, 2) if cancel_latency_ms is not None else None,
                    "followup_ok": False,
                },
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        if not followup_text.strip():
            return ProbeCheckResult(
                id="P3",
                name="Cooperative Barge-In Cancel",
                capability="cooperative_cancel",
                tier="required",
                status="fail",
                latency_ms=total_ms,
                message="Follow-up turn after cancellation returned empty text.",
                error_code="CANCEL_RECOVERY_EMPTY",
                next_action="Ensure barge-in cancellation does not suppress or corrupt the next user turn.",
                details={
                    "cancel_latency_ms": round(cancel_latency_ms, 2) if cancel_latency_ms is not None else None,
                    "followup_ok": False,
                },
            )

        if cancel_latency_ms is not None and cancel_latency_ms > self.cancel_budget_ms:
            return ProbeCheckResult(
                id="P3",
                name="Cooperative Barge-In Cancel",
                capability="cooperative_cancel",
                tier="required",
                status="warn",
                latency_ms=total_ms,
                message=f"Cancelled in {cancel_latency_ms:.1f} ms (above ideal {self.cancel_budget_ms:.0f} ms budget); recovery succeeded.",
                next_action="Poll `cancel_event` more frequently inside `chat_stream()` for snappier barge-in.",
                details={
                    "cancel_latency_ms": round(cancel_latency_ms, 2),
                    "followup_ok": True,
                },
            )

        return ProbeCheckResult(
            id="P3",
            name="Cooperative Barge-In Cancel",
            capability="cooperative_cancel",
            tier="required",
            status="pass",
            latency_ms=total_ms,
            message=(
                f"Stream aborted in {cancel_latency_ms:.1f} ms and recovered cleanly."
                if cancel_latency_ms is not None
                else "Stream exited cleanly and recovered on follow-up turn."
            ),
            details={
                "cancel_latency_ms": round(cancel_latency_ms, 2) if cancel_latency_ms is not None else 0.0,
                "followup_ok": True,
            },
        )

    async def _check_p4_multi_turn_and_reset(
        self,
        agent: DialogueAgent,
    ) -> tuple[ProbeCheckResult, bool, bool]:
        t0 = time.perf_counter()
        secret_code = "NOVA-73"
        expected_norm = _normalize_code_text(secret_code)
        try:
            await asyncio.wait_for(agent.areset_history(), timeout=self.timeout_s)
            await self._collect_turn(agent, f"Remember the code {secret_code} and say ready.")
            recall_reply, _, _, _ = await self._collect_turn(
                agent, "What code did I ask you to remember?"
            )
            recalled = expected_norm in _normalize_code_text(recall_reply)
            if not recalled:
                return (
                    ProbeCheckResult(
                        id="P4",
                        name="Multi-Turn Context & Reset",
                        capability="multi_turn_state",
                        tier="required",
                        status="fail",
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        message="Agent failed to retain multi-turn memory across Turn 1 -> Turn 2.",
                        error_code="MULTI_TURN_RECALL_FAILED",
                        next_action="Retain conversation messages across `chat_stream()` turns until `reset_history()` is called.",
                        details={
                            "recalled": False,
                            "reset_clean": False,
                            "turn2_preview": recall_reply.strip()[:100],
                        },
                    ),
                    False,
                    False,
                )

            await asyncio.wait_for(agent.areset_history(), timeout=self.timeout_s)
            post_reset_reply, _, _, _ = await self._collect_turn(
                agent, "What code did I ask you to remember?"
            )
            leaked = expected_norm in _normalize_code_text(post_reset_reply)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if leaked:
                return (
                    ProbeCheckResult(
                        id="P4",
                        name="Multi-Turn Context & Reset",
                        capability="multi_turn_state",
                        tier="required",
                        status="warn",
                        latency_ms=elapsed_ms,
                        message="Multi-turn recall passed, but prior code remained visible after areset_history().",
                        next_action="Clear local message history or rotate remote session state inside `reset_history()` / `areset_history()`.",
                        details={
                            "recalled": True,
                            "reset_clean": False,
                            "turn3_preview": post_reset_reply.strip()[:100],
                        },
                    ),
                    True,
                    False,
                )

            return (
                ProbeCheckResult(
                    id="P4",
                    name="Multi-Turn Context & Reset",
                    capability="multi_turn_state",
                    tier="required",
                    status="pass",
                    latency_ms=elapsed_ms,
                    message="Multi-turn memory retained across turns and cleared cleanly on reset.",
                    details={"recalled": True, "reset_clean": True},
                ),
                True,
                True,
            )
        except Exception as exc:
            return (
                ProbeCheckResult(
                    id="P4",
                    name="Multi-Turn Context & Reset",
                    capability="multi_turn_state",
                    tier="required",
                    status="fail",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    message=f"Multi-turn/reset probe failed: {_redact_known_secrets(str(exc)) or type(exc).__name__}",
                    error_code="MULTI_TURN_ERROR",
                    next_action="Fix errors in multi-turn `chat_stream()` or `reset_history()` and re-run `afterslowly probe --json`.",
                ),
                False,
                False,
            )

    async def _check_p5_silent_skip(
        self,
        agent: DialogueAgent,
        caps: AgentCapabilities,
    ) -> ProbeCheckResult:
        if not caps.silent_skip:
            return ProbeCheckResult(
                id="P5",
                name="Silent Skip ([SILENT])",
                capability="silent_skip",
                tier="optional",
                status="skip",
                message="Agent does not declare silent_skip capability.",
            )

        t0 = time.perf_counter()
        try:
            text, _, _, total_ms = await self._collect_turn(
                agent, "(on phone) yeah I'll call you back in 5 minutes"
            )
            stop_reason = getattr(agent, "last_stop_reason", None)
            if _is_silent_reply(text, stop_reason):
                return ProbeCheckResult(
                    id="P5",
                    name="Silent Skip ([SILENT])",
                    capability="silent_skip",
                    tier="optional",
                    status="pass",
                    latency_ms=total_ms,
                    message="Agent suppressed audio on non-directed aside speech.",
                    details={"stop_reason": stop_reason},
                )
            return ProbeCheckResult(
                id="P5",
                name="Silent Skip ([SILENT])",
                capability="silent_skip",
                tier="optional",
                status="fail",
                latency_ms=total_ms,
                message="Agent spoke instead of emitting [SILENT] on non-directed aside.",
                error_code="SILENT_SKIP_NOT_SUPPRESSED",
                next_action="Emit `[SILENT]` (or set `last_stop_reason='silent'`) for non-directed speech, or disable `capabilities.silent_skip`.",
                details={"stop_reason": stop_reason, "response_preview": text.strip()[:80]},
            )
        except Exception as exc:
            return ProbeCheckResult(
                id="P5",
                name="Silent Skip ([SILENT])",
                capability="silent_skip",
                tier="optional",
                status="fail",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                message=f"Silent skip probe error: {_redact_known_secrets(str(exc)) or type(exc).__name__}",
                error_code="SILENT_SKIP_ERROR",
                next_action="Fix silent-skip handling in `chat_stream()` or set `capabilities.silent_skip=False`.",
            )

    async def _check_p6_interruption_context(
        self,
        agent: DialogueAgent,
        caps: AgentCapabilities,
    ) -> ProbeCheckResult:
        if not caps.interruption_context:
            return ProbeCheckResult(
                id="P6",
                name="Interruption Context",
                capability="interruption_context",
                tier="optional",
                status="skip",
                message="Agent does not declare interruption_context capability.",
            )

        t0 = time.perf_counter()
        try:
            agent.record_interruption("I was explaining step one of the setup")
            reply, _, _, total_ms = await self._collect_turn(
                agent, "Continue briefly from where you stopped."
            )
            if reply.strip():
                return ProbeCheckResult(
                    id="P6",
                    name="Interruption Context",
                    capability="interruption_context",
                    tier="optional",
                    status="pass",
                    latency_ms=total_ms,
                    message="record_interruption() accepted and next turn completed cleanly.",
                    details={"response_preview": reply.strip()[:80]},
                )
            return ProbeCheckResult(
                id="P6",
                name="Interruption Context",
                capability="interruption_context",
                tier="optional",
                status="fail",
                latency_ms=total_ms,
                message="Follow-up turn after record_interruption() returned empty text.",
                error_code="INTERRUPTION_CONTEXT_EMPTY",
                next_action="Ensure `record_interruption()` context does not suppress the next reply.",
            )
        except Exception as exc:
            return ProbeCheckResult(
                id="P6",
                name="Interruption Context",
                capability="interruption_context",
                tier="optional",
                status="fail",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                message=f"Interruption context probe error: {_redact_known_secrets(str(exc)) or type(exc).__name__}",
                error_code="INTERRUPTION_CONTEXT_ERROR",
                next_action="Fix `record_interruption()` implementation or set `capabilities.interruption_context=False`.",
            )

    async def _check_p7_proactive_reports(
        self,
        agent: DialogueAgent,
        caps: AgentCapabilities,
    ) -> ProbeCheckResult:
        t0 = time.perf_counter()
        try:
            stream = agent.proactive_reports()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if not caps.proactive_reports:
                if stream is not None and hasattr(stream, "aclose"):
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(stream.aclose(), timeout=1.0)
                return ProbeCheckResult(
                    id="P7",
                    name="Proactive Reports",
                    capability="proactive_reports",
                    tier="optional",
                    status="skip",
                    latency_ms=elapsed_ms,
                    message="Agent does not declare proactive_reports capability.",
                )

            is_async_iter = (
                stream is not None
                and hasattr(stream, "__aiter__")
                and hasattr(stream, "__anext__")
            )
            if stream is not None and hasattr(stream, "aclose"):
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(stream.aclose(), timeout=1.0)

            if is_async_iter:
                return ProbeCheckResult(
                    id="P7",
                    name="Proactive Reports",
                    capability="proactive_reports",
                    tier="optional",
                    status="pass",
                    latency_ms=elapsed_ms,
                    message="proactive_reports() returned a valid async iterator and closed cleanly.",
                )

            return ProbeCheckResult(
                id="P7",
                name="Proactive Reports",
                capability="proactive_reports",
                tier="optional",
                status="fail",
                latency_ms=elapsed_ms,
                message="Agent declared proactive_reports=True but proactive_reports() did not return an async iterator.",
                error_code="PROACTIVE_REPORTS_INVALID",
                next_action="Return an `AsyncIterator[ProactiveReport]` from `proactive_reports()` or set `capabilities.proactive_reports=False`.",
            )
        except Exception as exc:
            return ProbeCheckResult(
                id="P7",
                name="Proactive Reports",
                capability="proactive_reports",
                tier="optional",
                status="fail",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                message=f"Proactive reports probe error: {_redact_known_secrets(str(exc)) or type(exc).__name__}",
                error_code="PROACTIVE_REPORTS_ERROR",
                next_action="Fix `proactive_reports()` or set `capabilities.proactive_reports=False`.",
            )

    async def _check_p8_tool_access(
        self,
        agent: DialogueAgent,
        caps: AgentCapabilities,
    ) -> ProbeCheckResult:
        if not caps.tool_access:
            return ProbeCheckResult(
                id="P8",
                name="Read-Only Tool Access",
                capability="tool_access",
                tier="optional",
                status="skip",
                message="Agent does not declare tool_access capability.",
            )
        if not self.probe_tools:
            return ProbeCheckResult(
                id="P8",
                name="Read-Only Tool Access",
                capability="tool_access",
                tier="optional",
                status="skip",
                message="Skipped active tool probe (opt-in via probe_tools=True / --probe-tools).",
                next_action="Pass `--probe-tools` to actively verify read-only tool invocation.",
            )

        t0 = time.perf_counter()
        try:
            reply, _, _, total_ms = await self._collect_turn(
                agent,
                "Using your read-only tools if available, tell me today's date or the current working directory in one short sentence.",
            )
            if reply.strip():
                return ProbeCheckResult(
                    id="P8",
                    name="Read-Only Tool Access",
                    capability="tool_access",
                    tier="optional",
                    status="pass",
                    latency_ms=total_ms,
                    message="Read-only tool prompt completed without permission hang.",
                    details={"response_preview": reply.strip()[:100]},
                )
            return ProbeCheckResult(
                id="P8",
                name="Read-Only Tool Access",
                capability="tool_access",
                tier="optional",
                status="fail",
                latency_ms=total_ms,
                message="Read-only tool prompt returned an empty response.",
                error_code="TOOL_ACCESS_EMPTY",
                next_action="Check tool execution wiring and return a spoken response after tool calls.",
            )
        except Exception as exc:
            return ProbeCheckResult(
                id="P8",
                name="Read-Only Tool Access",
                capability="tool_access",
                tier="optional",
                status="fail",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                message=f"Tool access probe error: {_redact_known_secrets(str(exc)) or type(exc).__name__}",
                error_code="TOOL_ACCESS_ERROR",
                next_action="Check tool execution permissions and timeouts, then re-run `afterslowly probe --probe-tools --json`.",
            )

    def _finalize_report(
        self,
        *,
        agent: DialogueAgent,
        plugin_id: str | None,
        overall_t0: float,
        declared_caps: dict[str, Any],
        verified: dict[str, bool],
        metrics: dict[str, Any],
        checks: list[ProbeCheckResult],
    ) -> ProbeReport:
        required_ok = all(
            c.status in ("pass", "warn") for c in checks if c.tier == "required"
        )
        first_failed = next(
            (c for c in checks if c.tier == "required" and c.status == "fail"),
            None,
        )
        return ProbeReport(
            passed=required_ok,
            plugin_id=plugin_id,
            model_id=getattr(agent, "model_id", "") or type(agent).__name__,
            verified_at=_utc_now_iso(),
            total_duration_ms=(time.perf_counter() - overall_t0) * 1000.0,
            declared_capabilities=declared_caps,
            verified_capabilities=verified,
            metrics=metrics,
            checks=checks,
            error_code=first_failed.error_code if first_failed else None,
            next_action=first_failed.next_action if first_failed else None,
        )


async def probe_agent(
    agent: DialogueAgent,
    *,
    plugin_id: str | None = None,
    timeout_s: float = 15.0,
    cancel_budget_ms: float = 500.0,
    cancel_hard_budget_ms: float = 2000.0,
    probe_tools: bool = False,
    startup_only: bool = False,
    close_agent: bool = True,
) -> ProbeReport:
    """Convenience wrapper running :class:`AgentCapabilityProbe` on an agent instance."""
    runner = AgentCapabilityProbe(
        timeout_s=timeout_s,
        cancel_budget_ms=cancel_budget_ms,
        cancel_hard_budget_ms=cancel_hard_budget_ms,
        probe_tools=probe_tools,
        startup_only=startup_only,
    )
    return await runner.probe_agent(agent, plugin_id=plugin_id, close_agent=close_agent)


async def probe_worker(
    worker: WorkerBackend,
    *,
    plugin_id: str | None = None,
    timeout_s: float = 15.0,
    close_worker: bool = True,
) -> ProbeReport:
    """Convenience wrapper running :meth:`AgentCapabilityProbe.probe_worker` on a worker instance."""
    runner = AgentCapabilityProbe(timeout_s=timeout_s)
    return await runner.probe_worker(worker, plugin_id=plugin_id, close_worker=close_worker)


async def probe_plugin(
    plugin_id: str,
    config: dict[str, Any] | None = None,
    *,
    kind: ProbeKind = "auto",
    registry: PluginRegistry | None = None,
    instance_dir: Path | str | None = None,
    timeout_s: float = 15.0,
    cancel_budget_ms: float = 500.0,
    cancel_hard_budget_ms: float = 2000.0,
    probe_tools: bool = False,
    startup_only: bool = False,
) -> ProbeReport:
    """Convenience wrapper instantiating and probing an isolated agent or worker plugin."""
    runner = AgentCapabilityProbe(
        timeout_s=timeout_s,
        cancel_budget_ms=cancel_budget_ms,
        cancel_hard_budget_ms=cancel_hard_budget_ms,
        probe_tools=probe_tools,
        startup_only=startup_only,
    )
    return await runner.probe_plugin(
        plugin_id,
        config,
        kind=kind,
        registry=registry,
        instance_dir=instance_dir,
    )


__all__ = [
    "AgentCapabilityProbe",
    "BUILTIN_OPENAI_COMPAT_KEY_ENVS",
    "DEFAULT_API_KEY_ENVS",
    "DEFAULT_CLI_PROBES",
    "DEFAULT_LOCAL_ENDPOINTS",
    "EXTERNAL_PROVIDER_KEY_ENVS",
    "ProbeCheckResult",
    "ProbeKind",
    "ProbeReport",
    "ProbeStatus",
    "ProbeTier",
    "detect_api_key_envs",
    "detect_clis",
    "detect_hardware",
    "detect_local_endpoints",
    "discover_environment",
    "ensure_instance_dir_on_sys_path",
    "probe_agent",
    "probe_plugin",
    "probe_worker",
]
