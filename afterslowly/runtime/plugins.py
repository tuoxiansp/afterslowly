"""Entry-point descriptors for built-in ``afterslowly.runtime`` plugins.

Heavy/optional dependencies (such as ``httpx``) are imported lazily inside
factories so plugin discovery stays lightweight and strictly acyclic.
"""

from __future__ import annotations

import importlib.util
from typing import Any

from afterslowly.core.interfaces import AvailabilityResult, PluginDescriptor

_OPENAI_COMPAT_KWARGS: frozenset[str] = frozenset(
    {
        "base_url",
        "model",
        "api_key",
        "api_key_env",
        "system_prompt",
        "extra_headers",
        "extra_body",
        "temperature",
        "max_tokens",
        "timeout_s",
        "connect_timeout_s",
        "max_history_turns",
        "max_tool_rounds",
        "tools",
        "tool_executor",
        "http_client",
        "transport",
    }
)


def _check_openai_compat_available() -> AvailabilityResult:
    if importlib.util.find_spec("httpx") is None:
        return AvailabilityResult(
            available=False,
            reason="missing_dependency",
            hint="Install `httpx` to use the openai-compatible coordinator plugin.",
        )
    return AvailabilityResult(available=True)


def _create_openai_compat_agent(cfg: dict[str, Any]) -> Any:
    from afterslowly.runtime.connectors.openai_compat import OpenAICompatibleAgent

    kwargs = {k: v for k, v in cfg.items() if k in _OPENAI_COMPAT_KWARGS and v is not None}
    return OpenAICompatibleAgent(**kwargs)


def openai_compatible_agent_descriptor() -> PluginDescriptor:
    """Entry-point factory for ``afterslowly.agent`` -> ``openai-compatible``."""
    return PluginDescriptor(
        kind="agent",
        plugin_id="openai-compatible",
        display_name="OpenAI-Compatible HTTP (OpenAI / Ollama / vLLM / OpenRouter)",
        factory=_create_openai_compat_agent,
        platforms=("any",),
        is_available=_check_openai_compat_available,
        aliases=(
            "openai",
            "openai-compat",
            "openai_compatible",
            "ollama",
            "lmstudio",
            "lm-studio",
            "deepseek",
            "groq",
            "vllm",
            "openrouter",
        ),
    )


__all__ = ["openai_compatible_agent_descriptor"]
