"""Built-in zero-CLI-dependency connectors for After Slowly runtime."""

from __future__ import annotations

from typing import Any

__all__ = [
    "OpenAICompatibleAgent",
    "OpenAICompatibleAuthError",
    "OpenAICompatibleConfig",
    "OpenAICompatibleError",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from afterslowly.runtime.connectors import openai_compat

        return getattr(openai_compat, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
