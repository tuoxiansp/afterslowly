"""Universal OpenAI-compatible HTTP SSE :class:`DialogueAgent`.

The sole zero-CLI-dependency built-in coordinator in After Slowly. Works with
OpenAI, Ollama, LM Studio, vLLM, OpenRouter, DeepSeek, Groq, and any server
implementing ``POST /v1/chat/completions`` with SSE streaming and optional
OpenAI function/tool calling.

Note: Voice spoken-text filtering and ``[SILENT]`` guarding are owned centrally
by :class:`~afterslowly.runtime.middleware.VoiceAgentMiddleware`.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
import contextlib
from dataclasses import dataclass, field
import inspect
import json
import logging
import os
import time
from typing import Any, TypeAlias
from urllib.parse import urlparse

import httpx

from afterslowly.core.interfaces import (
    AgentCapabilities,
    AgentChunk,
    AvailabilityResult,
    CancelEvent,
    DialogueAgent,
    is_cancelled,
)
from afterslowly.core.spoken_text_filter import is_silent_token

logger = logging.getLogger(__name__)

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_API_KEY_ENV = "OPENAI_API_KEY"

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_PROTECTED_BODY_KEYS = frozenset({"model", "messages", "stream"})

ToolExecutor: TypeAlias = Callable[[str, dict[str, Any]], Awaitable[Any] | Any]


class OpenAICompatibleError(RuntimeError):
    """Base error raised by :class:`OpenAICompatibleAgent`."""


class OpenAICompatibleAuthError(OpenAICompatibleError):
    """Raised when credentials are missing or rejected by the upstream endpoint."""


def _is_local_base_url(base_url: str) -> bool:
    try:
        host = (urlparse(base_url).hostname or "").strip().lower()
        return host in _LOCAL_HOSTS or host.endswith(".local")
    except Exception:
        return False


def _normalize_base_url(raw: str | None) -> str:
    return ((raw or "").strip() or DEFAULT_OPENAI_BASE_URL).rstrip("/")


def _extract_error_detail(raw_body: str, *, max_len: int = 120) -> str:
    """Extract a compact single-line human-readable error message from a raw HTTP body."""
    cleaned = (raw_body or "").strip()
    if not cleaned:
        return ""
    detail = ""
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict):
        err_obj = parsed.get("error")
        if isinstance(err_obj, dict):
            msg = err_obj.get("message") or err_obj.get("detail") or ""
            code = err_obj.get("code") or err_obj.get("type") or ""
            msg_str = str(msg).strip()
            code_str = str(code).strip()
            if msg_str and code_str and code_str.lower() not in msg_str.lower():
                detail = f"{code_str}: {msg_str}"
            else:
                detail = msg_str or code_str
        elif isinstance(err_obj, str):
            detail = err_obj.strip()
        if not detail:
            for key in ("message", "detail", "reason"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    detail = val.strip()
                    break
    if not detail:
        # Strip HTML noise or collapse raw plaintext to one compact line
        detail = cleaned

    one_line = " ".join(detail.split())
    if len(one_line) > max_len:
        one_line = one_line[: max_len - 3].rstrip() + "..."
    return one_line


def _format_http_error(
    status_code: int,
    raw_body: str,
    *,
    base_url: str,
    api_key_env: str,
) -> str:
    """Compress upstream HTTP error responses into a concise 1-line human-readable message."""
    detail = _extract_error_detail(raw_body)
    if status_code in (401, 403):
        base = f"Authentication failed (HTTP {status_code}) for {base_url}: check {api_key_env}"
        return f"{base} ({detail})." if detail else f"{base}."
    if status_code == 429:
        base = f"Rate limited or quota exceeded (HTTP 429) at {base_url}"
        return f"{base}: {detail}" if detail else f"{base}."
    if status_code == 404:
        base = f"Model or endpoint not found (HTTP 404) at {base_url}"
        return f"{base}: {detail}" if detail else f"{base}."
    if status_code >= 500:
        base = f"Upstream LLM server error (HTTP {status_code}) at {base_url}"
        return f"{base}: {detail}" if detail else f"{base}."
    base = f"LLM request failed (HTTP {status_code}) at {base_url}"
    return f"{base}: {detail}" if detail else f"{base}."


def _format_transport_error(
    exc: httpx.HTTPError,
    *,
    base_url: str,
    timeout_s: float,
) -> str:
    """Compress httpx connection/timeout errors into a concise 1-line message."""
    if isinstance(exc, httpx.ConnectError):
        return f"Could not connect to LLM endpoint {base_url} (server unreachable or not running)."
    if isinstance(exc, httpx.TimeoutException):
        return f"LLM endpoint {base_url} timed out after {timeout_s:.0f}s."
    detail = " ".join(str(exc).split())
    if len(detail) > 120:
        detail = detail[:117].rstrip() + "..."
    return f"Network error contacting {base_url}: {detail or type(exc).__name__}"


async def _wait_cancel_event(cancel_event: CancelEvent) -> None:
    if isinstance(cancel_event, asyncio.Event):
        await cancel_event.wait()
        return
    while not cancel_event.is_set():
        await asyncio.sleep(0.005)


async def _anext_or_cancel(
    iterator: AsyncIterator[str],
    cancel_event: CancelEvent | None,
) -> tuple[bool, str | None]:
    """Advance ``iterator`` or return ``(True, None)`` promptly on cancellation."""
    if is_cancelled(cancel_event):
        return True, None
    if cancel_event is None:
        try:
            return False, await anext(iterator)
        except StopAsyncIteration:
            return False, None

    next_task: asyncio.Task[str] = asyncio.create_task(anext(iterator))  # type: ignore[arg-type]
    cancel_task = asyncio.create_task(_wait_cancel_event(cancel_event))
    closing = False
    try:
        done, _ = await asyncio.wait(
            {next_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel_task in done or is_cancelled(cancel_event):
            return True, None
        try:
            return False, next_task.result()
        except StopAsyncIteration:
            return False, None
    except GeneratorExit:
        closing = True
        raise
    finally:
        for task in (next_task, cancel_task):
            if not task.done():
                task.cancel()
        if not closing:
            for task in (next_task, cancel_task):
                if not task.done():
                    with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
                        await task
                elif not task.cancelled():
                    with contextlib.suppress(StopAsyncIteration, Exception):
                        task.exception()


@dataclass(slots=True)
class OpenAICompatibleConfig:
    """Configuration for :class:`OpenAICompatibleAgent`."""

    base_url: str = DEFAULT_OPENAI_BASE_URL
    model: str = DEFAULT_OPENAI_MODEL
    api_key: str | None = None
    api_key_env: str = DEFAULT_OPENAI_API_KEY_ENV
    system_prompt: str | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_s: float = 60.0
    connect_timeout_s: float = 10.0
    max_history_turns: int = 20
    max_tool_rounds: int = 5


class OpenAICompatibleAgent(DialogueAgent):
    """Lean streaming :class:`DialogueAgent` for OpenAI-compatible HTTP endpoints."""

    def __init__(
        self,
        config: OpenAICompatibleConfig | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        system_prompt: str | None = None,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
        connect_timeout_s: float | None = None,
        max_history_turns: int | None = None,
        max_tool_rounds: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_executor: ToolExecutor | None = None,
        http_client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        env_base_url = (
            os.environ.get("DUPLEX_OPENAI_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or DEFAULT_OPENAI_BASE_URL
        )
        env_model = (
            os.environ.get("DUPLEX_OPENAI_MODEL")
            or os.environ.get("DUPLEX_AGENT_MODEL")
            or DEFAULT_OPENAI_MODEL
        )
        env_api_key_env = (
            os.environ.get("DUPLEX_OPENAI_API_KEY_ENV")
            or DEFAULT_OPENAI_API_KEY_ENV
        )

        base = config or OpenAICompatibleConfig(
            base_url=env_base_url,
            model=env_model,
            api_key_env=env_api_key_env,
        )

        resolved_headers = dict(base.extra_headers)
        if extra_headers:
            resolved_headers.update(extra_headers)

        resolved_extra_body: dict[str, Any] | None
        if base.extra_body is None and extra_body is None:
            resolved_extra_body = None
        else:
            resolved_extra_body = dict(base.extra_body or {})
            if extra_body:
                resolved_extra_body.update(extra_body)

        explicit_prompt = system_prompt if system_prompt is not None else base.system_prompt
        self._explicit_system_prompt: str | None = explicit_prompt

        self.config = OpenAICompatibleConfig(
            base_url=_normalize_base_url(base_url if base_url is not None else base.base_url),
            model=(model if model is not None else base.model).strip() or DEFAULT_OPENAI_MODEL,
            api_key=api_key if api_key is not None else base.api_key,
            api_key_env=(
                (api_key_env if api_key_env is not None else base.api_key_env).strip()
                or DEFAULT_OPENAI_API_KEY_ENV
            ),
            system_prompt=explicit_prompt,
            extra_headers=resolved_headers,
            extra_body=resolved_extra_body,
            temperature=temperature if temperature is not None else base.temperature,
            max_tokens=max_tokens if max_tokens is not None else base.max_tokens,
            timeout_s=timeout_s if timeout_s is not None else base.timeout_s,
            connect_timeout_s=(
                connect_timeout_s if connect_timeout_s is not None else base.connect_timeout_s
            ),
            max_history_turns=(
                max_history_turns if max_history_turns is not None else base.max_history_turns
            ),
            max_tool_rounds=(
                max_tool_rounds if max_tool_rounds is not None else base.max_tool_rounds
            ),
        )

        self.model_id: str = f"openai-compat:{self.config.model}"
        self._loaded: bool = False
        self._client: httpx.AsyncClient | None = http_client
        self._owns_client: bool = http_client is None
        self._transport: httpx.AsyncBaseTransport | None = transport

        self._tools: list[dict[str, Any]] = list(tools) if tools else []
        self._tool_executor: ToolExecutor | None = tool_executor
        self._turn_sent_callback: Callable[[], None] | None = None

        self._turn_lock = asyncio.Lock()
        self._turn_in_progress: bool = False
        self._pending_interruption_heard: str | None = None
        self._history: list[dict[str, str]] = []

        self.last_ttft_ms: float | None = None
        self.last_stop_reason: str | None = None
        self.last_usage: dict[str, Any] = {}

    @property
    def explicit_system_prompt(self) -> str | None:
        return self._explicit_system_prompt

    @property
    def system_prompt(self) -> str:
        return self.config.system_prompt or ""

    def set_system_prompt(self, prompt: str | None) -> None:
        """Set the active system message (used by :class:`VoiceAgentMiddleware`)."""
        self.config.system_prompt = prompt

    def attach_tools(
        self,
        tools: list[dict[str, Any]] | None,
        tool_executor: ToolExecutor | None,
    ) -> None:
        """Attach optional OpenAI function tool definitions and async/sync executor."""
        self._tools = list(tools) if tools else []
        self._tool_executor = tool_executor

    @property
    def capabilities(self) -> AgentCapabilities:
        has_tools = bool(self._tools and self._tool_executor is not None)
        has_delegate = has_tools and any(
            isinstance(t, dict)
            and isinstance(t.get("function"), dict)
            and t["function"].get("name") == "delegate_task"
            for t in self._tools
        )
        return AgentCapabilities(
            incremental_streaming=True,
            cooperative_cancel=True,
            multi_turn_state=True,
            system_prompt_injection="native",
            interruption_context=False,
            silent_skip=False,
            proactive_reports=False,
            session_persistence=False,
            tool_access=has_tools,
            async_delegation=has_delegate,
        )

    @property
    def history(self) -> list[dict[str, str]]:
        """Read-only shallow copy of tracked multi-turn history."""
        return [dict(item) for item in self._history]

    def set_next_turn_sent_callback(self, callback: Callable[[], None] | None) -> None:
        self._turn_sent_callback = callback

    def _resolve_api_key(self) -> str:
        if self.config.api_key is not None and self.config.api_key.strip():
            return self.config.api_key.strip()
        if self.config.api_key_env:
            return os.environ.get(self.config.api_key_env, "").strip()
        return ""

    def _build_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
        }
        api_key = self._resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if self.config.extra_headers:
            headers.update(self.config.extra_headers)
        return headers

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            timeout = httpx.Timeout(
                timeout=self.config.timeout_s,
                connect=self.config.connect_timeout_s,
            )
            self._client = httpx.AsyncClient(
                timeout=timeout,
                transport=self._transport,
            )
            self._owns_client = True
        return self._client

    async def start(self) -> None:
        """Initialize the HTTP client and verify API key presence for remote endpoints."""
        api_key = self._resolve_api_key()
        if not api_key and not _is_local_base_url(self.config.base_url):
            raise OpenAICompatibleAuthError(
                f"API key environment variable {self.config.api_key_env!r} is not set "
                f"for remote endpoint {self.config.base_url!r}."
            )
        self._ensure_client()
        self._loaded = True
        logger.info(
            "OpenAICompatibleAgent ready (base_url=%s, model=%s, local=%s)",
            self.config.base_url,
            self.config.model,
            _is_local_base_url(self.config.base_url),
        )

    async def health_check(self) -> AvailabilityResult:
        """Verify endpoint connectivity and authentication via ``GET /models``."""
        api_key = self._resolve_api_key()
        if not api_key and not _is_local_base_url(self.config.base_url):
            return AvailabilityResult(
                available=False,
                reason="auth_required",
                hint=f"Set environment variable {self.config.api_key_env} for {self.config.base_url}.",
            )
        client = self._ensure_client()
        url = f"{self.config.base_url}/models"
        try:
            resp = await client.get(
                url,
                headers=self._build_headers(),
                timeout=min(self.config.connect_timeout_s, 10.0),
            )
        except httpx.HTTPError as exc:
            return AvailabilityResult(
                available=False,
                reason="server_unreachable",
                hint=_format_transport_error(
                    exc,
                    base_url=self.config.base_url,
                    timeout_s=min(self.config.connect_timeout_s, 10.0),
                ),
            )

        if resp.status_code in (401, 403):
            return AvailabilityResult(
                available=False,
                reason="auth_required",
                hint=_format_http_error(
                    resp.status_code,
                    resp.text,
                    base_url=self.config.base_url,
                    api_key_env=self.config.api_key_env,
                ),
            )
        if resp.status_code >= 500:
            return AvailabilityResult(
                available=False,
                reason="server_error",
                hint=_format_http_error(
                    resp.status_code,
                    resp.text,
                    base_url=self.config.base_url,
                    api_key_env=self.config.api_key_env,
                ),
            )
        return AvailabilityResult(available=True)

    async def close(self) -> None:
        self._loaded = False
        if self._client is not None and self._owns_client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def reset_history(self) -> None:
        self._history.clear()
        self._pending_interruption_heard = None
        self.last_stop_reason = None
        self.last_usage = {}

    async def areset_history(self) -> None:
        self.reset_history()

    def record_interruption(self, spoken_text: str) -> None:
        """Trim tracked assistant history to the excerpt the user actually heard."""
        spoken = (spoken_text or "").strip() or "[interrupted before speaking]"
        if self._turn_in_progress:
            self._pending_interruption_heard = spoken
            return
        if self._history and self._history[-1].get("role") == "assistant":
            self._history[-1]["content"] = spoken
        elif self._history and self._history[-1].get("role") == "user":
            self._history.append({"role": "assistant", "content": spoken})

    def _build_messages(self, user_text: str) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        sys_prompt = self.system_prompt.strip()
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})

        max_msgs = max(0, int(self.config.max_history_turns) * 2)
        recent = self._history[-max_msgs:] if max_msgs else []
        messages.extend(recent)
        messages.append({"role": "user", "content": user_text})
        return messages

    def _build_request_body(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": True,
        }
        if self.config.temperature is not None:
            body["temperature"] = self.config.temperature
        if self.config.max_tokens is not None:
            body["max_tokens"] = self.config.max_tokens
        if self._tools and self._tool_executor is not None:
            body["tools"] = self._tools
        if self.config.extra_body:
            for key, value in self.config.extra_body.items():
                if key not in _PROTECTED_BODY_KEYS:
                    body[key] = value
        return body

    async def _stream_completion_round(
        self,
        messages: list[dict[str, Any]],
        cancel_event: CancelEvent | None,
        t_start: float,
        round_tool_calls: list[dict[str, Any]],
        round_text_parts: list[str],
    ) -> AsyncIterator[AgentChunk]:
        client = self._ensure_client()
        url = f"{self.config.base_url}/chat/completions"
        headers = self._build_headers()
        body = self._build_request_body(messages)
        accumulated_calls: dict[int, dict[str, Any]] = {}

        if self._turn_sent_callback is not None:
            cb = self._turn_sent_callback
            self._turn_sent_callback = None
            with contextlib.suppress(Exception):
                cb()

        try:
            async with client.stream("POST", url, headers=headers, json=body) as response:
                if response.status_code in (401, 403):
                    raw_err = (await response.aread()).decode("utf-8", errors="replace").strip()
                    raise OpenAICompatibleAuthError(
                        _format_http_error(
                            response.status_code,
                            raw_err,
                            base_url=self.config.base_url,
                            api_key_env=self.config.api_key_env,
                        )
                    )
                if response.status_code >= 400:
                    raw_err = (await response.aread()).decode("utf-8", errors="replace").strip()
                    raise OpenAICompatibleError(
                        _format_http_error(
                            response.status_code,
                            raw_err,
                            base_url=self.config.base_url,
                            api_key_env=self.config.api_key_env,
                        )
                    )

                content_type = (response.headers.get("content-type") or "").lower()
                if "application/json" in content_type and "text/event-stream" not in content_type:
                    raw_body = (await response.aread()).decode("utf-8", errors="replace")
                    if is_cancelled(cancel_event):
                        return
                    payload = json.loads(raw_body)
                    if isinstance(payload.get("usage"), dict):
                        self.last_usage = dict(payload["usage"])
                    text, non_stream_calls = _extract_non_streaming_response(payload)
                    round_tool_calls.extend(non_stream_calls)
                    if text:
                        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                        if self.last_ttft_ms is None:
                            self.last_ttft_ms = elapsed_ms
                        round_text_parts.append(text)
                        yield AgentChunk(
                            text=text,
                            is_final=not bool(non_stream_calls),
                            latency_ms=elapsed_ms,
                        )
                    return

                lines_iter = response.aiter_lines()
                while True:
                    cancelled, line = await _anext_or_cancel(lines_iter, cancel_event)
                    if cancelled:
                        return
                    if line is None:
                        break
                    stripped = line.strip()
                    if not stripped or stripped.startswith(":") or not stripped.startswith("data:"):
                        continue
                    data_str = stripped[5:].strip()
                    if not data_str:
                        continue
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        logger.debug("Skipping malformed SSE JSON line: %r", data_str[:120])
                        continue

                    if isinstance(event, dict) and isinstance(event.get("usage"), dict):
                        self.last_usage = dict(event["usage"])

                    delta_text = _extract_delta_text(event)
                    if delta_text:
                        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                        if self.last_ttft_ms is None:
                            self.last_ttft_ms = elapsed_ms
                        round_text_parts.append(delta_text)
                        yield AgentChunk(text=delta_text, is_final=False, latency_ms=elapsed_ms)

                    _accumulate_delta_tool_calls(event, accumulated_calls)
        except httpx.HTTPError as exc:
            raise OpenAICompatibleError(
                _format_transport_error(
                    exc,
                    base_url=self.config.base_url,
                    timeout_s=self.config.timeout_s,
                )
            ) from exc

        for idx in sorted(accumulated_calls):
            call = accumulated_calls[idx]
            fn = call["function"]
            if fn.get("name"):
                round_tool_calls.append(
                    {
                        "id": call.get("id") or f"call_{idx}",
                        "type": "function",
                        "function": {
                            "name": fn["name"],
                            "arguments": fn.get("arguments", ""),
                        },
                    }
                )

    async def _invoke_tool(self, name: str, raw_arguments: str) -> str:
        assert self._tool_executor is not None
        try:
            args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            if not isinstance(args, dict):
                args = {"value": args}
        except json.JSONDecodeError as exc:
            return json.dumps({"ok": False, "error": f"invalid_json: {exc}"}, ensure_ascii=False)

        try:
            result = self._tool_executor(name, args)
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:
            logger.exception("Tool %r execution failed", name)
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False)

    async def chat_stream(
        self,
        user_text: str,
        cancel_event: CancelEvent | None = None,
    ) -> AsyncIterator[AgentChunk]:
        """Stream reply chunks via SSE with prompt cancellation and optional tool loop."""
        cleaned_user = (user_text or "").strip()
        if not cleaned_user or is_cancelled(cancel_event):
            return

        async with self._turn_lock:
            if is_cancelled(cancel_event):
                return
            if not self._loaded:
                await self.start()
            if is_cancelled(cancel_event):
                return

            messages = self._build_messages(cleaned_user)
            t_start = time.perf_counter()
            self.last_ttft_ms = None
            self.last_stop_reason = None
            self.last_usage = {}
            self._turn_in_progress = True
            self._pending_interruption_heard = None
            emitted_parts: list[str] = []
            errored = False
            history_committed = False

            def _commit_history() -> None:
                nonlocal history_committed
                if history_committed or errored:
                    return
                history_committed = True
                reply = "".join(emitted_parts).strip()
                if is_cancelled(cancel_event):
                    self.last_stop_reason = "cancelled"
                    heard = self._pending_interruption_heard or reply or "[interrupted before speaking]"
                    self._pending_interruption_heard = None
                    self._history.append({"role": "user", "content": cleaned_user})
                    self._history.append({"role": "assistant", "content": heard})
                elif is_silent_token(reply):
                    self.last_stop_reason = "silent"
                else:
                    self.last_stop_reason = "completed"
                    if reply:
                        self._history.append({"role": "user", "content": cleaned_user})
                        self._history.append({"role": "assistant", "content": reply})

            try:
                max_rounds = max(1, int(self.config.max_tool_rounds))
                for _round_idx in range(max_rounds):
                    if is_cancelled(cancel_event):
                        return
                    round_tool_calls: list[dict[str, Any]] = []
                    round_text_parts: list[str] = []

                    async for chunk in self._stream_completion_round(
                        messages,
                        cancel_event,
                        t_start,
                        round_tool_calls,
                        round_text_parts,
                    ):
                        if is_cancelled(cancel_event):
                            return
                        if chunk.text:
                            emitted_parts.append(chunk.text)
                        yield AgentChunk(
                            text=chunk.text,
                            is_final=False,
                            latency_ms=chunk.latency_ms,
                        )

                    if is_cancelled(cancel_event):
                        return

                    if not round_tool_calls or self._tool_executor is None:
                        break

                    assistant_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": "".join(round_text_parts) or None,
                        "tool_calls": round_tool_calls,
                    }
                    messages.append(assistant_msg)

                    for call in round_tool_calls:
                        if is_cancelled(cancel_event):
                            return
                        fn = call["function"]
                        tool_result = await self._invoke_tool(
                            fn["name"],
                            str(fn.get("arguments") or ""),
                        )
                        if is_cancelled(cancel_event):
                            return
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call["id"],
                                "name": fn["name"],
                                "content": tool_result,
                            }
                        )

                if not is_cancelled(cancel_event):
                    _commit_history()
                    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                    yield AgentChunk(text="", is_final=True, latency_ms=elapsed_ms)
            except Exception:
                errored = True
                self.last_stop_reason = "error"
                raise
            finally:
                self._turn_in_progress = False
                _commit_history()


def _extract_delta_text(event: Any) -> str:
    if not isinstance(event, dict):
        return ""
    choices = event.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    delta = first.get("delta")
    if isinstance(delta, dict):
        content = delta.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") in (None, "text", "output_text")
            )
    msg = first.get("message")
    if isinstance(msg, dict) and isinstance(msg.get("content"), str):
        return msg["content"]
    return ""


def _accumulate_delta_tool_calls(
    event: Any,
    accumulated: dict[int, dict[str, Any]],
) -> None:
    if not isinstance(event, dict):
        return
    choices = event.get("choices")
    if not isinstance(choices, list) or not choices:
        return
    first = choices[0]
    if not isinstance(first, dict):
        return
    delta = first.get("delta")
    if not isinstance(delta, dict):
        return
    raw_calls = delta.get("tool_calls")
    if not isinstance(raw_calls, list):
        return
    for pos, item in enumerate(raw_calls):
        if not isinstance(item, dict):
            continue
        idx = int(item.get("index", pos))
        slot = accumulated.setdefault(
            idx,
            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
        )
        if isinstance(item.get("id"), str) and item["id"]:
            slot["id"] = item["id"]
        fn = item.get("function")
        if isinstance(fn, dict):
            if isinstance(fn.get("name"), str) and fn["name"]:
                slot["function"]["name"] += fn["name"]
            if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                slot["function"]["arguments"] += fn["arguments"]


def _extract_non_streaming_response(payload: Any) -> tuple[str, list[dict[str, Any]]]:
    if not isinstance(payload, dict):
        return "", []
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", []
    first = choices[0]
    if not isinstance(first, dict):
        return "", []
    msg = first.get("message")
    text = ""
    tool_calls: list[dict[str, Any]] = []
    if isinstance(msg, dict):
        if isinstance(msg.get("content"), str):
            text = msg["content"]
        raw_calls = msg.get("tool_calls")
        if isinstance(raw_calls, list):
            for idx, item in enumerate(raw_calls):
                if not isinstance(item, dict):
                    continue
                fn = item.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
                    tool_calls.append(
                        {
                            "id": str(item.get("id") or f"call_{idx}"),
                            "type": "function",
                            "function": {
                                "name": fn["name"],
                                "arguments": str(fn.get("arguments") or ""),
                            },
                        }
                    )
    elif isinstance(first.get("text"), str):
        text = first["text"]
    return text, tool_calls


__all__ = [
    "DEFAULT_OPENAI_API_KEY_ENV",
    "DEFAULT_OPENAI_BASE_URL",
    "DEFAULT_OPENAI_MODEL",
    "OpenAICompatibleAgent",
    "OpenAICompatibleAuthError",
    "OpenAICompatibleConfig",
    "OpenAICompatibleError",
    "ToolExecutor",
]
