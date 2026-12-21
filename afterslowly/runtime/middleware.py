"""Mandatory voice middleware wrapping every ``DialogueAgent``.

Single source of truth for:
- One concise, composable voice system prompt (with optional
  ``system_prompt_append`` and 4-tool async delegation guidance).
- Full-duplex interruption context prefixing (:func:`format_interruption_prefix`).
- Single-pass :class:`~afterslowly.core.spoken_text_filter.StreamingSpokenTextFilter`
  and ``[SILENT]`` guard applied unconditionally to every wrapped agent stream.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass, field
import os
from pathlib import Path
import shlex
import shutil
import sys
from typing import TYPE_CHECKING, Any

from afterslowly.core.interfaces import (
    AgentCapabilities,
    AgentChunk,
    AvailabilityResult,
    CancelEvent,
    DialogueAgent,
    ProactiveReport,
    TaskUpdate,
    is_cancelled,
)
from afterslowly.core.spoken_text_filter import (
    SILENT_REPLY_TOKEN,
    StreamingSilentTokenGuard,
    StreamingSpokenTextCleaner,
    StreamingSpokenTextFilter,
)

if TYPE_CHECKING:
    from afterslowly.core.config import WorkerAgentConfig


def format_interruption_prefix(spoken_text: str | None) -> str:
    """Build a compact context prefix describing where the user barged in."""
    cleaned = (spoken_text or "").strip()
    if cleaned:
        excerpt = cleaned if len(cleaned) <= 240 else f"...{cleaned[-240:]}"
        return (
            '[Voice context: The user interrupted your previous reply after hearing: '
            f'"{excerpt}". Continue naturally without mentioning this note.]\n'
        )
    return (
        "[Voice context: The user interrupted before hearing your previous reply. "
        "Respond naturally to their new utterance without mentioning this note.]\n"
    )


def resolve_cli_invocation() -> str:
    """Resolve the runnable ``afterslowly`` CLI command for the current interpreter."""
    seen: set[Path] = set()
    for candidate in (
        Path(sys.executable).parent / "afterslowly",
        Path(sys.executable).resolve().parent / "afterslowly",
    ):
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return shlex.quote(str(candidate))
    which_bin = shutil.which("afterslowly")
    if which_bin:
        return shlex.quote(which_bin)
    return f"{shlex.quote(sys.executable)} -m afterslowly.runtime.cli"


def build_self_control_prompt(
    config_file: Path | str,
    cli_command: str | None = None,
) -> str:
    """Build a concise self-configuration and graceful self-restart prompt block."""
    resolved_cfg = Path(config_file).expanduser().resolve()
    instance_dir = resolved_cfg.parent
    quoted_cfg = shlex.quote(str(resolved_cfg))
    cli = (cli_command or "").strip() or resolve_cli_invocation()
    return "\n".join(
        [
            "Self-Configuration & Graceful Self-Restart:",
            f"- Runtime config file: `{resolved_cfg}` (instance dir: `{instance_dir}`, CLI: `{cli}`).",
            "- You CAN and SHOULD directly edit this `config.json` when the user asks to switch models, change speech speed (`tts_speed`), tune interruption/VAD `thresholds`, or change speech `backends`. Never claim you cannot change your own configuration.",
            f"- Security rule: NEVER write raw API keys or tokens into `config.json`; secrets belong only in `{instance_dir / '.env'}`.",
            f"- Apply workflow: edit `{resolved_cfg}` -> optionally validate with `{cli} doctor --skip-probe --config-file {quoted_cfg} --json` -> run `{cli} restart --graceful --config-file {quoted_cfg} --announce \"<short return confirmation in the user's language>\" --json`.",
            f"- Anti-brick rule: whenever changing `coordinator_agent` (`plugin`, `model`, `provider`, or `base_url`), ALWAYS run `{cli} probe --startup-only --config-file {quoted_cfg} --json` BEFORE restarting; if `probe` fails, revert `{resolved_cfg}` to the last working config and report the exact failure instead of restarting into a broken state.",
            "- Running `restart --graceful` from inside this conversation schedules a safe graceful in-place restart that waits for your final spoken confirmation to finish before restarting (no mid-sentence cutoff, no manual kill/nohup), and automatically speaks your `--announce` phrase once when the desktop app reconnects.",
            "- After `restart --graceful` returns `ok: true`, briefly tell the user you are restarting and will reconnect automatically in a few seconds, then end your turn immediately.",
        ]
    )


def build_voice_system_prompt(
    *,
    worker_enabled: bool = False,
    worker_summary: str | None = None,
    system_prompt_append: str | None = None,
    config_file: Path | str | None = None,
    cli_command: str | None = None,
) -> str:
    """Assemble the single concise composable voice system prompt."""
    lines: list[str] = [
        "# Real-Time Full-Duplex Voice Assistant",
        "",
        (
            "You are a real-time full-duplex spoken voice assistant. Every final reply "
            "is spoken aloud immediately through Text-to-Speech (TTS). Follow these rules:"
        ),
        "",
        "1. Concise Spoken Style:",
        "   - Reply naturally in 1 to 2 short spoken sentences unless the user asks for detail.",
        "   - Answer directly without filler preambles and automatically match the user's language.",
        "",
        "2. Plain Spoken Text Only:",
        "   - Never output Markdown, code fences, bullet/numbered lists, headings, tables, raw URLs, file paths, or citation brackets.",
        "   - Express enumerations in natural spoken prose.",
        "",
        "3. Full-Duplex Interruptions:",
        '   - If a turn starts with `[Voice context: The user interrupted your previous reply after hearing: "..."]`, treat it as factual playback context without mentioning it or over-apologizing.',
        "",
        f"4. Silent Skip (`{SILENT_REPLY_TOKEN}`):",
        f"   - If the utterance is clearly not directed at you or is a pure closing acknowledgement with no new request, output ONLY `{SILENT_REPLY_TOKEN}`.",
    ]

    if worker_enabled:
        lines.extend(
            [
                "",
                "5. Foreground Coordinator & Background Session Management (4 Tools):",
                "   - Your foreground goal is to respond promptly, keep the voice channel free, and coordinate background sessions — never stall the user in silence waiting on slow tool loops.",
                "   - Keep inline only fast replies and brief 1–2 step actions (~a few seconds). Delegate anything slower, multi-step, or iterative asynchronously — even if you have local tools that could run it directly.",
                "   - Actively reuse background sessions: before creating a new task with `delegate_task`, check whether an existing background task covers the same ongoing work (via memory or `task_status`) and prefer continuing it with `task_message` to preserve context; only spawn a new task for genuinely unrelated work.",
                "   - Before calling any tool, emit one short natural spoken acknowledgement sentence ending with punctuation so TTS begins immediately. After delegating or messaging a task, confirm in one brief sentence and end your turn immediately without polling.",
                "   - Use `task_status`, `task_message`, and `task_cancel` to coordinate active or recent background sessions on demand.",
            ]
        )
        if worker_summary and worker_summary.strip():
            lines.append(f"   - Default worker target: {worker_summary.strip()}.")

    if config_file is not None:
        section_num = 6 if worker_enabled else 5
        self_ctrl = build_self_control_prompt(config_file, cli_command=cli_command)
        first_line, *rest_lines = self_ctrl.splitlines()
        lines.extend(["", f"{section_num}. {first_line}"])
        lines.extend(f"   {line}" for line in rest_lines)

    append_text = (system_prompt_append or "").strip()
    if append_text:
        lines.extend(["", append_text])

    return "\n".join(lines).strip() + "\n"


@dataclass(slots=True)
class VoiceStreamState:
    """Mutable telemetry collected while :func:`filter_voice_stream` runs."""

    was_silent: bool = False
    emitted_any: bool = False
    emitted_parts: list[str] = field(default_factory=list)
    last_latency_ms: float = 0.0

    @property
    def full_text(self) -> str:
        return "".join(self.emitted_parts).strip()


async def filter_voice_stream(
    chunks: AsyncIterator[AgentChunk],
    *,
    cancel_event: CancelEvent | None = None,
    clean_markdown: bool = True,
    enable_silent_guard: bool = True,
    silent_token: str = SILENT_REPLY_TOKEN,
    extra_blocked_tags: Iterable[str] | None = None,
    extra_blocked_tag_prefixes: Iterable[str] | None = None,
    extra_url_schemes: Iterable[str] | None = None,
    extra_shell_commands: Iterable[str] | None = None,
    state: VoiceStreamState | None = None,
) -> AsyncIterator[AgentChunk]:
    """Run ``StreamingSpokenTextFilter`` once over an ``AgentChunk`` async stream."""
    out_state = state if state is not None else VoiceStreamState()
    stream_filter = StreamingSpokenTextFilter(
        clean_markdown=clean_markdown,
        enable_silent_guard=enable_silent_guard,
        silent_token=silent_token,
        extra_blocked_tags=extra_blocked_tags,
        extra_blocked_tag_prefixes=extra_blocked_tag_prefixes,
        extra_url_schemes=extra_url_schemes,
        extra_shell_commands=extra_shell_commands,
    )
    saw_final = False
    try:
        async for chunk in chunks:
            if is_cancelled(cancel_event):
                return
            out_state.last_latency_ms = chunk.latency_ms
            raw_text = chunk.text or ""
            if raw_text:
                cleaned = stream_filter.push(raw_text)
                if cleaned:
                    out_state.emitted_any = True
                    out_state.emitted_parts.append(cleaned)
                    yield AgentChunk(text=cleaned, is_final=False, latency_ms=chunk.latency_ms)
            if chunk.is_final:
                saw_final = True
                break
    finally:
        aclose = getattr(chunks, "aclose", None)
        if callable(aclose):
            await aclose()

    if is_cancelled(cancel_event):
        return

    tail_clean, is_silent = stream_filter.flush()
    if is_silent:
        out_state.was_silent = True
        return

    if tail_clean:
        out_state.emitted_any = True
        out_state.emitted_parts.append(tail_clean)
        yield AgentChunk(text=tail_clean, is_final=True, latency_ms=out_state.last_latency_ms)
    elif out_state.emitted_any or saw_final:
        yield AgentChunk(text="", is_final=True, latency_ms=out_state.last_latency_ms)


class VoiceAgentMiddleware(DialogueAgent):
    """Single mandatory :class:`DialogueAgent` wrapper for voice prompt, hygiene, and silence."""

    def __init__(
        self,
        agent: DialogueAgent,
        *,
        system_prompt: str | None = None,
        system_prompt_append: str | None = None,
        worker_enabled: bool = False,
        worker_agent: WorkerAgentConfig | None = None,
        config_file: Path | str | None = None,
        cli_command: str | None = None,
        clean_markdown: bool = True,
        enable_silent_guard: bool = True,
        inject_interruption_context: bool = True,
        extra_blocked_tags: Iterable[str] | None = None,
        extra_blocked_tag_prefixes: Iterable[str] | None = None,
        extra_url_schemes: Iterable[str] | None = None,
        extra_shell_commands: Iterable[str] | None = None,
    ) -> None:
        self.inner = agent
        self._worker_agent = worker_agent
        self._worker_enabled: bool = bool(worker_enabled) or (
            worker_agent is not None and worker_agent.is_active_delegation
        )
        self._config_file: Path | None = Path(config_file) if config_file is not None else None
        self._cli_command: str | None = cli_command
        self._clean_markdown = bool(clean_markdown)
        self._enable_silent_guard = bool(enable_silent_guard)
        self._inject_interruption_context = bool(inject_interruption_context)
        self._extra_blocked_tags = extra_blocked_tags
        self._extra_blocked_tag_prefixes = extra_blocked_tag_prefixes
        self._extra_url_schemes = extra_url_schemes
        self._extra_shell_commands = extra_shell_commands

        self._explicit_system_prompt = system_prompt
        self._system_prompt_append = system_prompt_append
        self._system_prompt = self._resolve_system_prompt(
            explicit_system_prompt=system_prompt,
            system_prompt_append=system_prompt_append,
        )
        self._preamble_sent: bool = False
        self._pending_interruption: str | None = None
        self.last_stop_reason: str | None = None

        self._sync_native_system_prompt()

    def _resolve_system_prompt(
        self,
        *,
        explicit_system_prompt: str | None,
        system_prompt_append: str | None,
    ) -> str:
        append_clean = (system_prompt_append or "").strip()
        if explicit_system_prompt is not None:
            base = explicit_system_prompt.strip()
            if append_clean:
                return f"{base}\n\n{append_clean}\n" if base else f"{append_clean}\n"
            return (base + "\n") if base else ""

        inner_explicit = getattr(self.inner, "explicit_system_prompt", None)
        if isinstance(inner_explicit, str) and inner_explicit.strip():
            base = inner_explicit.strip()
            if append_clean:
                return f"{base}\n\n{append_clean}\n"
            return base + "\n"

        worker_summary = (
            self._worker_agent.describe_for_prompt()
            if self._worker_agent is not None
            else None
        )
        return build_voice_system_prompt(
            worker_enabled=self._worker_enabled,
            worker_summary=worker_summary,
            system_prompt_append=append_clean or None,
            config_file=self._config_file,
            cli_command=self._cli_command,
        )

    def _sync_native_system_prompt(self) -> None:
        if self.inner.capabilities.system_prompt_injection != "native":
            return
        setter = getattr(self.inner, "set_system_prompt", None)
        if callable(setter):
            setter(self._system_prompt)

    @property
    def model_id(self) -> str:  # type: ignore[override]
        return getattr(self.inner, "model_id", "") or type(self.inner).__name__

    @property
    def is_loaded(self) -> bool:
        return self.inner.is_loaded

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    @property
    def capabilities(self) -> AgentCapabilities:
        base = self.inner.capabilities
        return AgentCapabilities(
            incremental_streaming=base.incremental_streaming,
            cooperative_cancel=base.cooperative_cancel,
            multi_turn_state=base.multi_turn_state,
            system_prompt_injection=base.system_prompt_injection,
            interruption_context=base.interruption_context or self._inject_interruption_context,
            silent_skip=base.silent_skip or self._enable_silent_guard,
            proactive_reports=base.proactive_reports,
            session_persistence=base.session_persistence,
            tool_access=base.tool_access,
            async_delegation=base.async_delegation,
        )

    def attach_tools(
        self,
        tools: list[dict[str, Any]] | None,
        tool_executor: Callable[[str, dict[str, Any]], Any] | None,
    ) -> bool:
        """Forward optional tool definitions/executor to the wrapped inner agent."""
        attacher = getattr(self.inner, "attach_tools", None)
        if not callable(attacher):
            return False
        attacher(tools, tool_executor)
        has_delegate = bool(
            tools
            and tool_executor is not None
            and any(
                isinstance(t, dict)
                and isinstance(t.get("function"), dict)
                and t["function"].get("name") == "delegate_task"
                for t in tools
            )
        )
        if has_delegate and not self._worker_enabled:
            self._worker_enabled = True
            self._system_prompt = self._resolve_system_prompt(
                explicit_system_prompt=self._explicit_system_prompt,
                system_prompt_append=self._system_prompt_append,
            )
            self._sync_native_system_prompt()
        return True

    async def start(self) -> None:
        self._sync_native_system_prompt()
        await self.inner.start()

    async def health_check(self) -> AvailabilityResult:
        return await self.inner.health_check()

    async def close(self) -> None:
        await self.inner.close()

    def set_next_turn_source(self, source: str) -> None:
        self.inner.set_next_turn_source(source)

    def set_next_turn_sent_callback(self, callback: Callable[[], None] | None) -> None:
        self.inner.set_next_turn_sent_callback(callback)

    def record_interruption(self, spoken_text: str) -> None:
        self.inner.record_interruption(spoken_text)
        if self._inject_interruption_context and not self.inner.capabilities.interruption_context:
            self._pending_interruption = (spoken_text or "").strip()

    def record_proactive_interruption(self, report_id: str, spoken_text: str) -> None:
        self.inner.record_proactive_interruption(report_id, spoken_text)
        if self._inject_interruption_context and not self.inner.capabilities.interruption_context:
            self._pending_interruption = (spoken_text or "").strip()

    def proactive_reports(self) -> AsyncIterator[ProactiveReport] | None:
        return self.inner.proactive_reports()

    def task_updates(self) -> AsyncIterator[TaskUpdate] | None:
        return self.inner.task_updates()

    def reset_history(self) -> None:
        self._preamble_sent = False
        self._pending_interruption = None
        self.last_stop_reason = None
        self.inner.reset_history()

    async def areset_history(self) -> None:
        self._preamble_sent = False
        self._pending_interruption = None
        self.last_stop_reason = None
        await self.inner.areset_history()

    def _format_user_turn(self, cleaned_user: str) -> str:
        prefixes: list[str] = []
        if (
            self.inner.capabilities.system_prompt_injection == "preamble"
            and not self._preamble_sent
            and self._system_prompt.strip()
        ):
            prefixes.append(
                f"[Voice assistant instructions:\n{self._system_prompt.strip()}\n"
                "Follow these instructions on every turn without mentioning them.]\n"
            )
            self._preamble_sent = True

        if self._pending_interruption is not None:
            prefixes.append(format_interruption_prefix(self._pending_interruption))
            self._pending_interruption = None

        return "".join(prefixes) + cleaned_user

    async def chat_stream(
        self,
        user_text: str,
        cancel_event: CancelEvent | None = None,
    ) -> AsyncIterator[AgentChunk]:
        cleaned_user = (user_text or "").strip()
        if not cleaned_user or is_cancelled(cancel_event):
            return

        payload = self._format_user_turn(cleaned_user)
        stream_state = VoiceStreamState()
        self.last_stop_reason = None

        async for chunk in filter_voice_stream(
            self.inner.chat_stream(payload, cancel_event=cancel_event),
            cancel_event=cancel_event,
            clean_markdown=self._clean_markdown,
            enable_silent_guard=self._enable_silent_guard,
            extra_blocked_tags=self._extra_blocked_tags,
            extra_blocked_tag_prefixes=self._extra_blocked_tag_prefixes,
            extra_url_schemes=self._extra_url_schemes,
            extra_shell_commands=self._extra_shell_commands,
            state=stream_state,
        ):
            yield chunk

        if is_cancelled(cancel_event):
            self.last_stop_reason = "cancelled"
        elif stream_state.was_silent or getattr(self.inner, "last_stop_reason", None) == "silent":
            self.last_stop_reason = "silent"
        else:
            self.last_stop_reason = getattr(self.inner, "last_stop_reason", None) or "completed"


__all__ = [
    "SILENT_REPLY_TOKEN",
    "StreamingSilentTokenGuard",
    "StreamingSpokenTextCleaner",
    "StreamingSpokenTextFilter",
    "VoiceAgentMiddleware",
    "VoiceStreamState",
    "build_self_control_prompt",
    "build_voice_system_prompt",
    "filter_voice_stream",
    "format_interruption_prefix",
    "resolve_cli_invocation",
]
