# Contributing to After Slowly

Concise guide to working on the `afterslowly` Python package (`afterslowly/`), native macOS companion (`macos/` -> `AfterSlowly.app`), and user-space `connectors/` plugins.

---

## Prerequisites & Development Setup

- **Python**: `>=3.11,<3.13` (`uv` manages Python 3.12 automatically via `--python 3.12`). Package name in `pyproject.toml` is `afterslowly`.
- **macOS Desktop App (`macos/` -> `AfterSlowly.app`)**: Requires **macOS 14+** and **Swift 6.0 / Xcode 16 Command Line Tools** (`swift --version` must report `>= 6.0`; Apple Silicon recommended for local MLX speech).

```bash
git clone https://github.com/tuoxiansp/afterslowly.git
cd afterslowly

# Apple Silicon (with local MLX speech backends)
uv sync --python 3.12 --extra mlx

# Thin client / non-Apple-Silicon (no MLX)
uv sync --python 3.12

# Verify environment & discovered entry points
.venv/bin/afterslowly discover
```

Create your local test instance **outside** the repository (e.g. `~/my-afterslowly`) via `.venv/bin/afterslowly init ~/my-afterslowly --json`. Never commit `.env`, API keys, or `sessions/` / `logs/`.

### Building & Running `AfterSlowly.app` from Source

```bash
# Builds release bundle macos/dist/AfterSlowly.app (checks Swift >= 6.0),
# stops any previous running app process, and launches it.
./scripts/run_desktop.sh

# Optional debug build (enables #if DEBUG menu bar preview items):
./scripts/run_desktop.sh debug
```

> **Tip (macOS TCC microphone permissions)**: Default local builds use ad-hoc signing (`-`), which can reset macOS Microphone permissions on each rebuild. Run `./scripts/create_local_signing_cert.sh` once if you rebuild `AfterSlowly.app` frequently.

---

## Architecture & Dependency Rules

Keep the strict 4-module DAG intact (`tests/test_v3_core.py` enforces import boundaries):

1. **`afterslowly/core/`** — zero heavy dependencies (stdlib, `numpy`, `pydantic`, `pydantic-settings` only).
   - NEVER import `fastapi`, `uvicorn`, `httpx`, `scipy`, `soundfile`, `mlx`, `afterslowly.speech`, or `afterslowly.runtime`.
   - Built-in plugins are discovered via `pyproject.toml` `[project.entry-points."afterslowly.<kind>"]`, never hardcoded inside `core/registry.py`.
2. **`afterslowly/speech/`** — `audio_io.py` (`scipy`/`soundfile`), `remote_http.py`, 4-endpoint `worker.py` (`:8766`), and optional `mlx/` (`[mlx]` extra).
   - NEVER import `afterslowly.runtime` or inspect private attributes on turn-detector implementations (use `snapshot_state()` / `restore_state()`).
   - Import `mlx*` lazily inside factories/methods so non-Apple-Silicon discovery never fails.
3. **`afterslowly/runtime/`** — internal 3-layer one-way split:
   - **Domain** (`duplex_engine.py`, `middleware.py`, `task_hub.py`, `connectors/openai_compat.py`): pure async Python, zero `fastapi`/`uvicorn`/`websockets` imports.
   - **Boundary** (`server.py`, `probe.py`, `plugins.py`): `server.py` owns pure Wire Contract v1 (`GET /health` + `WS /ws/duplex`); `probe.py` never imports `server.py`.
   - **Entry** (`cli.py`): thin Agent-First CLI dispatcher (`--json` envelope, non-interactive defaults, deterministic exit codes `0`/`1`/`2`).
   - Keep external coding harnesses out of core — they belong in user-space `connectors/` or separate packages.
4. **`macos/`** — pure Apple frameworks (`SwiftUI`, `AppKit`, `AVFoundation`, `Accelerate`, `Carbon`, `ScreenCaptureKit`), zero third-party Swift packages, zero Python imports. Speaks only pure Wire Contract v1 (`GET /health` + `WS /ws/duplex` with 5 C->S / 8 S->C JSON events and `<III` binary audio).

---

## Authoring Plugins & User-Space `connectors/`

All five pipeline slots are defined in `afterslowly/core/interfaces.py` and resolved by `PluginRegistry`:

| Slot (`kind`) | Base Class | Key Methods | Entry-Point Group |
| :--- | :--- | :--- | :--- |
| **`asr`** | `ASRBackend` | `load()`, `transcribe(...)`, `transcribe_chunk(..., is_final)`, `reset()` | `afterslowly.asr` |
| **`turn_detector`** | `TurnDetectorBackend` *(alias `JevBackend`)* | `load()`, `step(pcm_16k, assistant_speaking=False) -> JevDecision`, `reset()`, `snapshot_state()`, `restore_state(snap)` | `afterslowly.turn_detector` |
| **`tts`** | `TTSBackend` | `load()`, `async def synthesize_stream(text_input, cancel_event, *, voice, language, speed) -> AsyncIterator[TTSChunk]` | `afterslowly.tts` |
| **`agent`** | `DialogueAgent` | `async start()` (must set `self._loaded = True`), `async def chat_stream(user_text, cancel_event) -> AsyncIterator[AgentChunk]`, `reset_history()`, optional `capabilities`, `health_check()`, `record_interruption()`, `proactive_reports()`, `task_updates()` | `afterslowly.agent` |
| **`worker`** | `WorkerBackend` | `async submit(task_id, prompt, *, cwd=None)`, `async cancel(task_id) -> bool`, `updates() -> AsyncIterator[TaskUpdate]`, `async close()` | `afterslowly.worker` |

### Registration Channels

1. **User-space `connectors/` (recommended for personal/custom harnesses)** — place a `.py` module in `<instance>/connectors/` and reference it in `config.json`:
   ```json
   {
     "coordinator_agent": {
       "plugin": "connectors.my_agent:MyCoordinator",
       "extra": { "system_prompt_append": "Keep answers brief." }
     },
     "worker_agent": {
       "enabled": true,
       "mode": "async_delegate",
       "plugin": "connectors.my_worker:MyWorker",
       "extra": { "cwd": "/path/to/repo" }
     }
   }
   ```
2. **External Python package entry points** in your package's `pyproject.toml`:
   ```toml
   [project.entry-points."afterslowly.agent"]
   my-agent = "my_pkg.agent:MyCoordinator"

   [project.entry-points."afterslowly.worker"]
   my-worker = "my_pkg.worker:MyWorker"
   ```
   *(Legacy `duplex_voice.<kind>` entry-point groups remain supported as a fallback.)*

### Example: User-Space `DialogueAgent` (`connectors/my_agent.py`)

`afterslowly.runtime` wraps every `DialogueAgent` with `VoiceAgentMiddleware` automatically (spoken-text cleanup, `[SILENT]` guard, interruption context), so your connector only implements streaming dialogue:

```python
from __future__ import annotations

from collections.abc import AsyncIterator
from afterslowly.core.interfaces import (
    AgentCapabilities,
    AgentChunk,
    AvailabilityResult,
    CancelEvent,
    DialogueAgent,
    is_cancelled,
)


class MyCoordinator(DialogueAgent):
    def __init__(self, model: str = "demo-1", **_: object) -> None:
        self.model_id = model
        self._loaded = False
        self._history: list[dict[str, str]] = []

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            incremental_streaming=True,
            cooperative_cancel=True,
            multi_turn_state=True,
            system_prompt_injection="native",
        )

    async def start(self) -> None:
        self._loaded = True

    async def health_check(self) -> AvailabilityResult:
        return AvailabilityResult(available=self._loaded)

    async def chat_stream(
        self,
        user_text: str,
        cancel_event: CancelEvent | None = None,
    ) -> AsyncIterator[AgentChunk]:
        prev = next(
            (m["content"] for m in reversed(self._history) if m["role"] == "user"),
            None,
        )
        self._history.append({"role": "user", "content": user_text})
        parts = [f"Earlier: {prev}. " if prev else "Got it. ", f"You said: {user_text}"]
        spoken: list[str] = []
        for idx, part in enumerate(parts):
            if is_cancelled(cancel_event):
                return
            spoken.append(part)
            yield AgentChunk(text=part, is_final=(idx == len(parts) - 1))
        self._history.append({"role": "assistant", "content": "".join(spoken)})

    def reset_history(self) -> None:
        self._history.clear()
```

Verify your coordinator immediately with the isolated P1–P8 probe (P1 connectivity, P2 streaming, P3 cancel, P4 multi-turn recall/reset, plus optional P5–P8; never touches `sessions/`):

```bash
.venv/bin/afterslowly probe --plugin connectors.my_agent:MyCoordinator --json
```

### Example: User-Space `WorkerBackend` (`connectors/my_worker.py`)

Implement `WorkerBackend` to wire any coding harness into `TaskHub`'s 4 coordinator tools (`delegate_task`, `task_status`, `task_message`, `task_cancel`), WS v1 `task` events, and `ProactiveReport` voice announcements:

```python
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from afterslowly.core.interfaces import TaskUpdate, WorkerBackend


class MyWorker(WorkerBackend):
    def __init__(self, **_: object) -> None:
        self._queue: asyncio.Queue[TaskUpdate] = asyncio.Queue()

    async def submit(self, task_id: str, prompt: str, *, cwd: str | None = None) -> None:
        await self._queue.put(TaskUpdate(task_id=task_id, title=prompt[:40], status="running"))
        # Launch your async background job here and enqueue done/failed/needs_input updates.
        await self._queue.put(
            TaskUpdate(task_id=task_id, title=prompt[:40], status="done", summary="Completed.")
        )

    async def cancel(self, task_id: str) -> bool:
        await self._queue.put(TaskUpdate(task_id=task_id, title=task_id, status="cancelled"))
        return True

    async def updates(self) -> AsyncIterator[TaskUpdate]:
        while True:
            yield await self._queue.get()
```

Verify your worker with `--kind worker` (never touches `sessions/`):

```bash
.venv/bin/afterslowly probe --kind worker --plugin connectors.my_worker:MyWorker --json
```

---

## Running Tests

```bash
# Python unit & integration tests (core, speech, runtime domain, CLI & pure-v1 server)
.venv/bin/pytest -v

# Native macOS companion tests & release build (requires macOS 14+ & Swift 6.0 / Xcode 16 CLT)
swift test --package-path macos
swift build --package-path macos -c release
```

---

## Pull Request Checklist

- [ ] No hardcoded personal paths, machine-specific binaries, secrets, `.env`, or runtime `sessions/` / `logs/` files.
- [ ] Module DAG boundaries respected (`core` has zero upward or heavy imports; optional deps loaded lazily).
- [ ] Pure Wire Contract v1 preserved (`GET /health` with `error`/`loading_stage`/`model_status`/`model_errors` + `WS /ws/duplex`, 5 C->S / 8 S->C JSON events).
- [ ] `pytest -v` (`.venv/bin/pytest -v`) passes 100%.
- [ ] If touching `macos/`, `swift test --package-path macos` and `swift build --package-path macos -c release` pass with zero errors.
