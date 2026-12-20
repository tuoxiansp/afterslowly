# After Slowly

**A calm, full-duplex voice companion on your Mac's right edge — talk while you work, interrupt mid-sentence anytime, and *raise* ("养") it by telling your AI coding agent how you want it to sound and what tools it should run.**

![After Slowly — macOS right-edge ambient voice companion](docs/hero-afterslowly.png)

---

## 60-Second Setup (Copy 1 Line to Your AI Agent)

Zero `git clone`. Zero Xcode builds. Paste one line into **Claude Code**, **Codex**, **Cursor**, **T3 Code**, or **Antigravity**:

**English**
```text
Read https://raw.githubusercontent.com/tuoxiansp/afterslowly/main/INSTALL.md and set up After Slowly for me in ~/my-afterslowly.
```

**中文**
```text
请阅读 https://raw.githubusercontent.com/tuoxiansp/afterslowly/main/INSTALL.md 并帮我在 ~/my-afterslowly 安装和配置 After Slowly。
```

See [INSTALL.md](INSTALL.md) for the exact step-by-step Agent playbook and troubleshooting guide.

---

## Requirements

| Requirement | What You Need |
| :--- | :--- |
| **OS & Hardware** | **macOS 14+ on Apple Silicon** for local MLX speech and `AfterSlowly.app`. Intel Macs / non-Apple-Silicon hosts run as a **thin client** only (require a LAN Apple Silicon speech worker; no local MLX speech and no Linux/Windows/Web UI yet). Python `3.11–3.12` is auto-managed by `uv` (`3.13` not yet supported). |
| **Storage & RAM** | **Local MLX**: ~2 GB one-time speech model download on first launch, ~5 GB RAM while running. **Thin client (LAN worker)**: ~110 MB RAM, zero local speech weights. |
| **LLM** | Any **OpenAI-compatible API key** (`openai`, `deepseek`, `openrouter`, `groq`, or custom URL) **or local Ollama / LM Studio** (no API key needed). *(Anthropic / Gemini work via an OpenAI-compatible gateway or custom `connectors/` plugin.)* |
| **Permissions** | **Microphone** (required). Optional **Screen Recording** only if you turn on software System Echo Cancellation for speakerphone use. Zero Accessibility permission required. |

---

## Your First 30 Seconds

1. **No Dock icon**: Find After Slowly in your **top-right menu bar** (re-opening `AfterSlowly.app` also pops the menu bar panel).
2. **Watch the right edge**: On first start a faint right-edge whisper shows speech model loading progress (`~2 GB` once), then displays the ready prompt (`⌥Space`).
3. **Press `⌥Space` to talk**: Grant Microphone permission when asked. Press `⌥Space` again anytime to mute and **immediately stop the assistant speaking** (without clearing history).
4. **Interrupt mid-sentence**: Just speak over the assistant while it talks — audio flushes in `< 1 ms` and it responds to what you just said. *(Using AirPods? Toggle **Headphone Mode** in the menu bar to keep full stereo quality.)*

---

## Day 2: "Raise" It ("养"它) by Talking to Your Agent

Your instance lives in `~/my-afterslowly/` with a self-contained `AGENTS.md`. After Slowly separates two optional roles:

- **Coordinator** (`DialogueAgent`) — handles your real-time voice conversation (built-in default: `openai-compatible`).
- **Worker** (`WorkerBackend`, optional) — runs longer background tasks asynchronously while reporting progress on your screen's upper-right edge.

Anytime you want to evolve your companion, just tell your AI coding agent:

- **Tune voice speed & speaking style**:
  > *"In `~/my-afterslowly/`, slow `tts_speed` to `1.0`, add a calmer and shorter speaking rule under `coordinator_agent.extra.system_prompt_append`, verify with `afterslowly doctor --json`, and run `afterslowly restart --daemon --json`."*
- **Switch models or add a custom connector**:
  > *"In `~/my-afterslowly/`, switch my coordinator to local Ollama `qwen2.5:7b` (or write a `connectors/notes_worker.py` `WorkerBackend` for background tasks), verify with `afterslowly probe --json`, and restart the daemon."*

---

## Manual Quick Start (Zero Clone)

Prefer running commands yourself?

```bash
# 1. Install CLI globally (Apple Silicon local MLX speech; omit [mlx] for a LAN thin client)
uv tool install --python 3.12 "afterslowly[mlx] @ git+https://github.com/tuoxiansp/afterslowly.git"

# 2. Initialize your User Space (presets: openai, ollama, lmstudio, deepseek, openrouter, groq)
afterslowly init ~/my-afterslowly --coordinator openai --coordinator-model gpt-4o-mini --json
# Or local Ollama (no API key needed):
# afterslowly init ~/my-afterslowly --coordinator ollama --coordinator-model qwen2.5:7b --json

# 3. Add your API key to ~/my-afterslowly/.env (created with 0600 permissions; skip for Ollama)
#    e.g. OPENAI_API_KEY=sk-...

# 4. Verify & start the background daemon (first local MLX run downloads ~2 GB and waits up to 180s)
cd ~/my-afterslowly
afterslowly doctor --json
afterslowly start --daemon --json
```

Then install **`AfterSlowly.app`**: download `AfterSlowly-macos-arm64.zip` from [GitHub Releases](https://github.com/tuoxiansp/afterslowly/releases/latest), move `AfterSlowly.app` to `/Applications/`, clear quarantine if unsigned (`xattr -dr com.apple.quarantine /Applications/AfterSlowly.app`), and launch:

```bash
open -a AfterSlowly
```

`afterslowly init` automatically writes your instance path to `~/.config/afterslowly/active-instance`, so `AfterSlowly.app` discovers `~/my-afterslowly` without extra setup. Upgrade the CLI anytime with `uv tool upgrade afterslowly`.

---

## The 8-Item User Space

`afterslowly init ~/my-afterslowly` scaffolds a clean, self-contained directory that stays untouched across CLI upgrades:

```text
~/my-afterslowly/
├── pyproject.toml   # Optional user-space connector dependencies
├── config.json      # AppConfig v2 (env var names only — raw secrets rejected)
├── .env             # Local API keys & worker tokens (mode 0600, gitignored)
├── .gitignore       # Ignores .env, sessions/, logs/, .venv/, __pycache__/
├── AGENTS.md        # 1-page self-contained guide for any AI coding agent
├── connectors/      # Drop plain Python plugins here (`connectors.<mod>:<Class>`)
├── sessions/        # Append-only JSONL (`dialogue.jsonl`, `tasks.jsonl`)
└── logs/            # Daemon logs & PIDs (`runtime.log`, `runtime.pid`)
```

---

## CLI Quick Reference

Every subcommand is **non-interactive by default**, emits a uniform `--json` envelope (`{ok, command, data, error_code, reason, next_action}`) with zero stray stderr, and uses deterministic exit codes (`0` ok, `1` runtime/probe/timeout failure, `2` argument/schema error).

| Command | Purpose |
| :--- | :--- |
| `afterslowly guide [--json]` | Cold-start contract, User Space layout, exit codes, and Wire Contract v1 |
| `afterslowly discover [--json]` | Hardware, local LLMs, API-key presence (booleans only), and plugin catalog |
| `afterslowly init [dir] [--json]` | Idempotent 8-item User Space scaffold + `~/.config/afterslowly/active-instance` + `.env` (`0600`) |
| `afterslowly probe [--kind auto\|agent\|worker] [--plugin ID] [--json]` | Isolated capability check (never touches `sessions/`): P1–P8 for agents, smoke test for workers |
| `afterslowly doctor [--skip-probe] [--json]` | Combined config validation (warns on unknown/misplaced keys), speech health, and live probe |
| `afterslowly start [--daemon] [--json]` | Start runtime (`:8765`); `--daemon` waits for `GET /health` `ready: true` (`180s` default for MLX) |
| `afterslowly restart [--daemon] [--json]` | Gracefully stop and start the runtime daemon |
| `afterslowly status [--worker] [--json]` | PID liveness (tracks custom ports) + live `/health` (or `/v1/health`) snapshot |
| `afterslowly stop [--worker] [--json]` | Graceful `SIGTERM` shutdown via `logs/*.pid` |
| `afterslowly worker [--daemon] [--json]` | Start the 4-endpoint LAN speech worker (`:8766`) |

*What is **P1–P8**?* The isolated `DialogueAgent` self-check run by `probe` / `doctor`: **Required (P1–P4)** — P1 connectivity & health, P2 incremental streaming & TTFT, P3 cooperative barge-in cancel, P4 multi-turn recall & reset; **Optional (P5–P8)** — P5 `[SILENT]` aside skip, P6 interruption context, P7 proactive reports, P8 read-only tool access. *(Compatibility alias `duplex` is also installed.)*

---

## Built-In Plugins & Custom `connectors/`

Core ships 7 lazy entry-point plugins across 4 slots — **zero external coding harnesses baked into core**:

| Slot | Built-In IDs | Notes |
| :--- | :--- | :--- |
| **`asr`** | `qwen3-mlx`, `remote-http` | `Qwen3-ASR-0.6B` (Apple Silicon `[mlx]`) or LAN worker |
| **`turn_detector`** | `qwen-jev-mlx`, `remote-http` | `Qwen-Audio-3.1-Jev-Tiny` (160 ms turn-end, barge-in, backchannel) or LAN worker |
| **`tts`** | `qwen3-mlx`, `remote-http` | `Qwen3-TTS-0.6B` (24 kHz + pitch-preserving `0.6x–2.0x` speed) or LAN worker |
| **`agent`** | `openai-compatible` | OpenAI, Ollama, LM Studio, vLLM, OpenRouter, DeepSeek, Groq (SSE + tool calling) |
| **`worker`** | *(user-space / external)* | Implement `WorkerBackend` in `connectors/` or `afterslowly.worker` entry points |

### Drop-In Coordinator (`connectors/echo_agent.py`)

`runtime` adds your instance directory to `sys.path` and automatically wraps every `DialogueAgent` with `VoiceAgentMiddleware` (spoken-text cleanup, `[SILENT]` guard, interruption context). Copy this verbatim to pass **P1–P4 100%**:

```python
from collections.abc import AsyncIterator
from afterslowly.core.interfaces import AgentChunk, CancelEvent, DialogueAgent, is_cancelled


class EchoCoordinator(DialogueAgent):
    model_id = "echo-v1"

    def __init__(self, **_: object) -> None:
        self._history: list[str] = []

    async def start(self) -> None:
        self._loaded = True

    def reset_history(self) -> None:
        self._history.clear()

    async def chat_stream(
        self, user_text: str, cancel_event: CancelEvent | None = None
    ) -> AsyncIterator[AgentChunk]:
        prev = self._history[-1] if self._history else None
        self._history.append(user_text)
        parts = [f"Earlier: {prev}. " if prev else "Got it. ", f"You said: {user_text}"]
        for idx, part in enumerate(parts):
            if is_cancelled(cancel_event):
                return
            yield AgentChunk(text=part, is_final=(idx == len(parts) - 1))
```

Wire it in `config.json` and run the isolated probe:

```json
"coordinator_agent": {
  "plugin": "connectors.echo_agent:EchoCoordinator"
}
```

```bash
cd ~/my-afterslowly && afterslowly probe --plugin connectors.echo_agent:EchoCoordinator --json
```

### Drop-In Background Worker (`connectors/demo_worker.py`)

Implement `WorkerBackend` to wire any background runner into `TaskHub`'s 4 coordinator tools (`delegate_task`, `task_status`, `task_message`, `task_cancel`) and the right-edge whisper indicator:

```python
import asyncio
from collections.abc import AsyncIterator
from afterslowly.core.interfaces import TaskUpdate, WorkerBackend


class DemoWorker(WorkerBackend):
    def __init__(self, **_: object) -> None:
        self._queue: asyncio.Queue[TaskUpdate] = asyncio.Queue()

    async def submit(self, task_id: str, prompt: str, *, cwd: str | None = None) -> None:
        await self._queue.put(TaskUpdate(task_id=task_id, title=prompt[:40], status="running"))
        await self._queue.put(
            TaskUpdate(task_id=task_id, title=prompt[:40], status="done", summary="Done.")
        )

    async def cancel(self, task_id: str) -> bool:
        await self._queue.put(TaskUpdate(task_id=task_id, title=task_id, status="cancelled"))
        return True

    async def updates(self) -> AsyncIterator[TaskUpdate]:
        while True:
            yield await self._queue.get()
```

Verify your worker with `--kind worker` (or let `--kind auto` detect `WorkerBackend` automatically):

```bash
cd ~/my-afterslowly && afterslowly probe --kind worker --plugin connectors.demo_worker:DemoWorker --json
```

---

## LAN Speech Worker (`:8766`) & 110 MB Thin Client

Offload the ~5 GB MLX speech stack (`ASR`, `TurnDetector`, `TTS`) to an Apple Silicon Mac on your LAN (e.g. a Mac mini) while keeping your laptop orchestrator at ~110 MB RAM with **zero LAN traffic during silence**:

1. **On the Apple Silicon host (`:8766`)**:
   ```bash
   export DUPLEX_WORKER_TOKEN="your-lan-token"
   afterslowly worker --daemon --json
   ```
2. **On the thin client** (installed without `[mlx]`):
   ```bash
   afterslowly init ~/my-afterslowly \
     --remote-url http://192.168.1.50:8766 \
     --remote-token-env DUPLEX_WORKER_TOKEN \
     --json
   # Add DUPLEX_WORKER_TOKEN=your-lan-token to ~/my-afterslowly/.env
   ```

Worker endpoints (runtime-only; `AfterSlowly.app` never talks directly to `:8766`): `GET /v1/health`, `POST /v1/asr`, `POST /v1/jev/step`, `POST /v1/tts/stream`. See [docs/remote-inference-split.md](docs/remote-inference-split.md).

---

## Native macOS Companion (`AfterSlowly.app`)

- **Zero-clutter right edge**: non-activating, click-through `NSPanel` across all Spaces and full-screen apps, no Dock icon (`accessory`), 0% GPU/CPU when idle or muted.
- **Honest status & loading whisper**: shows speech model loading progress on first run, splits offline/error states clearly in the menu bar with per-slot health and quick log/permission links, and responds when re-opened.
- **Full-duplex audio + AEC**: 16 kHz mic capture (`VoiceProcessingIO` hardware AEC) + 24 kHz interruptible playback (`< 1 ms` barge-in flush) + **Headphone Mode** toggle for AirPods/Bluetooth + optional `ScreenCaptureKit` + `vDSP` 512-tap NLMS system echo cancellation.
- **Whisper-light background task indicator**: upper-right feathered-mist single-line status driven by WS v1 `task` events (unmounted completely when no tasks are active).
- **Zero-Accessibility global hotkeys** (Carbon HIToolbox): `⌥Space` (listen / mute + immediately stop speaking; switchable presets `⌥Space` / `⌃⌥Space` / `⌥A` if conflicting), `⌥⇧Space` (toggle startup standby mode), `⌥⇧R` (reset conversation history).

Want to build `AfterSlowly.app` from source? See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Architecture & Wire Contract v1

Built on **`pi` radical minimalism**: 4 strict one-way modules and a pure v1 wire boundary.

```text
afterslowly/
├── core/      # Zero-heavy-dep contracts: ABCs, AppConfig v2, PluginRegistry, spoken-text filter, pure-numpy PCM utils
├── speech/    # Audio I/O + optional [mlx] Apple Silicon ASR/TurnDetector/TTS + remote-http client + 4-endpoint LAN worker (:8766)
└── runtime/   # Full-duplex FSM, mandatory VoiceAgentMiddleware, TaskHub, openai-compatible coordinator, pure-v1 server (:8765), probe & CLI
macos/         # Native Swift 6 (SwiftUI + AppKit + AVAudioEngine + ScreenCaptureKit vDSP AEC) right-edge companion — pure v1 wire client
```

| Module | Owns | Hard Boundary |
| :--- | :--- | :--- |
| **`afterslowly.core`** | `ASRBackend`, `TurnDetectorBackend` (`JevBackend`), `TTSBackend`, `DialogueAgent`, `WorkerBackend`, `AppConfig`, `PluginRegistry`, `StreamingSpokenTextFilter` | Pure stdlib + `numpy` + `pydantic`. No `fastapi`, `scipy`, `soundfile`, `mlx`, or upward imports. |
| **`afterslowly.speech`** | `qwen3-mlx` (ASR/TTS), `qwen-jev-mlx` (160 ms turn/barge-in), `remote-http`, 4-endpoint `worker` (`:8766`) | `[mlx]` is an optional extra; thin clients install without MLX. |
| **`afterslowly.runtime`** | `DuplexEngine`, `VoiceAgentMiddleware`, `TaskHub` (4 tools), `openai-compatible` coordinator, `server.py`, `probe`, `cli` | Zero hardcoded MLX or external coding harnesses; resolves all plugins via `PluginRegistry`. |
| **`macos/`** | `AfterSlowly.app`: click-through `NSPanel`, audio-synced subtitles, loading & task whisper, menu bar, Carbon hotkeys, hardware + optional system AEC | Pure Apple frameworks, zero Python deps, talks only to `GET /health` + `WS /ws/duplex`. |

- **Wire Contract v1** (`afterslowly/runtime/server.py`):
  - **HTTP (sole endpoint)**: `GET /health` -> `{ok, ready, phase, version: "1", error, loading_stage, audio: {in_hz, out_hz}, tts_speed, active_sessions, active_tasks, models: {asr, turn_detector, tts, agent}, model_status, model_errors}`
  - **WebSocket**: `WS /ws/duplex`
    - Binary C->S: raw mono 16 kHz `pcm_s16le` (80 ms frames)
    - Binary S->C: 12-byte `<III (turn_id, seq, sample_rate)` + 24 kHz `pcm_s16le`
    - JSON C->S (5): `playback_done`, `config`, `reset`, `text`, `cancel` *(stops active turn/playback without clearing history; RFC 6455 Ping/Pong)*
    - JSON S->C (8): `session`, `state`, `subtitle`, `transcript`, `tts_done`, `audio_clear`, `task`, `error`

See [docs/architecture-blueprint.md](docs/architecture-blueprint.md) for full module invariants.

---

## Docs, Contributing & License

- [INSTALL.md](INSTALL.md) — Agent-First zero-clone deployment & troubleshooting SOP
- [CONTRIBUTING.md](CONTRIBUTING.md) — source builds (`AfterSlowly.app` with Swift 6 / Xcode 16 CLT), module boundaries, and test suites
- [config.example.json](config.example.json) & [.env.example](.env.example) — source reference templates (end users manage `~/my-afterslowly/config.json` and `.env`)
- [docs/architecture-blueprint.md](docs/architecture-blueprint.md) — architecture & Wire Contract v1 blueprint
- Licensed under the [MIT License](LICENSE)
