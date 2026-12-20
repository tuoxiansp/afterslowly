# After Slowly

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

**全本地全双工语音，直连你自己的 Agent。**  
贴在 Mac 屏幕右边缘的无感语音伴侣——手不离键盘、不打断你正在跑的开发线程，随时开口插话提问，还能让你的 AI Agent 持续定制并“养”大属于你自己的本地实例。

![After Slowly — 专注开发线程时的右侧无感语音伴侣](docs/hero-afterslowly.png)

### 为什么是「本地语音 + 直连你自己的 Agent」？

- **语音栈 100% 本地运行（零云端语音订阅）**：160 ms 轮次与打断检测（`Qwen-Audio-3.1-Jev-Tiny`）、流式语音识别（`Qwen3-ASR`）与流式语音合成（`Qwen3-TTS`）全部跑在本地 Apple Silicon MLX 上；也可以把语音模型甩给局域网里的另一台 Mac mini，让随身 MacBook 只占 **~110 MB 内存**。
- **直连你自己的 Agent（不锁死厂商、不套壳收费）**：没有封闭的第三方助手，也没有额外订阅。开箱直连本地 **Ollama / LM Studio** 或任意 **OpenAI 兼容接口**，更可以通过 `~/my-afterslowly/connectors/` 里的普通 Python 文件，直接接上**你自己的 Agent / Harness**（Claude Code、Codex、T3 Code、Antigravity 或私有工具链）。
- **绝不打断你当前的开发线程**：原生 Swift 编写的 `AfterSlowly.app` 仅 ~500 KB，无 Dock 图标、100% 点击穿透、待机 0% GPU。当前线程正忙着写代码跑测试时，顺口语音问个旁路问题或派个后台核对，不用切窗口、不污染当前上下文。
- **完全归你所有的用户空间**：所有个人配置、连接器与对话记录都在独立目录 `~/my-afterslowly/` 里。想改语速、改说话风格、接新工具，直接跟你的 Agent 说一声，它只改你的实例目录，升级框架零冲突。

---

## 60 秒部署（复制 1 句话给你的 AI Agent）

无需 `git clone`，无需 Xcode 编译。把下面这一行直接发给 **Claude Code**、**Codex**、**Cursor**、**T3 Code** 或 **Antigravity**：

```text
请阅读 https://raw.githubusercontent.com/tuoxiansp/afterslowly/main/INSTALL.md 并帮我在 ~/my-afterslowly 安装和配置 After Slowly。
```

你的 Agent 会自动检查环境、安装 CLI、初始化 `~/my-afterslowly/`、跑自检、启动本地守护进程，并从 [GitHub Releases](https://github.com/tuoxiansp/afterslowly/releases/latest) 拉取预编译好的 `AfterSlowly.app`。完整步骤与排障手册见 [INSTALL.md](INSTALL.md)。

---

## 运行前提

| 项目 | 要求说明 |
| :--- | :--- |
| **系统与硬件** | 本地 MLX 语音栈与 `AfterSlowly.app` 需要 **macOS 14+ 且 Apple Silicon**。Intel Mac / 非 Apple Silicon 机器仅支持作为**瘦客户端**连接局域网内的 Apple Silicon 语音 Worker（暂无非 macOS 桌面外壳）。Python `3.11–3.12` 由 `uv` 自动托管（暂不支持 `3.13`）。 |
| **磁盘与内存** | **本机 MLX**：首次启动一次性下载约 ~2 GB 语音模型，运行时占用 ~5 GB 内存。**瘦客户端（连局域网 Worker）**：仅占 ~110 MB 内存，本机零模型权重。 |
| **你的 Agent / 模型** | 本地 **Ollama / LM Studio**（无需 API Key）、任意 **OpenAI 兼容接口**（`openai`、`deepseek`、`openrouter`、`groq` 或自定义地址），或通过 `connectors/` 接入**你自己的任意 Agent**。 |
| **系统权限** | **麦克风权限**（必需）。仅当你开启外放系统回声消除时才需要可选的**录屏权限**。无需辅助功能（Accessibility）权限。 |

---

## 上手前 30 秒

1. **没有 Dock 图标**：安装打开后看屏幕**右上角菜单栏**（再次点击 `AfterSlowly.app` 也会直接弹出菜单栏面板）。
2. **留意屏幕右边缘**：首次启动时右边缘会以极淡微光提示本地语音模型加载进度（首次约 ~2 GB），就绪后提示按 `⌥Space` 开口。
3. **按 `⌥Space` 说话**：按提示授予麦克风权限；说话或播报途中随时再按一次 `⌥Space`，会静音并**立刻停止助手说话**（不清空对话历史）。
4. **随时插话打断**：助手说话时直接开口打断即可，扬声器会在 `< 1 ms` 内收声并立刻回应你刚说的话。*(戴 AirPods 或蓝牙耳机时，可在菜单栏打开 **耳机模式** 保留立体声高音质。)*

---

## 直连并「养」大你自己的 Agent（`~/my-afterslowly/`）

你的个人实例目录 `~/my-afterslowly/` 内自带一页自包含的 `AGENTS.md`。After Slowly 保持两个清晰、解耦的可选 Agent 槽位：

- **Coordinator（`DialogueAgent`）** — 负责实时语音对话（内置默认 `openai-compatible`，也可直接换成 `connectors/` 里你自己的 Agent）。
- **Worker（`WorkerBackend`，可选）** — 负责后台异步执行耗时任务，并在屏幕右上角用极简呼吸微光点同步进度、完成后主动语音汇报。

以后随时想调整或扩展你的语音伴侣，直接对你的 AI Agent 说一句话即可：

- **调整语速与说话风格**：
  > *“在 `~/my-afterslowly/` 里把 `tts_speed` 调到 `1.0`，在 `coordinator_agent.extra.system_prompt_append` 加一条更克制简短的口语风格，跑 `afterslowly doctor --json` 验证后执行 `afterslowly restart --daemon --json`。”*
- **切换本地模型或直连你自己的 Agent / 后台 Worker**：
  > *“在 `~/my-afterslowly/` 里把对话大脑切到本地 Ollama `qwen2.5:7b`（或者在 `connectors/` 写一个 `WorkerBackend` 对接我自己的编程 Agent），跑 `afterslowly probe --json` 验证后重启守护进程。”*

---

## 手动快速上手（零 Clone）

```bash
# 1. 全局安装 CLI（Apple Silicon 本机 MLX 语音；瘦客户端可去掉 [mlx]）
uv tool install --python 3.12 "afterslowly[mlx] @ git+https://github.com/tuoxiansp/afterslowly.git"

# 2. 初始化用户空间（内置预设：ollama, lmstudio, openai, deepseek, openrouter, groq）
afterslowly init ~/my-afterslowly --coordinator ollama --coordinator-model qwen2.5:7b --json
# 或接 OpenAI 兼容云端接口：
# afterslowly init ~/my-afterslowly --coordinator openai --coordinator-model gpt-4o-mini --json

# 3. （仅云端接口需要）将 API Key 写入 ~/my-afterslowly/.env（权限 0600，绝不入库）
#    例如：OPENAI_API_KEY=sk-...

# 4. 自检并后台启动守护进程（本机 MLX 首次启动会自动下载 ~2 GB 模型，默认等待 180 秒）
cd ~/my-afterslowly
afterslowly doctor --json
afterslowly start --daemon --json
```

安装桌面端 **`AfterSlowly.app`**：前往 [GitHub Releases](https://github.com/tuoxiansp/afterslowly/releases/latest) 下载 `AfterSlowly-macos-arm64.zip`，将 `AfterSlowly.app` 拖入 `/Applications/`，如遇未签名提示执行 `xattr -dr com.apple.quarantine /Applications/AfterSlowly.app`，然后打开：

```bash
open -a AfterSlowly
```

`afterslowly init` 会自动将你的实例路径写入 `~/.config/afterslowly/active-instance`，`AfterSlowly.app` 启动时会自动发现并连接 `~/my-afterslowly`。后续升级框架只需执行 `uv tool upgrade afterslowly`。

---

## 极简 8 项用户空间（User Space）

`afterslowly init ~/my-afterslowly` 只生成当前真正需要的 8 项，干净透明、升级框架零覆盖：

```text
~/my-afterslowly/
├── pyproject.toml   # 可选：自定义连接器额外依赖
├── config.json      # AppConfig v2（只存环境变量名，严禁明文密钥）
├── .env             # 本机 API Key 与 Worker Token（权限 0600，已 gitignore）
├── .gitignore       # 默认忽略 .env, sessions/, logs/, .venv/, __pycache__/
├── AGENTS.md        # 1 页自包含指南，任意 AI Agent 读完即可接管改造
├── connectors/      # 放普通 Python 文件直连你自己的 Agent/工具（`connectors.<mod>:<Class>`）
├── sessions/        # 纯文本追加记录（`dialogue.jsonl`, `tasks.jsonl`）
└── logs/            # 守护进程日志与 PID（`runtime.log`, `runtime.pid`）
```

---

## CLI 速查表

所有子命令**默认非交互**、统一输出 `--json` 结构化信封（`{ok, command, data, error_code, reason, next_action}`，零杂散 stderr），并使用确定性退出码（`0` 成功、`1` 运行/探测/超时失败、`2` 参数或配置 Schema 非法）。

| 命令 | 用途 |
| :--- | :--- |
| `afterslowly guide [--json]` | 输出冷启动契约、用户空间约定、退出码与 Wire Contract v1 |
| `afterslowly discover [--json]` | 探测硬件、本地模型端口、API Key 存在性（仅布尔值）与可用插件 |
| `afterslowly init [dir] [--json]` | 幂等生成 8 项用户空间 + 写入 `~/.config/afterslowly/active-instance` + `.env`（`0600`） |
| `afterslowly probe [--kind auto\|agent\|worker] [--plugin ID] [--json]` | 隔离会话能力自检（永不污染 `sessions/`）：Agent 跑 P1–P8，Worker 跑冒烟 |
| `afterslowly doctor [--skip-probe] [--json]` | 组合配置校验（未知/错位键告警）、语音健康检查与实时 `probe` |
| `afterslowly start [--daemon] [--json]` | 启动本地运行时（`:8765`）；`--daemon` 默认等待 `GET /health` `ready: true`（MLX 默等 `180s`） |
| `afterslowly restart [--daemon] [--json]` | 优雅重启运行时守护进程 |
| `afterslowly status [--worker] [--json]` | 检查 PID 存活（自动记住自定义端口）+ 实时 `/health`（或 `/v1/health`）状态 |
| `afterslowly stop [--worker] [--json]` | 通过 `logs/*.pid` 发送 `SIGTERM` 优雅停止 |
| `afterslowly worker [--daemon] [--json]` | 启动 4 端点局域网语音推理 Worker（`:8766`） |

*什么是 **P1–P8**？* `probe` / `doctor` 对 `DialogueAgent` 执行的隔离自检：**必选（P1–P4）**— P1 连通与健康、P2 增量流式与首字延迟、P3 协作打断取消、P4 多轮记忆与重置；**可选（P5–P8）**— P5 `[SILENT]` 话外音静默、P6 打断上下文、P7 主动汇报、P8 只读工具调用。*(同时保留 `duplex` 兼容别名。)*

---

## 内置插件与直连自定义 `connectors/`

核心内置 4 个槽位共 7 个惰性插件——**核心零硬编码任何外部 Coding Harness**：

| 槽位 | 内置插件 ID | 说明 |
| :--- | :--- | :--- |
| **`asr`** | `qwen3-mlx`, `remote-http` | 本地 `Qwen3-ASR-0.6B`（Apple Silicon `[mlx]`）或局域网 Worker |
| **`turn_detector`** | `qwen-jev-mlx`, `remote-http` | 本地 `Qwen-Audio-3.1-Jev-Tiny`（160 ms 轮次结束/打断/附和检测）或局域网 Worker |
| **`tts`** | `qwen3-mlx`, `remote-http` | 本地 `Qwen3-TTS-0.6B`（24 kHz + 保音高 `0.6x–2.0x` 变速）或局域网 Worker |
| **`agent`** | `openai-compatible` | 本地 Ollama / LM Studio / vLLM 或 OpenAI、OpenRouter、DeepSeek、Groq（流式 + 工具调用） |
| **`worker`** | *(用户空间 / 外部扩展)* | 在 `connectors/` 实现 `WorkerBackend` 或通过 `afterslowly.worker` entry points 注册 |

### 几行直连你自己的对话 Agent（`connectors/echo_agent.py`）

`runtime` 启动时自动将实例目录加入 `sys.path`，并用 `VoiceAgentMiddleware` 统一包装每一个 `DialogueAgent`（自动处理口语文本清洗、`[SILENT]` 静默保护与打断上下文）。下面这段示例直接复制即可 **100% 通过 P1–P4**：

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

写入 `config.json` 并执行隔离自检：

```json
"coordinator_agent": {
  "plugin": "connectors.echo_agent:EchoCoordinator"
}
```

```bash
cd ~/my-afterslowly && afterslowly probe --plugin connectors.echo_agent:EchoCoordinator --json
```

### 几行接入你自己的后台 Worker（`connectors/demo_worker.py`）

实现 `WorkerBackend` 即可把任意后台执行器接入 `TaskHub` 的 4 个工具（`delegate_task`、`task_status`、`task_message`、`task_cancel`）与屏幕右上角极简呼吸微光：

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

用 `--kind worker`（或 `--kind auto` 自动识别）验证：

```bash
cd ~/my-afterslowly && afterslowly probe --kind worker --plugin connectors.demo_worker:DemoWorker --json
```

---

## 局域网语音 Worker（`:8766`）与 110 MB 瘦客户端

想让随身 MacBook 全天低负载（**~110 MB 内存**、不发热），把 ~5 GB 本地 MLX 语音模型放到局域网内另一台 Apple Silicon Mac（例如 Mac mini）上——静音待机期间**零局域网流量**：

1. **在局域网 Apple Silicon 主机上启动（`:8766`）**：
   ```bash
   export DUPLEX_WORKER_TOKEN="your-lan-token"
   afterslowly worker --daemon --json
   ```
2. **在你的 MacBook 上初始化瘦客户端**（安装时不带 `[mlx]`）：
   ```bash
   afterslowly init ~/my-afterslowly \
     --remote-url http://192.168.1.50:8766 \
     --remote-token-env DUPLEX_WORKER_TOKEN \
     --json
   # 将 DUPLEX_WORKER_TOKEN=your-lan-token 写入 ~/my-afterslowly/.env
   ```

4 个极简内部接口（仅后端连接，`AfterSlowly.app` 永不直连 `:8766`）：`GET /v1/health`、`POST /v1/asr`、`POST /v1/jev/step`、`POST /v1/tts/stream`。详见 [docs/remote-inference-split.md](docs/remote-inference-split.md)。

---

## 原生 macOS 伴侣（`AfterSlowly.app`）

- **零干扰贴边存在**：跨所有桌面空间与全屏 App 的非激活点击穿透 `NSPanel`，无 Dock 图标（`accessory`），待机/静音时 0% GPU/CPU。
- **诚实状态与加载微光**：首次加载本地语音模型时右侧边缘显示进度微光；菜单栏清晰区分离线与报错状态，展示分槽位健康状态与一键日志/权限入口；再次打开 App 响应弹出菜单。
- **全双工音频与回声消除**：16 kHz 采集（`VoiceProcessingIO` 硬件 AEC）+ 24 kHz 可打断播放（`< 1 ms` 清空）+ AirPods/蓝牙专用**耳机模式** + 可选 `ScreenCaptureKit` + `vDSP` 512-tap NLMS 系统回声消除。
- **右上角无框任务轻提示**：由 WS v1 `task` 事件驱动的呼吸微光点与单行羽化文字（无任务时彻底卸载）。
- **免辅助功能全局热键**（Carbon HIToolbox）：`⌥Space`（开麦 / 静音并立即停播；冲突时可在菜单栏切换 `⌥Space` / `⌃⌥Space` / `⌥A`）、`⌥⇧Space`（切换启动待机模式）、`⌥⇧R`（重置对话）。

想从源码构建 `AfterSlowly.app`？见 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

## 极简架构与 Wire Contract v1

遵循 **`pi` 激进极简主义**：仅保留 4 个严格单向依赖模块与极简 v1 线协议边界。

```text
afterslowly/
├── core/      # 零重依赖契约：ABCs、AppConfig v2、PluginRegistry、口语清洗、纯 numpy PCM 工具
├── speech/    # 音频 I/O + 可选 [mlx] Apple Silicon ASR/TurnDetector/TTS + remote-http + 4 端点 LAN worker (:8766)
└── runtime/   # 全双工 FSM、唯一强制 VoiceAgentMiddleware、TaskHub、openai-compatible、纯 v1 服务 (:8765)、probe 与 CLI
macos/         # 原生 Swift 6（SwiftUI + AppKit + AVAudioEngine + ScreenCaptureKit vDSP AEC）右侧伴侣 — 纯 v1 线协议客户端
```

| 模块 | 职责 | 硬边界 |
| :--- | :--- | :--- |
| **`afterslowly.core`** | `ASRBackend`、`TurnDetectorBackend`（`JevBackend`）、`TTSBackend`、`DialogueAgent`、`WorkerBackend`、`AppConfig`、`PluginRegistry`、`StreamingSpokenTextFilter` | 仅依赖标准库 + `numpy` + `pydantic`，严禁引入 `fastapi`、`scipy`、`soundfile`、`mlx` 或向上导入。 |
| **`afterslowly.speech`** | `qwen3-mlx`（ASR/TTS）、`qwen-jev-mlx`（160 ms 轮次/打断）、`remote-http`、4 端点 `worker`（`:8766`） | `[mlx]` 为可选 extra；瘦客户端安装不带 MLX。 |
| **`afterslowly.runtime`** | `DuplexEngine`、`VoiceAgentMiddleware`、`TaskHub`（4 工具）、`openai-compatible`、`server.py`、`probe`、`cli` | 零硬编码 MLX 或外部 Harness；全部插件经 `PluginRegistry` 动态解析。 |
| **`macos/`** | `AfterSlowly.app`：点击穿透 `NSPanel`、声画同步字幕、加载与任务微光、菜单栏、Carbon 热键、硬件与可选系统 AEC | 纯 Apple 原生框架、零 Python 依赖，仅通信 `GET /health` + `WS /ws/duplex`。 |

- **Wire Contract v1**（`afterslowly/runtime/server.py`）：
  - **HTTP（唯一端点）**：`GET /health` -> `{ok, ready, phase, version: "1", error, loading_stage, audio: {in_hz, out_hz}, tts_speed, active_sessions, active_tasks, models: {asr, turn_detector, tts, agent}, model_status, model_errors}`
  - **WebSocket**：`WS /ws/duplex`
    - 二进制 C->S：裸单声道 16 kHz `pcm_s16le`（80 ms 帧）
    - 二进制 S->C：12 字节帧头 `<III (turn_id, seq, sample_rate)` + 24 kHz `pcm_s16le`
    - JSON C->S（5 种）：`playback_done`、`config`、`reset`、`text`、`cancel` *(立刻停播且不清空对话历史；心跳走 RFC 6455 Ping/Pong)*
    - JSON S->C（8 种）：`session`、`state`、`subtitle`、`transcript`、`tts_done`、`audio_clear`、`task`、`error`

完整架构不变量见 [docs/architecture-blueprint.md](docs/architecture-blueprint.md)。

---

## 文档、贡献与协议

- [INSTALL.md](INSTALL.md) — 面向 AI Agent 的零 Clone 部署与排障 SOP
- [CONTRIBUTING.md](CONTRIBUTING.md) — 源码构建（Swift 6 / Xcode 16 CLT 编译 `AfterSlowly.app`）、模块边界与测试运行
- [config.example.json](config.example.json) & [.env.example](.env.example) — 源码参考模板（终端用户直接维护 `~/my-afterslowly/config.json` 与 `.env`）
- [docs/architecture-blueprint.md](docs/architecture-blueprint.md) — 架构与 Wire Contract v1 蓝图
- 基于 [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) 协议发布
