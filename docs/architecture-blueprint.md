# After Slowly 架构蓝图（Voice-First Ambient ADE）

> **定位**：面向屏幕边缘的原生全双工语音 **Ambient ADE**（类 T3 Code 的异步 Agent 开发环境，但以语音为第一交互界面，静默贴边、随时打断、边聊边演进）。  
> **设计哲学**：**`pi` 激进极简主义（Subtraction Over Addition）**——“删掉什么”比“加上什么”更重要。核心库仅保留物理上不可再删的 **4 个单向依赖模块**；一切可选能力、个性化与重活 Harness 下沉至 **极简用户空间（Next.js 式实例目录）** 与可插拔扩展。  
> **核心交付**：**Agent-First CLI + Lib**（默认由 AI 编程 Agent 驱动部署、探测、守护与二次开发） + 基于 **macOS 原生 SwiftUI + AppKit（`macos/`）** 的标准桌面交互外壳（完全解耦于纯 v1 线协议之后）。  
> **当前状态**：✅ **Phases 1–4 全部落地完成**——纯 Wire Contract v1（`GET /health` + `WS /ws/duplex`），已彻底删除 `legacy_compat.py`、旧 `backend/` 与旧 `frontend/`；`afterslowly/` 共 **27 文件 / 17,884 行**（不含可选 `[mlx]` 为 **15,015 行**），`macos/Sources/` 共 **15 文件 / 6,036 行**（含右上缘微光任务指示器）。

---

## 1. 设计哲学与现状解剖

### 1.1 Pi 激进极简主义四条铁律

1. **可删即删（Irreducibility Test）**：一个模块留在核心，必须存在真实的**硬件、进程、语言或依赖隔离边界**；仅因概念分类拆出的子系统一律合并或删除。
2. **平铺明文高于重型设施**：配置用单文件 JSON，会话与任务日志用追加写入 JSON/JSONL，扩展用普通 Python 文件（`connectors.xxx:Class`）。不到性能/规模证明必须，绝不引入 SQLite、Unix Socket 控制守护进程或复杂插件框架。
3. **单向依赖 + 窄契约**：所有核心模块构成严格无环单向图（DAG），模块间只交换极少数据类型与 ABC，严禁反向导入、隐式 duck-typing 和跨层探测私有属性。
4. **Agent-First 操作面**：人类主要通过语音与屏幕边缘交互，系统的安装、配置、自检、启停和“养”它（修改配置/连接器/UI）主要由 **AI 编程 Agent**（Claude Code / Codex / T3 Code / Cursor / Antigravity）操作——因此 CLI、错误码、目录结构与自动化回归入口（`pytest` / `swift test`）都必须天生面向 Agent 闭环。

### 1.2 重构前代码库减法诊断（历史基线 -> Phase 4 最终收敛）

重构前旧 `backend/` 共 38 文件 **26,575 行**（另含旧 `macos/` 7,237 行、`frontend/` 2,477 行、`scripts/` 2,509 行）。问题不在缺少抽象，而在**适配层膨胀 + 控制面泄漏进核心**——下表记录了 Phases 1–4 逐一清退的耦合热点：

| 耦合热点 | 现状规模与位置 | 根因与危害 |
| :--- | :--- | :--- |
| **T3 Code 单体巨石** | `backend/agent/` 内 **5,100 行 / 3 文件**（`t3_agent.py` 3,295、`t3_delegation_bridge.py` 1,043、`t3_mcp_client.py` 762，占 `backend/` 约 19%）；连同 `scripts/t3_mcp_cli.py`（1,515 行）合计 **6,615 行**（占 `backend/+scripts/` 约 23%） | 混杂 CLI、50ms 轮询伪流式、667 行主动轮询、573 行自动压缩归档；`backend/agent/__init__.py`（L3-66）急切导入全部 10 个子模块，破坏懒加载。 |
| **`server.py` 上帝文件** | **1,828 行**（`backend/server.py`） | 硬编码 `t3-code` / `antigravity-helium` 构造（L178-322）；含 0 调用方的 `/api/onboarding/*`、`/api/plugins`、请求模型及 **46 键** HTTP 白名单（另含 9 键禁用路径表，共 **373 行**，L653-799、L833-880、L1018-1195）；内联 `/api/test/*`（**228 行**，L634-644、L1328-1544），两项合计 **601 行**；强挂仓内 `frontend/`。 |
| **`duplex_engine.py` 跨层泄漏** | **2,322 行**（`backend/core/duplex_engine.py`） | T3 序号与 `:thread:` 去重逻辑硬编码进语音状态机（L70-88、L683-783）；`VoiceAgentMiddleware`（`backend/agent/middleware.py:297`）从未被实例化，导致双轨文本清洗（L1708-1850）与 5 份重叠 Prompt 模板；硬编码中文重连问候语（`config.py:688`）。 |
| **委派能力锁死在单适配器** | **2,340 行**（`helium_agent.py` 1,271 行 + `delegation_bridge.py` 1,069 行） | `AntigravityHeliumAgent.__init__`（405 行）独占 `DelegationBridge`，`OpenAICompatibleAgent` 等协调器无法复用；`delegation_bridge.py` 手搓原始 `asyncio` HTTP/1.1 + chunked + MCP 解析器（L682-1022）。 |
| **MLX 硬依赖与私有探测** | `pyproject.toml:20-28`；`backend/worker/server.py:142-365` | `mlx` 系列列为硬依赖，阻断非 Apple Silicon / 瘦客户端安装；Worker 直接读写 Jev 16 个私有属性 `_JEV_STATE_ATTRS` 并硬编码 MLX 类。 |
| **非 Agent-First CLI 与冗余线协议** | `backend/cli.py:268-327,477-487`；WS 19 种事件 | `init` 在 TTY 下阻塞 `input()`；`serve` 仅前台阻塞（卡死 Agent Shell 工具）；`--json` 错误不统一；WS 以 **6.25 Hz** 在静音待机下持续广播 `jev` 遥测，存在 4 套重复握手事件。 |

**已于 Phases 1–4 提纯复用并收敛至 `afterslowly/` 的核心资产**（最终 `afterslowly/` 27 文件 **17,884 行**，不含可选 `speech/mlx/` 为 **15,015 行**；`macos/Sources/` 15 文件 **6,036 行**；旧 `backend/`、`frontend/`、`legacy_compat.py` 全部物理删除）：
1. `afterslowly/core/interfaces.py` 的核心数据类与 ABC（`ASRBackend` / `TurnDetectorBackend` / `TTSBackend` / `DialogueAgent` / `WorkerBackend` / `*Capabilities`）。
2. `afterslowly/core/registry.py` 的三通道 `PluginRegistry`（编程注册 + `pyproject.toml` `afterslowly.<kind>` entry points + `module:Class` 直连，零反向硬导入）。
3. `afterslowly/core/config.py` 的 `AppConfig` v2 Schema（原子写入 + Sibling `.env` 自动加载 + `_FORBIDDEN_SECRET_KEYS` 零明文密钥规则）。
4. `afterslowly/speech/worker.py` + `afterslowly/speech/remote_http.py` 的 **4 端点 LAN 语音 Worker 协议**（实测本地瘦客户端 ~110 MB RSS，待机零 LAN 流量）。
5. `afterslowly/runtime/probe.py`（P1–P8 隔离自检）、`OpenAICompatibleAgent`（768 行）、唯一强制 `VoiceAgentMiddleware`（425 行）、`TaskHub`（451 行）、`StreamingSpokenTextFilter`、`audio_utils.py` 与纯领域层 `DuplexEngine`。

---

## 2. 不可约简模块架构（DAG 与模块契约）

### 2.1 从早期 7 模块草图到 4 模块的减法审计

对照早期过度设计的 7 模块草图，逐项应用“可删即删”检验：

| 早期草图模块 | Pi 裁决 | 删并理由 |
| :--- | :--- | :--- |
| `contracts` | **保留 -> `core`**（含 `config`、`registry`、`spoken_text_filter`、纯 `numpy` `audio_utils`） | 零重依赖根包；供 `speech`、`runtime` 及用户空间 `connectors/*.py` 单向复用，绝不拉入 `fastapi`/`scipy`/`mlx`。 |
| `speech-runtime` | **保留 -> `speech`** | 存在真实**硬件与进程边界**（Apple Silicon MLX ~5 GB vs 局域网 `remote-http` Worker vs CPU/CUDA），独立为可选 `[mlx]` Extra，并承接 `scipy`/`soundfile` 重采样与音频 I/O。 |
| `duplex-voice-engine` | **保留 -> `runtime`** | 核心编排运行时：全双工 FSM + 单一强制 `VoiceAgentMiddleware` + 精简 `TaskHub` + 瘦 WS/HTTP + Agent-First CLI + `probe`/`discover`。 |
| `ade-control-plane` | **裁撤 -> 坍缩为 `runtime/task_hub.py`（451 行）** | 独立 ADE 控制面（SQLite 索引、事件溯源 Daemon、Worktree 编排器）属于严重过度设计。语音优先 ADE 只需内存任务表 + `sessions/tasks.jsonl` 追加日志 + 4 个工具钩子（`delegate_task` / `task_status` / `task_message` / `task_cancel`）与 `DialogueAgent.task_updates()` 钩子驱动 `ProactiveReport` 与 `task` 事件。 |
| `voice-coordinator` | **删除独立模块 -> `VoiceAgentMiddleware` + 任意 `DialogueAgent`** | 语音协调器不是独立子系统：任何 `DialogueAgent` 经唯一强制的 `VoiceAgentMiddleware` 包装并可选接入 `TaskHub` 工具，**就是**协调器。直接消灭 5 份重叠 Prompt 与双轨清洗。 |
| `worker-adapters` | **移出核心 -> `PluginRegistry` + 用户空间 `connectors/`** | 将 `t3`/`agy`/`claude`/`codex` 编入核心带来 8,500+ 行高频腐烂胶水。核心仅提供 `WorkerBackend` ABC 与零外置 CLI 依赖的 `openai-compatible` 默认协调器；所有编程 Harness 全部外置为可选扩展或用户目录 `connectors/*.py`。 |
| `ambient-shell` | **保留 -> `macos`（SwiftUI + AppKit 原生外壳）** | 存在真实**语言、OS 浮窗与实时 Audio+AEC 边界**；依托系统级 `NSPanel`、SwiftUI 原生光效排版与 `AVAudioEngine` 硬件 AEC 提供最佳视觉与交互质感，完全隔离在极简线协议之后，零 Python 依赖。 |

### 2.2 严格单向依赖图（4 Irreducible Modules）

```mermaid
flowchart TB
    subgraph PyLib["Python Lib & CLI (afterslowly)"]
        core["core (零重依赖根包)\ninterfaces · config · registry\nspoken_text_filter · audio_utils (纯 numpy)"]
        speech["speech (语音推理层, 可选 extra: mlx)\naudio_io (scipy/soundfile) · mlx/*\nremote_http · worker (:8766)"]
        runtime["runtime (语音运行时与 Agent-First CLI)\n领域层: duplex_engine · middleware · task_hub · openai_compat\n边界层: server (:8765) · probe · 入口层: cli"]
    end

    subgraph UserSpace["用户空间实例目录 (./my-afterslowly)"]
        cfg["config.json + .env"]
        conn["connectors/*.py\n(T3 / ACP / Claude / Codex / 自定义)"]
        sess["sessions/*.jsonl + logs/"]
    end

    subgraph NativeShell["标准交互外壳 (macOS Swift Package: macos/)"]
        macos_shell["macos (SwiftUI + AppKit + AVAudioEngine)\nOverlayPanel · MenuBar · GlobalHotkey · Audio+AEC · WS Protocol"]
    end

    worker["可选 LAN 语音节点 (:8766)\nspeech/worker 独立进程"]

    speech -->|"import ABCs"| core
    runtime -->|"import ABCs & Registry"| core
    conn -->|"仅依赖 ABC"| core
    runtime -.->|"PluginRegistry 动态解析\n(无硬导入 MLX / Harness)"| speech
    runtime -.->|"动态加载 connectors.xxx:Class"| conn
    runtime -->|"读写"| cfg
    runtime -->|"读写"| sess
    macos_shell <-->|"极简线协议 (GET /health + WS /ws/duplex)\n零 Python 依赖"| runtime
    speech -.->|"LAN 4 端点 HTTP (:8766)\nShell 永不直连"| worker
```

### 2.3 四模块窄契约与依赖禁令

| 模块 | 唯一职责 | 允许依赖 | 严禁依赖（硬边界） |
| :--- | :--- | :--- | :--- |
| **`core`** | 全部接口 ABC、能力声明、`AppConfig`、`PluginRegistry`、`spoken_text_filter`（纯标准库）、纯 `numpy` `audio_utils`（PCM 转换/`FrameChunker`/`ClauseChunker`） | 标准库、`numpy`、`pydantic`、`pydantic-settings` | **禁止** `fastapi`、`uvicorn`、`httpx`、`scipy`、`soundfile`、`mlx`、`speech`、`runtime`、任何具体 Agent/模型实现（含移除 `registry.py:423` 对 `builtin` 的反向硬导入） |
| **`speech`** | ASR / TurnDetector / TTS 的 MLX 本地实现、`audio_io`（重采样/WAV 解码）、`remote-http` 客户端与 4 端点独立 `worker` 进程 | `core`、`scipy`、`soundfile`、`httpx`；`[mlx]` 仅作可选 extra；`worker` 用 `fastapi`/`uvicorn` | **禁止** `runtime`、Agent 适配器、Session/Task 概念、探测 Jev 私有属性 |
| **`runtime`** | 全双工 FSM、`VoiceAgentMiddleware`、`TaskHub`、纯 v1 瘦 WS/HTTP 服务（`server.py` 497 行，零 `legacy_compat.py`）、Agent-First CLI、`probe`/`discover`、唯一内置 `openai-compatible` | `core`、`fastapi`、`uvicorn`、`websockets`、`httpx` | **禁止**硬导入 `mlx`、`speech.mlx.*`、T3/ACP/Helium 专有逻辑；所有语音与外部 Agent 均经 `PluginRegistry` 动态解析 |
| **`macos`** | macOS 原生屏幕边缘透明浮窗 UI（含右上缘微光 `task` 指示器）、菜单栏托盘、全局快捷键、实时音频采集/播放/硬件与系统 AEC、纯 v1 线协议客户端 | Apple 系统原生框架（`SwiftUI`、`AppKit`、`AVFoundation`、`Accelerate/vDSP`、`Carbon.HIToolbox`、可选 `ScreenCaptureKit`，零第三方包依赖） | **禁止**任何 Python 依赖、**禁止**直连 `:8766` Worker、**禁止**调用旧 `/api/*` 或旧 WS 事件；优先通过 `GET /health` 复用已运行 `afterslowly` 守护进程，兜底仅拉起 `afterslowly start` |

#### 无环插件注册与 `runtime/` 内部三层硬约束

- **无环内置插件注册**：删除 `core/registry.py:423` 对 `backend.plugins.builtin` 的硬导入；所有内置插件（`speech` 的 `qwen3-mlx`/`qwen-jev-mlx`/`remote-http` 与 `runtime` 的 `openai-compatible`）统一通过 `pyproject.toml` `[project.entry-points."afterslowly.<kind>"]` 声明惰性工厂（迁移期兼容扫描 `"duplex_voice.<kind>"`），由 `PluginRegistry.discover_entry_points()` 发现——`core` 永远不向上导入 `speech` 或 `runtime`。
- **`runtime/` 内部单向分层（防退化为新 `server.py` 杂物间）**：不增加顶层模块，但在 `runtime/` 内强制执行三层单向边界：
  1. **领域层**（`duplex_engine.py`、`middleware.py`、`task_hub.py`、`connectors/openai_compat.py`）：纯异步 Python，**零** `fastapi`/`uvicorn`/`websockets` 导入；`duplex_engine` 剥离 `<III` 二进制线协议封包（下放 `server.py`）与跨会话锁编排；`task_hub` 与 `openai_compat` 仅依赖 `core`。
  2. **协议与自检边界层**（`server.py`、`probe.py`）：`server.py` 独占 HTTP/WS 编解码、`<III` 封包与会话连接托管；`probe.py`（含 `discover` 与隔离 P1–P8）只调用 `core` 与插件工厂，**禁止**导入 `server.py`。
  3. **入口层**（`cli.py`）：薄命令分发，编排 `core`/`probe`/`server`/`speech.worker`，不承载业务状态机。

#### 核心契约落地（`afterslowly/core/interfaces.py`，674 行）

```python
# 1. PluginKind 覆盖全部 5 个可插拔槽位
PluginKind: TypeAlias = Literal["asr", "turn_detector", "tts", "agent", "worker"]

# 2. WorkerBackend ABC + DialogueAgent.task_updates() 双通道驱动 TaskUpdate -> WS v1 `task` 事件
#    TaskHub 对 Coordinator 暴露 4 个窄工具钩子：delegate_task / task_status / task_message / task_cancel
@dataclass(slots=True)
class TaskUpdate:
    task_id: str
    title: str
    status: Literal["running", "needs_input", "done", "failed", "cancelled"]
    summary: str | None = None

class WorkerBackend(ABC):
    @abstractmethod
    async def submit(self, task_id: str, prompt: str, *, cwd: str | None = None) -> None:
        """提交新任务；若 task_id 已处于 needs_input，则复用同一入口追加回复（对应 task_message）。"""
    @abstractmethod
    async def cancel(self, task_id: str) -> bool: ...
    @abstractmethod
    def updates(self) -> AsyncIterator[TaskUpdate]: ...
    async def close(self) -> None: ...

class DialogueAgent(ABC):
    def proactive_reports(self) -> AsyncIterator[ProactiveReport] | None: return None
    def task_updates(self) -> AsyncIterator[TaskUpdate] | None: return None

# 3. TurnDetectorBackend（保留 JevBackend 别名）显式状态快照钩子，彻底消除私有属性反射
class JevBackend(ABC):
    def snapshot_state(self) -> Any: ...
    def restore_state(self, snapshot: Any) -> None: ...

TurnDetectorBackend: TypeAlias = JevBackend
```

同时已从 `AgentCapabilities` 删除废弃的 `rolling_commit`，并将 `VoiceAgentMiddleware` 设为 `runtime` 包装所有 `DialogueAgent` 的**唯一必经通道**（透传 `proactive_reports()` 与 `task_updates()`，彻底移除 `filters_spoken_text` 双轨分支）。

---

## 3. 极简用户空间（Next.js 式实例目录）

用户不再“克隆整个开发仓库改源码”，而是通过 `afterslowly init` 创建一个干净的实例目录（类 `create-next-app`），**只包含今天真正需要的 8 项**：

```text
my-afterslowly/
├── pyproject.toml   # 声明依赖 `afterslowly`（按需加 `[mlx]` 或自定义连接器依赖）
├── config.json      # 复用 AppConfig v2 Schema（仅存 *_env 环境变量名，零明文密钥）
├── .env             # 本机 API Key / Worker Token / 端点覆盖（绝不入 Git）
├── .gitignore       # 默认忽略 .env, sessions/, logs/, .venv/, __pycache__/
├── AGENTS.md        # 1 页精简 Agent 操作手册（`init` 生成，供任意 AI Harness 直接读懂）
├── connectors/      # 普通 Python 目录；放一个 .py 即可通过 `connectors.xxx:Class` 加载
├── sessions/        # 纯 JSON / JSONL 对话与任务记录（`dialogue.jsonl`, `tasks.jsonl`）
└── logs/            # 纯文本运行日志与守护进程 PID（`runtime.log`, `runtime.pid`）
```

### 3.1 配置解析与扩展加载规则

1. **目录与配置优先级**：显式 `--config <path>` / `DUPLEX_CONFIG_FILE` > 当前实例目录 `./config.json`（自动加载同级 `./.env`） > 仅兼容迁移期只读回退 `~/.config/duplex-voice/config.json`。
2. **安全边界**：沿用 `AppConfig` 的 `_FORBIDDEN_SECRET_KEYS` 过滤，任何 `api_key`/`token`/`password` 明文字段均拒绝落盘，CLI `discover`/`doctor` 仅报告环境变量是否存在（`present: true/false`）。
3. **零框架自定义扩展**：`runtime` 启动时将实例根目录加入 `sys.path`，用户或 AI Agent 在 `connectors/` 下写入一个普通 Python 文件并在 `config.json` 中引用即可：

```json
{
  "version": 2,
  "tts_speed": 1.2,
  "coordinator_agent": {
    "plugin": "openai-compatible",
    "model": "gpt-4o-mini",
    "base_url": "https://api.openai.com/v1",
    "api_key_env": "OPENAI_API_KEY",
    "extra": { "system_prompt_append": "语气克制简洁，默认中文口语回复。" }
  },
  "worker_agent": {
    "enabled": true,
    "mode": "async_delegate",
    "plugin": "connectors.claude_worker:ClaudeCodeWorker",
    "extra": { "cwd": "/path/to/workspace" }
  },
  "backends": {
    "asr": "remote-http",
    "turn_detector": "remote-http",
    "tts": "remote-http",
    "remote_url": "http://192.168.1.50:8766",
    "remote_token_env": "DUPLEX_WORKER_TOKEN"
  }
}
```

### 3.2 为什么绝不提前引入多余目录

- **无 `persona/`**：口语风格/人设直接放 `config.json` 的 `coordinator_agent.extra.system_prompt_append`（由 `VoiceAgentMiddleware` 统一消费），无需造目录规范。
- **无 `hooks/`**：中间件拦截或任务回调直接在 `connectors/*.py` 写标准 Python 装饰器/子类即可，无需 DSL。
- **无 `memory/` 与 `index.sqlite`**：对话与任务就是 `sessions/` 下的纯 JSONL，Agent 可直接 `grep`/`jq`/读取，无需维护数据库迁移与检索索引。
- **无 `theme.json`、`workspaces.toml`、`daemon.sock`**：外壳只认极简线协议与服务地址配置；工作目录直接写在 Worker 配置；进程管理只用 `logs/runtime.pid` + `GET /health`。

---

## 4. 核心交付：Agent-First CLI 与 Lib 契约

人类用户很少手工敲 CLI——**AI 编程 Agent 才是 CLI 的第一用户**。所有子命令必须满足：**默认非交互（绝不卡在 `input()`）**、**统一 `--json` 结构化信封**、**后台守护 + 就绪探测不挂死 Shell 工具**、**自解释 `--help`**。

### 4.1 CLI 命令面（主命令 `afterslowly`，迁移期保留 `duplex` 及 `duplex serve` 兼容别名）

| 命令 | 核心职责 | Agent-First 关键契约 |
| :--- | :--- | :--- |
| `afterslowly init [dir]` | 脚手架化极简用户空间 + 写入 `config.json` + 生成 1 页 `AGENTS.md` | **默认非交互**（仅在显式 `--interactive` 且 TTY 时才提问）；支持 `--coordinator`/`--worker`/`--remote-url`/`--probe`。 |
| `afterslowly discover` | 探测硬件（Apple Silicon/MLX/CUDA/CPU）、本地 CLI、API Key 存在性、可用插件与推荐预设 | `< 300 ms` 完成；只输出 bool 存在性，绝不泄露密钥值。 |
| `afterslowly probe` | 隔离临时会话执行 **P1–P8** 能力自检（连通/TTFT/打断取消/多轮重置/`[SILENT]`/打断上下文/主动汇报/可选工具） | 永不污染 `sessions/`；每项失败附带机器可读 `error_code` 与 `next_action`。 |
| `afterslowly doctor` | 组合环境探测 + 配置校验 + 语音后端/LAN Worker `/v1/health` + 可选 live `probe` | 诊断单一入口；一条命令给出完整可修复清单。 |
| `afterslowly start` | 启动后端运行时（`:8765`） | **核心防挂死契约**：`start --daemon` 后台化写入 `logs/runtime.pid` 与 `logs/runtime.log`，**默认自动等待 `GET /health` 返回 `ready: true`** 后输出 JSON 退出（支持 `--timeout 30`，仅提供 `--no-wait` 逃生舱），避免 Agent 漏参触发竞态；不加 `--daemon` 时前台运行（兼容迁移期 `duplex serve`）。 |
| `afterslowly stop` / `status` | 优雅停止守护进程（`SIGTERM` via `logs/runtime.pid`）/ 查询运行状态 | `status --json` 合并 PID 存活与 `GET /health` 快照。 |
| `afterslowly worker` | 启动 4 端点 LAN 语音推理 Worker（`:8766`） | 同样支持 `--daemon`（默认等待 `GET /v1/health` 就绪，支持 `--timeout` / `--no-wait`）。 |
| `afterslowly guide` | 输出极简机器可读冷启动流程与契约摘要 | 无营销废话；供任意外部 Agent 在零上下文下快速接管。 |

### 4.2 统一 `--json` 输出信封与退出码

**所有子命令（含参数校验失败与运行时异常）** 在传入 `--json` 时，**禁止向 stderr 输出非 JSON 杂文**，统一输出到 stdout：

```json
{
  "ok": false,
  "command": "start",
  "data": {
    "pid": 48210,
    "log_file": "./logs/runtime.log",
    "health_url": "http://127.0.0.1:8765/health"
  },
  "error_code": "SPEECH_BACKEND_UNAVAILABLE",
  "reason": "MLX dependencies are not installed and backends.remote_url is unset.",
  "next_action": "Install Apple Silicon extra (`uv add 'afterslowly[mlx]'`) or set `backends.remote_url` in ./config.json, then run `afterslowly doctor --json`."
}
```

- **确定性退出码**：`0` 成功，`1` 运行时/探测/启动超时失败，`2` 参数或配置 Schema 非法。
- **单字段修复指引**：统一使用 `next_action`（承载 `fix_hint` 语义，不并存重复键名），每条失败响应必须给出可直接执行的下一步命令。
- **自解释 `--help`**：每个子命令顶部附 2–3 条 Agent 常用 `--json` 单行示例，减少 Agent 试错轮次。

### 4.3 `init` 自动生成的 1 页 `AGENTS.md` 蓝本

`afterslowly init` 在实例根目录写入一份严格控制在 **29 行（1 页内）** 的 `AGENTS.md`（与 `afterslowly/runtime/cli.py` `_AGENTS_MD_TEMPLATE` 一致），让任何进入目录的 AI Agent 一读即会：

```markdown
# AGENTS.md — After Slowly Instance Guide

## Layout
- `pyproject.toml` — instance dependencies (`afterslowly`, optional `[mlx]`)
- `config.json` — runtime & dual-agent config (env var names only, NEVER raw secrets)
- `.env` — local API keys / worker tokens (gitignored)
- `.gitignore` — ignores `.env`, `sessions/`, `logs/`, `.venv/`, `__pycache__/`
- `connectors/` — custom Python plugins loaded via `connectors.<file>:<Class>`
- `sessions/` — plain JSONL dialogue (`dialogue.jsonl`) & task (`tasks.jsonl`) logs
- `logs/` — daemon logs (`runtime.log`) & PID (`runtime.pid`)

## Golden Loop (Always Pass `--json`, Never Block Shell)
1. Guide:   `afterslowly guide --json`
2. Inspect: `afterslowly discover --json`
3. Verify:  `afterslowly doctor --json` (or `afterslowly probe --plugin <id> --json`)
4. Start:   `afterslowly start --daemon --json`
5. Status:  `afterslowly status --json`
6. Stop:    `afterslowly stop --json`

## Extending ("养" It Safely)
- Speech / style / model changes: edit `config.json` (e.g. `coordinator_agent.extra.system_prompt_append`), run `afterslowly doctor --json`, then restart the daemon.
- Custom Coordinator or Worker: add `connectors/<mod>.py` implementing `DialogueAgent` or `WorkerBackend` from `afterslowly.core.interfaces`, set `"plugin": "connectors.<mod>:<Class>"`, and verify with `afterslowly probe --plugin connectors.<mod>:<Class> --json`.
- LAN speech worker: run `afterslowly worker --daemon --json` on an Apple Silicon host and set `backends.remote_url` + `backends.remote_token_env` in `config.json`.
- Desktop shell: launch the native macOS Swift companion via `./scripts/run_desktop.sh` (`macos/` `DuplexVoice.app`), connecting to `http://127.0.0.1:8765`.

## Rules
- NEVER write raw API keys or tokens into `config.json`; put secrets only in `.env`.
- NEVER run foreground `afterslowly start` in a blocking Agent shell tool; use `start --daemon --json`.
- Exit codes: `0` = ok, `1` = runtime/probe/timeout failure, `2` = argument/schema error.
```

#### 极简冷启动 Bootstrap Prompt（用户复制给任意 AI Harness）

```text
在当前目录（或新建目录）为我部署并运行 After Slowly：
1. 安装 `afterslowly`（Apple Silicon 本地推理加 `[mlx]`，否则连接局域网 Worker），运行 `afterslowly guide` 与 `afterslowly discover --json`。
2. 基于探测结果用最简短方式向我确认：Coordinator 模型、可选 Worker、本机 MLX 或 LAN Worker 地址。
3. 使用 `afterslowly init --json ...` 初始化实例目录，提醒我将密钥写入 `.env`（绝不写进 `config.json`）。
4. 运行 `afterslowly doctor --json` 直至全绿，再执行 `afterslowly start --daemon --json` 启动守护进程并告知连接地址。
```

### 4.4 Lib 嵌入与自定义 Connector 最小契约

用户或 Agent 只需导入 `afterslowly.core.interfaces` 即可编写 30 行级插件，无需感知引擎或服务端细节：

```python
from afterslowly.core.interfaces import AgentChunk, DialogueAgent, CancelEvent, is_cancelled

class MyCoordinator(DialogueAgent):
    async def start(self) -> None: self._loaded = True
    def reset_history(self) -> None: ...
    async def chat_stream(self, user_text: str, cancel_event: CancelEvent | None = None):
        for chunk in await self._stream(user_text):
            if is_cancelled(cancel_event):
                return
            yield AgentChunk(text=chunk)
```

---

## 5. 标准交互外壳（macOS 原生 SwiftUI + AppKit）与极简线协议

### 5.1 线协议极简瘦身（Pure Wire Contract v1 — 已全面切换）

旧版暴露 14 个 `/api/*` 路由 + WS 8 种上行 / 19 种下行事件，已于 Phase 4 彻底完成剪枝并**删除 `legacy_compat.py`**：`afterslowly/runtime/server.py`（497 行）仅保留唯一 HTTP 端点 `GET /health` 与默认纯 v1 的 `WS /ws/duplex`（无害接受可选 `?v=1` 与 `?debug=1` 查询参数，旧 `/api/{health,config,reset}` 全部返回 404）。

#### A. HTTP 接口（14 -> 1 端点）
- **唯一标准端点**：`GET /health`（`phase` 枚举值：`"loading" | "ready" | "error"`；`models` 键名与 `PluginKind` / `config.json` 严格对齐；`active_tasks` 合并去重 `TaskHub` 与 `DialogueAgent.task_updates()` 活跃任务数）
  ```json
  {
    "ok": true, "ready": true, "phase": "ready", "version": "1",
    "audio": { "in_hz": 16000, "out_hz": 24000 },
    "tts_speed": 1.2, "active_sessions": 1, "active_tasks": 0,
    "models": { "asr": "remote-http", "turn_detector": "remote-http", "agent": "openai-compatible", "tts": "remote-http" }
  }
  ```
  同时服务 **CLI `start --daemon` / `status`** 与 **外壳托盘状态**。已彻底删除 `/api/onboarding/*`、`/api/plugins`、46 键 HTTP 白名单、`/api/load`、`/api/test/*`、旧 `/api/{health,config,reset}` 与 `legacy_compat.py`。

#### B. WebSocket `/ws/duplex` 二进制帧（零改动，直接继承）
- **Client -> Server**：原始单声道 `pcm_s16le` @ 16 kHz，无帧头（建议 80 ms = 1,280 samples = 2,560 B；`DuplexEngine` 内部按 `step_ms = 160 ms` 重切）。
- **Server -> Client**：12 字节小端帧头 `<III (turn_id: u32, seq: u32, sample_rate: u32)` + 原始单声道 `pcm_s16le` @ 24 kHz。

#### C. WebSocket `/ws/duplex` JSON 控制面（C->S: 8 -> 4；S->C: 19 -> 8）

| 方向 | v1 保留消息 | 极简载荷与语义 | 被裁减的冗余消息 |
| :--- | :--- | :--- | :--- |
| **C->S** | `playback_done` | `{"type":"playback_done","turn_id":1}` 扬声器播完关闭尾音打断窗 | `ping` -> RFC 6455 WS Ping/Pong；`inject_audio` -> 直接发二进制 PCM；`force_*` 与在线 `thresholds` 滑块 -> 移除或仅 `?debug=1` |
| **C->S** | `config` | `{"type":"config","tts_speed":1.4}` 实时调语速并落盘 | — |
| **C->S** | `reset` | `{"type":"reset","reset_history":true}` 清空缓冲与对话（`⌥⇧R`） | — |
| **C->S** | `text` | `{"type":"text","text":"..."}` 无麦回退与确定性测试注入 | — |
| **S->C** | `session` | `{session_id?, ready, phase: "loading"\|"ready"\|"error", state, audio, tts_speed, models: {asr, turn_detector, agent, tts}}` | 合并替代 `hello`、`models_status`、`session_ready`、`config_updated`（4 合 1） |
| **S->C** | `state` | `{state: "idle"\|"listening"\|"thinking"\|"speaking"\|"interrupted", turn_id, reason?}` 驱动光带动画与托盘图标 | — |
| **S->C** | `subtitle` | `{turn_id, seq, clause_id, text}` **每分句仅发一次**，绑定该分句首帧 `seq` 实现声画精确同步 | 替代每块重复字段的 `tts_meta` |
| **S->C** | `transcript` | `{turn_id, role: "user"\|"assistant", text, final, cancelled?}` | 合并 `asr_partial`/`asr_final`/`agent_chunk`/`agent_final`，消灭每 token O(N²) `full_text` 广播 |
| **S->C** | `tts_done` | `{turn_id, cancelled?}` 与 `playback_done` 成对闭环 | — |
| **S->C** | `audio_clear` | `{turn_id, new_turn_id, reason?}` 触发 `<1 ms` 播放清空并推进 `min_allowed_turn_id` | 吸收重复的 `barge_in` / `interrupted` |
| **S->C** | `task` | `{task_id, title, status: "running"\|"needs_input"\|"done"\|"failed"\|"cancelled", summary?, turn_id?}` | 替代 `proactive_start`，补齐后台 ADE 任务的静默边缘态可见性 |
| **S->C** | `error` | `{code, message, recoverable, turn_id?}` 与 CLI 错误码对齐 | 裁剪 6.25 Hz 静音空转的 `jev` 遥测、`metrics`、`pong`、`backchannel`（开发调试按需走 `?debug=1`） |

#### D. 局域网语音 Worker 协议（`:8766`，保持零改动）
仅由 `runtime`（经 `speech/remote_http.py`）直连，**任何 Shell 永不触碰 `:8766`**：
- `GET /v1/health`（200/503）
- `POST /v1/asr`（无状态 `pcm_s16le`）
- `POST /v1/jev/step`（按 `stream_id` 软状态 + 60s TTL + 本地 `<0.1 ms` RMS 前置门控 = 待机零 LAN 流量 + 捎带 `reset=1`）
- `POST /v1/tts/stream`（`<II (flags, num_bytes)` + 24 kHz `pcm_s16le`，客户端断开即在 20–40 ms 内中断 MLX 推理）

### 5.2 macOS 原生外壳架构（`macos/`，`DuplexVoiceCore` — 6,036 行纯 v1）

采用 **macOS 原生 Swift 6（SwiftUI + AppKit，`macos/`，15 源码文件 6,036 行 + 3 测试文件 1,890 行）** 作为标准桌面交互外壳，零第三方 Swift 包依赖（纯 Apple 系统框架），编译产出 `DuplexVoice.app`（`./scripts/run_desktop.sh`）。包内分为 `DuplexVoiceCore`（核心库）、13 行薄入口 `DuplexVoiceApp/main.swift` 与 `DuplexVoiceCoreTests`（34 个 `swift test` 用例），各层在 `AppCoordinator.swift`（`DuplexAppDelegate`）单向组装，并严格隔离在纯 v1 线协议之后（零 Python 依赖）：

```mermaid
flowchart LR
    app["AppCoordinator\n(DuplexAppDelegate 组装点)"]
    store["State & Models\nCompanionStore (@Observable)\nCompanionModels (v1 + ActiveTaskItem)"]
    ui["Window & Views (SwiftUI + AppKit)\nNonActivatingOverlayPanel · RightEdgeOverlayView\nRightEdgeTaskWhisperView · MenuBarController · GlobalHotkeyManager"]
    proto["Session & Protocol (Pure v1)\nLiveDuplexSessionController · DuplexProtocol\nDuplexTurnPlaybackTracker · BackendProcessManager"]
    audio["Audio & AEC\nAVDuplexAudioEngine (VoiceProcessingIO)\nSystemAudioEchoCanceller (ScreenCaptureKit + vDSP)"]

    app --> store
    app --> ui
    app --> proto
    proto --> audio
    proto -->|"更新状态 / 字幕 / 任务"| store
    ui -->|"观察状态 (0% 待机渲染)"| store
    ui -.->|"热键 / 菜单动作"| app
    audio -.->|"16kHz PCM / 声画回调"| proto
```

- **原生无侵入浮窗、环境光视觉与微光任务指示器（`Window/` & `Views/`）**：
  - `Window/RightEdgeOverlayPanel.swift`：`NonActivatingOverlayPanel`（`NSPanel`，`.borderless` + `.nonactivatingPanel`、`canBecomeKey/Main = false`、`ignoresMouseEvents = true`、`level = dockWindow + 1`、`collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]`）与 `RightEdgeOverlayController`，跨 Space 与全屏 App 稳定贴合光标所在屏幕右侧物理边缘且 100% 点击穿透、永不抢焦点。
  - `Views/RightEdgeOverlayView.swift`：无卡片、无硬边框的纯环境光交互层——
    - `RightEdgeAmbientCanvas` 绘制右侧外缘柔光光晕与 3 股 Hann 平方包络半透明波浪丝带（活跃态 60 fps / 待机珍珠光丝 20 fps / 静音或隐藏时完全卸载 `TimelineView` 实现 **0% CPU/GPU**）；
    - `RightEdgeSubtitleView` 通过宽羽化暗雾蒙层呈现声画同步两行字幕（按 `subtitle` 的 `(turn_id, seq)` 精确随播放时钟推进）；
    - `RightEdgeTaskWhisperView`（**原生微光后台任务指示器**）：由 v1 `task` 事件驱动 `CompanionStore.activeTasks`（`ActiveTaskItem`，上限 3 条），`activeTasks` 为空时完全不挂载（保持待机/静音 **0% GPU**）；有活跃任务时在屏幕右上缘（`top: 54, trailing: 20`）以与字幕一致的羽化暗雾蒙层呈现（零不透明卡片、零边框、100% 点击穿透 `allowsHitTesting(false)`），显示右对齐单行短文案（≤ 22 字符）与 5pt 柔光状态点（`ActiveTaskBreathingDot`：`running` 冰青 / `needs_input` 暖琥珀；终态切为无循环动画的 `TerminalTaskDot`：`done` 柔薄荷 / `failed` 柔珊瑚 / `cancelled` 淡白，约 2.5 秒后自动消隐不留残影）。
  - `Views/MenuBarController.swift`：`NSStatusItem` + `NSMenu`（配 `NSApp.setActivationPolicy(.accessory)`，不占 Dock 与 `Cmd+Tab`），按运行态动态渲染彩色 SF Symbol，按 v1 键名（`asr`/`turn_detector`/`agent`/`tts`）展示模型就绪状态、跳转 `/health` 并在非空时列出活跃后台任务，提供听/静音切换、双待机模式、语速预设、系统 AEC 开关、本地/远端服务地址切换与会话重置。
  - `State/CompanionStore.swift`：`@MainActor @Observable` 响应式状态中心，仅在对应活跃态读取高频能量遥测，避免静音待机触发 SwiftUI 刷新；管理 `activeTasks` 原地更新、3 条上限淘汰与终态 2.5s 自动消隐（重激活即取消消隐、断连即清空）。
- **零权限全局热键与全双工硬件/系统 AEC（`Services/`）**：
  - `Services/GlobalHotkeyManager.swift`：基于 Carbon HIToolbox `RegisterEventHotKey`，**无需辅助功能权限**即可在全屏 App 与任意 Space 响应 `⌥Space`（聆听/静音）、`⌥⇧Space`（切换待机模式）、`⌥⇧R`（重置对话）。
  - `Services/DuplexAudioEngine.swift`：基于 `AVAudioEngine` + `AVAudioPlayerNode`（抽象在 `DuplexAudioEngineControlling` 协议之后支持无硬件单测）：
    - 采集：CoreAudio `nonisolated` 实时输入 Tap -> `PCM16MicResampler`（`AVAudioConverter` + 扁平 `[UInt8]` 累加器，固定产出 16 kHz mono 80 ms = 2,560 B PCM16 帧）-> 默认开启系统级 **`VoiceProcessingIO` 硬件 AEC**（`setVoiceProcessingEnabled(true)`，不支持的设备自动平滑降级）。
    - 播放：24 kHz mono Float32 `AVAudioPlayerNode` 零中间拷贝快速路径；按播放时钟触发 `onChunkPlaybackStarted`（精确驱动字幕与能量光带）和 `onChunkPlaybackFinished`；收到打断/清场立即递增 `generation` 并执行 `playerNode.stop()` + `reset()`；监听 `.AVAudioEngineConfigurationChange` 自动恢复蓝牙/耳机/扬声器热切换。
  - `Services/SystemAudioEchoCanceller.swift`：可选叠加的 **`ScreenCaptureKit` + Apple `Accelerate/vDSP` 512-tap NLMS 自适应全系统回声消除**（默认关闭，含双讲保护与连续滑窗缓冲），用于外放视频/音乐并行对话时的强回声抑制。
- **纯 v1 协议层与瘦客户端解耦（`Services/` & `Models/`）**：
  - `Services/DuplexProtocol.swift`（`<III` 二进制帧编解码、纯 v1 4/8 JSON 事件编解码与 RMS/dBFS 计算；已清空全部 16 种旧事件解码）、`Services/DuplexTurnPlaybackTracker.swift`（纯值类型确定性状态机，追踪 `minAllowedTurnId` / `generation` 并精确闭环 `tts_done` -> `playback_done`）、`Services/LiveDuplexSessionController.swift`（原生 RFC 6455 `sendPing`、跟踪 `activeSessionID` 确保会话内 `config` 回复 `session` 不中断播放与字幕、`audio_clear(reason: "reset")` 平滑回 `.idle`）。
  - `Services/BackendProcessManager.swift`：优先探测 `GET /health` 复用已在 `:8765` 运行的 `afterslowly` 守护进程（设置 `DUPLEX_DISABLE_AUTO_BACKEND=1` 或远端地址时纯瘦客户端运行）；兜底本地拉起已切至 `afterslowly start`（彻底移除旧 `backend.server` 与 `run_server.sh` 依赖）。

### 5.3 原生质量优先与 Pure v1 落地验收

- **为何确立 `macos/` 为标准外壳**：实机对比跨平台 GPU UI 方案（Rune POC）后，macOS 原生 `NSPanel` 合成、SwiftUI 羽化暗雾与 CJK 排版、`AVAudioEngine` 硬件 `VoiceProcessingIO` AEC 及 Carbon 零权限热键的视觉与交互质感显著领先。外壳与 Python 运行时完全隔离在纯 v1 线协议之后，兼得最高本地体验与清晰架构边界。
- **无硬件确定性测试闭环（已 100% 通过）**：`swift test --package-path macos` 共执行 **34 个测试、0 失败**（`CompanionStoreTests`: 9、`DuplexPhase2Tests`: 22、`SystemAudioEchoCancellerTests`: 3），覆盖纯 v1 `GET /health`、4/8 WS 事件及对全部 16 种已删旧事件的拒绝、原生 `sendPing`、声画同步 `subtitle`、会话内 `config` `session` 保护、`audio_clear(reason: "reset")`、微光 `task` 生命周期/上限/自动消隐、`afterslowly start` 兜底解析与 `NLMSAdaptiveEchoCanceller`。

---

## 6. 明确的非目标（What We Deliberately Leave Out）

### 表 A：已于 Phases 1–4 彻底清退的存量包袱

| 清退项 | 原位置与体量 | 清退结果与理由 |
| :--- | :--- | :--- |
| **T3 Code 单体适配栈** | 原 `backend/agent/t3_*`（5,100 行）+ `scripts/t3_mcp_cli.py`（1,515 行），合计 6,615 行 | ✅ **已删除**：移出核心仓库，用户侧按需在实例 `connectors/` 中自包含维护。 |
| **会话自动压缩与归档** | 原 `backend/agent/t3_agent.py`（573 行） | ✅ **已删除**：属于具体 Harness 职责，核心语音运行时不代管上游上下文压缩。 |
| **手搓原始 Socket HTTP/1.1 MCP 服务** | 原 `backend/agent/delegation_bridge.py`（~340 行） | ✅ **已删除**：Python 内连接器直调 `TaskHub` 或通过 `DialogueAgent.task_updates()` 推送。 |
| **HTTP Onboarding / 46 键白名单 / `/api/test/*` / `legacy_compat.py`** | 原 `backend/server.py`（601 行）+ 过渡期 `legacy_compat.py`（388 行） | ✅ **已删除**：发现/探测/配置/测试全部归位至本地 Agent-First CLI；服务端仅留 `GET /health` + 纯 v1 `/ws/duplex`。 |
| **4 份冗余 Prompt + Policy 版本号 + 双轨文本清洗** | 原 `backend/agent/prompts.py`（431 行）与旧 `duplex_engine.py` | ✅ **已删除**：收敛为唯一强制 `VoiceAgentMiddleware`（425 行）+ 单一可组合语音规则模板。 |
| **硬编码中文重连问候、废弃 `rolling_commit`、急切导出** | 原 `config.py`、`interfaces.py`、`backend/agent/__init__.py` | ✅ **已删除**：消除个人化默认文案、死字段与启动时全量导入。 |
| **仓内 `frontend/` 静态页面挂载与旧 `backend.server` 拉起耦合** | 原 `frontend/`（2,477 行）与旧 `BackendProcessManager.swift` | ✅ **已删除**：`frontend/` 彻底退役；`macos/` 优先复用已运行的 `afterslowly` 守护进程，兜底调用 `afterslowly start`。 |

### 表 B：拒绝引入或经评估暂缓的抽象与方向

| 非目标项 | 为何现在不做 |
| :--- | :--- |
| **跨平台 GPU UI 外壳（如 Rune / `anomalyco/rune`）** | 已通过独立实机 POC 评估并决定裁撤/暂缓：其在 macOS 上的边缘光效、抗锯齿羽化与桌面合成质感明显逊于原生 SwiftUI/AppKit。当前专注 macOS 原生体验；由于后端严格解耦于极简 v1 线协议之后，未来若确有 Windows/Linux 跨平台需求，仍可零侵入接入新外壳。 |
| **`index.sqlite` / 嵌入式数据库** | 单用户本地 JSONL（`sessions/`）足够快、零迁移、Agent 可直接读取和 `grep`。 |
| **`daemon.sock` / 自动回滚守护进程** | 过重控制面；`logs/runtime.pid` + `GET /health` + Git 版本控制已完全满足可靠启停与回滚。 |
| **`workspaces.toml` / 内置 Git Worktree 管理器** | Worktree 隔离由实际执行代码的 Worker Harness（Claude Code / Codex / T3）负责，核心不重复编排 Git。 |
| **`persona/`、`hooks/`、`memory/`、`theme.json`** | 在真实复现痛点前造目录规范只会增加配置熵；当前 `config.json` + `connectors/` 足以覆盖定制。 |
| **内置声纹识别（Speaker Verification）** | 已在 v2 移除；如个别用户需要，应作为第三方插件而非核心槽位。 |
| **多租户鉴权、云同步、插件市场 GUI** | 违背本地优先 + Agent-First 极简原则；LAN Worker 已有足够轻量的 `DUPLEX_WORKER_TOKEN`。 |

---

## 7. 最终代码映射与四阶段落地验收（Phases 1–4 全部完成）

### 7.1 最终代码目录与实际 LOC 清单

| 最终路径 | 文件数 / 实际 LOC | 职责与落地状态 |
| :--- | :--- | :--- |
| **`afterslowly/core/`** | **6 文件 · 4,778 行** | `__init__.py` (161), `interfaces.py` (674, 含 `WorkerBackend` + `DialogueAgent.task_updates()` + `JevBackend` 快照钩子), `config.py` (1,031), `registry.py` (634, 零反向硬导入), `spoken_text_filter.py` (1,983, 纯 stdlib), `audio_utils.py` (295, 纯 numpy)。 |
| **`afterslowly/speech/`** | **10 文件 · 5,320 行**（不含 `mlx/` 为 **2,451 行**） | `__init__.py` (52), `audio_io.py` (53, `scipy`/`soundfile`), `plugins.py` (304, 6 个惰性语音 entry point), `remote_http.py` (1,142), `worker.py` (900, 4 端点 LAN Worker，经 `PluginRegistry` + `snapshot_state`/`restore_state` 零私有反射), 可选 `[mlx]` extra `mlx/{__init__,asr,jev,tts,speed_stretch}.py` (5 文件, 2,869 行)。 |
| **`afterslowly/runtime/`** | **10 文件 · 7,779 行**（零 `legacy_compat.py`） | 领域层：`duplex_engine.py` (1,798), `middleware.py` (425), `task_hub.py` (451), `connectors/openai_compat.py` (768), `connectors/__init__.py` (20)；边界层：`server.py` (**497 行**, 纯 Wire Contract v1 `GET /health` + `WS /ws/duplex`), `probe.py` (1,543), `plugins.py` (73)；入口层：`cli.py` (2,163, Agent-First CLI), `__init__.py` (41)。 |
| **`afterslowly/` 合计** | **27 文件 · 17,884 行**（不含 `mlx/` **15,015 行**；含根 `__init__.py` 7 行） | 相对已删旧 `backend/`（26,575 行）裁剪 **-32.7%**（不含可选 `[mlx]` **-43.5%**），核心零外部 Harness 胶水。 |
| **`macos/`** | **Sources 15 文件 · 6,036 行** + **Tests 3 文件 · 1,890 行** | 纯 Wire Contract v1（`GET /health` + `WS /ws/duplex` 4/8 事件 + 原生 `sendPing`）+ 右上缘微光任务指示器（`RightEdgeTaskWhisperView`，空态 0% GPU）+ `afterslowly start` 兜底解析；较重构前 7,237 行净减 **1,201 行**。 |
| **`tests/`** | **4 文件**（60 用例） | 仅保留 4 个干净 v3 套件：`test_v3_core.py`、`test_v3_speech.py`、`test_v3_runtime_domain.py`、`test_v3_cli_and_server.py`。 |
| **已彻底删除的遗留资产** | **`backend/`、`frontend/`、`legacy_compat.py`、旧测试/脚本与旧计划文档** | 旧 `backend/`（26,575 行）、`frontend/`（2,477 行）、`afterslowly/runtime/legacy_compat.py`（388 行）、`scripts/t3_mcp_cli.py`（1,515 行）及其他旧脚本/测试与 `docs/open-source-architecture-plan.md` 均已物理清除。 |

### 7.2 四阶段落地状态与 Exit Gates 验收

| 阶段 | 状态 | 完成范围与实测验收结果 |
| :--- | :--- | :--- |
| **Phase 1：解耦 Core 与 Packaging** | ✅ **已完成** | 拆分 `[mlx]` optional extra；确立 `core` / `speech` / `runtime` 单向 DAG 与 `runtime/` 三层边界；7 个内置插件全部迁移至 `pyproject.toml` `[project.entry-points."afterslowly.*"]`；`scipy`/`soundfile` 移入 `speech/audio_io.py`；落地 `WorkerBackend` 与 `JevBackend.snapshot_state`/`restore_state`；强制启用唯一 `VoiceAgentMiddleware`；AST 导入边界静态测试全绿。 |
| **Phase 2：Agent-First CLI、实例空间与 v1 线协议** | ✅ **已完成** | 落地 `afterslowly`（保留 `duplex` 别名）全部子命令（`guide`/`discover`/`init`/`probe`/`doctor`/`start --daemon`/`stop`/`status`/`worker --daemon`），全链路统一 `--json` 信封与确定性退出码 `0`/`1`/`2`；`init` 幂等脚手架 8 项用户空间 + 29 行 `AGENTS.md`；落地 451 行 `TaskHub` + `sessions/tasks.jsonl` 与 Wire Contract v1。 |
| **Phase 3：`macos/` 原生外壳对齐 Pure v1 与微光任务指示器** | ✅ **已完成** | `macos/` 彻底迁至 `GET /health` + `WS /ws/duplex` 纯 v1（清空全部 16 种旧事件与 `/api/*` 回退，原生 `sendPing`，mid-session `session` 保护，`audio_clear(reason: "reset")` 平滑回 `.idle`）；新增右上缘微光羽化任务指示器 `RightEdgeTaskWhisperView`（0% 空态 GPU，终态 2.5s 自动消隐）；`BackendProcessManager` 优先复用守护进程并切至 `afterslowly start`；`swift build` 0 警告、`swift test` **34/34 通过**。 |
| **Phase 4：彻底清退遗留层与文档收口** | ✅ **已完成** | `/ws/duplex` 默认切为纯 v1 并整块删除 `afterslowly/runtime/legacy_compat.py`（`server.py` 收敛至 **497 行**，`/api/{health,config,reset}` 返回 404）；新增 `DialogueAgent.task_updates()` 通道打通用户空间连接器至边缘任务微光；物理删除旧 `backend/`、`frontend/`、旧测试/脚本与过期计划文档；`.venv/bin/pytest -v`（**60/60**）与 `swift test --package-path macos`（**34/34**）全量通过。 |
