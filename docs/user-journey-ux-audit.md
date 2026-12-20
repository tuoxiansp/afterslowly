# After Slowly 端到端用户旅程 UX 审计与零 Clone 引导蓝图

> **审计方法**：基于仓库真实代码静态审查 + 独立临时目录（`/tmp/ux-sim-*`）盲测冷启动/Day-2 实跑 + macOS 原生外壳全状态链路排查（不改动业务代码、不干扰运行中进程）。  
> **设计约束**：遵循 **`pi` 激进极简主义**——不造臃肿的 Web/GUI 向导、不加 SQLite 或控制面守护进程；只修真实阻断链路的高杠杆摩擦点，让用户与 AI Coding Agent 在最短路径内走通“看见 → 装上 → 开口 → 养起来”。

## 执行摘要

- **真实断点分布**：合并去重后共发现 **28 项** 实证问题——**11 项 P0（必断 / 信任崩塌）**、**12 项 P1（高摩擦 / 易卡死循环）**、**5 项 P2（体验打磨与工程卫生）**。
- **核心病灶**：Phase 1–4 架构重构已把底层（4 模块 DAG、纯 v1 线协议、Agent-First JSON 信封）打磨得非常干净，但**面向外部真实用户的“最后一公里”仍停留在开发者自用态**：
  1. **分发契约断裂**：脚手架生成的 `pyproject.toml` 声明 `afterslowly[mlx]`，仓库元数据却仍叫 `duplex-voice-demo` 且未发布，导致 `uv sync` 100% 失败；CLI 与桌面端都强绑定 git 仓库目录与本地 Swift 6 编译。
  2. **用户空间与桌面外壳断联**：`afterslowly init` 引导用户建立独立实例目录，但 `DuplexVoice.app` 的 `BackendProcessManager` 只认旧 `.duplex-voice/` 或仓库根，既找不到实例目录，又会在 1 秒内把启动错误覆写成看似健康的 `.disconnected`。
  3. **首次运行信息黑洞**：无 Dock 图标 + 默认静音待机（屏幕 0 像素渲染） + 2 GB 首次下载无右侧进度微光 + `/health` 不暴露单槽位错误 + 加载失败触发 0.75s 无限 WS 重连风暴。
  4. **Day-2 “养”它缺说明书**：`AGENTS.md` / `guide --json` 未给出 `tts_speed`、`extra.*` 与 `DialogueAgent`/`WorkerBackend` 签名；配置错键静默丢弃；文档里的 `EchoCoordinator`、`ollama` 预设和 `WorkerBackend` 自检按字面执行全部报错。

> **值得保留的现有长板（改造时严禁破坏）**  
> - 全部 CLI 子命令（`guide`/`discover`/`init`/`doctor`/`probe`/`start`/`status`/`stop`）在 `--json` 下输出严格统一信封且 **0 字节 stray stderr**。  
> - 实例目录同级 `.env` 自动加载、明文密钥写入 `config.json` 拦截、缺 Key 时 `doctor --json` `< 10 ms` 快速报 `AUTH_REQUIRED`。  
> - 健康配置下 `start --daemon --json` 自动等待 `ready=true` 并优雅 `stop`，macOS 原生 `NSPanel` 点击穿透、待机 0% GPU 与纯 v1 线协议边界清晰。

---

## 1. 端到端用户旅程全景（6 个阶段）

```mermaid
flowchart TD
    S1["① GitHub 第一眼 (0-30s)\n看懂价值与准入门槛"]
    S2["② 获取与安装\nCLI + macOS App"]
    S3["③ Agent 初始化 User Space\ninit + .env + doctor"]
    S4["④ 首次启动 / 权限 / 模型加载\nDaemon + App + 2GB MLX"]
    S5["⑤ 第一次开口说话\nAha Moment + 打断 + 异常"]
    S6["⑥ Day 2 持续“养”它\n调参 / Connector / 升级"]

    B1["断点: 首屏像内部重构备忘录\nHero 图过时矛盾 · 缺准入门槛"]
    B2["断点: 包名冲突 duplex-voice-demo\n强迫 clone + Swift 6 本地编译"]
    B3["断点: CWD/PATH 死锁 · ollama 指错云端\nINVALID_CONFIG 连 --force 也无法自救"]
    B4["断点: App 找不到实例 · 错误 1s 被吞\n零存在感 · 2GB 无进度 · 0.75s 重连风暴"]
    B5["断点: ⌥Space 静音不断播 · SILENT 死寂\n拒权无入口 · 报错 3.5s 消失或 6次/秒刷屏"]
    B6["断点: AGENTS.md 缺契约与键说明\n错键静默丢弃 · Echo/Worker probe 全挂"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
    S1 -.->|"P0-10 / P0-11"| B1
    S2 -.->|"P0-1 / P0-2"| B2
    S3 -.->|"P0-2 / P0-8 / P1-2"| B3
    S4 -.->|"P0-3..P0-7 / P1-3"| B4
    S5 -.->|"P1-4..P1-9"| B5
    S6 -.->|"P0-9 / P1-10 / P1-11"| B6
```

### 阶段 ①：GitHub 第一眼（0–30 秒）

| 维度 | 现状 / 理想态 |
| :--- | :--- |
| **用户看到什么** | 顶部标题 `After Slowly`、副标题 `Voice-first Ambient ADE ... raise ("养") it`、一张旧架构渲染图 `docs/hero-afterslowly.png`，紧接着 `pi radical minimalism` 与 4 模块内部代码架构表（`JevBackend`、`server.py (497 LOC)`）。 |
| **底层发生什么** | 陌生用户在 30 秒内做“关标签页还是继续看”的判断：它能做什么？我的 Mac 能不能跑？要花多少钱/装什么？有没有声音演示？ |
| **当前真实断点** | **P0-10**：首屏堆砌内部重构术语，未用人话说清核心体验；Hero 图展示已删目录 `backend/` 与已删命令 `duplex serve --coordinator t3-code`，且无音频/短视频演示。<br>**P0-11**：未明示 macOS 14+、Apple Silicon、Swift 6/Xcode 16 CLT、Python 3.11–3.12（不含 3.13）、~2 GB 下载/~5 GB 内存、LLM Key/Ollama 必需及麦克风/录屏权限；“非 Apple Silicon 瘦客户端”未警告无本地语音后端也无 Linux/Windows/Web UI。<br>**P1-10**：Hero 渲染后台 Worker，实则内置 0 个 Worker 插件。 |
| **理想态** | 首屏 3 屏要素：**1 句白话定位** → **真机录屏 15s 演示链接 + 真机截图** → **4 行「运行前提」清单**（系统/硬件/内存/API Key 与权限）→ **唯一标准安装路径**；4 模块架构表与线协议下移到 Quick Start 之后。 |

### 阶段 ②：获取与安装（CLI + macOS App）

| 维度 | 现状 / 理想态 |
| :--- | :--- |
| **用户看到什么** | README 给出“Agent-First Setup”和“Manual Quick Start”两条路线；用户需要 `git clone`、`uv sync --python 3.12 --extra mlx`，再用 `./scripts/run_desktop.sh` 本地 Swift 编译打包。 |
| **底层发生什么** | `uv` 拉取 Python 依赖及 git 直链依赖 `mlx-qwen-audio-jev`；`build_macos_app.sh` 调用 `swift build -c debug` 产出 `macos/dist/DuplexVoice.app`，将 `$ROOT_DIR` 写入 `Info.plist:DuplexProjectRoot`，默认 ad-hoc 签名（`-`）。 |
| **当前真实断点** | **P0-1**：仓库 `pyproject.toml` 包名仍是 `duplex-voice-demo`，而 `init` 生成的 `pyproject.toml` 声明 `afterslowly[mlx]`，任何独立目录执行 `uv sync` 必败。<br>**P0-2**：Agent Prompt 漏写 `git clone`；`which afterslowly` 不在 `$PATH`；Manual 路径把 `./my-afterslowly` 建在 git 仓内、先 `stop` 又在子目录跑 `./scripts/run_desktop.sh`（路径错）。<br>**P2-3**：缺 Swift 6 / Xcode 16 CLT 预检，`run_desktop.sh` 默认编 `debug` 版。 |
| **理想态** | **零 Clone 安装**：`uv tool install --python 3.12 ...` 将 `afterslowly` 装入全局 `$PATH`；macOS 客户端通过 GitHub Release / Homebrew Cask 直接安装预编译签名的 `AfterSlowly.app`；源码编译退居贡献者文档。 |

### 阶段 ③：Agent 引导初始化实例（User Space）

| 维度 | 现状 / 理想态 |
| :--- | :--- |
| **用户看到什么** | 用户把 README 的 Bootstrap Prompt 粘贴给 Claude Code / Codex / Cursor / T3 Code；Agent 依次运行 `guide`、`discover`、`init`、提示用户往 `.env` 填 Key，再跑 `doctor --json`。 |
| **底层发生什么** | `init` 创建 8 项用户空间（`pyproject.toml`/`config.json`/`.env`/`.gitignore`/`AGENTS.md`/`connectors/`/`sessions/`/`logs/`）；`doctor` 校验配置、后端与 P1–P8 探测。 |
| **当前真实断点** | **P0-2**：按 Prompt Step 4→5 在仓库根未切目录直接跑 `doctor`，会命中 `CONFIG_MISSING` 并静默回退读取旧 `~/.config/duplex-voice/config.json`（冒出幽灵 `t3-code` 报错），`next_action` 甚至引导 Agent 在仓库根 `init .`。<br>**P0-8**：`init --coordinator ollama` 清空 `base_url`/`provider`，`probe` 立刻报错索要 `OPENAI_API_KEY` 连向 `api.openai.com`。<br>**P1-2**：`config.json` 一旦非法（如 `tts_speed: 0.5` 或误写明文 Key），`init . --force` 也会在加载阶段先失败退出码 2，形成恢复死胡同。<br>**P1-10**：`discover` 探测 `claude`/`ANTHROPIC_API_KEY` 却无内置插件，写好 `ANTHROPIC_API_KEY` 仍被判“未检测到 Key”。 |
| **理想态** | `afterslowly` 全局可用；`init ~/my-afterslowly` 自动写入实例指针 `~/.config/afterslowly/active-instance`、`--coordinator ollama` 自动填充 `http://127.0.0.1:11434/v1`、`--force` 可无条件覆盖损坏配置、`doctor --json` 明确给出下一条可执行命令。 |

### 阶段 ④：首次启动、权限与模型加载

| 维度 | 现状 / 理想态 |
| :--- | :--- |
| **用户看到什么** | 执行 `afterslowly start --daemon --json` 并打开桌面 App；macOS 首次需要授予麦克风权限，本地 MLX 首次需从 Hugging Face 下载 ~2 GB 模型权重（耗时 2–10 分钟）。 |
| **底层发生什么** | Daemon 监听 `:8765` 并按顺序加载 ASR → Jev → TTS → Agent；`DuplexVoice.app` 以 `.accessory` 无 Dock 模式启动，探测 `/health`，失败则尝试 `BackendProcessManager` 自动拉起，同时尝试建立 `WS /ws/duplex`。 |
| **当前真实断点** | **P0-3**：App 找不到 `~/my-afterslowly`，退回仓库根拉起后先耗时下完 3 个 MLX 模型才因无 Key 崩溃；且 1 秒后 `markOfflineIfNotStarting()` 把 `.error` 覆写回 `.disconnected`。<br>**P0-4**：`.disconnected` 在菜单栏显示与 `.ready` 完全相同的正常图标与文案。<br>**P0-5**：任何加载失败都触发 WS 0.75s 死循环重连 + 弹窗风暴，且 `/health` 缺失单槽位错误导致 4 个引擎全标 `✕ 异常`。<br>**P0-6**：2 GB 下载期间右侧屏幕全黑、菜单栏无进度、按 `⌥Space` 假装进入聆听却静默丢帧；CLI `start --daemon` 默认 30s 必超时。<br>**P0-7**：无 Dock + 默认静音待机 = 屏幕 0 像素，2s 提示一闪而过，再次双击 App 毫无反应。<br>**P1-1 / P1-3 / P1-6**：中文 `"Duplex Voice 需要访问麦克风"` 弹窗、ad-hoc 重编 TCC 重置、`RUNTIME_LOAD_ERROR` 残留僵尸进程占用端口。 |
| **理想态** | `AfterSlowly.app` 优先复用 `:8765`，否则读 `~/.config/afterslowly/active-instance` 拉起；加载期右侧显示极简微光进度（如 `加载语音模型 1/3 ASR…`），未就绪时按 `⌥Space` 明确提示；离线/报错在菜单栏显示红色警示并附直达修复项；再次打开 App 弹出菜单栏面板。 |

### 阶段 ⑤：第一次开口说话（Aha Moment & 异常处理）

| 维度 | 现状 / 理想态 |
| :--- | :--- |
| **用户看到什么** | 用户按下 `⌥Space` 开始说话，屏幕右侧泛起光波与两行同步字幕；说完停顿听到回复，可随时插话打断；或遇到静默、网络断开、API Key 无效、外放回声等异常。 |
| **底层发生什么** | 16 kHz PCM 经硬件 `VoiceProcessingIO` AEC 上行 WS → Jev 160ms 判定句尾/打断 → ASR → `VoiceAgentMiddleware` + Coordinator → TTS 24 kHz 分句下行声画同步播放。 |
| **当前真实断点** | **P1-4**：助手正在播报时按 `⌥Space` 静音只关麦不断播，用户无法语音打断也关不掉声音（只能 `⌥⇧R` 清空历史或退出）。<br>**P1-5**：`[SILENT]` / 空转写原因被客户端忽略，光波突然消失变死寂；用户转写从不渲染；浅色壁纸下 2.5px 珍珠光丝几乎不可见。<br>**P1-6**：麦克风拒权 4s 后无痕消失且菜单无“打开系统设置”按钮；“系统回声消除”开关首点必因同步检查失败自动取消勾选。<br>**P1-7**：AirPods/蓝牙耳机被无条件 VPIO 降级为 16 kHz 单声道通话音质并压低系统音量；VPIO 失败无告警导致外放回声自打断。<br>**P1-8**：无效 Key 直到第 1 句才吐出 300 字 JSON 报错 3.5s 后消失；LAN Worker 掉线每 160ms 刷 1 次 toast（约 6 次/秒）。<br>**P1-9**：`⌥Space` 冲突无告警；“快捷键待机”既不自动回待机又持久化开麦态，与“全时开麦”几乎无异。 |
| **理想态** | 首次就绪后清晰提示“按 `⌥Space` 开口，随时插话打断”；播报中按 `⌥Space` 立刻停播并发送取消；`[SILENT]` / 未听清给 1.2s 轻提示；权限拒绝、Key 无效、LAN Worker 掉线在菜单栏顶部常驻清晰可读原因与一键跳转。 |

### 阶段 ⑥：Day 2 持续“养”它与框架升级

| 维度 | 现状 / 理想态 |
| :--- | :--- |
| **用户看到什么** | 用户让自己的 AI Agent 在 `~/my-afterslowly/` 里“把语速调慢、回复再简短一点”、“接入本地 Ollama / Claude / 自定义 Worker”，或数周后升级 `afterslowly` 新版本。 |
| **底层发生什么** | Agent 阅读实例目录内的 `AGENTS.md`，修改 `config.json` 或新增 `connectors/*.py`，执行 `probe` / `doctor` 验证并重启守护进程。 |
| **当前真实断点** | **P0-2**：实例内按 `AGENTS.md` 执行裸 `afterslowly` 或 `./scripts/run_desktop.sh` 均 Exit 127。<br>**P0-9**：按 README 照抄 `EchoCoordinator` 跑 `probe` 必挂 P4（`MULTI_TURN_RECALL_FAILED`）；按 `AGENTS.md` 用 `probe` 验 `WorkerBackend` 必挂（`has no attribute 'start'`）。<br>**P1-10**：`AGENTS.md` 没写 `DialogueAgent`/`WorkerBackend` 最小方法签名（特别是 `self._loaded = True`），盲 Agent 不翻框架源码几乎无法一次写对。<br>**P1-11**：`AGENTS.md`/`guide` 未说明 `tts_speed` 范围、`coordinator_agent.extra.*` 键及 `extra.system_prompt` 会清空内置语音提示词的风险；写错层级（如 `coordinator_agent.system_prompt_append`）或写 `tts_voice` 会被 `doctor` 静默忽略并报 `ok: true`。<br>**P2-2**：`AGENTS.md` 要求重启 daemon，却没有 `afterslowly restart --json`。 |
| **理想态** | 一页自包含 `AGENTS.md`（≤ 45 行）覆盖调参白名单、Connector 4 行签名与全局 CLI 闭环；未知配置键由 `doctor` 给出明确 warning；`uv tool upgrade afterslowly` 无损升级框架，用户空间 `~/my-afterslowly/` 零侵入演进。 |

---

## 2. 真实断点分级清单（去重合并 · 共 28 项）

### P0 — 必断 / 信任崩塌（11 项）

| 编号 | 断点现象 | 实测证据（代码位置 / CLI 实跑） | 最小修复方案（`pi` 极简） |
| :--- | :--- | :--- | :--- |
| **P0-1** | **包名契约冲突，脚手架生成的 `pyproject.toml` 彻底不可安装** | `pyproject.toml:2` 为 `name = "duplex-voice-demo"`，而 `afterslowly/runtime/cli.py:245-256,781`、`afterslowly/runtime/probe.py:258`、`README.md:82` 均声明 `afterslowly[mlx]`。实跑 `cd /tmp/ux-sim-inst && uv sync --dry-run` → Exit `1`（`no versions of afterslowly[mlx]`）；即便手加 `[tool.uv.sources]` 指向本地仓库仍 Exit `1`（`Package metadata name 'duplex-voice-demo' does not match given name 'afterslowly'`）。 | 将 `pyproject.toml:2` 改为 `name = "afterslowly"`；在发布 PyPI 前，`init` 生成的 `pyproject.toml` 仅放用户自定义 connector 依赖（或在可编辑/git 安装态附带有效 source 注释），CLI 提示统一用 `uv tool install`。 |
| **P0-2** | **CWD / `PATH` 死锁与 Onboarding 路径自相矛盾** | 1) `README.md:38-45` Prompt 漏 `git clone`，且 Step 4 `init ./my-afterslowly` 后 Step 5 在仓根跑 `doctor --json` → Exit `1` `CONFIG_MISSING`，静默回退旧 `~/.config/duplex-voice/config.json` 冒出幽灵 `t3-code` 错，并建议 `init .` 污染 git 仓。<br>2) `README.md:54-130` Manual 路径把 `./my-afterslowly` 建在仓内（未被 `.gitignore` 忽略），L105 先 `stop` 再在子目录跑 L129 `./scripts/run_desktop.sh`（错目录）。<br>3) `which afterslowly` 不存在；在 `/tmp/ux-sim-inst` 按 `AGENTS.md`（`cli.py:292-304,607-614,658,1586`）跑 `afterslowly` 与 `./scripts/run_desktop.sh` 均 Exit `127`。 | 推行 `uv tool install` 让 `afterslowly` 进 `$PATH`；给 `doctor`/`start`/`status`/`stop` 明确传 `--config` 或先 `cd <instance>`；未显式 `--config` 时若当前目录在 git 仓根且存在 `afterslowly/` 包源码，`next_action` 改推荐 `afterslowly init ~/my-afterslowly --json` 而非 `init .`；`AGENTS.md` 移除仓库相对路径 `./scripts/run_desktop.sh`。 |
| **P0-3** | **桌面端自动拉起找不到用户空间实例，且 1 秒内静默吞掉启动错误** | `BackendProcessManager.swift:217-235` 仅认 `DUPLEX_INSTANCE_DIR`、旧 `<repo>/.duplex-voice/config.json` 或 `<repo>` 根，从不查找 `~/my-afterslowly` 或 `./my-afterslowly`；回退到 `<repo>` 根拉起后，`server.py:285-288` 仍先串行下载/加载完 3 个 MLX 模型才在 Agent 阶段因缺 Key 失败；且 `BackendProcessManager.swift:150-157,169,204,326` 在设完 `.error(...)` 1 秒后被 `pollHealthOnce()` → `markOfflineIfNotStarting()` 覆写回 `.disconnected`。 | 1) `afterslowly init` 写入单行路径到 `~/.config/afterslowly/active-instance`，`BackendProcessManager` 按 `DUPLEX_INSTANCE_DIR` → UserDefaults 手选路径 → `active-instance` 依次解析。<br>2) `server.py` 启动前先做 1ms 配置/Key 预检再加载 MLX。<br>3) `markOfflineIfNotStarting()` 绝不覆盖已有 `.error` 状态，仅当本次拉起成功或用户点击重试时清除。 |
| **P0-4** | **后端离线在菜单栏呈现 100%“正常”状态（黑洞假象）** | `MenuBarController.swift:55-82` 将 `case .disconnected, .ready:` 合并为同一个单色 `waveform`/`mic.slash` 图标与 `"全时聆听待命"`/`"静音待机"` 提示；`LiveDuplexSessionController.swift:629-645` 的 `handleWebSocketClosed()` 无任何 toast 提示。叠加 P0-3，后端挂掉后用户完全以为系统正常，对着空气说话。 | 将 `.disconnected` 从 `.ready` 拆出：菜单栏切换为带警示点/断开图标（如 `exclamationmark.circle` 或 `waveform.slash` + 橙/红 tint），tooltip 明确显示 `"后端未连接"`，断连时弹一次 3s 轻提示（节流去重）。 |
| **P0-5** | **任意后端加载失败引发 0.75s 无限 WS 重连风暴 + `/health` 诊断死胡同** | `server.py:395,412-418` 先接受 WS 再 `ensure_loaded()` 失败发 `BACKEND_LOAD_FAILED`（"Check GET /health."）并关连；`LiveDuplexSessionController.swift:590-615,743-746` 因 `open()` 成功将 `attempt` 归零，使退避永远卡死在 **0.75s**，无限刷 toast 并锤击 `ensure_loaded()`；同时 `server.py:193-194,208-216` 的 `GET /health` 漏掉 `st.error` 与分槽位状态，导致 `MenuBarController.swift:238-262` 把 4 个槽位全标 `✕ 异常`。 | 1) `LiveDuplexSessionController` 仅在收到 `session(ready: true)` 或稳定建连 >5s 后才重置 `attempt`，且遇到 `BACKEND_LOAD_FAILED` 直接退避至 5s→15s→30s 上限。<br>2) `GET /health` 补充最小字段 `error: str \| null` 与 `model_status: {asr, turn_detector, tts, agent}`（`loading\|ready\|error`），菜单栏直接展示失败槽位与原因。 |
| **P0-6** | **首次 ~2 GB MLX 下载无进度感知、按 `⌥Space` 静默丢帧且 CLI 默认 30s 超时** | `RightEdgeOverlayView.swift` 不读取 `store.backendPhase`；下载期右侧全黑、菜单栏 4 槽全冻在 `◐ 加载中…`；此时按 `⌥Space`，`CompanionStore.swift:273-283` 乐观弹 `"随时聆听中"` 并开麦（橙点 + 珍珠光丝），但 `LiveDuplexSessionController.swift:551-552` 因 `isSessionReady == false` 静默丢弃全部音频帧；`cli.py:1978` `start --daemon` 默认 `--timeout 30.0` 在首次下载必报 `START_TIMEOUT`。 | 1) 右侧边缘复用 `RightEdgeTaskWhisperView` 羽化微光位，在 `phase == .loading` 显示单行进度（如 `首次加载语音模型 · ASR 1/3…`）。<br>2) 未 `ready` 时按 `⌥Space` 拒绝开麦并提示 `"模型加载中，请稍候"`。<br>3) `start --daemon` 对本地 MLX 首次未命中缓存时给出更长默认超时（如 `180s`）或在 `START_TIMEOUT` 明确提示“仍在后台下载模型，请看 `logs/runtime.log` 或 `afterslowly status --json`”。 |
| **P0-7** | **首次打开桌面 App “零存在感”且二次打开无响应** | `Info.plist:25-26` (`LSUIElement=true`) + `main.swift:9` (`.accessory`) 隐藏 Dock 与 `Cmd+Tab`；默认 `hotkeyStandby` → `isMicActive = false` → `RightEdgeOverlayView.swift:21-31` 渲染 0 像素；仅在鼠标所在屏右下角闪 2s `AppCoordinator.swift:113` 胶囊提示；未实现 `applicationShouldHandleReopen`，再点 App 图标零反应；`scripts/run_desktop.sh:11` 的 `open` 不会重启已被 `build_macos_app.sh:23` 覆盖重编的旧进程。 | 1) 实现 `applicationShouldHandleReopen`：再次打开 App 时弹出菜单栏菜单或显示状态轻提示。<br>2) 首次启动（UserDefaults 标记未完成首句）保持一条极简右侧羽化提示 `"After Slowly 已就绪 · 按 ⌥Space 开口"` 直至用户首次按下 `⌥Space`。<br>3) `run_desktop.sh` 启动前 `pkill -x AfterSlowly \|\| true` 确保加载新包。 |
| **P0-8** | **`init --coordinator ollama` 静默路由到 OpenAI 云端** | `afterslowly/runtime/cli.py:1134-1151,1207-1230` 将 `ollama` 规范化为 `openai-compatible` 但清空 `provider`/`base_url`/`api_key_env`。实跑 `init /tmp/ux-sim-ollama --coordinator ollama --coordinator-model qwen2.5:7b --json` 后 `probe --json` 立即 Exit `1`：`AUTH_REQUIRED: API key environment variable 'OPENAI_API_KEY' is not set for remote endpoint 'https://api.openai.com/v1'`（`openai_compat.py:40,313`）。 | 在 `init` 预设表中为 `ollama`（`http://127.0.0.1:11434/v1`，`api_key_env: null`）、`lmstudio`（`http://127.0.0.1:1234/v1`）、`deepseek`、`openrouter` 等直接填充默认 `provider` / `base_url` / `api_key_env`，未显式覆盖时不清空。 |
| **P0-9** | **文档中的两条自定义 Connector 验证路径按字面执行全部失败** | 1) 照抄 `README.md:187-218` `EchoCoordinator` 跑 `probe --plugin connectors.echo_agent:EchoCoordinator --json` → Exit `1` `MULTI_TURN_RECALL_FAILED`（P4 必选多轮记忆失败，P2 也告警单块输出）。<br>2) 按 `AGENTS.md:22` 与 `guide --json`（`cli.py:301,645-653,707-723`）对合法 `WorkerBackend` 跑 `afterslowly probe` → Exit `1` `AGENT_START_FAILED: 'DummyWorker' object has no attribute 'start'`（`probe` 硬编码 `kind="agent"`）。 | 1) README 的 `EchoCoordinator` 增加 3 行 `self._history: list[str]` 最小记忆与分句 yield，确保按字面复制 100% 通过 P1–P4。<br>2) 给 `afterslowly probe` 增加 `--kind worker`（或自动识别 `issubclass(cls, WorkerBackend)` 跑最小 `submit`/`updates`/`cancel` 冒烟），同步修正 `AGENTS.md` / `guide`。 |
| **P0-10** | **GitHub 首屏像内部重构备忘录，且 Hero 图过时自相矛盾** | `README.md:1-28` 首屏堆砌未定义术语（`Ambient ADE`、`pi radical minimalism`、`4 irreducible modules`、`JevBackend`、`server.py (497 LOC)`）；`docs/hero-afterslowly.png` 左侧目录显示已删 `backend/core/duplex_engine.py`，终端显示不存在的 `$ duplex serve --coordinator t3-code` 与已删 `campplus-onnx`，全中文静音字幕、缺失右上任务微光，且语音产品无音频/视频链接。 | 重写 `README.md:1-65`：1 句白话价值主张 → 真机截图 + 15s 语音打断演示视频链接 → 4 行准入门槛 → 唯一最短安装路径；将 4 模块架构与线协议移到 Quick Start 下方；用真实 v3 桌面端重拍 `docs/hero-afterslowly.png`。 |
| **P0-11** | **缺失前置准入门槛、平台边界与权限告知** | `README.md` / `CONTRIBUTING.md` 从未声明：`macOS 14+`（`macos/Package.swift:7`, `Info.plist:24`）、`Swift 6.0 / Xcode 16 CLT`（`macos/Package.swift:1`）、`Python >=3.11,<3.13`（排除 3.13，`pyproject.toml:7`）、`~2 GB` Hugging Face 首次下载（仅藏在 `README.md:57` 注释）、`~5 GB` 内存（藏在 `README.md:148`）、`Microphone` 与可选 `Screen Recording` 权限（`README.md:135` 只宣传零辅助功能权限）；`README.md:60` “非 Apple Silicon 瘦客户端”未告知无内置本地语音后端且无 Linux/Windows/Web UI。 | 在 README 首屏顶部增加 4 行硬门槛表格：**系统与硬件**（macOS 14+ Apple Silicon；Intel/非 Mac 仅支持连局域网 Apple Silicon Worker 且暂无非 macOS 桌面外壳）、**磁盘与内存**（首次 ~2 GB 模型 / ~5 GB RAM；瘦客户端 ~110 MB）、**LLM 必需**（任意 OpenAI-compatible Key 或本地 Ollama）、**系统权限**（麦克风必需；外放抗回声可选录屏权限）。 |

---

### P1 — 高摩擦 / 易卡死循环（12 项）

| 编号 | 断点现象 | 实测证据（代码位置 / CLI 实跑） | 最小修复方案（`pi` 极简） |
| :--- | :--- | :--- | :--- |
| **P1-1** | **全链路 5 重命名与中英界面割裂** | 品牌 `After Slowly`（`README.md:1`）、CLI `afterslowly` / `duplex`（`pyproject.toml:42-43`）、包名 `duplex-voice-demo`（`pyproject.toml:2`）、36 个 `DUPLEX_*` 环境变量（`.env.example:10-90`）、macOS 包与弹窗 `DuplexVoice.app` / `"Duplex Voice 需要访问麦克风..."`（`Info.plist:8,12,16,30`, `scripts/build_macos_app.sh:7-8`）；菜单栏 100% 硬编码中文（`MenuBarController.swift:112-203`）与英文 README/CLI/服务端错误割裂。 | 统一用户可见品牌为 `After Slowly` / `AfterSlowly.app`（`Info.plist` 设英文默认 + `zh-Hans.lproj` 本地化权限文案）；环境变量保留 `DUPLEX_*` 兼容读取但文档主推 `AFTERSLOWLY_*`；桌面 UI 逐步抽为 EN/ZH 双语字符串表。 |
| **P1-2** | **`INVALID_CONFIG` 修复死锁——连 `init --force` 也无法自救** | `afterslowly/runtime/cli.py:972,991,2135`。实跑：往 `config.json` 写入 `tts_speed: 0.5` 或明文 `api_key` 后，`doctor` 返 Exit `1`（违背 `guide` 的 Exit `2` schema 契约）、`start` 返 Exit `2`，两者均建议 `re-run afterslowly init . --json`；但实跑 `init . --json` 与 `init . --force --json` 全部 Exit `2`（因 `cli.py:991` 在检查 `args.force` 前先执行 `strict=True` 加载）。 | `init` 在 `args.force` 为真时跳过现有损坏 `config.json` 的严格加载（先备份 `config.json.bak` 再重写干净配置）；`doctor` 遇到配置 Schema 错统一返回 Exit `2`。 |
| **P1-3** | **`start --daemon` 失败残留僵尸进程 + `status` 冲突指引 + 日志截断真相** | `afterslowly/runtime/cli.py:1513-1543,1716-1724`。实跑 `--port 18765` 缺 `OPENAI_API_KEY`：`start --daemon` 返 Exit `1` `RUNTIME_LOAD_ERROR`，但 PID 仍存活占着 `:18765` 与 `runtime.pid`；`reason` 只取 `log[-400:]`（全是语音 `Loaded` 和 `GET /health 200`，真正 Agent traceback 被截断）；此时 `status --json` 显示 `running: true, phase: "error"` 却给出 `next_action: "Run afterslowly start --daemon --json"` → 立刻撞 `ALREADY_RUNNING`。 | `start --daemon` 监测到 `phase == "error"` 时自动 `SIGTERM` 清理子进程并删 PID 文件；直接从 `GET /health` 的 `error` 字段（配合 P0-5）填充 `reason`；`status` 见到 `running && phase == "error"` 时 `next_action` 改为 `afterslowly stop --json && afterslowly doctor --json`。 |
| **P1-4** | **播报中按 `⌥Space` 静音无法停止助手说话** | `CompanionStore.swift:273-283`、`DuplexAudioEngine.swift:565-574`。按 `⌥Space` 静音后右侧光波消失、麦克风关闭，但 `stopMicCapture()` 不清空播放队列也不发取消，助手继续外放说话且用户已闭麦无法语音打断，只能 `⌥⇧R`（清空对话历史！）或退出。 | 静音切入时若 `duplexState == .speaking` 或播放队列非空，立即调用本地 `stopPlayback()` 递增 `generation`，并向服务端发送控制取消（或轻量 `cancel` 语义，不清空历史）。 |
| **P1-5** | **`[SILENT]` / 空转写 / 低音量造成“空气死寂”零反馈** | `DuplexProtocol.swift:321` 已解码 `StateEventPayload.reason`（`"silent"`, `"empty_transcript"`），但 `LiveDuplexSessionController.swift:792-797` 直接丢弃；`CompanionStore.swift:118-119` 存了用户转写却从未渲染；`LiveDuplexSessionController.swift:552` 在服务端确认 `listening` 前 `wantsEnergy == false`；`RightEdgeOverlayView.swift:281-303` 待机光丝仅 2.5px、16–30% 白色透明度，浅色壁纸近乎不可见。 | 收到 `reason == "silent"` / `"empty_transcript"` 时在右侧微光位显示 1.2s 轻语（如 `"未听清"` / `"已保持静默"`）；开麦后即允许本地低频采集能量驱动边缘呼吸，确保麦克风有声必有反馈；给待机光丝加极淡暗影描边保证浅色壁纸可见性。 |
| **P1-6** | **麦克风拒权死胡同、Ad-hoc TCC 重置与“系统回声消除”首点必败** | 1) `build_macos_app.sh:51-67` 默认 `codesign --sign -` 每次重编重置麦克风权限（`create_local_signing_cert.sh` 仅印在编译 stdout）；缺 `CFBundleIconFile` 导致弹窗空白图标。<br>2) `CompanionStore.swift:273-283,411-419` 首次 `⌥Space` 先闪 `"随时聆听中"` 再弹权限，拒绝后 4s 消失、菜单栏无 `"打开系统设置 → 麦克风"` 按钮（`.accessory` 致 `didBecomeActiveNotification` 不易触发）。<br>3) `SystemAudioEchoCanceller.swift:263-270` + `AppCoordinator.swift:154-160` 调异步 `CGRequestScreenCaptureAccess()` 后同步查 `CGPreflightScreenCaptureAccess()`，首点必返 `false` 立即取消勾选并报错，且 `Info.plist` 缺 `NSScreenCaptureUsageDescription`、无重启生效提示。 | 1) 拒权后菜单栏顶部常驻 `"⚠ 麦克风未授权 → 打开系统设置"`（跳 `x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone`），先查权限再改 UI 态。<br>2) 系统 AEC 开关首点后改为异步等待/引导文案 `"请在系统设置勾选录屏权限后重启 After Slowly"`，补齐 `NSScreenCaptureUsageDescription` 与 `.icns` 图标。<br>3) 分发预编译签名包彻底消灭开发者 ad-hoc TCC 重置。 |
| **P1-7** | **无条件硬件 AEC（`VoiceProcessingIO`）副作用与静默降级** | `DuplexAudioEngine.swift:681-725` 无条件 `setVoiceProcessingEnabled(true)`，导致 AirPods/蓝牙耳机强制掉至 16 kHz 单声道 HFP 并持续压低系统音乐/视频音量；若 VPIO 启用失败或播报中取消静音，AEC 静默变 `false` 无任何告警，配合 `config.example.json:37,42` 的激进打断参数（`barge_in_confirm_steps: 1`, `barge_in_grace_ms: 100`）引发外放回声自打断循环。 | 菜单栏新增单一开关 `"耳机模式（关闭硬件回声消除，保留高音质）"`（检测到蓝牙耳机可轻提示）；VPIO 启动失败时在菜单栏音频项标 `"⚠ 硬件 AEC 不可用（建议戴耳机）"`。 |
| **P1-8** | **运行时报错 UX 原始、瞬逝且风暴化（无效 Key / Worker 掉线）** | `openai_compat.py:310-319,438-447` 仅检查 Key 非空，第 1 轮才抛出 300 字原始 JSON `[AGENT_STREAM_ERROR]`，塞进 `RightEdgeOverlayView.swift:478-506` 12pt toast 3.5 秒后消失，`MenuBarController` 在 `recoverable == true` 时不展示 `lastErrorMessage`；LAN Worker 掉线时 `duplex_engine.py:775-777` 每 160ms 音频帧抛一次 `AUDIO_LOOP_ERROR`（~6 次/秒刷屏）且不含目标 URL。 | 1) 服务端将 401/403/429/连接失败压缩为 1 行人类可读消息 + 原始错误码，并对同类 `AUDIO_LOOP_ERROR` 做 5 秒节流且附带 `remote_url`。<br>2) 客户端菜单栏顶部常驻显示最近一次错误（带复制/清空），右侧 toast 截断到 ≤ 2 行。 |
| **P1-9** | **`⌥Space` 热键静默冲突 + 两种待机模式语义混乱** | `GlobalHotkeyManager.swift:47,65-79` 注册 `⌥Space`（易与 Spotlight/Raycast/IME 冲突）失败时静默吞错、无告警无换键；`CompanionStore.swift:34-45,209-220,258-265` 中 `"静音待机 · 快捷键唤醒"` 从不自动回到静音待机，且持久化 `micActive = true`，甚至产生矛盾文案 `"全时聆听待命 (快捷键待机)"`（`MenuBarController.swift:76`）。 | 热键注册失败时在菜单栏明确标 `"⚠ 快捷键 ⌥Space 已被占用"` 并提供 2–3 个零界面预设（如 `⌥Space` / `⌃⌥Space` / `⌥A`）；简化待机模型为清晰二选一：**开机默认静音（按热键开/关麦）** vs **开机自动开麦（全时聆听）**，消除误导性双重标签。 |
| **P1-10** | **LLM / Worker 预期陷阱、`discover` 误导与 `AGENTS.md` 缺 Connector 契约** | `.env.example:45-46` 在 OpenAI-Compatible 下误列 `ANTHROPIC_API_KEY`/`GEMINI_API_KEY` 且混放 3 套 URL/模型变量；`probe.py:50-68,265-333` 探测 `claude`/`codex`/`t3`/`agy` 与 `ANTHROPIC_API_KEY` 却无内置插件——实测 `.env` 只设 `ANTHROPIC_API_KEY` 时 `discover` 仍推荐 `OPENAI_API_KEY` 并谎称 `"No local LLM server or API key env var detected."`；`AGENTS.md`（`cli.py:280-309`）未说明 `openai-compatible` 不支持 Anthropic Messages 协议，也未给 `DialogueAgent`（须设 `self._loaded = True`、`chat_stream`、`reset_history`）与 `WorkerBackend`（`submit`/`cancel`/`updates`）签名。 | 1) `discover --json` 区分 `supported_builtin_keys` 与 `detected_external_keys`（检测到 `ANTHROPIC_API_KEY` 时明确提示“需通过自定义 Connector 或 OpenAI 兼容网关使用”），清理 `.env.example` 冲突项。<br>2) 将 `AGENTS.md` 扩充至 ≤ 45 行，内嵌 4 行 `DialogueAgent` 与 4 行 `WorkerBackend` 最小方法签名及 `self._loaded = True` 要点。 |
| **P1-11** | **Day-2 调参文档缺失 + 未知/错位配置键静默丢弃** | `cli.py:280-309` 未记录 `tts_speed [0.6, 2.0]` 与 `coordinator_agent.extra` 可用键（`system_prompt_append`/`temperature`/`max_tokens`/`timeout_s`/`extra_headers`），也未警告 `extra.system_prompt` 会覆写全部内置语音/`[SILENT]`/4 工具提示词（`middleware.py:236-241`）；实测写入 `coordinator_agent.system_prompt_append`（漏 `.extra.`）与顶层 `tts_voice: "serena"` 后，`doctor --skip-probe --json` 返回 `ok: true` 却全部静默丢弃（`config.py:313-423,527` 用 `extra="ignore"` 且未从 `config.json` 加载 `tts_voice` 等项）。 | 1) `doctor --json` 检测 `config.json` 中未知键或被忽略的顶层键，在 `warnings` 中逐条点名并给出正确路径（如 `Move coordinator_agent.system_prompt_append -> coordinator_agent.extra.system_prompt_append`）。<br>2) `AGENTS.md` 增加 5 行“常用调参表”并醒目标注：调风格用 `extra.system_prompt_append`，勿覆盖 `extra.system_prompt`。 |
| **P1-12** | **安装完成到“开口第一句”缺 10 秒交接，且仓根与实例目录职责重叠** | `README.md:32-130` 装完运行后戛然而止，未告知“无 Dock 图标 → 看右上角菜单栏 → 等首次模型加载 → 按 `⌥Space` 开口并试着插话打断”；同时仓根放 `config.example.json`/`.env.example`，`init` 又建 `my-afterslowly/{pyproject.toml,config.json,.env}`，新手看不懂为何两头都有配置。 | README 在安装命令后紧跟 4 行 **“你的前 30 秒”**；“零 Clone”模式下用户不再接触仓根文件，`config.example.json`/`.env.example` 移入 `docs/examples/` 或标明仅供源码贡献者参考。 |

---

### P2 — 体验打磨与工程卫生（5 项）

| 编号 | 断点现象 | 实测证据（代码位置 / 实跑） | 最小修复方案（`pi` 极简） |
| :--- | :--- | :--- | :--- |
| **P2-1** | **`.env` 与 `config.json` 文件权限倒置** | `afterslowly init` 生成含密钥的 `.env` 权限为 `0644`（全局可读），而不含密钥的 `config.json` 却是 `0600`。 | 互换或修正：`init` 创建 `.env` 时 `os.chmod(env_path, 0o600)`，`config.json` 保持 `0644`（或两者皆 `0600` 但 `.env` 必须 `0600`）。 |
| **P2-2** | **CLI 运维小毛刺（缺 `restart`、不记非默认端口、`next_action` 偏差）** | `AGENTS.md:21` 写“restart the daemon”却无 `afterslowly restart --json`；缺 Key 时 `doctor --json` 的 `next_action` 写 `probe` 而非 `doctor`；`status --json` 不从 `logs/runtime.pid`（或旁路端口记录）读取非默认 `--port`；`scripts/run_server.sh` 与 `afterslowly start` 功能重复。 | 新增薄命令 `afterslowly restart [--daemon] [--json]`（即 `stop` + `start`）；`runtime.pid` 同级记端口或写入 `pid:port`；统一 `doctor` 修复建议回指 `doctor --json`；删除或标注废弃 `scripts/run_server.sh`。 |
| **P2-3** | **Swift 6 构建门槛无预检、默认 Debug 包与缺本地网络权限声明** | `macos/Package.swift:1` 要求 Swift 6.0 / Xcode 16 CLT 却无前置版本检查（macOS 14 + Xcode 15 CLT 报晦涩编译错）；`scripts/run_desktop.sh:5` 默认 `debug` 构建；`macos/Resources/Info.plist` 缺少 `NSLocalNetworkUsageDescription`（影响 macOS 15 局域网瘦客户端模式）。 | `build_macos_app.sh` 顶部加 3 行 `swift --version` >= 6.0 检查；`run_desktop.sh` 默认 `release`；`Info.plist` 补 `NSLocalNetworkUsageDescription`。 |
| **P2-4** | **菜单栏开发残留、重复拉起与交互细节缺陷** | `MenuBarController.swift:112-203,313-329`：开发测试项 `"视觉效果预览"` 占主菜单、CLI 拉起 daemon 时 `"查看后端日志"` 消失、暴露 `"等待 WS"`/`"Turn Detector"` 术语；`BackendProcessManager.swift:90-107,116-119`：点击刷新会盲目重复拉起进程、`shutdownIfManaged` 用 `Thread.sleep` 阻塞 `@MainActor`；`CompanionStore.swift:201,221` 默认语速 `1.5` 不在预设列表；`RightEdgeOverlayPanel.swift:106-113` 多屏不随活动屏切；`RightEdgeOverlayView.swift:457` 长字幕 3 行硬截断。 | 仅在 `#if DEBUG` 显示 `"视觉效果预览"`；日志入口支持回退打开 `<active-instance>/logs/runtime.log`；点击重连前先探 `/health` 避免重复拉起；将 `1.5` 加入预设（或对齐配置默认 `1.2`）；多屏在 `⌥Space` 唤醒时贴合当前鼠标所在屏。 |
| **P2-5** | **README 概念留白与仓库历史残留** | `README.md:3,99,113,208`、`CONTRIBUTING.md:143` 反复提 `P1–P8` 却从不解释；`Coordinator` vs `Worker` 无 1 句白话定义；`"养"` 无具体 Day-2 示例；仓库根遗留 `.duplex-voice/` 及 `.gitignore:39-44` 旧项（`duplex-voice-*`, `t3-session.json`, `acp-session.json`）。 | README 术语首次出现时用括号 10 字解释（如 `Coordinator 负责实时语音对话，Worker 负责后台长任务`）；补 2 条真实 Day-2 对话指令示例；清理 `.gitignore` 过时条目。 |

---

## 3. 面向真实用户的“零 Clone”标准分发与首次引导蓝图

核心原则：**普通用户只维护一个极简用户空间目录 `~/my-afterslowly/`，永远不需要 `git clone` 仓库，也不需要装 Xcode 编译 Swift。**

```mermaid
flowchart LR
    R["GitHub README\n1 句白话 + 15s 演示 + 4 行门槛"]
    I1["1. 装 CLI\nuv tool install afterslowly"]
    I2["2. 装桌面外壳\nAfterSlowly.app (Release / Cask)"]
    U["3. 初始化实例目录\n~/my-afterslowly/ (8 项纯文本)"]
    P["极简实例指针 (1 行文本)\n~/.config/afterslowly/active-instance"]
    D["4. 启动守护进程\nafterslowly start --daemon (:8765)"]
    A["5. 首次开口 Aha\n右侧加载微光 -> ⌥Space -> 开口与打断"]

    R --> I1
    R --> I2
    I1 -->|"afterslowly init ~/my-afterslowly"| U
    U -->|"自动写入路径"| P
    U -->|"doctor 全绿后启动"| D
    I2 -->|"优先连 :8765\n否则读指针拉起"| P
    I2 <-->|"GET /health + WS /ws/duplex"| D
    D --> A
    I2 --> A
```

### 3.1 分发体系设计（不造轮子，分两步落地）

1. **CLI 分发（`afterslowly` 进入全局 `$PATH`）**：
   - **立即可落地（改 `pyproject.toml:2` `name = "afterslowly"` 即生效）**：因为 `pyproject.toml:28` 当前依赖 git 直链 `mlx-qwen-audio-jev @ git+https://...`（PyPI 禁止 PEP 508 direct URL 依赖），先通过 `uv tool install` 直接从 GitHub Tag 安装：
     ```bash
     # Apple Silicon 本地语音栈（~2 GB 模型在首次启动下载）
     uv tool install --python 3.12 "afterslowly[mlx] @ git+https://github.com/tuoxiansp/afterslowly.git@v0.2.0"

     # 或连接局域网 Apple Silicon Worker 的瘦客户端（~110 MB RAM）
     uv tool install --python 3.12 "afterslowly @ git+https://github.com/tuoxiansp/afterslowly.git@v0.2.0"
     ```
   - **第二步（PyPI 正式版）**：将 `mlx-qwen-audio-jev` 发包至 PyPI（或内置精简权重加载器）后，缩短为一行 `uv tool install --python 3.12 "afterslowly[mlx]"`；升级即 `uv tool upgrade afterslowly`，对 `~/my-afterslowly/` 零影响。
2. **macOS 原生外壳分发（`AfterSlowly.app` 零编译）**：
   - GitHub Actions `macos-15`（Apple Silicon）在打 Tag 时自动 `swift build -c release` 打包 `AfterSlowly.app`（含正式 `.icns` 图标与英文/中文 `Info.plist`），发布 GitHub Release `.zip`/`.dmg` + 15 行 Homebrew Cask（`brew install --cask afterslowly`）。
   - 若具备 Apple Developer ID 证书则完成公证（彻底消灭 Gatekeeper 拦截与 TCC 重置）；开源早期无证书时，在 Release 说明给一行透明的 `xattr -dr com.apple.quarantine /Applications/AfterSlowly.app`，并提醒切勿用 ad-hoc 反复重编。
3. **CLI 与 App 的极简桥梁（1 行文件，零控制面守护进程）**：
   - `afterslowly init <dir>` 自动将绝对路径写入 `~/.config/afterslowly/active-instance`（纯单行文本，例如 `/Users/alice/my-afterslowly`）。
   - `AfterSlowly.app` 启动链路：
     1. 探测 `http://127.0.0.1:8765/health`（若 CLI daemon 已跑，直接复用，**零拉起**）；
     2. 未运行则读 `DUPLEX_INSTANCE_DIR` → UserDefaults 手选目录 → `~/.config/afterslowly/active-instance`；
     3. 定位 `~/.local/bin/afterslowly`（`uv tool` 默认位置）或 `$PATH` 中的 `afterslowly`，在该实例目录下拉起 `afterslowly start`；
     4. 若指针不存在，菜单栏红点提示 `"未初始化实例 · 点击查看 30 秒初始化命令"`（不造 GUI 表单向导）。

### 3.2 极简 Agent Bootstrap Prompt 草案（可直接替换 README）

用户在**任意目录**把以下 6 行直接发给 Claude Code / Codex / Cursor / T3 Code / Antigravity（零 `git clone`，无相对路径陷阱）：

```text
Set up After Slowly for me in ~/my-afterslowly:
1. Check prerequisites (Apple Silicon macOS 14+, Python 3.11/3.12, `uv`). Install the CLI globally into PATH with `uv tool install --python 3.12 "afterslowly[mlx] @ git+https://github.com/tuoxiansp/afterslowly.git"` (omit `[mlx]` only if I am connecting to a LAN Apple Silicon speech worker).
2. Run `afterslowly guide --json` and `afterslowly discover --json`.
3. Ask me in 3 short lines to confirm: LLM provider/model (e.g. OpenAI, Ollama, DeepSeek), optional LAN speech worker URL, and confirm `~/my-afterslowly` as my instance directory.
4. Run `afterslowly init ~/my-afterslowly --json ...`, then tell me the exact env var to place in `~/my-afterslowly/.env` (never write secrets into `config.json`).
5. Inside `~/my-afterslowly`, run `afterslowly doctor --json` until `ok: true`, then start the runtime with `afterslowly start --daemon --timeout 180 --json` (first run downloads ~2 GB of speech models).
6. Check if `/Applications/AfterSlowly.app` is installed (if not, give me the latest GitHub Release download / `brew install --cask afterslowly` command), launch it, and remind me: no Dock icon — look at the top-right menu bar, press `⌥Space` to talk, and try interrupting mid-sentence.
```

### 3.3 首次启动到开口的最短无向导闭环（0–60 秒）

不引入任何多步弹窗向导，仅靠 4 个极简原生反馈闭合体验：
1. **启动可见**：首次打开 `AfterSlowly.app`（尚未完成第 1 句对话），屏幕右侧边缘显示常驻羽化微光单行字：
   - 若加载模型：`首次加载本地语音模型 (1/3 ASR)…`
   - 加载就绪：`After Slowly 已就绪 · 按 ⌥Space 开始说话`（用户按下首次 `⌥Space` 后自动消隐，以后永远静默贴边）
   - 再次点击 App 图标：立即展开菜单栏面板，永不“点完没反应”。
2. **权限即时闭环**：首次按 `⌥Space` 先检查麦克风权限，拒绝则在菜单栏顶部常驻一行 `"⚠ 麦克风未授权 → 打开系统设置"`。
3. **诚实状态与即时打断**：后端离线/异常 → 菜单栏变警示色并展示具体失败槽位与原因；播报中按 `⌥Space` → 立刻停播不清空历史；听到 `[SILENT]` 或空转写 → 右侧 1.2s 轻语提示。
4. **Day-2 自包含 `AGENTS.md`（≤ 45 行）**：直接给出 3 件事，让任何盲 Agent 在 `~/my-afterslowly/` 里一次成功——(a) 常用调参键（`tts_speed: 0.6–2.0`、`coordinator_agent.extra.{system_prompt_append,temperature,max_tokens}` 及勿覆写 `extra.system_prompt` 警告）；(b) `DialogueAgent`（含 `self._loaded = True`）与 `WorkerBackend` 各 4 行极简接口签名；(c) 全局 `afterslowly doctor/probe/restart --json` 闭环（零 `./scripts/` 相对路径）。

---

## 4. 高杠杆改造路线图（按 ROI 排序，总计 ~2.5 天）

坚持小步快跑、每批可独立合并验收，优先打通必断链路再打磨体验：

| 批次与工期 | 目标与解决断点 | 精确改动文件 | 预期体验变化（Before → After） |
| :--- | :--- | :--- | :--- |
| **Batch 1（0.5 天）<br>CLI 止血与 Agent 盲测零断链** | 关闭 **P0-1, P0-2, P0-8, P0-9, P1-2, P1-3, P1-10, P1-11, P2-1, P2-2** | `pyproject.toml`<br>`afterslowly/runtime/cli.py`<br>`afterslowly/runtime/probe.py`<br>`afterslowly/runtime/server.py`<br>`afterslowly/core/config.py` | 包名统一为 `afterslowly` 并支持 `uv tool install`；`init` 写 `~/.config/afterslowly/active-instance`、修 `ollama` 预设与 `--force` 自救、修 `.env` `0600`；`start --daemon` 失败清僵尸进程并增大首跑超时；`GET /health` 暴露单槽位状态与错误；`doctor` 对未知配置键出 warning；`probe` 支持 `WorkerBackend`；新增 `restart`；自包含 45 行 `AGENTS.md` 令 Day-2 一次通过。 |
| **Batch 2（0.5–1 天）<br>macOS 状态诚实化与首启加载闭环** | 关闭 **P0-3, P0-4, P0-5, P0-6, P0-7, P1-8, P2-4** | `macos/Sources/DuplexVoiceCore/Services/BackendProcessManager.swift`<br>`Services/LiveDuplexSessionController.swift`<br>`Views/MenuBarController.swift`<br>`Views/RightEdgeOverlayView.swift`<br>`AppCoordinator.swift`<br>`afterslowly/runtime/duplex_engine.py` | 桌面端自动识别 `~/my-afterslowly` 实例；绝不吞掉启动错误；离线/报错在菜单栏清晰红/橙警示且标明哪个引擎挂了；彻底消灭 0.75s 无限 WS 重连与 6 次/秒 Worker 掉线 toast 风暴；2 GB 下载期间右侧显示极简加载进度并拦下抢按 `⌥Space`；首次打开可见且重开弹菜单。 |
| **Batch 3（0.5 天）<br>首次开口手感与权限无死胡同** | 关闭 **P1-4, P1-5, P1-6, P1-7, P1-9, P2-3** | `macos/Sources/DuplexVoiceCore/State/CompanionStore.swift`<br>`Services/DuplexAudioEngine.swift`<br>`Services/SystemAudioEchoCanceller.swift`<br>`Services/GlobalHotkeyManager.swift`<br>`macos/Resources/Info.plist`<br>`scripts/{build_macos_app,run_desktop}.sh` | 播报中按 `⌥Space` 立刻停播不丢历史；`[SILENT]`/未听清给 1.2s 轻语提示；麦克风拒权菜单一键直达系统设置；修好系统 AEC 异步授权并补齐 `NSScreenCaptureUsageDescription` / `NSLocalNetworkUsageDescription`；增加“耳机模式（关 VPIO）”与 `⌥Space` 冲突告警/换键；统一简化待机模式语义；`run_desktop.sh` 默编 `release` 并清旧进程。 |
| **Batch 4（0.5 天）<br>零 Clone 分发与品牌 / 首屏统一** | 关闭 **P0-10, P0-11, P1-1, P1-12, P2-5** | `README.md`<br>`docs/hero-afterslowly.png`<br>`.env.example`<br>`.gitignore`<br>`macos/Package.swift` + `Info.plist` + CI Release workflow | `AfterSlowly.app` 与品牌/中英文权限弹窗全面统一；新增 GitHub Release 预编译打包流程（零 Xcode 编译）；重写 README 首屏（白话定位 + 真机截图与 15s 演示 + 4 行硬门槛 + 零 Clone Bootstrap Prompt + 30 秒开口指南 + 可过 P1–P4 的 `EchoCoordinator`）。 |

---

## 附录：实测复现命令摘要（`agent-tester` 验收基线）

改造 Batch 1 完成后，可直接用以下 6 条冷启动回归命令验证全部 CLI / Agent 链路是否真正闭合（不触碰线上 `:8765`）：

```bash
# 1. 全局 CLI 与包名校验
which afterslowly && afterslowly guide --json && afterslowly discover --json

# 2. 独立用户空间初始化与 ollama 预设
afterslowly init /tmp/verify-as --coordinator ollama --coordinator-model qwen2.5:7b --json
grep -q "11434/v1" /tmp/verify-as/config.json && test "$(stat -f '%Lp' /tmp/verify-as/.env)" = "600"

# 3. 损坏配置 --force 自救与未知键 warning
printf '{"tts_speed": 0.1}\n' > /tmp/verify-as/config.json
afterslowly init /tmp/verify-as --force --json

# 4. 缺 Key 启动失败不留僵尸进程且报错含原因
afterslowly start --daemon --port 18765 --config /tmp/verify-as/config.json --json || true
test ! -f /tmp/verify-as/logs/runtime.pid

# 5. README EchoCoordinator 通过 P1-P4 + WorkerBackend probe 通过
afterslowly probe --plugin connectors.echo_agent:EchoCoordinator --json
afterslowly probe --kind worker --plugin connectors.dummy_worker:DummyWorker --json

# 6. 实例指针已落盘供 AfterSlowly.app 零配置发现
cat ~/.config/afterslowly/active-instance
```
