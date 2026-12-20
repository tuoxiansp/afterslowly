# After Slowly

[English](README.md) · **简体中文**

你的常开本地语音旁路——像贴在屏幕右侧的第二条线程，张嘴就聊，直连你自己的 Agent。

![After Slowly](docs/hero-afterslowly.png)

主线程里 Agent 正忙着改代码、跑测试，你忽然想顺嘴问个问题，或者丢个小调研出去查。不用打断主线程，不用切窗口，也不用按快捷键——直接开口就行，它在旁边另起一条语音线程接住。

- **不碰主线程的旁路**：~500 KB 贴边光带，鼠标穿透、不抢焦点。主线程继续跑开发任务，临时提问和后台调研全走这条语音旁路。
- **默认常开，张嘴就回**：没有唤醒词，不用快捷键呼出。随时说话，说到一半也能直接打断；想静音再按 `⌥Space`。
- **语音全在本地跑**：听、说、打断判断全跑在本地，音频不出本机；也可拆到局域网另一台机器，随身设备只占 ~110 MB 内存。
- **直连你自己的 Agent**：没有套壳助手，没有额外月费。直接接本地 Ollama / LM Studio、你自己的 API Key，或在 `~/my-afterslowly/connectors/` 放个 Python 文件直连你自己的编程 Agent。

## 安装

不用克隆仓库，也不用手动编译。把下面这句话发给你的编程 Agent：

```text
请阅读 https://raw.githubusercontent.com/tuoxiansp/afterslowly/main/INSTALL.md 并帮我在 ~/my-afterslowly 安装和配置 After Slowly。
```

配置、密钥、连接器和对话记录全在 `~/my-afterslowly/` 里。之后想调语速、换模型、接自己的工具，直接跟 Agent 说就行。

目前首发支持 **macOS 14+（Apple Silicon）**，首次本机运行自动下载 ~2 GB 本地 MLX 语音模型。手动安装见 [INSTALL.md](INSTALL.md)，预编译安装包见 [GitHub Releases](https://github.com/tuoxiansp/afterslowly/releases/latest)。

## 模型与作者当前配置

After Slowly 没有把任何语音模型或大模型写死在核心里——全部 5 个槽位（`asr`、`turn_detector`、`tts`、`agent`、`worker`）均可插拔。**实际跑什么模型，完全由用户侧的 Agent 根据你的执行环境决定。**

作为参考，作者当前日常在用的配置（语音三件套从本机卸载到局域网 Mac mini）：

- **语音识别（ASR）**：[`mlx-community/Qwen3-ASR-0.6B-8bit`](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-8bit)（Apache 2.0）
- **话轮与打断判断**：[`FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny`](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny)（CC BY-NC-SA 4.0，权重限非商业使用）
- **语音合成（TTS）**：[`mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit`](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit)（Apache 2.0）
- **背后 Agent**：**Antigravity + Helium (Low)**

## 更多文档

- [INSTALL.md](INSTALL.md) — 安装流程、手动命令与排障
- [docs/architecture-blueprint.md](docs/architecture-blueprint.md) — 架构、CLI 命令与协议说明
- [docs/remote-inference-split.md](docs/remote-inference-split.md) — 把语音模型放到局域网另一台机器
- [CONTRIBUTING.md](CONTRIBUTING.md) — 自定义连接器、源码编译与测试

License: [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)
