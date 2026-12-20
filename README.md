# After Slowly

**English** · [简体中文](README.zh-CN.md)

Your always-on voice side-thread on the right edge of your screen — 100% local speech, wired straight to your own agent.

![After Slowly](docs/hero-afterslowly.png)

Your main thread is busy editing code and running tests. A side question pops up, or you want something checked in the background. Don't interrupt the thread, don't switch windows, don't even hit a hotkey — just talk out loud, and let your voice thread pick it up alongside.

- **A side-thread beside your work** — ~500 KB click-through ribbon on the right edge of your screen, never stealing focus. Ask side questions or spin off background checks while your main coding thread keeps rolling untouched.
- **Always on, just speak** — No wake word, no push-to-talk. Speak anytime and cut in mid-sentence; tap `⌥Space` only when you want to mute.
- **100% local voice** — Listening, turn-taking, and speech run locally, so audio never leaves your machine. Or offload speech to another machine on your LAN to keep your laptop at ~110 MB RAM.
- **Direct to your own agent** — No proprietary assistant, no extra subscription. Connect straight to Ollama, LM Studio, your own API key, or drop a Python file in `~/my-afterslowly/connectors/` for your own coding agent.

## Install

No `git clone`. No manual build. Paste one line into your coding agent:

```text
Read https://raw.githubusercontent.com/tuoxiansp/afterslowly/main/INSTALL.md and set up After Slowly for me in ~/my-afterslowly.
```

Everything yours — config, keys, connectors, history — lives in `~/my-afterslowly/`. Want to tweak voice speed, switch models, or hook up a tool later? Just tell your agent.

Currently ships for **macOS 14+ (Apple Silicon)** (~2 GB one-time local MLX speech model download). Prefer manual setup? See [INSTALL.md](INSTALL.md) and [GitHub Releases](https://github.com/tuoxiansp/afterslowly/releases/latest).

## Models & Author's Setup

After Slowly does not hard-bind any speech or LLM model — all five slots (`asr`, `turn_detector`, `tts`, `agent`, `worker`) are pluggable. **Which models actually run is entirely up to your agent based on your execution environment.**

For reference, here is the author's current daily setup (speech offloaded from the laptop to a LAN Mac mini):

- **ASR**: [`mlx-community/Qwen3-ASR-0.6B-8bit`](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-8bit) (Apache 2.0)
- **Turn / Barge-in**: [`FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny`](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) (CC BY-NC-SA 4.0, non-commercial weights)
- **TTS**: [`mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit`](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit) (Apache 2.0)
- **Agent**: **Antigravity + Helium (Low)**

## Docs

- [INSTALL.md](INSTALL.md) — Setup playbook, manual commands, and troubleshooting
- [docs/architecture-blueprint.md](docs/architecture-blueprint.md) — Architecture, CLI reference, and wire protocol
- [docs/remote-inference-split.md](docs/remote-inference-split.md) — Offload speech models to a LAN machine
- [CONTRIBUTING.md](CONTRIBUTING.md) — Custom connectors, building from source, and tests

License: [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)
