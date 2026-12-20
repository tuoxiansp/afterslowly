# INSTALL.md — After Slowly Agent-First Deployment SOP

> **Audience**: AI coding agents (Claude Code, Codex, Cursor, T3 Code, Antigravity).
> **Goal**: Zero-clone install and launch of After Slowly in a clean User Space directory (default `~/my-afterslowly`).
> **Hard rules**:
> - Always pass `--json` to `afterslowly` commands and read `{ok, command, data, error_code, reason, next_action}`.
> - Exit codes: `0` = ok, `1` = runtime/probe/timeout failure, `2` = argument or config schema error.
> - NEVER run foreground `afterslowly start` in a blocking shell tool; always use `afterslowly start --daemon --json`.
> - NEVER write raw API keys or tokens into `config.json`; put secrets ONLY in `<instance>/.env` (mode `0600`) and never echo secret values.

---

## Step 0 — Check Prerequisites

Run:

```bash
uname -sm && sw_vers -productVersion && command -v uv || true
```

1. **OS & Architecture**:
   - **macOS 14+ on Apple Silicon (`Darwin arm64`)**: Supports local MLX speech (`afterslowly[mlx]`) and native `AfterSlowly.app`.
   - **Intel Mac (`Darwin x86_64`) or non-Apple-Silicon thin client**: Cannot run local MLX speech — MUST point to an Apple Silicon LAN speech worker (`afterslowly worker` on `:8766`). Note that `AfterSlowly.app` targets macOS 14+ Apple Silicon; no Linux/Windows/Web UI is bundled.
2. **Install `uv` if missing** (`uv` auto-provisions Python 3.12; After Slowly requires Python `>=3.11,<3.13`):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

Verify `uv --version` succeeds and `~/.local/bin` is on `PATH`.

---

## Step 1 — Install CLI Globally (`afterslowly`)

Choose ONE based on Step 0:

- **Apple Silicon (local MLX speech — ~2 GB first-run model download, ~5 GB RAM)**:
  ```bash
  uv tool install --python 3.12 "afterslowly[mlx] @ git+https://github.com/tuoxiansp/afterslowly.git"
  ```
- **Thin client (connects to a LAN Apple Silicon speech worker — ~110 MB RAM)**:
  ```bash
  uv tool install --python 3.12 "afterslowly @ git+https://github.com/tuoxiansp/afterslowly.git"
  ```

Verify `afterslowly` is callable:

```bash
export PATH="$HOME/.local/bin:$PATH"
command -v afterslowly
```

If `~/.local/bin` was not already in the user's shell `PATH`, note at handoff that they should add `export PATH="$HOME/.local/bin:$PATH"` to `~/.zshrc`.

---

## Step 2 — Discover Environment

Run both read-only commands (neither prints secrets):

```bash
afterslowly guide --json
afterslowly discover --json
```

Read from `discover --json`:
- `data.hardware` (`is_apple_silicon`, `mlx_available`)
- `data.local_endpoints` (`ollama` on `:11434`, `lm_studio` on `:1234`)
- `data.api_keys` (built-in `openai-compatible` supports `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`; `ANTHROPIC_API_KEY` and `GEMINI_API_KEY` require an OpenAI-compatible gateway or custom `connectors/` plugin)
- `data.recommended_preset`

---

## Step 3 — Confirm 3 Short Things with the User

Ask the user in **3 short lines** (no more) to confirm:

1. **LLM provider & model**: `openai` (`gpt-4o-mini`), local `ollama` (`qwen2.5:7b` — no API key), `lmstudio`, `deepseek` (`deepseek-chat`), `openrouter`, `groq`, or a custom OpenAI-compatible URL/model.
2. **Speech mode**: Local Apple Silicon MLX (default on Apple Silicon) or a LAN Apple Silicon speech worker URL (e.g. `http://192.168.1.50:8766`).
3. **Instance directory**: Confirm default `~/my-afterslowly` (keep outside any git repository).

---

## Step 4 — Initialize User Space

Run `afterslowly init` using the confirmed options. `init` creates the 8-item User Space, sets `<instance>/.env` permissions to `0600`, and automatically writes `<instance>` to `~/.config/afterslowly/active-instance` so `AfterSlowly.app` discovers it on launch.

```bash
# Preset examples (pick one matching Step 3):

# OpenAI
afterslowly init ~/my-afterslowly --coordinator openai --coordinator-model gpt-4o-mini --json

# Local Ollama (auto-sets base_url=http://127.0.0.1:11434/v1, api_key_env=null)
afterslowly init ~/my-afterslowly --coordinator ollama --coordinator-model qwen2.5:7b --json

# Other built-in presets: lmstudio | deepseek | openrouter | groq
afterslowly init ~/my-afterslowly --coordinator deepseek --json

# Custom OpenAI-compatible endpoint
afterslowly init ~/my-afterslowly \
  --coordinator openai-compatible \
  --coordinator-base-url https://your-gateway.example/v1 \
  --coordinator-model your-model \
  --api-key-env YOUR_API_KEY \
  --json
```

If using a LAN speech worker, append:

```bash
--remote-url http://<worker-lan-ip>:8766 --remote-token-env DUPLEX_WORKER_TOKEN
```

**Configure secrets**:
- For cloud providers (`openai`, `deepseek`, `openrouter`, `groq`, custom), tell the user the exact env var name to add to `~/my-afterslowly/.env` (e.g. `OPENAI_API_KEY=sk-...`, plus `DUPLEX_WORKER_TOKEN=...` if the LAN worker requires auth). Wait until the user confirms it is set (or if the user provides it directly, write it ONLY to `~/my-afterslowly/.env`, keep mode `0600`, and never write secrets into `config.json`).
- For local `ollama` / `lmstudio`, no API key is needed; verify the local server is running and the chosen model is pulled (e.g. `ollama list`).

---

## Step 5 — Verify & Start Daemon

Always run inside the instance directory (or pass `--config-file ~/my-afterslowly/config.json`):

```bash
cd ~/my-afterslowly && afterslowly doctor --json
```

- Inspect `ok`, `error_code`, `reason`, `next_action`, and `data.warnings` (which flag unknown or misplaced keys in `config.json`).
- Fix any issue and re-run `afterslowly doctor --json` until `ok: true`.
- If `config.json` is malformed (`exit 2`, `INVALID_CONFIG`), reset cleanly with `afterslowly init ~/my-afterslowly --force --json` (backs up `config.json.bak`).

Start the runtime daemon on `http://127.0.0.1:8765`:

```bash
cd ~/my-afterslowly && afterslowly start --daemon --json
```

- **First local MLX run**: Downloads ~2 GB of speech weights (ASR, Turn Detector, TTS) and uses a `180s` default readiness wait (`30s` for `remote-http`).
- If `start --daemon` returns `START_TIMEOUT` on a slow network, the daemon may still be downloading in the background — inspect progress with:
  ```bash
  cd ~/my-afterslowly && afterslowly status --json
  curl -s http://127.0.0.1:8765/health
  tail -n 30 ~/my-afterslowly/logs/runtime.log
  ```
  (`GET /health` exposes `phase`, `ready`, `loading_stage`, `model_status`, `model_errors`, and `error`.)
- Confirm `afterslowly status --json` reports `running: true` and `ready: true`.

---

## Step 6 — Install & Launch `AfterSlowly.app`

1. Check whether `/Applications/AfterSlowly.app` is installed:
   ```bash
   test -d /Applications/AfterSlowly.app && echo "INSTALLED" || echo "MISSING"
   ```
2. If **MISSING**:
   - **Standard (zero-clone)**: Download the latest macOS arm64 release zip from `https://github.com/tuoxiansp/afterslowly/releases/latest` and install into `/Applications/`:
     ```bash
     curl -fsSL -o /tmp/AfterSlowly-macos-arm64.zip \
       https://github.com/tuoxiansp/afterslowly/releases/latest/download/AfterSlowly-macos-arm64.zip
     unzip -qo /tmp/AfterSlowly-macos-arm64.zip -d /tmp/afterslowly-app
     rm -rf /Applications/AfterSlowly.app
     mv /tmp/afterslowly-app/AfterSlowly.app /Applications/AfterSlowly.app
     xattr -dr com.apple.quarantine /Applications/AfterSlowly.app
     rm -rf /tmp/AfterSlowly-macos-arm64.zip /tmp/afterslowly-app
     ```
   - **Local repo checkout fallback** *(only if already inside a cloned `afterslowly` git repo with Swift 6.0 / Xcode 16 Command Line Tools installed)*:
     Run `./scripts/run_desktop.sh` from the repository root to build `macos/dist/AfterSlowly.app` (`release`) and launch it.
3. Launch `/Applications/AfterSlowly.app`:
   ```bash
   open -a AfterSlowly
   ```
   `AfterSlowly.app` attaches directly to the running `:8765` daemon (and uses `~/.config/afterslowly/active-instance` on future launches).

---

## Step 7 — 30-Second First-Talk Handoff

Send the user these exact 4 points once the daemon is ready and `AfterSlowly.app` is open:

1. **No Dock icon**: Check your **top-right menu bar** for the After Slowly icon (clicking the app again also opens the menu bar panel).
2. **Always on by default**: A faint right-edge whisper tracks model loading; once ready, After Slowly starts listening automatically (grant Microphone permission when prompted).
3. **Just talk — no hotkey needed**: Speak out loud anytime without switching windows or interrupting your main thread, and talk over the reply anytime to interrupt mid-sentence.
4. **Mute when you want quiet**: Press `⌥Space` anytime to mute and immediately stop playback without clearing history (press `⌥Space` again to resume; `⌥⇧Space` toggles always-on vs. muted startup; `⌥⇧R` resets conversation history).

---

## Troubleshooting & Day-2 Quick Reference

| Symptom / Task | Command or Fix |
| :--- | :--- |
| **First-run ~2 GB MLX download timeout** | Check `cd ~/my-afterslowly && afterslowly status --json`, `curl -s http://127.0.0.1:8765/health` (`loading_stage`, `model_status`, `model_errors`, `error`), or `tail -n 40 ~/my-afterslowly/logs/runtime.log`. Re-run `afterslowly start --daemon --timeout 300 --json` (set `HF_ENDPOINT` in `.env` if Hugging Face is slow). |
| **Microphone permission denied** | Click the persistent **Microphone permission** item at the top of the After Slowly menu bar (or System Settings → Privacy & Security → Microphone → enable After Slowly). Optional speakerphone System AEC also needs Screen Recording permission + app restart. |
| **AirPods / Bluetooth headphone sound drops to call quality** | Enable **Headphone Mode (disable hardware AEC)** in the After Slowly menu bar to preserve stereo A2DP audio instead of 16 kHz HFP. |
| **`⌥Space` hotkey conflict** | Check the menu bar for the hotkey conflict notice and switch to a built-in preset (`⌥Space`, `⌃⌥Space`, or `⌥A`). |
| **Switch to local Ollama** | Run `ollama serve` and `ollama pull qwen2.5:7b`, then `afterslowly init ~/my-afterslowly --coordinator ollama --coordinator-model qwen2.5:7b --json && cd ~/my-afterslowly && afterslowly doctor --json && afterslowly restart --daemon --json`. |
| **Apply `config.json` or `connectors/` edits** | `cd ~/my-afterslowly && afterslowly doctor --json && afterslowly restart --daemon --json` (test plugins first with `afterslowly probe --plugin connectors.<mod>:<Class> --json` or `afterslowly probe --kind worker --plugin connectors.<mod>:<WorkerClass> --json`). |
| **Upgrade CLI (preserves `~/my-afterslowly/`)** | `uv tool upgrade afterslowly` (then `cd ~/my-afterslowly && afterslowly restart --daemon --json`). |
