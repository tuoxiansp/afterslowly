# Remote Inference Split Architecture

> **Status**: Implemented (`backend/worker/server.py` + `backend/plugins/remote_http.py`)  
> **Goal**: Run `DuplexVoice.app`, `DuplexEngine`, and `T3CodeAgent` natively on the local MacBook with **zero MLX models loaded locally**, while offloading all ~5 GB of speech models (`ASR`, `Jev`, `TTS`) to a minimal, stateless inference worker on a LAN Apple Silicon host (e.g. `192.168.1.100`).

---

## 1. Why This Is Strictly Simpler Than the Reverse-Bridge Setup

### Before: Full Backend on Remote Host + Reverse SSH Bridge to MacBook

```mermaid
flowchart LR
    subgraph MacBook["MacBook (Client + Reverse Bridge)"]
        App["DuplexVoice.app"]
        Tunnel["launchd: t3-bridge-tunnel\n(ssh -R 18766)"]
        Bridge["launchd: t3-bridge-server\n(t3_bridge_server.py :18766\n+ PATH_ARG_MAP hacks)"]
        T3["Local t3 CLI + Threads"]
        Bridge --> T3
    end

    subgraph WorkerHost["LAN Worker Host (192.168.1.100)"]
        Srv["backend.server:app (:8765)\nDuplexEngine + T3CodeAgent"]
        FakeT3["Fake t3 wrapper -> :18766"]
        Models["MLX ASR + Jev + TTS (~5 GB)"]
        Srv --> Models
        Srv --> FakeT3
    end

    App <-->|"LAN WS :8765"| Srv
    FakeT3 -->|"Reverse SSH Tunnel"| Tunnel --> Bridge
```

**Pain points eliminated:**
- Removes both MacBook `launchd` daemons (`com.example.t3-bridge-server.plist` and `com.example.t3-bridge-tunnel.plist`), the shared auth token file, reverse SSH tunnel reconnect stalls on MacBook sleep/wake, and `PATH_ARG_MAP` path rewriting.
- Eliminates split-brain state between a remote `T3CodeAgent` and the MacBook's local T3 threads, files, and tools.
- `DuplexVoice.app` returns to its native loopback target (`http://127.0.0.1:8765`), giving instant `< 1 ms` playback flush on barge-in.

### After: Lightweight Local Orchestrator + Stateless LAN Model Worker

```mermaid
flowchart LR
    subgraph MacBook["MacBook (0 GB MLX, ~60 MB RSS)"]
        App["DuplexVoice.app"]
        Srv["backend.server:app (:8765)\nDuplexEngine + T3CodeAgent"]
        T3["Native local t3 CLI\n(threads, files, tools)"]
        Reg["PluginRegistry\n3x remote-http adapters"]
        LocalState["Local config.json,\nt3-session.json"]

        App <-->|"Loopback WS :8765"| Srv
        Srv --> T3
        Srv --> Reg
        Srv --- LocalState
    end

    subgraph WorkerHost["LAN Worker Host (192.168.1.100:8766 — Pure Model Worker)"]
        Worker["backend.worker.server:app"]
        ASR["Qwen3ASRBackend\n(MLX ~0.7 GB)"]
        Jev["QwenAudioJevBackend\n(MLX ~1.1 GB)"]
        TTS["Qwen3TTSBackend\n(MLX ~1.2 GB)"]

        Worker --> ASR & Jev & TTS
    end

    Reg <-->|"LAN HTTP/1.1 keep-alive\n(4 minimal endpoints, 1-3 ms RTT)"| Worker
```

---

## 2. Minimal Model Worker API (`192.168.1.100:8766`)

A single lightweight FastAPI/Uvicorn module (`backend/worker/server.py`) wraps the existing local backend classes (`Qwen3ASRBackend`, `QwenAudioJevBackend`, and `Qwen3TTSBackend`) and exposes **4 endpoints** over persistent HTTP/1.1 keep-alive connections.

**Wire encoding rule**: All raw audio on the wire uses little-endian signed 16-bit mono PCM (`pcm_s16le`, `application/octet-stream`) instead of float32 or base64 JSON — halving bandwidth (32 KB/s at 16 kHz, 48 KB/s at 24 kHz) with negligible conversion overhead.

### 2.1 `GET /v1/health`

Readiness, capabilities, and metadata probe consumed by the remote plugins during `load()`/`aload()`.

**Response (`200 OK`, `application/json`):**
```json
{
  "status": "ok",
  "ready": true,
  "uptime_s": 1420.5,
  "models": {
    "asr": {
      "ready": true,
      "model_id": "mlx-community/Qwen3-ASR-0.6B-8bit",
      "sample_rate": 16000
    },
    "jev": {
      "ready": true,
      "model_id": "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny",
      "sample_rate": 16000,
      "step_ms": 160
    },
    "tts": {
      "ready": true,
      "model_id": "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
      "sample_rate": 24000,
      "supported_voices": ["Serena", "Vivian", "Ryan", "Aiden", "Uncle_Fu", "Ono_Anna", "Sohee", "Eric", "Dylan"]
    }
  }
}
```
Returns `503 Service Unavailable` with `"ready": false` while MLX weights are still warming up.

---

### 2.2 `POST /v1/asr` (100% Stateless)

One-shot transcription of a 16 kHz mono PCM clip via `Qwen3ASRBackend.atranscribe()`.

- **Query params**: `sample_rate=16000` (int), `language` (optional str, e.g. `zh`, `en`), `is_final=1` (bool, echoed in response).
- **Body**: raw `pcm_s16le` mono bytes (`Content-Type: application/octet-stream`).
- **Response (`200 OK`, `application/json`):**
  ```json
  {
    "text": "帮我看看测试为什么挂了",
    "is_final": true,
    "language": "chinese",
    "latency_ms": 74.2
  }
  ```

**Why stateless is enough**: A typical 1–6 s voice utterance is only 32–192 KB of `pcm_s16le` (< 2 ms over LAN) and transcribes in ~50–120 ms on Apple Silicon. `RemoteHTTPASRBackend` buffers incoming chunks locally on the MacBook for `transcribe_chunk()` and clears its local list on `reset()` with **zero server-side ASR session state** and zero network call on reset.

---

### 2.3 `POST /v1/jev/step` (Ephemeral Soft-State Streaming Step)

Advances `QwenAudioJevBackend.step()` by one 160 ms (2,560-sample = 5,120-byte) frame and returns a `JevDecision`.

- **Query params**:
  - `assistant_speaking=0|1` (bool, default `0`)
  - `reset=0|1` (bool, default `0` — resets the stream's KV/SSM cache and rolling turn/barge buffers *before* stepping; allows empty body for standalone reset if ever needed)
  - `stream_id=default` (optional str — isolates concurrent sessions if multiple clients connect)
  - `sample_rate=16000` (int)
- **Body**: raw `pcm_s16le` mono bytes (5,120 bytes for one 160 ms step).
- **Response (`200 OK`, `application/json`):**
  ```json
  {
    "turn_complete_prob": 0.91,
    "barge_in_prob": 0.0,
    "speech_prob": 0.08,
    "is_backchannel": false,
    "raw_scores": { "rms": 0.006, "gated": 0.0, "vad_speech_prob": 0.08, "jev_turn_noul": 0.91 },
    "latency_ms": 48.6
  }
  ```

**Two key optimizations keep this minimal and resilient:**
1. **Local idle RMS pre-gate on MacBook**: `RemoteHTTPJevBackend` runs the same `< 0.1 ms` `rms < rms_gate` check used in `QwenAudioJevBackend`. During idle silence (no active speech in the current turn), **zero HTTP requests** cross the LAN.
2. **Piggybacked resets & crash-safe soft state**: `RemoteHTTPJevBackend.reset()` / `areset()` simply sets a local `_pending_reset = True` flag (0 ms, no HTTP round-trip) and sends `reset=1` on the next `POST /v1/jev/step`. On the worker, each `stream_id` holds only ephemeral in-memory KV/SSM state (cloned from the immutable `_prefix_snapshot`, auto-evicted after 60 s idle, max 4 streams) — if the worker restarts, the next step transparently initializes a fresh stream with zero client errors.

---

### 2.4 `POST /v1/tts/stream` (Stateless Chunked Binary PCM Stream)

Streams synthesized 24 kHz audio chunks for a single clause via `Qwen3TTSBackend.synthesize_stream()`, supporting immediate abort on barge-in.

- **Request (`application/json`):**
  ```json
  {
    "text": "我已经帮你修好了，现在正在跑单元测试。",
    "voice": "Serena",
    "language": "chinese",
    "speed": 1.5
  }
  ```
- **Response (`200 OK`):**
  - Headers: `Content-Type: application/octet-stream`, `Transfer-Encoding: chunked`, `X-Sample-Rate: 24000`, `X-Model-Id: mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit`.
  - Binary framing (repeated until end of clause):
    ```text
    +--------------------+--------------------+-------------------------------+
    | flags (uint32 LE)  | num_bytes (u32 LE) | pcm_s16le mono @ 24 kHz       |
    | bit 0: is_last     | payload byte len   | (num_bytes bytes)             |
    +--------------------+--------------------+-------------------------------+
    ```
    8-byte header (`<II`) makes chunk boundaries self-delimiting across arbitrary TCP/HTTP chunk splits.
- **Barge-in cancellation**: When `DuplexEngine` sets `cancel_event`, `RemoteHTTPTTSBackend` immediately closes the streaming HTTP response (`aclose()`). On the worker host, a lightweight disconnect monitor (`await request.is_disconnected()`) trips the local `cancel_event` passed to `Qwen3TTSBackend.synthesize_stream()`, halting MLX token generation within 20–40 ms and cleanly resetting the causal vocoder state.

### 2.5 Worker Concurrency & Security Notes

- **MLX thread safety**: The worker reuses the exact same pinned worker threads already built into `Qwen3ASRBackend` (`_lock`), `QwenAudioJevBackend` (`_lock` + pinned executor), and `Qwen3TTSBackend` (`_model_lock` + dedicated worker thread). This preserves identical Metal scheduling to single-process execution while serializing concurrent HTTP hits per model.
- **LAN auth**: Set `DUPLEX_WORKER_TOKEN` on the worker and `DUPLEX_BACKENDS__REMOTE_TOKEN_ENV` on the MacBook so every `/v1/*` request carries `Authorization: Bearer <token>` (keeping raw secrets out of `config.json`). When `DUPLEX_WORKER_TOKEN` is unset on a private LAN (e.g. `192.168.1.x`), the worker logs a startup security warning.

---

## 3. Transparent `PluginRegistry` Integration (Zero `DuplexEngine` Changes)

`DuplexEngine` (`backend/core/duplex_engine.py`) talks exclusively to the abstract interfaces in `backend/core/interfaces.py`: `ASRBackend`, `JevBackend`, and `TTSBackend`. No state-machine logic changes are required.

### 3.1 Configuration (`config.json` & Env Vars)

`BackendsConfig` in `backend/core/config.py`:

```python
class BackendsConfig(BaseModel):
    asr: str = Field(default="qwen3-mlx")
    turn_detector: str = Field(default="qwen-jev-mlx")
    tts: str = Field(default="qwen3-mlx")
    remote_url: str | None = Field(default=None)         # DUPLEX_BACKENDS__REMOTE_URL
    remote_timeout_s: float = Field(default=15.0)        # DUPLEX_BACKENDS__REMOTE_TIMEOUT_S
    remote_token_env: str | None = Field(default=None)   # DUPLEX_BACKENDS__REMOTE_TOKEN_ENV
```

MacBook `~/.config/duplex-voice/config.json`:
```json
{
  "version": 2,
  "tts_speed": 1.5,
  "backends": {
    "asr": "remote-http",
    "turn_detector": "remote-http",
    "tts": "remote-http",
    "remote_url": "http://192.168.1.100:8766"
  },
  "coordinator_agent": {
    "plugin": "t3-code",
    "provider": "antigravity",
    "model": "gemini-helium",
    "options": ["thought_level=low"]
  }
}
```

### 3.2 Three Thin `remote-http` Plugins

All three adapters live in one compact module (`backend/plugins/remote_http.py`), share keep-alive `httpx.AsyncClient` / `httpx.Client` pools targeting `remote_url`, and register in `backend/plugins/builtin.py` with `plugin_id="remote-http"` (aliases `("remote", "http")`), `platforms=("any",)`, and an availability check requiring only `httpx` (zero `mlx` imports).

| Slot | Plugin ID | Adapter Class | Methods Overridden | Why `DuplexEngine` Needs Zero Changes |
| :--- | :--- | :--- | :--- | :--- |
| `asr` | `remote-http` | `RemoteHTTPASRBackend(ASRBackend)` | `aload`, `atranscribe`, `atranscribe_chunk`, `areset` (+ sync wrappers) | Buffers utterance PCM locally; calls `POST /v1/asr` directly on event loop without threadpool hops; returns standard `ASRResult`. |
| `turn_detector` | `remote-http` | `RemoteHTTPJevBackend(JevBackend)` | `aload`, `astep`, `areset` (+ sync wrappers) | Applies local idle RMS pre-gate; piggybacks `reset=1` onto next `POST /v1/jev/step`; populates `step_ms = 160`; returns standard `JevDecision`. |
| `tts` | `remote-http` | `RemoteHTTPTTSBackend(TTSBackend)` | `load`/`aload`, `synthesize_stream`, `reset` | Streams each clause via `POST /v1/tts/stream`, decodes `<II` PCM frames into `TTSChunk`, and closes HTTP stream immediately when `cancel_event` fires. |

### 3.3 Minimal Wiring in `backend/server.py`

In `create_app()` (`backend/server.py`), a shared `remote_cfg` dict built from `cfg.backends` (`base_url=cfg.backends.remote_url`, `timeout_s=cfg.backends.remote_timeout_s`, `token_env=cfg.backends.remote_token_env`) is passed into `_create_default_asr`, `_create_default_jev`, and `_create_default_tts`. Local MLX factories ignore unknown keys via `_filter_kwargs`, so local single-machine mode remains unaffected.

---

## 4. Latency Budget Over LAN

Measured baseline on Apple Silicon (`Qwen-Audio-3.1-Jev-Tiny`, `Qwen3-ASR-0.6B-8bit`, `Qwen3-TTS-0.6B-8bit`) vs. LAN transport overhead (`MacBook <-> 192.168.1.100`, persistent HTTP/1.1 keep-alive):

| Stage | Payload Size | LAN Overhead (RTT + Wire) | Worker Inference Time | Share of Stage | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Idle silence (Jev)** | 0 B | **0 ms** | 0 ms | 0% | Local RMS pre-gate skips LAN completely |
| **Jev active step (160 ms)** | 5.1 KB up / 0.2 KB down | **1.5–3.0 ms** | 15–25 ms (VAD) / 45–80 ms (turn/barge) | ~3–10% | Piggybacked `reset=1` eliminates reset RTTs |
| **ASR partial / final (3 s clip)** | 96 KB up / 0.2 KB down | **2.5–6.0 ms** | 50–120 ms | ~4–6% | `pcm_s16le` halves upload bytes vs float32 |
| **Dialogue Agent (`T3CodeAgent`)** | Local CLI | **-5 to -20 ms** *(saved!)* | LLM TTFT (300–800 ms) | Faster | Eliminates reverse SSH tunnel + bridge HTTP hops |
| **TTS first audio chunk (TTFA)** | 0.2 KB up / 11.5 KB down | **1.5–3.0 ms** | 160–185 ms | ~1–2% | Streaming chunked PCM; WSOLA speed stretch on worker |
| **Barge-in playback stop** | Loopback WS | **-1 to -3 ms** *(saved!)* | 20–40 ms (async abort) | Faster | `audio_clear` hits local `DuplexVoice.app` in `< 0.5 ms` |

### End-to-End Verdict

- **Raw inference LAN overhead per turn**: `~6–12 ms` total across final Jev + final ASR + first TTS chunk (vs. `~600–1,200 ms` total turn-to-audio latency — **< 1.5%**).
- **Net E2E latency vs. reverse-bridge setup**: **roughly 0 ms to -10 ms (equal or slightly faster)** because local `T3CodeAgent` and loopback `DuplexVoice.app` save more round-trips than the three keep-alive inference calls add.

---

## 5. Step-by-Step Deployment Guide

### Step 1 — Run Local In-Process Integration Tests
```bash
.venv/bin/pytest tests/test_remote_inference_worker.py
```

### Step 2 — Stand Up the Model Worker on the LAN Worker Host (`192.168.1.100`)
1. Pull/sync the `duplex-voice-demo` repo onto the worker host (e.g. `your-user@192.168.1.100`).
2. Stop any legacy full `backend.server:app` on `:8765` so the worker host doesn't double-load MLX weights into unified memory.
3. Launch the worker on `:8766` (set `DUPLEX_WORKER_TOKEN` for authenticated LAN access):
   ```bash
   DUPLEX_WORKER_TOKEN=change-me ./scripts/run_worker.sh
   ```
4. Verify from the MacBook:
   ```bash
   curl -s -H "Authorization: Bearer change-me" http://192.168.1.100:8766/v1/health | jq .
   ```
   Confirm `"ready": true` for all 3 models (`asr`, `jev`, `tts`).

### Step 3 — Switch MacBook Orchestrator & `DuplexVoice.app` to Local Mode
1. Configure `~/.config/duplex-voice/config.json` with all 3 `backends.*` slots set to `"remote-http"`, `"remote_url": "http://192.168.1.100:8766"`, and `"remote_token_env": "DUPLEX_WORKER_TOKEN"`.
2. Start the lightweight local orchestrator on MacBook (`DUPLEX_WORKER_TOKEN=change-me ./scripts/run_server.sh`, listening on `127.0.0.1:8765`) and verify `GET http://127.0.0.1:8765/api/health` shows `ready: true` with ~60 MB RSS and **0 MB Metal GPU usage**.
3. Point `DuplexVoice.app` to local default (`http://127.0.0.1:8765`) and verify:
   - Normal bilingual turn + live partial ASR
   - Mid-sentence barge-in (instant audio cut + worker TTS stream abort)
   - Native local `T3CodeAgent` turn + async background delegation + proactive spoken report

### Step 4 — Decommission Any Legacy Reverse-Bridge
If migrating from a legacy reverse-SSH bridge:
1. On **MacBook**, unload and remove any custom reverse-bridge `launchd` agents:
   ```bash
   launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.example.t3-bridge-tunnel.plist
   launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.example.t3-bridge-server.plist
   rm ~/Library/LaunchAgents/com.example.t3-bridge-{tunnel,server}.plist
   rm -rf ~/.local/share/t3-remote-bridge
   ```
2. On the **worker host**, remove any old reverse-bridge wrapper scripts or `:8765` full-server launchd job.

### Rollback Plan
- **Instant fallback to local MacBook MLX**: Change `backends.*` in `~/.config/duplex-voice/config.json` back to `qwen3-mlx` / `qwen-jev-mlx` and restart `./scripts/run_server.sh`.
- **Fallback to remote full server**: Stop the worker on `:8766`, start `backend.server:app` on `:8765`, and point `DuplexVoice.app` to `http://192.168.1.100:8765`.
