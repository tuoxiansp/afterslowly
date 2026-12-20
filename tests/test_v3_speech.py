"""Unit and in-process integration tests for After Slowly v3 speech layer (`afterslowly.speech`).

Covers:
1. Strict AST DAG check: ZERO imports in `afterslowly/speech/**/*.py` of `afterslowly.runtime` or `backend`.
2. Lazy MLX boundary: ZERO top-level `mlx*` imports; importing all speech modules works without MLX.
3. Zero private reflection in `worker.py`: ZERO `_JEV_STATE_ATTRS`, `getattr`/`setattr`, or hardcoded MLX imports.
4. `audio_io.py` (`resample_pcm`, `decode_wav_bytes_16k_mono`, `load_wav_16k_mono`) and `StreamingWSOLA`.
5. `QwenAudioJevBackend.snapshot_state()` / `restore_state()` explicit 16-attribute + VAD isolation.
6. `PluginRegistry.discover_entry_points()` loads all 6 speech plugins and aliases cleanly.
7. `worker.py` 4 endpoints via fake backends & `PluginRegistry`, Bearer auth, `reset=1`, 60s TTL,
   multi-stream `stream_id` isolation via `snapshot_state`/`restore_state`, `<II` TTS framing, and `run_worker`.
8. `remote_http.py` round-trip against ASGI `worker.py` app via `httpx.ASGITransport`.
"""

from __future__ import annotations

import ast
import asyncio
from collections.abc import AsyncIterator
import gc
import io
import logging
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest
import soundfile as sf

from afterslowly.core.audio_utils import float32_to_pcm16_bytes, pcm16_bytes_to_float32
from afterslowly.core.interfaces import (
    ASRBackend,
    ASRCapabilities,
    ASRResult,
    CancelEvent,
    JevDecision,
    PluginDescriptor,
    TTSBackend,
    TTSCapabilities,
    TTSChunk,
    TextStreamInput,
    TurnDetectorBackend,
    is_cancelled,
)
from afterslowly.core.registry import PluginRegistry
from afterslowly.speech.audio_io import (
    decode_wav_bytes_16k_mono,
    load_wav_16k_mono,
    resample_pcm,
)
from afterslowly.speech.mlx.asr import Qwen3ASRBackend
from afterslowly.speech.mlx.jev import JevStateSnapshot, QwenAudioJevBackend
from afterslowly.speech.mlx.speed_stretch import StreamingWSOLA, clamp_speed, is_unity_speed
from afterslowly.speech.mlx.tts import Qwen3TTSBackend
from afterslowly.speech.remote_http import (
    RemoteHttpASRBackend,
    RemoteHttpTTSBackend,
    RemoteHttpTurnDetectorBackend,
    TTS_FLAG_IS_LAST,
    TTS_FRAME_HEADER_FMT,
    TTS_FRAME_HEADER_SIZE,
)
from afterslowly.speech.worker import create_worker_app, run_worker


REPO_ROOT = Path(__file__).resolve().parent.parent
SPEECH_DIR = REPO_ROOT / "afterslowly" / "speech"


# ---------------------------------------------------------------------------
# Helpers & Deterministic Fake Speech Backends
# ---------------------------------------------------------------------------


def _make_tone(
    freq_hz: float = 260.0,
    duration_s: float = 0.16,
    sr: int = 16000,
    amp: float = 0.25,
) -> np.ndarray:
    t = np.arange(int(round(sr * duration_s)), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


class _FakeASR(ASRBackend):
    model_id = "fake/asr-v3"
    sample_rate = 16000

    def __init__(self, *, loaded: bool = True) -> None:
        self._loaded = loaded
        self.load_calls = 0
        self.calls: list[dict[str, Any]] = []

    def load(self) -> None:
        self.load_calls += 1
        self._loaded = True

    def transcribe(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> ASRResult:
        self.calls.append(
            {
                "num_samples": int(pcm_16k.size),
                "sample_rate": sample_rate,
                "language": language,
            }
        )
        dur_ms = int(round(pcm_16k.size / float(sample_rate) * 1000.0))
        return ASRResult(
            text=f"transcript-{dur_ms}ms",
            is_final=True,
            language=language or "english",
            latency_ms=11.0,
        )

    def transcribe_chunk(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        is_final: bool = False,
        language: str | None = None,
    ) -> ASRResult:
        res = self.transcribe(pcm_16k, sample_rate=sample_rate, language=language)
        res.is_final = is_final
        return res

    def reset(self) -> None:
        return None


class _StatefulFakeTurnDetector(TurnDetectorBackend):
    """Stateful turn detector implementing explicit snapshot_state/restore_state."""

    model_id = "fake/jev-v3"
    sample_rate = 16000
    step_ms = 160

    def __init__(self, *, loaded: bool = True) -> None:
        self._loaded = loaded
        self.load_calls = 0
        self.reset_calls = 0
        self.snapshot_calls = 0
        self.restore_calls = 0
        self.steps: list[dict[str, Any]] = []

        # Per-stream mutable state
        self._step_count = 0
        self._speech_seen = False

    def load(self) -> None:
        self.load_calls += 1
        self._loaded = True

    def snapshot_state(self) -> dict[str, Any]:
        self.snapshot_calls += 1
        return {
            "step_count": self._step_count,
            "speech_seen": self._speech_seen,
        }

    def restore_state(self, snapshot: Any) -> None:
        self.restore_calls += 1
        if snapshot is None:
            self.reset()
            return
        self._step_count = int(snapshot["step_count"])
        self._speech_seen = bool(snapshot["speech_seen"])

    def reset(self) -> None:
        self.reset_calls += 1
        self._step_count = 0
        self._speech_seen = False

    def step(
        self,
        pcm_16k_chunk: np.ndarray,
        assistant_speaking: bool = False,
    ) -> JevDecision:
        rms = (
            float(np.sqrt(np.mean(np.square(pcm_16k_chunk, dtype=np.float32))))
            if pcm_16k_chunk.size
            else 0.0
        )
        self._step_count += 1
        self.steps.append(
            {
                "num_samples": int(pcm_16k_chunk.size),
                "rms": rms,
                "assistant_speaking": assistant_speaking,
                "step_count": self._step_count,
            }
        )
        if assistant_speaking:
            barge = 0.88 if rms >= 0.05 else 0.0
            return JevDecision(
                turn_complete_prob=0.0,
                barge_in_prob=barge,
                speech_prob=0.91 if rms >= 0.05 else 0.05,
                is_backchannel=False,
                raw_scores={"rms": rms, "step_count": float(self._step_count)},
                latency_ms=6.0,
            )

        if rms >= 0.05:
            self._speech_seen = True
            return JevDecision(
                turn_complete_prob=0.1,
                barge_in_prob=0.0,
                speech_prob=0.93,
                is_backchannel=False,
                raw_scores={"rms": rms, "step_count": float(self._step_count)},
                latency_ms=5.0,
            )

        turn_done = 0.95 if self._speech_seen else 0.0
        return JevDecision(
            turn_complete_prob=turn_done,
            barge_in_prob=0.0,
            speech_prob=0.03,
            is_backchannel=False,
            raw_scores={"rms": rms, "step_count": float(self._step_count)},
            latency_ms=5.0,
        )


class _FakeTTS(TTSBackend):
    model_id = "fake/tts-v3"
    sample_rate = 24000

    def __init__(
        self,
        *,
        loaded: bool = True,
        chunks_per_clause: int = 3,
        chunk_delay_s: float = 0.0,
    ) -> None:
        self._loaded = loaded
        self.load_calls = 0
        self.chunks_per_clause = chunks_per_clause
        self.chunk_delay_s = chunk_delay_s
        self.requests: list[dict[str, Any]] = []
        self.cancelled_calls = 0

    @property
    def capabilities(self) -> TTSCapabilities:
        return TTSCapabilities(
            supports_streaming_input=True,
            supports_speed=True,
            supported_voices=("Serena", "Vivian"),
            sample_rate=self.sample_rate,
        )

    def load(self) -> None:
        self.load_calls += 1
        self._loaded = True

    async def synthesize_stream(
        self,
        text_input: TextStreamInput,
        cancel_event: CancelEvent | None = None,
        *,
        voice: str | None = None,
        language: str | None = None,
        instruct: str | None = None,
        speed: float | None = None,
    ) -> AsyncIterator[TTSChunk]:
        text = text_input if isinstance(text_input, str) else ""
        self.requests.append(
            {
                "text": text,
                "voice": voice,
                "language": language,
                "instruct": instruct,
                "speed": speed,
            }
        )
        for idx in range(self.chunks_per_clause):
            if is_cancelled(cancel_event):
                self.cancelled_calls += 1
                return
            if self.chunk_delay_s > 0:
                await asyncio.sleep(self.chunk_delay_s)
            if is_cancelled(cancel_event):
                self.cancelled_calls += 1
                return
            samples = np.full(1200, 0.25 * ((idx % 2) * 2 - 1), dtype=np.float32)
            yield TTSChunk(
                samples=samples,
                sample_rate=self.sample_rate,
                is_final=(idx == self.chunks_per_clause - 1),
                latency_ms=4.0,
                text_segment=text,
            )


# ---------------------------------------------------------------------------
# 1. Strict AST DAG, Lazy MLX, and Zero Private Reflection Checks
# ---------------------------------------------------------------------------


def _extract_all_imports(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    return imported


def _extract_top_level_imports(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imported: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    return imported


def test_speech_dag_has_zero_forbidden_imports_ast() -> None:
    py_files = sorted(SPEECH_DIR.rglob("*.py"))
    assert len(py_files) >= 10

    forbidden_prefixes = ("afterslowly.runtime", "backend")
    violations: list[tuple[str, str]] = []
    for path in py_files:
        for mod in _extract_all_imports(path):
            if any(mod == p or mod.startswith(p + ".") for p in forbidden_prefixes):
                violations.append((str(path.relative_to(REPO_ROOT)), mod))

    assert violations == [], f"Forbidden imports in afterslowly/speech: {violations}"


def test_speech_has_zero_top_level_mlx_imports_ast() -> None:
    mlx_prefixes = (
        "mlx",
        "mlx_audio",
        "mlx_qwen3_asr",
        "mlx_qwen_audio_jev",
        "huggingface_hub",
    )
    violations: list[tuple[str, str]] = []
    for path in sorted(SPEECH_DIR.rglob("*.py")):
        for mod in _extract_top_level_imports(path):
            if any(mod == p or mod.startswith(p + ".") for p in mlx_prefixes):
                violations.append((str(path.relative_to(REPO_ROOT)), mod))

    assert violations == [], f"Top-level MLX imports detected: {violations}"


def test_speech_imports_and_probes_work_without_mlx_in_subprocess() -> None:
    script = """
import sys
from importlib.abc import MetaPathFinder

BLOCKED = ("mlx", "mlx_audio", "mlx_qwen3_asr", "mlx_qwen_audio_jev", "huggingface_hub")

class _BlockMLX(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if any(fullname == b or fullname.startswith(b + ".") for b in BLOCKED):
            raise ModuleNotFoundError(f"Blocked optional MLX module: {fullname}")
        return None

sys.meta_path.insert(0, _BlockMLX())

import afterslowly.speech
import afterslowly.speech.audio_io
import afterslowly.speech.plugins as speech_plugins
import afterslowly.speech.remote_http
import afterslowly.speech.worker
import afterslowly.speech.mlx
from afterslowly.speech.mlx.asr import Qwen3ASRBackend
from afterslowly.speech.mlx.jev import QwenAudioJevBackend
from afterslowly.speech.mlx.tts import Qwen3TTSBackend
from afterslowly.speech.mlx.speed_stretch import StreamingWSOLA

# Instantiating MLX backends without calling load() must not import MLX
_ = Qwen3ASRBackend(warmup=False)
_ = QwenAudioJevBackend(warmup=False)
_ = Qwen3TTSBackend(warmup=False)
_ = StreamingWSOLA(24000, 1.2)

# All 6 entry-point descriptor availability probes must return cleanly without crashing
for fn_name in speech_plugins.__all__:
    desc = getattr(speech_plugins, fn_name)()
    avail = desc.is_available()
    assert hasattr(avail, "available")
    if desc.plugin_id in ("qwen3-mlx", "qwen-jev-mlx"):
        assert avail.available is False

leaked = [m for m in sys.modules if any(m == b or m.startswith(b + ".") for b in BLOCKED)]
assert not leaked, f"Leaked MLX imports: {leaked}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_worker_has_zero_private_reflection_or_hardcoded_mlx_ast() -> None:
    worker_path = SPEECH_DIR / "worker.py"
    source = worker_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(worker_path))

    assert "_JEV_STATE_ATTRS" not in source
    assert "_vad_session" not in source
    assert "_reset_state_locked" not in source
    assert "_get_worker_executor" not in source

    # Verify zero getattr / setattr calls anywhere in worker.py
    reflection_calls: list[tuple[int, str]] = []
    attr_calls: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("getattr", "setattr"):
                reflection_calls.append((node.lineno, node.func.id))
            elif isinstance(node.func, ast.Attribute):
                attr_calls.add(node.func.attr)

    assert reflection_calls == [], f"Unexpected getattr/setattr in worker.py: {reflection_calls}"
    assert "snapshot_state" in attr_calls
    assert "restore_state" in attr_calls

    # Verify worker.py never hardcodes MLX module imports
    worker_imports = _extract_all_imports(worker_path)
    bad = [
        m
        for m in worker_imports
        if m == "afterslowly.speech.mlx"
        or m.startswith("afterslowly.speech.mlx.")
        or m == "mlx"
        or m.startswith("mlx.")
    ]
    assert bad == [], f"worker.py must resolve backends via PluginRegistry, not import {bad}"


# ---------------------------------------------------------------------------
# 2. audio_io & StreamingWSOLA Tests
# ---------------------------------------------------------------------------


def test_audio_io_resample_and_wav_decode(tmp_path: Path) -> None:
    tone_48k = _make_tone(440.0, duration_s=0.25, sr=48000, amp=0.4)
    down = resample_pcm(tone_48k, 48000, 16000)
    assert down.dtype == np.float32
    assert down.ndim == 1
    assert abs(down.size - 4000) <= 4

    # Stereo input downmixes to mono
    stereo = np.stack([tone_48k, tone_48k], axis=-1)
    mono = resample_pcm(stereo, 48000, 16000)
    assert mono.ndim == 1
    assert np.allclose(mono, down, atol=1e-5)

    # Identity & empty fast paths
    empty = resample_pcm(np.empty(0, dtype=np.float32), 48000, 16000)
    assert empty.size == 0
    same = resample_pcm(down, 16000, 16000)
    assert np.array_equal(same, down)

    with pytest.raises(ValueError):
        resample_pcm(down, 0, 16000)

    # Encode WAV bytes @ 24 kHz and decode back to 16 kHz mono
    tone_24k = _make_tone(330.0, duration_s=0.2, sr=24000, amp=0.3)
    buf = io.BytesIO()
    sf.write(buf, tone_24k, 24000, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()

    decoded = decode_wav_bytes_16k_mono(wav_bytes, target_sr=16000)
    assert decoded.dtype == np.float32
    assert decoded.ndim == 1
    assert abs(decoded.size - 3200) <= 4

    wav_file = tmp_path / "sample.wav"
    wav_file.write_bytes(wav_bytes)
    loaded = load_wav_16k_mono(wav_file, target_sr=16000)
    assert np.allclose(loaded, decoded, atol=1e-5)


def test_wsola_speed_stretch_passthrough_and_compression() -> None:
    assert clamp_speed(0.1) == 0.6
    assert clamp_speed(5.0) == 2.0
    assert clamp_speed(float("nan")) == 1.0
    assert is_unity_speed(1.0) is True
    assert is_unity_speed(1.2) is False

    pcm = _make_tone(220.0, duration_s=0.5, sr=24000, amp=0.4)
    wsola_1x = StreamingWSOLA(sample_rate=24000, speed=1.0)
    out_1x = wsola_1x.process(pcm)
    assert np.array_equal(out_1x, pcm)
    assert wsola_1x.flush().size == 0

    wsola_fast = StreamingWSOLA(sample_rate=24000, speed=1.5)
    parts = [wsola_fast.process(pcm[i : i + 2400]) for i in range(0, pcm.size, 2400)]
    parts.append(wsola_fast.flush())
    out_fast = np.concatenate([p for p in parts if p.size > 0])
    # 1.5x speed should produce roughly 2/3 the sample count
    ratio = pcm.size / float(out_fast.size)
    assert 1.3 <= ratio <= 1.7
    assert not wsola_fast.has_buffered_audio


# ---------------------------------------------------------------------------
# 3. QwenAudioJevBackend Explicit snapshot_state / restore_state Unit Test
# ---------------------------------------------------------------------------


def test_qwen_audio_jev_explicit_snapshot_and_restore_without_mlx() -> None:
    class _FakeVadSession:
        def __init__(self) -> None:
            self.token = "init"
            self.num_chunks = 0

        def reset(self) -> None:
            self.token = "init"
            self.num_chunks = 0

        def snapshot_state(self) -> tuple[str, int]:
            return (self.token, self.num_chunks)

        def restore_state(self, snapshot: tuple[str, int] | None) -> None:
            if snapshot is None:
                self.reset()
                return
            self.token, self.num_chunks = snapshot

    jev = QwenAudioJevBackend(warmup=False)
    fake_vad = _FakeVadSession()
    jev._vad_session = fake_vad  # type: ignore[assignment]

    # Populate all 16 streaming attributes + VAD session for Stream A
    fake_vad.token = "stream-a-kv"
    fake_vad.num_chunks = 7
    jev._pending_pcm = np.array([0.1, 0.2], dtype=np.float32)
    jev._pre_roll.append(np.array([0.3, 0.4], dtype=np.float32))
    jev._last_assistant_speaking = False
    jev._turn_chunks = [np.array([0.5, 0.6], dtype=np.float32)]
    jev._turn_samples = 2560
    jev._turn_speech_chunks = 3
    jev._turn_silence_after_speech = 1
    jev._turn_chunks_since_eval = 2
    jev._last_turn_complete_prob = 0.72
    jev._turn_eval_settled_on_silence = True
    jev._barge_chunks = [np.array([0.7, 0.8], dtype=np.float32)]
    jev._barge_samples = 5120
    jev._barge_speech_chunks = 2
    jev._barge_silence_after_speech = 1
    jev._last_barge_in_prob = 0.41
    jev._last_is_backchannel = True

    snap_a = jev.snapshot_state()
    assert isinstance(snap_a, JevStateSnapshot)

    # Reset and mutate heavily for Stream B
    jev.restore_state(None)
    assert fake_vad.token == "init"
    assert fake_vad.num_chunks == 0
    assert jev._turn_speech_chunks == 0
    assert jev._barge_samples == 0
    assert jev._pending_pcm.size == 0

    fake_vad.token = "stream-b-kv"
    fake_vad.num_chunks = 99
    jev._pending_pcm = np.array([-0.9], dtype=np.float32)
    jev._last_assistant_speaking = True
    jev._turn_speech_chunks = 11
    jev._last_turn_complete_prob = 0.05
    jev._last_is_backchannel = False

    # Restore Stream A and verify every single one of the 16 fields + VAD state
    jev.restore_state(snap_a)
    assert fake_vad.token == "stream-a-kv"
    assert fake_vad.num_chunks == 7
    assert np.allclose(jev._pending_pcm, [0.1, 0.2])
    assert len(jev._pre_roll) == 1 and np.allclose(jev._pre_roll[0], [0.3, 0.4])
    assert jev._last_assistant_speaking is False
    assert len(jev._turn_chunks) == 1 and np.allclose(jev._turn_chunks[0], [0.5, 0.6])
    assert jev._turn_samples == 2560
    assert jev._turn_speech_chunks == 3
    assert jev._turn_silence_after_speech == 1
    assert jev._turn_chunks_since_eval == 2
    assert jev._last_turn_complete_prob == pytest.approx(0.72)
    assert jev._turn_eval_settled_on_silence is True
    assert len(jev._barge_chunks) == 1 and np.allclose(jev._barge_chunks[0], [0.7, 0.8])
    assert jev._barge_samples == 5120
    assert jev._barge_speech_chunks == 2
    assert jev._barge_silence_after_speech == 1
    assert jev._last_barge_in_prob == pytest.approx(0.41)
    assert jev._last_is_backchannel is True

    with pytest.raises(TypeError):
        jev.restore_state({"not": "a snapshot"})


# ---------------------------------------------------------------------------
# 4. PluginRegistry Entry-Point Discovery (All 6 Speech Plugins)
# ---------------------------------------------------------------------------


def test_plugin_registry_discovers_all_6_speech_plugins_and_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify default discovery (local pyproject.toml fallback / installed entry points)
    default_reg = PluginRegistry()
    assert default_reg.discover_entry_points() >= 6
    for kind, pid in (
        ("asr", "qwen3-mlx"),
        ("asr", "remote-http"),
        ("turn_detector", "qwen-jev-mlx"),
        ("turn_detector", "remote-http"),
        ("tts", "qwen3-mlx"),
        ("tts", "remote-http"),
    ):
        assert default_reg.has(kind, pid), f"Default discovery missing {kind}:{pid}"

    reg = PluginRegistry()
    loaded = reg.discover_entry_points(pyproject_path=REPO_ROOT / "pyproject.toml")
    assert loaded >= 6

    expected = [
        ("asr", "qwen3-mlx", ("qwen3", "mlx-qwen3-asr")),
        ("asr", "remote-http", ("remote", "http")),
        ("turn_detector", "qwen-jev-mlx", ("jev", "qwen-jev")),
        ("turn_detector", "remote-http", ("remote", "http")),
        ("tts", "qwen3-mlx", ("qwen3", "mlx-qwen3-tts")),
        ("tts", "remote-http", ("remote", "http")),
    ]
    for kind, plugin_id, aliases in expected:
        assert reg.has(kind, plugin_id), f"Missing {kind}:{plugin_id}"
        desc = reg.get(kind, plugin_id)
        assert desc.kind == kind
        assert desc.plugin_id == plugin_id
        for alias in aliases:
            assert reg.get(kind, alias).plugin_id == plugin_id

    # Lazy factory instantiation (no weights loaded)
    mlx_asr = reg.create("asr", "qwen3", {"language": "zh", "warmup": False})
    assert isinstance(mlx_asr, Qwen3ASRBackend)
    assert mlx_asr._default_language == "zh"

    mlx_jev = reg.create("turn_detector", "jev", {"warmup": False})
    assert isinstance(mlx_jev, QwenAudioJevBackend)

    mlx_tts = reg.create("tts", "mlx-qwen3-tts", {"voice": "Vivian", "speed": 1.3, "warmup": False})
    assert isinstance(mlx_tts, Qwen3TTSBackend)
    assert mlx_tts.default_voice == "Vivian"
    assert mlx_tts.default_speed == pytest.approx(1.3)

    rem_asr = reg.create("asr", "remote", {"remote_url": "http://127.0.0.1:8766"})
    assert isinstance(rem_asr, RemoteHttpASRBackend)
    assert rem_asr.base_url == "http://127.0.0.1:8766"

    rem_jev = reg.create("turn_detector", "http", {"remote_url": "http://127.0.0.1:8766"})
    assert isinstance(rem_jev, RemoteHttpTurnDetectorBackend)
    assert rem_jev.base_url == "http://127.0.0.1:8766"

    rem_tts = reg.create("tts", "remote", {"remote_url": "http://127.0.0.1:8766", "speed": 1.4})
    assert isinstance(rem_tts, RemoteHttpTTSBackend)
    assert rem_tts.default_speed == pytest.approx(1.4)

    # Availability checks never crash when mlx is unavailable
    monkeypatch.setitem(sys.modules, "mlx", None)
    for kind, plugin_id in (
        ("asr", "qwen3-mlx"),
        ("turn_detector", "qwen-jev-mlx"),
        ("tts", "qwen3-mlx"),
    ):
        avail = reg.check_availability(kind, plugin_id)
        assert avail.available is False
        assert avail.reason in ("missing_dependency", "unsupported_platform")

    for kind in ("asr", "turn_detector", "tts"):
        avail = reg.check_availability(kind, "remote-http")
        assert avail.available is True


# ---------------------------------------------------------------------------
# 5. Worker 4 Endpoints, Registry Resolution, Auth, Multi-Stream Isolation, Framing
# ---------------------------------------------------------------------------


def test_worker_resolves_speech_backends_via_plugin_registry() -> None:
    fake_asr = _FakeASR(loaded=False)
    fake_jev = _StatefulFakeTurnDetector(loaded=False)
    fake_tts = _FakeTTS(loaded=False)

    reg = PluginRegistry()
    reg.register(
        PluginDescriptor(
            kind="asr",
            plugin_id="fake-asr",
            display_name="Fake ASR",
            factory=lambda cfg: fake_asr,
        )
    )
    reg.register(
        PluginDescriptor(
            kind="turn_detector",
            plugin_id="fake-jev",
            display_name="Fake Jev",
            factory=lambda cfg: fake_jev,
        )
    )
    reg.register(
        PluginDescriptor(
            kind="tts",
            plugin_id="fake-tts",
            display_name="Fake TTS",
            factory=lambda cfg: fake_tts,
        )
    )

    app = create_worker_app(
        registry=reg,
        asr_plugin="fake-asr",
        turn_detector_plugin="fake-jev",
        tts_plugin="fake-tts",
        preload_models=True,
    )
    with TestClient(app) as client:
        deadline = time.monotonic() + 3.0
        resp = client.get("/v1/health")
        while resp.status_code != 200 and time.monotonic() < deadline:
            time.sleep(0.02)
            resp = client.get("/v1/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["ready"] is True
        assert body["models"]["asr"]["model_id"] == "fake/asr-v3"
        assert body["models"]["jev"]["model_id"] == "fake/jev-v3"
        assert body["models"]["tts"]["model_id"] == "fake/tts-v3"
        assert body["models"]["tts"]["supported_voices"] == ["Serena", "Vivian"]

    assert fake_asr.load_calls == 1
    assert fake_jev.load_calls == 1
    assert fake_tts.load_calls == 1


def test_worker_health_unready_and_bearer_token_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unready returns 503 on health and inference endpoints
    unready_app = create_worker_app(
        asr=_FakeASR(loaded=False),
        turn_detector=_StatefulFakeTurnDetector(loaded=True),
        tts=_FakeTTS(loaded=False),
        preload_models=False,
    )
    with TestClient(unready_app) as client:
        r = client.get("/v1/health")
        assert r.status_code == 503
        assert r.json()["ready"] is False
        assert r.json()["models"]["asr"]["ready"] is False
        assert r.json()["models"]["jev"]["ready"] is True
        assert client.post("/v1/asr", content=float32_to_pcm16_bytes(_make_tone())).status_code == 503
        assert client.post("/v1/tts/stream", json={"text": "hello"}).status_code == 503

    # Bearer auth read from DUPLEX_WORKER_TOKEN env var protects all 4 endpoints
    monkeypatch.setenv("DUPLEX_WORKER_TOKEN", "env-secret-token")
    authed_app = create_worker_app(
        asr=_FakeASR(loaded=True),
        turn_detector=_StatefulFakeTurnDetector(loaded=True),
        tts=_FakeTTS(loaded=True),
        preload_models=False,
    )
    auth_hdr = {"Authorization": "Bearer env-secret-token"}
    bad_hdr = {"Authorization": "Bearer wrong-token"}
    with TestClient(authed_app) as client:
        for method, url, kwargs in (
            ("GET", "/v1/health", {}),
            ("POST", "/v1/asr", {"content": b""}),
            ("POST", "/v1/jev/step", {"content": b""}),
            ("POST", "/v1/tts/stream", {"json": {"text": "hi"}}),
        ):
            assert client.request(method, url, **kwargs).status_code == 401
            assert client.request(method, url, headers=bad_hdr, **kwargs).status_code == 401
            assert client.request(method, url, headers=auth_hdr, **kwargs).status_code == 200


def test_worker_jev_multistream_isolation_reset_and_ttl() -> None:
    now = [100.0]
    fake_jev = _StatefulFakeTurnDetector(loaded=True)
    app = create_worker_app(
        asr=_FakeASR(loaded=True),
        turn_detector=fake_jev,
        tts=_FakeTTS(loaded=True),
        preload_models=False,
        jev_stream_ttl_s=60.0,
        jev_clock=lambda: now[0],
    )
    loud_bytes = float32_to_pcm16_bytes(_make_tone(300.0, duration_s=0.16, amp=0.25))
    quiet_bytes = float32_to_pcm16_bytes(np.zeros(2560, dtype=np.float32))

    with TestClient(app) as client:
        # Stream A: 2 loud steps -> step_count=2, speech_seen=True
        r_a1 = client.post("/v1/jev/step?stream_id=stream-a", content=loud_bytes)
        r_a2 = client.post("/v1/jev/step?stream_id=stream-a", content=loud_bytes)
        assert r_a1.status_code == 200 and r_a2.status_code == 200
        assert r_a1.json()["raw_scores"]["step_count"] == 1.0
        assert r_a2.json()["raw_scores"]["step_count"] == 2.0

        # Stream B: fresh stream -> A snapshotted, B starts at step_count=1 (quiet -> turn_complete=0.0)
        r_b1 = client.post("/v1/jev/step?stream_id=stream-b", content=quiet_bytes)
        assert r_b1.status_code == 200
        assert r_b1.json()["raw_scores"]["step_count"] == 1.0
        assert r_b1.json()["turn_complete_prob"] == 0.0

        # Stream A resumes: restored via restore_state() -> step_count=3 and speech_seen=True triggers turn_complete!
        r_a3 = client.post("/v1/jev/step?stream_id=stream-a", content=quiet_bytes)
        assert r_a3.status_code == 200
        assert r_a3.json()["raw_scores"]["step_count"] == 3.0
        assert r_a3.json()["turn_complete_prob"] == pytest.approx(0.95)

        # Stream B standalone reset=1 must NOT clobber Stream A's saved snapshot
        r_b_reset = client.post("/v1/jev/step?stream_id=stream-b&reset=1", content=b"")
        assert r_b_reset.status_code == 200
        assert r_b_reset.json()["raw_scores"]["reset"] == 1.0

        # Stream A still resumes at step_count=4
        r_a4 = client.post("/v1/jev/step?stream_id=stream-a", content=loud_bytes)
        assert r_a4.status_code == 200
        assert r_a4.json()["raw_scores"]["step_count"] == 4.0

        assert fake_jev.snapshot_calls >= 3
        assert fake_jev.restore_calls >= 3

        # Advance clock past 60s TTL -> Stream A expires and resets cleanly to step_count=1
        now[0] += 61.0
        r_a_expired = client.post("/v1/jev/step?stream_id=stream-a", content=quiet_bytes)
        assert r_a_expired.status_code == 200
        assert r_a_expired.json()["raw_scores"]["step_count"] == 1.0
        assert r_a_expired.json()["turn_complete_prob"] == 0.0


def test_worker_jev_lru_eviction_and_stateless_detector_fallback() -> None:
    now = [10.0]
    fake_jev = _StatefulFakeTurnDetector(loaded=True)
    app = create_worker_app(
        asr=_FakeASR(loaded=True),
        turn_detector=fake_jev,
        tts=_FakeTTS(loaded=True),
        preload_models=False,
        jev_max_streams=2,
        jev_clock=lambda: now[0],
    )
    loud_bytes = float32_to_pcm16_bytes(_make_tone(300.0, duration_s=0.16, amp=0.25))

    with TestClient(app) as client:
        assert client.post("/v1/jev/step?stream_id=s1", content=loud_bytes).json()["raw_scores"]["step_count"] == 1.0
        now[0] += 1.0
        assert client.post("/v1/jev/step?stream_id=s2", content=loud_bytes).json()["raw_scores"]["step_count"] == 1.0
        now[0] += 1.0
        # Adding s3 evicts LRU s1 (max_streams=2)
        assert client.post("/v1/jev/step?stream_id=s3", content=loud_bytes).json()["raw_scores"]["step_count"] == 1.0
        now[0] += 1.0
        # s1 was evicted -> starts fresh at step_count=1
        assert client.post("/v1/jev/step?stream_id=s1", content=loud_bytes).json()["raw_scores"]["step_count"] == 1.0

    # Stateless TurnDetectorBackend (inheriting default snapshot_state() -> None)
    class _StatelessDetector(TurnDetectorBackend):
        model_id = "fake/stateless-jev"

        def __init__(self) -> None:
            self._loaded = True
            self.reset_calls = 0

        def load(self) -> None:
            self._loaded = True

        def step(self, pcm_16k_chunk: np.ndarray, assistant_speaking: bool = False) -> JevDecision:
            return JevDecision(0.2, 0.0, 0.8)

        def reset(self) -> None:
            self.reset_calls += 1

    stateless = _StatelessDetector()
    app_stateless = create_worker_app(
        asr=_FakeASR(loaded=True),
        jev=stateless,
        tts=_FakeTTS(loaded=True),
        preload_models=False,
    )
    with TestClient(app_stateless) as client:
        # First stream: no spurious reset
        assert client.post("/v1/jev/step?stream_id=a", content=loud_bytes).status_code == 200
        assert stateless.reset_calls == 0
        # Same stream: still no reset
        assert client.post("/v1/jev/step?stream_id=a", content=loud_bytes).status_code == 200
        assert stateless.reset_calls == 0
        # Different stream: restore_state(None) triggers reset()
        assert client.post("/v1/jev/step?stream_id=b", content=loud_bytes).status_code == 200
        assert stateless.reset_calls == 1


def test_speech_package_lazy_exports_do_not_eagerly_import_mlx_or_fastapi() -> None:
    script = """
import sys
import afterslowly.speech
import afterslowly.speech.plugins
import afterslowly.speech.mlx

for heavy in ("mlx", "mlx_audio", "mlx_qwen3_asr", "mlx_qwen_audio_jev", "fastapi", "uvicorn"):
    assert heavy not in sys.modules, f"{heavy} eagerly imported!"

# Lazy attribute access resolves expected public symbols
from afterslowly.speech import (
    RemoteHttpASRBackend,
    RemoteHttpTTSBackend,
    RemoteHttpTurnDetectorBackend,
    create_worker_app,
    decode_wav_bytes_16k_mono,
    load_wav_16k_mono,
    resample_pcm,
    run_worker,
)
from afterslowly.speech.mlx import (
    Qwen3ASRBackend,
    Qwen3TTSBackend,
    QwenAudioJevBackend,
    StreamingWSOLA,
)
assert callable(create_worker_app) and callable(run_worker)
assert callable(resample_pcm) and callable(decode_wav_bytes_16k_mono)
assert callable(load_wav_16k_mono)
assert Qwen3ASRBackend and QwenAudioJevBackend and Qwen3TTSBackend and StreamingWSOLA
assert RemoteHttpASRBackend and RemoteHttpTurnDetectorBackend and RemoteHttpTTSBackend
for mlx_mod in ("mlx", "mlx_audio", "mlx_qwen3_asr", "mlx_qwen_audio_jev"):
    assert mlx_mod not in sys.modules, f"{mlx_mod} eagerly imported on class access!"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_worker_asr_and_chunked_tts_framing_and_body_limits() -> None:
    fake_asr = _FakeASR(loaded=True)
    fake_tts = _FakeTTS(loaded=True, chunks_per_clause=3)
    app = create_worker_app(
        asr=fake_asr,
        turn_detector=_StatefulFakeTurnDetector(loaded=True),
        tts=fake_tts,
        preload_models=False,
        max_asr_body_bytes=4096,
    )
    with TestClient(app) as client:
        # ASR body limit returns 413
        too_big = b"\x00" * 5000
        assert client.post("/v1/asr", content=too_big).status_code == 413

        # ASR empty body returns empty transcript without hitting backend
        empty_r = client.post("/v1/asr?is_final=0", content=b"")
        assert empty_r.status_code == 200
        assert empty_r.json()["text"] == ""
        assert empty_r.json()["is_final"] is False
        assert len(fake_asr.calls) == 0

        # TTS chunked <II framing verification
        tts_r = client.post(
            "/v1/tts/stream",
            json={"text": "Hello world.", "voice": "Serena", "speed": 1.25},
        )
        assert tts_r.status_code == 200
        assert tts_r.headers["x-sample-rate"] == "24000"
        assert tts_r.headers["x-model-id"] == "fake/tts-v3"

        raw = tts_r.content
        offset = 0
        frames: list[tuple[int, np.ndarray]] = []
        while offset < len(raw):
            flags, num_bytes = struct.unpack_from(TTS_FRAME_HEADER_FMT, raw, offset)
            offset += TTS_FRAME_HEADER_SIZE
            pcm_bytes = raw[offset : offset + num_bytes]
            offset += num_bytes
            frames.append((flags, pcm16_bytes_to_float32(pcm_bytes)))

        assert offset == len(raw)
        assert len(frames) == 3
        assert frames[0][0] == 0 and frames[0][1].size == 1200
        assert frames[1][0] == 0 and frames[1][1].size == 1200
        assert frames[2][0] == TTS_FLAG_IS_LAST and frames[2][1].size == 1200


def test_run_worker_invokes_uvicorn_with_configured_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_uvicorn_run(
        app: Any,
        *,
        host: str,
        port: int,
        log_level: str,
        timeout_keep_alive: int,
    ) -> None:
        captured["app"] = app
        captured["host"] = host
        captured["port"] = port
        captured["log_level"] = log_level
        captured["timeout_keep_alive"] = timeout_keep_alive

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", _fake_uvicorn_run)
    run_worker(
        "127.0.0.1",
        8799,
        preload_models=False,
        token="cli-tok",
        asr_plugin="fake-asr",
        log_level="WARNING",
    )

    assert isinstance(captured["app"], FastAPI)
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8799
    assert captured["log_level"] == "warning"
    assert captured["timeout_keep_alive"] == 65
    assert captured["app"].state.worker_state.asr_plugin == "fake-asr"


# ---------------------------------------------------------------------------
# 6. Full remote_http.py Round-Trip Against ASGI worker.py (httpx.ASGITransport)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_remote_http_roundtrip_against_asgi_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_V3_WORKER_TOKEN", "lan-secret-123")

    fake_asr = _FakeASR(loaded=True)
    fake_jev = _StatefulFakeTurnDetector(loaded=True)
    fake_tts = _FakeTTS(loaded=True, chunks_per_clause=3)
    worker_app = create_worker_app(
        asr=fake_asr,
        turn_detector=fake_jev,
        tts=fake_tts,
        preload_models=False,
        token="lan-secret-123",
    )
    transport = httpx.ASGITransport(app=worker_app)

    # Wrong token fails health load
    bad_asr = RemoteHttpASRBackend(
        base_url="http://worker.local",
        token="wrong",
        transport=transport,
    )
    with pytest.raises(RuntimeError, match="401"):
        await bad_asr.aload()
    await bad_asr.aclose()

    # Valid token via token_env
    asr = RemoteHttpASRBackend(
        base_url="http://worker.local",
        token_env="TEST_V3_WORKER_TOKEN",
        transport=transport,
    )
    jev_a = RemoteHttpTurnDetectorBackend(
        base_url="http://worker.local",
        token_env="TEST_V3_WORKER_TOKEN",
        stream_id="client-a",
        transport=transport,
    )
    jev_b = RemoteHttpTurnDetectorBackend(
        base_url="http://worker.local",
        token_env="TEST_V3_WORKER_TOKEN",
        stream_id="client-b",
        transport=transport,
    )
    tts = RemoteHttpTTSBackend(
        base_url="http://worker.local",
        token_env="TEST_V3_WORKER_TOKEN",
        voice="Serena",
        speed=1.4,
        transport=transport,
    )

    try:
        await asr.aload()
        await jev_a.aload()
        await jev_b.aload()
        await tts.aload()

        assert asr.is_loaded and asr.model_id == "fake/asr-v3"
        assert jev_a.is_loaded and jev_a.model_id == "fake/jev-v3"
        assert tts.is_loaded and tts.supported_voices == ["Serena", "Vivian"]

        # --- ASR round-trip (silence skip + incremental chunk + resample + reset) ---
        silent = np.zeros(1600, dtype=np.float32)
        assert (await asr.atranscribe(silent)).text == ""
        assert len(fake_asr.calls) == 0

        tone_200ms = _make_tone(300.0, duration_s=0.2, sr=16000)
        tone_300ms_24k = _make_tone(300.0, duration_s=0.3, sr=24000)
        r1 = await asr.atranscribe_chunk(tone_200ms, is_final=False, language="zh")
        assert r1.is_final is False
        assert r1.text == "transcript-200ms"
        assert r1.language == "zh"

        r2 = await asr.atranscribe_chunk(
            tone_300ms_24k, sample_rate=24000, is_final=True, language="zh"
        )
        assert r2.is_final is True
        assert r2.text == "transcript-500ms"

        await asr.areset()
        r3 = await asr.atranscribe_chunk(tone_200ms, is_final=True)
        assert r3.text == "transcript-200ms"

        # --- Turn Detector round-trip (RMS pre-gate + multi-stream isolation + piggyback reset) ---
        quiet = np.zeros(2560, dtype=np.float32)
        loud = _make_tone(280.0, duration_s=0.16, sr=16000, amp=0.25)

        gated = await jev_a.astep(quiet, assistant_speaking=False)
        assert gated.raw_scores.get("gated") == 1.0
        assert len(fake_jev.steps) == 0

        # Client A starts speaking -> step_count=1
        da1 = await jev_a.astep(loud, assistant_speaking=False)
        assert da1.speech_prob >= 0.9
        assert da1.raw_scores["step_count"] == 1.0

        # Client B speaks independently -> step_count=1
        db1 = await jev_b.astep(loud, assistant_speaking=False)
        assert db1.speech_prob >= 0.9
        assert db1.raw_scores["step_count"] == 1.0

        # Client A pauses -> restores A's state (step_count=2) and detects turn_complete!
        da2 = await jev_a.astep(quiet, assistant_speaking=False)
        assert da2.raw_scores["step_count"] == 2.0
        assert da2.turn_complete_prob >= 0.9

        # Client A resets locally (0ms) and piggybacks reset=1 on next speech
        resets_before = fake_jev.reset_calls
        await jev_a.areset()
        assert fake_jev.reset_calls == resets_before
        da3 = await jev_a.astep(loud, assistant_speaking=False)
        assert da3.raw_scores["step_count"] == 1.0
        assert fake_jev.reset_calls == resets_before + 1

        # --- TTS round-trip (streaming clauses, dynamic speed, cancel) ---
        async def _clauses() -> AsyncIterator[str]:
            yield "第一句测试完成。"
            yield "第二句也准备好了！"

        chunks = [
            c
            async for c in tts.synthesize_stream(
                _clauses(),
                speed=lambda: 1.55,
            )
        ]
        assert len(fake_tts.requests) == 2
        assert fake_tts.requests[0]["speed"] == pytest.approx(1.55)
        assert fake_tts.requests[0]["voice"] == "Serena"
        assert len(chunks) == 6
        assert chunks[0].clause_index == 1 and chunks[0].is_clause_start is True
        assert chunks[2].is_clause_end is True and chunks[2].is_final is False
        assert chunks[3].clause_index == 2 and chunks[3].is_clause_start is True
        assert chunks[-1].is_clause_end is True and chunks[-1].is_final is True
        assert all(c.sample_rate == 24000 for c in chunks)

        # Asyncio & threading event cancellation
        slow_tts = _FakeTTS(loaded=True, chunks_per_clause=20, chunk_delay_s=0.02)
        slow_worker = create_worker_app(
            asr=fake_asr,
            turn_detector=fake_jev,
            tts=slow_tts,
            preload_models=False,
        )
        remote_slow = RemoteHttpTTSBackend(
            base_url="http://slow.local",
            transport=httpx.ASGITransport(app=slow_worker),
        )
        try:
            await remote_slow.aload()
            ev_async = asyncio.Event()
            got_async: list[TTSChunk] = []
            async for ch in remote_slow.synthesize_stream("测试异步打断取消。", ev_async):
                got_async.append(ch)
                if len(got_async) == 2:
                    ev_async.set()
            assert len(got_async) == 2

            ev_thread = threading.Event()
            got_thread: list[TTSChunk] = []
            async for ch in remote_slow.synthesize_stream("测试线程事件取消。", ev_thread):
                got_thread.append(ch)
                if len(got_thread) == 1:
                    ev_thread.set()
            assert len(got_thread) == 1
        finally:
            await remote_slow.aclose()
    finally:
        await asr.aclose()
        await jev_a.aclose()
        await jev_b.aclose()
        await tts.aclose()


@pytest.mark.asyncio
async def test_remote_http_tts_fragmented_binary_frame_reassembly() -> None:
    frame1 = struct.pack(TTS_FRAME_HEADER_FMT, 0, 8) + float32_to_pcm16_bytes(
        np.array([0.5, -0.5, 0.25, -0.25], dtype=np.float32)
    )
    frame2 = struct.pack(TTS_FRAME_HEADER_FMT, TTS_FLAG_IS_LAST, 4) + float32_to_pcm16_bytes(
        np.array([0.1, -0.1], dtype=np.float32)
    )
    wire = frame1 + frame2

    class _ByteChunkStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            for i in range(0, len(wire), 3):
                yield wire[i : i + 3]

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/health":
            return httpx.Response(
                200,
                json={
                    "ready": True,
                    "models": {
                        "tts": {
                            "ready": True,
                            "model_id": "frag-tts",
                            "sample_rate": 24000,
                            "supported_voices": ["Serena"],
                        }
                    },
                },
            )
        return httpx.Response(
            200,
            headers={"X-Sample-Rate": "24000"},
            stream=_ByteChunkStream(),
        )

    tts = RemoteHttpTTSBackend(
        base_url="http://frag.local",
        transport=httpx.MockTransport(_handler),
    )
    try:
        await tts.aload()
        chunks = [c async for c in tts.synthesize_stream("分片帧重组测试。")]
        assert len(chunks) == 2
        assert chunks[0].samples.size == 4 and chunks[0].is_final is False
        assert chunks[1].samples.size == 2 and chunks[1].is_final is True
    finally:
        await tts.aclose()


# ---------------------------------------------------------------------------
# 7. Phase P0 Regressions (Capabilities, Cancel Leak, Jev Tail Silence, TTFA Log)
# ---------------------------------------------------------------------------


def test_asr_backend_capabilities_and_remote_turn_detector_gate_invariants() -> None:
    mlx_asr = Qwen3ASRBackend(warmup=False)
    assert mlx_asr.supports_streaming is True
    assert mlx_asr.capabilities == ASRCapabilities(
        supports_streaming=True,
        supports_language_hint=True,
        internal_empty_fallback=True,
    )
    assert mlx_asr.capabilities.to_dict()["internal_empty_fallback"] is True

    assert RemoteHttpASRBackend.supports_streaming is False
    remote_asr = RemoteHttpASRBackend(base_url="http://worker.local")
    assert remote_asr.supports_streaming is False
    assert remote_asr.capabilities == ASRCapabilities(
        supports_streaming=False,
        supports_language_hint=True,
        internal_empty_fallback=False,
    )
    assert remote_asr.capabilities.to_dict() == {
        "supports_streaming": False,
        "supports_language_hint": True,
        "internal_empty_fallback": False,
    }

    # Conservative RMS gate (0.004) and trailing-silence passthrough stay intact
    remote_jev = RemoteHttpTurnDetectorBackend(base_url="http://worker.local")
    assert remote_jev.rms_gate == pytest.approx(0.004)
    quiet = np.zeros(2560, dtype=np.float32)
    loud = _make_tone(280.0, duration_s=0.16, sr=16000, amp=0.05)

    _, _, gated = remote_jev._prepare_step(quiet, assistant_speaking=False)
    assert gated is not None and gated.raw_scores.get("gated") == 1.0

    arr, _, gated_loud = remote_jev._prepare_step(loud, assistant_speaking=False)
    assert gated_loud is None and arr is not None
    remote_jev._record_decision(
        JevDecision(turn_complete_prob=0.1, barge_in_prob=0.0, speech_prob=0.9),
        assistant_speaking=False,
    )
    # Trailing silence after speech must still pass through for turn_complete evaluation
    tail_arr, _, tail_gated = remote_jev._prepare_step(quiet, assistant_speaking=False)
    assert tail_gated is None and tail_arr is not None


@pytest.mark.asyncio
async def test_remote_http_tts_cancel_has_zero_pending_task_leak() -> None:
    loop = asyncio.get_running_loop()
    loop_errors: list[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/health":
            return httpx.Response(
                200,
                json={
                    "ready": True,
                    "models": {
                        "tts": {
                            "ready": True,
                            "model_id": "remote-tts",
                            "sample_rate": 24000,
                            "supported_voices": ["Serena"],
                        }
                    },
                },
            )
        return httpx.Response(200, headers={"X-Sample-Rate": "24000"}, content=b"")

    tts = RemoteHttpTTSBackend(
        base_url="http://cancel-test.local",
        transport=httpx.MockTransport(_handler),
    )
    try:
        await tts.aload()

        for cancel_event in (asyncio.Event(), threading.Event()):
            blocker = asyncio.Event()
            entered = asyncio.Event()

            async def _blocked_text_stream() -> AsyncIterator[str]:
                entered.set()
                await blocker.wait()
                yield "不会到达的文本。"

            async def _consume() -> None:
                async for _chunk in tts.synthesize_stream(
                    _blocked_text_stream(), cancel_event
                ):
                    pass

            baseline_tasks = set(asyncio.all_tasks())
            consumer = asyncio.create_task(_consume())
            await entered.wait()
            # Allow synthesize_stream to enter _next_clause() -> await asyncio.wait(...)
            await asyncio.sleep(0.03)

            consumer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await consumer

            await asyncio.sleep(0)
            gc.collect()
            leaked = set(asyncio.all_tasks()) - baseline_tasks
            assert leaked == set(), f"Leaked pending tasks: {leaked}"
            assert loop_errors == [], f"Unexpected event loop errors: {loop_errors}"
    finally:
        loop.set_exception_handler(prev_handler)
        await tts.aclose()


@pytest.mark.asyncio
async def test_qwen3_tts_cancel_has_zero_pending_task_leak() -> None:
    loop = asyncio.get_running_loop()
    loop_errors: list[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))

    tts = Qwen3TTSBackend(warmup=False)
    tts._loaded = True
    tts._model = object()
    try:
        blocker = asyncio.Event()
        entered = asyncio.Event()
        cancel_event = asyncio.Event()

        async def _blocked_text_stream() -> AsyncIterator[str]:
            entered.set()
            await blocker.wait()
            yield "不会到达的文本。"

        async def _consume() -> None:
            async for _chunk in tts.synthesize_stream(
                _blocked_text_stream(), cancel_event
            ):
                pass

        baseline_tasks = set(asyncio.all_tasks())
        consumer = asyncio.create_task(_consume())
        await entered.wait()
        # Allow synthesize_stream to suspend inside await asyncio.wait({get_task, cancel_watch_task})
        await asyncio.sleep(0.03)

        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer

        await asyncio.sleep(0)
        gc.collect()
        leaked = set(asyncio.all_tasks()) - baseline_tasks
        assert leaked == set(), f"Leaked pending tasks: {leaked}"
        assert loop_errors == [], f"Unexpected event loop errors: {loop_errors}"

        # Also verify cancel_event.set() path cleans up cleanly with zero leaks
        blocker2 = asyncio.Event()
        entered2 = asyncio.Event()
        cancel_event2 = asyncio.Event()

        async def _blocked_text_stream2() -> AsyncIterator[str]:
            entered2.set()
            await blocker2.wait()
            yield "不会到达。"

        async def _consume2() -> list[TTSChunk]:
            return [
                c
                async for c in tts.synthesize_stream(
                    _blocked_text_stream2(), cancel_event2
                )
            ]

        baseline_tasks2 = set(asyncio.all_tasks())
        consumer2 = asyncio.create_task(_consume2())
        await entered2.wait()
        await asyncio.sleep(0.03)
        cancel_event2.set()
        assert await consumer2 == []

        await asyncio.sleep(0)
        gc.collect()
        leaked2 = set(asyncio.all_tasks()) - baseline_tasks2
        assert leaked2 == set(), f"Leaked pending tasks on cancel_event: {leaked2}"
        assert loop_errors == [], f"Unexpected event loop errors: {loop_errors}"
    finally:
        loop.set_exception_handler(prev_handler)


def test_qwen_audio_jev_trailing_silence_zeroes_barge_in_prob_but_settles_backchannel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _SeqVadSession:
        def __init__(self, probs: list[float]) -> None:
            self._probs = list(probs)
            self.resets = 0

        def step_chunk_2560(self, chunk: np.ndarray) -> float:
            return self._probs.pop(0) if self._probs else 0.0

        def reset(self) -> None:
            self.resets += 1

    loud = _make_tone(300.0, duration_s=0.16, sr=16000, amp=0.25)
    quiet = np.zeros(2560, dtype=np.float32)

    # Case 1: trailing silence frame (is_speech=False) must NOT emit non-zero barge_in_prob
    jev = QwenAudioJevBackend(warmup=False)
    jev._loaded = True
    jev._vad_session = _SeqVadSession([0.92, 0.06, 0.04])  # type: ignore[assignment]
    monkeypatch.setattr(
        jev,
        "evaluate_barge_in",
        lambda _pcm: {
            "barge_in_prob": 0.84,
            "is_backchannel": 0.0,
            "is_non_speech": 0.0,
            "backchannel_noul": 0.12,
            "substantive_noul": 0.88,
            "substantive_choice": 0.72,
            "backchannel_choice": 0.18,
            "non_speech_choice": 0.10,
        },
    )

    d1 = jev.step(loud, assistant_speaking=True)
    assert d1.speech_prob == pytest.approx(0.92)
    assert d1.barge_in_prob == pytest.approx(0.84)
    assert d1.is_backchannel is False

    # Trailing silence frame 1 & 2: barge_in_prob must be zeroed so silence never starts barge-in
    d2 = jev.step(quiet, assistant_speaking=True)
    assert d2.speech_prob == pytest.approx(0.06)
    assert d2.barge_in_prob == 0.0
    assert d2.is_backchannel is False
    assert jev._last_barge_in_prob == 0.0

    d3 = jev.step(quiet, assistant_speaking=True)
    assert d3.speech_prob == pytest.approx(0.04)
    assert d3.barge_in_prob == 0.0
    assert d3.is_backchannel is False
    assert jev._last_barge_in_prob == 0.0

    # Case 2: trailing silence frame still settles is_backchannel=True while keeping barge_in_prob=0.0
    jev.reset()
    jev._vad_session = _SeqVadSession([0.88, 0.05])  # type: ignore[assignment]
    monkeypatch.setattr(
        jev,
        "evaluate_barge_in",
        lambda _pcm: {
            "barge_in_prob": 0.16,
            "is_backchannel": 1.0,
            "is_non_speech": 0.0,
            "backchannel_noul": 0.84,
            "substantive_noul": 0.16,
            "substantive_choice": 0.10,
            "backchannel_choice": 0.85,
            "non_speech_choice": 0.05,
        },
    )

    bc1 = jev.step(loud, assistant_speaking=True)
    assert bc1.is_backchannel is False
    assert bc1.barge_in_prob == pytest.approx(0.16)

    bc2 = jev.step(quiet, assistant_speaking=True)
    assert bc2.is_backchannel is True
    assert bc2.barge_in_prob == 0.0
    assert jev._last_barge_in_prob == 0.0


def test_worker_tts_stream_logs_ttfa_once_on_first_audio_chunk(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_tts = _FakeTTS(loaded=True, chunks_per_clause=3)
    app = create_worker_app(
        asr=_FakeASR(loaded=True),
        turn_detector=_StatefulFakeTurnDetector(loaded=True),
        tts=fake_tts,
        preload_models=False,
    )
    with caplog.at_level(logging.INFO, logger="afterslowly.speech.worker"):
        with TestClient(app) as client:
            resp = client.post(
                "/v1/tts/stream",
                json={"text": "Hello world.", "voice": "Serena", "speed": 1.25},
            )
            assert resp.status_code == 200

            resp_default_speed = client.post(
                "/v1/tts/stream",
                json={"text": "你好世界"},
            )
            assert resp_default_speed.status_code == 200

    ttfa_logs = [
        rec.getMessage()
        for rec in caplog.records
        if rec.name == "afterslowly.speech.worker"
        and rec.getMessage().startswith("worker_tts_ttfa ")
    ]
    assert len(ttfa_logs) == 2
    assert "ttfa_ms=" in ttfa_logs[0]
    assert "chars=12" in ttfa_logs[0]
    assert "speed=1.25" in ttfa_logs[0]
    assert "ttfa_ms=" in ttfa_logs[1]
    assert "chars=4" in ttfa_logs[1]
    assert "speed=1.00" in ttfa_logs[1]
