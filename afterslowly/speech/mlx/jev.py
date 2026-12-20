"""Real-time full-duplex audio decision backend powered by Qwen-Audio-3.1-Jev-Tiny on MLX.

Architecture
------------
Uses ``FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny`` (927M dense Qwen3.5-0.8B + block-causal
Qwen3 audio encoder + Choice/Noul/Score decision heads) running natively on Apple
Silicon Metal GPU via ``mlx-qwen-audio-jev`` (custom Metal GatedDeltaNet kernel,
FP32 recurrent SSM state + incremental KV cache, zero torch/transformers dependency).

Three real Jev decision primitives cooperate at 160 ms (2560-sample @ 16 kHz) stride:
1. **Lightweight RMS Acoustic Pre-Gate** (<0.1 ms): Skips neural execution during pure
   silence when no turn or barge-in utterance is active, preserving GPU headroom for
   concurrent local ASR and TTS while keeping Jev streaming state clean.
2. **Streaming Speech Activity (`<decide_streaming>` Noul head)**: Uses a persistent
   incremental KV+SSM cache session to emit real-time ``speech_prob`` every 160 ms.
3. **Prefix-Cached Clip-Level Smart Turn Completion & Barge-In / Backchannel (`<decide>`)**:
   Pre-computes the system+user prompt KV/SSM prefix cache once at ``load()`` time so
   in-memory waveform queries (Smart Turn Completion Noul + Barge-In vs. Backchannel
   Choice/Noul) run without disk I/O and without re-prefilling the prompt tokens.

Multi-stream multiplexing is supported natively via :meth:`QwenAudioJevBackend.snapshot_state`
and :meth:`QwenAudioJevBackend.restore_state`, eliminating private attribute reflection.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import os
import threading
import time
from typing import Any

import numpy as np

from afterslowly.core.audio_utils import compute_rms
from afterslowly.core.interfaces import JevBackend, JevDecision

logger = logging.getLogger(__name__)

DEFAULT_JEV_MODEL_ID = "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny"
SAMPLE_RATE = 16000
CHUNK_SAMPLES = 2560  # 160 ms at 16 kHz


@dataclass(frozen=True, slots=True)
class JevQuerySpec:
    """Prompt specification for a Jev decision primitive."""

    task: str  # "noul" or "choice"
    question_id: str
    question: str
    criteria: dict[str, str] | list[str]
    streaming: bool = False


# Official Qwen-Audio-3.1-Jev-Tiny streaming speech activity prompt
STREAMING_VAD_SPEC = JevQuerySpec(
    task="noul",
    question_id="vad",
    question="Is human speech active now?",
    criteria={
        "true": "Human speech is active now.",
        "false": "No human speech is active now.",
    },
    streaming=True,
)

# Official Qwen-Audio-3.1-Jev-Tiny SmartTurn-v3.2 turn completion prompt
TURN_COMPLETION_SPEC = JevQuerySpec(
    task="noul",
    question_id="turn_completion",
    question="Has the speaker finished their current conversational turn by the end of this audio?",
    criteria={
        "true": "The speaker has finished their turn.",
        "false": "The speaker has not finished their turn.",
    },
    streaming=False,
)

# Backchannel / filler Noul proposition (empirically calibrated across ZH & EN)
BACKCHANNEL_NOUL_SPEC = JevQuerySpec(
    task="noul",
    question_id="backchannel_noul",
    question=(
        "Is the speaker only making a brief listener backchannel or filler sound "
        "like uh-huh, mm-hmm, or 嗯嗯?"
    ),
    criteria={
        "true": "The speaker is only making a brief backchannel or filler sound.",
        "false": "The speaker is saying a substantive statement, question, or command.",
    },
    streaming=False,
)

# 3-way Utterance Type Choice primitive (separates substantive interruption / backchannel / non-speech)
UTTERANCE_TYPE_CHOICE_SPEC = JevQuerySpec(
    task="choice",
    question_id="utterance_type",
    question="Which type of utterance is in audio_0?",
    criteria=[
        "Substantive question, command, or interruption",
        "Brief passive backchannel like uh-huh, okay, or 嗯嗯",
        "Non-speech sound or silence",
    ],
    streaming=False,
)

# Backward-compatible aliases
BARGE_IN_NOUL_SPEC = BACKCHANNEL_NOUL_SPEC
BARGE_IN_CHOICE_SPEC = UTTERANCE_TYPE_CHOICE_SPEC


@dataclass(slots=True)
class JevStateSnapshot:
    """Explicit per-stream state snapshot for :class:`QwenAudioJevBackend`."""

    vad_state: Any
    pending_pcm: np.ndarray
    pre_roll: deque[np.ndarray]
    last_assistant_speaking: bool | None
    turn_chunks: list[np.ndarray]
    turn_samples: int
    turn_speech_chunks: int
    turn_silence_after_speech: int
    turn_chunks_since_eval: int
    last_turn_complete_prob: float
    turn_eval_settled_on_silence: bool
    barge_chunks: list[np.ndarray]
    barge_samples: int
    barge_speech_chunks: int
    barge_silence_after_speech: int
    last_barge_in_prob: float
    last_is_backchannel: bool


def _sanitize_pcm(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples)
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    else:
        arr = arr.astype(np.float32, copy=False)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1, dtype=np.float32)
    if arr.size > 0 and not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _snapshot_cache(cache: list[Any], mx: Any) -> list[Any]:
    """Create an immutable, trimmed snapshot of MLX KVCache / SSMCache layers."""
    from mlx_qwen_audio_jev.backbone import KVCache, SSMCache

    snaps: list[Any] = []
    for layer_cache in cache:
        if isinstance(layer_cache, KVCache):
            snap = KVCache(step=layer_cache.step)
            if layer_cache.keys is not None and layer_cache.offset > 0:
                k = layer_cache.keys[..., : layer_cache.offset, :]
                v = layer_cache.values[..., : layer_cache.offset, :]
                mx.eval(k, v)
                snap.keys = k
                snap.values = v
                snap.offset = layer_cache.offset
            snaps.append(snap)
        elif isinstance(layer_cache, SSMCache):
            snap = SSMCache()
            if layer_cache.conv_state is not None:
                mx.eval(layer_cache.conv_state)
                snap.conv_state = layer_cache.conv_state
            if layer_cache.ssm_state is not None:
                mx.eval(layer_cache.ssm_state)
                snap.ssm_state = layer_cache.ssm_state
            snaps.append(snap)
        else:
            raise TypeError(f"Unsupported cache layer type: {type(layer_cache)!r}")
    return snaps


def _clone_cache(snapshot: list[Any]) -> list[Any]:
    """Instantiate a fresh mutable cache list backed by immutable snapshot arrays."""
    from mlx_qwen_audio_jev.backbone import KVCache, SSMCache

    cloned: list[Any] = []
    for snap in snapshot:
        if isinstance(snap, KVCache):
            c = KVCache(step=snap.step)
            c.keys = snap.keys
            c.values = snap.values
            c.offset = snap.offset
            cloned.append(c)
        elif isinstance(snap, SSMCache):
            c = SSMCache()
            c.conv_state = snap.conv_state
            c.ssm_state = snap.ssm_state
            cloned.append(c)
        else:
            raise TypeError(f"Unsupported snapshot cache type: {type(snap)!r}")
    return cloned


class _PrefixCachedClipEvaluator:
    """Fast in-memory clip-level Jev evaluator reusing a prefilled system+user KV/SSM cache."""

    def __init__(self, model: Any, processor: Any, spec: JevQuerySpec) -> None:
        import mlx.core as mx
        from mlx_qwen_audio_jev.protocol import DECISION_TOKEN, _prompt_bundle

        self.model = model
        self.processor = processor
        self.spec = spec
        self._mx = mx

        bundle = _prompt_bundle(
            spec.task,
            spec.question,
            spec.criteria,
            spec.question_id,
            [{"id": "audio_0", "role": "input"}],
            {},
            ["<|audio_start|><|FUNAUDIO:0|><|audio_end|>"],
            streaming=False,
        )
        system_content = bundle["example"]["messages"][0]["content"]
        prefix_text = (
            f"<|im_start|>system\n{system_content}<|im_end|>\n"
            f"<|im_start|>user\n<|audio_start|>"
        )
        suffix_text = f"<|audio_end|>{DECISION_TOKEN}"

        encode = processor.tokenizer.encode
        self.prefix_ids: list[int] = encode(prefix_text, add_special_tokens=False)
        self.suffix_ids: list[int] = encode(suffix_text, add_special_tokens=False)
        if not self.suffix_ids or self.suffix_ids[-1] != processor.decision_token_id:
            raise ValueError(f"Suffix failed to end with {DECISION_TOKEN}")

        q_meta = bundle["request"]["questions"][spec.question_id]
        self.criteria = q_meta["criteria"]
        self.option_names: list[str] = (
            list(self.criteria.keys())
            if isinstance(self.criteria, dict)
            else list(self.criteria)
        )

        # Prefill the constant prompt prefix once and snapshot its KV+SSM cache
        decoder = model._decoder
        cache = decoder.make_cache()
        prefix_arr = mx.array([self.prefix_ids], dtype=mx.int32)
        _ = decoder(prefix_arr, cache=cache)
        self._prefix_snapshot = _snapshot_cache(cache, mx)

        self._suffix_embeds = decoder.embed_tokens(
            mx.array([self.suffix_ids], dtype=mx.int32)
        )
        mx.eval(self._suffix_embeds)

    def encode_waveform(self, pcm_16k: np.ndarray) -> Any:
        """Convert 1D 16 kHz float32 waveform into adapted audio embeddings `[1, T_tok, H]`."""
        wav = _sanitize_pcm(pcm_16k)
        # Ensure at least 400 samples (25ms) so Whisper STFT produces >= 2 mel frames
        if wav.size < 400:
            wav = np.pad(wav, (0, 400 - wav.size), mode="constant")
        features, lengths = self.processor.frontend(wav[None, :], [int(wav.size)])
        feat0 = features[0]  # [128, frames]
        frames = int(lengths[0].item())
        speech = [feat0[:, :frames].transpose(1, 0)]  # [frames, 128]
        acoustic = self.model.encode_audio(speech)[0]  # [T_tok, hidden]
        return acoustic[None, :, :].astype(self._suffix_embeds.dtype)

    def evaluate_from_audio_embeds(self, audio_embeds: Any) -> float | dict[str, float]:
        """Run the cached decoder on pre-encoded audio embeddings and read the Jev head."""
        mx = self._mx
        max_audio_tokens = (
            self.processor.max_length - len(self.prefix_ids) - len(self.suffix_ids)
        )
        if max_audio_tokens <= 0:
            raise ValueError("Prompt prefix exceeds processor max_length")
        if audio_embeds.shape[1] > max_audio_tokens:
            audio_embeds = audio_embeds[:, -max_audio_tokens:, :]

        tail_embeds = mx.concatenate([audio_embeds, self._suffix_embeds], axis=1)
        cache = _clone_cache(self._prefix_snapshot)
        hidden = self.model._decoder(inputs_embeds=tail_embeds, cache=cache)
        state = hidden[:, -1, :]
        heads = self.model.jev_decision_head

        if self.spec.task == "noul":
            logit = heads.noul(state).squeeze(-1)
            prob = mx.sigmoid(logit[0].astype(mx.float32))
            mx.eval(prob)
            return float(prob.item())

        if self.spec.task == "choice":
            count = len(self.option_names)
            logits = heads.choice(state)[0, :count].astype(mx.float32)
            probs = mx.softmax(logits, axis=-1)
            mx.eval(probs)
            return dict(
                zip(self.option_names, [float(p) for p in probs.tolist()], strict=True)
            )

        raise ValueError(f"Unsupported task {self.spec.task!r}")

    def evaluate_waveform(self, pcm_16k: np.ndarray) -> float | dict[str, float]:
        """Convenience: encode waveform and evaluate decision head in one call."""
        audio_embeds = self.encode_waveform(pcm_16k)
        return self.evaluate_from_audio_embeds(audio_embeds)


class _FastStreamingVADSession:
    """Streaming 160 ms Jev VAD session with instant prefix-snapshot resets."""

    def __init__(
        self, model: Any, processor: Any, spec: JevQuerySpec = STREAMING_VAD_SPEC
    ) -> None:
        import mlx.core as mx
        from mlx_qwen_audio_jev.processor import stream_prefix
        from mlx_qwen_audio_jev.protocol import _prompt_bundle

        self.model = model
        self.processor = processor
        self.spec = spec
        self._mx = mx

        bundle = _prompt_bundle(
            spec.task,
            spec.question,
            spec.criteria,
            spec.question_id,
            [{"id": "audio_0", "role": "input"}],
            {},
            [],
            streaming=True,
        )
        self.prefix_ids, self.marker_id = stream_prefix(processor, data=bundle)
        self.max_chunks = max(16, (processor.max_length - len(self.prefix_ids)) // 2 - 4)

        decoder = model._decoder
        cache = decoder.make_cache()
        _ = decoder(mx.array([self.prefix_ids], dtype=mx.int32), cache=cache)
        self._prefix_snapshot = _snapshot_cache(cache, mx)
        self._marker_embed = decoder.embed_tokens(
            mx.array([[self.marker_id]], dtype=mx.int32)
        )
        mx.eval(self._marker_embed)

        self._cache: list[Any] = _clone_cache(self._prefix_snapshot)
        self.num_chunks: int = 0

    def reset(self) -> None:
        self._cache = _clone_cache(self._prefix_snapshot)
        self.num_chunks = 0

    def snapshot_state(self) -> tuple[list[Any], int]:
        """Capture an immutable copy of the streaming KV/SSM cache and chunk counter."""
        return (_snapshot_cache(self._cache, self._mx), self.num_chunks)

    def restore_state(self, snapshot: tuple[list[Any], int] | None) -> None:
        """Restore streaming KV/SSM cache from a previous :meth:`snapshot_state`."""
        if snapshot is None:
            self.reset()
            return
        cache_snap, num_chunks = snapshot
        self._cache = _clone_cache(cache_snap)
        self.num_chunks = int(num_chunks)

    def step_chunk_2560(self, chunk_2560: np.ndarray) -> float:
        """Advance streaming VAD by one exact 2560-sample (160 ms) 16 kHz chunk."""
        from mlx_qwen_audio_jev.processor import chunk_features

        if self.num_chunks >= self.max_chunks:
            self.reset()

        mx = self._mx
        feats = chunk_features(self.processor, chunk_2560)
        audio_emb = self.model.encode_audio(feats)[0][None, :, :].astype(
            self._marker_embed.dtype
        )
        step_embeds = mx.concatenate([audio_emb, self._marker_embed], axis=1)
        hidden = self.model._decoder(inputs_embeds=step_embeds, cache=self._cache)
        state = hidden[:, 1, :]
        logit = self.model.jev_decision_head.noul(state).squeeze(-1)
        prob = mx.sigmoid(logit[0].astype(mx.float32))
        mx.eval(prob)
        self.num_chunks += 1
        return float(prob.item())


class QwenAudioJevBackend(JevBackend):
    """Local ``Qwen-Audio-3.1-Jev-Tiny`` streaming full-duplex decision backend.

    Conforms strictly to :class:`afterslowly.core.interfaces.TurnDetectorBackend`.
    """

    model_id: str = DEFAULT_JEV_MODEL_ID
    sample_rate: int = SAMPLE_RATE
    step_ms: int = 160

    def __init__(
        self,
        model_id: str | None = None,
        *,
        dtype: str = "bfloat16",
        quantize_bits: int | None = None,
        local_files_only: bool = False,
        rms_gate: float = 0.004,
        vad_speech_threshold: float = 0.45,
        min_turn_speech_chunks: int = 2,
        max_turn_audio_seconds: float = 10.0,
        max_barge_in_audio_seconds: float = 3.5,
        turn_eval_every_speech_chunks: int = 3,
        backchannel_noul_threshold: float = 0.60,
        non_speech_choice_threshold: float = 0.45,
        use_barge_in_choice_fusion: bool = True,
        warmup: bool = True,
    ) -> None:
        self.model_id = model_id or os.environ.get(
            "DUPLEX_JEV_MODEL_ID", DEFAULT_JEV_MODEL_ID
        )
        env_q = os.environ.get("DUPLEX_JEV_QUANTIZE_BITS")
        if quantize_bits is None and env_q is not None and env_q.strip() != "":
            quantize_bits = (
                int(env_q)
                if env_q.strip().lower() not in ("none", "0", "bf16")
                else None
            )
        elif quantize_bits is None:
            quantize_bits = 8
        self.dtype = dtype
        self.quantize_bits = quantize_bits
        self.local_files_only = local_files_only

        self.rms_gate = float(rms_gate)
        self.vad_speech_threshold = float(vad_speech_threshold)
        self.min_turn_speech_chunks = int(min_turn_speech_chunks)
        self.max_turn_samples = int(max_turn_audio_seconds * self.sample_rate)
        self.max_barge_in_samples = int(max_barge_in_audio_seconds * self.sample_rate)
        self.turn_eval_every_speech_chunks = max(1, int(turn_eval_every_speech_chunks))
        self.backchannel_noul_threshold = float(backchannel_noul_threshold)
        self.non_speech_choice_threshold = float(non_speech_choice_threshold)
        self.use_barge_in_choice_fusion = bool(use_barge_in_choice_fusion)
        self.warmup = bool(warmup)

        self._loaded = False
        self._lock = threading.RLock()
        self._model: Any = None
        self._processor: Any = None
        self._checkpoint_dir: Any = None

        self._vad_session: _FastStreamingVADSession | None = None
        self._turn_evaluator: _PrefixCachedClipEvaluator | None = None
        self._barge_choice_evaluator: _PrefixCachedClipEvaluator | None = None
        self._barge_noul_evaluator: _PrefixCachedClipEvaluator | None = None

        # Streaming state (16 explicit per-stream state attributes)
        self._pending_pcm = np.empty(0, dtype=np.float32)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=2)
        self._last_assistant_speaking: bool | None = None

        # Listening / turn-completion rolling state
        self._turn_chunks: list[np.ndarray] = []
        self._turn_samples: int = 0
        self._turn_speech_chunks: int = 0
        self._turn_silence_after_speech: int = 0
        self._turn_chunks_since_eval: int = 0
        self._last_turn_complete_prob: float = 0.0
        self._turn_eval_settled_on_silence: bool = False

        # Speaking / barge-in rolling state
        self._barge_chunks: list[np.ndarray] = []
        self._barge_samples: int = 0
        self._barge_speech_chunks: int = 0
        self._barge_silence_after_speech: int = 0
        self._last_barge_in_prob: float = 0.0
        self._last_is_backchannel: bool = False

    def load(self) -> None:
        """Load Qwen-Audio-3.1-Jev-Tiny on Apple Silicon MLX and prefill prompt caches."""
        with self._lock:
            if self._loaded:
                return
            t0 = time.perf_counter()
            from mlx_qwen_audio_jev import JevProcessor, load_model

            logger.info(
                "Loading Jev model %s (dtype=%s, quantize_bits=%s)...",
                self.model_id,
                self.dtype,
                self.quantize_bits,
            )
            model, config, root = load_model(
                self.model_id,
                dtype=self.dtype,
                quantize_bits=self.quantize_bits,
                local_files_only=self.local_files_only,
            )
            if config.variant != "tiny":
                raise ValueError(
                    "Streaming JevBackend requires Qwen-Audio-3.1-Jev-Tiny, "
                    f"got variant={config.variant!r}"
                )
            processor = JevProcessor.from_pretrained(root, max_length=2048)

            self._model = model
            self._processor = processor
            self._checkpoint_dir = root

            # Build prefilled prefix-cached evaluators (one-time prompt prefill)
            self._vad_session = _FastStreamingVADSession(
                model, processor, STREAMING_VAD_SPEC
            )
            self._turn_evaluator = _PrefixCachedClipEvaluator(
                model, processor, TURN_COMPLETION_SPEC
            )
            self._barge_choice_evaluator = _PrefixCachedClipEvaluator(
                model, processor, BARGE_IN_CHOICE_SPEC
            )
            self._barge_noul_evaluator = _PrefixCachedClipEvaluator(
                model, processor, BARGE_IN_NOUL_SPEC
            )

            if self.warmup:
                self._run_warmup()

            self._reset_state_locked()
            self._loaded = True
            logger.info(
                "Loaded Jev model %s from %s in %.2fs",
                self.model_id,
                root,
                time.perf_counter() - t0,
            )

    def _run_warmup(self) -> None:
        """Compile Metal kernels once with silent dummy inputs so live steps have low jitter."""
        dummy_chunk = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
        assert self._vad_session is not None
        assert self._turn_evaluator is not None
        assert self._barge_choice_evaluator is not None
        assert self._barge_noul_evaluator is not None
        _ = self._vad_session.step_chunk_2560(dummy_chunk)
        self._vad_session.reset()
        dummy_emb = self._turn_evaluator.encode_waveform(dummy_chunk)
        _ = self._turn_evaluator.evaluate_from_audio_embeds(dummy_emb)
        _ = self._barge_choice_evaluator.evaluate_from_audio_embeds(dummy_emb)
        _ = self._barge_noul_evaluator.evaluate_from_audio_embeds(dummy_emb)

    def reset(self) -> None:
        """Reset streaming KV/SSM cache and rolling audio buffers for a fresh turn."""
        with self._lock:
            self._reset_state_locked()

    def snapshot_state(self) -> JevStateSnapshot:
        """Capture an isolated snapshot of all 16 streaming state fields and VAD cache."""
        with self._lock:
            vad_state = (
                self._vad_session.snapshot_state()
                if self._vad_session is not None
                else None
            )
            return JevStateSnapshot(
                vad_state=vad_state,
                pending_pcm=self._pending_pcm.copy(),
                pre_roll=deque(
                    (c.copy() for c in self._pre_roll),
                    maxlen=self._pre_roll.maxlen,
                ),
                last_assistant_speaking=self._last_assistant_speaking,
                turn_chunks=[c.copy() for c in self._turn_chunks],
                turn_samples=self._turn_samples,
                turn_speech_chunks=self._turn_speech_chunks,
                turn_silence_after_speech=self._turn_silence_after_speech,
                turn_chunks_since_eval=self._turn_chunks_since_eval,
                last_turn_complete_prob=self._last_turn_complete_prob,
                turn_eval_settled_on_silence=self._turn_eval_settled_on_silence,
                barge_chunks=[c.copy() for c in self._barge_chunks],
                barge_samples=self._barge_samples,
                barge_speech_chunks=self._barge_speech_chunks,
                barge_silence_after_speech=self._barge_silence_after_speech,
                last_barge_in_prob=self._last_barge_in_prob,
                last_is_backchannel=self._last_is_backchannel,
            )

    def restore_state(self, snapshot: Any) -> None:
        """Restore streaming state previously captured by :meth:`snapshot_state`.

        Passing ``None`` resets the backend to a clean initial state.
        """
        with self._lock:
            if snapshot is None:
                self._reset_state_locked()
                return
            if not isinstance(snapshot, JevStateSnapshot):
                raise TypeError(
                    f"Expected JevStateSnapshot or None, got {type(snapshot).__name__}"
                )
            if self._vad_session is not None:
                self._vad_session.restore_state(snapshot.vad_state)
            self._pending_pcm = snapshot.pending_pcm.copy()
            self._pre_roll = deque(
                (c.copy() for c in snapshot.pre_roll),
                maxlen=snapshot.pre_roll.maxlen,
            )
            self._last_assistant_speaking = snapshot.last_assistant_speaking
            self._turn_chunks = [c.copy() for c in snapshot.turn_chunks]
            self._turn_samples = snapshot.turn_samples
            self._turn_speech_chunks = snapshot.turn_speech_chunks
            self._turn_silence_after_speech = snapshot.turn_silence_after_speech
            self._turn_chunks_since_eval = snapshot.turn_chunks_since_eval
            self._last_turn_complete_prob = snapshot.last_turn_complete_prob
            self._turn_eval_settled_on_silence = snapshot.turn_eval_settled_on_silence
            self._barge_chunks = [c.copy() for c in snapshot.barge_chunks]
            self._barge_samples = snapshot.barge_samples
            self._barge_speech_chunks = snapshot.barge_speech_chunks
            self._barge_silence_after_speech = snapshot.barge_silence_after_speech
            self._last_barge_in_prob = snapshot.last_barge_in_prob
            self._last_is_backchannel = snapshot.last_is_backchannel

    def _reset_state_locked(self) -> None:
        if self._vad_session is not None:
            self._vad_session.reset()
        self._pending_pcm = np.empty(0, dtype=np.float32)
        self._pre_roll.clear()
        self._last_assistant_speaking = None
        self._clear_turn_buffer_locked()
        self._clear_barge_buffer_locked()

    def _clear_turn_buffer_locked(self) -> None:
        self._turn_chunks.clear()
        self._turn_samples = 0
        self._turn_speech_chunks = 0
        self._turn_silence_after_speech = 0
        self._turn_chunks_since_eval = 0
        self._last_turn_complete_prob = 0.0
        self._turn_eval_settled_on_silence = False

    def _clear_barge_buffer_locked(self) -> None:
        self._barge_chunks.clear()
        self._barge_samples = 0
        self._barge_speech_chunks = 0
        self._barge_silence_after_speech = 0
        self._last_barge_in_prob = 0.0
        self._last_is_backchannel = False

    def _append_turn_chunk_locked(self, chunk: np.ndarray) -> None:
        self._turn_chunks.append(chunk)
        self._turn_samples += int(chunk.size)
        while self._turn_samples > self.max_turn_samples and len(self._turn_chunks) > 1:
            dropped = self._turn_chunks.pop(0)
            self._turn_samples -= int(dropped.size)

    def _append_barge_chunk_locked(self, chunk: np.ndarray) -> None:
        self._barge_chunks.append(chunk)
        self._barge_samples += int(chunk.size)
        while (
            self._barge_samples > self.max_barge_in_samples
            and len(self._barge_chunks) > 1
        ):
            dropped = self._barge_chunks.pop(0)
            self._barge_samples -= int(dropped.size)

    def _ensure_loaded_locked(self) -> None:
        if not self._loaded:
            self.load()

    # ------------------------------------------------------------------
    # Public clip-level diagnostic / evaluation helpers (real Jev heads)
    # ------------------------------------------------------------------

    def evaluate_turn_completion(self, pcm_16k: np.ndarray) -> float:
        """Evaluate Smart Turn Completion Noul probability on an in-memory 16 kHz clip."""
        with self._lock:
            self._ensure_loaded_locked()
            assert self._turn_evaluator is not None
            return float(self._turn_evaluator.evaluate_waveform(pcm_16k))

    def evaluate_barge_in(self, pcm_16k: np.ndarray) -> dict[str, float]:
        """Evaluate Smart Barge-In vs. Backchannel probabilities on an in-memory 16 kHz clip.

        Combines two real Jev decision heads over a single shared audio-encoder forward pass:
        1. ``BACKCHANNEL_NOUL_SPEC`` (Noul head): directly estimates P(brief backchannel/filler).
        2. ``UTTERANCE_TYPE_CHOICE_SPEC`` (Choice head): separates substantive interruption vs.
           passive backchannel vs. non-speech noise/hum.
        """
        with self._lock:
            self._ensure_loaded_locked()
            assert self._barge_choice_evaluator is not None
            assert self._barge_noul_evaluator is not None

            audio_embeds = self._barge_noul_evaluator.encode_waveform(pcm_16k)
            p_backchannel_noul = float(
                self._barge_noul_evaluator.evaluate_from_audio_embeds(audio_embeds)
            )
            p_substantive_noul = 1.0 - p_backchannel_noul

            if self.use_barge_in_choice_fusion:
                choice_probs = self._barge_choice_evaluator.evaluate_from_audio_embeds(
                    audio_embeds
                )
                assert isinstance(choice_probs, dict)
                vals = list(choice_probs.values())
                p_substantive_choice = float(vals[0])
                p_backchannel_choice = float(vals[1])
                p_non_speech = float(vals[2])
            else:
                p_substantive_choice = p_substantive_noul
                p_backchannel_choice = p_backchannel_noul
                p_non_speech = 0.0

            is_non_speech = p_non_speech >= self.non_speech_choice_threshold
            is_backchannel = (not is_non_speech) and (
                p_backchannel_noul >= self.backchannel_noul_threshold
            )

            if is_non_speech:
                barge_prob = 0.0
            elif is_backchannel:
                # Calibrated low barge-in probability when Jev identifies passive backchannel
                barge_prob = p_substantive_noul * (1.0 - p_non_speech)
            else:
                # Substantive interruption: combine Noul (primary) + Choice substantive score
                barge_prob = (
                    0.75 * p_substantive_noul + 0.25 * p_substantive_choice
                ) * (1.0 - p_non_speech)

            return {
                "barge_in_prob": float(np.clip(barge_prob, 0.0, 1.0)),
                "is_backchannel": 1.0 if is_backchannel else 0.0,
                "is_non_speech": 1.0 if is_non_speech else 0.0,
                "backchannel_noul": p_backchannel_noul,
                "substantive_noul": p_substantive_noul,
                "substantive_choice": p_substantive_choice,
                "backchannel_choice": p_backchannel_choice,
                "non_speech_choice": p_non_speech,
            }

    # ------------------------------------------------------------------
    # Streaming 160 ms JevBackend.step() entrypoint
    # ------------------------------------------------------------------

    def step(
        self,
        pcm_16k_chunk: np.ndarray,
        assistant_speaking: bool = False,
    ) -> JevDecision:
        """Process one 16 kHz float32 mono chunk (nominally 160 ms = 2560 samples)."""
        t0 = time.perf_counter()
        arr = _sanitize_pcm(pcm_16k_chunk)

        with self._lock:
            self._ensure_loaded_locked()

            # Reset opposite-mode buffers cleanly on mode transitions
            if (
                self._last_assistant_speaking is not None
                and self._last_assistant_speaking != assistant_speaking
            ):
                if assistant_speaking:
                    self._clear_turn_buffer_locked()
                else:
                    self._clear_barge_buffer_locked()
                if self._vad_session is not None:
                    self._vad_session.reset()
                self._pending_pcm = np.empty(0, dtype=np.float32)
            self._last_assistant_speaking = assistant_speaking

            if arr.size == 0:
                return JevDecision(
                    turn_complete_prob=0.0,
                    barge_in_prob=0.0,
                    speech_prob=0.0,
                    is_backchannel=False,
                    raw_scores={"rms": 0.0, "gated": 1.0},
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            # Frame to exact 2560-sample (160 ms) steps if caller sends non-2560 chunks
            if self._pending_pcm.size > 0:
                combined = np.concatenate([self._pending_pcm, arr])
            else:
                combined = arr

            if combined.size < CHUNK_SAMPLES:
                # Buffer sub-160ms micro-chunks without crashing; return quick RMS-gated status
                self._pending_pcm = combined.copy()
                rms = compute_rms(combined)
                return JevDecision(
                    turn_complete_prob=(
                        self._last_turn_complete_prob if not assistant_speaking else 0.0
                    ),
                    barge_in_prob=(
                        self._last_barge_in_prob if assistant_speaking else 0.0
                    ),
                    speech_prob=0.0,
                    is_backchannel=(
                        self._last_is_backchannel if assistant_speaking else False
                    ),
                    raw_scores={
                        "rms": rms,
                        "gated": 1.0,
                        "buffered_samples": float(combined.size),
                    },
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            n_full = combined.size // CHUNK_SAMPLES
            rem = combined.size % CHUNK_SAMPLES
            self._pending_pcm = (
                combined[n_full * CHUNK_SAMPLES :].copy()
                if rem > 0
                else np.empty(0, dtype=np.float32)
            )

            decision: JevDecision | None = None
            for i in range(n_full):
                chunk = combined[i * CHUNK_SAMPLES : (i + 1) * CHUNK_SAMPLES]
                if assistant_speaking:
                    decision = self._step_assistant_speaking_locked(chunk)
                else:
                    decision = self._step_user_listening_locked(chunk)

            assert decision is not None
            decision.latency_ms = (time.perf_counter() - t0) * 1000.0
            return decision

    def _step_user_listening_locked(self, chunk: np.ndarray) -> JevDecision:
        """Process one 160 ms chunk while IDLE or LISTENING (assistant_speaking=False)."""
        assert self._vad_session is not None
        assert self._turn_evaluator is not None

        rms = compute_rms(chunk)
        has_energy = rms >= self.rms_gate

        # Fast RMS pre-gate: pure idle silence before any speech in this turn -> skip GPU
        if self._turn_speech_chunks == 0 and not has_energy:
            self._pre_roll.append(chunk)
            return JevDecision(
                turn_complete_prob=0.0,
                barge_in_prob=0.0,
                speech_prob=0.0,
                is_backchannel=False,
                raw_scores={"rms": rms, "gated": 1.0},
            )

        # Sustained silence after turn completion has already settled on silence -> skip GPU
        if (
            self._turn_speech_chunks > 0
            and not has_energy
            and self._turn_eval_settled_on_silence
            and self._turn_silence_after_speech >= 3
        ):
            self._turn_silence_after_speech += 1
            return JevDecision(
                turn_complete_prob=self._last_turn_complete_prob,
                barge_in_prob=0.0,
                speech_prob=0.0,
                is_backchannel=False,
                raw_scores={
                    "rms": rms,
                    "gated": 1.0,
                    "jev_turn_noul": self._last_turn_complete_prob,
                    "silence_chunks": float(self._turn_silence_after_speech),
                },
            )

        # Active acoustic frame or trailing post-speech pause -> run streaming Jev VAD
        speech_prob = self._vad_session.step_chunk_2560(chunk)
        is_speech = speech_prob >= self.vad_speech_threshold

        raw_scores: dict[str, float] = {
            "rms": rms,
            "gated": 0.0,
            "vad_speech_prob": speech_prob,
        }

        if is_speech:
            if self._turn_speech_chunks == 0 and self._pre_roll:
                for pre in self._pre_roll:
                    self._append_turn_chunk_locked(pre)
                self._pre_roll.clear()
            self._append_turn_chunk_locked(chunk)
            self._turn_speech_chunks += 1
            self._turn_silence_after_speech = 0
            self._turn_chunks_since_eval += 1
            self._turn_eval_settled_on_silence = False
        elif self._turn_speech_chunks > 0:
            # Post-speech pause / silence chunk: append to give Smart Turn pause cues
            self._append_turn_chunk_locked(chunk)
            self._turn_silence_after_speech += 1
        else:
            # Non-speech transient above RMS floor while idle (e.g. click/noise)
            self._pre_roll.append(chunk)
            return JevDecision(
                turn_complete_prob=0.0,
                barge_in_prob=0.0,
                speech_prob=speech_prob,
                is_backchannel=False,
                raw_scores=raw_scores,
            )

        # Decide whether to run Jev Smart Turn Completion on this step
        turn_complete_prob = self._last_turn_complete_prob
        should_eval_turn = False
        if self._turn_speech_chunks >= self.min_turn_speech_chunks:
            if not is_speech:
                # User just paused or stopped speaking -> evaluate Smart Turn immediately!
                should_eval_turn = True
            elif self._turn_chunks_since_eval >= self.turn_eval_every_speech_chunks:
                # Periodic turn-completion tracking during continuous speech
                should_eval_turn = True

        if should_eval_turn:
            utterance = (
                np.concatenate(self._turn_chunks)
                if len(self._turn_chunks) > 1
                else self._turn_chunks[0]
            )
            raw_turn_prob = float(self._turn_evaluator.evaluate_waveform(utterance))
            self._turn_chunks_since_eval = 0
            raw_scores["jev_turn_noul"] = raw_turn_prob
            raw_scores["utterance_sec"] = float(utterance.size) / float(self.sample_rate)

            # While user is STILL actively speaking strongly on this frame, damp premature cutoff
            if is_speech and speech_prob >= 0.75 and rms >= self.rms_gate * 1.5:
                turn_complete_prob = min(raw_turn_prob, 0.55)
            else:
                turn_complete_prob = raw_turn_prob

            self._last_turn_complete_prob = turn_complete_prob
            if not is_speech and not has_energy and self._turn_silence_after_speech >= 2:
                self._turn_eval_settled_on_silence = True
        else:
            # Not enough speech yet or active mid-word speech between periodic checks
            if is_speech:
                turn_complete_prob = min(self._last_turn_complete_prob, 0.35)
            else:
                turn_complete_prob = 0.0

        return JevDecision(
            turn_complete_prob=float(np.clip(turn_complete_prob, 0.0, 1.0)),
            barge_in_prob=0.0,
            speech_prob=float(np.clip(speech_prob, 0.0, 1.0)),
            is_backchannel=False,
            raw_scores=raw_scores,
        )

    def _step_assistant_speaking_locked(self, chunk: np.ndarray) -> JevDecision:
        """Process one 160 ms chunk while assistant is THINKING or SPEAKING."""
        assert self._vad_session is not None

        rms = compute_rms(chunk)
        has_energy = rms >= self.rms_gate

        # Fast RMS pre-gate: pure silence while assistant talks -> zero GPU usage!
        if self._barge_speech_chunks == 0 and not has_energy:
            self._pre_roll.append(chunk)
            return JevDecision(
                turn_complete_prob=0.0,
                barge_in_prob=0.0,
                speech_prob=0.0,
                is_backchannel=False,
                raw_scores={"rms": rms, "gated": 1.0},
            )

        # Active energy or brief tail right after candidate interruption -> streaming VAD
        speech_prob = self._vad_session.step_chunk_2560(chunk)
        is_speech = speech_prob >= self.vad_speech_threshold

        raw_scores: dict[str, float] = {
            "rms": rms,
            "gated": 0.0,
            "vad_speech_prob": speech_prob,
        }

        if is_speech:
            if self._barge_speech_chunks == 0 and self._pre_roll:
                for pre in self._pre_roll:
                    self._append_barge_chunk_locked(pre)
                self._pre_roll.clear()
            self._append_barge_chunk_locked(chunk)
            self._barge_speech_chunks += 1
            self._barge_silence_after_speech = 0
        elif self._barge_speech_chunks > 0:
            self._append_barge_chunk_locked(chunk)
            self._barge_silence_after_speech += 1
            if self._barge_silence_after_speech >= 3:
                # Candidate burst ended (e.g. finished backchannel "嗯嗯"); clean state for next cue
                self._clear_barge_buffer_locked()
                self._vad_session.reset()
                return JevDecision(
                    turn_complete_prob=0.0,
                    barge_in_prob=0.0,
                    speech_prob=speech_prob,
                    is_backchannel=False,
                    raw_scores=raw_scores,
                )
        else:
            # Non-speech transient (cough/bump/echo) while assistant talks -> ignore
            self._pre_roll.append(chunk)
            return JevDecision(
                turn_complete_prob=0.0,
                barge_in_prob=0.0,
                speech_prob=speech_prob,
                is_backchannel=False,
                raw_scores=raw_scores,
            )

        # Evaluate Jev Barge-In vs. Backchannel on the accumulated candidate speech window
        candidate = (
            np.concatenate(self._barge_chunks)
            if len(self._barge_chunks) > 1
            else self._barge_chunks[0]
        )
        barge_scores = self.evaluate_barge_in(candidate)
        # Trailing silence frames (is_speech=False) are only evaluated to settle
        # is_backchannel and must never emit a non-zero barge_in_prob.
        barge_in_prob = barge_scores["barge_in_prob"] if is_speech else 0.0
        raw_is_backchannel = barge_scores["is_backchannel"] >= 0.5

        p_bc = barge_scores["backchannel_noul"]
        is_backchannel = raw_is_backchannel and (
            (self._barge_silence_after_speech >= 2)
            or (self._barge_silence_after_speech >= 1 and p_bc >= 0.78)
            or (self._barge_speech_chunks >= 2 and p_bc >= 0.88)
        )

        self._last_barge_in_prob = barge_in_prob
        self._last_is_backchannel = is_backchannel

        raw_scores.update(
            {
                "jev_backchannel_noul": barge_scores["backchannel_noul"],
                "jev_substantive_noul": barge_scores["substantive_noul"],
                "jev_substantive_choice": barge_scores["substantive_choice"],
                "jev_backchannel_choice": barge_scores["backchannel_choice"],
                "jev_non_speech_choice": barge_scores["non_speech_choice"],
                "barge_audio_sec": float(candidate.size) / float(self.sample_rate),
            }
        )

        return JevDecision(
            turn_complete_prob=0.0,
            barge_in_prob=float(np.clip(barge_in_prob, 0.0, 1.0)),
            speech_prob=float(np.clip(speech_prob, 0.0, 1.0)),
            is_backchannel=bool(is_backchannel),
            raw_scores=raw_scores,
        )


__all__ = [
    "BACKCHANNEL_NOUL_SPEC",
    "BARGE_IN_CHOICE_SPEC",
    "BARGE_IN_NOUL_SPEC",
    "CHUNK_SAMPLES",
    "DEFAULT_JEV_MODEL_ID",
    "JevQuerySpec",
    "JevStateSnapshot",
    "QwenAudioJevBackend",
    "SAMPLE_RATE",
    "STREAMING_VAD_SPEC",
    "TURN_COMPLETION_SPEC",
    "UTTERANCE_TYPE_CHOICE_SPEC",
]
