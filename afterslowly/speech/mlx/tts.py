"""Local streaming Qwen3-TTS-0.6B backend powered by Apple Silicon MLX (``mlx-audio``).

Implements :class:`afterslowly.core.interfaces.TTSBackend` with:
- Native MLX execution of ``Qwen3-TTS-12Hz-0.6B-CustomVoice`` on Apple Silicon.
- True incremental codec-to-waveform streaming via ``speech_tokenizer.decoder.streaming_step``
  (stateful causal convolutions + transformer KV cache -> seamless chunk boundaries, low TTFA).
- Per-token-step cancellation checks (~20-40ms abort latency on barge-in) with guaranteed
  decoder streaming-state reset and mutex-serialized Metal execution so rapid barge-in turns
  never corrupt MLX state.
- Bilingual Chinese + English (and code-switching) support with configurable preset speakers.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
import contextlib
import inspect
import logging
import os
import queue
import re
import threading
import time
from typing import Any

import numpy as np

from afterslowly.core.audio_utils import ClauseChunker
from afterslowly.core.interfaces import (
    CancelEvent,
    TTSBackend,
    TTSCapabilities,
    TTSChunk,
    TextStreamInput,
    is_cancelled,
)
from afterslowly.core.spoken_text_filter import has_speakable_text
from afterslowly.speech.mlx.speed_stretch import (
    MAX_SPEED,
    MIN_SPEED,
    StreamingWSOLA,
    clamp_speed,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"
DEFAULT_VOICE = "Serena"
DEFAULT_SPEED: float = 1.0
DEFAULT_TEMPERATURE: float = 0.55
DEFAULT_TOP_K: int = 20
DEFAULT_TOP_P: float = 0.85
DEFAULT_ZH_INSTRUCT = "平静自然的标准普通话，语气柔和稳定"
DEFAULT_EN_INSTRUCT = "Calm, natural, steady and neutral tone."
SUPPORTED_VOICES: tuple[str, ...] = (
    "Serena",
    "Vivian",
    "Ryan",
    "Aiden",
    "Uncle_Fu",
    "Ono_Anna",
    "Sohee",
    "Eric",
    "Dylan",
)

_LANGUAGE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "zh": "chinese",
    "zh-cn": "chinese",
    "zh-hans": "chinese",
    "zh-tw": "chinese",
    "zh-hant": "chinese",
    "cmn": "chinese",
    "mandarin": "chinese",
    "chinese": "chinese",
    "en": "english",
    "en-us": "english",
    "en-gb": "english",
    "english": "english",
    "ja": "japanese",
    "jp": "japanese",
    "japanese": "japanese",
    "ko": "korean",
    "kr": "korean",
    "korean": "korean",
    "de": "german",
    "german": "german",
    "fr": "french",
    "french": "french",
    "es": "spanish",
    "spanish": "spanish",
    "it": "italian",
    "italian": "italian",
    "pt": "portuguese",
    "portuguese": "portuguese",
    "ru": "russian",
    "russian": "russian",
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _has_speakable_text(text: str) -> bool:
    return has_speakable_text(text)


def _sanitize_audio(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    np.clip(arr, -1.0, 1.0, out=arr)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _apply_edge_fade(
    audio: np.ndarray,
    sample_rate: int,
    *,
    fade_in_ms: float = 0.0,
    fade_out_ms: float = 0.0,
) -> np.ndarray:
    """Apply subtle linear edge ramps on clause start/end to prevent boundary clicks."""
    n = audio.shape[0]
    if n == 0 or (fade_in_ms <= 0.0 and fade_out_ms <= 0.0):
        return audio
    out = audio.copy()
    if fade_in_ms > 0.0:
        k = min(n, max(1, int(sample_rate * fade_in_ms / 1000.0)))
        out[:k] *= np.linspace(0.0, 1.0, k, dtype=np.float32)
    if fade_out_ms > 0.0:
        k = min(n, max(1, int(sample_rate * fade_out_ms / 1000.0)))
        out[-k:] *= np.linspace(1.0, 0.0, k, dtype=np.float32)
    return out


def _parse_env_speed(env_val: str | None, fallback: float = DEFAULT_SPEED) -> float:
    if not env_val:
        return clamp_speed(fallback)
    try:
        return clamp_speed(float(env_val))
    except (TypeError, ValueError):
        logger.warning("Invalid DUPLEX_TTS_SPEED=%r; using %.2f", env_val, fallback)
        return clamp_speed(fallback)


class Qwen3TTSBackend(TTSBackend):
    """Low-latency streaming Qwen3-TTS-0.6B backend using MLX (``mlx-audio``)."""

    def __init__(
        self,
        model_id: str | None = None,
        *,
        voice: str | None = None,
        language: str | None = None,
        instruct: str | None = None,
        speed: float | None = None,
        first_chunk_tokens: int = 3,
        stream_chunk_tokens: int = 6,
        temperature: float | None = DEFAULT_TEMPERATURE,
        top_k: int | None = DEFAULT_TOP_K,
        top_p: float | None = DEFAULT_TOP_P,
        repetition_penalty: float | None = None,
        max_tokens: int = 1024,
        warmup: bool = True,
        mlx_cache_limit_mb: int | None = 512,
    ) -> None:
        self.model_id: str = model_id or os.environ.get(
            "DUPLEX_TTS_MODEL_ID", DEFAULT_MODEL_ID
        )
        self.default_voice: str = voice or os.environ.get(
            "DUPLEX_TTS_VOICE", DEFAULT_VOICE
        )
        self.default_language: str | None = language or os.environ.get(
            "DUPLEX_TTS_LANGUAGE"
        )
        self.default_instruct: str | None = (
            instruct if instruct is not None else os.environ.get("DUPLEX_TTS_INSTRUCT")
        )
        self._default_speed: float = (
            clamp_speed(speed)
            if speed is not None
            else _parse_env_speed(os.environ.get("DUPLEX_TTS_SPEED"), DEFAULT_SPEED)
        )
        self.sample_rate: int = 24000

        # 12.5 codec tokens/sec => 80ms audio per token.
        self.first_chunk_tokens = max(2, int(first_chunk_tokens))
        self.stream_chunk_tokens = max(2, int(stream_chunk_tokens))
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.max_tokens = max(64, int(max_tokens))
        self._warmup = warmup
        self._mlx_cache_limit_mb = mlx_cache_limit_mb

        self._loaded: bool = False
        self._model: Any = None
        self._mx: Any = None
        self._supported_voices: list[str] = list(SUPPORTED_VOICES)
        self._voice_lookup: dict[str, str] = {v.lower(): v for v in SUPPORTED_VOICES}
        self._supported_languages: set[str] = {"auto", "chinese", "english"}
        self._suppress_tokens: list[int] | None = None
        self._gen_options: dict[str, Any] = {}
        self._model_lock = threading.Lock()

    @property
    def capabilities(self) -> TTSCapabilities:
        return TTSCapabilities(
            supports_streaming_input=True,
            supports_speed=True,
            supported_voices=tuple(self._supported_voices),
            sample_rate=self.sample_rate,
        )

    @property
    def supported_voices(self) -> list[str]:
        return list(self._supported_voices)

    @property
    def default_speed(self) -> float:
        return self._default_speed

    @default_speed.setter
    def default_speed(self, value: float) -> None:
        self._default_speed = clamp_speed(value)

    def set_default_speed(self, speed: float) -> float:
        """Update default speaking-rate multiplier clamped to ``[0.6, 2.0]``."""
        self._default_speed = clamp_speed(speed)
        return self._default_speed

    def load(self) -> None:
        """Load Qwen3-TTS-0.6B weights into MLX and warm up Metal kernels."""
        with self._model_lock:
            if self._loaded and self._model is not None:
                return

            t0 = time.perf_counter()
            import mlx.core as mx
            from mlx_audio.tts.utils import load_model

            self._mx = mx
            if self._mlx_cache_limit_mb is not None and self._mlx_cache_limit_mb > 0:
                limit_bytes = int(self._mlx_cache_limit_mb * 1024 * 1024)
                if hasattr(mx, "set_cache_limit"):
                    mx.set_cache_limit(limit_bytes)
                elif hasattr(mx, "metal") and hasattr(mx.metal, "set_cache_limit"):
                    mx.metal.set_cache_limit(limit_bytes)

            logger.info("Loading Qwen3-TTS model: %s", self.model_id)
            model = load_model(self.model_id)
            self._model = model
            self.sample_rate = int(getattr(model, "sample_rate", 24000))

            if hasattr(model, "get_supported_speakers"):
                speakers = list(model.get_supported_speakers() or [])
                if speakers:
                    self._supported_voices = speakers
                    self._voice_lookup = {s.lower(): s for s in speakers}

            if hasattr(model, "get_supported_languages"):
                langs = [lang.lower() for lang in (model.get_supported_languages() or [])]
                if langs:
                    self._supported_languages = set(langs)

            if hasattr(model, "_resolve_generation_options"):
                self._gen_options = model._resolve_generation_options(
                    self.temperature,
                    self.max_tokens,
                    self.top_k,
                    self.top_p,
                    self.repetition_penalty,
                )
            else:
                self._gen_options = {
                    "temperature": 0.9 if self.temperature is None else self.temperature,
                    "max_tokens": self.max_tokens,
                    "top_k": 50 if self.top_k is None else self.top_k,
                    "top_p": 1.0 if self.top_p is None else self.top_p,
                    "repetition_penalty": (
                        1.05
                        if self.repetition_penalty is None
                        else self.repetition_penalty
                    ),
                }

            talker_cfg = getattr(getattr(model, "config", None), "talker_config", None)
            if talker_cfg is not None:
                eos_id = talker_cfg.codec_eos_token_id
                self._suppress_tokens = [
                    i
                    for i in range(talker_cfg.vocab_size - 1024, talker_cfg.vocab_size)
                    if i != eos_id
                ]

            if self._warmup:
                self._warmup_unlocked()

            self._loaded = True
            elapsed = time.perf_counter() - t0
            logger.info(
                "Loaded Qwen3-TTS (%s) in %.2fs | sr=%d | voice=%s | voices=%s",
                self.model_id,
                elapsed,
                self.sample_rate,
                self.resolve_voice(None),
                self._supported_voices,
            )

    def _warmup_unlocked(self) -> None:
        """Run a short streaming pass to pre-compile MLX talker + vocoder graphs."""
        try:
            voice = self.resolve_voice(None)
            stop_ev = threading.Event()
            for _ in self._synthesize_segment_unlocked(
                text="你好，测试一下。",
                voice=voice,
                language="chinese",
                should_stop=stop_ev.is_set,
                max_tokens_override=16,
            ):
                pass
            self._clear_mlx_cache_unlocked()
        except Exception:
            logger.warning("Qwen3-TTS warmup failed; continuing anyway", exc_info=True)
            self._reset_decoder_state_unlocked()

    def reset(self) -> None:
        """Reset streaming vocoder buffers and clear temporary MLX cache."""
        with self._model_lock:
            self._reset_decoder_state_unlocked()
            self._clear_mlx_cache_unlocked()

    def resolve_voice(self, voice: str | None) -> str:
        """Resolve a requested voice name (case-insensitive) to a supported speaker."""
        candidate = (voice or self.default_voice or DEFAULT_VOICE).strip()
        matched = self._voice_lookup.get(candidate.lower())
        if matched is not None:
            return matched
        fallback = self._voice_lookup.get(self.default_voice.lower())
        if fallback is None and self._supported_voices:
            fallback = self._supported_voices[0]
        if fallback is None:
            fallback = DEFAULT_VOICE
        if candidate:
            logger.warning(
                "Unsupported voice %r for %s; falling back to %r (available: %s)",
                candidate,
                self.model_id,
                fallback,
                self._supported_voices,
            )
        return fallback

    def resolve_instruct(self, instruct: str | None, language: str) -> str | None:
        """Resolve a calm, consistent style instruction for the target language."""
        raw = instruct if instruct is not None else self.default_instruct
        if raw is not None:
            stripped = raw.strip()
            return stripped or None
        if language == "chinese":
            return DEFAULT_ZH_INSTRUCT
        if language == "english":
            return DEFAULT_EN_INSTRUCT
        return None

    def resolve_language(self, language: str | None, text: str) -> str:
        """Resolve canonical Qwen3-TTS language token for a text segment."""
        raw = (language if language is not None else self.default_language) or "auto"
        norm = _LANGUAGE_ALIASES.get(raw.strip().lower(), raw.strip().lower())
        if norm != "auto":
            if norm in self._supported_languages:
                return norm
            logger.warning("Unsupported language %r; using 'auto'", raw)
            return "auto"

        cjk_count = len(_CJK_RE.findall(text))
        latin_count = len(_LATIN_RE.findall(text))
        if latin_count and not cjk_count and "english" in self._supported_languages:
            return "english"
        if cjk_count and not latin_count and "chinese" in self._supported_languages:
            return "chinese"
        if cjk_count and latin_count:
            if cjk_count * 2 >= latin_count and "chinese" in self._supported_languages:
                return "chinese"
            if "english" in self._supported_languages:
                return "english"
        return "auto"

    def _reset_decoder_state_unlocked(self) -> None:
        if self._model is None:
            return
        st = getattr(self._model, "speech_tokenizer", None)
        dec = getattr(st, "decoder", None) if st is not None else None
        if dec is not None and hasattr(dec, "reset_streaming_state"):
            try:
                dec.reset_streaming_state()
            except Exception:
                logger.debug("Decoder reset_streaming_state failed", exc_info=True)

    def _clear_mlx_cache_unlocked(self) -> None:
        if self._mx is not None:
            try:
                self._mx.clear_cache()
            except Exception:
                pass

    def _supports_fast_step_loop(self) -> bool:
        model = self._model
        if model is None:
            return False
        st = getattr(model, "speech_tokenizer", None)
        dec = getattr(st, "decoder", None) if st is not None else None
        return (
            hasattr(model, "_prepare_generation_inputs")
            and hasattr(model, "_sample_token")
            and hasattr(model, "talker")
            and hasattr(model.talker, "code_predictor")
            and dec is not None
            and hasattr(dec, "streaming_step")
            and hasattr(dec, "reset_streaming_state")
        )

    def _segment_token_cap(
        self, text: str, max_tokens_override: int | None = None
    ) -> int:
        if max_tokens_override is not None:
            return max_tokens_override
        base_cap = int(self._gen_options.get("max_tokens", self.max_tokens))
        dynamic_cap = max(150, len(text) * 20)
        return min(base_cap, dynamic_cap)

    def _synthesize_segment_unlocked(
        self,
        *,
        text: str,
        voice: str,
        language: str,
        instruct: str | None = None,
        should_stop: Any,
        max_tokens_override: int | None = None,
    ) -> Iterator[tuple[np.ndarray, bool]]:
        """Yield ``(pcm_float32_chunk, is_segment_last)`` for a single speakable clause.

        Caller MUST hold ``self._model_lock``.
        """
        if should_stop():
            return

        if not self._supports_fast_step_loop():
            yield from self._synthesize_segment_fallback_unlocked(
                text=text,
                voice=voice,
                language=language,
                instruct=instruct,
                should_stop=should_stop,
            )
            return

        mx = self._mx
        model = self._model
        decoder = model.speech_tokenizer.decoder
        config = model.config.talker_config
        eos_token_id = config.codec_eos_token_id
        num_code_groups = config.num_code_groups

        temperature = float(self._gen_options["temperature"])
        top_k = int(self._gen_options["top_k"])
        top_p = float(self._gen_options["top_p"])
        repetition_penalty = float(self._gen_options["repetition_penalty"])
        effective_max_tokens = self._segment_token_cap(text, max_tokens_override)

        suppress_tokens = self._suppress_tokens
        if suppress_tokens is None:
            suppress_tokens = [
                i
                for i in range(config.vocab_size - 1024, config.vocab_size)
                if i != eos_token_id
            ]

        decoder.reset_streaming_state()
        try:
            if should_stop():
                return

            input_embeds, trailing_text_hidden, tts_pad_embed = (
                model._prepare_generation_inputs(
                    text=text,
                    language=language,
                    speaker=voice,
                    instruct=instruct,
                )
            )
            cache = model.talker.make_cache()
            code_cache = model.talker.code_predictor.make_cache()
            generated_codes: list[Any] = []
            generated_token_ids: list[int] = []
            trailing_idx = 0
            decoded_tokens = 0
            emitted_any = False

            for _step in range(effective_max_tokens):
                if should_stop():
                    return

                logits, hidden = model.talker(input_embeds, cache=cache)

                next_token = model._sample_token(
                    logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    generated_tokens=generated_token_ids if generated_token_ids else None,
                    suppress_tokens=suppress_tokens,
                )
                is_eos = next_token[0, 0] == eos_token_id

                code_tokens = [next_token]
                code_hidden = hidden[:, -1:, :]

                for c in code_cache:
                    c.keys = None
                    c.values = None
                    c.offset = 0

                for code_idx in range(num_code_groups - 1):
                    if code_idx == 0:
                        code_0_embed = model.talker.get_input_embeddings()(next_token)
                        code_input = mx.concatenate([code_hidden, code_0_embed], axis=1)
                    else:
                        code_input = model.talker.code_predictor.codec_embedding[
                            code_idx - 1
                        ](code_tokens[-1])

                    code_logits, code_cache, _ = model.talker.code_predictor(
                        code_input,
                        cache=code_cache,
                        generation_step=code_idx,
                    )
                    next_code = model._sample_token(
                        code_logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                    )
                    code_tokens.append(next_code)

                all_codes = mx.concatenate(code_tokens, axis=1)

                if trailing_idx < trailing_text_hidden.shape[1]:
                    text_embed = trailing_text_hidden[
                        :, trailing_idx : trailing_idx + 1, :
                    ]
                    trailing_idx += 1
                else:
                    text_embed = tts_pad_embed

                codec_embed = model.talker.get_input_embeddings()(next_token)
                for idx, code in enumerate(code_tokens[1:]):
                    codec_embed = (
                        codec_embed
                        + model.talker.code_predictor.codec_embedding[idx](code)
                    )

                input_embeds = text_embed + codec_embed
                mx.eval(input_embeds, is_eos)

                if should_stop():
                    return
                if is_eos.item():
                    break

                generated_token_ids.append(int(next_token[0, 0]))
                generated_codes.append(all_codes)

                target_chunk = (
                    self.first_chunk_tokens
                    if decoded_tokens == 0
                    else self.stream_chunk_tokens
                )
                if len(generated_codes) - decoded_tokens >= target_chunk:
                    if should_stop():
                        return
                    codes_chunk = mx.stack(generated_codes[decoded_tokens:], axis=1)
                    codes_for_decoder = mx.transpose(codes_chunk, (0, 2, 1))
                    mx.eval(codes_for_decoder)

                    wav = decoder.streaming_step(codes_for_decoder)
                    audio_chunk = wav.squeeze(1)[0]
                    mx.eval(audio_chunk)
                    decoded_tokens = len(generated_codes)

                    if should_stop():
                        return

                    pcm = _sanitize_audio(np.array(audio_chunk, dtype=np.float32))
                    if pcm.size > 0:
                        if not emitted_any:
                            pcm = _apply_edge_fade(
                                pcm, self.sample_rate, fade_in_ms=3.0
                            )
                            emitted_any = True
                        yield pcm, False

            # Flush remaining tokens after EOS / cap
            if not should_stop() and len(generated_codes) > decoded_tokens:
                codes_chunk = mx.stack(generated_codes[decoded_tokens:], axis=1)
                codes_for_decoder = mx.transpose(codes_chunk, (0, 2, 1))
                mx.eval(codes_for_decoder)

                wav = decoder.streaming_step(codes_for_decoder)
                audio_chunk = wav.squeeze(1)[0]
                mx.eval(audio_chunk)

                if not should_stop():
                    pcm = _sanitize_audio(np.array(audio_chunk, dtype=np.float32))
                    if pcm.size > 0:
                        fade_in = 3.0 if not emitted_any else 0.0
                        pcm = _apply_edge_fade(
                            pcm,
                            self.sample_rate,
                            fade_in_ms=fade_in,
                            fade_out_ms=5.0,
                        )
                        emitted_any = True
                        yield pcm, True
        finally:
            decoder.reset_streaming_state()

    def _synthesize_segment_fallback_unlocked(
        self,
        *,
        text: str,
        voice: str,
        language: str,
        instruct: str | None = None,
        should_stop: Any,
    ) -> Iterator[tuple[np.ndarray, bool]]:
        """Compatibility fallback using public ``model.generate_custom_voice``."""
        gen = self._model.generate_custom_voice(
            text=text,
            speaker=voice,
            language=language,
            instruct=instruct,
            stream=True,
            streaming_interval=max(0.24, self.first_chunk_tokens / 12.5),
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            max_tokens=self._segment_token_cap(text),
        )
        emitted_any = False
        try:
            for res in gen:
                if should_stop():
                    return
                pcm = _sanitize_audio(np.array(res.audio, dtype=np.float32))
                if pcm.size == 0:
                    continue
                is_last = bool(getattr(res, "is_final_chunk", False))
                fade_in = 3.0 if not emitted_any else 0.0
                fade_out = 5.0 if is_last else 0.0
                pcm = _apply_edge_fade(
                    pcm,
                    self.sample_rate,
                    fade_in_ms=fade_in,
                    fade_out_ms=fade_out,
                )
                emitted_any = True
                yield pcm, is_last
        finally:
            with contextlib.suppress(Exception):
                gen.close()
            self._reset_decoder_state_unlocked()

    async def synthesize_stream(
        self,
        text_input: TextStreamInput,
        cancel_event: CancelEvent | None = None,
        *,
        voice: str | None = None,
        language: str | None = None,
        instruct: str | None = None,
        speed: float | Callable[[], float] | None = None,
    ) -> AsyncIterator[TTSChunk]:
        """Stream synthesized :class:`TTSChunk` audio for a string or text iterator."""
        if not self._loaded or self._model is None:
            raise RuntimeError(
                "Qwen3TTSBackend is not loaded. Call load() before synthesize_stream()."
            )

        if is_cancelled(cancel_event):
            return

        resolved_voice = self.resolve_voice(voice)
        stop_event = threading.Event()

        def should_stop() -> bool:
            return stop_event.is_set() or is_cancelled(cancel_event)

        def resolve_current_speed() -> float:
            if callable(speed):
                return clamp_speed(speed())
            if speed is not None:
                return clamp_speed(speed)
            return self._default_speed

        loop = asyncio.get_running_loop()
        clause_queue: queue.Queue[tuple[str, float] | None] = queue.Queue()
        out_queue: asyncio.Queue[TTSChunk | BaseException | None] = asyncio.Queue()
        input_done_event = threading.Event()
        clause_state_lock = threading.Lock()
        clauses_enqueued = 0
        clauses_started = 0

        def _safe_put_out(item: TTSChunk | BaseException | None) -> None:
            try:
                loop.call_soon_threadsafe(out_queue.put_nowait, item)
            except RuntimeError:
                pass

        cancel_watch_task: asyncio.Task[None] | None = None
        if isinstance(cancel_event, asyncio.Event):

            async def _watch_async_cancel() -> None:
                await cancel_event.wait()
                stop_event.set()

            cancel_watch_task = asyncio.create_task(_watch_async_cancel())

        async def _feed_clauses() -> None:
            nonlocal clauses_enqueued
            chunker = ClauseChunker(
                first_clause_min_chars=6,
                clause_min_chars=12,
                clause_max_chars=75,
                clean_markdown=False,
            )

            def _emit_clause(clause: str) -> None:
                nonlocal clauses_enqueued
                cleaned = clause.strip()
                if _has_speakable_text(cleaned):
                    with clause_state_lock:
                        clauses_enqueued += 1
                    clause_queue.put((cleaned, time.perf_counter()))

            pre_chunked = bool(getattr(text_input, "pre_chunked", False))

            def _push_stream_delta(delta: str) -> None:
                if pre_chunked:
                    cleaned = delta.strip()
                    if not cleaned:
                        return
                    if len(cleaned) <= 90:
                        _emit_clause(cleaned)
                    else:
                        for c in chunker.push(cleaned):
                            _emit_clause(c)
                        for c in chunker.flush():
                            _emit_clause(c)
                    return

                if (
                    chunker._buffer
                    and chunker._buffer[-1].isascii()
                    and chunker._buffer[-1].isalnum()
                    and delta[0].isascii()
                    and delta[0].isalnum()
                    and " " in delta.strip()
                ):
                    delta = " " + delta

                emitted = chunker.push(delta)
                if emitted:
                    for c in emitted:
                        _emit_clause(c)
                elif len(delta.strip()) >= 36:
                    for c in chunker.flush():
                        _emit_clause(c)

            try:
                if isinstance(text_input, str):
                    if not should_stop():
                        for c in chunker.push(text_input):
                            _emit_clause(c)
                        for c in chunker.flush():
                            _emit_clause(c)
                elif inspect.isasyncgen(text_input) or hasattr(text_input, "__aiter__"):
                    async for delta in text_input:  # type: ignore[union-attr]
                        if should_stop():
                            break
                        if not delta:
                            continue
                        _push_stream_delta(delta)
                    if not should_stop():
                        for c in chunker.flush():
                            _emit_clause(c)
                else:
                    for delta in text_input:  # type: ignore[union-attr]
                        if should_stop():
                            break
                        if not delta:
                            continue
                        _push_stream_delta(delta)
                    if not should_stop():
                        for c in chunker.flush():
                            _emit_clause(c)
            except asyncio.CancelledError:
                stop_event.set()
                raise
            except BaseException as exc:
                _safe_put_out(exc)
            finally:
                input_done_event.set()
                clause_queue.put(None)

        def _worker_thread() -> None:
            nonlocal clauses_started
            stretcher = StreamingWSOLA(
                sample_rate=self.sample_rate,
                speed=resolve_current_speed(),
            )
            try:
                while not should_stop():
                    try:
                        item = clause_queue.get(timeout=0.02)
                    except queue.Empty:
                        continue
                    if item is None or should_stop():
                        break

                    with clause_state_lock:
                        clauses_started += 1
                        current_clause_idx = clauses_started
                    clause_text, clause_ts = item
                    resolved_lang = self.resolve_language(language, clause_text)
                    resolved_instruct = self.resolve_instruct(instruct, resolved_lang)

                    with self._model_lock:
                        if should_stop():
                            break
                        stretcher.reset()
                        stretcher.set_speed(resolve_current_speed())
                        chunk_ts = clause_ts
                        first_chunk_of_clause = True
                        flushed_clause = False
                        for pcm, is_seg_last in self._synthesize_segment_unlocked(
                            text=clause_text,
                            voice=resolved_voice,
                            language=resolved_lang,
                            instruct=resolved_instruct,
                            should_stop=should_stop,
                        ):
                            if should_stop():
                                stretcher.reset()
                                break
                            stretcher.set_speed(resolve_current_speed())
                            out_pcm = stretcher.process(pcm)
                            if is_seg_last:
                                tail_pcm = stretcher.flush()
                                flushed_clause = True
                                if out_pcm.size > 0 and tail_pcm.size > 0:
                                    out_pcm = np.concatenate((out_pcm, tail_pcm))
                                elif tail_pcm.size > 0:
                                    out_pcm = tail_pcm
                            if out_pcm.size == 0:
                                continue

                            now = time.perf_counter()
                            was_first_chunk = first_chunk_of_clause
                            latency_ms = (
                                (now - clause_ts) * 1000.0
                                if was_first_chunk
                                else (now - chunk_ts) * 1000.0
                            )
                            first_chunk_of_clause = False
                            chunk_ts = now

                            with clause_state_lock:
                                no_more_clauses = (
                                    input_done_event.is_set()
                                    and clauses_started == clauses_enqueued
                                )
                            is_stream_final = bool(is_seg_last and no_more_clauses)
                            _safe_put_out(
                                TTSChunk(
                                    samples=out_pcm,
                                    sample_rate=self.sample_rate,
                                    is_final=is_stream_final,
                                    latency_ms=latency_ms,
                                    text_segment=clause_text,
                                    clause_index=current_clause_idx,
                                    is_clause_start=was_first_chunk,
                                    is_clause_end=bool(is_seg_last),
                                )
                            )

                        # Flush remaining stretcher tail if EOS landed on an exact chunk boundary
                        if (
                            not should_stop()
                            and not flushed_clause
                            and stretcher.has_buffered_audio
                        ):
                            stretcher.set_speed(resolve_current_speed())
                            tail_pcm = stretcher.flush()
                            if tail_pcm.size > 0:
                                now = time.perf_counter()
                                was_first_chunk = first_chunk_of_clause
                                latency_ms = (
                                    (now - clause_ts) * 1000.0
                                    if was_first_chunk
                                    else (now - chunk_ts) * 1000.0
                                )
                                first_chunk_of_clause = False
                                with clause_state_lock:
                                    no_more_clauses = (
                                        input_done_event.is_set()
                                        and clauses_started == clauses_enqueued
                                    )
                                _safe_put_out(
                                    TTSChunk(
                                        samples=tail_pcm,
                                        sample_rate=self.sample_rate,
                                        is_final=bool(no_more_clauses),
                                        latency_ms=latency_ms,
                                        text_segment=clause_text,
                                        clause_index=current_clause_idx,
                                        is_clause_start=was_first_chunk,
                                        is_clause_end=True,
                                    )
                                )
                        elif should_stop():
                            stretcher.reset()
            except BaseException as exc:
                if not should_stop():
                    _safe_put_out(exc)
            finally:
                stretcher.reset()
                with self._model_lock:
                    self._reset_decoder_state_unlocked()
                    self._clear_mlx_cache_unlocked()
                _safe_put_out(None)

        feeder_task = asyncio.create_task(_feed_clauses())
        worker = threading.Thread(
            target=_worker_thread,
            name="qwen3-tts-mlx-worker",
            daemon=True,
        )
        worker.start()

        yielded_any = False
        yielded_final = False
        try:
            while True:
                if should_stop():
                    break

                if cancel_watch_task is not None:
                    get_task: asyncio.Task[TTSChunk | BaseException | None] = (
                        asyncio.create_task(out_queue.get())
                    )
                    try:
                        done, _pending = await asyncio.wait(
                            {get_task, cancel_watch_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if cancel_watch_task in done or should_stop():
                            stop_event.set()
                            if get_task in done:
                                with contextlib.suppress(
                                    asyncio.CancelledError, Exception
                                ):
                                    get_task.result()
                            break
                        item = get_task.result()
                    finally:
                        if not get_task.done():
                            get_task.cancel()
                            with contextlib.suppress(
                                asyncio.CancelledError, Exception
                            ):
                                await get_task
                else:
                    try:
                        item = await asyncio.wait_for(out_queue.get(), timeout=0.02)
                    except asyncio.TimeoutError:
                        continue

                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                if should_stop():
                    break

                yielded_any = True
                if item.is_final:
                    yielded_final = True
                yield item

            if not should_stop() and yielded_any and not yielded_final:
                yield TTSChunk(
                    samples=np.empty(0, dtype=np.float32),
                    sample_rate=self.sample_rate,
                    is_final=True,
                    latency_ms=0.0,
                )
        finally:
            stop_event.set()
            pending_tasks = [
                task
                for task in (cancel_watch_task, feeder_task)
                if task is not None and not task.done()
            ]
            for task in pending_tasks:
                task.cancel()
            for task in pending_tasks:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            clause_queue.put(None)


__all__ = [
    "DEFAULT_EN_INSTRUCT",
    "DEFAULT_MODEL_ID",
    "DEFAULT_SPEED",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TOP_K",
    "DEFAULT_TOP_P",
    "DEFAULT_VOICE",
    "DEFAULT_ZH_INSTRUCT",
    "MAX_SPEED",
    "MIN_SPEED",
    "Qwen3TTSBackend",
    "SUPPORTED_VOICES",
]
