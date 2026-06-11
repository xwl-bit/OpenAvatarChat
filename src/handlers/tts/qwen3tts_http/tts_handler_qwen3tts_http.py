import io
import json
import re
import threading
import time
import urllib.error
import urllib.request
from abc import ABC
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from typing import Dict, Optional, cast

import librosa
import numpy as np
from loguru import logger
from pydantic import BaseModel, Field

from chat_engine.common.handler_base import HandlerBase, HandlerBaseInfo, HandlerDataInfo, HandlerDetail
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.contexts.session_context import SessionContext
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel
from chat_engine.data_models.chat_signal import ChatSignal, SignalFilterRule
from chat_engine.data_models.chat_signal_type import ChatSignalType
from chat_engine.data_models.runtime_data.data_bundle import DataBundle, DataBundleDefinition, DataBundleEntry


class Qwen3TTSHttpConfig(HandlerBaseConfigModel, BaseModel):
    service_url: str = Field(default="http://127.0.0.1:19091/synthesize")
    mode: str = Field(default="custom_voice")
    model: str = Field(default="")
    language: str = Field(default="Chinese")
    speaker: str = Field(default="Vivian")
    instruct: str = Field(default="")
    ref_audio: str = Field(default="")
    ref_text: str = Field(default="")
    sample_rate: int = Field(default=24000)
    request_timeout: float = Field(default=60.0)
    request_poll_interval: float = Field(default=0.05)
    max_new_tokens: int = Field(default=512)
    max_sentence_chars: int = Field(default=80)
    enable_short_text_cache: bool = Field(default=True)
    short_text_cache_max_chars: int = Field(default=12)
    warmup_texts: str = Field(default="收到。|好的。")


class Qwen3TTSHttpContext(HandlerContext):
    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.input_text = ""
        self.active_input_stream_key = None
        self.cancelled_stream_keys = set()
        self.cancel_generation = 0


class HandlerQwen3TTSHttp(HandlerBase, ABC):
    def __init__(self):
        super().__init__()
        self.service_url = "http://127.0.0.1:19091/synthesize"
        self.mode = "custom_voice"
        self.model = ""
        self.language = "Chinese"
        self.speaker = "Vivian"
        self.instruct = ""
        self.ref_audio = ""
        self.ref_text = ""
        self.sample_rate = 24000
        self.request_timeout = 60.0
        self.request_poll_interval = 0.05
        self.max_new_tokens = 512
        self.max_sentence_chars = 80
        self.enable_short_text_cache = True
        self.short_text_cache_max_chars = 12
        self.warmup_texts = "收到。|好的。"
        self.short_text_cache = {}
        self.short_text_cache_lock = threading.RLock()
        self.request_executor = ThreadPoolExecutor(
            max_workers=4,
            thread_name_prefix="qwen3tts-http",
        )

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(config_model=Qwen3TTSHttpConfig)

    def get_handler_detail(self, session_context: SessionContext,
                           context: HandlerContext) -> HandlerDetail:
        definition = DataBundleDefinition()
        definition.add_entry(DataBundleEntry.create_audio_entry("avatar_audio", 1, self.sample_rate))
        inputs = {
            ChatDataType.AVATAR_TEXT: HandlerDataInfo(type=ChatDataType.AVATAR_TEXT)
        }
        outputs = {
            ChatDataType.AVATAR_AUDIO: HandlerDataInfo(
                type=ChatDataType.AVATAR_AUDIO,
                definition=definition,
            )
        }
        return HandlerDetail(
            inputs=inputs,
            outputs=outputs,
            signal_filters=[SignalFilterRule(ChatSignalType.STREAM_CANCEL, None, None)],
        )

    def load(self, engine_config: ChatEngineConfigModel, handler_config: Optional[BaseModel] = None):
        config = cast(Qwen3TTSHttpConfig, handler_config)
        self.service_url = config.service_url
        self.mode = config.mode
        self.model = config.model
        self.language = config.language
        self.speaker = config.speaker
        self.instruct = config.instruct
        self.ref_audio = config.ref_audio
        self.ref_text = config.ref_text
        self.sample_rate = config.sample_rate
        self.request_timeout = config.request_timeout
        self.request_poll_interval = config.request_poll_interval
        self.max_new_tokens = config.max_new_tokens
        self.max_sentence_chars = config.max_sentence_chars
        self.enable_short_text_cache = config.enable_short_text_cache
        self.short_text_cache_max_chars = config.short_text_cache_max_chars
        self.warmup_texts = config.warmup_texts

    def create_context(self, session_context, handler_config=None):
        return Qwen3TTSHttpContext(session_context.session_info.session_id)

    def start_context(self, session_context, context: HandlerContext):
        logger.info(f"Qwen3TTS_HTTP ready, service_url={self.service_url}")
        warmup_sentences = [
            sentence.strip()
            for sentence in (self.warmup_texts or "").split("|")
            if sentence.strip()
        ]
        if warmup_sentences:
            threading.Thread(
                target=self._warm_short_text_cache,
                args=(warmup_sentences,),
                daemon=True,
                name=f"qwen3tts-cache-warm-{context.session_id}",
            ).start()

    def filter_text(self, text):
        pattern = r"[^a-zA-Z0-9\u4e00-\u9fff,.\~!?\uff0c\u3002\uff01\uff1f\uff1a:;；、\-\s]"
        return re.sub(pattern, "", text)

    def _is_cancelled(self, context: Qwen3TTSHttpContext, stream_key: str, generation: int) -> bool:
        return generation != context.cancel_generation or stream_key in context.cancelled_stream_keys

    def _submit_audio(self, context: Qwen3TTSHttpContext, output: DataBundle,
                      stream_key: str, generation: int,
                      finish_stream: Optional[bool] = None) -> bool:
        if self._is_cancelled(context, stream_key, generation):
            logger.info(f"Qwen3TTS_HTTP: skip audio submit for cancelled stream={stream_key}")
            return False
        try:
            context.submit_data(output, finish_stream=finish_stream)
            return True
        except ValueError as e:
            if "No current stream" in str(e):
                logger.warning(
                    f"Qwen3TTS_HTTP: output stream disappeared, dropping stale audio, stream={stream_key}"
                )
                return False
            raise

    def _cache_key(self, sentence: str):
        normalized = re.sub(r"\s+", "", sentence or "")
        return (
            self.service_url, self.mode, self.model, self.language,
            self.speaker, self.instruct, self.ref_audio, self.ref_text,
            self.sample_rate, normalized,
        )

    def _get_cached_audio(self, sentence: str):
        if not self.enable_short_text_cache:
            return None
        if len(re.sub(r"\s+", "", sentence or "")) > self.short_text_cache_max_chars:
            return None
        with self.short_text_cache_lock:
            cached = self.short_text_cache.get(self._cache_key(sentence))
            return cached.copy() if cached is not None else None

    def _put_cached_audio(self, sentence: str, output_audio: np.ndarray):
        if not self.enable_short_text_cache:
            return
        if len(re.sub(r"\s+", "", sentence or "")) > self.short_text_cache_max_chars:
            return
        with self.short_text_cache_lock:
            self.short_text_cache[self._cache_key(sentence)] = output_audio.copy()

    def _decode_audio(self, audio_bytes: bytes) -> np.ndarray:
        output_audio = librosa.load(io.BytesIO(audio_bytes), sr=self.sample_rate, mono=True)[0]
        return output_audio.astype(np.float32)

    def _warm_short_text_cache(self, sentences):
        if not self.enable_short_text_cache:
            return
        for sentence in sentences:
            if self._get_cached_audio(sentence) is not None:
                continue
            try:
                warm_start = time.perf_counter()
                output_audio = self._request_qwen3_tts(sentence)
                self._put_cached_audio(sentence, output_audio)
                logger.info(
                    f"Qwen3TTS_HTTP cache warmed: text={sentence}, "
                    f"ms={(time.perf_counter() - warm_start) * 1000:.0f}"
                )
            except Exception as e:
                logger.warning(f"Qwen3TTS_HTTP cache warm failed for {sentence}: {e}")

    def _request_qwen3_tts(self, sentence: str) -> np.ndarray:
        payload = {
            "text": sentence,
            "mode": self.mode,
            "model": self.model or None,
            "language": self.language,
            "speaker": self.speaker,
            "instruct": self.instruct,
            "ref_audio": self.ref_audio or None,
            "ref_text": self.ref_text or None,
            "max_new_tokens": self.max_new_tokens,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.service_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.request_timeout) as response:
            audio_bytes = response.read()
        if not audio_bytes:
            raise RuntimeError("Qwen3-TTS service returned empty audio")
        return self._decode_audio(audio_bytes)

    def _request_qwen3_tts_cancelable(
        self,
        context: Qwen3TTSHttpContext,
        sentence: str,
        stream_key: str,
        generation: int,
    ) -> Optional[np.ndarray]:
        future = self.request_executor.submit(self._request_qwen3_tts, sentence)
        while True:
            if self._is_cancelled(context, stream_key, generation):
                future.cancel()
                logger.info(
                    f"Qwen3TTS_HTTP: synthesis request detached after cancel, stream={stream_key}"
                )
                return None
            try:
                return future.result(timeout=max(0.01, self.request_poll_interval))
            except FutureTimeoutError:
                continue

    def _split_long_sentence(self, sentence: str):
        text = (sentence or "").strip()
        if not text:
            return []
        max_chars = int(self.max_sentence_chars or 0)
        if max_chars <= 0 or len(re.sub(r"\s+", "", text)) <= max_chars:
            return [text]

        chunks = []
        soft_separators = ["，", ",", "、", "；", ";", "：", ":", " "]
        while len(re.sub(r"\s+", "", text)) > max_chars:
            cut = min(len(text), max_chars)
            for separator in soft_separators:
                idx = text.rfind(separator, 0, min(len(text), max_chars + 1))
                if idx >= max_chars // 2:
                    cut = idx + 1
                    break
            chunk = text[:cut].strip()
            if chunk:
                chunks.append(chunk)
            text = text[cut:].strip()
        if text:
            chunks.append(text)
        return chunks

    def _pop_speakable_chunks(self, text: str, final: bool):
        if not text:
            return [], ""
        if final:
            return self._split_long_sentence(text), ""

        pieces = re.split(r'(?<=[,.~!?\uff0c\u3002\uff01\uff1f\uff1b;])', text)
        chunks = []
        remainder = text
        if len(pieces) > 1:
            remainder = pieces[-1]
            for sentence in pieces[:-1]:
                chunks.extend(self._split_long_sentence(sentence))

        max_chars = int(self.max_sentence_chars or 0)
        if max_chars > 0 and len(re.sub(r"\s+", "", remainder)) >= max_chars * 2:
            forced_chunks = self._split_long_sentence(remainder)
            if len(forced_chunks) > 1:
                chunks.extend(forced_chunks[:-1])
                remainder = forced_chunks[-1]

        return chunks, remainder

    def _synthesize_sentence(self, context: Qwen3TTSHttpContext, sentence: str,
                             output_definition, stream_key: str, generation: int):
        if self._is_cancelled(context, stream_key, generation):
            logger.info(f"Qwen3TTS_HTTP: skip cancelled sentence before synthesis, stream={stream_key}")
            return False

        tts_start_time = time.perf_counter()
        logger.info(f"Qwen3TTS_HTTP current sentence {sentence}")

        cached_audio = self._get_cached_audio(sentence)
        if cached_audio is None:
            try:
                cached_audio = self._request_qwen3_tts_cancelable(
                    context, sentence, stream_key, generation
                )
                if cached_audio is None:
                    return False
            except urllib.error.HTTPError as e:
                error_text = e.read().decode("utf-8", errors="ignore")
                logger.error(f"Qwen3TTS_HTTP request failed: status={e.code}, body={error_text}")
                return False
            except Exception as e:
                logger.error(f"Qwen3TTS_HTTP request failed: {type(e).__name__}: {e}")
                return False
            self._put_cached_audio(sentence, cached_audio)
            logger.info(
                f"Qwen3TTS_HTTP sentence done: ms={(time.perf_counter() - tts_start_time) * 1000:.0f}, "
                f"audio_samples={len(cached_audio)}"
            )
        else:
            logger.info(
                f"Qwen3TTS_HTTP cache hit: chars={len(sentence.strip())}, "
                f"latency_ms={(time.perf_counter() - tts_start_time) * 1000:.0f}"
            )

        if self._is_cancelled(context, stream_key, generation):
            logger.info(f"Qwen3TTS_HTTP: skip cancelled sentence after synthesis, stream={stream_key}")
            return False
        output = DataBundle(output_definition)
        output.set_main_data(cached_audio[np.newaxis, ...])
        return self._submit_audio(context, output, stream_key, generation)

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        output_definition = output_definitions.get(ChatDataType.AVATAR_AUDIO).definition
        context = cast(Qwen3TTSHttpContext, context)
        if inputs.type != ChatDataType.AVATAR_TEXT:
            return

        stream_key = inputs.stream_id.stream_key_str if inputs.stream_id else None
        if stream_key is not None and stream_key != context.active_input_stream_key:
            context.active_input_stream_key = stream_key
            context.input_text = ""

        generation = context.cancel_generation
        if stream_key and stream_key in context.cancelled_stream_keys:
            logger.info(f"Qwen3TTS_HTTP: drop text from cancelled stream {stream_key}")
            return

        text = inputs.data.get_main_data() if inputs.data is not None else None
        if text is not None:
            text = re.sub(r"<\|.*?\|>", "", text)
            context.input_text += self.filter_text(text)

        text_end = inputs.data.get_meta("avatar_text_end", False)
        speakable_chunks, remainder = self._pop_speakable_chunks(context.input_text, text_end)
        context.input_text = remainder
        if text_end:
            logger.info(f"Qwen3TTS_HTTP last sentence {''.join(speakable_chunks)}")

        for sentence in speakable_chunks:
            if len(sentence.strip()) < 1:
                continue
            if not self._synthesize_sentence(context, sentence, output_definition, stream_key, generation):
                if text_end:
                    context.input_text = ""
                return

        if text_end:
            context.input_text = ""
            if not self._is_cancelled(context, stream_key, generation):
                output = DataBundle(output_definition)
                output.set_main_data(np.zeros(shape=(1, 240), dtype=np.float32))
                if self._submit_audio(context, output, stream_key, generation, finish_stream=True):
                    logger.info("Qwen3TTS_HTTP speech end")

    def on_signal(self, context: HandlerContext, signal: ChatSignal):
        context = cast(Qwen3TTSHttpContext, context)
        if signal.type != ChatSignalType.STREAM_CANCEL or signal.related_stream is None:
            return
        if signal.related_stream.data_type in (
            ChatDataType.AVATAR_TEXT,
            ChatDataType.AVATAR_AUDIO,
            ChatDataType.CLIENT_PLAYBACK,
        ):
            stream_key = signal.related_stream.stream_key_str
            context.cancel_generation += 1
            context.input_text = ""
            if signal.related_stream.data_type == ChatDataType.AVATAR_TEXT:
                context.cancelled_stream_keys.add(stream_key)
            logger.info(
                f"Qwen3TTS_HTTP: Received STREAM_CANCEL for {signal.related_stream.data_type.value}, "
                f"stream={stream_key}, generation={context.cancel_generation}"
            )

    def destroy_context(self, context: HandlerContext):
        logger.info("Qwen3TTS_HTTP destroy context")


handler_class = HandlerQwen3TTSHttp
