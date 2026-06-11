import io
import edge_tts
import os
import re
import threading
import time
from typing import Dict, Optional, cast
import librosa
import numpy as np
from loguru import logger
from pydantic import BaseModel, Field
from abc import ABC
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel
from chat_engine.common.handler_base import HandlerBase, HandlerBaseInfo, HandlerDataInfo, HandlerDetail
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.chat_signal_type import ChatSignalType
from chat_engine.data_models.chat_signal import ChatSignal, SignalFilterRule
from chat_engine.contexts.session_context import SessionContext
from chat_engine.data_models.runtime_data.data_bundle import DataBundle, DataBundleDefinition, DataBundleEntry
from engine_utils.directory_info import DirectoryInfo

class TTSConfig(HandlerBaseConfigModel, BaseModel):
    ref_audio_path: str = Field(default=None)
    ref_audio_text: str = Field(default=None)
    voice: str = Field(default=None)
    sample_rate: int = Field(default=24000)
    enable_short_text_cache: bool = Field(default=True)
    short_text_cache_max_chars: int = Field(default=12)
    min_sentence_chars: int = Field(default=14)
    low_latency_chunk_chars: int = Field(default=12)


class TTSContext(HandlerContext):
    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.config = None
        self.local_session_id = 0
        self.input_text = ''
        self.dump_audio = False
        self.audio_dump_file = None
        self.active_input_stream_key = None
        self.active_input_stream_started_at = 0.0
        self.cancelled_stream_keys = set()
        self.cancel_generation = 0


class HandlerTTS(HandlerBase, ABC):
    def __init__(self):
        super().__init__()

        self.ref_audio_path = None
        self.ref_audio_text = None
        self.voice = None
        self.ref_audio_buffer = None
        self.sample_rate = None
        self.enable_short_text_cache = True
        self.short_text_cache_max_chars = 12
        self.short_text_cache = {}
        self.short_text_cache_lock = threading.RLock()
        self.min_sentence_chars = 14
        self.low_latency_chunk_chars = 12
      

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(
            config_model=TTSConfig,
        )

    def get_handler_detail(self, session_context: SessionContext,
                           context: HandlerContext) -> HandlerDetail:
        definition = DataBundleDefinition()
        definition.add_entry(DataBundleEntry.create_audio_entry("avatar_audio", 1, self.sample_rate))
        inputs = {
            ChatDataType.AVATAR_TEXT: HandlerDataInfo(
                type=ChatDataType.AVATAR_TEXT,
            )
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
            signal_filters=[
                SignalFilterRule(ChatSignalType.INTERRUPT, None, None),
                SignalFilterRule(ChatSignalType.STREAM_CANCEL, None, None),
                SignalFilterRule(ChatSignalType.STREAM_BEGIN, None, ChatDataType.HUMAN_DUPLEX_AUDIO),
            ],
        )

    def load(self, engine_config: ChatEngineConfigModel, handler_config: Optional[BaseModel] = None):
       config = cast(TTSConfig, handler_config)
       self.voice = config.voice
       self.sample_rate = config.sample_rate
       self.ref_audio_path = config.ref_audio_path
       self.ref_audio_text = config.ref_audio_text
       self.enable_short_text_cache = config.enable_short_text_cache
       self.short_text_cache_max_chars = config.short_text_cache_max_chars
       self.min_sentence_chars = max(1, config.min_sentence_chars)
       self.low_latency_chunk_chars = max(4, config.low_latency_chunk_chars)


    def create_context(self, session_context, handler_config=None):
        if not isinstance(handler_config, TTSConfig):
            handler_config = TTSConfig()
        context = TTSContext(session_context.session_info.session_id)
        context.input_text = ''
        if context.dump_audio:
            dump_file_path = os.path.join(DirectoryInfo.get_project_dir(), 'temp',
                                            f"dump_avatar_audio_{context.session_id}_{time.localtime().tm_hour}_{time.localtime().tm_min}.pcm")
            context.audio_dump_file = open(dump_file_path, "wb")
        return context
    
    def start_context(self, session_context, context: HandlerContext):
        context = cast(TTSContext, context)
        edge_tts.Communicate(text="测试音频启动", voice=self.voice)
        threading.Thread(
            target=self._warm_short_text_cache,
            args=(("收到。", "好的。"),),
            daemon=True,
            name=f"edge-tts-cache-warm-{context.session_id}",
        ).start()

    def filter_text(self, text):
        pattern = r"[^a-zA-Z0-9\u4e00-\u9fff,.\~!?\uff0c\u3002\uff01\uff1f\uff1a:;；、\-\s]"
        return re.sub(pattern, "", text)
        pattern = r"[^a-zA-Z0-9\u4e00-\u9fff,.\~!?，。！？ ]"  # 匹配不在范围内的字符
        filtered_text = re.sub(pattern, "", text)
        return filtered_text

    def _is_cancelled(self, context: TTSContext, stream_key: str, generation: int) -> bool:
        return generation != context.cancel_generation or stream_key in context.cancelled_stream_keys

    def _submit_audio(self, context: TTSContext, output: DataBundle,
                      stream_key: str, generation: int,
                      finish_stream: Optional[bool] = None) -> bool:
        if self._is_cancelled(context, stream_key, generation):
            logger.info(f"Edge_TTS: skip audio submit for cancelled stream={stream_key}")
            return False
        try:
            context.submit_data(output, finish_stream=finish_stream)
            return True
        except ValueError as e:
            if "No current stream" in str(e):
                logger.warning(
                    f"Edge_TTS: output stream disappeared, dropping stale audio, stream={stream_key}"
                )
                return False
            raise

    def _cache_key(self, sentence: str):
        normalized = re.sub(r"\s+", "", sentence or "")
        return (self.voice, self.sample_rate, normalized)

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

    def _normalized_text_len(self, text: str) -> int:
        return len(re.sub(r"\s+", "", text or ""))

    def _split_low_latency_chunk(self, text: str):
        text = text or ""
        if self._normalized_text_len(text) < self.low_latency_chunk_chars:
            return None, text

        target_chars = max(self.low_latency_chunk_chars, self.min_sentence_chars + 4)
        compact_seen = 0
        split_at = 0
        for index, char in enumerate(text):
            if not char.isspace():
                compact_seen += 1
            if compact_seen >= target_chars:
                split_at = index + 1
                break
        if split_at <= 0:
            return None, text

        chunk = text[:split_at].strip()
        if self._normalized_text_len(chunk) < self.min_sentence_chars:
            return None, text
        return chunk, text[split_at:]

    def _warm_short_text_cache(self, sentences):
        if not self.enable_short_text_cache:
            return
        for sentence in sentences:
            if self._get_cached_audio(sentence) is not None:
                continue
            try:
                data = b''
                warm_start = time.perf_counter()
                communicate = edge_tts.Communicate(sentence, self.voice)
                for chunk in communicate.stream_sync():
                    if chunk['type'] == 'audio':
                        data += chunk['data']
                if data:
                    output_audio = librosa.load(io.BytesIO(data), sr=self.sample_rate)[0]
                    self._put_cached_audio(sentence, output_audio)
                    logger.info(
                        f"Edge_TTS cache warmed: text={sentence}, "
                        f"ms={(time.perf_counter() - warm_start) * 1000:.0f}"
                    )
            except Exception as e:
                logger.warning(f"Edge_TTS cache warm failed for {sentence}: {e}")

    def _synthesize_sentence(self, context: TTSContext, sentence: str, output_definition, stream_key: str, generation: int):
        if self._is_cancelled(context, stream_key, generation):
            logger.info(f"Edge_TTS: skip cancelled sentence before synthesis, stream={stream_key}")
            return False

        tts_start_time = time.perf_counter()
        first_audio_time = None
        logger.info('current sentence' + sentence)

        cached_audio = self._get_cached_audio(sentence)
        if cached_audio is not None:
            output = DataBundle(output_definition)
            output.set_main_data(cached_audio[np.newaxis, ...])
            if not self._submit_audio(context, output, stream_key, generation):
                return False
            logger.info(
                f"Edge_TTS cache hit: chars={len(sentence.strip())}, "
                f"latency_ms={(time.perf_counter() - tts_start_time) * 1000:.0f}"
            )
            return True

        communicate = edge_tts.Communicate(sentence, self.voice)
        data = b''

        for chunk in communicate.stream_sync():
            if self._is_cancelled(context, stream_key, generation):
                logger.info(f"Edge_TTS: synthesis cancelled while streaming, stream={stream_key}")
                return False
            if chunk['type'] == 'audio':
                if first_audio_time is None:
                    first_audio_time = time.perf_counter()
                    logger.info(
                        f"Edge_TTS first audio chunk in {(first_audio_time - tts_start_time) * 1000:.0f} ms"
                    )
                data += chunk['data']

        if self._is_cancelled(context, stream_key, generation):
            logger.info(f"Edge_TTS: skip cancelled sentence after synthesis, stream={stream_key}")
            return False
        if not data:
            return True

        synth_done_time = time.perf_counter()
        output_audio = librosa.load(io.BytesIO(data), sr=self.sample_rate)[0]
        decode_done_time = time.perf_counter()
        logger.info(
            f"Edge_TTS sentence done: synth_ms={(synth_done_time - tts_start_time) * 1000:.0f}, "
            f"decode_ms={(decode_done_time - synth_done_time) * 1000:.0f}, "
            f"audio_samples={len(output_audio)}"
        )
        self._put_cached_audio(sentence, output_audio)
        output_audio = output_audio[np.newaxis, ...]
        output = DataBundle(output_definition)
        output.set_main_data(output_audio)
        return self._submit_audio(context, output, stream_key, generation)

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        output_definition = output_definitions.get(ChatDataType.AVATAR_AUDIO).definition
        context = cast(TTSContext, context)
        if inputs.type != ChatDataType.AVATAR_TEXT:
            return

        stream_key = inputs.stream_id.stream_key_str if inputs.stream_id else None
        if stream_key is not None and stream_key != context.active_input_stream_key:
            context.active_input_stream_key = stream_key
            context.active_input_stream_started_at = time.monotonic()
            context.input_text = ''

        generation = context.cancel_generation
        if stream_key and stream_key in context.cancelled_stream_keys:
            logger.info(f"Edge_TTS: drop text from cancelled stream {stream_key}")
            return

        text = inputs.data.get_main_data() if inputs.data is not None else None
        if text is not None:
            text = re.sub(r"<\|.*?\|>", "", text)
            context.input_text += self.filter_text(text)

        text_end = inputs.data.get_meta("avatar_text_end", False)
        if not text_end:
            sentences = re.split(r'(?<=[\u3002\uff01\uff1f!?])', context.input_text)
            if len(sentences) > 1:
                complete_sentences = sentences[:-1]
                context.input_text = sentences[-1]

                for sentence in complete_sentences:
                    if len(sentence.strip()) < 1:
                        continue
                    if len(re.sub(r"\s+", "", sentence)) < self.min_sentence_chars and not re.search(r'[\u3002\uff01\uff1f!?]$', sentence):
                        context.input_text = sentence + context.input_text
                        continue
                    if not self._synthesize_sentence(context, sentence, output_definition, stream_key, generation):
                        return
            elif self._normalized_text_len(context.input_text) >= max(self.min_sentence_chars * 2, 18):
                comma_parts = re.split(r'(?<=[,，、；;])', context.input_text)
                if len(comma_parts) > 1:
                    sentence = ''.join(comma_parts[:-1])
                    context.input_text = comma_parts[-1]
                    if len(sentence.strip()) >= self.min_sentence_chars:
                        if not self._synthesize_sentence(context, sentence, output_definition, stream_key, generation):
                            return
                else:
                    sentence, rest = self._split_low_latency_chunk(context.input_text)
                    if sentence:
                        context.input_text = rest
                        if not self._synthesize_sentence(context, sentence, output_definition, stream_key, generation):
                            return
        else:
            logger.info('last sentence' + context.input_text)
            final_text = context.input_text or ''
            while self._normalized_text_len(final_text) >= max(self.low_latency_chunk_chars * 2, 18):
                sentence, rest = self._split_low_latency_chunk(final_text)
                if not sentence or not rest or not rest.strip():
                    break
                if not self._synthesize_sentence(context, sentence, output_definition, stream_key, generation):
                    context.input_text = ''
                    return
                final_text = rest
            context.input_text = final_text
            if context.input_text is not None and len(context.input_text.strip()) > 0:
                if not self._synthesize_sentence(context, context.input_text, output_definition, stream_key, generation):
                    context.input_text = ''
                    return
            context.input_text = ''
            if not self._is_cancelled(context, stream_key, generation):
                output = DataBundle(output_definition)
                output.set_main_data(np.zeros(shape=(1, 240), dtype=np.float32))
                if self._submit_audio(context, output, stream_key, generation, finish_stream=True):
                    logger.info(f"speech end")

    def on_signal(self, context: HandlerContext, signal: ChatSignal):
        context = cast(TTSContext, context)
        if (
            signal.type == ChatSignalType.STREAM_BEGIN
            and signal.related_stream is not None
            and signal.related_stream.data_type == ChatDataType.HUMAN_DUPLEX_AUDIO
        ):
            # A HUMAN_DUPLEX_AUDIO stream can also be opened by echo/noise after
            # playback starts. Actual barge-in cancellation is driven by the
            # explicit INTERRUPT signals from RTC/frontend/VAD fast paths.
            logger.debug("Edge_TTS: observed human audio stream begin; waiting for explicit interrupt")
            return
        if signal.type == ChatSignalType.INTERRUPT:
            signal_data = signal.signal_data or {}
            emitted_at = float(signal_data.get("emitted_at") or 0.0)
            if (
                signal_data.get("cancel_already_done")
                and context.active_input_stream_key is not None
                and context.active_input_stream_started_at > emitted_at
            ):
                logger.info("Edge_TTS: Ignoring stale/already-handled INTERRUPT for current stream")
                return
            context.cancel_generation += 1
            context.input_text = ''
            context.active_input_stream_key = None
            context.active_input_stream_started_at = 0.0
            logger.info(
                f"Edge_TTS: Received INTERRUPT, dropping pending synthesis, generation={context.cancel_generation}"
            )
            return
        if signal.type != ChatSignalType.STREAM_CANCEL or signal.related_stream is None:
            return
        if signal.related_stream.data_type in (ChatDataType.AVATAR_TEXT, ChatDataType.AVATAR_AUDIO, ChatDataType.CLIENT_PLAYBACK):
            stream_key = signal.related_stream.stream_key_str
            if (
                signal.related_stream.data_type == ChatDataType.AVATAR_TEXT
                and context.active_input_stream_key is not None
                and stream_key != context.active_input_stream_key
            ):
                logger.info(
                    f"Edge_TTS: Ignoring STREAM_CANCEL for stale avatar_text stream={stream_key}, "
                    f"current={context.active_input_stream_key}"
                )
                return
            if (
                signal.related_stream.data_type in (ChatDataType.AVATAR_AUDIO, ChatDataType.CLIENT_PLAYBACK)
                and context.active_input_stream_key is not None
                and stream_key
                and stream_key != context.active_input_stream_key
            ):
                logger.info(
                    f"Edge_TTS: Ignoring STREAM_CANCEL for downstream stale stream={stream_key}, "
                    f"current={context.active_input_stream_key}"
                )
                return
            context.cancel_generation += 1
            context.input_text = ''
            if signal.related_stream.data_type == ChatDataType.AVATAR_TEXT:
                context.active_input_stream_key = None
                context.active_input_stream_started_at = 0.0
            if signal.related_stream.data_type == ChatDataType.AVATAR_TEXT:
                context.cancelled_stream_keys.add(stream_key)
            logger.info(
                f"Edge_TTS: Received STREAM_CANCEL for {signal.related_stream.data_type.value}, "
                f"stream={stream_key}, generation={context.cancel_generation}"
            )

    def destroy_context(self, context: HandlerContext):
        context = cast(TTSContext, context)
        logger.info('destroy context')

