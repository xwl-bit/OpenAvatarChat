

import re
from typing import Dict, Optional, cast
from loguru import logger
import numpy as np
from pydantic import BaseModel, Field
from abc import ABC
import os
import torch
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel
from chat_engine.common.handler_base import HandlerBase, HandlerBaseInfo, HandlerDataInfo, HandlerDetail
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.runtime_data.data_bundle import DataBundle, DataBundleDefinition, DataBundleEntry
from chat_engine.contexts.session_context import SessionContext
from funasr import AutoModel

from engine_utils.directory_info import DirectoryInfo
from engine_utils.general_slicer import SliceContext, slice_data


class ASRConfig(HandlerBaseConfigModel, BaseModel):
    model_name: str = Field(default="iic/SenseVoiceSmall")
    language: str = Field(default="zh")
    use_itn: bool = Field(default=True)
    use_gpu: bool = Field(default=True)
    batch_size_s: int = Field(default=10)
    min_audio_seconds: float = Field(default=0.35)
    min_audio_db: float = Field(default=-42.0)
    min_mean_abs: float = Field(default=0.0008)
    short_text_min_audio_seconds: float = Field(default=0.7)
    short_text_min_db: float = Field(default=-34.0)
    short_text_min_mean_abs: float = Field(default=0.0020)


class ASRContext(HandlerContext):
    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.config = None
        self.local_session_id = 0
        self.output_audios = []
        self.output_audio_by_stream: dict[str, list[np.ndarray]] = {}
        self.audio_slice_context_by_stream: dict[str, SliceContext] = {}
        self.audio_slice_context = SliceContext.create_numpy_slice_context(
            slice_size=16000,
            slice_axis=0,
        )
        self.cache = {}

        self.dump_audio = False
        self.audio_dump_file = None
        if self.dump_audio:
            dump_file_path = os.path.join(DirectoryInfo.get_project_dir(),
                                          "dump_talk_audio.pcm")
            self.audio_dump_file = open(dump_file_path, "wb")

    def get_stream_state(self, stream_key: str):
        if stream_key not in self.output_audio_by_stream:
            self.output_audio_by_stream[stream_key] = []
            self.audio_slice_context_by_stream[stream_key] = SliceContext.create_numpy_slice_context(
                slice_size=16000,
                slice_axis=0,
            )
        return self.output_audio_by_stream[stream_key], self.audio_slice_context_by_stream[stream_key]

    def clear_stream_state(self, stream_key: str):
        self.output_audio_by_stream.pop(stream_key, None)
        slice_context = self.audio_slice_context_by_stream.pop(stream_key, None)
        if slice_context is not None:
            slice_context.flush()


class HandlerASR(HandlerBase, ABC):
    def __init__(self):
        super().__init__()

        self.model_name = 'iic/SenseVoiceSmall'
        self.language = "zh"
        self.use_itn = True
        self.batch_size_s = 10
        self.use_gpu = True
        self.min_audio_seconds = 0.35
        self.min_audio_db = -42.0
        self.min_mean_abs = 0.0008
        self.short_text_min_audio_seconds = 0.7
        self.short_text_min_db = -34.0
        self.short_text_min_mean_abs = 0.0020

        if torch.cuda.is_available():
            self.device = torch.device("cuda:0")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(
            name="ASR_Funasr",
            config_model=ASRConfig,
        )

    def get_handler_detail(self, session_context: SessionContext,
                           context: HandlerContext) -> HandlerDetail:
        definition = DataBundleDefinition()
        definition.add_entry(DataBundleEntry.create_text_entry("human_text"))
        inputs = {
            ChatDataType.HUMAN_AUDIO: HandlerDataInfo(
                type=ChatDataType.HUMAN_AUDIO,
            )
        }
        outputs = {
            ChatDataType.HUMAN_TEXT: HandlerDataInfo(
                type=ChatDataType.HUMAN_TEXT,
                definition=definition,
            )
        }
        return HandlerDetail(
            inputs=inputs, outputs=outputs,
        )

    def load(self, engine_config: ChatEngineConfigModel, handler_config: Optional[BaseModel] = None):
        if isinstance(handler_config, ASRConfig):
            self.model_name = handler_config.model_name
            self.language = handler_config.language
            self.use_itn = handler_config.use_itn
            self.use_gpu = handler_config.use_gpu
            self.batch_size_s = handler_config.batch_size_s
            self.min_audio_seconds = handler_config.min_audio_seconds
            self.min_audio_db = handler_config.min_audio_db
            self.min_mean_abs = handler_config.min_mean_abs
            self.short_text_min_audio_seconds = handler_config.short_text_min_audio_seconds
            self.short_text_min_db = handler_config.short_text_min_db
            self.short_text_min_mean_abs = handler_config.short_text_min_mean_abs
            model_path = os.path.join(DirectoryInfo.get_models_dir(), handler_config.model_name)
            if os.path.exists(model_path):
                self.model_name = model_path
        device = "cuda:0" if self.use_gpu and torch.cuda.is_available() else "cpu"
        logger.info(f"load model {self.model_name}, device={device}, language={self.language}")
        try:
            self.model = AutoModel(model=self.model_name, disable_update=True, device=device)
        except Exception as e:
            if device == "cpu":
                raise
            logger.warning(f"ASR CUDA load failed, falling back to CPU: {e}")
            self.model = AutoModel(model=self.model_name, disable_update=True, device="cpu")

    def create_context(self, session_context, handler_config=None):
        if not isinstance(handler_config, ASRConfig):
            handler_config = ASRConfig()
        context = ASRContext(session_context.session_info.session_id)
        return context

    def start_context(self, session_context, handler_context):
        pass

    def _extract_text_from_result(self, res) -> str:
        # FunASR can return multiple segment-like items for one utterance.  The
        # previous code only used res[0], which made long questions collapse to
        # the final clause when segmentation happened inside the ASR backend.
        res_items = res if isinstance(res, list) else [res]
        text_parts = []
        for item in res_items:
            if isinstance(item, dict):
                raw_text = item.get("text", "")
            else:
                raw_text = getattr(item, "text", "")
            cleaned_text = re.sub(r"<\|.*?\|>", "", str(raw_text or "")).strip()
            if cleaned_text:
                text_parts.append(cleaned_text)
        if len(text_parts) > 1:
            logger.info(f"ASR merged {len(text_parts)} text segments: {text_parts}")
        return " ".join(text_parts).strip()

    def _trim_to_active_speech(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Trim silence padding before ASR.

        Barge-in audio often contains a short speech burst surrounded by avatar
        tail/silence padding. SenseVoice may return only punctuation for that
        padded clip. Trimming keeps the recognizable user speech while retaining
        a little context around it.
        """
        if audio is None or audio.size == 0:
            return audio

        mono = audio.squeeze()
        energy_audio = mono.astype(np.float32, copy=False)
        if np.issubdtype(mono.dtype, np.integer):
            energy_audio = energy_audio / max(float(np.iinfo(mono.dtype).max), 1.0)
        elif energy_audio.size and float(np.max(np.abs(energy_audio))) > 2.0:
            energy_audio = energy_audio / 32768.0

        window = max(160, int(sample_rate * 0.02))
        hop = max(80, int(sample_rate * 0.01))
        if energy_audio.shape[0] < window * 3:
            return audio

        levels = []
        starts = []
        for start in range(0, energy_audio.shape[0] - window + 1, hop):
            chunk = energy_audio[start:start + window]
            levels.append(float(np.sqrt(np.mean(np.square(chunk)) + 1e-12)))
            starts.append(start)
        if not levels:
            return audio

        levels_array = np.asarray(levels, dtype=np.float32)
        peak_level = float(np.max(levels_array))
        floor_level = float(np.percentile(levels_array, 20))
        if peak_level < max(self.min_mean_abs * 1.2, 0.0010):
            return audio

        threshold = max(self.min_mean_abs * 1.5, floor_level * 3.0, peak_level * 0.08)
        active = np.where(levels_array >= threshold)[0]
        if active.size == 0:
            return audio

        pad = int(sample_rate * 0.18)
        trim_start = max(0, starts[int(active[0])] - pad)
        trim_end = min(mono.shape[0], starts[int(active[-1])] + window + pad)
        if trim_end <= trim_start:
            return audio

        trimmed = mono[trim_start:trim_end]
        if trimmed.shape[0] < int(sample_rate * 0.28):
            return audio

        if trimmed.shape[0] + int(sample_rate * 0.25) < mono.shape[0]:
            logger.info(
                "ASR trimmed padded audio before recognition: "
                f"{mono.shape[0] / sample_rate:.2f}s -> {trimmed.shape[0] / sample_rate:.2f}s, "
                f"peak={peak_level:.5f}, floor={floor_level:.5f}, threshold={threshold:.5f}"
            )
            return trimmed.astype(audio.dtype, copy=False)
        return audio

    def _boost_quiet_speech_for_recognition(self, audio: np.ndarray, is_barge_in_stream: bool) -> np.ndarray:
        """Normalize quiet speech before SenseVoice recognition.

        Browser echo cancellation often preserves the timing of barge-in audio
        while reducing the user's voice to a very low amplitude. VAD can still
        detect it, but ASR tends to return punctuation. This gain stage is only
        applied to clips that already passed duration/energy gates.
        """
        if audio is None or audio.size == 0:
            return audio

        audio_float = audio.astype(np.float32, copy=False)
        was_integer = np.issubdtype(audio.dtype, np.integer)
        if was_integer:
            dtype_info = np.iinfo(audio.dtype)
            audio_float = audio_float / max(float(dtype_info.max), 1.0)
        elif audio_float.size and float(np.max(np.abs(audio_float))) > 2.0:
            audio_float = audio_float / 32768.0

        peak = float(np.max(np.abs(audio_float))) if audio_float.size else 0.0
        rms = float(np.sqrt(np.mean(np.square(audio_float)) + 1e-12))
        if rms <= 1e-6 or peak <= 1e-5:
            return audio

        target_rms = 0.035 if is_barge_in_stream else 0.028
        max_gain = 18.0 if is_barge_in_stream else 10.0
        gain = min(max_gain, target_rms / max(rms, 1e-6))
        if peak * gain > 0.92:
            gain = max(1.0, 0.92 / max(peak, 1e-6))
        if gain <= 1.25:
            return audio

        boosted = np.clip(audio_float * gain, -0.98, 0.98).astype(np.float32, copy=False)
        logger.info(
            "ASR boosted quiet speech before recognition: "
            f"barge_in={is_barge_in_stream}, rms={rms:.5f}, peak={peak:.5f}, gain={gain:.2f}"
        )
        return boosted

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):

        output_definition = output_definitions.get(ChatDataType.HUMAN_TEXT).definition
        context = cast(ASRContext, context)
        if inputs.type == ChatDataType.HUMAN_AUDIO:
            audio = inputs.data.get_main_data()
        else:
            return

        stream_key = inputs.stream_id.stream_key_str if inputs.stream_id else "default"
        output_audios, audio_slice_context = context.get_stream_state(stream_key)
        metadata = inputs.data.metadata if inputs.data is not None else {}
        is_partial_stream = bool(metadata.get("partial_reason")) or (
            inputs.stream_id is not None
            and inputs.stream_id.data_type == ChatDataType.HUMAN_DUPLEX_AUDIO_PARTIAL
        )
        is_barge_in_stream = bool(
            metadata.get("avatar_was_speaking_at_stream_start")
            or metadata.get("audio_barge_in_fast_path")
            or metadata.get("partial_reason")
        )

        if audio is not None:
            audio = audio.squeeze()

            logger.info('audio in')
            for audio_segment in slice_data(audio_slice_context, audio):
                if audio_segment is None or audio_segment.shape[0] == 0:
                    continue
                output_audios.append(audio_segment)

        speech_end = inputs.is_last_data
        if not speech_end:
            return

        # prefill remainder audio in slice context
        remainder_audio = audio_slice_context.flush()
        if remainder_audio is not None:
            if remainder_audio.shape[0] < audio_slice_context.slice_size:
                remainder_audio = np.concatenate(
                    [remainder_audio,
                     np.zeros(shape=(audio_slice_context.slice_size - remainder_audio.shape[0]))])
                output_audios.append(remainder_audio)
        if not output_audios:
            return
        raw_output_audio = np.concatenate(output_audios)
        output_audio = raw_output_audio
        output_audio = self._trim_to_active_speech(output_audio, sample_rate=16000)
        audio_duration = output_audio.shape[0] / 16000.0
        energy_audio = output_audio.astype(np.float32)
        if np.issubdtype(output_audio.dtype, np.integer):
            dtype_max = max(float(np.iinfo(output_audio.dtype).max), 1.0)
            energy_audio = energy_audio / dtype_max
        elif energy_audio.size and float(np.max(np.abs(energy_audio))) > 2.0:
            energy_audio = energy_audio / 32768.0

        rms = float(np.sqrt(np.mean(np.square(energy_audio)) + 1e-12))
        audio_db = 20.0 * np.log10(rms + 1e-12)
        mean_abs = float(np.mean(np.abs(energy_audio)))
        too_short = audio_duration < self.min_audio_seconds
        # During barge-in, VAD often pads the utterance with silence. That can
        # pull RMS dB below the threshold even when mean_abs still shows speech.
        # Drop the clip only when both energy indicators agree it is too weak.
        too_weak = audio_db < self.min_audio_db and mean_abs < self.min_mean_abs
        if too_short or too_weak:
            logger.info(
                "ASR ignored low-energy audio: "
                f"stream={stream_key}, partial={is_partial_stream}, barge_in={is_barge_in_stream}, "
                f"duration={audio_duration:.2f}s, db={audio_db:.1f}, mean_abs={mean_abs:.5f}"
            )
            context.clear_stream_state(stream_key)
            return
        if context.audio_dump_file is not None:
            logger.info('dump audio')
            context.audio_dump_file.write(output_audio.tobytes())

        recognition_audio = self._boost_quiet_speech_for_recognition(
            output_audio,
            is_barge_in_stream=is_barge_in_stream,
        )
        res = self.model.generate(
            input=recognition_audio,
            batch_size_s=self.batch_size_s,
            language=self.language,
            use_itn=self.use_itn,
        )
        logger.info(res)
        output_text = self._extract_text_from_result(res)
        normalized_ascii = re.sub(
            r"[\s,\u3002\uff0c.!?\uff01\uff1f~\u3001\uff1a:;\"'\u2018\u2019\u201c\u201d\uff08\uff09()\[\]{}]+",
            "",
            output_text,
        ).lower()
        light_noise_fillers = {
            "\u55ef", "\u554a", "\u5443", "\u989d", "\u54e6", "\u5582",
            "\u8bf6", "\u5509", "\u597d", "\u597d\u7684", "\u5bf9", "\u662f",
            "\u662f\u7684", "\u55ef\u5bf9", "\u54e6\u5bf9", "\u597d\u5427",
            "\u55ef\u55ef", "\u554a\u554a", "\u5443\u5443", "\u989d\u989d",
            "\u54e6\u54e6", "\u5582\u5582", "\u90a3\u4e48", "\u7136\u540e",
            "\u5c31\u662f", "\u8fd9\u4e2a", "\u90a3\u4e2a", "\u4e00\u4e2a",
            "\u8fd9\u6837", "\u90a3\u6837",
            "\u6536\u5230", "\u660e\u767d", "\u6211\u660e\u767d\u4e86",
            "uh", "um", "hmm", "ok", "okay", "yes", "yeah", "withitn", "hello",
        }
        short_weak_text = (
            len(normalized_ascii) <= 4
            and (
                audio_duration < self.short_text_min_audio_seconds
                or (audio_db < self.short_text_min_db and mean_abs < self.short_text_min_mean_abs)
            )
        )
        retry_energy_floor = min(float(self.short_text_min_mean_abs or 0.0020), 0.0012)
        punctuation_only = bool(output_text) and not normalized_ascii
        if (
            (not normalized_ascii or normalized_ascii in light_noise_fillers or short_weak_text)
            and self.use_itn
            and audio_duration >= 0.55
            and (
                mean_abs >= retry_energy_floor
                or (punctuation_only and audio_duration >= 1.0 and mean_abs >= 0.0010)
            )
        ):
            retry_res = self.model.generate(
                input=recognition_audio,
                batch_size_s=self.batch_size_s,
                language=self.language,
                use_itn=False,
            )
            logger.info(f"ASR retry without ITN: {retry_res}")
            retry_text = self._extract_text_from_result(retry_res)
            retry_normalized = re.sub(
                r"[\s,\u3002\uff0c.!?\uff01\uff1f~\u3001\uff1a:;\"'\u2018\u2019\u201c\u201d\uff08\uff09()\[\]{}]+",
                "",
                retry_text,
            ).lower()
            if retry_normalized and retry_normalized not in light_noise_fillers:
                output_text = retry_text
                normalized_ascii = retry_normalized
                short_weak_text = False

        if (
            (not normalized_ascii or normalized_ascii in light_noise_fillers or short_weak_text)
            and is_barge_in_stream
            and raw_output_audio is not output_audio
            and raw_output_audio.shape[0] >= int(16000 * 0.7)
        ):
            raw_recognition_audio = self._boost_quiet_speech_for_recognition(
                raw_output_audio,
                is_barge_in_stream=True,
            )
            raw_res = self.model.generate(
                input=raw_recognition_audio,
                batch_size_s=self.batch_size_s,
                language=self.language,
                use_itn=False,
            )
            logger.info(f"ASR barge-in retry on untrimmed audio: {raw_res}")
            raw_text = self._extract_text_from_result(raw_res)
            raw_normalized = re.sub(
                r"[\s,\u3002\uff0c.!?\uff01\uff1f~\u3001\uff1a:;\"'\u2018\u2019\u201c\u201d\uff08\uff09()\[\]{}]+",
                "",
                raw_text,
            ).lower()
            if raw_normalized and raw_normalized not in light_noise_fillers:
                output_text = raw_text
                normalized_ascii = raw_normalized
                short_weak_text = False

        context.clear_stream_state(stream_key)

        if not normalized_ascii or normalized_ascii in light_noise_fillers or short_weak_text:
            logger.info(
                "ASR ignored likely noise/filler text before legacy filter: "
                f"{output_text}, stream={stream_key}, partial={is_partial_stream}, "
                f"barge_in={is_barge_in_stream}, duration={audio_duration:.2f}s, "
                f"db={audio_db:.1f}, mean_abs={mean_abs:.5f}"
            )
            return
        normalized_text = re.sub(r"[\s,，。.!！?？~、]+", "", output_text)
        noise_fillers = {
            "\u55ef", "\u554a", "\u5443", "\u989d", "\u54e6", "\u5582",
            "\u8bf6", "\u5509", "\u597d", "\u597d\u7684", "\u5bf9", "\u662f",
            "\u662f\u7684", "\u55ef\u5bf9", "\u54e6\u5bf9", "\u597d\u5427",
            "\u55ef\u55ef", "\u554a\u554a", "\u5443\u5443", "\u989d\u989d",
            "\u54e6\u54e6", "\u5582\u5582", "\u90a3\u4e48", "\u7136\u540e",
            "\u5c31\u662f", "\u8fd9\u4e2a", "\u90a3\u4e2a", "\u4e00\u4e2a",
            "\u8fd9\u6837", "\u90a3\u6837", "\u6536\u5230", "\u660e\u767d",
            "\u6211\u660e\u767d\u4e86",
        }
        likely_echo_or_prompt = (
            len(normalized_text) <= 14
            and normalized_text in {
                "\u8bf7\u95ee\u60a8\u6709\u4ec0\u4e48\u5177\u4f53\u95ee\u9898\u5417",
                "\u8bf7\u7ee7\u7eed",
                "\u597d\u7684\u6211\u660e\u767d\u4e86",
            }
        )
        if (
            len(normalized_text) == 0
            or normalized_text in noise_fillers
            or (len(normalized_text) <= 4 and normalized_text in noise_fillers)
            or (len(normalized_text) <= 2 and len(set(normalized_text)) == 1 and normalized_text[0] in "嗯啊呃额哦喂诶唉")
            or likely_echo_or_prompt
        ):
            logger.info(f"ASR ignored likely noise/filler text: {output_text}")
            return
        output = DataBundle(output_definition)
        output.set_main_data(output_text)
        output.metadata.update(metadata)
        context.submit_data(output, finish_stream=True)

    def destroy_context(self, context: HandlerContext):
        pass



