"""
Semantic Turn Detector Handler

An LLM-based handler for semantic turn detection in full-duplex conversations.
Supports two operation modes:

1. Duplex Mode (duplex_mode=True):
   - Receives HUMAN_DUPLEX_TEXT from ASR
   - Detects interruption when avatar is speaking
   - Detects utterance completion when user is speaking
   - Emits SEMANTIC_WAIT signal to extend VAD waiting time
   - Emits HUMAN_TEXT when utterance is complete

2. Non-Duplex Mode (duplex_mode=False):
   - Listens for INTERRUPT signals from client
   - Performs semantic validation before triggering interruption
   - Works with standard VAD/ASR pipeline
"""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, Future
from typing import cast, Dict, Optional, List, Any

import numpy as np
from loguru import logger
from pydantic import BaseModel, Field

from chat_engine.common.handler_base import HandlerBase, HandlerDataInfo, HandlerDetail, HandlerBaseInfo
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.chat_signal import ChatSignal, SignalFilterRule
from chat_engine.data_models.chat_signal_type import ChatSignalType, ChatSignalSourceType
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.contexts.session_context import SessionContext
from chat_engine.contexts.session_history import HistoryEvent
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel
from chat_engine.data_models.runtime_data.data_bundle import DataBundle, DataBundleDefinition, DataBundleEntry
from chat_engine.data_models.runtime_data.event_model import EventType


class SemanticTurnDetectorConfig(HandlerBaseConfigModel):
    """Configuration for Semantic Turn Detector"""
    # Feature switches
    enable_interrupt_detection: bool = Field(default=True, description="Enable interrupt detection when avatar is speaking")
    enable_completion_detection: bool = Field(default=True, description="Enable semantic end-of-utterance detection")

    # Mode configuration
    duplex_mode: bool = Field(default=True, description="True: process HUMAN_DUPLEX_TEXT; False: only handle INTERRUPT signals")

    # LLM configuration
    api_url: str = Field(default="", description="OpenAI-compatible API URL")
    api_key: str = Field(default="", description="API key")
    model_name: str = Field(default="KE-SemanticVAD", description="Model name")
    max_context_turns: int = Field(default=3, description="Maximum dialog turns to include in context")
    request_timeout: float = Field(default=3.0, description="LLM request timeout in seconds")

    # Interrupt configuration
    interrupt_on_any_speech: bool = Field(default=False, description="True: any speech triggers interrupt; False: semantic judgment")
    min_text_length_for_interrupt: int = Field(default=2, description="Minimum text length to consider for interrupt")
    audio_barge_in_min_samples: int = Field(default=4800, description="Minimum buffered speech samples before audio-only barge-in")
    audio_barge_in_min_db: float = Field(default=-36.0, description="Minimum RMS dB for audio-only barge-in")
    audio_barge_in_min_mean_abs: float = Field(default=0.0025, description="Minimum mean absolute amplitude for audio-only barge-in")
    partial_new_topic_min_chars: int = Field(default=8, description="Minimum normalized chars for partial ASR new-topic interrupt")

    # Completion detection configuration
    min_text_length_for_completion: int = Field(default=1, description="Minimum text length for completion check")
    submit_merge_window_seconds: float = Field(default=0.6, description="Delay before HUMAN_TEXT submission to merge nearby ASR fragments")
    short_fragment_merge_window_seconds: float = Field(default=1.1, description="Longer merge delay for very short final ASR fragments")
    short_fragment_max_chars: int = Field(default=8, description="Final ASR fragments at or below this length wait longer for continuation")
    enable_human_text_merge: bool = Field(default=True, description="Merge adjacent HUMAN_DUPLEX_TEXT fragments before sending to LLM")
    recent_turn_merge_window_seconds: float = Field(default=3.0, description="Merge continuation-like ASR finals with the previous submitted user turn")
    post_interrupt_fragment_guard_seconds: float = Field(default=4.0, description="Drop/hold tiny ASR fragments immediately after barge-in")
    post_interrupt_fragment_max_chars: int = Field(default=6, description="Maximum normalized chars considered a post-interrupt fragment")

    # Interrupt intent judgment configuration
    interrupt_judge_api_url: str = Field(default="", description="LLM API URL for interrupt intent judgment")
    interrupt_judge_api_key: str = Field(default="", description="API key for interrupt intent judgment")
    interrupt_judge_model_name: str = Field(default="Qwen3-8B", description="Model name for interrupt intent judgment")


class SemanticTurnDetectorContext(HandlerContext):
    """Context for Semantic Turn Detector"""

    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.config: SemanticTurnDetectorConfig = SemanticTurnDetectorConfig()
        self.llm_client: Optional[Any] = None
        self.interrupt_judge_llm_client: Optional[Any] = None  # LLM client for interrupt intent judgment

        # Accumulated text for current utterance
        self.current_utterance_text: str = ""
        self.current_utterance_stream_key: Optional[str] = None
        self.current_utterance_start_time: Optional[float] = None  # monotonic timestamp when user started speaking

        # Audio accumulation for partial ASR
        self.current_audio_buffer: List[np.ndarray] = []  # Audio buffer for current stream
        self.current_audio_stream_key: Optional[str] = None  # Current audio stream key
        self.last_partial_audio_samples: int = 0
        self.partial_asr_interval_samples: int = 12800  # 0.8s at 16 kHz for faster barge-in

        # Track the current human_duplex_audio stream key
        # Used to pass to HUMAN_TEXT output so client can correlate preset audio tracking
        self.current_human_duplex_audio_stream_key: Optional[str] = None

        # State tracking
        self.last_interrupt_time: float = 0
        self.last_external_interrupt_time: float = 0.0
        self.last_external_interrupt_reason: str = ""
        self.interrupt_cooldown: float = 0.35  # Cooldown between interrupts
        self.audio_barge_in_streams: set[str] = set()
        self.submitted_human_text_streams: set[str] = set()
        self.recent_submitted_human_texts: Dict[str, float] = {}
        self.recent_final_human_text: str = ""
        self.recent_final_human_text_at: float = 0.0
        self.recent_final_human_text_stream_key: str = ""
        self.pending_human_text: str = ""
        self.pending_human_text_inputs: Optional[ChatData] = None
        self.pending_human_text_output_definitions: Optional[Dict[ChatDataType, HandlerDataInfo]] = None
        self.pending_human_text_stream_key: str = ""
        self.pending_human_text_timer: Optional[threading.Timer] = None
        self.pending_human_text_seq: int = 0
        self.pending_human_text_lock = threading.RLock()
        self.noise_rejected_streams: Dict[str, float] = {}
        
        # Deduplication for partial text - use stream_id + text to avoid race conditions
        self.processed_partial_texts: Dict[str, str] = {}  # stream_id -> last_text
        # Legacy deduplication fields (kept for backward compatibility, may be removed later)
        self.last_partial_text: str = ""  # Last processed partial text
        self.last_partial_avatar_text: str = ""  # Avatar text at last processing (to detect new conversation turns)


class SemanticTurnDetectorHandler(HandlerBase):
    """
    Semantic Turn Detector - LLM-based turn detection for full-duplex conversation.
    """

    # Prompt templates
    INTERRUPT_PROMPT = """你是一个对话打断检测器。用户正在和数字人对话，数字人正在播报回复。

最近的对话历史：
{dialog_history}

数字人正在播报的内容（可能尚未完成）：
{avatar_text}

用户刚才说的话：
{user_text}

请判断用户是否想要打断数字人的播报。

判断标准（按优先级排序）：
1. 【打断】用户明确要求暂停、等待或停止播报：
   - 中文：等一下、等等、停、暂停、慢点、别说了
   - 英文：wait、wait a moment、hold on、stop、pause、one moment、just a second
2. 【打断】用户针对当前播报内容提出回应、提问或否定
3. 【打断】用户开始说新的话题或提出新的问题
4. 【不打断】用户只是发出简单的语气词/填充词，没有实际内容：
   - 中文：嗯、哦、啊、好、好的
   - 英文：uh、um、uh-huh、hmm

注意："wait a moment"、"hold on" 等明确表达等待意图的短语必须判断为"打断"。

只回答"打断"或"不打断"，不要有其他内容。"""

    COMPLETION_PROMPT = """你是一个语音结束检测器。用户正在和数字人对话。

最近的对话历史：
{dialog_history}

用户目前说的话（可能尚未说完）：
{user_text}

请判断用户的话是否已经完整表达了意思，可以交给数字人回复。

判断标准：
- 如果句子结构完整、意思明确，判断为"完成"
- 如果句子明显不完整（如"我想要..."、"你能不能..."但没说完），判断为"未完"
- 如果只是语气词或很短的词无法判断，判断为"未完"

只回答"完成"或"未完"，不要有其他内容。"""

    INTERRUPT_INTENT_PROMPT = """You are an interrupt intent analyzer. A user is having a conversation with a digital avatar, and the user interrupted the avatar while it was speaking.

The avatar's current speech content:
{avatar_text}

What the user said when interrupting:
{interrupt_text}

Please analyze the user's interrupt intent and respond strictly according to the following rules:

Rule 1: If the user only wants to stop the current playback (e.g., "stop", "stop it", "enough", "that's enough", "shut up", "be quiet", "cut it out", "hold on", "wait"), respond with: pure_interrupt

Rule 2: If the user raised a new question, new topic, or new request (e.g., "I want to ask...", "Actually...", "Wait, I think...", "But...", "However...", "What about...", "Can you...", "I need...", "I'd like to..."), respond with: has_new_topic

Rule 3: Respond with ONLY "pure_interrupt" or "has_new_topic" (exactly these words, no other content, no punctuation, no explanation).

Your response:
"""

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(
            name="SemanticTurnDetector",
            config_model=SemanticTurnDetectorConfig
        )

    def load(self, engine_config: ChatEngineConfigModel, handler_config: Optional[HandlerBaseConfigModel] = None):
        config = cast(SemanticTurnDetectorConfig, handler_config)
        if not config:
            return
        if not config.api_key:
            config.api_key = os.environ.get("SEMANTIC_LLM_EAS_TOKEN", "")
        if not config.api_key:
            config.api_key = os.environ.get("OPENAVATAR_LLM_API_KEY", "")
        if not config.api_key:
            config.api_key = os.environ.get("ARK_API_KEY", "")
        if not config.api_key:
            config.api_key = os.environ.get("DASHSCOPE_API_KEY", "")
        if not config.interrupt_judge_api_key:
            config.interrupt_judge_api_key = os.environ.get("INTERRUPT_JUDGE_LLM_EAS_TOKEN", "")
        if not config.interrupt_judge_api_key:
            config.interrupt_judge_api_key = os.environ.get("OPENAVATAR_LLM_API_KEY", "")
        if not config.interrupt_judge_api_key:
            config.interrupt_judge_api_key = os.environ.get("ARK_API_KEY", "")
        if not config.interrupt_judge_api_key:
            config.interrupt_judge_api_key = os.environ.get("DASHSCOPE_API_KEY", "")

    def create_context(self, session_context: SessionContext,
                       handler_config: Optional[HandlerBaseConfigModel] = None) -> HandlerContext:
        context = SemanticTurnDetectorContext(session_context.session_info.session_id)
        if isinstance(handler_config, SemanticTurnDetectorConfig):
            context.config = handler_config
        return context

    def warmup_context(self, session_context: SessionContext, handler_context: HandlerContext):
        context = cast(SemanticTurnDetectorContext, handler_context)
        self._init_llm_client(context)

    def start_context(self, session_context: SessionContext, handler_context: HandlerContext):
        pass

    def _init_llm_client(self, context: SemanticTurnDetectorContext):
        """Initialize LLM clients (main and interrupt intent judgment)"""
        # Initialize main LLM client for interrupt detection
        logger.info(
            f"SemanticTurnDetector: Initializing main LLM client, "
            f"api_url={context.config.api_url}, "
            f"api_key={'[SET]' if context.config.api_key else '[EMPTY]'}, "
            f"model={context.config.model_name}"
        )

        if context.config.api_url:
            try:
                from openai import OpenAI
                context.llm_client = OpenAI(
                    api_key=context.config.api_key or "dummy",  # Some APIs don't need key
                    base_url=context.config.api_url,
                    timeout=context.config.request_timeout
                )
                logger.info(
                    f"SemanticTurnDetector: Main LLM client initialized successfully, "
                    f"base_url={context.config.api_url}"
                )
            except ImportError:
                logger.warning("SemanticTurnDetector: openai package not installed, LLM features disabled")
            except Exception as e:
                logger.error(f"SemanticTurnDetector: Failed to initialize main LLM client: {e}")
        else:
            logger.warning("SemanticTurnDetector: Main API URL not configured, LLM features disabled")

        # Initialize interrupt intent judgment LLM client
        interrupt_judge_api_key = context.config.interrupt_judge_api_key
        if not interrupt_judge_api_key:
            interrupt_judge_api_key = os.environ.get("INTERRUPT_JUDGE_LLM_EAS_TOKEN", "")
        if not interrupt_judge_api_key:
            interrupt_judge_api_key = os.environ.get("OPENAVATAR_LLM_API_KEY", "")
        if not interrupt_judge_api_key:
            interrupt_judge_api_key = os.environ.get("DASHSCOPE_API_KEY", "")

        logger.info(
            f"SemanticTurnDetector: Initializing interrupt intent judgment LLM client, "
            f"api_url={context.config.interrupt_judge_api_url}, "
            f"api_key={'[SET]' if interrupt_judge_api_key else '[EMPTY]'}, "
            f"model={context.config.interrupt_judge_model_name}"
        )

        if context.config.interrupt_judge_api_url:
            try:
                from openai import OpenAI
                context.interrupt_judge_llm_client = OpenAI(
                    api_key=interrupt_judge_api_key or "dummy",
                    base_url=context.config.interrupt_judge_api_url,
                    timeout=context.config.request_timeout
                )
                logger.info(
                    f"SemanticTurnDetector: Interrupt intent judgment LLM client initialized successfully, "
                    f"base_url={context.config.interrupt_judge_api_url}"
                )
            except ImportError:
                logger.warning("SemanticTurnDetector: openai package not installed, interrupt intent judgment disabled")
            except Exception as e:
                logger.error(f"SemanticTurnDetector: Failed to initialize interrupt intent judgment LLM client: {e}")
        else:
            logger.warning("SemanticTurnDetector: Interrupt intent judgment API URL not configured, feature disabled")

    def get_handler_detail(self, session_context: SessionContext,
                           context: HandlerContext) -> HandlerDetail:
        ctx = cast(SemanticTurnDetectorContext, context)

        inputs = []
        outputs = []
        signal_filters = []

        if ctx.config.duplex_mode:
            # Duplex mode: receive HUMAN_DUPLEX_TEXT, output HUMAN_TEXT
            inputs.append(HandlerDataInfo(type=ChatDataType.HUMAN_DUPLEX_TEXT))

            # Receive HUMAN_DUPLEX_AUDIO for early interrupt detection
            audio_definition = DataBundleDefinition()
            audio_definition.add_entry(DataBundleEntry.create_audio_entry("human_duplex_audio", 1, 16000))
            inputs.append(HandlerDataInfo(type=ChatDataType.HUMAN_DUPLEX_AUDIO, definition=audio_definition))

            # Receive HUMAN_DUPLEX_TEXT_PARTIAL from partial ASR
            partial_text_definition = DataBundleDefinition()
            partial_text_definition.add_entry(DataBundleEntry.create_text_entry("human_duplex_text_partial"))
            inputs.append(HandlerDataInfo(type=ChatDataType.HUMAN_DUPLEX_TEXT_PARTIAL, definition=partial_text_definition))

            # Output HUMAN_TEXT for downstream LLM
            text_definition = DataBundleDefinition()
            text_definition.add_entry(DataBundleEntry.create_text_entry("human_text"))
            outputs.append(HandlerDataInfo(type=ChatDataType.HUMAN_TEXT, definition=text_definition))

            # Output HUMAN_DUPLEX_AUDIO_PARTIAL for partial ASR handler
            partial_audio_definition = DataBundleDefinition()
            partial_audio_definition.add_entry(DataBundleEntry.create_audio_entry("human_duplex_audio_partial", 1, 16000))
            outputs.append(HandlerDataInfo(type=ChatDataType.HUMAN_DUPLEX_AUDIO_PARTIAL, definition=partial_audio_definition))

        # CLIENT INTERRUPT is handled by InterruptHandler (stream cancellation decoupled)
        signal_filters.append(SignalFilterRule(ChatSignalType.INTERRUPT, None, None))

        # Listen for AVATAR_AUDIO stream events to track speaking state
        signal_filters.append(SignalFilterRule(ChatSignalType.STREAM_BEGIN, None, ChatDataType.AVATAR_AUDIO))
        signal_filters.append(SignalFilterRule(ChatSignalType.STREAM_END, None, ChatDataType.AVATAR_AUDIO))

        # Listen for CLIENT_PLAYBACK stream lifecycle to track actual playback state
        signal_filters.append(SignalFilterRule(ChatSignalType.STREAM_BEGIN, None, ChatDataType.CLIENT_PLAYBACK))
        signal_filters.append(SignalFilterRule(ChatSignalType.STREAM_END, None, ChatDataType.CLIENT_PLAYBACK))
        signal_filters.append(SignalFilterRule(ChatSignalType.STREAM_CANCEL, None, ChatDataType.CLIENT_PLAYBACK))

        return HandlerDetail(
            inputs=inputs,
            outputs=outputs,
            signal_filters=signal_filters
        )

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        ctx = cast(SemanticTurnDetectorContext, context)

        if inputs.type == ChatDataType.HUMAN_DUPLEX_TEXT:
            self._handle_duplex_text(ctx, inputs, output_definitions)
        elif inputs.type == ChatDataType.HUMAN_DUPLEX_AUDIO:
            self._handle_duplex_audio(ctx, inputs, output_definitions)
        elif inputs.type == ChatDataType.HUMAN_DUPLEX_TEXT_PARTIAL:
            self._handle_partial_text(ctx, inputs, output_definitions)

    def _submit_partial_audio_for_interrupt(self, context: SemanticTurnDetectorContext, inputs: ChatData,
                                            output_definitions: Dict[ChatDataType, HandlerDataInfo],
                                            sample_rate: int, reason: str):
        if len(context.current_audio_buffer) == 0:
            logger.debug(f"SemanticTurnDetector: {reason} requested but audio buffer is empty")
            return

        if ChatDataType.HUMAN_DUPLEX_AUDIO_PARTIAL not in output_definitions:
            logger.warning("SemanticTurnDetector: HUMAN_DUPLEX_AUDIO_PARTIAL output not defined")
            return

        concatenated_audio = np.concatenate(context.current_audio_buffer, axis=0)
        if len(concatenated_audio) <= context.last_partial_audio_samples and reason != "early_vad_end":
            return

        output_def = output_definitions[ChatDataType.HUMAN_DUPLEX_AUDIO_PARTIAL]
        if output_def.definition is None:
            definition = DataBundleDefinition()
            definition.add_entry(DataBundleEntry.create_audio_entry("human_duplex_audio_partial", 1, sample_rate))
        else:
            definition = output_def.definition

        output_bundle = DataBundle(definition)
        output_bundle.set_main_data(np.expand_dims(concatenated_audio, axis=0))
        output_bundle.add_meta("avatar_was_speaking_at_stream_start", True)
        output_bundle.add_meta("partial_reason", reason)

        output_streamer = context.data_submitter.get_streamer(ChatDataType.HUMAN_DUPLEX_AUDIO_PARTIAL)
        if output_streamer is None:
            logger.warning("SemanticTurnDetector: No HUMAN_DUPLEX_AUDIO_PARTIAL streamer available")
            return

        source_streams = [inputs.stream_id] if inputs.stream_id else []
        output_streamer.new_stream(source_streams)

        if output_streamer.current_stream is None:
            logger.warning("SemanticTurnDetector: Output stream was auto-cancelled, skipping partial audio")
            return

        output_streamer.stream_data(output_bundle, finish_stream=True)
        context.last_partial_audio_samples = len(concatenated_audio)
        logger.info(
            f"SemanticTurnDetector: Sent partial audio to ASR handler, "
            f"reason={reason}, length={len(concatenated_audio)} samples"
        )

    def _handle_duplex_audio(self, context: SemanticTurnDetectorContext, inputs: ChatData,
                            output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        """Handle HUMAN_DUPLEX_AUDIO input and trigger partial ASR during avatar speech."""
        if inputs.data is None:
            return

        audio = inputs.data.get_main_data()
        if audio is None:
            return

        audio_entry = inputs.data.get_main_definition_entry()
        if audio_entry is None:
            return

        sample_rate = audio_entry.sample_rate
        audio = audio.squeeze()

        stream_key = inputs.stream_id.key if inputs.stream_id else None
        stream_key_str = inputs.stream_id.stream_key_str if inputs.stream_id else None
        new_audio_stream = stream_key != context.current_audio_stream_key
        if stream_key != context.current_audio_stream_key:
            context.current_audio_buffer = []
            context.current_audio_stream_key = stream_key
            context.last_partial_audio_samples = 0
            context.current_human_duplex_audio_stream_key = stream_key_str
            logger.debug(f"SemanticTurnDetector: New audio stream detected: {stream_key_str}")

        context.current_audio_buffer.append(audio.copy())

        human_speech_start = inputs.data.get_meta("human_speech_start", False) if inputs.data else False
        avatar_was_speaking_at_stream_start = (
            inputs.data.get_meta("avatar_was_speaking_at_stream_start", False)
            if inputs.data
            else False
        )
        audio_barge_in_fast_path = (
            inputs.data.get_meta("audio_barge_in_fast_path", False)
            if inputs.data
            else False
        )

        # Prefer the VAD-captured state at the exact speech-start moment. A
        # current-time SessionHistory lookup can be stale by the time this
        # handler consumes the audio chunk, which causes missed barge-in.
        is_avatar_speaking_now = False
        if context.session_history:
            current_time = time.monotonic()
            is_avatar_speaking_now = context.session_history.was_avatar_speaking_at(current_time)

        effective_avatar_speaking = bool(avatar_was_speaking_at_stream_start or is_avatar_speaking_now)
        if not (effective_avatar_speaking and context.config.enable_interrupt_detection):
            return

        buffered_samples = sum(chunk.shape[0] for chunk in context.current_audio_buffer)
        energy_audio = audio.astype(np.float32)
        if np.issubdtype(audio.dtype, np.integer):
            dtype_max = max(float(np.iinfo(audio.dtype).max), 1.0)
            energy_audio = energy_audio / dtype_max
        elif energy_audio.size and float(np.max(np.abs(energy_audio))) > 2.0:
            energy_audio = energy_audio / 32768.0
        rms = float(np.sqrt(np.mean(np.square(energy_audio)) + 1e-12))
        audio_db = 20.0 * np.log10(rms + 1e-12)
        mean_abs = float(np.mean(np.abs(energy_audio)))
        enough_audio_for_barge_in = buffered_samples >= int(context.config.audio_barge_in_min_samples)
        enough_energy_for_barge_in = (
            audio_db >= float(context.config.audio_barge_in_min_db)
            or mean_abs >= float(context.config.audio_barge_in_min_mean_abs)
        )

        should_audio_barge_in = (
            context.config.interrupt_on_any_speech
            and stream_key_str
            and not audio_barge_in_fast_path
            and stream_key_str not in context.audio_barge_in_streams
            and enough_audio_for_barge_in
            and enough_energy_for_barge_in
        )
        if should_audio_barge_in:
            context.audio_barge_in_streams.add(stream_key_str)
            logger.info(
                f"SemanticTurnDetector: Audio barge-in after gated speech, stream={stream_key_str}, "
                f"human_speech_start={human_speech_start}, "
                f"avatar_was_speaking_at_stream_start={avatar_was_speaking_at_stream_start}, "
                f"is_avatar_speaking_now={is_avatar_speaking_now}, "
                f"buffered_samples={buffered_samples}, db={audio_db:.1f}, mean_abs={mean_abs:.5f}"
            )
            self._emit_interrupt_and_cancel(
                context,
                "[audio_barge_in]",
                inputs,
                output_definitions,
                should_send_text=False,
            )

        has_early_end = inputs.data.has_event(EventType.EVT_EARLY_VAD_END) if inputs.data else False
        should_send_periodic = (
            buffered_samples - context.last_partial_audio_samples >= context.partial_asr_interval_samples
        )

        if has_early_end:
            self._submit_partial_audio_for_interrupt(
                context, inputs, output_definitions, sample_rate, reason="early_vad_end"
            )
        elif should_send_periodic:
            self._submit_partial_audio_for_interrupt(
                context, inputs, output_definitions, sample_rate, reason="periodic_barge_in"
            )

    def _handle_partial_text(self, context: SemanticTurnDetectorContext, inputs: ChatData,
                            output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        """Handle HUMAN_DUPLEX_TEXT_PARTIAL input - perform interrupt detection and intent judgment"""
        text = inputs.data.get_main_data() if inputs.data else None
        if not text:
            return

        logger.info(f"SemanticTurnDetector: Received partial ASR text: {text[:50]}...")

        # Check avatar speaking state from VAD metadata
        # VAD records avatar_was_speaking_at_stream_start when entering START state
        avatar_was_speaking_at_stream_start = False
        if inputs.data and inputs.data.metadata:
            avatar_was_speaking_at_stream_start = inputs.data.metadata.get("avatar_was_speaking_at_stream_start", False)
            logger.info(
                f"SemanticTurnDetector: Partial text metadata - "
                f"avatar_was_speaking_at_stream_start={avatar_was_speaking_at_stream_start}"
            )

        # Only proceed with interrupt detection if avatar was speaking at stream start
        # Skip interrupt detection if avatar was NOT speaking (even if continue_from_stream exists)
        if not avatar_was_speaking_at_stream_start:
            logger.debug(
                f"SemanticTurnDetector: Partial text received but avatar was NOT speaking at stream start, "
                f"skipping interrupt detection"
            )
            return

        # Get stream_id for deduplication
        stream_key = inputs.stream_id.key if inputs.stream_id else None

        # Deduplication: use stream_id + text to avoid race conditions
        # Update state immediately to prevent concurrent requests from both passing the check
        if stream_key:
            last_text = context.processed_partial_texts.get(stream_key)
            if last_text == text:
                logger.debug(
                    f"SemanticTurnDetector: Skipping duplicate partial text for stream {stream_key}: {text[:50]}..."
                )
                return
            # Immediately update state to prevent race condition
            context.processed_partial_texts[stream_key] = text

        # Get current avatar text to check for context change
        current_avatar_text = self._get_current_avatar_text(context)
        
        # Legacy deduplication check (kept for backward compatibility)
        # If avatar_text changed, it's a new conversation turn - should re-process even if user text is same
        is_same_context = (current_avatar_text == context.last_partial_avatar_text)
        is_same_text = (text == context.last_partial_text)
        
        if is_same_text and is_same_context:
            logger.debug(f"SemanticTurnDetector: Skipping duplicate partial text (same text and context): {text[:50]}...")
            return
        
        # Update last partial text and context (legacy fields)
        context.last_partial_text = text
        context.last_partial_avatar_text = current_avatar_text

        # Avatar was speaking at stream start - check for interrupt
        if context.config.enable_interrupt_detection:
            logger.info(
                "SemanticTurnDetector: Partial text - avatar was speaking at stream start, "
                "using partial text for stop-only barge-in"
            )
            # Partial ASR is intentionally stop-only. Submitting partial text to
            # HUMAN_TEXT makes long questions get answered from the first clause
            # and drops the later clauses. The final HUMAN_DUPLEX_TEXT stream will
            # carry the complete utterance and is the only path that can start LLM.
            intent = self._fast_barge_in_intent(
                text,
                min_new_topic_chars=context.config.partial_new_topic_min_chars,
            )
            if intent is not None:
                self._emit_interrupt_and_cancel(
                    context,
                    text,
                    inputs,
                    output_definitions,
                    should_send_text=False,
                )
            else:
                logger.debug(f"SemanticTurnDetector: Partial text ignored as filler/noise: {text[:50]}...")
        else:
            logger.debug(f"SemanticTurnDetector: Partial text received but interrupt detection disabled")

    def _handle_duplex_text(self, context: SemanticTurnDetectorContext, inputs: ChatData,
                           output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        """Handle HUMAN_DUPLEX_TEXT input"""
        text = inputs.data.get_main_data()
        if not text:
            return

        # Accumulate text for current utterance
        stream_key = inputs.stream_id.key if inputs.stream_id else None
        if stream_key != context.current_utterance_stream_key:
            # New stream, reset accumulated text
            context.current_utterance_text = text
            context.current_utterance_stream_key = stream_key

            # Get the REAL time when user started speaking from SessionHistory
            # This is the HUMAN_DUPLEX_AUDIO STREAM_BEGIN time, not when ASR result arrives
            if context.session_history:
                context.current_utterance_start_time = context.session_history.get_stream_start_time(
                    ChatDataType.HUMAN_DUPLEX_AUDIO,
                    most_recent=True
                )
                logger.debug(f"SemanticTurnDetector: User speech start time from history: {context.current_utterance_start_time}")

            # Fallback to current time if history lookup failed
            if context.current_utterance_start_time is None:
                context.current_utterance_start_time = time.monotonic()
                logger.warning("SemanticTurnDetector: Could not find HUMAN_DUPLEX_AUDIO start time in history, using current time")
            
            # Check avatar speaking state from VAD metadata
            # VAD records avatar_was_speaking_at_stream_start when entering START state
            # This state persists throughout the VAD cycle and is passed via inheritable metadata
            avatar_was_speaking_at_stream_start = False
            continue_from_stream = None
            if inputs.data and inputs.data.metadata:
                avatar_was_speaking_at_stream_start = inputs.data.metadata.get("avatar_was_speaking_at_stream_start", False)
                continue_from_stream = inputs.data.metadata.get("continue_from_stream")
                
                logger.info(
                    f"SemanticTurnDetector: Stream metadata - "
                    f"avatar_was_speaking_at_stream_start={avatar_was_speaking_at_stream_start}, "
                    f"continue_from_stream={continue_from_stream}"
                )
        else:
            # Same stream, accumulate text
            context.current_utterance_text = text  # ASR usually sends full text
            # Get metadata from current input (should be same as first data)
            avatar_was_speaking_at_stream_start = False
            continue_from_stream = None
            if inputs.data and inputs.data.metadata:
                avatar_was_speaking_at_stream_start = inputs.data.metadata.get("avatar_was_speaking_at_stream_start", False)
                continue_from_stream = inputs.data.metadata.get("continue_from_stream")

        # Decision logic based on avatar_was_speaking_at_stream_start metadata from VAD
        # This is more accurate than checking session_history because VAD records the state
        # at the exact moment of entering START state
        if avatar_was_speaking_at_stream_start and context.config.enable_interrupt_detection:
            # Avatar was speaking when stream started - check for interrupt
            # However, if continue_from_stream exists (POST_END reconnection), we need to check
            # if avatar is actually still speaking, as it may have finished playback
            if continue_from_stream:
                # POST_END reconnection - check if avatar is actually still speaking
                is_avatar_still_speaking = False
                if context.session_history:
                    active_streams = context.session_history.get_active_avatar_streams()
                    is_avatar_still_speaking = len(active_streams) > 0
                
                if is_avatar_still_speaking:
                    # Avatar is still speaking - check for interrupt
                    logger.info(
                        f"SemanticTurnDetector: POST_END reconnection, avatar still speaking, checking interrupt "
                        f"(continue_from_stream={continue_from_stream})"
                    )
                    self._check_interrupt(context, context.current_utterance_text, inputs, output_definitions)
                else:
                    # Avatar has finished playback - treat as passthrough (not an interrupt)
                    logger.info(
                        f"SemanticTurnDetector: POST_END reconnection, avatar finished playback, "
                        f"treating as continuous speech input (passthrough, continue_from_stream={continue_from_stream})"
                    )
                    if inputs.is_last_data:
                        logger.info(
                            f"SemanticTurnDetector: Passing through text (POST_END reconnection after avatar finished): "
                            f"{context.current_utterance_text[:50]}..."
                        )
                        self._submit_human_text(context, context.current_utterance_text, inputs, output_definitions)
            else:
                # Normal interrupt detection (not POST_END reconnection)
                logger.info(
                    f"SemanticTurnDetector: Avatar was speaking at stream start, checking interrupt"
                )
                self._check_interrupt(context, context.current_utterance_text, inputs, output_definitions)
        elif not avatar_was_speaking_at_stream_start:
            # Avatar was NOT speaking when stream started
            # If continue_from_stream exists, this is a POST_END reconnection - passthrough
            # Otherwise, normal processing (completion detection)
            if continue_from_stream:
                # POST_END reconnection - passthrough (treat as continuous speech)
                # Submit text when stream ends (is_last_data=True)
                logger.info(
                    f"SemanticTurnDetector: Avatar was NOT speaking at stream start + continue_from_stream, "
                    f"treating as continuous speech input (passthrough)"
                )
                if inputs.is_last_data:
                    logger.info(
                        f"SemanticTurnDetector: Passing through text (POST_END reconnection, completion detection disabled): "
                        f"{context.current_utterance_text[:50]}..."
                    )
                    self._submit_human_text(context, context.current_utterance_text, inputs, output_definitions)
            elif context.config.enable_completion_detection:
                # Normal processing - handle based on completion detection setting
                if inputs.is_last_data:
                    # Stream ended, submit the text
                    self._submit_human_text(context, context.current_utterance_text, inputs, output_definitions)
                else:
                    # Check if utterance is complete
                    self._check_completion(context, context.current_utterance_text, inputs, output_definitions)
            else:
                # Completion detection disabled - submit text when stream ends
                if inputs.is_last_data:
                    logger.info(f"SemanticTurnDetector: Passing through text (completion detection disabled): {context.current_utterance_text[:50]}...")
                    self._submit_human_text(context, context.current_utterance_text, inputs, output_definitions)

    def _fast_barge_in_intent(self, text: str, min_new_topic_chars: int = 8) -> Optional[str]:
        """Return an immediate barge-in intent without calling a remote LLM."""
        quick_intent = self._quick_interrupt_intent(text)
        if quick_intent == "pure_interrupt":
            return quick_intent

        clean = self._normalize_interrupt_text(text)
        if not clean:
            return None

        filler_only = {
            "嗯", "啊", "呃", "额", "哦", "喂", "诶", "唉", "好", "好的",
            "嗯嗯", "啊啊", "哦哦", "那么", "然后", "就是", "这个", "那个",
            "uh", "um", "hmm", "ok", "okay",
        }
        if clean in filler_only:
            return None

        min_new_topic_chars = max(3, int(min_new_topic_chars or 8))
        if quick_intent == "has_new_topic" and len(clean) >= min_new_topic_chars:
            return quick_intent

        # If the user says anything meaningful while the avatar is speaking, stop
        # playback immediately. Short non-question fragments are treated as stop-only
        # to avoid sending ASR filler text as a new user request.
        if len(clean) >= min_new_topic_chars or any(marker in clean for marker in (
            "??", "??", "?", "??", "??", "??", "??", "???",
            "???", "?", "??", "??", "??", "???", "????",
            "question", "answer", "tellme", "explain", "why", "how",
        )):
            return "has_new_topic"

        return None

    def _check_interrupt(self, context: SemanticTurnDetectorContext, text: str, inputs: ChatData,
                        output_definitions: Optional[Dict[ChatDataType, HandlerDataInfo]] = None):
        """Check if user wants to interrupt avatar.

        In full-duplex playback, responsiveness matters more than a remote
        semantic judgment call. Use deterministic local rules so barge-in happens
        immediately, then optionally pass meaningful new-topic text downstream.
        """
        normalized_text = self._normalize_interrupt_text(text)
        intent = self._fast_barge_in_intent(text, min_new_topic_chars=3)
        if intent is None:
            if len(normalized_text) < context.config.min_text_length_for_interrupt:
                return
            logger.debug(f"SemanticTurnDetector: Ignoring filler/noise during playback: {text[:50]}...")
            return

        should_send_text = (intent == "has_new_topic")
        now = time.monotonic()
        if now - context.last_interrupt_time < context.interrupt_cooldown and not should_send_text:
            return
        logger.info(
            f"SemanticTurnDetector: Fast barge-in intent={intent}, "
            f"triggering interrupt immediately: {text[:50]}..."
        )
        self._emit_interrupt_and_cancel(
            context, text, inputs, output_definitions, should_send_text=should_send_text
        )

    def _detect_interrupt_llm(self, context: SemanticTurnDetectorContext, user_text: str, avatar_text: str) -> str:
        """Use LLM to detect if user wants to interrupt

        Args:
            context: Handler context
            user_text: User's speech text
            avatar_text: Current avatar speech text (pre-fetched to avoid repeated queries)
        """
        try:
            # Get dialog history
            dialog_history = self._get_dialog_history(context)

            prompt = self.INTERRUPT_PROMPT.format(
                dialog_history=dialog_history,
                avatar_text=avatar_text,
                user_text=user_text
            )

            # Log request details
            logger.info(
                f"SemanticTurnDetector LLM request: "
                f"api_url={context.config.api_url}, "
                f"model={context.config.model_name}, "
                f"user_text={user_text[:50]}..."
            )
            logger.info(f"SemanticTurnDetector LLM prompt: {prompt}")

            response = context.llm_client.chat.completions.create(
                model=context.config.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0.1
            )
            # Log response details
            result = response.choices[0].message.content.strip()
            logger.info(f"SemanticTurnDetector LLM response: result={result}, model={response.model}")
            return result
        except Exception as e:
            # Log detailed error info
            logger.error(
                f"SemanticTurnDetector: LLM interrupt detection failed: {e}, "
                f"api_url={context.config.api_url}, "
                f"model={context.config.model_name}"
            )
            return "打断"  # Default to interrupt on error

    def _check_completion(self, context: SemanticTurnDetectorContext, text: str,
                          inputs: ChatData, output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        """Check if user utterance is complete"""
        if len(text) < context.config.min_text_length_for_completion:
            # Too short, request extended wait
            self._emit_semantic_wait(context)
            return

        if context.llm_client is None:
            # No LLM, can't detect completion
            return

        result = self._detect_completion_llm(context, text)
        if result == "未完":
            self._emit_semantic_wait(context)
        else:
            # Completion detected, submit text
            self._submit_human_text(context, text, inputs, output_definitions)

    def _detect_completion_llm(self, context: SemanticTurnDetectorContext, user_text: str) -> str:
        """Use LLM to detect if utterance is complete"""
        try:
            dialog_history = self._get_dialog_history(context)

            prompt = self.COMPLETION_PROMPT.format(
                dialog_history=dialog_history,
                user_text=user_text
            )

            response = context.llm_client.chat.completions.create(
                model=context.config.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0.1
            )

            result = response.choices[0].message.content.strip()
            logger.debug(f"SemanticTurnDetector completion detection: {result}")
            return result
        except Exception as e:
            logger.error(f"SemanticTurnDetector: LLM completion detection failed: {e}")
            return "完成"  # Default to complete on error

    def _get_dialog_history(self, context: SemanticTurnDetectorContext) -> str:
        """Get recent dialog history as formatted string"""
        if context.session_history is None:
            return "(无历史记录)"

        events = context.session_history.get_recent_dialog(
            max_turns=context.config.max_context_turns
        )

        if not events:
            return "(无历史记录)"

        lines = []
        for event in events:
            # Skip events with no meaningful data
            data_text = event.data if event.data else "(未获取到内容)"
            if event.data_type == ChatDataType.HUMAN_TEXT:
                lines.append(f"用户: {data_text}")
            elif event.data_type == ChatDataType.HUMAN_DUPLEX_TEXT:
                lines.append(f"用户: {data_text}")
            elif event.data_type == ChatDataType.AVATAR_TEXT:
                lines.append(f"数字人: {data_text}")

        return "\n".join(lines) if lines else "(无历史记录)"

    def _get_current_avatar_text(self, context: SemanticTurnDetectorContext) -> str:
        """Get the current avatar speech text (may be incomplete)"""
        if context.session_history is None:
            return "(无内容)"

        # Find the most recent AVATAR_TEXT events from the current stream
        events = context.session_history.get_recent_events(
            data_types=[ChatDataType.AVATAR_TEXT],
            max_count=20  # Get more events to aggregate full text
        )

        if not events:
            return "(无内容)"

        # Group by stream and get the most recent stream's aggregated text
        # AVATAR_TEXT is streamed, so we need to aggregate all chunks
        stream_texts: Dict[str, List[str]] = {}
        stream_order: List[str] = []

        for e in events:
            key = e.source_stream_key or e.event_id
            if key not in stream_texts:
                stream_texts[key] = []
                stream_order.append(key)
            if e.data:
                text = str(e.data).strip()
                if text:
                    stream_texts[key].append(text)

        # Get the most recent stream's text
        if stream_order:
            recent_key = stream_order[-1]
            texts = stream_texts[recent_key]
            if texts:
                return "".join(texts)

        return "(无内容)"

    def _normalize_interrupt_text(self, text: str) -> str:
        """Normalize ASR text for fast interrupt rules."""
        import re
        text = (text or "").lower().strip()
        text = re.sub(r"<\|.*?\|>", "", text)
        return re.sub(r"[\s,，。.!！?？~、：:；;\"'‘’“”（）()\[\]{}]+", "", text)

    def _quick_interrupt_intent(self, text: str) -> Optional[str]:
        """Fast deterministic interrupt classifier.

        Returns "pure_interrupt", "has_new_topic", or None.
        """
        clean = self._normalize_interrupt_text(text)
        if not clean:
            return None

        noise_fillers = {
            "嗯", "啊", "呃", "额", "哦", "喂", "诶", "唉", "好", "好的",
            "嗯嗯", "啊啊", "哦哦", "那么", "然后", "就是", "这个", "那个",
            "你", "说", "手", "了", "过", "喂喂", "withitn",
            "uh", "um", "hmm", "ok", "okay",
        }
        if clean in noise_fillers:
            return None

        new_topic_markers = (
            "我想问", "我想说", "我想补充", "我要问", "我要说", "问一下",
            "回答", "回复", "讲一下", "说一下", "解释", "换个", "换一个",
            "重新", "不是", "不对", "错了", "先回答", "先说", "请回答",
            "请你", "帮我", "能不能", "继续", "为什么", "怎么", "怎么样",
            "是什么", "怎么办", "天气", "模拟", "扮演", "作为", "导师",
            "面试官", "研究者", "生物", "实验", "方案", "问题", "方法", "结果",
            "北京", "上海", "深圳", "广州", "今天", "明天", "昨天", "现在",
            "wait", "holdon", "actually", "but", "question", "answer", "tellme",
            "explain", "why", "how", "what", "can", "could",
        )
        has_new_topic_marker = any(marker in clean for marker in new_topic_markers)

        pure_commands = {
            "停", "停止", "停下", "停下来", "停一下", "暂停", "暂停一下",
            "等等", "等一下", "等一等", "等会", "等会儿",
            "别", "别说", "别讲", "先别", "先别说", "先别讲",
            "不要", "不要说", "不要讲",
            "别说了", "不要说了", "别讲了", "不要讲了", "先别说", "先不要说",
            "够了", "可以了", "好了", "行了", "安静", "闭嘴",
            "stop", "stopit", "stopnow", "pause", "enough", "thatsenough",
            "shutup", "bequiet", "quiet", "holdon", "wait", "waitamoment", "waitasecond",
        }
        if clean in pure_commands:
            return "pure_interrupt"

        # New questions often start with a stop word, e.g. "wait, answer this".
        if has_new_topic_marker:
            return "has_new_topic"

        if len(clean) <= 8:
            for cmd in pure_commands:
                if cmd and (clean.startswith(cmd) or clean.endswith(cmd)):
                    return "pure_interrupt"

        interrupt_markers = (
            "等一下", "等等", "等一等", "停一下", "暂停", "打断",
            "别", "别说", "别讲", "先别说", "不要", "不要说", "不要讲",
            "别说了", "不要说了", "停", "stop", "wait", "holdon",
        )
        has_interrupt_marker = any(marker in clean for marker in interrupt_markers)

        if has_interrupt_marker and len(clean) >= 5:
            if has_new_topic_marker or len(clean) >= 10:
                return "has_new_topic"
            return "pure_interrupt"

        if len(clean) >= 8:
            return "has_new_topic"

        # Chinese short utterances often carry the whole new question, e.g.
        # "北京天气", "换一个", "不对", "继续". Treat meaningful short text as
        # a new topic so barge-in resumes answering instead of only stopping.
        if any("\u4e00" <= ch <= "\u9fff" for ch in clean) and len(clean) >= 3:
            return "has_new_topic"

        return None

    def _is_pure_stop_command(self, text: str) -> bool:
        """Check if the text is a pure stop/pause command without new topic."""
        return self._quick_interrupt_intent(text) == "pure_interrupt"

    def _post_interrupt_guard_active(self, context: SemanticTurnDetectorContext,
                                     now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        guard_seconds = max(0.0, float(context.config.post_interrupt_fragment_guard_seconds or 0.0))
        if guard_seconds <= 0:
            return False
        last_interrupt_at = max(
            float(context.last_interrupt_time or 0.0),
            float(context.last_external_interrupt_time or 0.0),
        )
        return last_interrupt_at > 0 and now - last_interrupt_at <= guard_seconds

    def _is_meaningful_user_question(self, text: str) -> bool:
        """True when ASR text looks answerable, not just a barge-in syllable."""
        clean = self._normalize_interrupt_text(text)
        if not clean:
            return False

        if "?" in (text or "") or "？" in (text or ""):
            return len(clean) >= 2

        domain_or_content_markers = (
            "对照", "实验", "小鼠", "动物", "细胞", "基因", "蛋白",
            "培养", "处理", "造模", "样本", "指标", "伦理", "转染",
            "crispr", "pcr", "western", "qpcr", "rna", "dna", "protein",
        )

        generic_request_markers = (
            "帮我", "告诉我", "解释", "回答", "讲一下", "说一下",
            "分析", "比较", "看一下", "说说",
        )
        if any(marker in clean for marker in generic_request_markers):
            if len(clean) >= 10 or any(marker in clean for marker in domain_or_content_markers):
                return True
            return False

        explicit_question_markers = (
            "怎么", "如何", "为什么", "是什么", "怎么办", "应该", "注意",
            "什么", "多少", "哪里", "哪个", "哪种", "哪一个", "谁", "几点",
            "设计", "区别", "步骤", "方案", "流程", "原因", "结果",
            "能不能", "可不可以",
            "how", "why", "what", "can", "could", "tellme", "explain",
        )
        if len(clean) >= 3 and any(marker in clean for marker in explicit_question_markers):
            return True

        lead_markers = ("我想问", "我要问", "问一下", "请问", "换个问题")
        if any(marker in clean for marker in lead_markers):
            if len(clean) >= 7 or any(marker in clean for marker in domain_or_content_markers):
                return True

        domain_markers = (
            "对照组", "实验组", "动物实验", "小鼠", "细胞", "生物",
            "研究", "造模", "抑郁", "样本量", "伦理", "指标",
            "crispr", "pcr", "rna", "dna", "protein",
        )
        if len(clean) >= 3 and any(marker in clean for marker in domain_markers):
            return True
        if len(clean) >= 8 and any(marker in clean for marker in domain_markers):
            return True

        if len(clean) >= 4 and clean.endswith(("呢", "吗", "么")):
            return True

        return len(clean) >= 12

    def _looks_like_post_interrupt_fragment(self, context: SemanticTurnDetectorContext,
                                            text: str) -> bool:
        clean = self._normalize_interrupt_text(text)
        if not clean:
            return True

        filler_fragments = {
            "嗯", "啊", "呃", "额", "哦", "喂", "诶", "唉",
            "嗯嗯", "啊啊", "呃呃", "额额", "哦哦",
            "啊我", "呃我", "嗯我", "我", "我想", "我说", "你",
            "说", "手", "了", "过", "怎呀", "咋呀", "那么", "然后", "就是", "这个", "那个",
            "好", "好的", "对", "是", "可以", "行",
            "uh", "um", "hmm", "ok", "okay",
        }
        if clean in filler_fragments:
            return True

        generic_request_markers = (
            "帮我", "告诉我", "解释", "回答", "讲一下", "说一下",
            "分析", "比较", "看一下", "说说",
        )
        domain_or_content_markers = (
            "对照", "实验", "小鼠", "动物", "细胞", "基因", "蛋白",
            "培养", "处理", "造模", "样本", "指标", "伦理", "转染",
            "crispr", "pcr", "western", "qpcr", "rna", "dna", "protein",
        )
        if (
            len(clean) <= 10
            and any(marker in clean for marker in generic_request_markers)
            and not any(marker in clean for marker in domain_or_content_markers)
        ):
            return True

        if self._is_meaningful_user_question(text):
            return False

        max_chars = max(1, int(context.config.post_interrupt_fragment_max_chars or 6))
        if len(clean) <= max_chars:
            return True

        incomplete_prefixes = ("我想", "我要", "你能", "能不能", "等一下", "换个问题")
        return len(clean) <= 10 and any(clean.startswith(prefix) for prefix in incomplete_prefixes)

    def _judge_interrupt_intent(self, context: SemanticTurnDetectorContext, interrupt_text: str, avatar_text: str) -> str:
        """Use LLM to judge interrupt intent: pure_interrupt or has_new_topic

        Args:
            context: Handler context
            interrupt_text: Text that triggered the interrupt
            avatar_text: Current avatar speech text (pre-fetched to avoid repeated queries)
        """
        # First check if it's a pure stop command using heuristic
        # This is a fast path that doesn't require LLM
        if self._is_pure_stop_command(interrupt_text):
            logger.info(f"SemanticTurnDetector: Detected pure stop command via heuristic: {interrupt_text[:50]}...")
            return "pure_interrupt"

        if context.interrupt_judge_llm_client is None:
            logger.warning("SemanticTurnDetector: Interrupt intent judgment LLM client not available, defaulting to has_new_topic")
            return "has_new_topic"  # Default to has_new_topic to be safe

        try:
            prompt = self.INTERRUPT_INTENT_PROMPT.format(
                avatar_text=avatar_text,
                interrupt_text=interrupt_text
            )

            logger.info(
                f"SemanticTurnDetector: Interrupt intent judgment request, "
                f"api_url={context.config.interrupt_judge_api_url}, "
                f"model={context.config.interrupt_judge_model_name}, "
                f"interrupt_text={interrupt_text[:50]}..."
            )

            response = context.interrupt_judge_llm_client.chat.completions.create(
                model=context.config.interrupt_judge_model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=15,
                temperature=0.1,
                # Disable thinking for Qwen3 - use chat_template_kwargs for vLLM/PAI-EAS
                extra_body={"chat_template_kwargs": {"enable_thinking": False}}
            )

            result = response.choices[0].message.content.strip()
            logger.info(f"SemanticTurnDetector: Interrupt intent judgment response: {result}")

            # Remove <think>...</think> tags if present (some models may still include them)
            import re
            result_cleaned = re.sub(r'<think>.*?</think>', '', result, flags=re.DOTALL).strip()
            # Also handle incomplete thinking tags (response may be truncated)
            result_cleaned = re.sub(r'<think>.*$', '', result_cleaned, flags=re.DOTALL).strip()

            if result_cleaned != result:
                logger.info(f"SemanticTurnDetector: Cleaned thinking tags from response: {result_cleaned}")
                result = result_cleaned

            # Validate and normalize result
            result_lower = result.lower()
            if "pure_interrupt" in result_lower:
                return "pure_interrupt"
            elif "has_new_topic" in result_lower or "new_topic" in result_lower:
                return "has_new_topic"
            else:
                # LLM response was unexpected - use heuristic fallback
                logger.warning(f"SemanticTurnDetector: Unexpected interrupt intent judgment result: {result}")
                # For safety, if we can't determine intent and text is short, assume pure_interrupt
                if len(interrupt_text.strip()) < 50:
                    logger.info(f"SemanticTurnDetector: Short text with unclear intent, defaulting to pure_interrupt")
                    return "pure_interrupt"
                else:
                    logger.info(f"SemanticTurnDetector: Longer text with unclear intent, defaulting to has_new_topic")
                    return "has_new_topic"

        except Exception as e:
            logger.error(
                f"SemanticTurnDetector: Interrupt intent judgment failed: {e}, "
                f"api_url={context.config.interrupt_judge_api_url}, "
                f"model={context.config.interrupt_judge_model_name}"
            )
            # On error, use heuristic: short text is likely pure interrupt
            if len(interrupt_text.strip()) < 50:
                return "pure_interrupt"
            return "has_new_topic"

    def _emit_interrupt_and_cancel(self, context: SemanticTurnDetectorContext, trigger_text: str,
                                   inputs: Optional[ChatData] = None,
                                   output_definitions: Optional[Dict[ChatDataType, HandlerDataInfo]] = None,
                                   should_send_text: bool = False):
        """Emit INTERRUPT signal. Stream cancellation is handled by InterruptHandler.

        Handler responsibility: decide WHEN to interrupt (algorithm) and emit the signal.
        InterruptHandler responsibility: cancel stream chains (HOW).

        Args:
            context: Handler context
            trigger_text: Text that triggered the interrupt
            inputs: Original ChatData input (for stream_id reference), optional
            output_definitions: Output definitions for sending HUMAN_TEXT if needed
            should_send_text: Whether to send trigger_text as HUMAN_TEXT to downstream LLM
        """
        logger.info(f"SemanticTurnDetector: Triggering interrupt, user said: {trigger_text[:50]}..., should_send_text={should_send_text}")

        interrupt_at = time.monotonic()
        context.last_interrupt_time = interrupt_at

        # Check if there are active playback streams to interrupt
        has_active_playback = False
        if context.stream_manager:
            interruptible_types = {
                ChatDataType.CLIENT_PLAYBACK,
                ChatDataType.AVATAR_AUDIO,
                ChatDataType.AVATAR_TEXT,
            }
            active_playback = [
                s for s in context.stream_manager.get_active_streams()
                if s.identity.data_type in interruptible_types
            ]
            has_active_playback = len(active_playback) > 0
        elif context.session_history is not None:
            active_playback_events = context.session_history.get_active_avatar_streams()
            has_active_playback = bool(active_playback_events)

        if not has_active_playback:
            logger.debug("SemanticTurnDetector: No active playback streams to interrupt")
            if should_send_text and output_definitions and ChatDataType.HUMAN_TEXT in output_definitions:
                if inputs is not None:
                    logger.info(f"SemanticTurnDetector: Avatar finished, sending text without interrupt: {trigger_text[:50]}...")
                    self._submit_human_text(context, trigger_text, inputs, output_definitions, immediate=True)
            else:
                self._cancel_pending_human_text(context, "pure interrupt without active playback")
            return

        # Emit INTERRUPT signal — InterruptHandler will handle stream cancellation and history
        cancelled_count = 0
        if should_send_text and context.stream_manager:
            cancelled = context.stream_manager.cancel_avatar_reply_streams()
            cancelled_count = len(cancelled)
            logger.info(
                f"SemanticTurnDetector: Pre-cancelled {cancelled_count} old avatar reply streams "
                "before submitting interrupt question"
            )

        interrupt_signal = ChatSignal(
            type=ChatSignalType.INTERRUPT,
            source_type=ChatSignalSourceType.HANDLER,
            source_name=context.owner,
            signal_data={
                "reason": "semantic_interrupt",
                "trigger_text": trigger_text[:100],
                "emitted_at": interrupt_at,
                "should_send_text": should_send_text,
                "cancel_already_done": should_send_text and context.stream_manager is not None,
                "cancelled_count": cancelled_count,
            }
        )
        context.emit_signal(interrupt_signal)

        # If interrupt carries new topic, send trigger_text as HUMAN_TEXT to downstream LLM
        if should_send_text and output_definitions and ChatDataType.HUMAN_TEXT in output_definitions:
            if inputs is None:
                logger.warning("SemanticTurnDetector: should_send_text=True but inputs is None")
            else:
                logger.info(f"SemanticTurnDetector: Sending trigger text as HUMAN_TEXT: {trigger_text[:50]}...")
                with context.pending_human_text_lock:
                    pending_stream_key = context.pending_human_text_stream_key
                incoming_stream_key = inputs.stream_id.stream_key_str if inputs.stream_id else ""
                if pending_stream_key and incoming_stream_key and pending_stream_key != incoming_stream_key:
                    self._cancel_pending_human_text(context, "new interrupt question")
                self._submit_human_text(context, trigger_text, inputs, output_definitions, immediate=True)
        elif not should_send_text:
            self._cancel_pending_human_text(context, "pure interrupt")

    def _emit_semantic_wait(self, context: SemanticTurnDetectorContext):
        """Emit SEMANTIC_WAIT signal to extend VAD waiting time"""
        wait_signal = ChatSignal(
            type=ChatSignalType.SEMANTIC_WAIT,
            source_type=ChatSignalSourceType.HANDLER,
            source_name=context.owner,
        )
        context.emit_signal(wait_signal)
        logger.debug("SemanticTurnDetector: Emitted SEMANTIC_WAIT signal")

    def _submit_human_text(self, context: SemanticTurnDetectorContext, text: str,
                          inputs: ChatData, output_definitions: Dict[ChatDataType, HandlerDataInfo],
                          immediate: bool = False):
        """Queue HUMAN_TEXT briefly so adjacent ASR fragments become one turn."""
        text = (text or "").strip()
        if not text:
            return
        if immediate or not context.config.enable_human_text_merge:
            self._submit_human_text_now(context, text, inputs, output_definitions)
            return
        self._queue_human_text_submission(context, text, inputs, output_definitions)

    def _merge_human_text_fragments(self, old_text: str, new_text: str, same_stream: bool) -> str:
        old_text = (old_text or "").strip()
        new_text = (new_text or "").strip()
        if not old_text:
            return new_text
        if not new_text:
            return old_text

        old_norm = self._normalize_interrupt_text(old_text)
        new_norm = self._normalize_interrupt_text(new_text)
        if old_norm == new_norm:
            return old_text if len(old_text) >= len(new_text) else new_text
        if old_norm and old_norm in new_norm:
            return new_text
        if new_norm and new_norm in old_norm:
            return old_text

        # Same ASR stream usually sends replacement text, not a new sentence.
        if same_stream:
            return new_text if len(new_norm) >= len(old_norm) else old_text

        sentence_end_chars = ".!?;:\n" + "\u3002\uff1f\uff01\uff1b\uff1a\uff0c\u3001"
        separator = "" if old_text.endswith(tuple(sentence_end_chars)) else "\uff0c"
        return f"{old_text}{separator}{new_text}"

    def _looks_like_continuation_fragment(self, text: str) -> bool:
        clean = self._normalize_interrupt_text(text)
        if not clean:
            return False

        independent_starts = (
            "\u600e\u4e48", "\u5982\u4f55", "\u4e3a\u4ec0\u4e48", "\u662f\u4ec0\u4e48",
            "\u80fd\u4e0d\u80fd", "\u5e2e\u6211", "\u6211\u60f3", "\u6211\u8981",
            "\u6362\u4e2a", "\u6362\u4e00\u4e2a", "\u91cd\u65b0", "\u55c2",
            "how", "why", "what", "can", "could", "tellme",
        )
        if any(clean.startswith(marker) for marker in independent_starts):
            return False

        continuation_starts = (
            "\u5206\u522b", "\u6bcf\u4e00\u4e2a", "\u6bcf\u4e2a", "\u5404\u81ea",
            "\u8fd8\u6709", "\u7136\u540e", "\u53e6\u5916", "\u4ee5\u53ca",
            "\u5e76\u4e14", "\u540c\u65f6", "\u63a5\u7740", "\u7ee7\u7eed",
            "\u7b2c\u4e8c", "\u7b2c\u4e09", "\u7b2c\u56db", "\u7b2c\u4e94",
            "\u7b2c2", "\u7b2c3", "\u7b2c4", "\u7b2c5",
            "\u4e0a\u9762", "\u524d\u9762", "\u521a\u624d",
            "and", "also", "then", "second", "third",
        )
        if any(clean.startswith(marker) for marker in continuation_starts):
            return True

        tail_markers = (
            "\u597d\u5904", "\u4f18\u70b9", "\u7f3a\u70b9", "\u98ce\u9669",
            "\u6ce8\u610f\u4e8b\u9879", "\u8bfb\u51fa\u6307\u6807",
            "\u91cd\u590d\u6b21\u6570", "\u5bf9\u7167\u7ec4",
            "\u6bcf\u4e00\u6b65", "\u6bcf\u4e2a\u7684",
            "benefit", "benefits", "pros", "cons",
        )
        return len(clean) <= 28 and any(marker in clean for marker in tail_markers)

    def _merge_with_recent_turn_if_needed(
        self,
        context: SemanticTurnDetectorContext,
        text: str,
        stream_key: str,
        now: float,
    ) -> str:
        previous_text = (context.recent_final_human_text or "").strip()
        if not previous_text:
            return text

        window = max(0.0, float(context.config.recent_turn_merge_window_seconds or 0.0))
        if window <= 0 or now - context.recent_final_human_text_at > window:
            return text

        previous_stream_key = context.recent_final_human_text_stream_key
        if stream_key and previous_stream_key and stream_key == previous_stream_key:
            return text
        if not self._looks_like_continuation_fragment(text):
            return text

        merged_text = self._merge_human_text_fragments(previous_text, text, same_stream=False)
        logger.info(
            "SemanticTurnDetector: merged continuation-like HUMAN_TEXT with recent turn: "
            f"{merged_text[:100]}..."
        )
        return merged_text

    def _queue_human_text_submission(self, context: SemanticTurnDetectorContext, text: str,
                                     inputs: ChatData,
                                     output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        stream_key = inputs.stream_id.stream_key_str if inputs.stream_id else ""
        now = time.monotonic()
        guard_active = self._post_interrupt_guard_active(context, now)
        # After a barge-in, never merge the new utterance into the previous user
        # turn. That previous turn may be the one the avatar was answering.
        if not guard_active:
            text = self._merge_with_recent_turn_if_needed(context, text, stream_key, now)
        normalized_text = self._normalize_interrupt_text(text)
        delay = max(0.0, float(context.config.submit_merge_window_seconds or 0.0))
        if 0 < len(normalized_text) <= context.config.short_fragment_max_chars:
            delay = max(delay, float(context.config.short_fragment_merge_window_seconds or delay))
        if guard_active and self._looks_like_post_interrupt_fragment(context, text):
            delay = max(delay, min(1.8, float(context.config.post_interrupt_fragment_guard_seconds or 0.0)))
            logger.info(
                "SemanticTurnDetector: holding post-interrupt ASR fragment for merge: "
                f"{text[:80]}..."
            )
        if guard_active and self._is_meaningful_user_question(text):
            delay = max(delay, 0.75)
            delay = min(delay, 1.0)

        if delay <= 0:
            self._submit_human_text_now(context, text, inputs, output_definitions)
            return

        with context.pending_human_text_lock:
            same_stream = bool(stream_key and stream_key == context.pending_human_text_stream_key)
            merged_text = self._merge_human_text_fragments(
                context.pending_human_text,
                text,
                same_stream=same_stream,
            )
            context.pending_human_text = merged_text
            context.pending_human_text_inputs = inputs
            context.pending_human_text_output_definitions = output_definitions
            context.pending_human_text_stream_key = stream_key
            context.pending_human_text_seq += 1
            seq = context.pending_human_text_seq

            if context.pending_human_text_timer is not None:
                context.pending_human_text_timer.cancel()
            timer = threading.Timer(delay, self._flush_pending_human_text, args=(context, seq))
            timer.daemon = True
            context.pending_human_text_timer = timer
            timer.start()

        logger.info(
            f"SemanticTurnDetector: queued HUMAN_TEXT for merge in {delay:.2f}s: "
            f"{merged_text[:80]}..."
        )

    def _flush_pending_human_text(self, context: SemanticTurnDetectorContext,
                                  seq: Optional[int] = None, force: bool = False):
        with context.pending_human_text_lock:
            if not force and seq is not None and seq != context.pending_human_text_seq:
                return
            text = context.pending_human_text
            inputs = context.pending_human_text_inputs
            output_definitions = context.pending_human_text_output_definitions
            context.pending_human_text = ""
            context.pending_human_text_inputs = None
            context.pending_human_text_output_definitions = None
            context.pending_human_text_stream_key = ""
            context.pending_human_text_timer = None

        if text and inputs is not None and output_definitions is not None:
            self._submit_human_text_now(context, text, inputs, output_definitions)

    def _cancel_pending_human_text(self, context: SemanticTurnDetectorContext, reason: str):
        with context.pending_human_text_lock:
            if context.pending_human_text_timer is not None:
                context.pending_human_text_timer.cancel()
            if context.pending_human_text:
                logger.info(
                    f"SemanticTurnDetector: dropped pending HUMAN_TEXT ({reason}): "
                    f"{context.pending_human_text[:80]}..."
                )
            context.pending_human_text = ""
            context.pending_human_text_inputs = None
            context.pending_human_text_output_definitions = None
            context.pending_human_text_stream_key = ""
            context.pending_human_text_timer = None

    def _submit_human_text_now(self, context: SemanticTurnDetectorContext, text: str,
                               inputs: ChatData, output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        """Submit HUMAN_TEXT to downstream LLM"""
        if ChatDataType.HUMAN_TEXT not in output_definitions:
            return

        text = (text or "").strip()
        if not text:
            return

        now = time.monotonic()
        if (
            self._post_interrupt_guard_active(context, now)
            and self._looks_like_post_interrupt_fragment(context, text)
            and not self._is_meaningful_user_question(text)
        ):
            logger.info(
                "SemanticTurnDetector: dropped post-interrupt ASR fragment at final submit: "
                f"{text[:80]}..."
            )
            return

        stream_key = inputs.stream_id.stream_key_str if inputs.stream_id else ""
        normalized_text = self._normalize_interrupt_text(text)
        submission_key = f"{stream_key}:{normalized_text}" if stream_key else normalized_text
        if submission_key and submission_key in context.submitted_human_text_streams:
            logger.info(f"SemanticTurnDetector: Skipping duplicate HUMAN_TEXT submission: {text[:50]}...")
            return

        if normalized_text:
            for old_text, submitted_at in list(context.recent_submitted_human_texts.items()):
                if now - submitted_at > 8.0:
                    context.recent_submitted_human_texts.pop(old_text, None)
            recent_at = context.recent_submitted_human_texts.get(normalized_text)
            if recent_at is not None and now - recent_at < 2.0:
                logger.info(f"SemanticTurnDetector: Skipping recent duplicate HUMAN_TEXT: {text[:50]}...")
                return

        output_def = output_definitions[ChatDataType.HUMAN_TEXT]
        if output_def.definition is None:
            definition = DataBundleDefinition()
            definition.add_entry(DataBundleEntry.create_text_entry("human_text"))
        else:
            definition = output_def.definition

        output_bundle = DataBundle(definition)
        output_bundle.set_main_data(text)
        output_bundle.metadata.update(inputs.data.metadata)

        # Add the human_duplex_audio stream key to metadata
        # This allows client to correctly track preset audio playback using continue_from_stream
        if context.current_human_duplex_audio_stream_key:
            output_bundle.add_meta("human_duplex_audio_stream_key", context.current_human_duplex_audio_stream_key)
            logger.debug(
                f"SemanticTurnDetector: Added human_duplex_audio_stream_key={context.current_human_duplex_audio_stream_key} "
                f"to HUMAN_TEXT metadata"
            )

        # 明确指定只使用当前 input stream 作为唯一的 source
        # 这确保 HUMAN_TEXT 只关联到一个 HUMAN_DUPLEX_TEXT，而不是多个
        output_streamer = context.data_submitter.get_streamer(ChatDataType.HUMAN_TEXT)
        if output_streamer is None:
            logger.warning("SemanticTurnDetector: No HUMAN_TEXT streamer available")
            return

        # 使用 inputs.stream_id 作为唯一的 source stream
        source_streams = [inputs.stream_id] if inputs.stream_id else []
        output_streamer.new_stream(source_streams)

        # 检查 stream 是否被 auto-cancel（因为 parent 被 cancel）
        # 如果是，跳过 stream_data，避免触发自动收集所有 input streams 的机制
        if output_streamer.current_stream is None:
            if source_streams:
                logger.info(
                    "SemanticTurnDetector: HUMAN_TEXT stream auto-cancelled by parent; "
                    "retrying without parent source"
                )
                output_streamer.new_stream([])
            if output_streamer.current_stream is None:
                logger.info(f"SemanticTurnDetector: Output stream was auto-cancelled, skipping output")
                context.current_utterance_text = ""
                context.current_utterance_stream_key = None
                return

        if normalized_text:
            context.recent_submitted_human_texts[normalized_text] = now
        if submission_key:
            context.submitted_human_text_streams.add(submission_key)

        output_streamer.stream_data(output_bundle, finish_stream=True)
        logger.info(f"SemanticTurnDetector: Submitted HUMAN_TEXT: {text[:50]}...")

        context.recent_final_human_text = text
        context.recent_final_human_text_at = now
        context.recent_final_human_text_stream_key = stream_key

        # Reset accumulated text
        context.current_utterance_text = ""
        context.current_utterance_stream_key = None

    def on_signal(self, context: HandlerContext, signal: ChatSignal):
        """Handle signals — CLIENT INTERRUPT is handled by InterruptHandler"""
        ctx = cast(SemanticTurnDetectorContext, context)

        if signal.type == ChatSignalType.INTERRUPT:
            signal_data = signal.signal_data or {}
            reason = str(signal_data.get("reason", "interrupt"))
            ctx.last_external_interrupt_time = time.monotonic()
            ctx.last_external_interrupt_reason = reason
            audio_barge_in_reasons = {
                "frontend_mic_barge_in",
                "rtc_mic_audio_barge_in",
                "audio_barge_in",
                "vad_audio_barge_in",
                "audio_barge_in_fast_path",
                "vad_speech_start_barge_in",
            }
            # Mic/front-end barge-in means a new user utterance is beginning.
            # Do not clear pending HUMAN_TEXT here; otherwise the recognized
            # interrupt question can disappear before it reaches the LLM.
            if (
                reason not in audio_barge_in_reasons
                and not bool(signal_data.get("should_send_text", False))
            ):
                self._cancel_pending_human_text(ctx, f"external interrupt: {reason}")
            logger.info(
                "SemanticTurnDetector: recorded interrupt guard window, "
                f"reason={reason}, should_send_text={signal_data.get('should_send_text')}"
            )
            return

        if (signal.related_stream is not None
              and signal.related_stream.data_type == ChatDataType.CLIENT_PLAYBACK):
            stream_key = signal.related_stream.stream_key_str
            logger.info(f"Received CLIENT_PLAYBACK {signal.type.value} for stream_key={stream_key}")

    def destroy_context(self, context: HandlerContext):
        ctx = cast(SemanticTurnDetectorContext, context)
        self._cancel_pending_human_text(ctx, "destroy_context")
        ctx.llm_client = None
        ctx.interrupt_judge_llm_client = None
        # Clear audio buffer
        ctx.current_audio_buffer = []
        ctx.current_audio_stream_key = None
        ctx.audio_barge_in_streams.clear()
        ctx.submitted_human_text_streams.clear()
        ctx.recent_submitted_human_texts.clear()
        ctx.recent_final_human_text = ""
        ctx.recent_final_human_text_at = 0.0
        ctx.recent_final_human_text_stream_key = ""


# Export the handler class
handler_class = SemanticTurnDetectorHandler
