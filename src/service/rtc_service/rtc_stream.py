import asyncio
import json
import time
import uuid
import weakref
from typing import Optional, Dict

import numpy as np
# noinspection PyPackageRequirements
from fastrtc import (
    AsyncAudioVideoStreamHandler,
    AudioEmitType,
    VideoEmitType,
    get_current_context,
)
from loguru import logger

from chat_engine.common.client_handler_base import ClientHandlerDelegate, ClientSessionDelegate
from chat_engine.data_models.engine_channel_type import EngineChannelType
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.session_info_data import ParticipantBasicInfoData
from chat_engine.data_models.chat_signal import ChatSignal
from chat_engine.data_models.chat_signal_type import ChatSignalType, ChatSignalSourceType
from engine_utils.interval_counter import IntervalCounter
from handlers.client.ws_client.ws_message_protocol import (
    EchoHumanText,
    EchoTextPayload,
    MessageHeader,
    MessageType,
    serialize_message,
)

def _get_h264_encoder_info():
    """Get H.264 encoder info dynamically to avoid circular imports"""
    try:
        from handlers.client.rtc_client import client_handler_rtc
        return client_handler_rtc._selected_h264_encoder, client_handler_rtc._actual_h264_encoder
    except Exception:
        return "unknown", None


class RtcStream(AsyncAudioVideoStreamHandler):
    def __init__(self,
                 session_id: Optional[str],
                 expected_layout="mono",
                 input_sample_rate=16000,
                 output_sample_rate=24000,
                 output_frame_size=480,
                 fps=30,
                 stream_start_delay = 0.5,
                 mic_auto_gain=True,
                 mic_gain_target_rms=1800.0,
                 mic_gain_max=48.0,
                 mic_noise_gate_rms=6.0,
                 mic_noise_gate_peak=18.0,
                 ):
        super().__init__(
            expected_layout=expected_layout,
            input_sample_rate=input_sample_rate,
            output_sample_rate=output_sample_rate,
            output_frame_size=output_frame_size,
            fps=fps
        )
        self.client_handler_delegate: Optional[ClientHandlerDelegate] = None
        self.client_session_delegate: Optional[ClientSessionDelegate] = None

        self.weak_factory: Optional[weakref.ReferenceType[RtcStream]] = None

        self.session_id = session_id
        self.stream_start_delay = stream_start_delay

        self.chat_channel = None
        self.chat_channel_loop = None
        self.first_audio_emitted = False

        self.quit = asyncio.Event()
        self.last_frame_time = 0

        self.emit_counter = IntervalCounter("emit counter")
        self.receive_audio_samples = 0
        self.receive_audio_report_samples = self.input_sample_rate * 3

        self.start_time = None
        self.timestamp_base = self.input_sample_rate
        self.mic_auto_gain = mic_auto_gain
        self.mic_gain_target_rms = float(mic_gain_target_rms)
        self.mic_gain_max = float(mic_gain_max)
        self.mic_noise_gate_rms = float(mic_noise_gate_rms)
        self.mic_noise_gate_peak = float(mic_noise_gate_peak)
        self.placeholder_video_frame = None
        self.last_placeholder_video_log_at = 0.0
        self.pending_audio_array = None
        self.pending_audio_offset = 0
        self.pending_audio_generation = 0
        self.last_seen_media_clear_generation = 0
        self.mute_until = 0.0
        self.last_avatar_audio_emit_at = 0.0
        self.avatar_audio_playback_until_at = 0.0
        self.last_mic_barge_in_time = 0.0
        self.mic_barge_in_strikes = 0
        self.mic_barge_in_suppressed_until = 0.0
        self.rtc_mic_barge_in_suppressed_until = 0.0
        self.last_user_barge_in_at = 0.0
        self.frontend_barge_in_locked_until_output = False
        self.frontend_barge_in_rearm_after = 0.0
        self.last_mic_voice_like_at = 0.0
        self.last_avatar_output_started_at = 0.0
        self.frontend_barge_in_lock_seconds = 8.0
        self.frontend_barge_in_quiet_rearm_seconds = 1.3

        self.streams: Dict[str, RtcStream] = {}
        self.owns_session = False

    def _audio_frame_size(self) -> int:
        return max(1, int(self.output_frame_size or 480))

    def _silence_audio_frame(self) -> np.ndarray:
        return np.zeros((1, self._audio_frame_size()), dtype=np.float32)

    def _is_avatar_audio_output_active(self) -> bool:
        now = time.monotonic()
        if self.pending_audio_array is not None:
            return True
        if self.client_session_delegate is not None:
            data_queue = self.client_session_delegate.output_queues.get(EngineChannelType.AUDIO)
            if data_queue is not None and data_queue.qsize() > 0:
                return True
            stream_manager = getattr(self.client_session_delegate, "stream_manager", None)
            if stream_manager is not None:
                active_output_types = {
                    ChatDataType.CLIENT_PLAYBACK,
                    ChatDataType.AVATAR_AUDIO,
                }
                for stream in stream_manager.get_active_streams():
                    if stream.identity.data_type in active_output_types:
                        return True
        if self.avatar_audio_playback_until_at > 0 and now <= self.avatar_audio_playback_until_at + 0.45:
            return True
        return now - self.last_avatar_audio_emit_at <= 0.8

    def _is_avatar_reply_active(self) -> bool:
        if self._is_avatar_audio_output_active():
            return True
        if self.client_session_delegate is None:
            return False
        stream_manager = getattr(self.client_session_delegate, "stream_manager", None)
        if stream_manager is None:
            return False
        active_reply_types = {
            ChatDataType.AVATAR_TEXT,
            ChatDataType.AVATAR_AUDIO,
            ChatDataType.CLIENT_PLAYBACK,
        }
        return any(stream.identity.data_type in active_reply_types for stream in stream_manager.get_active_streams())

    def _is_avatar_playback_interruptible(self) -> bool:
        """True only when there is real output to stop.

        AVATAR_TEXT alone means the next answer is still being generated. Treating
        that as barge-in playback cancels the fresh answer when the user's long
        utterance tail or room noise is still arriving.
        """
        return self._is_avatar_audio_output_active()

    def _drop_output_audio_immediately(self, reason: str):
        self.pending_audio_array = None
        self.pending_audio_offset = 0
        now = time.monotonic()
        self.avatar_audio_playback_until_at = now
        self.mute_until = max(self.mute_until, now + 0.65)
        if self.client_session_delegate is not None:
            self.client_session_delegate.clear_output_media()
            self.last_seen_media_clear_generation = int(
                getattr(self.client_session_delegate, "media_clear_generation", 0) or 0
            )
        logger.info(f"[{self.session_id}] RTC immediate output mute, reason={reason}")

    def _lock_frontend_barge_in_cycle(self, now: float, reason: str):
        self.frontend_barge_in_locked_until_output = True
        self.frontend_barge_in_rearm_after = max(
            self.frontend_barge_in_rearm_after,
            now + self.frontend_barge_in_lock_seconds,
        )
        logger.debug(
            f"[{self.session_id}] Frontend mic barge-in cycle locked, "
            f"reason={reason}, until={self.frontend_barge_in_rearm_after:.3f}"
        )

    def _maybe_unlock_frontend_barge_in_cycle(self, now: float, reason: str):
        if not self.frontend_barge_in_locked_until_output:
            return
        quiet_for = now - self.last_mic_voice_like_at
        if quiet_for < self.frontend_barge_in_quiet_rearm_seconds:
            return
        self.frontend_barge_in_locked_until_output = False
        self.frontend_barge_in_rearm_after = 0.0
        logger.info(
            f"[{self.session_id}] Frontend mic barge-in cycle unlocked, "
            f"reason={reason}, quiet_for={quiet_for:.2f}s"
        )

    def _maybe_interrupt_on_mic_audio(self, array: np.ndarray, gain_info: Dict[str, float]):
        if self.client_session_delegate is None or array is None or array.size == 0:
            return
        now = time.monotonic()
        raw_rms = float(gain_info.get("rms_before", 0.0) or 0.0)
        raw_peak = float(gain_info.get("peak_before", 0.0) or 0.0)
        if raw_rms <= 0.0 and raw_peak <= 0.0:
            audio_float = array.astype(np.float32, copy=False)
            raw_peak = float(np.max(np.abs(audio_float))) if audio_float.size else 0.0
            raw_rms = float(np.sqrt(np.mean(np.square(audio_float)))) if audio_float.size else 0.0

        audio_float = array.astype(np.float32, copy=False)
        boosted_peak = float(np.max(np.abs(audio_float))) if audio_float.size else 0.0
        boosted_rms = float(np.sqrt(np.mean(np.square(audio_float)))) if audio_float.size else 0.0

        # Browser echo cancellation / noise suppression can make real speech
        # very quiet before our local AGC. Recent logs show user speech around
        # raw_rms=6-8 and raw_peak=20-30, while room noise is usually below
        # raw_rms=4 and raw_peak=16. Use both the pre-AGC signal and boosted
        # signal so barge-in fires at speech onset without reacting to silence.
        raw_voice_like = raw_rms >= 5.5 or raw_peak >= 18.0
        boosted_voice_like = boosted_rms >= 220.0 or boosted_peak >= 650.0
        strong_voice = (
            raw_rms >= 9.0
            or raw_peak >= 32.0
            or boosted_rms >= 460.0
            or boosted_peak >= 1250.0
        )
        voice_like = raw_voice_like or boosted_voice_like
        self._maybe_unlock_frontend_barge_in_cycle(now, "mic_quiet_or_timeout")
        if voice_like:
            self.last_mic_voice_like_at = now

        if now < self.mic_barge_in_suppressed_until or now < self.rtc_mic_barge_in_suppressed_until:
            return
        if self.frontend_barge_in_locked_until_output:
            return
        if not self._is_avatar_playback_interruptible():
            self.mic_barge_in_strikes = 0
            self.mic_barge_in_suppressed_until = 0.0
            return
        if not voice_like:
            self.mic_barge_in_strikes = max(0, self.mic_barge_in_strikes - 1)
            return

        recent_avatar_output = (
            now - max(self.last_avatar_audio_emit_at, self.last_avatar_output_started_at) < 0.75
        )
        if recent_avatar_output and not strong_voice:
            self.mic_barge_in_strikes = 0
            return

        self.mic_barge_in_strikes += 1
        if not strong_voice and self.mic_barge_in_strikes < 2:
            return

        if now - self.last_mic_barge_in_time < 0.35:
            return

        self.last_mic_barge_in_time = now
        self.last_user_barge_in_at = now
        self.mic_barge_in_suppressed_until = now + 1.0
        self.rtc_mic_barge_in_suppressed_until = now + 1.8
        self._lock_frontend_barge_in_cycle(now, "rtc_mic_audio_barge_in")
        self.mic_barge_in_strikes = 0
        self._drop_output_audio_immediately("rtc_mic_audio_barge_in")
        self.client_session_delegate.emit_signal(
            ChatSignal(
                type=ChatSignalType.INTERRUPT,
                source_type=ChatSignalSourceType.CLIENT,
                source_name="rtc_mic_audio",
                signal_data={
                    "reason": "rtc_mic_audio_barge_in",
                    "trigger_text": "[rtc_mic_audio_barge_in]",
                    "raw_rms": round(raw_rms, 2),
                    "raw_peak": round(raw_peak, 2),
                },
            )
        )
        logger.info(
            f"[{self.session_id}] RTC mic-level barge-in fired, "
            f"raw_rms={raw_rms:.2f}, raw_peak={raw_peak:.2f}, "
            f"rms={boosted_rms:.2f}, peak={boosted_peak:.2f}"
        )

    def _sync_media_clear_generation(self) -> bool:
        if self.client_session_delegate is None:
            return False
        current_generation = int(getattr(self.client_session_delegate, "media_clear_generation", 0) or 0)
        if current_generation == self.last_seen_media_clear_generation:
            return False

        self.last_seen_media_clear_generation = current_generation
        self.pending_audio_array = None
        self.pending_audio_offset = 0
        self.pending_audio_generation = current_generation
        now = time.monotonic()
        self.avatar_audio_playback_until_at = now
        self.mute_until = max(self.mute_until, now + 0.50)
        logger.info(
            f"[{self.session_id}] RTC media clear observed, "
            f"generation={current_generation}; dropped pending audio and muted briefly"
        )
        return True

    def _next_audio_chunk(self) -> Optional[np.ndarray]:
        if self.pending_audio_array is None:
            return None

        frame_size = self._audio_frame_size()
        total_samples = int(self.pending_audio_array.shape[-1])
        if self.pending_audio_offset >= total_samples:
            self.pending_audio_array = None
            self.pending_audio_offset = 0
            return None

        start = self.pending_audio_offset
        end = min(start + frame_size, total_samples)
        chunk = self.pending_audio_array[..., start:end]
        self.pending_audio_offset = end

        if self.pending_audio_offset >= total_samples:
            self.pending_audio_array = None
            self.pending_audio_offset = 0

        if chunk.shape[-1] < frame_size:
            pad_width = [(0, 0)] * chunk.ndim
            pad_width[-1] = (0, frame_size - int(chunk.shape[-1]))
            chunk = np.pad(chunk, pad_width, mode="constant")

        return chunk

    def _apply_mic_auto_gain(self, array: np.ndarray) -> tuple[np.ndarray, Dict[str, float]]:
        """Boost very quiet microphone input without amplifying steady silence."""
        if not self.mic_auto_gain or array is None or array.size == 0:
            return array, {"gain": 1.0, "rms_before": 0.0, "peak_before": 0.0}

        audio_float = array.astype(np.float32, copy=False)
        abs_audio = np.abs(audio_float)
        peak_before = float(np.max(abs_audio)) if abs_audio.size else 0.0
        rms_before = float(np.sqrt(np.mean(np.square(audio_float)))) if audio_float.size else 0.0

        is_noise_or_silence = (
            rms_before < self.mic_noise_gate_rms
            and peak_before < self.mic_noise_gate_peak
        )
        if is_noise_or_silence or rms_before <= 0:
            return array, {
                "gain": 1.0,
                "rms_before": rms_before,
                "peak_before": peak_before,
            }

        gain = min(self.mic_gain_max, self.mic_gain_target_rms / max(rms_before, 1.0))
        if gain <= 1.01:
            return array, {
                "gain": 1.0,
                "rms_before": rms_before,
                "peak_before": peak_before,
            }

        if peak_before * gain > 30000.0:
            gain = max(1.0, 30000.0 / peak_before)

        boosted = np.clip(audio_float * gain, -32768, 32767).astype(array.dtype, copy=False)
        return boosted, {
            "gain": float(gain),
            "rms_before": rms_before,
            "peak_before": peak_before,
        }

    def _get_placeholder_video_frame(self) -> np.ndarray:
        if self.placeholder_video_frame is None:
            height, width = 360, 640
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = 24
            frame[:, :, 1] = 32
            frame[:, :, 2] = 44
            frame[40:-40, 70:-70, :] = np.array([42, 54, 72], dtype=np.uint8)
            frame[90:250, 260:420, :] = np.array([78, 96, 124], dtype=np.uint8)
            frame[115:145, 300:330, :] = np.array([210, 220, 232], dtype=np.uint8)
            frame[115:145, 350:380, :] = np.array([210, 220, 232], dtype=np.uint8)
            frame[190:205, 310:370, :] = np.array([210, 220, 232], dtype=np.uint8)
            self.placeholder_video_frame = frame
        return self.placeholder_video_frame

    def _resolve_factory(self):
        if self.weak_factory is not None and self.weak_factory() is not None:
            return self.weak_factory()
        return self

    def _release_session(self, reason: str):
        factory = self._resolve_factory()
        session_id = self.session_id
        self.quit.set()
        self.client_session_delegate = None

        if session_id in factory.streams and factory.streams.get(session_id) is self:
            factory.streams.pop(session_id, None)

        if self.owns_session and session_id and factory.client_handler_delegate is not None:
            logger.info(f"Stopping RTC chat session {session_id}, reason={reason}")
            factory.client_handler_delegate.stop_session(session_id)
            self.owns_session = False

    def _replace_existing_stream(self, factory, session_id: str):
        existing = factory.streams.pop(session_id, None)
        if existing is None or existing is self:
            return
        logger.warning(f"Session id conflict for {session_id}, replacing old RTC stream")
        try:
            existing._release_session("rtc_reconnect_replace")
        except Exception as e:
            logger.warning(f"Failed to release old RTC stream {session_id}: {e}")

    # copy is used as create_instance in fastrtc
    def copy(self, **kwargs) -> AsyncAudioVideoStreamHandler:
        try:
            if self.client_handler_delegate is None:
                raise Exception("ClientHandlerDelegate is not set.")

            new_stream = RtcStream(
                '',
                expected_layout=self.expected_layout,
                input_sample_rate=self.input_sample_rate,
                output_sample_rate=self.output_sample_rate,
                output_frame_size=self.output_frame_size,
                fps=self.fps,
                stream_start_delay=self.stream_start_delay,
                mic_auto_gain=self.mic_auto_gain,
                mic_gain_target_rms=self.mic_gain_target_rms,
                mic_gain_max=self.mic_gain_max,
                mic_noise_gate_rms=self.mic_noise_gate_rms,
                mic_noise_gate_peak=self.mic_noise_gate_peak,
            )
            new_stream.weak_factory = weakref.ref(self)
            return new_stream
        except Exception as e:
            logger.opt(exception=True).error(f"Failed to create stream: {e}")
            raise

    async def start_up(self):
        if self.client_session_delegate is not None:
            return

        factory = self._resolve_factory()

        if factory.client_handler_delegate is None:
            raise RuntimeError("ClientHandlerDelegate is not set.")

        session_id = self.session_id
        if not session_id:
            try:
                session_id = get_current_context().webrtc_id
            except Exception:
                session_id = uuid.uuid4().hex

        selected_encoder, _ = _get_h264_encoder_info()
        logger.debug(f"[{session_id}] H.264 encoder: {selected_encoder}")

        if session_id in factory.streams:
            self._replace_existing_stream(factory, session_id)
        self.session_id = session_id

        existing_delegate = factory.client_handler_delegate.find_session_delegate(session_id)
        if existing_delegate is not None:
            logger.warning(f"Removing stale session delegate before RTC start: {session_id}")
            factory.client_handler_delegate.stop_session(session_id)

        self.client_session_delegate = factory.client_handler_delegate.start_session(
            session_id=session_id,
            timestamp_base=self.input_sample_rate,
        )
        self.owns_session = True

        factory.streams[session_id] = self

    async def emit(self) -> AudioEmitType:
        try:
            # if not self.args_set.is_set():
            # await self.wait_for_args()
            while self.client_session_delegate is None and not self.quit.is_set():
                await asyncio.sleep(0.01)
            if self.client_session_delegate is None:
                return None

            if not self.first_audio_emitted:
                self.client_session_delegate.clear_data()
                self.first_audio_emitted = True

            while not self.quit.is_set():
                if self._sync_media_clear_generation():
                    return self.output_sample_rate, self._silence_audio_frame()

                if time.monotonic() < self.mute_until:
                    return self.output_sample_rate, self._silence_audio_frame()

                if self.pending_audio_array is not None:
                    current_generation = int(
                        getattr(self.client_session_delegate, "media_clear_generation", 0) or 0
                    )
                    if self.pending_audio_generation != current_generation:
                        self.pending_audio_array = None
                        self.pending_audio_offset = 0
                        self.mute_until = max(self.mute_until, time.monotonic() + 0.35)
                        logger.info(
                            f"[{self.session_id}] Dropped stale pending audio "
                            f"(pending_generation={self.pending_audio_generation}, "
                            f"current_generation={current_generation})"
                        )
                        return self.output_sample_rate, self._silence_audio_frame()

                    chunk = self._next_audio_chunk()
                    if chunk is not None:
                        sample_num = chunk.shape[-1]
                        self.emit_counter.add_property("audio_emit", sample_num / self.output_sample_rate)
                        now = time.monotonic()
                        self.last_avatar_audio_emit_at = now
                        chunk_duration = sample_num / self.output_sample_rate
                        self.avatar_audio_playback_until_at = (
                            max(self.avatar_audio_playback_until_at, now) + chunk_duration
                        )
                        return self.output_sample_rate, chunk

                chat_data = await self.client_session_delegate.get_data(
                    EngineChannelType.AUDIO,
                    timeout=0.02,
                )
                if chat_data is None or chat_data.data is None:
                    continue
                self._sync_media_clear_generation()
                audio_array = chat_data.data.get_main_data()
                if audio_array is None:
                    continue
                now = time.monotonic()
                self.last_avatar_output_started_at = now
                self.pending_audio_array = audio_array
                self.pending_audio_offset = 0
                self.pending_audio_generation = int(
                    getattr(self.client_session_delegate, "media_clear_generation", 0) or 0
                )
        except Exception as e:
            logger.opt(exception=e).error("Error in emit: ")
            raise

    async def video_emit(self) -> VideoEmitType:
        try:
            while self.client_session_delegate is None and not self.quit.is_set():
                await asyncio.sleep(0.01)
            if self.client_session_delegate is None:
                return self._get_placeholder_video_frame()
            
            self.emit_counter.add_property("video_emit")
            
            while not self.quit.is_set():
                get_data_start = time.perf_counter()
                video_frame_data: ChatData = await self.client_session_delegate.get_data(
                    EngineChannelType.VIDEO,
                    timeout=0.03,
                )
                get_data_wait_time = time.perf_counter() - get_data_start

                _slow_video_threshold_s = 0.12
                if get_data_wait_time > _slow_video_threshold_s:
                    logger.debug(
                        f"[{self.session_id}] Slow video data retrieval: "
                        f"{get_data_wait_time:.3f}s (threshold {_slow_video_threshold_s}s)"
                    )
                
                if video_frame_data is None or video_frame_data.data is None:
                    now = time.monotonic()
                    if now - self.last_placeholder_video_log_at > 10.0:
                        logger.info(
                            f"[{self.session_id}] No avatar video frame available; emitting placeholder frame"
                        )
                        self.last_placeholder_video_log_at = now
                    return self._get_placeholder_video_frame()
                
                frame_data = video_frame_data.data.get_main_data().squeeze()
                if frame_data is None:
                    return self._get_placeholder_video_frame()

                data_queue = self.client_session_delegate.output_queues.get(EngineChannelType.VIDEO)
                if data_queue is not None and data_queue.qsize() > 1:
                    dropped = 0
                    while data_queue.qsize() > 1:
                        try:
                            data_queue.get_nowait()
                            dropped += 1
                        except asyncio.QueueEmpty:
                            break
                    if dropped:
                        logger.warning(f"[{self.session_id}] Dropped {dropped} stale RTC video frames")

                return frame_data
        except Exception as e:
            logger.opt(exception=e).error("Error in video_emit")
            raise

    async def receive(self, frame: tuple[int, np.ndarray]):
        if self.client_session_delegate is None:
            return
        timestamp = self.client_session_delegate.get_timestamp()
        if timestamp[0] / timestamp[1] < self.stream_start_delay:
            return
        _, array = frame
        if array is not None:
            array, gain_info = self._apply_mic_auto_gain(array)
            self._maybe_interrupt_on_mic_audio(array, gain_info)
            sample_count = int(array.shape[-1]) if hasattr(array, "shape") and array.ndim > 0 else 0
            self.receive_audio_samples += sample_count
            if self.receive_audio_samples >= self.receive_audio_report_samples:
                self.receive_audio_samples = 0
                audio_float = array.astype(np.float32, copy=False)
                peak = float(np.max(np.abs(audio_float))) if audio_float.size else 0.0
                rms = float(np.sqrt(np.mean(np.square(audio_float)))) if audio_float.size else 0.0
                logger.info(
                    f"[RTC_AUDIO_IN][{self.session_id}] shape={getattr(array, 'shape', None)}, "
                    f"dtype={getattr(array, 'dtype', None)}, rms={rms:.6f}, peak={peak:.6f}, "
                    f"gain={gain_info.get('gain', 1.0):.2f}, "
                    f"raw_rms={gain_info.get('rms_before', rms):.6f}, "
                    f"raw_peak={gain_info.get('peak_before', peak):.6f}"
                )
        self.client_session_delegate.put_data(
            EngineChannelType.AUDIO,
            array,
            timestamp,
            self.input_sample_rate,
        )

    async def video_receive(self, frame):
        if self.client_session_delegate is None:
            return
        timestamp = self.client_session_delegate.get_timestamp()
        if timestamp[0] / timestamp[1] < self.stream_start_delay:
            return
        self.client_session_delegate.put_data(
            EngineChannelType.VIDEO,
            frame,
            timestamp,
            self.fps,
        )

    def set_channel(self, channel):
            super().set_channel(channel)
            self.chat_channel = channel
            try:
                self.chat_channel_loop = asyncio.get_running_loop()
            except RuntimeError:
                self.chat_channel_loop = None
                
            @channel.on("message")
            def _(message):
                logger.info(f"Received message Custom: {message}")
                try:
                    message = json.loads(message)
                except Exception as e:
                    logger.info(e)
                    message = {}

                if self.client_session_delegate is None:
                    return
                message_name = message.get('header', {}).get('name')
                if message_name == 'InitializeAvatarSession':
                    payload = message.get('payload', {})
                    participant_info = payload.get('participant_basic_info')
                    if participant_info and getattr(self.client_session_delegate, "shared_states", None) is not None:
                        self.client_session_delegate.shared_states.participant_basic_info = (
                            ParticipantBasicInfoData.model_validate(participant_info)
                        )
                        logger.info(f"Updated participant basic info from RTC data channel for session {self.session_id}")
                    return
                if message_name == 'RtcDiagnostics':
                    logger.debug(f"[RTC_DIAGNOSTICS][{self.session_id}] {message.get('payload', {})}")
                    return

                timestamp = self.client_session_delegate.get_timestamp()
                if timestamp[0] / timestamp[1] < self.stream_start_delay:
                    return
                logger.info(f'on_chat_datachannel: {message}')
    
                if message_name == 'Interrupt':
                    payload = message.get('payload', {}) if isinstance(message, dict) else {}
                    reason = payload.get("reason") or "client_interrupt"
                    raw_force_cancel = bool(
                        payload.get("forceCancel")
                        or payload.get("force_cancel")
                        or payload.get("force_cancel_playback")
                        or payload.get("triggerText") == "[local_voice_activity_start]"
                    )
                    frontend_output_active = bool(
                        payload.get("outputActive") or payload.get("frontendOutputActive")
                    )
                    frontend_output_age_ms = None
                    try:
                        if payload.get("outputAgeMs") is not None:
                            frontend_output_age_ms = float(payload.get("outputAgeMs"))
                    except (TypeError, ValueError):
                        frontend_output_age_ms = None
                    now = time.monotonic()
                    if reason == "frontend_mic_barge_in":
                        if self.frontend_barge_in_locked_until_output:
                            quiet_for = now - self.last_mic_voice_like_at
                            if quiet_for >= self.frontend_barge_in_quiet_rearm_seconds:
                                self.frontend_barge_in_locked_until_output = False
                                self.frontend_barge_in_rearm_after = 0.0
                                logger.info(
                                    f"[{self.session_id}] Frontend mic barge-in cycle unlocked "
                                    f"before new client interrupt, quiet_for={quiet_for:.2f}s"
                                )
                            else:
                                self.last_mic_voice_like_at = now
                                logger.info(
                                    f"[{self.session_id}] Ignored duplicate frontend mic barge-in "
                                    "during current user speech cycle"
                                )
                                return
                        self.last_mic_voice_like_at = now
                    else:
                        self._maybe_unlock_frontend_barge_in_cycle(now, "client_interrupt")
                    backend_output_active = self._is_avatar_playback_interruptible()
                    frontend_output_recent = (
                        frontend_output_age_ms is None
                        or 0.0 <= frontend_output_age_ms <= 3500.0
                    )
                    force_cancel = raw_force_cancel
                    if reason == "frontend_mic_barge_in" and raw_force_cancel and not backend_output_active:
                        force_cancel = frontend_output_recent
                        if not force_cancel:
                            logger.info(
                                f"[{self.session_id}] Ignored stale frontend forceCancel, "
                                f"outputAgeMs={frontend_output_age_ms}"
                            )
                    frontend_can_cancel = (
                        reason == "frontend_mic_barge_in"
                        and ((frontend_output_active and frontend_output_recent) or force_cancel)
                        and not self.frontend_barge_in_locked_until_output
                    )
                    output_active = backend_output_active or frontend_can_cancel or (
                        force_cancel and reason != "frontend_mic_barge_in"
                    )
                    if reason == "frontend_mic_barge_in":
                        if now < self.mic_barge_in_suppressed_until:
                            logger.debug(
                                f"[{self.session_id}] Suppressed duplicate frontend mic barge-in"
                            )
                            return
                        self.last_user_barge_in_at = now
                        self.mic_barge_in_suppressed_until = now + 1.0
                        self.rtc_mic_barge_in_suppressed_until = now + 1.8
                        if not output_active:
                            self._lock_frontend_barge_in_cycle(now, reason)
                            self._drop_output_audio_immediately(reason)
                            logger.info(
                                f"[{self.session_id}] Frontend mic barge-in cleared residual playback "
                                "without cancelling current answer generation"
                            )
                            return
                    if output_active:
                        if reason == "frontend_mic_barge_in":
                            self._lock_frontend_barge_in_cycle(now, reason)
                        self._drop_output_audio_immediately(reason)
                        self.client_session_delegate.emit_signal(
                            ChatSignal(
                                type=ChatSignalType.INTERRUPT,
                                source_type=ChatSignalSourceType.CLIENT,
                                source_name="rtc",
                                signal_data={
                                    "reason": reason,
                                    "trigger_text": payload.get("triggerText", ""),
                                    "emitted_at": time.monotonic(),
                                    "output_active": output_active,
                                    "frontend_output_active": frontend_output_active,
                                    "frontend_output_age_ms": frontend_output_age_ms,
                                    "force_cancel_playback": True,
                                },
                            )
                        )
                    else:
                        logger.info(
                            f"[{self.session_id}] Ignored interrupt without active playback, reason={reason}"
                        )
                elif message_name == 'SendHumanText':
                    # Text input is also a barge-in: stop any old answer before
                    # submitting the new user text.
                    self.client_session_delegate.emit_signal(
                        ChatSignal(
                            type=ChatSignalType.INTERRUPT,
                            source_type=ChatSignalSourceType.CLIENT,
                            source_name="rtc",
                            signal_data={"reason": "client_text_barge_in"},
                        )
                    )
                    if hasattr(self.client_session_delegate, "clear_output_media"):
                        self.client_session_delegate.clear_output_media()
                    self.client_session_delegate.emit_signal(
                        ChatSignal(
                            # begin a new round of responding
                            type=ChatSignalType.STREAM_BEGIN,
                            stream_type=ChatDataType.AVATAR_AUDIO,
                            source_type=ChatSignalSourceType.CLIENT,
                            source_name="rtc",
                        )
                    )
                    self.client_session_delegate.put_data(
                        EngineChannelType.TEXT,
                        message['payload']['text'],
                        loopback=True
                    )
                    # Keep immediate user-text echo for pure RTC mode.
                    # WsLam delegate has its own text echo path, so skip here to avoid duplicates.
                    if not hasattr(self.client_session_delegate, "ws_text_queue"):
                        try:
                            payload = message.get("payload", {})
                            response = EchoHumanText(
                                header=MessageHeader(
                                    name=MessageType.ECHO_HUMAN_TEXT,
                                    request_id=str(uuid.uuid4()),
                                ),
                                payload=EchoTextPayload(
                                    stream_key=payload.get("stream_key"),
                                    mode="full_text",
                                    text=payload.get("text", ""),
                                    end_of_speech=payload.get("end_of_speech", True),
                                    metadata=None,
                                ),
                            )
                            self.chat_channel.send(json.dumps(serialize_message(response)))
                        except Exception as e:
                            logger.opt(exception=e).warning("Failed to send local human text echo")
                # else:

                # channel.send(json.dumps({"type": "chat", "unique_id": unique_id, "message": message}))
          
    async def on_chat_datachannel(self, message: Dict, channel):
        # {"type":"chat",id:"标识属于同一段话", "message":"Hello, world!"}
        # unique_id = uuid.uuid4().hex
        pass
    def shutdown(self):
        self._release_session("rtc_shutdown")


