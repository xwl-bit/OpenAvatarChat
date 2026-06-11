import asyncio
import json
import os
from typing import Dict, Optional, cast, Union, Tuple
from uuid import uuid4

from loguru import logger

from chat_engine.contexts.session_clock import SessionClock
import gradio
import numpy as np
from fastapi import FastAPI

# ============================================================================
# H.264 Hardware Encoder Configuration (must execute before importing fastrtc)
# ============================================================================
from aiortc.codecs import CODECS, h264
from aiortc import codecs as aiortc_codecs
import av
import fractions

_selected_h264_encoder = 'aiortc-default'
_actual_h264_encoder = None
_AVError = getattr(av, "AVError", av.error.FFmpegError)
_AVCodecError = getattr(av.error, "FFmpegError", Exception)


def _patch_aiortc_sender_drop_invalid_frames():
    """Drop empty/invalid outgoing media frames instead of tearing down RTC."""
    try:
        from av import AudioFrame
        from av.frame import Frame
        from aiortc import rtp
        from aiortc.codecs import get_encoder
        from aiortc.rtcrtpsender import RTCRtpSender, RTCEncodedFrame
    except Exception as e:
        logger.warning(f"Failed to install safe aiortc RTP sender patch: {e}")
        return

    if getattr(RTCRtpSender, "_openavatar_safe_next_encoded_frame", False):
        return

    async def safe_next_encoded_frame(self, codec):
        data = await self._RTCRtpSender__track.recv()

        if data is None:
            logger.debug("RTCRtpSender dropped empty outgoing media frame")
            return None

        if not self._enabled:
            return None

        audio_level = None

        if self._RTCRtpSender__encoder is None:
            self._RTCRtpSender__encoder = get_encoder(codec)

        encoder = self._RTCRtpSender__encoder
        if isinstance(data, Frame):
            if isinstance(data, AudioFrame):
                audio_level = rtp.compute_audio_level_dbov(data)

            force_keyframe = self._RTCRtpSender__force_keyframe
            self._RTCRtpSender__force_keyframe = False
            payloads, timestamp = await self._RTCRtpSender__loop.run_in_executor(
                None, encoder.encode, data, force_keyframe
            )
        elif isinstance(data, av.Packet):
            payloads, timestamp = encoder.pack(data)
        else:
            logger.warning(
                f"RTCRtpSender dropped unsupported outgoing media payload: {type(data).__name__}"
            )
            return None

        if not payloads:
            return None

        return RTCEncodedFrame(payloads, timestamp, audio_level)

    RTCRtpSender._next_encoded_frame = safe_next_encoded_frame
    RTCRtpSender._openavatar_safe_next_encoded_frame = True
    logger.info("Installed safe aiortc RTP sender patch for empty media frames")


def _prioritize_h264():
    """Prioritize H.264 codec over VP8 in aiortc codec list"""
    video_codecs = CODECS["video"]
    h264_codecs = [c for c in video_codecs if "H264" in c.mimeType]
    other_codecs = [c for c in video_codecs if "H264" not in c.mimeType]
    CODECS["video"] = h264_codecs + other_codecs
    logger.info(f"Video codec priority: {[c.mimeType for c in CODECS['video'][:3]]}")


def _configure_h264_hardware_encoding():
    """Configure H.264 to use hardware encoder (must execute before importing fastrtc)"""
    global _selected_h264_encoder, _actual_h264_encoder

    _selected_h264_encoder = 'libx264'

    h264.DEFAULT_BITRATE = 1500000  # 1.5 Mbps default
    h264.MIN_BITRATE = 500000       # 0.5 Mbps minimum
    h264.MAX_BITRATE = 2500000      # 2.5 Mbps maximum

    hardware_encoders = ['h264_nvenc', 'h264_qsv', 'h264_videotoolbox']
    encoder_options = {
        'h264_nvenc': {"preset": "p4", "tune": "ll", "profile": "main", "rc": "cbr", "zerolatency": "1"},
        'h264_qsv': {"preset": "veryfast", "profile": "main"},
        'h264_videotoolbox': {"realtime": "1", "profile": "baseline"},
    }
    for encoder in hardware_encoders:
        try:
            test_codec = av.CodecContext.create(encoder, "w")
            test_codec.width = 640
            test_codec.height = 480
            test_codec.pix_fmt = "yuv420p"
            test_codec.framerate = fractions.Fraction(30, 1)
            test_codec.time_base = fractions.Fraction(1, 30)
            if encoder in encoder_options:
                test_codec.options = encoder_options[encoder]
            test_codec.open()
            test_codec.close()
            _selected_h264_encoder = encoder
            logger.info(f"Detected H.264 hardware encoder: {encoder}")
            break
        except Exception as e:
            logger.debug(f"Hardware encoder {encoder} not available: {e}")

    if _selected_h264_encoder == 'libx264':
        logger.warning("No hardware encoder available, will use libx264 (CPU encoding)")

    def patched_encode_frame(self, frame, force_keyframe):
        global _selected_h264_encoder, _actual_h264_encoder
        if self.codec and (
            frame.width != self.codec.width or frame.height != self.codec.height
            or abs(self.target_bitrate - self.codec.bit_rate) / self.codec.bit_rate > 0.1
        ):
            self.buffer_data = b""
            self.buffer_pts = None
            self.codec = None

        if force_keyframe:
            frame.pict_type = av.video.frame.PictureType.I
        else:
            frame.pict_type = av.video.frame.PictureType.NONE

        encoder_to_use = getattr(self, "_preferred_encoder", _selected_h264_encoder)
        fallback_attempted = False
        data_to_send = b""

        while True:
            if self.codec is None:
                codec_created = False

                try:
                    self.codec = av.CodecContext.create(encoder_to_use, "w")
                    self.codec.width = frame.width
                    self.codec.height = frame.height
                    self.codec.bit_rate = self.target_bitrate
                    self.codec.pix_fmt = "yuv420p"
                    self.codec.framerate = fractions.Fraction(h264.MAX_FRAME_RATE, 1)
                    self.codec.time_base = fractions.Fraction(1, h264.MAX_FRAME_RATE)

                    if encoder_to_use == 'libx264':
                        self.codec.options = {"level": "31", "tune": "zerolatency", "profile": "baseline", "preset": "ultrafast"}
                    elif encoder_to_use == 'h264_nvenc':
                        self.codec.options = {"preset": "p4", "tune": "ll", "profile": "main", "rc": "cbr", "zerolatency": "1"}
                    elif encoder_to_use == 'h264_qsv':
                        self.codec.options = {"preset": "veryfast", "profile": "main"}
                    elif encoder_to_use == 'h264_videotoolbox':
                        self.codec.options = {"realtime": "1", "profile": "baseline"}

                    codec_created = True
                    logger.info(f"H.264 encoder created: {encoder_to_use}")

                except Exception as e:
                    logger.warning(f"Failed to create {encoder_to_use} encoder: {e}")

                    if encoder_to_use != 'libx264':
                        logger.info("Falling back to libx264 software encoder")
                        try:
                            self.codec = av.CodecContext.create("libx264", "w")
                            self.codec.width = frame.width
                            self.codec.height = frame.height
                            self.codec.bit_rate = self.target_bitrate
                            self.codec.pix_fmt = "yuv420p"
                            self.codec.framerate = fractions.Fraction(h264.MAX_FRAME_RATE, 1)
                            self.codec.time_base = fractions.Fraction(1, h264.MAX_FRAME_RATE)
                            self.codec.options = {"level": "31", "tune": "zerolatency", "profile": "baseline"}

                            encoder_to_use = "libx264"
                            codec_created = True
                            logger.info("H.264 encoder created: libx264 (fallback)")

                        except Exception as fallback_error:
                            logger.error(f"Failed to create fallback encoder: {fallback_error}")
                            raise
                    else:
                        logger.error(f"Failed to create libx264 encoder: {e}")
                        raise

                if codec_created:
                    actual_encoder = self.codec.name
                    _actual_h264_encoder = actual_encoder
                    self._preferred_encoder = encoder_to_use

            try:
                data_to_send = b""
                for package in self.codec.encode(frame):
                    data_to_send += bytes(package)
                break
            except (_AVError, _AVCodecError) as encode_error:
                if fallback_attempted or encoder_to_use == 'libx264':
                    logger.error(f"H.264 encode failed using {encoder_to_use}: {encode_error}")
                    raise

                fallback_attempted = True
                logger.warning(
                    f"H.264 encode failed using {encoder_to_use}, switching to libx264: {encode_error}"
                )
                if self.codec is not None:
                    try:
                        self.codec.close()
                    except Exception as close_error:
                        logger.debug(f"Error closing codec during fallback: {close_error}")
                self.codec = None
                self.buffer_data = b""
                self.buffer_pts = None
                encoder_to_use = 'libx264'
                self._preferred_encoder = encoder_to_use
                _selected_h264_encoder = 'libx264'
                force_keyframe = True
                frame.pict_type = av.video.frame.PictureType.I
                continue

        if data_to_send:
            yield from self._split_bitstream(data_to_send)

    original_get_encoder = aiortc_codecs.get_encoder

    def patched_get_encoder(codec):
        encoder = original_get_encoder(codec)
        logger.debug(f"get_encoder({codec.mimeType}) -> {type(encoder).__name__}")
        return encoder

    from aiortc import RTCPeerConnection
    original_set_remote = RTCPeerConnection.setRemoteDescription

    async def patched_set_remote_description(self, sessionDescription):
        """Re-order transceiver codecs after SDP negotiation to prioritize H.264"""
        logger.debug(f"setRemoteDescription called with {sessionDescription.type}")

        await original_set_remote(self, sessionDescription)

        from aiortc.codecs import get_capabilities
        from aiortc.rtcpeerconnection import filter_preferred_codecs

        for transceiver in self._RTCPeerConnection__transceivers:
            if transceiver.kind == "video":
                logger.debug(f"Transceiver codecs before: {[c.mimeType for c in transceiver._codecs[:3]]}")

                capabilities = get_capabilities("video")
                current_codecs = transceiver._codecs

                refiltered = filter_preferred_codecs(current_codecs, capabilities.codecs)
                transceiver._codecs = refiltered

                logger.info(f"Video codecs negotiated: {[c.mimeType for c in transceiver._codecs[:2]]}")

    h264.H264Encoder._encode_frame = patched_encode_frame
    aiortc_codecs.get_encoder = patched_get_encoder
    RTCPeerConnection.setRemoteDescription = patched_set_remote_description
    logger.info("H.264 encoder configuration completed")


_patch_aiortc_sender_drop_invalid_frames()
if os.getenv("OPENAVATAR_FORCE_H264", "").lower() in ("1", "true", "yes", "on"):
    _prioritize_h264()
    _configure_h264_hardware_encoding()
else:
    logger.info("Using aiortc default video codec negotiation; set OPENAVATAR_FORCE_H264=1 to force H.264")

# Import fastrtc after H.264 configuration
# noinspection PyPackageRequirements
from fastrtc import Stream  # noqa: E402
from fastrtc.webrtc_connection_mixin import WebRTCConnectionMixin  # noqa: E402

from pydantic import BaseModel, Field  # noqa: E402

from chat_engine.common.client_handler_base import ClientHandlerBase, ClientSessionDelegate
from chat_engine.data_models.engine_channel_type import EngineChannelType
from chat_engine.common.handler_base import HandlerDataInfo, HandlerDetail, HandlerBaseInfo
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.contexts.session_context import SessionContext
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.chat_stream_config import ChatStreamConfig
from chat_engine.data_models.chat_engine_config_data import HandlerBaseConfigModel, ChatEngineConfigModel
from chat_engine.data_models.session_info_data import ParticipantBasicInfoData
from chat_engine.data_models.chat_signal import ChatSignal
from chat_engine.data_models.runtime_data.data_bundle import DataBundleDefinition, DataBundleEntry, VariableSize, \
    DataBundle
from handlers.client.ws_client.ws_message_protocol import (
    ChatSignalMessage,
    ChatSignalPayload,
    EchoAvatarText,
    EchoHumanText,
    EchoTextPayload,
    MessageHeader,
    MessageType,
    serialize_message,
)
from service.frontend_service import register_frontend
from service.rtc_service.rtc_provider import RTCProvider
from service.rtc_service.rtc_stream import RtcStream
from chat_engine.data_models.chat_signal_type import ChatSignalType


def _patch_fastrtc_replace_stale_offer_connections():
    """Let a new WebRTC offer replace stale local peer connections.

    fastrtc enforces concurrency by counting live PeerConnection objects. If
    the browser refreshes or retries while the old PC has not reached "closed",
    a single-user local demo can get stuck at concurrency_limit_reached. We keep
    LiteAvatar single-session, but free the stale slot before fastrtc checks it.
    """
    if getattr(WebRTCConnectionMixin, "_openavatar_replace_stale_offers", False):
        return

    original_handle_offer = WebRTCConnectionMixin.handle_offer

    def known_webrtc_ids(stream) -> set:
        ids = set()
        for attr in (
            "pcs",
            "connections",
            "handlers",
            "data_channels",
            "additional_outputs",
            "connection_timeouts",
        ):
            state = getattr(stream, attr, None)
            if state is not None:
                ids.update(list(state.keys()))
        return ids

    async def cleanup_webrtc_ids(stream, ids, new_webrtc_id: str, reason: str):
        for existing_id in list(dict.fromkeys(ids)):
            pc = getattr(stream, "pcs", {}).get(existing_id)
            logger.warning(
                f"fastrtc: cleaning WebRTC connection {existing_id} "
                f"before offer {new_webrtc_id}, reason={reason}"
            )
            try:
                if pc is not None and getattr(pc, "connectionState", None) != "closed":
                    await pc.close()
            except Exception as e:
                logger.debug(f"fastrtc: failed closing PC {existing_id}: {e}")
            try:
                connections = stream.clean_up(existing_id)
                for conn in connections:
                    try:
                        conn.stop()
                    except Exception:
                        pass
            except Exception as e:
                logger.debug(f"fastrtc: failed cleaning state for {existing_id}: {e}")

    def response_error(response) -> Optional[str]:
        try:
            body = getattr(response, "body", None)
            if body is None:
                return None
            if isinstance(body, bytes):
                body = body.decode("utf-8", errors="ignore")
            payload = json.loads(body)
            return payload.get("meta", {}).get("error")
        except Exception:
            return None

    async def patched_handle_offer(self, body, set_outputs):
        is_offer = body.get("type") == "offer"
        webrtc_id = body.get("webrtc_id")
        try:
            if is_offer and webrtc_id:
                limit = getattr(self, "concurrency_limit", None)
                state_ids = known_webrtc_ids(self)
                stale_ids = []
                if webrtc_id in state_ids:
                    stale_ids.append(webrtc_id)
                if limit is not None and int(limit) > 0:
                    active_ids = {
                        existing_id
                        for existing_id in state_ids
                        if existing_id != webrtc_id
                    }
                    if len(active_ids) >= int(limit):
                        stale_ids.extend(active_ids)
                if stale_ids:
                    await cleanup_webrtc_ids(
                        self,
                        stale_ids,
                        webrtc_id,
                        "new_offer_replace_stale",
                    )
        except Exception as e:
            logger.warning(f"fastrtc stale-connection cleanup skipped: {e}")

        response = await original_handle_offer(self, body, set_outputs)
        error = response_error(response)
        if is_offer and webrtc_id and error in {
            "connection_already_exists",
            "concurrency_limit_reached",
        }:
            logger.warning(
                f"fastrtc: offer {webrtc_id} failed with {error}; "
                "cleaning stale state and retrying once"
            )
            try:
                await cleanup_webrtc_ids(
                    self,
                    known_webrtc_ids(self),
                    webrtc_id,
                    f"retry_after_{error}",
                )
                response = await original_handle_offer(self, body, set_outputs)
            except Exception as e:
                logger.warning(f"fastrtc retry after stale cleanup failed: {e}")

        return response

    WebRTCConnectionMixin.handle_offer = patched_handle_offer
    WebRTCConnectionMixin._openavatar_replace_stale_offers = True
    logger.info("Installed fastrtc stale WebRTC offer replacement patch")


_patch_fastrtc_replace_stale_offer_connections()


class RtcClientSessionDelegate(ClientSessionDelegate):
    def __init__(self):
        self.clock: Optional[SessionClock] = None
        self.data_submitter = None
        self.signal_emitter = None
        self.shared_states = None
        self.stream_manager = None
        self.output_queues = {
            EngineChannelType.AUDIO: asyncio.Queue(),
            EngineChannelType.VIDEO: asyncio.Queue(),
            EngineChannelType.TEXT: asyncio.Queue(),
        }
        self.media_clear_generation = 0
        self.input_data_definitions: Dict[EngineChannelType, DataBundleDefinition] = {}
        self.modality_mapping = {
            EngineChannelType.AUDIO: ChatDataType.MIC_AUDIO,
            EngineChannelType.VIDEO: ChatDataType.CAMERA_VIDEO,
            EngineChannelType.TEXT: ChatDataType.HUMAN_TEXT,
        }

    async def get_data(self, modality: EngineChannelType, timeout: Optional[float] = 0.1) -> Optional[ChatData]:
        data_queue = self.output_queues.get(modality)
        if data_queue is None:
            return None
        if timeout is not None and timeout > 0:
            try:
                data = await asyncio.wait_for(data_queue.get(), timeout)
            except asyncio.TimeoutError:
                return None
        else:
            data = await data_queue.get()
        return data

    def put_data(self, modality: EngineChannelType, data: Union[np.ndarray, str],
                 timestamp: Optional[Tuple[int, int]] = None, samplerate: Optional[int] = None, loopback: bool = False):
        if timestamp is None:
            timestamp = self.get_timestamp()
        if self.data_submitter is None:
            return
        definition = self.input_data_definitions.get(modality)
        chat_data_type = self.modality_mapping.get(modality)
        if chat_data_type is None or definition is None:
            return
        data_bundle = DataBundle(definition)
        is_last_data = False
        if modality == EngineChannelType.AUDIO:
            data_bundle.set_main_data(data.squeeze()[np.newaxis, ...])
        elif modality == EngineChannelType.VIDEO:
            data_bundle.set_main_data(data[np.newaxis, ...])
        elif modality == EngineChannelType.TEXT:
            data_bundle.set_main_data(data)
            is_last_data = True  # 文本消息立即完成
        else:
            return
        chat_data = ChatData(
            source="client",
            type=chat_data_type,
            data=data_bundle,
            timestamp=timestamp,
        )
        self.data_submitter.submit(chat_data, finish_stream=is_last_data)
        if loopback:
            self.output_queues[modality].put_nowait(chat_data)

    def get_timestamp(self):
        return self.clock.get_timestamp()

    def emit_signal(self, signal: ChatSignal):
        if self.signal_emitter is not None:
            self.signal_emitter.emit(signal)
        else:
            logger.warning("signal_emitter is None, cannot emit signal")

    def clear_data(self):
        for data_queue in self.output_queues.values():
            while not data_queue.empty():
                data_queue.get_nowait()

    def clear_output_media(self):
        self.media_clear_generation += 1
        for modality in (EngineChannelType.AUDIO, EngineChannelType.VIDEO):
            data_queue = self.output_queues.get(modality)
            if data_queue is None:
                continue
            cleared = 0
            while not data_queue.empty():
                data_queue.get_nowait()
                cleared += 1
            if cleared:
                logger.info(f"RtcClientSessionDelegate: cleared {cleared} queued {modality.value} frames")
        logger.info(
            f"RtcClientSessionDelegate: media clear generation={self.media_clear_generation}"
        )


class ClientRtcConfigModel(HandlerBaseConfigModel, BaseModel):
    connection_ttl: int = Field(default=900)
    turn_config: Optional[Dict] = Field(default=None)
    participant_basic_info: ParticipantBasicInfoData = Field(default_factory=ParticipantBasicInfoData)
    output_video_fps: int = Field(
        default=30, description="Output video frame rate for RTC stream. Must match the avatar handler's fps (e.g. 20 for MuseTalk, 30 for LiteAvatar) to ensure correct lip-sync PTS.")
    enable_rtc_stats: bool = Field(default=True, description="Enable browser-side WebRTC stats diagnostics.")
    rtc_stats_interval_seconds: float = Field(default=5.0, description="Interval for browser-side RTC stats logging.")
    opus_fec: bool = Field(default=True, description="Enable Opus in-band FEC in the SDP offer when available.")
    opus_dtx: bool = Field(default=True, description="Enable Opus DTX to reduce noise/background bandwidth during silence.")
    opus_maxaveragebitrate: int = Field(default=24000, description="Target Opus max average bitrate for uplink audio.")
    opus_ptime: int = Field(default=20, description="Preferred Opus packet time in milliseconds.")
    mic_auto_gain: bool = Field(default=True, description="Boost quiet browser microphone PCM before VAD.")
    mic_gain_target_rms: float = Field(default=1800.0, description="Target RMS for quiet microphone auto gain.")
    mic_gain_max: float = Field(default=48.0, description="Maximum quiet microphone auto gain multiplier.")
    mic_noise_gate_rms: float = Field(default=6.0, description="Do not boost audio below this raw RMS.")
    mic_noise_gate_peak: float = Field(default=18.0, description="Do not boost audio below this raw peak.")


class ClientRtcContext(HandlerContext):
    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.config: Optional[ClientRtcConfigModel] = None
        self.client_session_delegate: Optional[RtcClientSessionDelegate] = None


class ClientHandlerRtc(ClientHandlerBase):
    def __init__(self):
        super().__init__()
        self.engine_config = None
        self.handler_config = None
        self.rtc_streamer_factory: Optional[RtcStream] = None

        self.output_bundle_definitions: Dict[EngineChannelType, DataBundleDefinition] = {}

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(
            config_model=ClientRtcConfigModel,
            client_session_delegate_class=RtcClientSessionDelegate,
        )

    def prepare_rtc_definitions(self):
        output_video_fps = self.handler_config.output_video_fps if self.handler_config else 30
        self.rtc_streamer_factory = RtcStream(
            session_id=None,
            expected_layout="mono",
            input_sample_rate=16000,
            output_sample_rate=24000,
            output_frame_size=480,
            fps=output_video_fps,
            stream_start_delay=0.5,
            mic_auto_gain=self.handler_config.mic_auto_gain,
            mic_gain_target_rms=self.handler_config.mic_gain_target_rms,
            mic_gain_max=self.handler_config.mic_gain_max,
            mic_noise_gate_rms=self.handler_config.mic_noise_gate_rms,
            mic_noise_gate_peak=self.handler_config.mic_noise_gate_peak,
        )
        self.rtc_streamer_factory.client_handler_delegate = self.handler_delegate

        audio_output_definition = DataBundleDefinition()
        audio_output_definition.add_entry(DataBundleEntry.create_audio_entry(
            "mic_audio",
            1,
            16000,
        ))
        audio_output_definition.lockdown()
        self.output_bundle_definitions[EngineChannelType.AUDIO] = audio_output_definition

        video_output_definition = DataBundleDefinition()
        video_output_definition.add_entry(DataBundleEntry.create_framed_entry(
            "camera_video",
            [VariableSize(), VariableSize(), VariableSize(), 3],
            0,
            30
        ))
        video_output_definition.lockdown()
        self.output_bundle_definitions[EngineChannelType.VIDEO] = video_output_definition

        text_output_definition = DataBundleDefinition()
        text_output_definition.add_entry(DataBundleEntry.create_text_entry(
            "human_text",
        ))
        text_output_definition.lockdown()
        self.output_bundle_definitions[EngineChannelType.TEXT] = text_output_definition

    def load(self, engine_config: ChatEngineConfigModel, handler_config: Optional[HandlerBaseConfigModel] = None):
        self.engine_config = engine_config
        self.handler_config = cast(ClientRtcConfigModel, handler_config)
        self.prepare_rtc_definitions()

    def setup_rtc_ui(self, ui, parent_block, fastapi: FastAPI, avatar_config):
        turn_entity = RTCProvider().prepare_rtc_configuration(self.handler_config.turn_config)
        if turn_entity is None:
            turn_entity = RTCProvider().prepare_rtc_configuration(self.engine_config.turn_config)

        webrtc = Stream(
            modality="audio-video",
            mode="send-receive",
            time_limit=self.handler_config.connection_ttl,
            rtc_configuration=turn_entity.rtc_configuration if turn_entity is not None else None,
            handler=self.rtc_streamer_factory,
            concurrency_limit=self.handler_config.concurrent_limit,
        )
        webrtc.mount(fastapi)

        def init_config_provider():
            return {
                "avatar_config": avatar_config,
                "participant_basic_info": self.handler_config.participant_basic_info.model_dump(exclude_none=True),
                "rtc_configuration": turn_entity.rtc_configuration if turn_entity is not None else None,
                "rtc_audio_options": {
                    "enable_rtc_stats": self.handler_config.enable_rtc_stats,
                    "rtc_stats_interval_seconds": self.handler_config.rtc_stats_interval_seconds,
                    "opus_fec": self.handler_config.opus_fec,
                    "opus_dtx": self.handler_config.opus_dtx,
                    "opus_maxaveragebitrate": self.handler_config.opus_maxaveragebitrate,
                    "opus_ptime": self.handler_config.opus_ptime,
                },
                "track_constraints": {
                    "audio": {
                        "sampleRate": 16000,
                        "channelCount": 1,
                        "autoGainControl": True,
                        "noiseSuppression": True,
                        "echoCancellation": True,
                        "latency": {"ideal": 0.02},
                    }
                }
            }

        register_frontend(
            app=fastapi,
            ui=ui,
            parent_block=parent_block,
            init_config=init_config_provider,
        )

    def on_setup_app(self, app: FastAPI, ui: gradio.blocks.Block, parent_block: Optional[gradio.blocks.Block] = None):
        avatar_config = {}
        self.setup_rtc_ui(ui, parent_block, app, avatar_config)

    def create_context(self, session_context: SessionContext,
                       handler_config: Optional[HandlerBaseConfigModel] = None) -> HandlerContext:
        if not isinstance(handler_config, ClientRtcConfigModel):
            handler_config = ClientRtcConfigModel()
        session_context.set_participant_basic_info(handler_config.participant_basic_info)
        context = ClientRtcContext(session_context.session_info.session_id)
        context.config = handler_config
        return context

    def start_context(self, session_context: SessionContext, handler_context: HandlerContext):
        pass

    def on_setup_session_delegate(self, session_context: SessionContext, handler_context: HandlerContext,
                                  session_delegate: ClientSessionDelegate):
        handler_context = cast(ClientRtcContext, handler_context)
        session_delegate = cast(RtcClientSessionDelegate, session_delegate)

        session_delegate.clock = session_context.get_clock()
        session_delegate.data_submitter = handler_context.data_submitter
        session_delegate.signal_emitter = handler_context.signal_emitter
        session_delegate.input_data_definitions = self.output_bundle_definitions
        session_delegate.shared_states = session_context.shared_states
        session_delegate.stream_manager = handler_context.stream_manager

        handler_context.client_session_delegate = session_delegate

    def create_handler_detail(self, _session_context, _handler_context):
        inputs = {
            ChatDataType.AVATAR_AUDIO: HandlerDataInfo(
                type=ChatDataType.AVATAR_AUDIO
            ),
            ChatDataType.AVATAR_VIDEO: HandlerDataInfo(
                type=ChatDataType.AVATAR_VIDEO
            ),
            ChatDataType.AVATAR_TEXT: HandlerDataInfo(
                type=ChatDataType.AVATAR_TEXT
            ),
            ChatDataType.HUMAN_TEXT: HandlerDataInfo(
                type=ChatDataType.HUMAN_TEXT
            ),
        }
        _no_link = ChatStreamConfig(cancelable=False, auto_link_input=False)
        outputs = {
            ChatDataType.MIC_AUDIO: HandlerDataInfo(
                type=ChatDataType.MIC_AUDIO,
                definition=self.output_bundle_definitions[EngineChannelType.AUDIO],
                output_stream_config=_no_link,
            ),
            ChatDataType.CAMERA_VIDEO: HandlerDataInfo(
                type=ChatDataType.CAMERA_VIDEO,
                definition=self.output_bundle_definitions[EngineChannelType.VIDEO],
                output_stream_config=_no_link,
            ),
            ChatDataType.HUMAN_TEXT: HandlerDataInfo(
                type=ChatDataType.HUMAN_TEXT,
                definition=self.output_bundle_definitions[EngineChannelType.TEXT],
                output_stream_config=_no_link,
            ),
        }
        return HandlerDetail(
            inputs=inputs,
            outputs=outputs
        )

    def get_handler_detail(self, session_context: SessionContext, context: HandlerContext) -> HandlerDetail:
        return self.create_handler_detail(session_context, context)

    def _get_chat_channel(self, session_id: str):
        if self.rtc_streamer_factory is None:
            return None
        stream = self.rtc_streamer_factory.streams.get(session_id)
        if stream is None:
            return None
        return stream

    def _send_message_to_chat_channel(self, session_id: str, message) -> bool:
        stream = self._get_chat_channel(session_id)
        if stream is None or stream.chat_channel is None:
            return False
        payload = json.dumps(serialize_message(message))
        loop = getattr(stream, "chat_channel_loop", None)
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(stream.chat_channel.send, payload)
            return True
        try:
            stream.chat_channel.send(payload)
            return True
        except RuntimeError as e:
            logger.warning(f"Failed to send chat channel message for session {session_id}: {e}")
            return False

    def _send_text_to_chat_channel(self, context: ClientRtcContext, inputs: ChatData) -> bool:
        stream_key_str = inputs.stream_id.stream_key_str if inputs.stream_id else None
        text_end = inputs.is_last_data
        text = inputs.data.get_main_data() if inputs.data is not None else ""
        stream_metadata = None
        if inputs.data is not None and getattr(inputs.data, "metadata", None):
            stream_metadata = dict(inputs.data.metadata)
        if inputs.type == ChatDataType.HUMAN_TEXT:
            response = EchoHumanText(
                header=MessageHeader(name=MessageType.ECHO_HUMAN_TEXT, request_id=str(uuid4())),
                payload=EchoTextPayload(
                    stream_key=stream_key_str,
                    mode="full_text",
                    text=text,
                    end_of_speech=text_end,
                    metadata=stream_metadata,
                ),
            )
        elif inputs.type == ChatDataType.AVATAR_TEXT:
            response = EchoAvatarText(
                header=MessageHeader(name=MessageType.ECHO_AVATAR_TEXT, request_id=str(uuid4())),
                payload=EchoTextPayload(
                    stream_key=stream_key_str,
                    mode="increment",
                    text=text,
                    end_of_speech=text_end,
                    metadata=stream_metadata,
                ),
            )
        return self._send_message_to_chat_channel(context.session_id, response)

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        context = cast(ClientRtcContext, context)
        if context.client_session_delegate is None:
            return
        if inputs.type.channel_type == EngineChannelType.TEXT:
            if not self._send_text_to_chat_channel(context, inputs):
                logger.debug(f"Chat channel not ready for session {context.session_id}, skip text forwarding")
            return
        data_queue = context.client_session_delegate.output_queues.get(inputs.type.channel_type)
        if data_queue is not None:
            data_queue.put_nowait(inputs)

    def destroy_context(self, context: HandlerContext):
        pass

    def on_signal(self, context: HandlerContext, signal: ChatSignal):
        context = cast(ClientRtcContext, context)
        logger.info(
            f"Received signal: {signal.type} for stream: {signal.related_stream.data_type if signal.related_stream else None}")

        if signal.type == ChatSignalType.INTERRUPT and context.client_session_delegate is not None:
            context.client_session_delegate.clear_output_media()

        if (signal.type == ChatSignalType.STREAM_CANCEL
                and signal.related_stream is not None
                and signal.related_stream.data_type in (
                    ChatDataType.CLIENT_PLAYBACK,
                    ChatDataType.AVATAR_AUDIO,
                    ChatDataType.AVATAR_TEXT,
                )
                and context.client_session_delegate is not None):
            context.client_session_delegate.clear_output_media()

        if (
            signal.related_stream is not None
            and signal.related_stream.data_type in (
                ChatDataType.CLIENT_PLAYBACK,
                ChatDataType.AVATAR_AUDIO,
            )
        ):

            signal_payload = ChatSignalPayload(
                type=signal.type,
                source_type=signal.source_type,
                signal_data=signal.signal_data,
            )
            if signal.related_stream is not None:
                signal_payload.stream_type = signal.related_stream.data_type.value
                signal_payload.stream_producer = signal.related_stream.producer_name
                signal_payload.stream_key = signal.related_stream.stream_key_str

            if signal.type == ChatSignalType.STREAM_CANCEL:
                current_stream = context.stream_manager.find_stream(signal.related_stream)
                if current_stream is not None:
                    signal_payload.parent_stream_keys = [
                        stream.stream_key_str for stream in current_stream.ancestor_streams]
                else:
                    signal_payload.parent_stream_keys = []

            message = ChatSignalMessage(
                header=MessageHeader(name=MessageType.CHAT_SIGNAL, request_id=str(uuid4())),
                payload=signal_payload,
            )
            self._send_message_to_chat_channel(context.session_id, message)
