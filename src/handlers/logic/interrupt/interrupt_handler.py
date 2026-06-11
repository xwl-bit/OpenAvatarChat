"""
Interrupt Handler

A dedicated handler for processing INTERRUPT signals and performing stream cancellation.
Decouples the "when to interrupt" decision (made by SemanticTurnDetector, client, etc.)
from the "how to cancel streams" execution (performed here).

Responsibilities:
- Listen for INTERRUPT signals from any source (CLIENT, HANDLER, etc.)
- Cancel the appropriate stream chains via StreamManager
- Record interrupt events in session history
"""
from typing import Optional, Dict

from loguru import logger

from chat_engine.common.handler_base import HandlerBase, HandlerDataInfo, HandlerDetail, HandlerBaseInfo
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.chat_signal import ChatSignal, SignalFilterRule
from chat_engine.data_models.chat_signal_type import ChatSignalType, ChatSignalSourceType
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.contexts.session_context import SessionContext
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel


class InterruptHandlerConfig(HandlerBaseConfigModel):
    """Configuration for Interrupt Handler"""
    pass


class InterruptHandler(HandlerBase):
    """
    Interrupt Handler - centralized stream cancellation on INTERRUPT signals.

    Listens for INTERRUPT signals from any source and cancels the relevant
    stream chains. This decouples interrupt decision-making (in other handlers)
    from stream lifecycle management.

    Signal semantics:
    - related_stream set → targeted cancel via cancel_stream_chain
    - related_stream absent → broad cancel via cancel_streams_by_type(CLIENT_PLAYBACK)
    """

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(
            name="InterruptHandler",
            config_model=InterruptHandlerConfig
        )

    def load(self, engine_config: ChatEngineConfigModel, handler_config: Optional[HandlerBaseConfigModel] = None):
        pass

    def create_context(self, session_context: SessionContext,
                       handler_config: Optional[HandlerBaseConfigModel] = None) -> HandlerContext:
        return HandlerContext(session_context.session_info.session_id)

    def start_context(self, session_context: SessionContext, handler_context: HandlerContext):
        pass

    def get_handler_detail(self, session_context: SessionContext,
                           context: HandlerContext) -> HandlerDetail:
        signal_filters = [
            # Listen for INTERRUPT from any source (HANDLER, CLIENT, etc.)
            SignalFilterRule(ChatSignalType.INTERRUPT, None, None),
        ]

        return HandlerDetail(
            inputs=[],
            outputs=[],
            signal_filters=signal_filters
        )

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        pass

    def on_signal(self, context: HandlerContext, signal: ChatSignal):
        """Handle INTERRUPT signals by stopping the active avatar reply chain."""
        if signal.type != ChatSignalType.INTERRUPT:
            return

        signal_data = signal.signal_data or {}

        logger.info(
            f"InterruptHandler: Received INTERRUPT signal, "
            f"source_type={signal.source_type}, source_name={signal.source_name}, "
            f"related_stream={signal.related_stream}"
        )

        cancelled = []
        if signal_data.get("cancel_already_done"):
            logger.info(
                "InterruptHandler: stream cancellation was already completed by interrupt source, "
                "skipping broad async cancel"
            )
        elif context.stream_manager:
            cancelled_by_key = {}

            def add_cancelled(stream_ids):
                for stream_id in stream_ids:
                    cancelled_by_key[stream_id.key] = stream_id

            add_cancelled(context.stream_manager.cancel_avatar_reply_streams())
            logger.info(
                f"InterruptHandler: cancel_avatar_reply_streams() "
                f"cancelled {len(cancelled_by_key)} streams"
            )

            cancelled = list(cancelled_by_key.values())

        cancelled_count = int(signal_data.get("cancelled_count", len(cancelled)) or 0)
        if not cancelled and cancelled_count <= 0:
            logger.debug("InterruptHandler: No active avatar reply streams were cancelled")

        # Record interrupt event in history
        if context.session_history is not None:
            context.session_history.create_and_add_event(
                signal_type=ChatSignalType.INTERRUPT,
                data={
                    "reason": signal_data.get("reason", "interrupt"),
                    "trigger_text": signal_data.get("trigger_text", ""),
                    "cancelled_count": cancelled_count,
                    "source_type": signal.source_type.value if signal.source_type else None,
                    "source_name": signal.source_name,
                },
                owner=context.owner,
            )

    def destroy_context(self, context: HandlerContext):
        pass


# Export the handler class
handler_class = InterruptHandler
