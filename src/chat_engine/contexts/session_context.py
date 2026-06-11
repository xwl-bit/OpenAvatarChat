from dataclasses import dataclass, field
from typing import Optional

from chat_engine.contexts.session_clock import SessionClock
from chat_engine.contexts.session_history import SessionHistory, HistoryConfig
from chat_engine.data_models.session_info_data import ParticipantBasicInfoData, SessionInfoData


@dataclass
class SharedStates:
    active: bool = False
    participant_basic_info: ParticipantBasicInfoData = field(default_factory=ParticipantBasicInfoData)


class SessionContext(object):
    def __init__(self, session_info: SessionInfoData, history_config: Optional[HistoryConfig] = None):
        self.session_info = session_info
        self.session_clock: SessionClock = SessionClock(self.session_info.timestamp_base)
        self.shared_states = SharedStates()
        self.set_participant_basic_info(session_info.participant_basic_info)
        # Global session history for full-duplex conversation support
        self.session_history: SessionHistory = SessionHistory(history_config)

    def cleanup(self):
        pass

    def get_clock(self):
        return self.session_clock
    
    def get_history(self) -> SessionHistory:
        """Get the session history for event tracking."""
        return self.session_history

    def set_participant_basic_info(self, participant_basic_info: ParticipantBasicInfoData | dict | None):
        if participant_basic_info is None:
            return
        if not isinstance(participant_basic_info, ParticipantBasicInfoData):
            participant_basic_info = ParticipantBasicInfoData.model_validate(participant_basic_info)
        self.session_info.participant_basic_info = participant_basic_info
        self.shared_states.participant_basic_info = participant_basic_info
