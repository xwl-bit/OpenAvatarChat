import asyncio
import queue
from typing import Optional, Union

from pydantic import BaseModel, Field

IOQueueType = Union[queue.Queue, asyncio.Queue]


class ParticipantBasicInfoData(BaseModel):
    name: str = Field(default="")
    age: Optional[int] = Field(default=None, ge=0)
    gender: str = Field(default="")
    occupation: str = Field(default="")
    interests: list[str] = Field(default_factory=list)
    notes: str = Field(default="")

    def to_prompt_text(self) -> str:
        lines = []
        if self.name:
            lines.append(f"name: {self.name}")
        if self.age is not None:
            lines.append(f"age: {self.age}")
        if self.gender:
            lines.append(f"gender: {self.gender}")
        if self.occupation:
            lines.append(f"occupation: {self.occupation}")
        if self.interests:
            lines.append(f"interests: {', '.join(self.interests)}")
        if self.notes:
            lines.append(f"notes: {self.notes}")
        return "\n".join(lines)


class SessionInfoData(BaseModel):
    session_id: str
    timestamp_base: int = Field(default=16000)
    participant_basic_info: ParticipantBasicInfoData = Field(default_factory=ParticipantBasicInfoData)
