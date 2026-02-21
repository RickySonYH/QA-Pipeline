from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class ChannelType(str, Enum):
    CALL = "call"
    CHAT = "chat"
    BOARD = "board"


class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"


class Utterance(BaseModel):
    speaker: Speaker
    text: str
    start_time: float = Field(..., description="발화 시작 시각 (초, 콜 시작 기준 상대값)")
    end_time: float = Field(..., description="발화 종료 시각 (초, 콜 시작 기준 상대값)")


class STTInput(BaseModel):
    call_id: str
    service_id: str = Field(default="musinsa", description="서비스 프로필 ID")
    channel: ChannelType = ChannelType.CALL
    call_start_epoch: float = Field(..., description="콜 시작 Unix timestamp")
    call_end_epoch: float = Field(..., description="콜 종료 Unix timestamp")
    agent_name: Optional[str] = None
    utterances: List[Utterance]
    external_data: Optional[dict] = Field(
        default=None,
        description="기간계 연동 데이터 (서비스 영역 평가용)",
    )
