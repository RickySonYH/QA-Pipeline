from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from app.schemas.stt_input import ChannelType


class ItemScore(BaseModel):
    item_id: str
    item_name: str
    category: str  # "응대품질" | "응대내용" | "서비스"
    max_score: float
    deduction: float = Field(default=0.0, description="감점 (0 이하)")
    final_score: float = Field(default=0.0, description="max_score + deduction")
    eval_method: str  # "nlp" | "llm" | "manual"
    grade: str = "pass"  # "pass" | "minor" | "major" | "fail"
    evidence: List[str] = Field(default_factory=list)
    details: Optional[Dict] = None


class FailFlag(BaseModel):
    fail_type: str  # "profanity" | "sigh" | "disconnect" | "excessive_privacy"
    evidence: str
    detected_by: str  # "nlp" | "manual"


class EvaluationResult(BaseModel):
    call_id: str
    channel: ChannelType
    evaluated_at: str
    is_fail: bool = False
    fail_flags: List[FailFlag] = Field(default_factory=list)

    quality_score: float = Field(default=0.0, description="응대품질 (60점 만점)")
    content_score: float = Field(default=0.0, description="응대내용 (25점 만점)")
    service_score: float = Field(default=0.0, description="서비스 (15점 만점)")
    total_score: float = Field(default=0.0, description="합산 (100점 만점)")

    item_scores: List[ItemScore] = Field(default_factory=list)

    pending_manual: List[str] = Field(
        default_factory=list,
        description="수동 평가 필요 item_id 목록",
    )

    auto_score: float = Field(default=0.0, description="NLP + LLM 합산")
    auto_max: float = Field(default=0.0, description="자동 평가 가능 최대 점수")
