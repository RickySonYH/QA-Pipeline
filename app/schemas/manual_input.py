from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel


class ManualItemInput(BaseModel):
    item_id: str  # "6.2_sigh" | "7.8_tone" | "8.3_excessive_privacy"
    score: float
    is_fail: bool = False
    comment: Optional[str] = None


class ManualEvaluationInput(BaseModel):
    call_id: str
    evaluator_id: str
    items: List[ManualItemInput]
