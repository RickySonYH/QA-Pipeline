"""RULE 6.1: 욕설/금지어 FAIL

상담원 발화에서 금지어 검출 시 전 항목 0점.
"""

from __future__ import annotations

from app.engines.nlp.fail_detector import detect_profanity
from app.core.preprocessor import PreprocessedData


def evaluate(data: PreprocessedData) -> dict:
    return detect_profanity(data)
