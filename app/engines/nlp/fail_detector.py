"""FAIL 조건 검출기

욕설/금지어 등 FAIL 조건을 최우선으로 검사하여 전 항목 0점 처리 여부를 판정.
"""

from __future__ import annotations

from typing import List

from app.core.config_loader import get_dictionary
from app.core.preprocessor import PreprocessedData, Turn
from app.engines.nlp.keyword_matcher import find_profanity


def detect_profanity(data: PreprocessedData) -> dict:
    """상담원 발화에서 금지어 검출

    Returns:
        {"is_fail": bool, "evidence": str, "matched_word": str | None}
    """
    profanity_dict = get_dictionary("profanity")
    if not profanity_dict:
        return {"is_fail": False, "evidence": "", "matched_word": None}

    for turn in data.agent_turns:
        matched = find_profanity(turn.combined_text, profanity_dict)
        if matched:
            return {
                "is_fail": True,
                "evidence": f"상담원 발화에서 금지어 검출: '{matched}' (turn {turn.turn_index})",
                "matched_word": matched,
            }

    return {"is_fail": False, "evidence": "", "matched_word": None}
