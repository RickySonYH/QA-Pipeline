"""RULE 8.2: 개인정보 확인

배점 5점. 상담원 발화 전체에서 "성함"+"연락처" 키워드 검출 여부.
"""

from __future__ import annotations

from app.core.config_loader import get_dictionary
from app.core.preprocessor import PreprocessedData
from app.engines.nlp.keyword_matcher import contains_any


def evaluate(data: PreprocessedData) -> dict:
    pi_dict = get_dictionary("personal_info_keywords") or {}
    name_keywords = pi_dict.get("name", ["성함", "이름", "구매자명", "수령자명"])
    contact_keywords = pi_dict.get("contact", ["연락처", "전화번호", "핸드폰"])

    all_agent_text = " ".join(t.combined_text for t in data.agent_turns)

    name_found = contains_any(all_agent_text, name_keywords)
    contact_found = contains_any(all_agent_text, contact_keywords)

    found_count = sum([name_found, contact_found])

    if found_count == 2:
        deduction = 0.0
        evidence = []
    else:
        deduction = -5.0
        missing = []
        if not name_found:
            missing.append("성함/이름")
        if not contact_found:
            missing.append("연락처")
        evidence = [f"개인정보 확인 누락: {', '.join(missing)}"]

    return {
        "deduction": deduction,
        "evidence": evidence,
        "details": {
            "name_found": name_found,
            "contact_found": contact_found,
        },
    }
