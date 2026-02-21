"""LLM 응답 파싱/변환 모듈

LLM이 반환한 JSON을 통일된 NLP 엔진 결과 형식 {deduction, evidence, details}로 변환한다.
"""

from __future__ import annotations

from typing import Dict, List


# 각 항목별 score → deduction 매핑
SCORE_MAPPING: Dict[str, Dict] = {
    "3.0_empathy": {"max": 5, "score_key": "score"},
    "7.2_customer_oriented": {"max": 3, "score_key": "score"},
    "7.4_professional_speech": {"max": 5, "score_key": "score"},
    "7.5_proactiveness": {"max": 5, "score_key": "score"},
    "7.6_convenience": {"max": 3, "score_key": "score"},
    "8.1_privacy_notice": {"max": 5, "score_key": "score"},
    "9.0_accuracy": {"max": 5, "score_key": "score"},
    "10.1_problem_solving": {"max": 5, "score_key": "score"},
    "10.2_easy_explanation": {"max": 5, "score_key": "score"},
    "10.3_active_response": {"max": 5, "score_key": "score"},
}


def parse_llm_result(item_id: str, llm_response: dict) -> dict:
    """LLM JSON 응답 → 통일 형식 변환

    LLM 프롬프트들은 score 필드에 감점값(0, -2, -3, -5 등)을 반환하거나,
    최종 점수(1, 3, 5 등)를 반환함. 이를 {deduction, evidence, details}로 정규화.
    """
    mapping = SCORE_MAPPING.get(item_id)
    if not mapping:
        return {
            "deduction": 0.0,
            "evidence": ["매핑 미정의"],
            "details": llm_response,
        }

    max_score = mapping["max"]
    score_key = mapping["score_key"]
    raw_score = llm_response.get(score_key, 0)

    if llm_response.get("error"):
        return {
            "deduction": 0.0,
            "evidence": [f"LLM 오류: {llm_response['error']}"],
            "details": llm_response,
        }

    # score가 음수면 이미 감점값, 양수면 최종 점수로 간주
    if raw_score <= 0:
        deduction = float(raw_score)
    else:
        deduction = float(raw_score) - max_score

    evidence: List[str] = []
    reason = llm_response.get("reason", "")
    if reason:
        evidence.append(reason)

    ev_data = llm_response.get("evidence", {})
    if isinstance(ev_data, dict):
        for key, samples in ev_data.items():
            if isinstance(samples, list):
                evidence.extend(samples[:3])
    elif isinstance(ev_data, list):
        evidence.extend(ev_data[:3])

    return {
        "deduction": deduction,
        "evidence": evidence,
        "details": llm_response,
    }
