"""RULE 2.0: 화답인사 + RULE 2.1: 불편 화답

화답인사: 고객 인사에 대한 적절한 화답 (5점)
불편 화답: 고객 불편 발화에 대한 공감 (5점, 조건부)
"""

from __future__ import annotations

from app.core.config_loader import get_dictionary
from app.core.preprocessor import PreprocessedData
from app.engines.nlp.keyword_matcher import (
    contains_any,
    contains_keyword,
    match_pattern_entry,
)
from app.schemas.stt_input import Speaker


def evaluate(data: PreprocessedData) -> dict:
    """RULE 2.0: 화답인사"""
    dict_data = get_dictionary("reply_greeting")
    if not dict_data or not data.turns:
        return {"deduction": 0.0, "evidence": [], "details": {}}

    # 고객 첫 인사 찾기 (첫 몇 턴 내)
    customer_greeting = None
    agent_reply = None
    greeting_triggers = ["안녕하세요", "안녕", "수고하십니다", "수고하세요", "여보세요"]

    for i, turn in enumerate(data.turns):
        if turn.speaker == Speaker.CUSTOMER:
            if contains_any(turn.combined_text, greeting_triggers):
                customer_greeting = turn
                for j in range(i + 1, len(data.turns)):
                    if data.turns[j].speaker == Speaker.AGENT:
                        agent_reply = data.turns[j]
                        break
                break

    if customer_greeting is None:
        return {"deduction": 0.0, "evidence": ["고객 인사 미발생"], "details": {"trigger": False}}

    if agent_reply is None:
        return {
            "deduction": -5.0,
            "evidence": ["고객 인사 후 상담원 화답 미검출 (무시)"],
            "details": {"trigger": True, "reply_type": "none"},
        }

    reply_text = agent_reply.combined_text

    # 정상 화답 체크
    positive_patterns = dict_data.get("positive", [])
    for pat in positive_patterns:
        if match_pattern_entry(reply_text, pat):
            return {
                "deduction": 0.0,
                "evidence": [],
                "details": {"trigger": True, "reply_type": "positive"},
            }

    # 미미한 화답 체크
    minimal_patterns = dict_data.get("minimal", [])
    for pat in minimal_patterns:
        if isinstance(pat, str) and reply_text.strip().startswith(pat):
            return {
                "deduction": -3.0,
                "evidence": [f"미미한 화답: '{reply_text.strip()[:30]}'"],
                "details": {"trigger": True, "reply_type": "minimal"},
            }

    return {
        "deduction": -5.0,
        "evidence": ["고객 인사에 대한 화답 없이 본인 발화 시작 (무시)"],
        "details": {"trigger": True, "reply_type": "ignored"},
    }


def evaluate_discomfort(data: PreprocessedData) -> dict:
    """RULE 2.1: 불편 화답 (조건부)"""
    dict_data = get_dictionary("discomfort_reply")
    if not dict_data:
        return {"deduction": 0.0, "evidence": [], "details": {"trigger": False}}

    triggers = dict_data.get("triggers", [])
    positive_kw = dict_data.get("positive", [])

    # 첫인사 이후 고객 발화에서 불편 트리거 탐지
    first_agent_done = False
    discomfort_turn = None
    agent_reply = None

    for i, turn in enumerate(data.turns):
        if turn.speaker == Speaker.AGENT and not first_agent_done:
            first_agent_done = True
            continue
        if first_agent_done and turn.speaker == Speaker.CUSTOMER:
            if contains_any(turn.combined_text, triggers):
                discomfort_turn = turn
                for j in range(i + 1, len(data.turns)):
                    if data.turns[j].speaker == Speaker.AGENT:
                        agent_reply = data.turns[j]
                        break
                break

    if discomfort_turn is None:
        return {"deduction": 0.0, "evidence": [], "details": {"trigger": False}}

    if agent_reply is None:
        return {
            "deduction": -5.0,
            "evidence": ["고객 불편 발화 후 상담원 공감 없음 (무시)"],
            "details": {"trigger": True, "reply_type": "none"},
        }

    reply_text = agent_reply.combined_text

    if contains_any(reply_text, positive_kw):
        return {
            "deduction": 0.0,
            "evidence": [],
            "details": {"trigger": True, "reply_type": "positive"},
        }

    minimal = get_dictionary("minimal_response") or []
    for pat in minimal:
        if reply_text.strip().startswith(pat):
            return {
                "deduction": -3.0,
                "evidence": [f"미미한 불편 화답: '{reply_text.strip()[:30]}'"],
                "details": {"trigger": True, "reply_type": "minimal"},
            }

    return {
        "deduction": -5.0,
        "evidence": ["고객 불편 발화에 대한 공감 없이 발화 시작 (무시)"],
        "details": {"trigger": True, "reply_type": "ignored"},
    }
