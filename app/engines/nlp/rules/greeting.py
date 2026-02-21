"""RULE 1.0: 인사 (첫인사/끝인사)

배점 5점. 첫 5초 내 "안녕&무신사&서포터" 검출, 마지막 10-20초 내 끝인사 검출.
"""

from __future__ import annotations

from app.core.config_loader import get_greeting_script, get_threshold
from app.core.preprocessor import PreprocessedData
from app.engines.nlp.keyword_matcher import contains_all, contains_keyword
from app.schemas.stt_input import Speaker


def evaluate(data: PreprocessedData) -> dict:
    script = get_greeting_script(data.service_id)
    if not script:
        return {"deduction": 0.0, "evidence": ["스크립트 미설정"], "details": {}}

    opening_kw = script["opening"]["required_keywords"]
    closing_kw = script["closing"]["required_keywords"]
    th_open = get_threshold("th_opening_window")
    th_close_max = get_threshold("th_closing_window")
    th_close_min = get_threshold("th_closing_window_min")
    th_disconnect = get_threshold("th_disconnect_gap")

    # 첫인사 분석
    opening_agent = [
        u for u in data.opening_utterances if u.speaker == Speaker.AGENT
    ]
    opening_text = " ".join(u.text for u in opening_agent)
    opening_kw_found = {kw: contains_keyword(opening_text, kw) for kw in opening_kw}
    opening_all = all(opening_kw_found.values())
    opening_any = any(opening_kw_found.values())
    opening_detected = len(opening_agent) > 0

    # 첫인사 예외: 고객 말겹침으로 인사 중단
    opening_overlap_exception = False
    if opening_detected and not opening_all:
        for ov in data.overlaps:
            if ov.overlap_start <= th_open and ov.speaker_a == Speaker.AGENT:
                opening_overlap_exception = True
                break

    # 끝인사 분석
    closing_agent = [
        u for u in data.closing_utterances if u.speaker == Speaker.AGENT
    ]
    closing_text = " ".join(u.text for u in closing_agent)
    closing_detected = any(contains_keyword(closing_text, kw) for kw in closing_kw)

    # 끝인사 예외: 고객 단선 (고객 마지막 발화 후 3초 이내 종료)
    closing_disconnect_exception = False
    if not closing_detected and data.customer_turns:
        last_customer = data.customer_turns[-1]
        gap_to_end = data.total_duration - last_customer.end_time
        if gap_to_end <= th_disconnect:
            closing_disconnect_exception = True

    # 채점
    deduction = 0.0
    evidence = []

    if opening_overlap_exception or closing_disconnect_exception:
        pass  # 예외 적용 → 감점 없음
    elif not opening_detected or not closing_detected:
        if not opening_detected:
            evidence.append(f"첫인사: {th_open}초 내 상담원 발화 미검출")
        if not closing_detected:
            evidence.append(f"끝인사: 마지막 {th_close_max}초 내 끝인사 미검출")
        deduction = -5.0
    elif not opening_all and not opening_overlap_exception:
        missing = [kw for kw, found in opening_kw_found.items() if not found]
        evidence.append(f"첫인사 명료 부족: 누락 키워드 {missing}")
        deduction = -2.0

    details = {
        "opening_detected": opening_detected,
        "closing_detected": closing_detected,
        "opening_keywords": opening_kw_found,
        "opening_overlap_exception": opening_overlap_exception,
        "closing_disconnect_exception": closing_disconnect_exception,
    }

    return {"deduction": deduction, "evidence": evidence, "details": details}
