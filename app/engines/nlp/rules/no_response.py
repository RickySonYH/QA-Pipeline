"""RULE 5.0: 무응답

배점 5점. 15초 이상 무응답 시 양해 멘트 + 고객 발화 촉구 여부로 감점.
"""

from __future__ import annotations

from app.core.config_loader import get_dictionary, get_threshold
from app.core.preprocessor import PreprocessedData
from app.engines.nlp.keyword_matcher import contains_any, match_pattern_entry
from app.engines.nlp.timing_analyzer import find_long_silences, get_turn_before, get_turn_after
from app.schemas.stt_input import Speaker


def evaluate(data: PreprocessedData) -> dict:
    th_no_resp = get_threshold("th_no_response")
    long_gaps = find_long_silences(data.gaps, th_no_resp)

    if not long_gaps:
        return {"deduction": 0.0, "evidence": [], "details": {"long_gaps": 0}}

    notice_dict = get_dictionary("no_response_notice") or {}
    prompt_list = get_dictionary("customer_prompts") or []

    worst_deduction = 0.0
    evidence = []

    for gap in long_gaps:
        pre_turn = get_turn_before(data.turns, gap.gap_start, Speaker.AGENT)
        post_turn = get_turn_after(data.turns, gap.gap_end, Speaker.AGENT)
        customer_during = [
            t for t in data.customer_turns
            if t.start_time >= gap.gap_start and t.end_time <= gap.gap_end
        ]

        # 양해 멘트 검출
        pre_notice = False
        mid_notice = False
        post_notice = False

        if pre_turn:
            pre_cfg = notice_dict.get("pre", {})
            if pre_cfg:
                pre_notice = match_pattern_entry(pre_turn.combined_text, pre_cfg)

        mid_agents = [
            t for t in data.agent_turns
            if t.start_time >= gap.gap_start and t.end_time <= gap.gap_end
        ]
        mid_cfg = notice_dict.get("mid", {})
        if mid_cfg:
            for mt in mid_agents:
                if match_pattern_entry(mt.combined_text, mid_cfg):
                    mid_notice = True
                    break

        if post_turn:
            post_cfg = notice_dict.get("post", {})
            if post_cfg:
                post_notice = match_pattern_entry(post_turn.combined_text, post_cfg)

        notice_count = sum([pre_notice, mid_notice, post_notice])

        # 고객 발화 촉구 검출
        customer_prompted = False
        for ct in customer_during:
            if contains_any(ct.combined_text, prompt_list):
                customer_prompted = True
                break
        if not customer_prompted and post_turn:
            post_customer = get_turn_before(data.turns, gap.gap_end + 5, Speaker.CUSTOMER)
            if post_customer and post_customer.start_time >= gap.gap_start:
                if contains_any(post_customer.combined_text, prompt_list):
                    customer_prompted = True

        if notice_count <= 1 and customer_prompted:
            deduction = -5.0
            evidence.append(
                f"무응답 {gap.duration:.1f}초: 양해 멘트 {notice_count}개 + 고객 발화 촉구 발생"
            )
        elif notice_count <= 1:
            deduction = -3.0
            evidence.append(
                f"무응답 {gap.duration:.1f}초: 양해 멘트 {notice_count}개 (부족)"
            )
        elif notice_count == 3:
            deduction = 0.0
        else:
            deduction = -3.0
            evidence.append(
                f"무응답 {gap.duration:.1f}초: 양해 멘트 {notice_count}/3개 확인"
            )

        worst_deduction = min(worst_deduction, deduction)

    return {
        "deduction": worst_deduction,
        "evidence": evidence,
        "details": {"long_gaps": len(long_gaps)},
    }
