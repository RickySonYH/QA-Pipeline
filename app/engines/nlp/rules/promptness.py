"""RULE 7.7: 신속성

배점 5점. 고객 발화 종료 후 상담원 응답까지 gap을 측정. 비언어 발화 제외.
"""

from __future__ import annotations

from app.core.config_loader import get_dictionary, get_threshold
from app.core.preprocessor import PreprocessedData
from app.engines.nlp.keyword_matcher import contains_keyword
from app.engines.nlp.timing_analyzer import find_agent_response_gaps
from app.schemas.stt_input import Speaker


def evaluate(data: PreprocessedData) -> dict:
    th_immediate = get_threshold("th_promptness_immediate")
    th_delayed = get_threshold("th_promptness_delayed")
    nonverbal = get_dictionary("nonverbal") or []

    gaps = find_agent_response_gaps(data.gaps, min_duration=0.0)

    worst_deduction = 0.0
    evidence = []

    for gap in gaps:
        # gap 직후 상담원 턴 찾기
        next_agent = None
        for t in data.agent_turns:
            if t.start_time >= gap.gap_end - 0.1:
                next_agent = t
                break

        if next_agent is None:
            continue

        # 비언어 발화인 경우 응답으로 인정하지 않음
        stripped = next_agent.combined_text.strip()
        is_nonverbal = stripped in nonverbal or any(
            stripped == nv for nv in nonverbal
        )

        if is_nonverbal:
            continue

        duration = gap.duration

        if duration >= th_delayed:
            deduction = -5.0
            evidence.append(f"지연 응답 {duration:.1f}초 (기준 {th_delayed}초)")
        elif duration >= th_immediate:
            deduction = -3.0
            evidence.append(f"지연 응답 {duration:.1f}초 (기준 {th_immediate}초)")
        else:
            deduction = 0.0

        worst_deduction = min(worst_deduction, deduction)

    return {
        "deduction": worst_deduction,
        "evidence": evidence,
        "details": {"response_gaps_checked": len(gaps)},
    }
