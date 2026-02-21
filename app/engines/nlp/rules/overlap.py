"""RULE 4.0: 말겹침

배점 5점. overlap >= 0.15초 검출 후 상담원 사과("죄송") 여부로 감점 판정.
"""

from __future__ import annotations

from app.core.config_loader import get_threshold
from app.core.preprocessor import PreprocessedData
from app.engines.nlp.keyword_matcher import contains_keyword
from app.engines.nlp.timing_analyzer import find_overlaps_by_speakers, get_turn_after
from app.schemas.stt_input import Speaker


def evaluate(data: PreprocessedData) -> dict:
    th_min = get_threshold("th_overlap_min")
    th_pause = get_threshold("th_overlap_pause")

    agent_during_overlaps = find_overlaps_by_speakers(
        data.overlaps, Speaker.AGENT, Speaker.CUSTOMER, th_min
    )

    if not agent_during_overlaps:
        return {"deduction": 0.0, "evidence": [], "details": {"overlaps_found": 0}}

    worst_deduction = 0.0
    evidence = []

    for ov in agent_during_overlaps:
        next_agent_turn = get_turn_after(data.agent_turns, ov.overlap_end, Speaker.AGENT)

        if next_agent_turn is None:
            continue

        has_apology = contains_keyword(next_agent_turn.combined_text, "죄송")

        gap_after_overlap = next_agent_turn.start_time - ov.overlap_end
        agent_stopped = gap_after_overlap > 0.1

        if not agent_stopped:
            # 시나리오A: 상담원 발화 지속
            if not has_apology:
                deduction = -5.0
                evidence.append(
                    f"말겹침({ov.duration:.2f}s) 후 상담원 발화 지속, 사과 없음"
                )
            else:
                deduction = 0.0
        elif has_apology:
            # 시나리오C/D: 멈춤 + 사과
            deduction = 0.0
        else:
            # 시나리오B: 멈춤 + 사과 없음
            deduction = -2.0
            evidence.append(
                f"말겹침({ov.duration:.2f}s) 후 멈춤, 사과 없이 발화 재개"
            )

        worst_deduction = min(worst_deduction, deduction)

    return {
        "deduction": worst_deduction,
        "evidence": evidence,
        "details": {"overlaps_found": len(agent_during_overlaps)},
    }
