"""RULE 7.1: 말끊기

배점 3점. 고객 발화 중 상담원이 개입하여 고객 발화가 중단된 경우 감점.
"""

from __future__ import annotations

from app.core.config_loader import get_threshold
from app.core.preprocessor import PreprocessedData
from app.engines.nlp.timing_analyzer import find_overlaps_by_speakers
from app.schemas.stt_input import Speaker


def evaluate(data: PreprocessedData) -> dict:
    th_silence = get_threshold("th_interruption_silence")
    th_overlap = get_threshold("th_overlap_min")

    # 고객 발화 중 상담원 개입 (overlap: customer speaking, agent interrupts)
    overlaps = find_overlaps_by_speakers(
        data.overlaps, Speaker.CUSTOMER, Speaker.AGENT, th_overlap
    )

    interruption_found = False
    evidence = []

    for ov in overlaps:
        # overlap 시 고객이 먼저 발화하고 있었는지 확인
        customer_was_speaking = ov.speaker_a == Speaker.CUSTOMER

        if not customer_was_speaking:
            a_is_customer = ov.speaker_b == Speaker.CUSTOMER
            if not a_is_customer:
                continue

        # overlap 이후 5초간 고객 무발화 확인
        customer_silent = True
        for ct in data.customer_turns:
            if (
                ct.start_time > ov.overlap_end
                and ct.start_time <= ov.overlap_end + th_silence
            ):
                customer_silent = False
                break

        if customer_silent:
            # 상담원이 이어서 발화했는지 확인
            agent_continued = False
            for at in data.agent_turns:
                if (
                    at.start_time >= ov.overlap_end
                    and at.start_time <= ov.overlap_end + 1.0
                ):
                    agent_continued = True
                    break

            if agent_continued:
                interruption_found = True
                evidence.append(
                    f"말끊기: 고객 발화 중 상담원 개입 후 {th_silence}초간 고객 무발화"
                )
                break

    return {
        "deduction": -3.0 if interruption_found else 0.0,
        "evidence": evidence,
        "details": {"interruption_detected": interruption_found},
    }
