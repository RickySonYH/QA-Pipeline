"""RULE 7.3: 상담어미

배점 3점. 상담원 발화가 "다/나/까/요"로 끝나지 않는 경우 3회 이상이면 감점.
"""

from __future__ import annotations

from app.core.config_loader import get_threshold
from app.core.preprocessor import PreprocessedData
from app.schemas.stt_input import Speaker

VALID_ENDINGS = ("다", "나", "까", "요")


def evaluate(data: PreprocessedData) -> dict:
    th_count = int(get_threshold("th_speech_ending_count"))

    violations = 0
    violation_samples = []

    for turn in data.agent_turns:
        text = turn.combined_text.strip()
        if not text:
            continue

        # 고객 말겹침으로 중단된 발화는 제외
        was_interrupted = False
        for ov in data.overlaps:
            if (
                abs(ov.overlap_start - turn.end_time) < 0.5
                and ov.speaker_b == Speaker.CUSTOMER
            ):
                was_interrupted = True
                break

        if was_interrupted:
            continue

        last_char = text[-1]
        if last_char not in VALID_ENDINGS:
            # 문장부호 뒤의 실제 마지막 한글 확인
            stripped = text.rstrip(".,!?~ ")
            if stripped and stripped[-1] not in VALID_ENDINGS:
                violations += 1
                if len(violation_samples) < 3:
                    violation_samples.append(text[-20:])

    deduction = -3.0 if violations >= th_count else 0.0
    evidence = []
    if deduction < 0:
        evidence.append(f"상담어미 위반 {violations}회 (기준 {th_count}회): {violation_samples}")

    return {
        "deduction": deduction,
        "evidence": evidence,
        "details": {"violations": violations, "threshold": th_count},
    }
