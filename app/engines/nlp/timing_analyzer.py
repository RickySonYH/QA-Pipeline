"""타이밍 분석 유틸리티

발화 간 gap/overlap에 기반한 시간 조건 판정 도구.
"""

from __future__ import annotations

from typing import List, Optional

from app.core.preprocessor import GapInfo, OverlapInfo, Turn
from app.schemas.stt_input import Speaker


def find_gaps_between(
    gaps: List[GapInfo],
    prev_speaker: Speaker,
    next_speaker: Speaker,
    min_duration: float = 0.0,
) -> List[GapInfo]:
    """특정 화자 간 gap 중 최소 시간 이상인 것만 필터"""
    return [
        g
        for g in gaps
        if g.prev_speaker == prev_speaker
        and g.next_speaker == next_speaker
        and g.duration >= min_duration
    ]


def find_agent_response_gaps(
    gaps: List[GapInfo], min_duration: float = 0.0
) -> List[GapInfo]:
    """고객 발화 후 상담원 응답까지의 gap"""
    return find_gaps_between(
        gaps, Speaker.CUSTOMER, Speaker.AGENT, min_duration
    )


def find_long_silences(
    gaps: List[GapInfo], min_duration: float = 15.0
) -> List[GapInfo]:
    """지정 시간 이상의 무음 구간"""
    return [g for g in gaps if g.duration >= min_duration]


def find_overlaps_by_speakers(
    overlaps: List[OverlapInfo],
    speaker_a: Speaker,
    speaker_b: Speaker,
    min_duration: float = 0.0,
) -> List[OverlapInfo]:
    """특정 화자 조합의 overlap 필터"""
    results: List[OverlapInfo] = []
    for ov in overlaps:
        match = (
            (ov.speaker_a == speaker_a and ov.speaker_b == speaker_b)
            or (ov.speaker_a == speaker_b and ov.speaker_b == speaker_a)
        )
        if match and ov.duration >= min_duration:
            results.append(ov)
    return results


def get_turn_after(
    turns: List[Turn], time_point: float, speaker: Optional[Speaker] = None
) -> Optional[Turn]:
    """특정 시점 이후 가장 가까운 턴 반환"""
    for t in turns:
        if t.start_time >= time_point:
            if speaker is None or t.speaker == speaker:
                return t
    return None


def get_turn_before(
    turns: List[Turn], time_point: float, speaker: Optional[Speaker] = None
) -> Optional[Turn]:
    """특정 시점 직전 가장 가까운 턴 반환"""
    result: Optional[Turn] = None
    for t in turns:
        if t.end_time <= time_point:
            if speaker is None or t.speaker == speaker:
                result = t
        elif t.start_time > time_point:
            break
    return result
