"""STT JSON 전처리 모듈

STT 입력 데이터를 파싱하여 NLP/LLM 엔진이 소비 가능한 구조로 변환한다.
- 턴(Turn) 파싱: 연속된 같은 화자 발화를 하나의 턴으로 병합
- 시간 계산: 발화 간 gap(무응답), overlap(말겹침)
- 구간 분리: 오프닝(첫 N초) / 클로징(마지막 N초)
- LLM 전달용 전체 텍스트 생성
"""

from __future__ import annotations

from enum import Enum
from typing import List

from pydantic import BaseModel, Field

from app.core.config_loader import get_threshold
from app.schemas.stt_input import ChannelType, Speaker, STTInput, Utterance


class Segment(str, Enum):
    OPENING = "opening"
    BODY = "body"
    CLOSING = "closing"


class Turn(BaseModel):
    speaker: Speaker
    texts: List[str]
    combined_text: str
    start_time: float
    end_time: float
    turn_index: int


class GapInfo(BaseModel):
    after_turn_index: int
    gap_start: float
    gap_end: float
    duration: float
    prev_speaker: Speaker
    next_speaker: Speaker


class OverlapInfo(BaseModel):
    utterance_a_index: int
    utterance_b_index: int
    overlap_start: float
    overlap_end: float
    duration: float
    speaker_a: Speaker
    speaker_b: Speaker


class PreprocessedData(BaseModel):
    call_id: str
    service_id: str
    channel: ChannelType
    total_duration: float
    turns: List[Turn] = Field(default_factory=list)
    gaps: List[GapInfo] = Field(default_factory=list)
    overlaps: List[OverlapInfo] = Field(default_factory=list)
    agent_turns: List[Turn] = Field(default_factory=list)
    customer_turns: List[Turn] = Field(default_factory=list)
    opening_utterances: List[Utterance] = Field(default_factory=list)
    closing_utterances: List[Utterance] = Field(default_factory=list)
    full_stt_text: str = ""


SPEAKER_LABELS = {
    Speaker.AGENT: "상담원",
    Speaker.CUSTOMER: "고객",
    Speaker.SYSTEM: "시스템",
}


def preprocess(stt_input: STTInput) -> PreprocessedData:
    """STTInput → PreprocessedData 변환 메인 함수"""
    utterances = sorted(stt_input.utterances, key=lambda u: u.start_time)
    total_duration = stt_input.call_end_epoch - stt_input.call_start_epoch

    turns = _build_turns(utterances)
    gaps = _detect_gaps(turns)
    overlaps = _detect_overlaps(utterances)

    opening_window = get_threshold("th_opening_window")
    closing_window = get_threshold("th_closing_window")

    opening_utterances = [
        u for u in utterances if u.start_time <= opening_window
    ]
    closing_utterances = [
        u for u in utterances if u.start_time >= (total_duration - closing_window)
    ]

    agent_turns = [t for t in turns if t.speaker == Speaker.AGENT]
    customer_turns = [t for t in turns if t.speaker == Speaker.CUSTOMER]

    full_stt_text = _build_full_text(utterances)

    return PreprocessedData(
        call_id=stt_input.call_id,
        service_id=stt_input.service_id,
        channel=stt_input.channel,
        total_duration=total_duration,
        turns=turns,
        gaps=gaps,
        overlaps=overlaps,
        agent_turns=agent_turns,
        customer_turns=customer_turns,
        opening_utterances=opening_utterances,
        closing_utterances=closing_utterances,
        full_stt_text=full_stt_text,
    )


def _build_turns(utterances: List[Utterance]) -> List[Turn]:
    """연속된 같은 화자 발화를 하나의 Turn으로 병합"""
    if not utterances:
        return []

    turns: List[Turn] = []
    current_speaker = utterances[0].speaker
    current_texts = [utterances[0].text]
    current_start = utterances[0].start_time
    current_end = utterances[0].end_time

    for utt in utterances[1:]:
        if utt.speaker == current_speaker:
            current_texts.append(utt.text)
            current_end = max(current_end, utt.end_time)
        else:
            turns.append(Turn(
                speaker=current_speaker,
                texts=current_texts,
                combined_text=" ".join(current_texts),
                start_time=current_start,
                end_time=current_end,
                turn_index=len(turns),
            ))
            current_speaker = utt.speaker
            current_texts = [utt.text]
            current_start = utt.start_time
            current_end = utt.end_time

    turns.append(Turn(
        speaker=current_speaker,
        texts=current_texts,
        combined_text=" ".join(current_texts),
        start_time=current_start,
        end_time=current_end,
        turn_index=len(turns),
    ))
    return turns


def _detect_gaps(turns: List[Turn]) -> List[GapInfo]:
    """턴 사이의 무음 구간 탐지"""
    gaps: List[GapInfo] = []
    for i in range(len(turns) - 1):
        gap_start = turns[i].end_time
        gap_end = turns[i + 1].start_time
        duration = gap_end - gap_start
        if duration > 0:
            gaps.append(GapInfo(
                after_turn_index=turns[i].turn_index,
                gap_start=gap_start,
                gap_end=gap_end,
                duration=duration,
                prev_speaker=turns[i].speaker,
                next_speaker=turns[i + 1].speaker,
            ))
    return gaps


def _detect_overlaps(utterances: List[Utterance]) -> List[OverlapInfo]:
    """발화 겹침 구간 탐지 (시간순 정렬 전제)"""
    overlaps: List[OverlapInfo] = []
    for i in range(len(utterances)):
        for j in range(i + 1, len(utterances)):
            a = utterances[i]
            b = utterances[j]
            if b.start_time >= a.end_time:
                break
            overlap_start = b.start_time
            overlap_end = min(a.end_time, b.end_time)
            duration = overlap_end - overlap_start
            if duration > 0:
                overlaps.append(OverlapInfo(
                    utterance_a_index=i,
                    utterance_b_index=j,
                    overlap_start=overlap_start,
                    overlap_end=overlap_end,
                    duration=duration,
                    speaker_a=a.speaker,
                    speaker_b=b.speaker,
                ))
    return overlaps


def _build_full_text(utterances: List[Utterance]) -> str:
    """LLM에 전달할 전체 대화 텍스트 생성 (화자 표시 포함)"""
    lines: List[str] = []
    for utt in utterances:
        label = SPEAKER_LABELS.get(utt.speaker, utt.speaker.value)
        lines.append(f"{label}: {utt.text}")
    return "\n".join(lines)
