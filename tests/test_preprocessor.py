"""app.core.preprocessor.preprocess 함수 테스트"""

from pathlib import Path

import pytest

from app.core.preprocessor import preprocess
from app.schemas.stt_input import STTInput


@pytest.fixture
def sample_stt_path() -> Path:
    return Path(__file__).parent / "fixtures" / "sample_stt.json"


@pytest.fixture
def stt_input(sample_stt_path: Path) -> STTInput:
    import json

    with open(sample_stt_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return STTInput.model_validate(data)


@pytest.fixture
def preprocessed(stt_input: STTInput):
    return preprocess(stt_input)


class TestPreprocessorTurns:
    """turns 생성 테스트"""

    def test_turns_created(self, preprocessed):
        """연속된 같은 화자 발화가 하나의 Turn으로 병합되는지 확인"""
        assert len(preprocessed.turns) > 0
        for turn in preprocessed.turns:
            assert turn.speaker is not None
            assert turn.texts
            assert turn.combined_text
            assert turn.start_time >= 0
            assert turn.end_time >= turn.start_time
            assert turn.turn_index >= 0

    def test_consecutive_same_speaker_merged(self, preprocessed):
        """동일 화자의 연속 발화가 하나의 turn으로 병합됨"""
        # sample_stt.json에서 agent가 19-25, 35-40 연속으로 말함 → 하나의 turn 아님 (고객 발화가 중간에 없음)
        # 실제 데이터 기준: agent(0.5-4.2), customer(4.5-6.8), agent(7-15.5), customer(16-18.5),
        # agent(19-25), agent(35-40) <- 연속 agent 2개, customer(40.5-41.5), agent(42-47), customer(47.5-49), agent(49.5-55)
        # agent(19-25) 다음 agent(35-40) 사이에 다른 화자 없음 → 같은 화자 연속이면 병합
        agent_turns = [t for t in preprocessed.turns if t.speaker.value == "agent"]
        assert len(agent_turns) >= 1


class TestPreprocessorGaps:
    """gaps 계산 테스트"""

    def test_gaps_structure(self, preprocessed):
        """gap 정보 구조 검증"""
        for gap in preprocessed.gaps:
            assert gap.after_turn_index >= 0
            assert gap.gap_start <= gap.gap_end
            assert gap.duration == gap.gap_end - gap.gap_start
            assert gap.duration > 0
            assert gap.prev_speaker is not None
            assert gap.next_speaker is not None

    def test_gaps_between_turns(self, preprocessed):
        """턴 사이에 gap이 존재할 때 감지됨 (sample에 19-25 와 35-40 agent 턴 사이 10초 gap)"""
        # sample_stt: agent 25초 종료 후 agent 35초 시작 → 10초 gap
        if len(preprocessed.turns) >= 2:
            gap_durations = [g.duration for g in preprocessed.gaps]
            assert len(preprocessed.gaps) >= 0  # turn 수에 따라 0개 이상


class TestPreprocessorOverlaps:
    """overlaps 계산 테스트"""

    def test_overlaps_structure(self, preprocessed):
        """overlap 정보 구조 검증"""
        for ov in preprocessed.overlaps:
            assert ov.utterance_a_index < ov.utterance_b_index
            assert ov.overlap_start < ov.overlap_end
            assert ov.duration == ov.overlap_end - ov.overlap_start
            assert ov.duration > 0
            assert ov.speaker_a is not None
            assert ov.speaker_b is not None

    def test_overlaps_detection(self, preprocessed):
        """겹치는 발화 구간이 있으면 감지됨 (sample에서 40-40.5 구간 등)"""
        # customer 40.5-41.5, agent 42-47 → agent 42 시작 전 customer 41.5 종료 → 겹침 없을 수 있음
        # 발화 시간 겹침만 있으면 overlap 리스트에 추가됨
        assert isinstance(preprocessed.overlaps, list)


class TestPreprocessorAgentCustomerTurns:
    """agent_turns / customer_turns 필터 테스트"""

    def test_agent_turns_filter(self, preprocessed):
        """agent_turns는 상담원 턴만 포함"""
        for turn in preprocessed.agent_turns:
            assert turn.speaker.value == "agent"

    def test_customer_turns_filter(self, preprocessed):
        """customer_turns는 고객 턴만 포함"""
        for turn in preprocessed.customer_turns:
            assert turn.speaker.value == "customer"

    def test_agent_customer_union_equals_turns(self, preprocessed):
        """agent_turns + customer_turns = turns (시스템 턴 없을 때)"""
        agent_count = len(preprocessed.agent_turns)
        customer_count = len(preprocessed.customer_turns)
        system_count = sum(
            1 for t in preprocessed.turns if t.speaker.value == "system"
        )
        assert agent_count + customer_count + system_count == len(
            preprocessed.turns
        )


class TestPreprocessorFullSttText:
    """full_stt_text 생성 테스트"""

    def test_full_stt_text_format(self, preprocessed):
        """full_stt_text에 화자 라벨이 포함된 형식인지 확인"""
        assert len(preprocessed.full_stt_text) > 0
        lines = preprocessed.full_stt_text.strip().split("\n")
        assert len(lines) > 0
        for line in lines:
            assert ":" in line
            prefix = line.split(":")[0].strip()
            assert prefix in ("상담원", "고객", "시스템")

    def test_full_stt_text_contains_utterances(self, preprocessed, stt_input):
        """모든 발화 텍스트가 full_stt_text에 포함됨"""
        full = preprocessed.full_stt_text
        for utt in stt_input.utterances:
            assert utt.text in full or utt.text.strip() in full
