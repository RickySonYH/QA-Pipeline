"""NLP 엔진 통합 테스트"""

import json
from pathlib import Path

from app.core.preprocessor import preprocess
from app.engines.nlp.engine import run_nlp_evaluation
from app.schemas.stt_input import STTInput

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_stt.json"


def _load_fixture() -> STTInput:
    with open(FIXTURE_PATH, "r", encoding="utf-8") as f:
        return STTInput(**json.load(f))


class TestNLPEngine:

    def test_nlp_evaluation_returns_results(self):
        stt = _load_fixture()
        data = preprocess(stt)
        results = run_nlp_evaluation(data)
        assert isinstance(results, dict)
        assert len(results) > 0

    def test_profanity_pass(self):
        stt = _load_fixture()
        data = preprocess(stt)
        results = run_nlp_evaluation(data)
        prof = results.get("6.1_profanity", {})
        assert not prof.get("is_fail"), "정상 대화에서 욕설 FAIL이 아님"

    def test_greeting_score(self):
        stt = _load_fixture()
        data = preprocess(stt)
        results = run_nlp_evaluation(data)
        greeting = results.get("1.0_greeting", {})
        assert greeting.get("deduction", -99) == 0.0, "정상 인사 → 감점 없음"

    def test_reply_greeting_score(self):
        stt = _load_fixture()
        data = preprocess(stt)
        results = run_nlp_evaluation(data)
        reply = results.get("2.0_reply_greeting", {})
        assert reply.get("deduction", -99) == 0.0, "정상 화답 → 감점 없음"

    def test_personal_info_score(self):
        stt = _load_fixture()
        data = preprocess(stt)
        results = run_nlp_evaluation(data)
        pi = results.get("8.2_personal_info", {})
        assert pi.get("deduction", -99) == 0.0, "성함+연락처 모두 확인 → 감점 없음"

    def test_no_response_score(self):
        stt = _load_fixture()
        data = preprocess(stt)
        results = run_nlp_evaluation(data)
        nr = results.get("5.0_no_response", {})
        deduction = nr.get("deduction", -99)
        assert deduction >= -5.0

    def test_all_results_have_deduction_key(self):
        stt = _load_fixture()
        data = preprocess(stt)
        results = run_nlp_evaluation(data)
        for item_id, result in results.items():
            if item_id == "6.1_profanity":
                assert "is_fail" in result
            else:
                assert "deduction" in result, f"{item_id}에 deduction 키 없음"
