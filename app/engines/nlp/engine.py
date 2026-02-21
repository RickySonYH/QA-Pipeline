"""NLP 평가 엔진 메인

전처리된 데이터를 받아 9개 NLP 룰을 실행하고 결과를 반환한다.
"""

from __future__ import annotations

from typing import Dict

from app.core.config_loader import get_items_by_method
from app.core.preprocessor import PreprocessedData
from app.engines.nlp.fail_detector import detect_profanity
from app.engines.nlp.rules.greeting import evaluate as eval_greeting
from app.engines.nlp.rules.reply_greeting import evaluate as eval_reply_greeting
from app.engines.nlp.rules.reply_greeting import evaluate_discomfort as eval_discomfort
from app.engines.nlp.rules.overlap import evaluate as eval_overlap
from app.engines.nlp.rules.no_response import evaluate as eval_no_response
from app.engines.nlp.rules.profanity import evaluate as eval_profanity
from app.engines.nlp.rules.interruption import evaluate as eval_interruption
from app.engines.nlp.rules.speech_ending import evaluate as eval_speech_ending
from app.engines.nlp.rules.promptness import evaluate as eval_promptness
from app.engines.nlp.rules.personal_info import evaluate as eval_personal_info


RULE_MAP: Dict[str, callable] = {
    "1.0_greeting": eval_greeting,
    "2.0_reply_greeting": eval_reply_greeting,
    "2.1_discomfort_reply": eval_discomfort,
    "4.0_overlap": eval_overlap,
    "5.0_no_response": eval_no_response,
    "6.1_profanity": eval_profanity,
    "7.1_interruption": eval_interruption,
    "7.3_speech_ending": eval_speech_ending,
    "7.7_promptness": eval_promptness,
    "8.2_personal_info": eval_personal_info,
}


def run_nlp_evaluation(data: PreprocessedData) -> Dict[str, dict]:
    """NLP 전체 평가 실행"""
    active_items = get_items_by_method("nlp", data.channel.value)
    active_ids = {it["id"] for it in active_items}

    results: Dict[str, dict] = {}

    # FAIL 우선 체크
    profanity_result = detect_profanity(data)
    results["6.1_profanity"] = profanity_result

    if profanity_result.get("is_fail"):
        return results

    for item_id, rule_fn in RULE_MAP.items():
        if item_id in active_ids and item_id != "6.1_profanity":
            try:
                results[item_id] = rule_fn(data)
            except Exception as e:
                results[item_id] = {
                    "deduction": 0.0,
                    "evidence": [f"평가 오류: {str(e)}"],
                    "error": True,
                }

    return results
