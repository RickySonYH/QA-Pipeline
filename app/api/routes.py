"""평가 API 라우트"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.core.aggregator import aggregate
from app.core.preprocessor import preprocess
from app.engines.llm.engine import LLMEngine
from app.engines.nlp.engine import run_nlp_evaluation
from app.schemas.evaluation_result import EvaluationResult
from app.schemas.manual_input import ManualEvaluationInput
from app.schemas.stt_input import STTInput
from app.storage.json_storage import JsonStorage

router = APIRouter(tags=["evaluation"])
storage = JsonStorage()
llm_engine = LLMEngine()


@router.post("/evaluate", response_model=EvaluationResult)
async def evaluate(stt_input: STTInput):
    """자동 평가 실행 (NLP + LLM)"""
    data = preprocess(stt_input)

    nlp_results = run_nlp_evaluation(data)

    # FAIL 발생 시 LLM 호출 생략
    is_fail = nlp_results.get("6.1_profanity", {}).get("is_fail", False)

    llm_results = {}
    if not is_fail:
        llm_results = await llm_engine.evaluate(
            data, context=stt_input.external_data
        )

    result = aggregate(
        call_id=stt_input.call_id,
        channel=stt_input.channel,
        nlp_results=nlp_results,
        llm_results=llm_results,
    )

    await storage.put("evaluations", stt_input.call_id, result.model_dump())

    return result


@router.post("/evaluate/manual", response_model=EvaluationResult)
async def evaluate_manual(manual_input: ManualEvaluationInput):
    """수동 평가 입력 + 최종 점수 산출"""
    existing = await storage.get("evaluations", manual_input.call_id)
    if not existing:
        raise HTTPException(
            status_code=404,
            detail=f"평가 결과 없음: {manual_input.call_id}",
        )

    nlp_raw = await storage.get("nlp_results", manual_input.call_id) or {}
    llm_raw = await storage.get("llm_results", manual_input.call_id) or {}

    result = aggregate(
        call_id=manual_input.call_id,
        channel=existing.get("channel", "call"),
        nlp_results=nlp_raw,
        llm_results=llm_raw,
        manual_results=manual_input,
    )

    await storage.put("evaluations", manual_input.call_id, result.model_dump())
    return result


@router.get("/evaluate/{call_id}", response_model=EvaluationResult)
async def get_evaluation(call_id: str):
    """평가 결과 조회"""
    result = await storage.get("evaluations", call_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"평가 결과 없음: {call_id}")
    return result


@router.post("/evaluate/batch")
async def evaluate_batch(stt_inputs: list[STTInput]):
    """일괄 평가 (다건)"""
    results = []
    for stt_input in stt_inputs:
        data = preprocess(stt_input)
        nlp_results = run_nlp_evaluation(data)
        is_fail = nlp_results.get("6.1_profanity", {}).get("is_fail", False)

        llm_results = {}
        if not is_fail:
            llm_results = await llm_engine.evaluate(
                data, context=stt_input.external_data
            )

        result = aggregate(
            call_id=stt_input.call_id,
            channel=stt_input.channel,
            nlp_results=nlp_results,
            llm_results=llm_results,
        )
        await storage.put("evaluations", stt_input.call_id, result.model_dump())
        results.append(result)

    return results
