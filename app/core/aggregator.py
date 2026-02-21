"""점수 집계 모듈

NLP / LLM / 수동 평가 결과를 합산하여 최종 EvaluationResult를 생성한다.
FAIL 조건 우선 체크 → 항목별 합산 → 카테고리별 분류.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

from app.core.config_loader import get_all_scoring_items, get_items_for_channel
from app.schemas.evaluation_result import (
    EvaluationResult,
    FailFlag,
    ItemScore,
)
from app.schemas.manual_input import ManualEvaluationInput
from app.schemas.stt_input import ChannelType


MANUAL_ITEM_IDS = {"6.2_sigh", "7.8_tone", "8.3_excessive_privacy"}
FAIL_ITEM_IDS = {"6.1_profanity", "6.2_sigh", "8.3_excessive_privacy"}


def aggregate(
    call_id: str,
    channel: ChannelType,
    nlp_results: Dict[str, dict],
    llm_results: Dict[str, dict],
    manual_results: Optional[ManualEvaluationInput] = None,
) -> EvaluationResult:
    """자동 + 수동 결과를 합산하여 최종 결과 생성"""

    now = datetime.now(timezone.utc).isoformat()
    active_items = get_items_for_channel(channel.value)
    active_ids = {it["id"] for it in active_items}
    item_config_map = {it["id"]: it for it in active_items}

    fail_flags: List[FailFlag] = []
    item_scores: List[ItemScore] = []
    pending_manual: List[str] = []

    # FAIL 체크: NLP 욕설
    prof = nlp_results.get("6.1_profanity", {})
    if prof.get("is_fail"):
        fail_flags.append(FailFlag(
            fail_type="profanity",
            evidence=prof.get("evidence", "금지어 검출"),
            detected_by="nlp",
        ))

    # 수동 FAIL 체크
    if manual_results:
        for mi in manual_results.items:
            if mi.is_fail:
                fail_flags.append(FailFlag(
                    fail_type=mi.item_id,
                    evidence=mi.comment or "",
                    detected_by="manual",
                ))

    if fail_flags:
        return _build_fail_result(call_id, channel, now, fail_flags, active_items)

    # 항목별 점수 수집
    for cfg in active_items:
        item_id = cfg["id"]
        method = cfg.get("method", "")

        if item_id in MANUAL_ITEM_IDS and not manual_results:
            pending_manual.append(item_id)
            continue

        if method == "nlp":
            result = nlp_results.get(item_id, {})
        elif method == "llm":
            result = llm_results.get(item_id, {})
        elif method == "manual" and manual_results:
            result = _find_manual_item(manual_results, item_id)
        else:
            continue

        item_scores.append(_to_item_score(cfg, result))

    quality = sum(s.final_score for s in item_scores if s.category == "응대품질")
    content = sum(s.final_score for s in item_scores if s.category == "응대내용")
    service = sum(s.final_score for s in item_scores if s.category == "서비스")
    total = quality + content + service

    auto_items = [s for s in item_scores if s.eval_method != "manual"]
    auto_score = sum(s.final_score for s in auto_items)
    auto_max = sum(s.max_score for s in auto_items)

    return EvaluationResult(
        call_id=call_id,
        channel=channel,
        evaluated_at=now,
        is_fail=False,
        fail_flags=[],
        quality_score=quality,
        content_score=content,
        service_score=service,
        total_score=min(total, 100.0),
        item_scores=item_scores,
        pending_manual=pending_manual,
        auto_score=auto_score,
        auto_max=auto_max,
    )


def _build_fail_result(
    call_id: str,
    channel: ChannelType,
    evaluated_at: str,
    fail_flags: List[FailFlag],
    active_items: List[dict],
) -> EvaluationResult:
    """FAIL 발생 시 전 항목 0점 결과 생성"""
    item_scores = []
    for cfg in active_items:
        item_scores.append(ItemScore(
            item_id=cfg["id"],
            item_name=cfg["name"],
            category=cfg["category"],
            max_score=cfg.get("max_score", 0),
            deduction=-cfg.get("max_score", 0),
            final_score=0.0,
            eval_method=cfg.get("method", ""),
            grade="fail",
            evidence=["FAIL 조건 발생으로 전 항목 0점"],
        ))

    return EvaluationResult(
        call_id=call_id,
        channel=channel,
        evaluated_at=evaluated_at,
        is_fail=True,
        fail_flags=fail_flags,
        quality_score=0.0,
        content_score=0.0,
        service_score=0.0,
        total_score=0.0,
        item_scores=item_scores,
        pending_manual=[],
        auto_score=0.0,
        auto_max=0.0,
    )


def _to_item_score(cfg: dict, result: dict) -> ItemScore:
    """설정 + 엔진 결과 → ItemScore 변환"""
    max_score = cfg.get("max_score", 0)
    deduction = result.get("deduction", 0.0)
    final = max(max_score + deduction, 0.0)

    if deduction == 0:
        grade = "pass"
    elif abs(deduction) >= max_score:
        grade = "major"
    else:
        grade = "minor"

    return ItemScore(
        item_id=cfg["id"],
        item_name=cfg["name"],
        category=cfg["category"],
        max_score=max_score,
        deduction=deduction,
        final_score=final,
        eval_method=cfg.get("method", ""),
        grade=grade,
        evidence=result.get("evidence", []),
        details=result.get("details"),
    )


def _find_manual_item(manual: ManualEvaluationInput, item_id: str) -> dict:
    for mi in manual.items:
        if mi.item_id == item_id:
            return {
                "deduction": mi.score - _get_max_for_item(item_id),
                "evidence": [mi.comment] if mi.comment else [],
            }
    return {"deduction": 0.0, "evidence": []}


def _get_max_for_item(item_id: str) -> float:
    for it in get_all_scoring_items():
        if it["id"] == item_id:
            return it.get("max_score", 0)
    return 0.0
