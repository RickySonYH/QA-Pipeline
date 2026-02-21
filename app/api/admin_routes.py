"""Admin Config API 라우트

사전/임계값/스크립트/배점/프롬프트/FAQ/예외 규정의 CRUD 엔드포인트.
"""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, HTTPException

from app.core.config_loader import (
    get_all_scoring_items,
    get_thresholds,
    load_nlp_dictionaries,
    load_scoring_config,
)
from app.storage.json_storage import JsonStorage

router = APIRouter(tags=["admin"])
storage = JsonStorage()


# ---------------------------------------------------------------------------
# 설정 조회 (읽기 전용 - YAML 기반)
# ---------------------------------------------------------------------------


@router.get("/config/scoring")
async def get_scoring_config():
    """현재 채점 설정 조회"""
    return load_scoring_config()


@router.get("/config/dictionaries")
async def get_dictionaries():
    """NLP 사전 조회"""
    return load_nlp_dictionaries()


@router.get("/config/thresholds")
async def get_threshold_settings():
    """임계값 설정 조회"""
    return get_thresholds()


@router.get("/config/items")
async def get_all_items():
    """전체 평가 항목 조회"""
    return get_all_scoring_items()


# ---------------------------------------------------------------------------
# 사전 관리 (JSON Storage CRUD)
# ---------------------------------------------------------------------------


@router.get("/dictionaries")
async def list_dictionaries():
    return await storage.list("dictionaries")


@router.get("/dictionaries/{dict_id}")
async def get_dictionary(dict_id: str):
    result = await storage.get("dictionaries", dict_id)
    if not result:
        raise HTTPException(404, f"사전 없음: {dict_id}")
    return result


@router.put("/dictionaries/{dict_id}")
async def update_dictionary(dict_id: str, data: dict):
    await storage.put("dictionaries", dict_id, data)
    return {"status": "updated", "dict_id": dict_id}


@router.delete("/dictionaries/{dict_id}")
async def delete_dictionary(dict_id: str):
    ok = await storage.delete("dictionaries", dict_id)
    if not ok:
        raise HTTPException(404, f"사전 없음: {dict_id}")
    return {"status": "deleted"}


# ---------------------------------------------------------------------------
# FAQ 관리
# ---------------------------------------------------------------------------


@router.get("/faq")
async def list_faq():
    return await storage.list("faq")


@router.post("/faq")
async def create_faq(data: dict):
    faq_id = data.get("faq_id", "")
    if not faq_id:
        raise HTTPException(400, "faq_id 필수")
    await storage.put("faq", faq_id, data)
    return {"status": "created", "faq_id": faq_id}


@router.put("/faq/{faq_id}")
async def update_faq(faq_id: str, data: dict):
    await storage.put("faq", faq_id, data)
    return {"status": "updated", "faq_id": faq_id}


@router.delete("/faq/{faq_id}")
async def delete_faq(faq_id: str):
    ok = await storage.delete("faq", faq_id)
    if not ok:
        raise HTTPException(404, f"FAQ 없음: {faq_id}")
    return {"status": "deleted"}


# ---------------------------------------------------------------------------
# 서비스 프로필 관리
# ---------------------------------------------------------------------------


@router.get("/services")
async def list_services():
    return await storage.list("services")


@router.post("/services")
async def create_service(data: dict):
    sid = data.get("service_id", "")
    if not sid:
        raise HTTPException(400, "service_id 필수")
    await storage.put("services", sid, data)
    return {"status": "created", "service_id": sid}


@router.get("/services/{service_id}")
async def get_service(service_id: str):
    result = await storage.get("services", service_id)
    if not result:
        raise HTTPException(404, f"서비스 없음: {service_id}")
    return result


@router.put("/services/{service_id}")
async def update_service(service_id: str, data: dict):
    await storage.put("services", service_id, data)
    return {"status": "updated", "service_id": service_id}


# ---------------------------------------------------------------------------
# 예외 규정 관리
# ---------------------------------------------------------------------------


@router.get("/exceptions")
async def list_exceptions():
    return await storage.list("exceptions")


@router.post("/exceptions")
async def create_exception(data: dict):
    rule_id = data.get("rule_id", "")
    if not rule_id:
        raise HTTPException(400, "rule_id 필수")
    await storage.put("exceptions", rule_id, data)
    return {"status": "created", "rule_id": rule_id}


@router.put("/exceptions/{rule_id}")
async def update_exception(rule_id: str, data: dict):
    await storage.put("exceptions", rule_id, data)
    return {"status": "updated", "rule_id": rule_id}


@router.delete("/exceptions/{rule_id}")
async def delete_exception(rule_id: str):
    ok = await storage.delete("exceptions", rule_id)
    if not ok:
        raise HTTPException(404, f"예외 규정 없음: {rule_id}")
    return {"status": "deleted"}
