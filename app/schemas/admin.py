from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 키워드 사전 관리
# ---------------------------------------------------------------------------


class DictionaryEntry(BaseModel):
    entry_id: str = ""
    dict_id: str
    category: Optional[str] = None
    keyword: str
    match_type: str = Field(
        default="contains",
        description="exact | contains | regex | and_combination",
    )
    sub_keywords: Optional[List[str]] = Field(
        default=None,
        description='AND 조합 시 서브 키워드 ("네" & "감사")',
    )
    is_active: bool = True
    created_at: str = ""
    updated_at: str = ""
    created_by: str = ""


class Dictionary(BaseModel):
    dict_id: str
    name: str
    description: str = ""
    entries: List[DictionaryEntry] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 임계값 관리
# ---------------------------------------------------------------------------


class ThresholdSetting(BaseModel):
    threshold_id: str
    name: str
    value: float
    unit: str = "seconds"  # "seconds" | "count"
    min_value: float = 0.0
    max_value: float = 999.0
    related_rule: str
    description: str = ""
    updated_at: str = ""
    updated_by: str = ""


# ---------------------------------------------------------------------------
# 인사 스크립트 관리
# ---------------------------------------------------------------------------


class ScriptTemplate(BaseModel):
    script_id: str
    service_id: str
    name: str
    full_text: str
    required_keywords: List[str] = Field(default_factory=list)
    keyword_match_type: str = "all"  # "all" | "any"
    is_active: bool = True
    updated_at: str = ""
    updated_by: str = ""


# ---------------------------------------------------------------------------
# 배점/감점 관리
# ---------------------------------------------------------------------------


class ScoringItemConfig(BaseModel):
    item_id: str
    name: str
    category: str  # "응대품질" | "응대내용" | "서비스"
    max_score: float
    deduction_levels: List[float] = Field(default_factory=list)
    eval_method: str  # "nlp" | "llm" | "manual"
    is_fail_item: bool = False
    is_active: bool = True
    is_conditional: bool = False
    active_channels: List[str] = Field(
        default_factory=lambda: ["call", "chat", "board"]
    )
    requires_external: bool = False
    version: str = ""
    updated_at: str = ""
    updated_by: str = ""


# ---------------------------------------------------------------------------
# 서비스 프로필 관리
# ---------------------------------------------------------------------------


class ServiceProfile(BaseModel):
    service_id: str
    service_name: str
    is_active: bool = True
    scripts: Dict[str, ScriptTemplate] = Field(default_factory=dict)
    scoring_overrides: Dict[str, float] = Field(default_factory=dict)
    dictionary_overrides: Dict[str, List[str]] = Field(default_factory=dict)
    threshold_overrides: Dict[str, float] = Field(default_factory=dict)
    channel_config: Dict[str, List[str]] = Field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


# ---------------------------------------------------------------------------
# LLM 프롬프트 버전 관리
# ---------------------------------------------------------------------------


class PromptVersion(BaseModel):
    prompt_id: str
    version: int = 1
    item_id: str
    content: str
    is_active: bool = True
    test_results: Optional[dict] = None
    created_at: str = ""
    created_by: str = ""
    changelog: str = ""


# ---------------------------------------------------------------------------
# FAQ / 매뉴얼 관리
# ---------------------------------------------------------------------------


class FAQEntry(BaseModel):
    faq_id: str = ""
    service_id: str = "musinsa"
    category: str = ""
    question: str
    answer: str
    keywords: List[str] = Field(default_factory=list)
    is_active: bool = True
    updated_at: str = ""


class ManualEntry(BaseModel):
    manual_id: str = ""
    service_id: str = "musinsa"
    title: str
    content: str
    category: str = ""
    is_active: bool = True
    updated_at: str = ""


# ---------------------------------------------------------------------------
# 예외 규정 관리
# ---------------------------------------------------------------------------


class ExceptionRule(BaseModel):
    rule_id: str
    name: str
    description: str = ""
    condition_type: str = "custom"  # "system_error" | "emergency" | "special_policy" | "custom"
    is_auto_detect: bool = False
    detection_keywords: Optional[List[str]] = None
    is_active: bool = True
    affected_items: List[str] = Field(default_factory=lambda: ["all"])
