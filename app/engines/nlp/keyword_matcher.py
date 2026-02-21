"""키워드 매칭 유틸리티

NLP 룰 엔진에서 공통으로 사용하는 키워드/패턴 매칭 도구.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence


def contains_keyword(text: str, keyword: str) -> bool:
    """텍스트에 키워드 포함 여부 (띄어쓰기 무시)"""
    normalized = text.replace(" ", "")
    kw_normalized = keyword.replace(" ", "")
    return kw_normalized in normalized


def contains_any(text: str, keywords: Sequence[str]) -> bool:
    """키워드 목록 중 하나라도 포함되면 True"""
    return any(contains_keyword(text, kw) for kw in keywords)


def contains_all(text: str, keywords: Sequence[str]) -> bool:
    """키워드 목록 전부 포함되면 True"""
    return all(contains_keyword(text, kw) for kw in keywords)


def match_and_pattern(text: str, keywords: List[str]) -> bool:
    """AND 조합 패턴 매칭 ("네" & "감사" 등)"""
    return contains_all(text, keywords)


def match_pattern_entry(text: str, entry: dict) -> bool:
    """사전 항목 하나에 대해 매칭 수행

    entry 형식:
      {"keywords": [...], "type": "and" | "single"}
    또는 단순 문자열
    """
    if isinstance(entry, str):
        return contains_keyword(text, entry)

    kw_list = entry.get("keywords", [])
    match_type = entry.get("type", "single")

    if match_type == "and":
        return contains_all(text, kw_list)
    return contains_any(text, kw_list)


def count_keyword_occurrences(text: str, keyword: str) -> int:
    """텍스트에서 키워드 등장 횟수 (띄어쓰기 무시)"""
    normalized = text.replace(" ", "")
    kw_normalized = keyword.replace(" ", "")
    if not kw_normalized:
        return 0
    count = 0
    start = 0
    while True:
        idx = normalized.find(kw_normalized, start)
        if idx == -1:
            break
        count += 1
        start = idx + len(kw_normalized)
    return count


def find_profanity(text: str, profanity_dict: dict) -> Optional[str]:
    """금지어 사전에서 매칭되는 첫 번째 단어 반환"""
    for _category, words in profanity_dict.items():
        if isinstance(words, list):
            for word in words:
                if contains_keyword(text, word):
                    return word
    return None
