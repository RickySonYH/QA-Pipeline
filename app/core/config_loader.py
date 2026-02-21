from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic_settings import BaseSettings

CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "config"


class Settings(BaseSettings):
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    llm_max_concurrency: int = 5
    llm_max_retries: int = 3
    llm_timeout: int = 30
    log_level: str = "INFO"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()


def _load_yaml(filename: str) -> dict:
    filepath = CONFIG_DIR / filename
    with open(filepath, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache()
def load_scoring_config() -> dict:
    return _load_yaml("scoring_config.yaml")


@lru_cache()
def load_nlp_dictionaries() -> dict:
    return _load_yaml("nlp_dictionaries.yaml")


def get_thresholds() -> Dict[str, float]:
    cfg = load_scoring_config()
    return cfg.get("thresholds", {})


def get_threshold(key: str) -> float:
    return get_thresholds()[key]


def get_items_for_channel(channel: str) -> List[dict]:
    """채널에 활성화된 평가 항목만 반환"""
    cfg = load_scoring_config()
    result: List[dict] = []
    for cat_name, cat_data in cfg.get("categories", {}).items():
        for item in cat_data.get("items", []):
            channels = item.get("channels", ["call", "chat", "board"])
            if channel in channels:
                result.append({**item, "category": cat_name})
    return result


def get_items_by_method(method: str, channel: str = "call") -> List[dict]:
    """평가 방법(nlp/llm/manual)과 채널로 필터링"""
    return [
        it for it in get_items_for_channel(channel) if it.get("method") == method
    ]


def get_all_scoring_items() -> List[dict]:
    """전체 평가 항목 반환"""
    cfg = load_scoring_config()
    result: List[dict] = []
    for cat_name, cat_data in cfg.get("categories", {}).items():
        for item in cat_data.get("items", []):
            result.append({**item, "category": cat_name})
    return result


def get_dictionary(dict_name: str) -> Any:
    """NLP 사전에서 특정 키 조회"""
    dicts = load_nlp_dictionaries()
    return dicts.get(dict_name)


def get_greeting_script(service_id: str = "musinsa") -> Optional[dict]:
    dicts = load_nlp_dictionaries()
    return dicts.get("greeting_scripts", {}).get(service_id)
