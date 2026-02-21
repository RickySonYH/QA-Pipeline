"""프롬프트 관리 모듈

항목별 프롬프트 템플릿을 로드하고 STT 텍스트를 삽입하여 최종 프롬프트를 빌드한다.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent / "config" / "llm_prompts"

ITEM_TO_PROMPT: Dict[str, str] = {
    "3.0_empathy": "empathy.txt",
    "7.2_customer_oriented": "customer_oriented.txt",
    "7.4_professional_speech": "professional_speech.txt",
    "7.5_proactiveness": "proactiveness.txt",
    "7.6_convenience": "convenience.txt",
    "8.1_privacy_notice": "privacy_notice.txt",
    "9.0_accuracy": "accuracy.txt",
    "10.1_problem_solving": "problem_solving.txt",
    "10.2_easy_explanation": "easy_explanation.txt",
    "10.3_active_response": "active_response.txt",
}


class PromptManager:

    def __init__(self, prompts_dir: Path | str = PROMPTS_DIR):
        self._prompts_dir = Path(prompts_dir)
        self._cache: Dict[str, str] = {}

    def _load_template(self, item_id: str) -> str:
        if item_id in self._cache:
            return self._cache[item_id]

        filename = ITEM_TO_PROMPT.get(item_id)
        if not filename:
            raise ValueError(f"프롬프트 매핑 없음: {item_id}")

        filepath = self._prompts_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"프롬프트 파일 없음: {filepath}")

        content = filepath.read_text(encoding="utf-8")
        self._cache[item_id] = content
        return content

    def build(
        self,
        item_id: str,
        stt_text: str,
        context: Optional[dict] = None,
    ) -> str:
        """item_id에 해당하는 프롬프트에 STT 텍스트를 삽입"""
        template = self._load_template(item_id)
        prompt = template.replace("{CALL_STT}", stt_text)

        if context and "{CONTEXT}" in prompt:
            prompt = prompt.replace(
                "{CONTEXT}", json.dumps(context, ensure_ascii=False)
            )

        return prompt

    def list_available(self) -> list[str]:
        return list(ITEM_TO_PROMPT.keys())

    def reload(self) -> None:
        """캐시 클리어 (프롬프트 수정 후 즉시 반영)"""
        self._cache.clear()
