"""LLM API 호출 모듈

OpenAI API를 비동기 병렬로 호출하여 각 평가 항목에 대한 LLM 판정 결과를 수집한다.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from openai import AsyncOpenAI

from app.core.config_loader import get_settings

logger = logging.getLogger(__name__)


class LLMCaller:

    def __init__(self):
        settings = get_settings()
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        self._model = settings.openai_model
        self._max_retries = settings.llm_max_retries
        self._timeout = settings.llm_timeout
        self._semaphore = asyncio.Semaphore(settings.llm_max_concurrency)

    async def call_single(self, item_id: str, prompt: str) -> Dict[str, Any]:
        """단일 항목 LLM 호출 + JSON 파싱"""
        async with self._semaphore:
            for attempt in range(1, self._max_retries + 1):
                try:
                    response = await self._client.chat.completions.create(
                        model=self._model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,
                        timeout=self._timeout,
                    )
                    raw = response.choices[0].message.content.strip()
                    return self._parse_json(raw, item_id)
                except json.JSONDecodeError:
                    logger.warning(
                        "JSON 파싱 실패 (%s, 시도 %d/%d)",
                        item_id, attempt, self._max_retries,
                    )
                    if attempt == self._max_retries:
                        return {"score": 0, "error": "JSON 파싱 실패", "raw": raw}
                except Exception as e:
                    logger.error(
                        "LLM 호출 실패 (%s, 시도 %d/%d): %s",
                        item_id, attempt, self._max_retries, str(e),
                    )
                    if attempt == self._max_retries:
                        return {"score": 0, "error": str(e)}

        return {"score": 0, "error": "max retries exceeded"}

    async def call_batch(
        self, items: List[Tuple[str, str]]
    ) -> Dict[str, Dict[str, Any]]:
        """여러 항목 병렬 호출

        Args:
            items: [(item_id, prompt), ...]
        Returns:
            {item_id: result_dict, ...}
        """
        tasks = [self.call_single(item_id, prompt) for item_id, prompt in items]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        output: Dict[str, Dict[str, Any]] = {}
        for (item_id, _), result in zip(items, results):
            if isinstance(result, Exception):
                output[item_id] = {"score": 0, "error": str(result)}
            else:
                output[item_id] = result

        return output

    @staticmethod
    def _parse_json(raw: str, item_id: str) -> dict:
        """LLM 응답에서 JSON 추출"""
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()

        return json.loads(cleaned)
