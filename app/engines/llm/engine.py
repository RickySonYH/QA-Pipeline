"""LLM 평가 엔진 메인

전처리된 데이터를 받아 10개 LLM 항목을 비동기 병렬 호출하고 결과를 반환한다.
"""

from __future__ import annotations

from typing import Dict, Optional

from app.core.config_loader import get_items_by_method
from app.core.preprocessor import PreprocessedData
from app.engines.llm.llm_caller import LLMCaller
from app.engines.llm.prompt_manager import PromptManager
from app.engines.llm.response_parser import parse_llm_result


class LLMEngine:

    def __init__(self):
        self._prompt_manager = PromptManager()
        self._caller = LLMCaller()

    async def evaluate(
        self,
        data: PreprocessedData,
        context: Optional[dict] = None,
    ) -> Dict[str, dict]:
        """LLM 전체 평가 실행"""
        active_items = get_items_by_method("llm", data.channel.value)
        active_ids = [it["id"] for it in active_items]

        items_to_call = []
        for item_id in active_ids:
            try:
                prompt = self._prompt_manager.build(
                    item_id, data.full_stt_text, context
                )
                items_to_call.append((item_id, prompt))
            except (ValueError, FileNotFoundError) as e:
                pass

        if not items_to_call:
            return {}

        raw_results = await self._caller.call_batch(items_to_call)

        results: Dict[str, dict] = {}
        for item_id, raw in raw_results.items():
            results[item_id] = parse_llm_result(item_id, raw)

        return results
