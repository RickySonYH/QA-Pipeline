"""추상 저장소 인터페이스

MVP에서는 JSON 파일 저장, 추후 DB 마이그레이션 시 동일 인터페이스 유지.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseStorage(ABC):

    @abstractmethod
    async def get(self, collection: str, key: str) -> Optional[Dict]:
        ...

    @abstractmethod
    async def list(self, collection: str) -> List[Dict]:
        ...

    @abstractmethod
    async def put(self, collection: str, key: str, data: Dict) -> None:
        ...

    @abstractmethod
    async def delete(self, collection: str, key: str) -> bool:
        ...

    @abstractmethod
    async def list_keys(self, collection: str) -> List[str]:
        ...
