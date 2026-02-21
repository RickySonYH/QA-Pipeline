"""JSON 파일 기반 저장소

MVP용 경량 저장소. collection별로 하나의 JSON 파일에 key-value로 저장.
DB 도입 시 BaseStorage 인터페이스만 맞추면 교체 가능.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.storage.base import BaseStorage

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


class JsonStorage(BaseStorage):

    def __init__(self, data_dir: Path | str = DEFAULT_DATA_DIR):
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)

    def _filepath(self, collection: str) -> Path:
        return self._data_dir / f"{collection}.json"

    def _load(self, collection: str) -> Dict[str, Any]:
        fp = self._filepath(collection)
        if not fp.exists():
            return {}
        with open(fp, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, collection: str, data: Dict[str, Any]) -> None:
        fp = self._filepath(collection)
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    async def get(self, collection: str, key: str) -> Optional[Dict]:
        store = self._load(collection)
        return store.get(key)

    async def list(self, collection: str) -> List[Dict]:
        store = self._load(collection)
        return list(store.values())

    async def put(self, collection: str, key: str, data: Dict) -> None:
        store = self._load(collection)
        store[key] = data
        self._save(collection, store)

    async def delete(self, collection: str, key: str) -> bool:
        store = self._load(collection)
        if key in store:
            del store[key]
            self._save(collection, store)
            return True
        return False

    async def list_keys(self, collection: str) -> List[str]:
        store = self._load(collection)
        return list(store.keys())
