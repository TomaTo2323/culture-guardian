# backend/model/rag_search_engine/utils.py

import os
import json
from pathlib import Path


def ensure_dir(path: str):
    """디렉터리가 없으면 만든다."""
    Path(path).mkdir(parents=True, exist_ok=True)


def load_json(path: str, default=None):
    """JSON 안전 로드"""
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, data: dict):
    """JSON 저장"""
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def normalize_country(name: str):
    """나라 이름 소문자/트림 정규화 (alias_map과 매칭용)"""
    if not name:
        return ""
    return name.strip().lower()


def debug_print(msg: str):
    """필요할 때만 출력하도록 추후 조정할 수 있는 디버그 프린터"""
    print(f"[RAG] {msg}")