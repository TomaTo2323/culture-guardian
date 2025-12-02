# backend/model/rag_search_engine/config.py

import os
from pathlib import Path

# 현재 파일을 기준으로 루트 계산
CURRENT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = CURRENT_DIR.parent.parent  # backend/
DATA_DIR = BACKEND_DIR / "data"

CONFIG = {
    # 🔑 임베딩 모델 (OpenAI)
    "embedding_model": os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),

    # 📁 RAG 저장소 위치 (벡터 DB가 들어있는 곳)
    "rag_repository_path": str(DATA_DIR / "rag_repository"),

    # 📁 원천 데이터(JSON) 위치
    "raw_json_dir": str(DATA_DIR / "raw_json"),

    # 📁 관계 DB 위치 (답변 컨텍스트로 사용)
    "relation_db_path": str(DATA_DIR / "relation_db" / "relation_db.csv"),

    # 📄 메타/보조 파일 이름 (rag_repository 안에 있어야 함)
    "faiss_index_file": "vectors.faiss",
    "metadata_file": "vectors.pkl",
    "manifest_file": "manifest.json",
    "alias_file": "alias_map.json",

    # 🔍 검색 파라미터
    "top_k": 5,
    "similarity_weight": 0.8,
    "country_match_weight": 0.2,

    # 📦 백업 디렉터리
    "backup_dir": str(DATA_DIR / "rag_repository" / "backup"),

    # ✅ 관계 DB를 항상 답변 맥락에 포함시킬지 여부
    "use_relation_db": True,
    "relation_as_context": True,
}