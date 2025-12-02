# backend/model/rag_search_engine/__init__.py

"""
RAG Search Engine package

이 패키지는 아래 모듈로 구성됩니다.

- config.py              : 공통 설정값 (임베딩 모델명, 경로, 검색 파라미터)
- utils.py               : 경로, 정규화, 공통 함수
- vector_loader.py       : 벡터 DB(Chroma) + 메타데이터 + 관계 DB 로드
- priority_retriever.py  : 사용자 프로필 + 관계 민감도 기반 우선순위 검색
- updater.py             : 새로운 RAG 데이터 추가/갱신 및 백업

외부에서는 보통 priority_retriever.search_with_priority 를 호출해서 사용합니다.
"""

from .priority_retriever import search_with_priority  # 편의용 re-export

__all__ = ["search_with_priority"]



