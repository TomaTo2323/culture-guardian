# backend/model/rag_search_engine/vector_loader.py

"""
Chroma + OpenAIEmbeddings 를 이용해
backend/data/rag_repository/ 에 저장된 벡터 DB를 불러온다.
또한 같은 폴더 안의 manifest.json, alias_map.json, vectors.pkl 을 함께 로드하고
관계 민감도 CSV(relation_db.csv)는 backend/data/relation_db/ 에서 항상 읽는다.
"""

import os
import pickle
import pandas as pd
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from .config import CONFIG
from .utils import load_json, debug_print, ensure_dir

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

# .env 에서 OPENAI_API_KEY, EMBEDDING_MODEL 등을 읽는다.
load_dotenv()


def load_vectorstore():
    """
    ✅ Chroma 벡터스토어 로드
    - persist_directory: backend/data/rag_repository
    - embedding_model: config.py 지정
    """
    repo_path = CONFIG["rag_repository_path"]
    ensure_dir(repo_path)

    embeddings = OpenAIEmbeddings(model=CONFIG["embedding_model"])
    vectorstore = Chroma(
        persist_directory=repo_path,
        embedding_function=embeddings,
    )

    debug_print(f"Chroma vectorstore loaded from: {repo_path}")
    return vectorstore


def load_metadata():
    """
    ✅ rag_repository 안의 보조 파일 로드
    - vectors.pkl (없으면 자동 스킵)
    - manifest.json
    - alias_map.json
    - relation_db.csv (항상 시도)
    """
    repo_path = CONFIG["rag_repository_path"]

    # 1️⃣ 메타데이터 로드 (pkl은 선택사항)
    metadata_path = os.path.join(repo_path, CONFIG["metadata_file"])
    metadata = {}
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "rb") as f:
                metadata = pickle.load(f)
            debug_print(f"metadata_file({CONFIG['metadata_file']}) 로드 완료")
        except Exception as e:
            debug_print(f"⚠️ metadata_file 로드 실패: {e}")
    else:
        debug_print("metadata_file(vectors.pkl)이 없어도 계속 진행합니다.")

    # 2️⃣ JSON 파일들 로드
    manifest = load_json(os.path.join(repo_path, CONFIG["manifest_file"]), default={})
    alias_map = load_json(os.path.join(repo_path, CONFIG["alias_file"]), default={})

    # 3️⃣ 관계 CSV 로드 (활성화)
    relation_df = None
    relation_path = CONFIG.get("relation_db_path")
    if CONFIG.get("use_relation_db", False) and os.path.exists(relation_path):
        try:
            relation_df = pd.read_csv(relation_path)
            debug_print(f"relation_db.csv 로드 완료 ({len(relation_df)}행)")
        except Exception as e:
            debug_print(f"⚠️ relation_db.csv 로드 실패: {e}")
    else:
        debug_print("relation_db.csv 사용 비활성화")

    return metadata, manifest, alias_map, relation_df