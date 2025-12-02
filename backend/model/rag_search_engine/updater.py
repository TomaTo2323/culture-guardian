# backend/model/rag_search_engine/updater.py

"""
새로운 RAG JSON이 들어왔을 때
- 기존 인덱스를 backup/ 으로 복사
- 새 문서를 임베딩해서 Chroma에 추가
- manifest.json 및 vectors.pkl 갱신

또는 raw_json 디렉터리를 통째로 읽어 전체 인덱스를 재빌드할 수 있다.

사용법:
    # 단일 JSON 추가(증분)
    python -m backend.model.rag_search_engine.updater path/to/new_data.json

    # 디렉터리 전체 재빌드(인덱스 새로 생성)
    python -m backend.model.rag_search_engine.updater --rebuild
"""

import os
import sys
import json
import shutil
import pickle
from datetime import datetime
from glob import glob

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
print("✅ sys.path updated:", sys.path[:3])

from backend.model.rag_search_engine.config import CONFIG
from backend.model.rag_search_engine.utils import ensure_dir, load_json, save_json, debug_print

load_dotenv()


def _backup_repository():
    """기존 rag_repository 전체를 backup/ 아래에 타임스탬프 폴더로 백업"""
    repo = CONFIG["rag_repository_path"]
    backup_root = CONFIG["backup_dir"]
    ensure_dir(backup_root)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(backup_root, f"backup_{ts}")

    # 백업할 내용이 없으면 스킵
    if not os.path.isdir(repo) or not os.listdir(repo):
        ensure_dir(backup_path)
        debug_print("백업 대상이 없어 빈 백업 폴더만 생성했습니다.")
        return ts

    def _ignore_backup(dir_path, names):
        if os.path.abspath(dir_path) == os.path.abspath(repo):
            return {"backup"}
        return set()

    shutil.copytree(repo, backup_path, dirs_exist_ok=False, ignore=_ignore_backup)
    debug_print(f"OK 기존 인덱스를 백업했습니다: {backup_path}")
    return ts


def _add_documents_to_chroma(docs):
    """주어진 LangChain Document 리스트를 기존 Chroma에 추가"""
    repo = CONFIG["rag_repository_path"]
    embeddings = OpenAIEmbeddings(model=CONFIG["embedding_model"])
    vectorstore = Chroma(persist_directory=repo, embedding_function=embeddings)
    _add_in_batches(vectorstore, docs)
    debug_print("OK 새 문서를 Chroma 인덱스에 추가했습니다.")


def _recreate_empty_repository():
    """기존 인덱스 폴더를 제거하고 빈 저장소를 만든다."""
    repo = CONFIG["rag_repository_path"]
    if os.path.isdir(repo) and os.listdir(repo):
        _backup_repository()
    if os.path.exists(repo):
        shutil.rmtree(repo, ignore_errors=True)
    ensure_dir(repo)

    manifest_path = os.path.join(repo, CONFIG["manifest_file"])
    if not os.path.exists(manifest_path):
        save_json(manifest_path, {"last_updated": None, "last_source_file": None})


def update_from_json(json_path: str):
    """JSON 파일 하나를 받아서 RAG 인덱스를 갱신한다."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"새 RAG JSON을 찾을 수 없습니다: {json_path}")

    ts = _backup_repository()

    with open(json_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    docs = []
    default_country = os.path.splitext(os.path.basename(json_path))[0]
    for item in raw_data:
        if isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            meta = {"country": default_country, "topic": None, "source": os.path.basename(json_path)}
            docs.append(Document(page_content=text, metadata=meta))
        elif isinstance(item, dict):
            text = item.get("text") or item.get("content") or item.get("body") or ""
            if not text:
                continue
            meta = {
                "country": item.get("country") or default_country,
                "topic": item.get("topic"),
                "source": item.get("source") or os.path.basename(json_path),
            }
            docs.append(Document(page_content=text, metadata=meta))

    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    _add_documents_to_chroma(chunks)

    # ✅ vectors.pkl 업데이트
    repo = CONFIG["rag_repository_path"]
    metadata_path = os.path.join(repo, CONFIG["metadata_file"])
    meta_dict = {i: {"country": c.metadata.get("country"), "source": c.metadata.get("source")} for i, c in enumerate(chunks)}
    with open(metadata_path, "wb") as f:
        pickle.dump(meta_dict, f)
    debug_print(f"OK vectors.pkl 저장 완료 ({len(chunks)}개 청크)")

    # manifest 갱신
    manifest_path = os.path.join(repo, CONFIG["manifest_file"])
    manifest = load_json(manifest_path, default={})
    manifest["last_updated"] = ts
    manifest["last_source_file"] = os.path.basename(json_path)
    save_json(manifest_path, manifest)
    debug_print("OK manifest.json 갱신 완료")


def rebuild_from_directory(raw_dir: str | None = None):
    """raw_json 디렉터리 전체를 읽어 인덱스를 재빌드한다."""
    if raw_dir is None:
        raw_dir = CONFIG.get("raw_json_dir")
    if not raw_dir or not os.path.isdir(raw_dir):
        raise FileNotFoundError(f"raw_json 디렉터리를 찾을 수 없습니다: {raw_dir}")

    json_files = sorted(glob(os.path.join(raw_dir, "*.json")))
    if not json_files:
        raise FileNotFoundError(f"{raw_dir} 에 JSON 파일이 없습니다.")

    debug_print(f"총 {len(json_files)}개 JSON을 이용해 전체 재빌드합니다.")

    _recreate_empty_repository()

    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=100)
    all_chunks = []

    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            try:
                raw_data = json.load(f)
            except json.JSONDecodeError as e:
                debug_print(f"⚠️ JSON 파싱 실패: {jf} - {e}")
                continue

        docs = []
        default_country = os.path.splitext(os.path.basename(jf))[0]
        for item in raw_data:
            if isinstance(item, str):
                text = item.strip()
                if not text:
                    continue
                meta = {"country": default_country, "topic": None, "source": os.path.basename(jf)}
                docs.append(Document(page_content=text, metadata=meta))
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content") or item.get("body") or ""
                if not text:
                    continue
                meta = {
                    "country": item.get("country") or default_country,
                    "topic": item.get("topic"),
                    "source": item.get("source") or os.path.basename(jf),
                }
                docs.append(Document(page_content=text, metadata=meta))

        chunks = splitter.split_documents(docs)
        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError("추출된 문서 청크가 없습니다.")

    repo = CONFIG["rag_repository_path"]
    embeddings = OpenAIEmbeddings(model=CONFIG["embedding_model"])
    vectorstore = Chroma(persist_directory=repo, embedding_function=embeddings)
    _add_in_batches(vectorstore, all_chunks)

    # ✅ vectors.pkl 자동 생성
    metadata_path = os.path.join(repo, CONFIG["metadata_file"])
    meta_dict = {i: {"country": c.metadata.get("country"), "source": c.metadata.get("source")} for i, c in enumerate(all_chunks)}
    with open(metadata_path, "wb") as f:
        pickle.dump(meta_dict, f)
    debug_print(f"OK vectors.pkl 저장 완료 ({len(all_chunks)}개 청크)")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest_path = os.path.join(repo, CONFIG["manifest_file"])
    manifest = load_json(manifest_path, default={})
    manifest["last_updated"] = ts
    manifest["last_source_file"] = os.path.basename(raw_dir)
    manifest["num_files"] = len(json_files)
    manifest["num_chunks"] = len(all_chunks)
    save_json(manifest_path, manifest)
    debug_print("OK 전체 재빌드 완료")


def _add_in_batches(vectorstore, docs, batch_size: int = 2000):
    """Chroma add_documents를 배치로 나눠 안전하게 수행."""
    total = len(docs)
    if total == 0:
        return
    start = 0
    while start < total:
        end = min(start + batch_size, total)
        vectorstore.add_documents(docs[start:end])
        start = end


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--rebuild":
        target_dir = sys.argv[2] if len(sys.argv) >= 3 else None
        rebuild_from_directory(target_dir)
    elif len(sys.argv) >= 2:
        update_from_json(sys.argv[1])
    else:
        rebuild_from_directory(None)