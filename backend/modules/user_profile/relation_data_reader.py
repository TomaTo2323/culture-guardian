# modules/user_profile/relation_data_reader.py
import pandas as pd
import re

DATA_PATH = "data/relation_db/relation_db.csv"

def normalize(text: str) -> str:
    """
    문자열 정규화:
    - 공백, 쉼표 제거
    - 소문자 변환
    - 괄호·특수문자 제거
    """
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"[(),]", "", text)      # 괄호, 쉼표 제거
    text = re.sub(r"\s+", "", text)        # 모든 공백 제거
    return text.lower().strip()


def get_relation(user: str, target: str):
    """CSV에서 user와 target이 부분적으로 일치하는 관계 검색"""
    df = pd.read_csv(DATA_PATH)

    # 정규화 컬럼 추가
    df["user_norm"] = df["user"].apply(normalize)
    df["target_norm"] = df["target"].apply(normalize)

    user_norm = normalize(user)
    target_norm = normalize(target)

    # 부분 일치 검색 (대소문자 무시)
    mask = df["user_norm"].str.contains(user_norm, case=False, na=False) & \
           df["target_norm"].str.contains(target_norm, case=False, na=False)

    match = df[mask]
    return match.to_dict("records") if not match.empty else None


def check_sensitivity(user: str, target: str):
    """두 집단 간 관계 설명(txt)을 반환하고 민감도 판별"""
    relation = get_relation(user, target)
    if not relation:
        print(f"[ℹ️] {user} ↔ {target}: 등록된 관계 없음 → 자유 응답 가능")
        return {"scope": "free", "txt": None}

    # 여러 개 일치하면 가장 첫 번째 관계만 표시
    info = relation[0]
    print(f"🔍 관계 확인: {user} ↔ {target}")
    print(f"   관계유형: {info.get('relation')}")
    print(f"   설명: {info.get('txt')}")
    return {"scope": "sensitive", "txt": info.get("txt")}
