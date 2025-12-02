import pandas as pd
import os

DATA_PATH = os.path.join("data", "relation_db", "relation_db.csv")

def add_relation(user, target, relation, txt):
    """새 CSV 구조(user, target, relation, txt)에 맞게 단일 관계 추가"""
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        df = pd.DataFrame(columns=["user", "target", "relation", "txt"])

    new_row = {"user": user, "target": target, "relation": relation, "txt": txt}
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    # 중복 방지 (마지막 추가된 항목 우선)
    df.drop_duplicates(subset=["user", "target"], keep="last", inplace=True)
    df.to_csv(DATA_PATH, index=False, encoding="utf-8-sig")

    print(f"[+] Added relation: {user} ↔ {target}")
