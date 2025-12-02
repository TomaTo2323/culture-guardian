import pandas as pd
from sklearn.model_selection import train_test_split
import os

# 입력 및 출력 경로
SRC = "data/processed/intent_dataset_final.csv"
OUT_DIR = "data/splits"
os.makedirs(OUT_DIR, exist_ok=True)

# ✅ 인코딩 자동 감지 (UTF-8, CP949 모두 대응)
try:
    df = pd.read_csv(SRC, encoding="utf-8-sig")
except UnicodeDecodeError:
    df = pd.read_csv(SRC, encoding="cp949")

# ✅ 데이터 섞기 (shuffle)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# ✅ stratify 옵션으로 label 비율 유지 + 랜덤 분할
train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"],
    shuffle=True  # 명시적으로 섞기
)

valid_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42,
    stratify=temp_df["label"],
    shuffle=True
)

# ✅ CSV로 저장 (UTF-8)
train_df.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False, encoding="utf-8-sig")
valid_df.to_csv(os.path.join(OUT_DIR, "valid.csv"), index=False, encoding="utf-8-sig")
test_df.to_csv(os.path.join(OUT_DIR, "test.csv"), index=False, encoding="utf-8-sig")

print(f"✅ dataset split done.")
print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")

