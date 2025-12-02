import os
import pandas as pd
import chardet

# 🔧 경로 설정
SRC = "C:/Users/catholic/Downloads/CULTURE_GUARDIAN/CULTURE_GUARDIAN/data/processed/intent_dataset_final.csv"
OUT = "data/processed/intent_dataset_clean.csv"

# 1️⃣ 인코딩 자동 감지
with open(SRC, "rb") as f:
    raw = f.read()
    enc = chardet.detect(raw)["encoding"]
print(f"Detected encoding: {enc}")

# 2️⃣ 파일 읽기
df = pd.read_csv(SRC, encoding=enc, on_bad_lines="skip")

# 3️⃣ 컬럼 이름 정리
expected_cols = ["text", "label", "intent"]
if list(df.columns) != expected_cols:
    print(f"Original columns: {df.columns.tolist()}")
    # 열 이름이 틀렸을 경우 자동으로 교정
    df.columns = expected_cols[:len(df.columns)]
    print(f"→ Renamed columns: {df.columns.tolist()}")

# 4️⃣ 결측값 / 공백 제거
df = df.dropna(subset=["text", "label"])
df["text"] = df["text"].astype(str).str.strip()
df["intent"] = df["intent"].astype(str).str.strip()

# 5️⃣ label이 숫자인지 확인
df["label"] = df["label"].astype(str).str.extract("(\d+)").fillna(0).astype(int)

# 6️⃣ 저장 (UTF-8-SIG로)
os.makedirs("data/processed", exist_ok=True)
df.to_csv(OUT, index=False, encoding="utf-8-sig")

print(f"\n✅ 전처리 완료: {OUT}")
print(f"행 수: {len(df)}")
print(df.head())