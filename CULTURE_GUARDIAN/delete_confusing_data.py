import pandas as pd

# 1) 오분류 데이터 로드
wrong = pd.read_csv("log/klue_roberta_experiment/misclassified_samples.csv")

# 2) 삭제 조건: 편견 ↔ 비하/도발 상호 오분류
delete_texts = wrong[
    ((wrong["true_label"] == "편견") & (wrong["pred_label"] == "비하/도발")) |
    ((wrong["true_label"] == "비하/도발") & (wrong["pred_label"] == "편견"))
]["text"].tolist()

print("삭제 대상 개수:", len(delete_texts))

# 3) 원본 데이터 로드
train = pd.read_csv("data/splits/train.csv")
valid = pd.read_csv("data/splits/valid.csv")
test  = pd.read_csv("data/splits/test.csv")

# 4) 삭제 수행
train_clean = train[~train["text"].isin(delete_texts)]
valid_clean = valid[~valid["text"].isin(delete_texts)]
test_clean  = test[~test["text"].isin(delete_texts)]

# 5) 저장
train_clean.to_csv("data/splits/train_clean.csv", index=False, encoding="utf-8-sig")
valid_clean.to_csv("data/splits/valid_clean.csv", index=False, encoding="utf-8-sig")
test_clean.to_csv("data/splits/test_clean.csv", index=False, encoding="utf-8-sig")

print("완료!")
print("train:", len(train), "→", len(train_clean))
print("valid:", len(valid), "→", len(valid_clean))
print("test:", len(test), "→", len(test_clean))
