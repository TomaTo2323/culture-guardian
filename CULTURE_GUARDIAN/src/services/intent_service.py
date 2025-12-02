from fastapi import FastAPI, Query
from pydantic import BaseModel
import os
import torch
import yaml
from transformers import AutoTokenizer
from src.intent_classifier.model import IntentClassifier
from src.services.response_policy import ResponsePolicy

app = FastAPI(title="Cultural Intent Classifier API")

# ✅ 기본 설정
DEFAULT_MODEL = "kobert"  # 기본 모델
CONFIGS = {
    "kobert": "config/model_kobert.yaml",
    "klue-roberta": "config/model_klue_roberta.yaml",
    "koelectra": "config/model_koelectra.yaml",
    "krbert": "config/model_krbert.yaml",
}

# ==========================================================
# 🧩 CONFIG + MODEL 로드 함수
# ==========================================================
def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "base_config" in cfg:
        with open(cfg["base_config"], "r", encoding="utf-8") as f:
            base = yaml.safe_load(f)
        base.update(cfg)
        cfg = base
    return cfg


def load_model(model_key: str):
    """모델/토크나이저/정책 로드"""
    cfg_path = CONFIGS.get(model_key, CONFIGS[DEFAULT_MODEL])
    config = load_config(cfg_path)

    exp_name = config["experiment_name"]
    save_dir = os.path.join(config["save_dir"], exp_name)
    model_path = os.path.join(save_dir, "best_model.pt")

    # ✅ 토크나이저 로드 (로컬 없을 시 huggingface 경로)
    try:
        tokenizer = AutoTokenizer.from_pretrained(save_dir)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(config["model_name"])

    # ✅ 모델 로드
    model = IntentClassifier(config["model_name"], num_labels=config["num_labels"], dropout=config.get("dropout", 0.1))
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    return model, tokenizer, config


# ==========================================================
# 🧠 서비스 로직
# ==========================================================
policy = ResponsePolicy(threshold_pure=0.4)

class Query(BaseModel):
    text: str


@app.post("/predict")
def predict(q: Query, model_key: str = Query(DEFAULT_MODEL, description="모델 선택 (kobert, klue-roberta, koelectra, krbert)")):
    """입력 문장에 대한 의도 분류 + 정책 적용"""
    model, tokenizer, config = load_model(model_key)

    # ✅ 인코딩
    enc = tokenizer(
        q.text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=config["max_length"]
    )

    # ✅ KoBERT fix: token_type_ids = 0
    if "kobert" in config["model_name"].lower():
        enc["token_type_ids"] = torch.zeros_like(enc["input_ids"])

    # ✅ 추론
    with torch.no_grad():
        out = model(**enc)
        logits = out["logits"]
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        label = int(torch.argmax(probs).item())
        probs_list = probs.tolist()

    # ✅ 정책 판단
    policy_result = policy.apply(q.text, label, probs_list)

    label_map = {0: "정보/호기심", 1: "비하/도발", 2: "편견"}
    return {
        "model": model_key,
        "input": q.text,
        "predicted_label": label,
        "intent": label_map.get(label, "unknown"),
        "probabilities": {
            "정보/호기심": probs_list[0],
            "비하/도발": probs_list[1],
            "편견": probs_list[2],
        },
        "policy_action": policy_result.get("action"),
        "policy_message": policy_result.get("message"),
        "purity": policy_result.get("purity"),
    }
