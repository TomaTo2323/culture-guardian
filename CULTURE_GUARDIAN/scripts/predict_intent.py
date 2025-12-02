import argparse
import yaml
import torch
from transformers import AutoTokenizer
import json
import os
import sys

# ============================================
# 🔥 src 경로 인식 (predict_intent.py 위치 기준)
# ============================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.append(PROJECT_ROOT)

from src.intent_classifier.model import IntentClassifier


# ============================================
# 🔧 YAML 로드 함수
# ============================================
def load_config(path: str):
    """YAML 설정 파일 로드 (base_config 병합 포함)"""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if "base_config" in cfg:
        with open(cfg["base_config"], "r", encoding="utf-8") as f:
            base = yaml.safe_load(f)
        base.update(cfg)
        cfg = base

    return cfg


# ============================================
# 🔥 외부(main.py)에서 쓰는 모델 로더
# ============================================
def load_intent_model(config_path: str):
    """
    main.py가 호출하는 함수.
    모델, 토크나이저, 디바이스, config를 한번에 반환한다.
    """
    cfg = load_config(config_path)

    # ⭐ 절대 경로 자동 보정
    config_dir = os.path.dirname(os.path.abspath(config_path))
    save_dir = os.path.abspath(os.path.join(config_dir, "..", cfg["save_dir"], cfg["experiment_name"]))
    model_path = os.path.join(save_dir, "best_model.pt")

    # 디바이스 설정
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_name"],
        use_fast=False,
        trust_remote_code=True
    )

    # Model
    model = IntentClassifier(
        cfg["model_name"],
        num_labels=int(cfg["num_labels"]),
        dropout=float(cfg.get("dropout", 0.1)),
    )

    # 가중치 불러오기
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"❌ 모델 파일을 찾을 수 없습니다.\n"
            f"찾은 경로: {model_path}"
        )

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return tokenizer, model, device, cfg


# ============================================
# 🔥 CLI 실행 (python predict_intent.py --text ...)
# ============================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="config file path")
    parser.add_argument("--text", type=str, required=True, help="input text for prediction")
    args = parser.parse_args()

    # 설정 로드
    cfg = load_config(args.config)

    # 절대 경로 보정
    config_dir = os.path.dirname(os.path.abspath(args.config))
    save_dir = os.path.abspath(os.path.join(config_dir, "..", cfg["save_dir"], cfg["experiment_name"]))
    model_path = os.path.join(save_dir, "best_model.pt")

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], use_fast=False, trust_remote_code=True)

    # Model load
    model = IntentClassifier(
        cfg["model_name"],
        num_labels=int(cfg["num_labels"]),
        dropout=float(cfg.get("dropout", 0.1)),
    )

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Encoding
    enc = tokenizer(
        args.text,
        padding="max_length",
        truncation=True,
        max_length=cfg["max_length"],   # ✅ FIXED HERE
        return_tensors="pt",
    )

    if "kobert" in cfg["model_name"].lower():
        enc["token_type_ids"] = torch.zeros_like(enc["input_ids"])

    enc = {k: v.to(device) for k, v in enc.items()}

    # Predict
    with torch.no_grad():
        out = model(**enc)
        logits = out["logits"]
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        pred = int(torch.argmax(probs).item())

    label_map = {0: "정보/호기심", 1: "비하/도발", 2: "편견"}

    result = {
        "input": args.text,
        "predicted_label": pred,
        "intent": label_map.get(pred, "unknown"),
        "probabilities": {
            "정보/호기심": round(float(probs[0]), 4),
            "비하/도발": round(float(probs[1]), 4),
            "편견": round(float(probs[2]), 4),
        },
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))


# ============================================
# 🔥 외부(main.py)에서 사용하는 predict_intent()
# ============================================
def predict_intent(
    text: str,
    tokenizer,
    model,
    device,
    config,
):

    enc = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=config["max_length"],
        return_tensors="pt",
    )

    if "kobert" in config["model_name"].lower():
        enc["token_type_ids"] = torch.zeros_like(enc["input_ids"])

    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        out = model(**enc)
        logits = out["logits"]
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        pred = int(torch.argmax(probs).item())

    label_map = {0: "정보/호기심", 1: "비하/도발", 2: "편견"}

    return {
        "input": text,
        "intent": label_map.get(pred, "unknown"),
        "probabilities": {
            "정보/호기심": round(float(probs[0]), 4),
            "비하/도발": round(float(probs[1]), 4),
            "편견": round(float(probs[2]), 4),
        },
    }