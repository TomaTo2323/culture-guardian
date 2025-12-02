import argparse
import yaml
import os
import sys
import json
import torch
import pandas as pd
from tqdm import tqdm

# 프로젝트 경로 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.intent_classifier.model import IntentClassifier
from transformers import AutoTokenizer
from utils.metrics import compute_classification_metrics, purity_score


# ======================================================
# CONFIG LOAD
# ======================================================
def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "base_config" in cfg:
        with open(cfg["base_config"], "r", encoding="utf-8") as f:
            base = yaml.safe_load(f)
        base.update(cfg)
        cfg = base
    return cfg


# ======================================================
# EVALUATION FUNCTION
# ======================================================
@torch.no_grad()
def evaluate_split(model, tokenizer, path, max_length, is_kobert, device):
    df = pd.read_csv(path)
    texts, labels = df["text"].tolist(), df["label"].tolist()

    preds, probs_all = [], []
    total_loss = 0.0
    loss_fn = torch.nn.CrossEntropyLoss()

    for text, label in tqdm(zip(texts, labels), total=len(texts), desc=f"Evaluating {os.path.basename(path)}"):
        enc = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        if is_kobert:
            enc["token_type_ids"] = torch.zeros_like(enc["input_ids"])
        enc = {k: v.to(device) for k, v in enc.items()}

        outputs = model(**enc)
        logits = outputs["logits"]
        loss = loss_fn(logits, torch.tensor([label], device=device))
        total_loss += loss.item()

        probs = torch.softmax(logits, dim=-1)
        preds.append(torch.argmax(probs, dim=-1).item())
        probs_all.append(probs.squeeze(0).cpu().tolist())

    metrics = compute_classification_metrics(labels, preds)
    metrics["purity"] = purity_score(labels, probs_all)
    metrics["loss"] = total_loss / len(df)

    return metrics, texts, labels, preds, probs_all



# ======================================================
# MAIN
# ======================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    exp_name = config["experiment_name"]
    save_dir = os.path.join(config["save_dir"], exp_name)
    pt_path = os.path.join(save_dir, "best_model.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🚀 Loading best model from {pt_path}")

    # Load model
    model = IntentClassifier(config["model_name"], num_labels=int(config["num_labels"]))
    model.load_state_dict(torch.load(pt_path, map_location=device))
    model.to(device)
    model.eval()

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"],
        use_fast=False,
        trust_remote_code=True
    )
    is_kobert = "kobert" in config["model_name"].lower()

    # Variables for confusion matrix
    test_texts, test_labels, test_preds = None, None, None

    # ======================================================
    # Evaluate splits
    # ======================================================
    results = {}
    for split_name, path in {
        "train": config.get("train_path"),
        "valid": config.get("valid_path"),
        "test": config.get("test_path"),
    }.items():

        if path and os.path.exists(path):
            print(f"\n🔍 Evaluating {split_name} split...")

            metrics, texts, labels, preds, probs = evaluate_split(
                model=model,
                tokenizer=tokenizer,
                path=path,
                max_length=config["max_length"],
                is_kobert=is_kobert,
                device=device,
            )
            results[split_name] = metrics

            if split_name == "test":
                test_texts = texts
                test_labels = labels
                test_preds = preds

    # ======================================================
    # Save results
    # ======================================================
    out_json = os.path.join(save_dir, "results_detailed.json")
    out_csv = os.path.join(save_dir, "results_detailed.csv")

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    pd.DataFrame(results).T.to_csv(out_csv, encoding="utf-8-sig")

    print("\n📁 결과 저장 완료")

    # ======================================================
    # 🔥 예전 방식처럼 JSON 전체 결과도 콘솔에 출력
    # ======================================================
    print("\n\n✅ 전체 평가 결과:")
    print(json.dumps(results, ensure_ascii=False, indent=2))


    # ======================================================
    # 🔥 Confusion Matrix / Misclassified Samples
    # ======================================================
    if test_texts is not None:
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
        import matplotlib.pyplot as plt

        label_names = config["labels"]

        # 1) 혼동행렬 저장
        cm = confusion_matrix(test_labels, test_preds)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)

        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(ax=ax, xticks_rotation=45)
        plt.tight_layout()
        cm_path = os.path.join(save_dir, "confusion_matrix.png")
        fig.savefig(cm_path)
        print(f"[Saved] 혼동행렬 → {cm_path}")

        # 2) classification report 출력/저장
        report = classification_report(
            test_labels,
            test_preds,
            target_names=label_names,
            digits=4
        )
        print("\n===== Classification Report (test) =====")
        print(report)

        with open(os.path.join(save_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
            f.write(report)

        # 3) 오분류 데이터 CSV 저장
        wrong = []
        for text, yt, yp in zip(test_texts, test_labels, test_preds):
            if yt != yp:
                wrong.append({
                    "text": text,
                    "true_label": label_names[yt],
                    "pred_label": label_names[yp]
                })

        wrong_df = pd.DataFrame(wrong)
        wrong_path = os.path.join(save_dir, "misclassified_samples.csv")
        wrong_df.to_csv(wrong_path, index=False, encoding="utf-8-sig")
        print(f"[Saved] 오분류 샘플 → {wrong_path}  (총 {len(wrong_df)}개)")

    print("\n🎉 전체 평가 완료\n")
