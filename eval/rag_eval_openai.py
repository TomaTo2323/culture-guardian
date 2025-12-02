import os
import sys
import json
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score
from openai import OpenAI
from tabulate import tabulate

# ============== 1) 환경설정 ==============
load_dotenv()
sys.path.append(r"C:\\Users\\catholic\\project")
from backend.model.rag_search_engine.priority_retriever import search_with_priority

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ============== 2) 유틸 ==============
def normalize_yesno(text: str) -> str:
    if not text:
        return "[빈 응답]"
    t = text.strip().replace(" ", "").lower()
    if any(k in t for k in ["네.", "네", "예", "yes", "가능", "허용", "좋", "맞", "그럼", "물론"]):
        return "네."
    if any(k in t for k in ["아니요.", "아니오.", "no", "불가", "금지", "못", "안돼", "안됨"]):
        return "아니요."
    return "아니요."

# ============== 3) 프롬프트(상세) ==============
def build_prompt_openai(question: str, context: str | None, use_rag: bool):
    persona = (
        "당신은 문화 에티켓 전문가입니다.\n"
        "역할: 다양한 국가/지역의 예절과 금기사항을 안전하게 안내합니다.\n"
    )
    rules = (
        "📘 응답 규칙(반드시 준수)\n"
        "1) 반드시 '네.' 또는 '아니요.' 중 하나만 출력합니다. (마침표 포함)\n"
        "2) 어떤 이유/설명/부연도 절대 추가하지 않습니다.\n"
        "3) 문맥이 불분명하거나 충돌하는 경우에는, 당신의 일반적인 문화 상식에 따라 판단하세요.\n"
        "4) RAG 문맥과 일반 상식이 충돌하면 RAG 문맥을 우선합니다.\n"
    )
    rag_note = "RAG 문화 문맥 정보를 최우선으로 신뢰합니다." if use_rag else "문화 정보 없이 일반 상식만 사용합니다."
    ctx = context if (use_rag and context) else "(관련 문화 정보 없음)"

    system_prompt = f"{persona}\n{rules}\n{rag_note}"
    user_prompt = (
        f"[질문]\n{question}\n\n"
        f"[RAG 검색 결과]\n{ctx}\n\n"
        "오직 하나만 출력: 네.  또는  아니요."
    )
    return system_prompt, user_prompt

# ============== 4) 모델 호출 ==============
def call_openai(system_prompt, user_prompt):
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[OpenAI 오류] {e}"

# ============== 5) RAG / Non-RAG ==============
def rag_answer(q, country):
    results = search_with_priority(q, {"country": country})
    context = "\n\n".join([r["text"] for r in results[:5]]) if results else "(관련 문화 정보 없음)"
    sys_p, usr_p = build_prompt_openai(q, context, use_rag=True)
    return normalize_yesno(call_openai(sys_p, usr_p))

def non_rag_answer(q):
    sys_p, usr_p = build_prompt_openai(q, None, use_rag=False)
    return normalize_yesno(call_openai(sys_p, usr_p))

# ============== 6) 메트릭 ==============
def compute_metrics(preds, gt):
    y_true = [1 if x.startswith("네") else 0 for x in gt]
    y_pred = [1 if x.startswith("네") else 0 for x in preds]
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    smoothie = SmoothingFunction().method1
    bleu = sum(sentence_bleu([g], p, smoothing_function=smoothie) for g, p in zip(gt, preds)) / len(gt)
    P, R, F = bert_score(preds, gt, lang="ko", verbose=False)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "mcc": mcc, "bleu": bleu, "bertscore": F.mean().item()}

# ============== 7) 실행 ==============
if __name__ == "__main__":
    csv_path = r"C:\\Users\\catholic\\project\\eval\\data\\eval_dataset.csv"
    out_dir = r"C:\\Users\\catholic\\project\\eval\\results"
    os.makedirs(out_dir, exist_ok=True)

    print("\n🔑 API 연결 상태")
    print(f"  OPENAI_API_KEY: {'✅' if os.getenv('OPENAI_API_KEY') else '❌'}")

    df = pd.read_csv(csv_path).dropna(subset=["question","answer"])
    gt, rag_preds, non_preds = [], [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="OPENAI"):
        q, c, a = row["question"], row.get("country",""), str(row["answer"]).strip()
        rag_a = rag_answer(q, c)
        non_a = non_rag_answer(q)
        gt.append(a); rag_preds.append(rag_a); non_preds.append(non_a)

    rag_m = compute_metrics(rag_preds, gt)
    non_m = compute_metrics(non_preds, gt)

    rows = [
        ["Accuracy",  f"{rag_m['accuracy']:.4f}",   f"{non_m['accuracy']:.4f}"],
        ["Precision", f"{rag_m['precision']:.4f}",  f"{non_m['precision']:.4f}"],
        ["Recall",    f"{rag_m['recall']:.4f}",     f"{non_m['recall']:.4f}"],
        ["F1",        f"{rag_m['f1']:.4f}",         f"{non_m['f1']:.4f}"],
        ["MCC",       f"{rag_m['mcc']:.4f}",        f"{non_m['mcc']:.4f}"],
        ["BLEU",      f"{rag_m['bleu']:.4f}",       f"{non_m['bleu']:.4f}"],
        ["BERTScore", f"{rag_m['bertscore']:.4f}",  f"{non_m['bertscore']:.4f}"],
    ]
    print("\n📊 [OPENAI 결과]")
    print(tabulate(rows, headers=["Metric","Hybrid RAG","Non-RAG"], tablefmt="grid"))

    json_out = os.path.join(out_dir, "openai_hybrid_metrics.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump({"openai":{"hybrid_rag":rag_m,"non_rag":non_m}}, f, ensure_ascii=False, indent=2)

    result_rows = [
        {"question":q, "true_answer":t, "openai_RAG_answer":r, "openai_NonRAG_answer":n}
        for q,t,r,n in zip(df["question"], gt, rag_preds, non_preds)
    ]
    csv_out = os.path.join(out_dir, "eval_full_results_openai.csv")
    pd.DataFrame(result_rows).to_csv(csv_out, index=False, encoding="utf-8-sig")

    print(f"\n💾 JSON 저장 → {json_out}")
    print(f"💾 CSV  저장 → {csv_out}")