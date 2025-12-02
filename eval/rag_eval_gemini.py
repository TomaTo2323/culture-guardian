import os
import sys
import json
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score
from tabulate import tabulate
import google.generativeai as genai

# ================= 1) 환경설정 =================
load_dotenv()
sys.path.append(r"C:\\Users\\catholic\\project")
from backend.model.rag_search_engine.priority_retriever import search_with_priority

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# ================= 2) 유틸 =================
def normalize_yesno(text: str) -> str:
    if not text:
        return "[빈 응답]"
    t = text.strip().replace(" ", "").lower()

    # ✅ 확장된 긍정/부정 인식
    if any(k in t for k in ["네", "예", "yes", "맞", "가능", "허용", "좋", "그럼", "물론", "찬성", "ok", "okay"]):
        return "네."
    if any(k in t for k in ["아니", "no", "불가", "금지", "못", "안돼", "안됨", "반대", "금함"]):
        return "아니요."
    return "아니요."

# ================= 3) 프롬프트 =================
def build_prompt_gemini(question: str, context: str | None, use_rag: bool):
    persona = (
        "당신은 문화 에티켓 전문가입니다.\n"
        "역할: 다양한 국가/지역의 예절과 금기사항을 안전하게 안내합니다.\n"
    )
    rules = (
        "📘 응답 규칙 (반드시 준수)\n"
        "1) 출력은 오직 '네.' 또는 '아니요.' 중 하나여야 합니다.\n"
        "2) 절대 다른 문장, 이유, 부연 설명, 문장부호를 포함하지 마세요.\n"
        "3) 애매하거나 모호할 때는, 일반적인 문화 상식에 따라 판단하세요.\n"
        "4) RAG 문맥이 주어지면, 일반 상식보다 RAG 내용을 최우선으로 따르세요.\n"
        "5) 문맥이 불분명할 경우 '아니요.'로 답하지 말고 가능한 판단을 하세요.\n"
    )
    rag_note = "RAG 문화 문맥 정보를 최우선으로 신뢰합니다." if use_rag else "RAG 정보 없이 상식만 사용합니다."
    ctx = context if (use_rag and context) else "(관련 문화 정보 없음)"

    system_instruction = f"{persona}\n{rules}\n{rag_note}"
    user_content = (
        f"[질문]\n{question}\n\n"
        f"[RAG 검색 결과]\n{ctx}\n\n"
        "👉 반드시 '네.' 또는 '아니요.' 중 하나만 출력하세요. 절대 다른 단어나 설명을 추가하지 마세요."
    )
    return system_instruction, user_content

# ================= 4) Gemini 호출 =================
def call_gemini(system_prompt, user_prompt):
    try:
        model = genai.GenerativeModel(
            model_name="gemini-2.5-flash",
            system_instruction=system_prompt
        )
        resp = model.generate_content(user_prompt, generation_config={"temperature": 0.2})
        return (resp.text or "").strip()
    except Exception as e:
        return f"[Gemini 오류] {e}"

# ================= 5) RAG / Non-RAG =================
def rag_answer(q, country):
    results = search_with_priority(q, {"country": country})
    context = "\n\n".join([r["text"] for r in results[:5]]) if results else "(관련 문화 정보 없음)"
    sys_p, usr_p = build_prompt_gemini(q, context, use_rag=True)
    ans = call_gemini(sys_p, usr_p)
    norm = normalize_yesno(ans)
    print(f"\n[RAG] Q: {q}\n→ Raw: {ans}\n→ Norm: {norm}")
    return norm

def non_rag_answer(q):
    sys_p, usr_p = build_prompt_gemini(q, None, use_rag=False)
    ans = call_gemini(sys_p, usr_p)
    norm = normalize_yesno(ans)
    print(f"\n[Non-RAG] Q: {q}\n→ Raw: {ans}\n→ Norm: {norm}")
    return norm

# ================= 6) 메트릭 =================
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
    return {
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "mcc": mcc, "bleu": bleu, "bertscore": F.mean().item()
    }

# ================= 7) 실행 =================
if __name__ == "__main__":
    csv_path = r"C:\\Users\\catholic\\project\\eval\\data\\eval_dataset.csv"
    out_dir = r"C:\\Users\\catholic\\project\\eval\\results"
    os.makedirs(out_dir, exist_ok=True)

    print("\n🔑 API 연결 상태")
    print(f"  GEMINI_API_KEY: {'✅' if os.getenv('GEMINI_API_KEY') else '❌'}")

    df = pd.read_csv(csv_path).dropna(subset=["question", "answer"])
    gt, rag_preds, non_preds = [], [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="GEMINI-FIXED"):
        q, c, a = row["question"], row.get("country", ""), str(row["answer"]).strip()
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

    print("\n📊 [GEMINI 개선 결과]")
    print(tabulate(rows, headers=["Metric", "Hybrid RAG", "Non-RAG"], tablefmt="grid"))

    json_out = os.path.join(out_dir, "gemini_hybrid_metrics_fixed.json")
    csv_out = os.path.join(out_dir, "eval_full_results_gemini_fixed.csv")

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump({"gemini_fixed": {"hybrid_rag": rag_m, "non_rag": non_m}}, f, ensure_ascii=False, indent=2)

    pd.DataFrame({
        "question": df["question"],
        "true_answer": gt,
        "gemini_RAG_answer": rag_preds,
        "gemini_NonRAG_answer": non_preds
    }).to_csv(csv_out, index=False, encoding="utf-8-sig")

    print(f"\n💾 JSON 저장 → {json_out}")
    print(f"💾 CSV  저장 → {csv_out}")