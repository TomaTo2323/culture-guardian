import os
import sys
import json
import time
import requests
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score
from tabulate import tabulate

# ==========================================================
# 1️⃣ 환경설정
# ==========================================================
load_dotenv()
sys.path.append(r"C:\\Users\\catholic\\project")
from backend.model.rag_search_engine.priority_retriever import search_with_priority

# ✅ 서비스 앱용 Bearer 키 사용
CLOVA_BEARER_KEY = os.getenv("CLOVA_BEARER_KEY")
CLOVE_ENDPOINT = os.getenv("CLOVE_ENDPOINT", "https://clovastudio.stream.ntruss.com/v3/chat-completions/HCX-005")

# ==========================================================
# 2️⃣ 유틸
# ==========================================================
def normalize_yesno(text: str) -> str:
    if not text:
        return "[빈 응답]"
    t = text.strip().replace(" ", "").lower()
    pos = ["네.", "네", "예", "yes", "가능", "허용", "좋", "맞", "그럼", "물론"]
    neg = ["아니요.", "아니오.", "no", "불가", "금지", "못", "안돼", "안됨"]
    if any(k in t for k in pos):
        return "네."
    if any(k in t for k in neg):
        return "아니요."
    return "아니요."

# ==========================================================
# 3️⃣ 프롬프트 빌더
# ==========================================================
def build_prompt_clova(question: str, context: str | None, use_rag: bool):
    persona = (
        "당신은 문화 에티켓 전문가입니다.\n"
        "역할: 다양한 국가/지역의 예절과 금기사항을 안전하게 안내합니다.\n"
    )
    rules = (
        "📘 응답 규칙(반드시 준수)\n"
        "1) 반드시 '네.' 또는 '아니요.' 중 하나만 출력합니다. (마침표 포함)\n"
        "2) 어떤 이유/설명/부연도 절대 추가하지 않습니다.\n"
        "3) 문맥이 불분명하거나 충돌하는 경우, 일반적인 문화 상식에 따라 판단하세요.\n"
        "4) RAG 문맥과 일반 상식이 충돌하면 RAG 문맥을 우선합니다.\n"
    )
    rag_note = "RAG 문화 문맥 정보를 최우선으로 신뢰합니다." if use_rag else "문화 정보 없이 일반 상식만 사용합니다."
    ctx = context if (use_rag and context) else "(관련 문화 정보 없음)"

    system_prompt = f"{persona}\n{rules}\n{rag_note}"
    user_prompt = (
        f"[질문]\n{question}\n\n"
        f"[RAG 검색 결과]\n{ctx}\n\n"
        "오직 하나만 출력: 네. 또는 아니요."
    )
    return system_prompt, user_prompt

# ==========================================================
# 4️⃣ Clova API 호출 (Bearer 인증 방식)
# ==========================================================
def call_clova(system_prompt, user_prompt, retries=3):
    for attempt in range(retries):
        try:
            headers = {
                "Authorization": CLOVA_BEARER_KEY,
                "Content-Type": "application/json; charset=utf-8",
                "Accept": "application/json",
            }
            data = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "maxTokens": 64,
                "temperature": 0.0,
                "topP": 0.8,
                "repetitionPenalty": 1.1
            }

            res = requests.post(CLOVE_ENDPOINT, headers=headers, json=data, timeout=45)

            if res.status_code in [429, 500, 502, 503, 504]:
                if attempt < retries - 1:
                    print(f"[Clova 재시도] 서버 과부하({res.status_code}). {attempt+1}번째 재시도 중...")
                    time.sleep(3)
                    continue

            if res.status_code != 200:
                return f"[Clova 오류] 상태코드 {res.status_code}: {res.text}"

            rj = res.json()
            # HCX 응답 구조 파싱
            text = (
                rj.get("result", {}).get("message", {}).get("content")
                or rj.get("result", {}).get("outputText")
                or ""
            )
            return text.strip()

        except requests.exceptions.Timeout:
            print(f"[Clova 재시도] 타임아웃 발생. {attempt+1}번째 재시도 중...")
            time.sleep(3)
            continue

        except Exception as e:
            if attempt < retries - 1:
                print(f"[Clova 재시도] 오류 발생: {e}. {attempt+1}번째 재시도 중...")
                time.sleep(3)
                continue
            return f"[Clova 오류] {e}"

    return "[Clova 오류] 재시도 실패"

# ==========================================================
# 5️⃣ RAG / Non-RAG
# ==========================================================
def rag_answer(q, country):
    results = search_with_priority(q, {"country": country})
    context = "\n\n".join([r["text"] for r in results[:5]]) if results else "(관련 문화 정보 없음)"
    sys_p, usr_p = build_prompt_clova(q, context, use_rag=True)
    raw = call_clova(sys_p, usr_p)
    norm = normalize_yesno(raw)
    print(f"\n[RAG] Q: {q}\n→ Raw: {raw}\n→ Norm: {norm}")
    return norm

def non_rag_answer(q):
    sys_p, usr_p = build_prompt_clova(q, None, use_rag=False)
    raw = call_clova(sys_p, usr_p)
    norm = normalize_yesno(raw)
    print(f"\n[Non-RAG] Q: {q}\n→ Raw: {raw}\n→ Norm: {norm}")
    return norm

# ==========================================================
# 6️⃣ 메트릭 계산
# ==========================================================
def compute_metrics(preds, gt):
    y_true = [1 if x.startswith("네") else 0 for x in gt]
    y_pred = [1 if x.startswith("네") else 0 for x in preds]
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    smoothie = SmoothingFunction().method1
    bleu = sum(sentence_bleu([g], p, smoothing_function=smoothie)
               for g, p in zip(gt, preds)) / max(1, len(gt))
    P, R, F = bert_score(preds, gt, lang="ko", verbose=False)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "mcc": mcc, "bleu": bleu, "bertscore": F.mean().item()}

# ==========================================================
# 7️⃣ 실행
# ==========================================================
if __name__ == "__main__":
    csv_path = r"C:\\Users\\catholic\\project\\eval\\data\\eval_dataset.csv"
    out_dir = r"C:\\Users\\catholic\\project\\eval\\results"
    os.makedirs(out_dir, exist_ok=True)

    print("\n🔑 API 연결 상태")
    print(f"  CLOVA_BEARER_KEY: {'✅' if CLOVA_BEARER_KEY else '❌'}")
    print(f"  CLOVE_ENDPOINT: {CLOVE_ENDPOINT}")

    df = pd.read_csv(csv_path).dropna(subset=["question","answer"])
    gt, rag_preds, non_preds = [], [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="CLOVA"):
        q, c, a = row["question"], row.get("country",""), str(row["answer"]).strip()
        rag_a = rag_answer(q, c)
        non_a = non_rag_answer(q)
        gt.append(a)
        rag_preds.append(rag_a)
        non_preds.append(non_a)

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
    print("\n📊 [CLOVA HCX-005 결과]")
    print(tabulate(rows, headers=["Metric","Hybrid RAG","Non-RAG"], tablefmt="grid"))

    json_out = os.path.join(out_dir, "clova_hcx005_metrics.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump({"clova": {"hybrid_rag": rag_m, "non_rag": non_m}}, f, ensure_ascii=False, indent=2)

    csv_out = os.path.join(out_dir, "eval_full_results_clova_hcx005.csv")
    pd.DataFrame({
        "question": df["question"],
        "true_answer": gt,
        "clova_RAG_answer": rag_preds,
        "clova_NonRAG_answer": non_preds
    }).to_csv(csv_out, index=False, encoding="utf-8-sig")

    print(f"\n💾 JSON 저장 → {json_out}")
    print(f"💾 CSV  저장 → {csv_out}")
