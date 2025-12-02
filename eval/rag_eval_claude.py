import os
import sys
import json
import time
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score
from tabulate import tabulate
import anthropic

# ==========================================================
# 1️⃣ 환경 설정
# ==========================================================
load_dotenv()

api_key = os.getenv("CLAUDE_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("CLAUDE_API_KEY 또는 ANTHROPIC_API_KEY 가 .env 에 필요합니다.")

sys.path.append(r"C:\\Users\\catholic\\project")
from backend.model.rag_search_engine.priority_retriever import search_with_priority

client = anthropic.Anthropic(api_key=api_key)

MODEL_CANDIDATES = [
    "claude-3-5-sonnet-latest",
    "claude-3-opus-latest",
    "claude-3-haiku-20240307",
]

def pick_first_available_model():
    """사용 가능한 첫 Claude 모델 선택"""
    for m in MODEL_CANDIDATES:
        try:
            _ = client.messages.create(
                model=m,
                system="test",
                messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                max_tokens=4,
                temperature=0
            )
            print(f"[CLAUDE] ✅ 사용 가능 모델 선택: {m}")
            return m
        except anthropic.NotFoundError:
            print(f"[CLAUDE] ❌ 모델 없음: {m}")
        except Exception as e:
            print(f"[CLAUDE] ⚠️ 모델 테스트 오류: {m} -> {e}")
    raise RuntimeError("사용 가능한 Claude 모델이 없습니다.")

CLAUDE_MODEL = pick_first_available_model()

# ==========================================================
# 2️⃣ 유틸
# ==========================================================
def normalize_yesno(text: str) -> str:
    """응답을 '네.' 또는 '아니요.'로 통일"""
    if not text:
        return "[빈 응답]"
    t = text.strip()
    tl = t.replace(" ", "").lower()
    pos = ["네.", "네", "예", "yes", "가능", "허용", "좋", "맞", "그럼", "물론"]
    neg = ["아니요.", "아니오.", "no", "불가", "금지", "못", "안돼", "안됨"]
    if any(k in tl for k in pos):
        return "네."
    if any(k in tl for k in neg):
        return "아니요."
    return "아니요."

# ==========================================================
# 3️⃣ 프롬프트 빌더
# ==========================================================
def build_prompt_claude(question: str, context: str | None, use_rag: bool):
    """Claude용 시스템/유저 프롬프트 생성"""
    system_prompt = (
        "당신은 문화 에티켓 전문가입니다.\n"
        "<rules>\n"
        "• 출력은 반드시 '네.' 또는 '아니요.' 중 하나.\n"
        "• 마침표 필수, 추가 설명 금지.\n"
        "• RAG 문맥이 있으면 그 정보를 최우선으로 따르세요.\n"
        "• 불확실할 때는 일반 상식에 근거해 판단하세요.\n"
        "</rules>"
    )

    ctx = context if (use_rag and context) else "(관련 문화 정보 없음)"
    task_note = (
        "아래 <RAG> 내용이 명확히 답을 제시하면 그 방향으로 판단하세요.\n"
        "무관하거나 모호하면 일반 상식으로 판단하세요."
        if use_rag else
        "RAG 없이 일반 상식으로만 판단하세요."
    )

    user_text = (
        f"<task>\n{task_note}\n</task>\n\n"
        f"<RAG>\n{ctx}\n</RAG>\n\n"
        f"<question>\n{question}\n</question>\n\n"
        "정답(반드시 네. 또는 아니요. 중 하나만):"
    )
    return system_prompt, [{"type": "text", "text": user_text}]

# ==========================================================
# 4️⃣ Claude API 호출 (529 자동 재시도 포함)
# ==========================================================
def call_claude(system_prompt, user_content, retries=3):
    global CLAUDE_MODEL
    for attempt in range(retries):
        try:
            msg = client.messages.create(
                model=CLAUDE_MODEL,
                system=system_prompt,
                messages=[{"role": "user", "content": user_content}],
                max_tokens=8,
                temperature=0
            )
            if msg.content and len(msg.content) > 0 and msg.content[0].type == "text":
                return msg.content[0].text.strip()
            return "".join((blk.text if hasattr(blk, "text") else "") for blk in msg.content).strip() or "[빈 응답]"

        except anthropic.APIStatusError as e:
            # 서버 과부하(529) 시 재시도
            if "overloaded" in str(e).lower() and attempt < retries - 1:
                print(f"[Claude 재시도] 서버 과부하 (529). {attempt+1}번째 재시도 중...")
                time.sleep(3)
                continue
            return f"[Claude 오류] {e}"

        except anthropic.NotFoundError:
            print(f"[CLAUDE] ⚠️ 모델 접근 오류: {CLAUDE_MODEL} → 다른 후보로 재선택")
            CLAUDE_MODEL = pick_first_available_model()
            continue

        except Exception as e:
            return f"[Claude 오류] {e}"

    return "[Claude 오류] 재시도 실패"

# ==========================================================
# 5️⃣ RAG / Non-RAG
# ==========================================================
def rag_answer(q, country):
    results = search_with_priority(q, {"country": country})
    context = "\n\n".join([r["text"] for r in results[:5]]) if results else "(관련 문화 정보 없음)"
    sys_p, user_c = build_prompt_claude(q, context, use_rag=True)
    raw = call_claude(sys_p, user_c)
    norm = normalize_yesno(raw)
    print(f"\n[RAG] Q: {q}\n→ Raw: {raw}\n→ Norm: {norm}")
    return norm

def non_rag_answer(q):
    sys_p, user_c = build_prompt_claude(q, None, use_rag=False)
    raw = call_claude(sys_p, user_c)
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
    bleu = sum(sentence_bleu([g], p, smoothing_function=smoothie) for g, p in zip(gt, preds)) / max(1, len(gt))
    P, R, F = bert_score(preds, gt, lang="ko", verbose=False)
    return {
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "mcc": mcc, "bleu": bleu, "bertscore": F.mean().item()
    }

# ==========================================================
# 7️⃣ 실행
# ==========================================================
if __name__ == "__main__":
    csv_path = r"C:\\Users\\catholic\\project\\eval\\data\\eval_dataset.csv"
    out_dir = r"C:\\Users\\catholic\\project\\eval\\results"
    os.makedirs(out_dir, exist_ok=True)

    print("\n🔑 API 연결 상태")
    print(f"  CLAUDE_API_KEY / ANTHROPIC_API_KEY: {'✅' if api_key else '❌'}")
    print(f"  사용 모델: {CLAUDE_MODEL}")

    df = pd.read_csv(csv_path).dropna(subset=["question", "answer"])
    gt, rag_preds, non_preds = [], [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="CLAUDE"):
        q, c, a = row["question"], row.get("country", ""), str(row["answer"]).strip()
        rag_a = rag_answer(q, c)
        non_a = non_rag_answer(q)
        gt.append(a)
        rag_preds.append(rag_a)
        non_preds.append(non_a)

    rag_m = compute_metrics(rag_preds, gt)
    non_m = compute_metrics(non_preds, gt)

    rows = [
        ["Accuracy", f"{rag_m['accuracy']:.4f}", f"{non_m['accuracy']:.4f}"],
        ["Precision", f"{rag_m['precision']:.4f}", f"{non_m['precision']:.4f}"],
        ["Recall", f"{rag_m['recall']:.4f}", f"{non_m['recall']:.4f}"],
        ["F1", f"{rag_m['f1']:.4f}", f"{non_m['f1']:.4f}"],
        ["MCC", f"{rag_m['mcc']:.4f}", f"{non_m['mcc']:.4f}"],
        ["BLEU", f"{rag_m['bleu']:.4f}", f"{non_m['bleu']:.4f}"],
        ["BERTScore", f"{rag_m['bertscore']:.4f}", f"{non_m['bertscore']:.4f}"],
    ]
    print("\n📊 [CLAUDE 결과]")
    print(tabulate(rows, headers=["Metric", "Hybrid RAG", "Non-RAG"], tablefmt="grid"))

    json_out = os.path.join(out_dir, "claude_hybrid_metrics.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump({"claude": {"hybrid_rag": rag_m, "non_rag": non_m}}, f, ensure_ascii=False, indent=2)

    csv_out = os.path.join(out_dir, "eval_full_results_claude.csv")
    pd.DataFrame({
        "question": df["question"],
        "true_answer": gt,
        "claude_RAG_answer": rag_preds,
        "claude_NonRAG_answer": non_preds
    }).to_csv(csv_out, index=False, encoding="utf-8-sig")

    print(f"\n💾 JSON 저장 → {json_out}")
    print(f"💾 CSV  저장 → {csv_out}")