import os
import sys
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, confusion_matrix
)
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score
from openai import OpenAI
from tabulate import tabulate

# ==========================================================
# 1️⃣ 환경 설정
# ==========================================================
load_dotenv()

# ✅ backend 경로 추가
sys.path.append(r"C:\\Users\\catholic\\project")
from backend.model.rag_search_engine.priority_retriever import search_with_priority

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ==========================================================
# 2️⃣ 유틸리티
# ==========================================================
def normalize_yesno(text: str) -> str:
    """모든 모델의 다양한 긍·부정 표현을 '네.' / '아니요.'로 통일 (오류 구분 포함)"""
    if not text:
        return "[빈 응답]"
    if text.startswith("[") and "오류" in text:
        return text  # 오류 메시지는 그대로 반환

    t = text.strip().replace(" ", "").lower()
    positive_kw = ["네.", "네", "예", "yes", "가능", "허용", "좋", "맞", "그럼", "물론"]
    negative_kw = ["아니요.", "아니오.", "no", "불가", "금지", "못", "안돼", "안됨"]

    for kw in positive_kw:
        if kw in t:
            return "네."
    for kw in negative_kw:
        if kw in t:
            return "아니요."
    return "아니요."

# ==========================================================
# 3️⃣ 모델 호출
# ==========================================================
def call_model(model_name, system_prompt, user_prompt):
    """각 모델별 API 호출"""
    try:
        # ------------------ OpenAI ------------------
        if model_name == "openai":
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0
            )
            return resp.choices[0].message.content.strip()

        # ------------------ Gemini ------------------
        elif model_name == "gemini":
            import google.generativeai as genai
            genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
            model = genai.GenerativeModel(
                model_name="gemini-2.5-flash",
                system_instruction=system_prompt
            )
            response = model.generate_content(user_prompt)
            return (response.text or "").strip()

        # ------------------ Claude ------------------
        elif model_name == "claude":
            import anthropic
            anth = anthropic.Anthropic(api_key=os.getenv("CLAUDE_API_KEY"))
            msg = anth.messages.create(
                model="claude-3-5-sonnet-20240620",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=256
            )
            if msg.content and len(msg.content) > 0:
                return msg.content[0].text.strip()
            return "[빈 응답]"

        # ------------------ Clova ------------------
        elif model_name == "clova":
            import requests
            cid = os.getenv("CLOVA_CLIENT_ID")
            csecret = os.getenv("CLOVA_CLIENT_SECRET")
            headers = {
                "X-NCP-APIGW-API-KEY-ID": cid,
                "X-NCP-APIGW-API-KEY": csecret,
                "Content-Type": "application/json"
            }
            data = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "maxTokens": 256,
                "temperature": 0.0,
                "topP": 0.8
            }

            res = requests.post(
                "https://clovastudio.apigw.ntruss.com/v1/api-tools/chat-completion",
                headers=headers,
                json=data
            )

            rj = res.json()
            text = (
                rj.get("result", {}).get("outputText")
                or rj.get("result", {}).get("output_text")
                or rj.get("result", {}).get("message", {}).get("content")
                or ""
            )
            return text.strip()

        else:
            return "[❌ 미지원 모델]"

    except Exception as e:
        return f"[{model_name} 오류] {e}"

# ==========================================================
# 4️⃣ RAG / Non-RAG (통합 프롬프트 버전 - 마침표 강제)
# ==========================================================
def build_prompt(model_name: str, question: str, context: str = None, use_rag: bool = True):
    """모든 모델(OpenAI / Gemini / Claude / Clova)용 프롬프트 생성기 (마침표 필수형)"""

    # ===== Claude 전용 =====
    if model_name == "claude":
        system_prompt = """당신은 문화 에티켓 전문가입니다.

<critical_instructions>
당신의 응답은 정확히 다음 두 가지 중 하나여야 합니다:
1. "네."
2. "아니요."

절대로 설명, 이유, 추가 단어를 포함하지 마세요. (마침표는 필수입니다.)
</critical_instructions>

<task>
{task_desc}
</task>

<output_format>
올바른 출력: 네.
올바른 출력: 아니요.
잘못된 출력: 네
잘못된 출력: 아니요
잘못된 출력: 네, 왜냐하면
잘못된 출력: 아니요. 이유는
</output_format>""".format(
            task_desc=(
                "1. <cultural_context> 안의 정보를 최우선으로 신뢰하세요\n"
                "2. 문화 정보가 불충분하면 일반 상식을 보조로 사용하세요\n"
                "3. 불확실하면 '아니요.'를 선택하세요"
                if use_rag
                else "당신의 학습된 지식과 일반 상식만으로 답변하세요"
            )
        )

        if use_rag and context:
            user_prompt = f"""<cultural_context>
{context}
</cultural_context>

<question>
{question}
</question>

답변 (네. 또는 아니요. 만):"""
        else:
            user_prompt = f"""<question>
{question}
</question>

답변 (네. 또는 아니요. 만):"""

        return system_prompt, user_prompt

    # ===== OpenAI / Gemini / Clova 공통 =====
    base_rules = """당신은 문화 에티켓 전문가입니다.

🚨 **중요 규칙**
1. 반드시 "네." 또는 "아니요." 중 하나만 출력하세요. (마침표 포함)
2. 절대로 설명, 이유, 기타 단어를 추가하지 마세요. (마침표는 필수입니다.)
3. 불확실할 경우 "아니요."를 선택하세요.

출력 예시:
✅ 네.
✅ 아니요.
❌ 네
❌ 아니요
❌ 네, 왜냐하면
❌ 아니요. 이유는
"""

    if model_name == "openai":
        prefix = "🔹 [OpenAI 전용 프롬프트] 단답('네.' 또는 '아니요.') 외 금지.\n\n"
    elif model_name == "gemini":
        prefix = "🔹 [Gemini 전용 프롬프트] 출력은 반드시 '네.' 또는 '아니요.'여야 함.\n\n"
    else:
        prefix = "🔹 [Clova 전용 프롬프트] JSON 응답 금지, '네.' 또는 '아니요.'만 출력.\n\n"

    system_prompt = prefix + base_rules
    if use_rag:
        system_prompt += "\nRAG 문화 정보가 제공됩니다. 아래 정보를 참고하세요.\n"
    else:
        system_prompt += "\n문화 정보 없이 일반 상식만 사용하세요.\n"

    if use_rag and context:
        user_prompt = f"""[문화 정보]
{context}

[질문]
{question}

[답변 - 오직 "네." 또는 "아니요."만 출력]"""
    else:
        user_prompt = f"""[질문]
{question}

[답변 - 오직 "네." 또는 "아니요."만 출력]"""

    return system_prompt.strip(), user_prompt.strip()

# ==========================================================
# 5️⃣ Hybrid RAG / Non-RAG
# ==========================================================
def rag_answer(model_name, question, country=None):
    """RAG 기반 답변"""
    try:
        results = search_with_priority(question, {"country": country})
        if isinstance(results, list) and len(results) > 0:
            context = "\n\n".join([r["text"] for r in results[:5]])
        else:
            context = "(관련 문화 정보 없음)"
    except Exception as e:
        context = f"[검색 오류] {e}"

    sys_prompt, usr_prompt = build_prompt(model_name, question, context, use_rag=True)
    result = call_model(model_name, sys_prompt, usr_prompt)
    return normalize_yesno(result)

def non_rag_answer(model_name, question):
    """비교용 - RAG 없이 모델 기본 지식만 사용"""
    sys_prompt, usr_prompt = build_prompt(model_name, question, None, use_rag=False)
    result = call_model(model_name, sys_prompt, usr_prompt)
    return normalize_yesno(result)

# ==========================================================
# 6️⃣ 평가 지표 계산
# ==========================================================
def compute_metrics(preds, gt):
    y_true = [1 if x.startswith("네") else 0 for x in gt]
    y_pred = [1 if x.startswith("네") else 0 for x in preds]

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred).tolist()

    smoothie = SmoothingFunction().method1
    bleu = sum(sentence_bleu([g], p, smoothing_function=smoothie)
               for g, p in zip(gt, preds)) / len(gt)
    P, R, F1 = bert_score(preds, gt, lang="ko", verbose=False)

    return {
        "accuracy": acc, "precision": prec, "recall": rec,
        "f1": f1, "mcc": mcc, "bleu": bleu,
        "bertscore": F1.mean().item(), "confusion_matrix": cm
    }

# ==========================================================
# 7️⃣ 전체 평가 및 CSV 저장
# ==========================================================
def evaluate_all_models(csv_path):
    # 🔑 API 연결 상태 확인
    print("\n🔑 API 연결 상태 확인:")
    for key in ["OPENAI_API_KEY", "GEMINI_API_KEY", "CLAUDE_API_KEY", "CLOVA_CLIENT_ID"]:
        print(f"  {key}: {'✅' if os.getenv(key) else '❌'}")

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["question", "answer"])
    total = len(df)

    models = ["openai", "gemini", "claude", "clova"]
    out_dir = r"C:\\Users\\catholic\\project\\eval\\results"
    os.makedirs(out_dir, exist_ok=True)

    full_records = []

    for m in models:
        print(f"\n🚀 {m.upper()} 모델 평가 시작 ({total}개 문항)\n")
        gt, rag_preds, non_preds = [], [], []

        for _, row in tqdm(df.iterrows(), total=total, desc=m.upper()):
            q = row["question"]
            country = row.get("country", "")
            gt_ans = str(row["answer"]).strip()

            rag_a = rag_answer(m, q, country)
            non_a = non_rag_answer(m, q)

            rag_preds.append(rag_a)
            non_preds.append(non_a)
            gt.append(gt_ans)

            full_records.append({
                "country": country,
                "question": q,
                "true_answer": gt_ans,
                f"{m}_RAG_answer": rag_a,
                f"{m}_NonRAG_answer": non_a
            })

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
        print(tabulate(rows, headers=["Metric", "Hybrid RAG", "Non-RAG"], tablefmt="grid"))

        json_out = os.path.join(out_dir, f"{m}_hybrid_metrics.json")
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump({m: {"hybrid_rag": rag_m, "non_rag": non_m}}, f, ensure_ascii=False, indent=2)
        print(f"💾 결과 저장 완료 → {json_out}")

    result_df = pd.DataFrame(full_records)
    csv_out = os.path.join(out_dir, "eval_full_results.csv")
    result_df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    print(f"\n📊 전체 문항별 결과 저장 완료 → {csv_out}")

# ==========================================================
# 8️⃣ 실행
# ==========================================================
if __name__ == "__main__":
    csv_path = r"C:\\Users\\catholic\\project\\eval\\data\\eval_dataset.csv"
    evaluate_all_models(csv_path)