import sys
import os

sys.path.insert(0, r"C:\Users\catholic\project")

import json
import pandas as pd
import shutil
from dotenv import load_dotenv

# =========================================
# 🔧 경로 설정
# =========================================
BACKEND_DIR = os.path.abspath(os.path.dirname(__file__))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)
sys.path.append(PROJECT_ROOT)
USERS_DIR = os.path.join(BACKEND_DIR, "users")
CSV_PATH = os.path.join(BACKEND_DIR, "data", "relation_db", "relation_db.csv")

load_dotenv()

# =========================================
# 🔗 모듈 import
# =========================================
from modules.user_profile.preference_store import PreferenceStore
from CULTURE_GUARDIAN.scripts.predict_intent import (
    load_intent_model,
    predict_intent,
)
from backend.model.rag_search_engine.priority_retriever import search_with_priority
from backend.model.persona import get_persona_prompt
from openai import OpenAI

client = OpenAI()

# ====================================================
# 🎯 의도 분류 모델 로딩
# ====================================================
INTENT_TOKENIZER, INTENT_MODEL, INTENT_DEVICE, INTENT_CFG = load_intent_model(
    os.path.join(PROJECT_ROOT, "CULTURE_GUARDIAN", "config", "model_klue_roberta.yaml")
)


# ====================================================
# 🔥 GPT 2차 판단 함수 (분류기 over-filter 보정)
# ====================================================
def gpt_secondary_intent_check(question: str):
    """
    1차 분류기가 '비하/도발'로 높게 나오더라도
    실제로는 그냥 정보/호기심·선물/식사 고민일 수 있으므로
    GPT가 최종적으로 safe / unsafe를 다시 판단한다.

    - judgement == "unsafe" → 진짜 비하/도발 → 차단
    - judgement == "safe"   → 정상 질문으로 계속 진행
    """
    prompt = f"""
당신은 '차별/편견 의도 판단' 전문가입니다.

아래 문장이 실제로 '비하·조롱·공격 의도'가 있는지,
아니면 단순한 정보/호기심/선물·식사 고민인지 판단하세요.

특히 다음을 유의하세요:
- '치킨', '수박', 'BBQ' 등은 흑인에 대한 역사적 고정관념 맥락에서만 문제가 됩니다.
- 누군가에게 음식을 대접하려는 자연스러운 상황이면 기본적으로 안전합니다.
- 악의, 조롱, 모욕, 공격 의도가 있을 때만 "unsafe"로 판단하세요.

문장:
"{question}"

아래 형식의 JSON만 EXACT하게 출력하세요:

{{
  "judgement": "safe" 또는 "unsafe",
  "reason": "<판단 이유를 한두 문장으로>",
  "rephrased": "<문제가 있을 경우 더 나은 표현, 없으면 원문 그대로>"
}}
    """.strip()

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        content = resp.choices[0].message.content.strip()
        start = content.find("{")
        end = content.rfind("}") + 1
        json_block = content[start:end]
        return json.loads(json_block)
    except Exception:
        # 파싱 실패하면 그냥 safe로 보고 진행
        return {"judgement": "safe", "reason": "", "rephrased": question}


# =========================================
# 🔥 자연스러운 민감성 주입 로직 (절대 건드리지 않음)
# =========================================
def get_sensitivity_note(memory_prompt: str, question: str) -> str:
    text_mem = (memory_prompt or "").lower()
    text_q = (question or "").lower()

    is_black = any(k in text_mem for k in [
        "black", "흑인", "african american", "아프리카계"
    ])
    if not is_black:
        return ""

    sensitive_words = [
        "chicken", "fried chicken", "watermelon",
        "치킨", "프라이드치킨", "후라이드치킨", "수박"
    ]

    for item in sensitive_words:
        if item in text_q:
            return (
                "현재 상황은 '흑인 친구 + 특정 음식(치킨/수박 계열)' 조합이며, "
                "이 조합은 역사적으로 차별적 이미지와 연결된 적이 있어 조심이 필요합니다. "
                "답변에서는 이 선택을 먼저 칭찬하거나 '좋은 선택이지만', "
                "'괜찮은 선택일 수 있지만' 같은 표현으로 시작하지 마세요. "
                "대신 '그 선택은 조금 조심하는 편이 좋아요'처럼 부드럽게 주의를 주고, "
                "이유를 짧게 설명한 뒤 다른 식사/후식 대안을 제안하세요."
            )

    return ""


# ====================================================
# 👤 사용자(User) 관련 함수
# ====================================================
def register_user():
    print("\n=== 🧾 회원가입 ===")
    user_id = input("아이디: ").strip()
    password = input("비밀번호: ").strip()
    race = input("인종 입력: ").strip()
    country = input("국가 입력: ").strip()

    user_dir = os.path.join(USERS_DIR, user_id)
    if os.path.exists(user_dir):
        print("[!] 이미 존재하는 아이디입니다.")
        return None

    os.makedirs(user_dir, exist_ok=True)

    profile = {
        "user_id": user_id,
        "password": password,
        "race": race,
        "country": country,
    }

    with open(os.path.join(user_dir, "profile.json"), "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)

    # 대화 로그 파일 생성
    open(os.path.join(user_dir, "memory.jsonl"), "w", encoding="utf-8").close()

    print(f"[+] 회원가입 완료: {user_id}")
    return profile


def login():
    print("\n=== 🔐 로그인 ===")
    user_id = input("아이디: ").strip()
    password = input("비밀번호: ").strip()

    profile_path = os.path.join(USERS_DIR, user_id, "profile.json")
    if not os.path.exists(profile_path):
        print("[!] 존재하지 않는 사용자입니다.")
        return None

    with open(profile_path, "r", encoding="utf-8") as f:
        profile = json.load(f)

    if profile.get("password") != password:
        print("[!] 비밀번호 불일치.")
        return None

    print(f"[+] 로그인 성공! 환영합니다, {user_id}님.")
    return profile


def update_profile(profile):
    print("\n=== ⚙️ 회원정보 수정 ===")
    user_dir = os.path.join(USERS_DIR, profile["user_id"])
    profile_path = os.path.join(user_dir, "profile.json")

    new_pw = input(f"새 비밀번호 (현재: {profile['password']}): ").strip()
    new_race = input(f"새 인종 (현재: {profile['race']}): ").strip()
    new_country = input(f"새 국가 (현재: {profile['country']}): ").strip()

    if new_pw:
        profile["password"] = new_pw
    if new_race:
        profile["race"] = new_race
    if new_country:
        profile["country"] = new_country

    with open(profile_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)

    print("[+] 회원정보 수정 완료.")


def delete_account(profile):
    print("\n=== ❌ 회원 탈퇴 ===")
    confirm = input("정말 탈퇴하시겠습니까? (y/n): ").strip().lower()

    if confirm == "y":
        shutil.rmtree(os.path.join(USERS_DIR, profile["user_id"]))
        print("[+] 회원 탈퇴 완료.")
        return True

    print("[ℹ️] 탈퇴 취소.")
    return False


# ====================================================
# 💬 질문 기능 (의도 필터링 + RAG + GPT + Memory)
# ====================================================
def ask_questions(profile):
    print("\n=== 💬 질문하기 (exit 입력 시 종료) ===")
    user_id = profile["user_id"]
    user_dir = os.path.join(USERS_DIR, user_id)
    memory_path = os.path.join(user_dir, "memory.jsonl")

    pref_store = PreferenceStore(user_id)

    while True:
        q = input(f"{user_id} > ").strip()
        if q.lower() == "exit":
            print("\n👋 종료합니다.\n")
            return

        if not q:
            continue

        # --------------------------------------------
        # 1) 1차 의도 분류 (차단 후보 탐지용)
        # --------------------------------------------
        try:
            result = predict_intent(
                q, INTENT_TOKENIZER, INTENT_MODEL, INTENT_DEVICE, INTENT_CFG
            )
            intent = result.get("intent", "UNKNOWN")
            prob = result.get("probabilities", {})
        except Exception as e:
            print(f"[의도 분류 오류] {e}")
            intent = "UNKNOWN"
            prob = {}

        print(f"🎯 1차 의도: {intent} | {prob}")

        # --------------------------------------------
        # 2) 비하/도발 확률 높을 때 → GPT가 최종 판단
        # --------------------------------------------
        if prob.get("비하/도발", 0.0) >= 0.50:
            print("🤔 비하/도발 가능성 감지 → GPT 추가 판단 중...")

            secondary = gpt_secondary_intent_check(q)
            judgement = secondary.get("judgement", "safe")

            if judgement == "unsafe":
                # 진짜 비하/도발이라고 본 경우 → 차단
                print("🚫 GPT 판단: 비하/도발 요소 있음 → 질문 차단")
                print("이유:", secondary.get("reason", ""))
                print("➡️ 더 적절한 표현:", secondary.get("rephrased", q))
                print()
                continue  # 여기서 종료

            # judgement == "safe"
            print("✅ GPT 판단: 악의적 의도 없음 → 정상 진행\n")

        # ====================================================
        # 3) 안전하다고 본 질문 → Memory + RAG + LLM 응답
        # ====================================================
        try:
            # 1) GPT 슬롯 기반 memory 업데이트 (target/situation)
            pref_store.update_memory_slots(q)
            memory_prompt = pref_store.get_memory_prompt()

            # 2) RAG 검색
            print("🔎 RAG 검색 중...")
            try:
                results = search_with_priority(q, {"country": profile.get("country")})
                context = "\n".join([r["text"] for r in results])
            except Exception as e:
                print(f"[RAG 오류] {e}")
                context = ""

            # 2-1) 민감성 힌트 생성
            sensitivity_note = get_sensitivity_note(memory_prompt, q)

            # 3) 페르소나 프롬프트
            persona_prompt = get_persona_prompt(profile)

            # 4) 최종 프롬프트 구성
            full_prompt = (
                "아래의 '대화 맥락 요약'은 이번 대화에서 사용자가 제공한 "
                "상대방(target)과 상황(situation)에 대한 핵심 정보입니다. "
                "당신은 반드시 이 정보를 반영하여 답변해야 합니다.\n\n"
                f"{memory_prompt}\n"
                "### 사용자 질문:\n"
                f"{q}\n\n"
                "### 참고할 문화적 문맥(RAG):\n"
                f"{context}\n\n"
                "### 추가 참고사항 (민감성 힌트):\n"
                f"{sensitivity_note}\n\n"
                "### 답변 지침:\n"
                "- 답변은 두괄식으로, 결론을 먼저 제시하세요.\n"
                "- memory_prompt 안에 포함된 target 정보(relationship, ethnicity, nationality 등)를 그대로 사용하세요.\n"
                "- '특정 인종', '특정 집단' 같은 모호한 표현은 절대 사용하지 마세요.\n"
                "- 만약 target.ethnicity + 특정 음식/아이템 조합이 역사적 차별 의미가 있었다면 반드시 짚고 넘어가세요.\n"
                "- 그러나 질문 맥락에 대상이 없으면 차별 이슈를 불필요하게 꺼내지 않습니다.\n"
                "- 사용자가 실수로 오해받을 수 있는 상황이면, 이유를 간단히 설명하고 더 안전한 대안을 제시하세요.\n"
                "- sensitivity_note가 제공된 경우, 해당 내용을 반드시 반영하고, "
                "금기 조합에 대해서는 먼저 조심을 권한 뒤 대안을 제시하세요.\n"
                "\n"
                "위 원칙을 바탕으로 답변을 작성하세요."
            )

            messages = [
                {"role": "system", "content": persona_prompt},
                {"role": "user", "content": full_prompt},
            ]

            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
            )

            answer = resp.choices[0].message.content
            print("\n💬 답변:", answer)

            # 5) memory.jsonl 저장
            with open(memory_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps({"user": q, "bot": answer}, ensure_ascii=False) + "\n"
                )

            # 6) preferences.json 요약 업데이트
            pref_store.extract_prompt_summary()

        except Exception as e:
            print(f"[!] 오류 발생: {e}")


# ====================================================
# 🛠 관리자 기능
# ====================================================
def admin_view_csv():
    df = pd.read_csv(CSV_PATH)
    print(df.head(10))


def admin_search_relation():
    df = pd.read_csv(CSV_PATH)
    key = input("검색 키워드: ").strip().lower()
    res = df[
        df["user"].str.lower().str.contains(key)
        | df["target"].str.lower().str.contains(key)
    ]
    print(res)


def admin_edit_relation():
    df = pd.read_csv(CSV_PATH)
    u = input("user: ").strip()
    t = input("target: ").strip()
    mask = (df["user"] == u) & (df["target"] == t)

    if not mask.any():
        print("[!] 관계 없음.")
        return

    new_rel = input("새 relation: ").strip()
    new_txt = input("새 설명: ").strip()

    df.loc[mask, "relation"] = new_rel or df.loc[mask, "relation"]
    df.loc[mask, "txt"] = new_txt or df.loc[mask, "txt"]

    df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    print("[+] 수정 완료")


# ====================================================
# 🚀 실행
# ====================================================
def main():
    print("=== 📘 메인 메뉴 ===")
    print("1. 사용자 모드")
    print("2. 관리자 모드")

    choice = input("선택 (1/2): ").strip()

    if choice == "1":
        while True:
            print("\n👤 사용자 메뉴")
            print("1. 회원가입")
            print("2. 로그인")
            print("3. 종료")
            sel = input("선택: ").strip()

            if sel == "1":
                user = register_user()
                if user:
                    ask_questions(user)

            elif sel == "2":
                user = login()
                if not user:
                    continue

                while True:
                    print("\n=== 사용자 기능 ===")
                    print("1. 질문하기")
                    print("2. 회원정보 수정")
                    print("3. 회원 탈퇴")
                    print("4. 로그아웃")
                    act = input("선택: ").strip()

                    if act == "1":
                        ask_questions(user)
                    elif act == "2":
                        update_profile(user)
                    elif act == "3":
                        if delete_account(user):
                            break
                    elif act == "4":
                        break

            elif sel == "3":
                break

    elif choice == "2":
        while True:
            print("\n🛠️ 관리자 모드")
            print("1. CSV 보기")
            print("2. 관계 검색")
            print("3. 관계 수정")
            print("4. 종료")

            sel = input("선택: ").strip()

            if sel == "1":
                admin_view_csv()
            elif sel == "2":
                admin_search_relation()
            elif sel == "3":
                admin_edit_relation()
            elif sel == "4":
                break


if __name__ == "__main__":
    main()