import os
import sys
import json
import html
import gradio as gr

# =========================================
# ⚙️ 기본 설정
# =========================================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

import backend.main as backend_core
from modules.user_profile.preference_store import PreferenceStore
from backend.model.persona import get_persona_prompt
from backend.main import gpt_secondary_intent_check

# =========================================
# 이미지 경로 (backend 폴더 안에서 직접 접근)
# =========================================
BACKEND_DIR = os.path.dirname(__file__)
URTH_ICON = os.path.join(BACKEND_DIR, "URTH.png")
SPACE_BG = os.path.join(BACKEND_DIR, "space.png")

# =========================================
# 🌌 UI CSS — 이미지 경로 file= 사용
# =========================================
CGW_CSS = """
html, body {
    background: url("file=space.png") center/cover fixed no-repeat !important;
    min-height: 100vh;
    margin: 0;
    padding: 0;
}

gradio-app, .gradio-container, #root, .app, .tabs {
    background: transparent !important;
}

/* 카드 */
.cgw-card {
    background: rgba(10, 12, 25, 0.90);
    border-radius: 20px;
    padding: 1.5rem 2rem;
    border: 1px solid rgba(148,163,184,0.35);
    box-shadow: 0 10px 30px rgba(0,0,0,0.4);
    backdrop-filter: blur(10px);
}

/* 입력창 전체에 동일 스타일 적용 */
.cgw-card textarea,
.cgw-card input[type="text"],
.cgw-card input[type="password"] {
    background: rgba(2, 6, 23, 0.70) !important;
    border: 1px solid #7CFF6B !important;   /* 네온 초록 테두리 */
    border-radius: 10px !important;
    color: #7CFF6B !important;              /* 입력 글씨 */
    padding-left: 1rem !important;
    font-weight: 600;
}

/* 흰색/회색 박스 제거 (Gradio 기본 block 제거) */
.form, .container, .block, label, textarea, input {
    background: transparent !important;
    box-shadow: none !important;
    border-width: 0 !important;
}

/* 라벨 텍스트 */
label span,
.svelte-1gfkn6j,
.svelte-1f354aw {
    color: #7CFF6B !important;  /* 네온 초록 */
    font-weight: bold !important;
}

/* 버튼 */
button.primary {
    background: linear-gradient(135deg, #5cf46c, #7CFF6B) !important;
    color: #020617 !important;
    font-weight: 700 !important;
}
button.secondary {
    background: rgba(2,6,23,0.9) !important;
    border: 1px solid rgba(124,255,107,0.7) !important;
    color: #7CFF6B !important;
}

/* 채팅 */
.chat-window {
    max-height: 450px;
    overflow-y: auto;
}
.chat-row {
    display:flex; 
    margin:6px 0;
}
.chat-row.user { justify-content:flex-end; }
.chat-row.bot { justify-content:flex-start; }

.chat-bubble {
    max-width:70%;
    padding:10px 14px;
    border-radius:16px;
    font-size:0.95rem;
    white-space:pre-wrap;
}
.chat-bubble.user {
    background:rgba(124,255,107,0.20);
    border:1px solid rgba(124,255,107,0.7);
    color:white;
}
.chat-bubble.bot {
    background:rgba(12,18,40,0.92);
    border:1px solid rgba(124,255,107,0.4);
    color:white;
}
.chat-avatar-img img {
    width:32px;
    height:32px;
    margin-right:8px;
    border-radius:50%;
    object-fit:cover;
}

.cgw-title h1 {
    color: #ffffff !important;
}
.cgw-title p {
    color: #7CFF6B !important;
}
"""

# =========================================
# 렌더링 함수 — 이미지 경로 file=URTH.png 로 수정
# =========================================
def render_history(history):
    rows = []
    for role, text in history:
        safe = html.escape(text)

        if role == "user":
            rows.append(
                f"""
                <div class="chat-row user">
                    <div class="chat-bubble user">{safe}</div>
                </div>
                """
            )
        else:
            rows.append(
                f"""
                <div class="chat-row bot">
                    <div class="chat-avatar-img">
                        <img src="file=URTH.png" />
                    </div>
                    <div class="chat-bubble bot">{safe}</div>
                </div>
                """
            )

    return f'<div class="chat-window">{"".join(rows)}</div>'


# =========================================
# 회원가입
# =========================================
def register_user_web(user_id, pw, race, country):
    user_dir = os.path.join(backend_core.USERS_DIR, user_id)

    if os.path.exists(user_dir):
        return (
            "❌ 이미 존재하는 아이디입니다.",
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False)
        )

    os.makedirs(user_dir, exist_ok=True)

    with open(os.path.join(user_dir, "profile.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"user_id": user_id, "password": pw, "race": race, "country": country},
            f, ensure_ascii=False, indent=2
        )

    open(os.path.join(user_dir, "memory.jsonl"), "w").close()

    return (
        "✔️ 회원가입 완료! 로그인해주세요!",
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False)
    )


# =========================================
# 로그인
# =========================================
def login_web(user_id, pw):
    path = os.path.join(backend_core.USERS_DIR, user_id, "profile.json")

    if not os.path.exists(path):
        return (
            None, "❌ 존재하지 않는 아이디입니다.",
            gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)
        )

    profile = json.load(open(path, "r", encoding="utf-8"))

    if profile["password"] != pw:
        return (
            None, "❌ 비밀번호가 틀렸습니다.",
            gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)
        )

    return (
        profile,
        f"✔️ 환영합니다, {user_id}님!",
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=True)
    )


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


# =========================================
# 💬 Chat 처리
# =========================================
def chat_process(question, profile, history):
    if history is None:
        history = []

    question = (question or "").strip()
    if not question:
        return history, render_history(history)

    history.append(("user", question))

    if profile is None:
        history.append(("assistant", "❌ 먼저 로그인해주세요."))
        return history, render_history(history)

    # Intent
    try:
        intent_res = backend_core.predict_intent(
            question,
            backend_core.INTENT_TOKENIZER,
            backend_core.INTENT_MODEL,
            backend_core.INTENT_DEVICE,
            backend_core.INTENT_CFG
        )
        prob = intent_res["probabilities"]
    except:
        prob = {}

    # GPT secondary
    if prob.get("비하/도발", 0.0) >= 0.50:
        sec = gpt_secondary_intent_check(question)
        if sec.get("judgement") == "unsafe":
            history.append((
                "assistant",
                f"🚫 이 표현은 오해될 수 있어요.\n"
                f"이유: {sec.get('reason')}\n"
                f"➡ 더 자연스러운 표현: {sec.get('rephrased')}"
            ))
            return history, render_history(history)

    # Memory update
    pref = PreferenceStore(profile["user_id"])
    pref.update_memory_slots(question)
    memory_prompt = pref.get_memory_prompt()

    # 민감성 힌트
    sensitivity_note = get_sensitivity_note(memory_prompt, question)

    # RAG
    try:
        results = backend_core.search_with_priority(
            question, {"country": profile["country"]}
        )
        context = "\n".join(r["text"] for r in results)
    except:
        context = ""

    # Persona
    persona = get_persona_prompt(profile)

    # Prompt
    full_prompt = (
        f"{memory_prompt}\n\n"
        f"### 사용자 질문:\n{question}\n\n"
        f"### 참고 문맥(RAG):\n{context}\n\n"
        f"### 추가 참고사항 (민감성 힌트):\n{sensitivity_note}\n\n"
        "### 답변 지침:\n"
        "- 결론을 먼저 말하는 두괄식으로 답변합니다.\n"
        "- 사용자의 질문 의도가 선물/식사/예절 고민이라면, 상대를 존중하는 방향으로 안내합니다.\n"
        "- 만약 위의 민감성 힌트가 주어진 경우, "
        "치킨·수박 등은 '좋은 선택이지만', '괜찮은 선택일 수 있지만'처럼 먼저 긍정 평가하지 말고, "
        "'그 선택은 조금 조심하는 편이 좋아요'처럼 부드럽게 조심을 권하는 톤으로 설명하세요.\n"
        "- '특정 인종' 같은 모호한 표현 대신, 이미 주어진 상대 정보(흑인 친구 등)를 자연스럽게 사용합니다.\n"
        "- 과도한 역사 강의처럼 길게 설명하지 말고, 이유는 짧게 정리하고 바로 대안을 제안합니다.\n"
        "- 문화적 금기 또는 오해 소지가 있는 경우 절대 긍정 표현으로 시작하지 말 것.\n"
        "- 금기 상황이면 곧바로 “그 선택은 피하는 것이 좋아요”라고 단정적으로 시작.\n"
        "- 이유는 짧고 단정적으로.\n"
        "- 이어서 바로 대안을 제안할 것.\n"
        "- 금기가 아닌 일반 상황에서는 평소처럼 부드럽고 친근한 톤 유지.\n\n"
        "### 답변:"
    )

    # LLM
    try:
        resp = backend_core.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": persona},
                {"role": "user", "content": full_prompt},
            ]
        )
        answer = resp.choices[0].message.content
    except Exception as e:
        answer = f"(오류 발생) {e}"

    # 저장
    history.append(("assistant", answer))

    with open(
        os.path.join(backend_core.USERS_DIR, profile["user_id"], "memory.jsonl"),
        "a", encoding="utf-8"
    ) as f:
        f.write(json.dumps({"user": question, "bot": answer}, ensure_ascii=False) + "\n")

    pref.extract_prompt_summary()

    return history, render_history(history)


# =========================================
# UI 구성
# =========================================
with gr.Blocks(title="URTH : Culture Guardian", css=CGW_CSS) as demo:

    state_profile = gr.State()
    state_history = gr.State([])

    gr.HTML("""
        <div class="cgw-title">
            <h1>URTH : CULTURE GUARDIAN</h1>
            <p>다른 문화권 친구들과의 대화를 URTH가 도와줘요.</p>
        </div>
    """)

    # -------------------------------
    # 로그인 페이지
    # -------------------------------
    login_page = gr.Group(visible=True)
    with login_page:
        with gr.Column(elem_classes=["cgw-card"]):
            uid = gr.Textbox(label="아이디")
            pw = gr.Textbox(label="비밀번호", type="password")
            login_btn = gr.Button("로그인", variant="primary")
            login_msg = gr.Textbox(label="알림", interactive=False)
            go_signup = gr.Button("회원가입", variant="secondary")

    # -------------------------------
    # 회원가입 페이지
    # -------------------------------
    signup_page = gr.Group(visible=False)
    with signup_page:
        with gr.Column(elem_classes=["cgw-card"]):
            rid = gr.Textbox(label="아이디")
            rpw = gr.Textbox(label="비밀번호", type="password")
            race = gr.Textbox(label="인종")
            country = gr.Textbox(label="국가")
            signup_btn = gr.Button("회원가입 완료", variant="primary")
            signup_msg = gr.Textbox(label="알림", interactive=False)
            back_login = gr.Button("⬅ 로그인으로 돌아가기", variant="secondary")

    # -------------------------------
    # 채팅 페이지
    # -------------------------------
    chat_page = gr.Group(visible=False)
    with chat_page:
        with gr.Column(elem_classes=["cgw-card"]):
            chat_html = gr.HTML(value=render_history([]))
            qbox = gr.Textbox(label="질문 입력")
            send_btn = gr.Button("전송", variant="primary")
            logout_btn = gr.Button("로그아웃", variant="secondary")

    # 로그인 실행
    login_btn.click(
        login_web,
        [uid, pw],
        [state_profile, login_msg, login_page, signup_page, chat_page]
    )

    pw.submit(
        login_web,
        [uid, pw],
        [state_profile, login_msg, login_page, signup_page, chat_page]
    )

    # 화면 전환: 로그인 → 회원가입
    go_signup.click(
        lambda: (
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False)
        ),
        None, [login_page, signup_page, chat_page]
    )

    # 회원가입 실행 (버튼)
    signup_btn.click(
        register_user_web,
        [rid, rpw, race, country],
        [signup_msg, login_page, signup_page, chat_page]
    )

    # 회원가입 Enter 실행
    country.submit(
        register_user_web,
        [rid, rpw, race, country],
        [signup_msg, login_page, signup_page, chat_page]
    )

    # 화면 전환: 회원가입 → 로그인
    back_login.click(
        lambda: (
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False)
        ),
        None, [login_page, signup_page, chat_page]
    )

    # 채팅 전송
    send_btn.click(
        chat_process,
        [qbox, state_profile, state_history],
        [state_history, chat_html]
    ).then(lambda: "", None, [qbox])

    qbox.submit(
        chat_process,
        [qbox, state_profile, state_history],
        [state_history, chat_html]
    ).then(lambda: "", None, [qbox])

    # --------------------------------------------
    # 🔥 로그아웃 기능 (상태 + 입력값 + 채팅창 전체 초기화)
    # --------------------------------------------
    def logout_fn():
        return (
            None,                  # state_profile clear
            [],                    # state_history clear
            gr.update(visible=True),   # login page on
            gr.update(visible=False),  # signup page off
            gr.update(visible=False),  # chat page off
            "",                     # uid clear
            "",                     # pw clear
            "",                     # rid clear
            "",                     # rpw clear
            "",                     # race clear
            "",                     # country clear
            "",                     # qbox clear
            render_history([]),     # chat_html 초기화
            "",                     # login_msg clear
            ""                      # signup_msg clear
        )

    logout_btn.click(
        logout_fn,
        None,
        [
            state_profile,
            state_history,
            login_page,
            signup_page,
            chat_page,
            uid,
            pw,
            rid,
            rpw,
            race,
            country,
            qbox,
            chat_html,
            login_msg,
            signup_msg,
        ]
    )


# Launch
if __name__ == "__main__":
    demo.launch(
        share=True,
        allowed_paths=[BACKEND_DIR]
    )