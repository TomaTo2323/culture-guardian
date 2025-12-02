import os
import json

def register_user():
    print("=== 🧾 회원가입을 시작합니다 ===")
    user_id = input("아이디: ").strip()
    password = input("비밀번호: ").strip()
    race = input("인종 입력: ").strip()
    country = input("국가 입력: ").strip()

    # 유저 폴더 경로
    user_dir = os.path.join("users", user_id)

    # 🚫 중복 방지
    if os.path.exists(user_dir):
        print(f"[!] 아이디 '{user_id}'는 이미 존재합니다. 다른 아이디를 사용해주세요.")
        return None

    # 🗂️ 유저 폴더 생성
    os.makedirs(user_dir, exist_ok=True)

    # 1️⃣ profile.json 생성
    profile_data = {
        "user_id": user_id,
        "password": password,
        "race": race,
        "country": country
    }
    with open(os.path.join(user_dir, "profile.json"), "w", encoding="utf-8") as f:
        json.dump(profile_data, f, ensure_ascii=False, indent=2)

    # 2️⃣ memory.jsonl (빈 파일)
    open(os.path.join(user_dir, "memory.jsonl"), "w", encoding="utf-8").close()

    # 3️⃣ preferences.json (초기화)
    with open(os.path.join(user_dir, "preferences.json"), "w", encoding="utf-8") as f:
        json.dump({}, f, ensure_ascii=False, indent=2)

    print(f"[+] 회원가입 완료! '{user_dir}' 폴더가 생성되었습니다.")
    return profile_data
