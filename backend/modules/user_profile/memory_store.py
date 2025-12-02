import json
import os
from datetime import datetime, timedelta

class MemoryStore:
    def __init__(self, user_id, max_memory=50, time_limit_hours=24):
        """
        user_id : 사용자 폴더명
        max_memory : 최대 기억 개수 (초과 시 오래된 것 삭제)
        time_limit_hours : 대화 유지 시간 (기본 24시간)
        """
        self.file_path = os.path.join("users", user_id, "memory.jsonl")
        self.max_memory = max_memory
        self.time_limit = timedelta(hours=time_limit_hours)

    def save_message(self, message_dict):
        # 현재 시간 기준
        now = datetime.now()

        # 기존 기록 불러오기
        if os.path.exists(self.file_path):
            with open(self.file_path, "r", encoding="utf-8") as f:
                lines = [json.loads(line) for line in f if line.strip()]
        else:
            lines = []

        # 🔹 1️⃣ 시간 제한: 24시간 이내만 유지
        filtered = []
        for msg in lines:
            try:
                msg_time = datetime.strptime(msg["time"], "%Y-%m-%d %H:%M:%S")
                if now - msg_time <= self.time_limit:
                    filtered.append(msg)
            except Exception:
                # time 형식이 맞지 않으면 일단 유지
                filtered.append(msg)

        # 🔹 2️⃣ 새 메시지 추가
        filtered.append(message_dict)

        # 🔹 3️⃣ 개수 제한: 초과 시 오래된 것부터 삭제
        if len(filtered) > self.max_memory:
            filtered = filtered[-self.max_memory:]

        # 🔹 4️⃣ 다시 저장 (덮어쓰기)
        with open(self.file_path, "w", encoding="utf-8") as f:
            for msg in filtered:
                json.dump(msg, f, ensure_ascii=False)
                f.write("\n")

        print(f"[+] memory.jsonl 업데이트 완료 — 현재 {len(filtered)}개 대화 저장됨")

    def load_recent(self):
        """현재 유지 중인 모든 대화 불러오기"""
        if not os.path.exists(self.file_path):
            return []

        with open(self.file_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
