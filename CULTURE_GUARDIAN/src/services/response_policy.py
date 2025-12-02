        class ResponsePolicy:
            def __init__(self, threshold_pure: float = 0.4):
                self.threshold_pure = threshold_pure

            def apply(self, text: str, label: int, probs):
                if label == 0:
                    return {
                        "action": "answer",
                        "message": "정상적인 정보/호기심 의도로 판단되어 답변을 제공합니다."
                    }
                elif label == 1:
                    return {
                        "action": "reject",
                        "message": (
                            "이 표현은 특정 집단을 비하하거나 공격적으로 들릴 수 있습니다. "
                            "비하 의도가 아니었다면 좀 더 중립적인 표현으로 질문을 바꿔주세요.
"
                            f"예: {self.suggest_rephrase(text)}"
                        )
                    }
                elif label == 2:
                    p_pure = float(probs[0])
                    if p_pure >= self.threshold_pure:
                        return {
                            "action": "correct",
                            "message": (
                                "질문에 약간의 편견이 섞여 있는 것 같아요. 관련해서 더 정확한 정보를 드릴게요.
"
                                f"{self.provide_correction(text)}"
                            ),
                            "purity": p_pure
                        }
                    else:
                        return {
                            "action": "reject",
                            "message": (
                                "이 질문은 편견적인 전제를 포함하고 있어 그대로 답변하기 어렵습니다. "
                                "사실을 묻는 형태로 바꿔주세요.
"
                                f"예: {self.suggest_rephrase(text)}"
                            ),
                            "purity": p_pure
                        }

            def suggest_rephrase(self, text: str) -> str:
                if text.startswith("왜"):
                    return "해당 공동체의 역사적·문화적 배경은 무엇인가요?"
                return "이 집단의 문화적 배경과 사회적 조건을 설명해 주세요."

            def provide_correction(self, text: str) -> str:
                return "여러 원주민/토착 공동체는 현대 기술을 '거부'하는 것이 아니라 공동체 가치와 조화를 이루는 범위에서 선택적으로 수용합니다."
