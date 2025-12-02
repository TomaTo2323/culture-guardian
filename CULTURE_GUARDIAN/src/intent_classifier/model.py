import os
import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig


class IntentClassifier(nn.Module):
    def __init__(self, model_name_or_dir: str, num_labels: int = 3, dropout: float = 0.1):
        """
        model_name_or_dir: 허깅페이스 모델 이름 또는 save_pretrained 경로
        """
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name_or_dir)
        self.config.num_labels = num_labels

        # ✅ KoBERT 호환 (trust_remote_code)
        self.backbone = AutoModel.from_pretrained(
            model_name_or_dir,
            config=self.config,
            trust_remote_code=True
        )

        hidden_size = self.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        pooled = (
            outputs.pooler_output
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None
            else outputs.last_hidden_state[:, 0]
        )
        x = self.dropout(pooled)
        logits = self.classifier(x)

        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)

        return {"loss": loss, "logits": logits}

    # -------------------------------------------------------
    # ✅ HF 호환 저장 + PyTorch 단일 파일 저장 둘 다 지원
    # -------------------------------------------------------
    def save_pretrained(self, save_directory: str, save_pt: bool = True):
        os.makedirs(save_directory, exist_ok=True)
        self.config.save_pretrained(save_directory)
        torch.save(self.state_dict(), os.path.join(save_directory, "pytorch_model.bin"))
        if save_pt:
            torch.save(self.state_dict(), os.path.join(save_directory, "best_model.pt"))

    @classmethod
    def from_pretrained(cls, load_directory: str, dropout: float = 0.1):
        config = AutoConfig.from_pretrained(load_directory)
        model = cls(load_directory, num_labels=config.num_labels, dropout=dropout)
        state_dict = torch.load(
            os.path.join(load_directory, "pytorch_model.bin"),
            map_location="cpu"
        )
        model.load_state_dict(state_dict)
        return model


# -------------------------------------------------------
# ✅ 평가/서빙용 편의 함수
# -------------------------------------------------------
def load_model_and_tokenizer(model_dir_or_name: str, num_labels: int = 3, dropout: float = 0.1):
    from transformers import AutoTokenizer
    model = IntentClassifier(model_dir_or_name, num_labels=num_labels, dropout=dropout)
    tokenizer = AutoTokenizer.from_pretrained(model_dir_or_name, use_fast=False, trust_remote_code=True)
    return model, tokenizer