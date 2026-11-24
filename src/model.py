import torch.nn as nn
from transformers import AutoConfig, AutoModel


class EmotionClassifier(nn.Module):
    """ViSoBERT -> pooler_output -> Dropout(0.2) -> emotion head Linear(hidden, 28).

    M0: exactly the official baseline.
    M1/M2 (count_head=True): a second head Linear(hidden, K) on the SAME shared representation h
    predicts the cardinality distribution Q(k|x), k = 1..K. Both heads and the encoder are trained jointly.
    M2_Gating (use_gating=True): count distribution Q modulates the emotion representation h.
    """

    def __init__(self, model_name="uitnlp/visobert", n_classes=28, dropout=0.2,
                 hidden_dropout=0.1, attn_dropout=0.1, count_head=False, n_counts=5,
                 use_gating=False):
        super().__init__()
        cfg = AutoConfig.from_pretrained(model_name, hidden_dropout_prob=hidden_dropout,
                                         attention_probs_dropout_prob=attn_dropout)
        self.bert = AutoModel.from_pretrained(model_name, config=cfg)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(self.bert.config.hidden_size, n_classes)
        self.count_fc = nn.Linear(self.bert.config.hidden_size, n_counts) if count_head else None
        self.use_gating = bool(use_gating and count_head)
        if self.use_gating:
            self.gate = nn.Sequential(
                nn.Linear(n_counts, self.bert.config.hidden_size // 4),
                nn.ReLU(),
                nn.Linear(self.bert.config.hidden_size // 4, self.bert.config.hidden_size),
                nn.Sigmoid()
            )

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        h = self.drop(out.pooler_output)
        res = {}
        if self.count_fc is not None:
            ql = self.count_fc(h)
            res["count_logits"] = ql
            if self.use_gating:
                q = ql.softmax(-1)
                gamma = self.gate(q)
                h = h * (1.0 + gamma)
        res["logits"] = self.fc(h)
        return res
