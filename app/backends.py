"""The real model backend. torch and transformers are imported lazily, so the rest of the package
(and its tests) work without them."""
from typing import List, Sequence

import numpy as np


class HFBackend:
    """A fine-tuned Hugging Face sequence-classification model (the folder written by the training notebook)."""

    def __init__(self, path: str, max_len: int = 128):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        id2label = self.model.config.id2label
        self.labels: List[str] = [name for _, name in sorted(((int(i), n) for i, n in id2label.items()))]

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        torch = self._torch
        enc = self.tokenizer(list(texts), truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
        inputs = {k: v for k, v in enc.items() if k != "token_type_ids"}      # as in training: ids and attention mask only
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        return torch.softmax(logits.float(), dim=-1).cpu().numpy()
