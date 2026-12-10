"""Model-independent prediction logic (pure Python and numpy, no web framework, no torch).

A *backend* turns preprocessed texts into class probabilities. A *mode* is a list of backends whose
probabilities are averaged. Keeping this layer free of torch makes it testable without model weights.
"""
import threading
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np


class ModeNotAvailable(Exception):
    """The requested mode needs a model that is not loaded."""


class EmptyAfterPreprocessing(ValueError):
    """The text has no content left after preprocessing (for example it was only a URL)."""


class EmotionPredictor:
    def __init__(
        self,
        backends: Mapping[str, object],
        modes: Mapping[str, Sequence[str]],
        preprocess: Callable[[str], str],
        metrics: Optional[Mapping[str, dict]] = None,
        max_len: int = 128,
    ):
        self.backends = dict(backends)
        self.modes = {mode: list(keys) for mode, keys in modes.items()}
        self.preprocess = preprocess
        self.metrics = dict(metrics or {})
        self.max_len = max_len
        self.extra_info: dict = {}               # facts the loader attaches, shown by /model-info
        self._lock = threading.Lock()          # one forward pass at a time keeps latency predictable on a small CPU
        label_orders = {tuple(b.labels) for b in self.backends.values()}
        if len(label_orders) > 1:
            raise ValueError("the loaded models disagree on the label order")
        self.labels: List[str] = list(next(iter(label_orders))) if label_orders else []

    # ------------------------------------------------------------------ state
    def available_modes(self) -> List[str]:
        return [m for m, keys in self.modes.items() if keys and all(k in self.backends for k in keys)]

    @property
    def ready(self) -> bool:
        return "fast" in self.available_modes()

    def info(self) -> dict:
        return {
            "modes": {m: {"models": keys, "available": m in self.available_modes()} for m, keys in self.modes.items()},
            "labels": self.labels,
            "max_length": self.max_len,
            "preprocessing": "norm (character normalisation, see app/preprocess.py)",
            "test_metrics": self.metrics or None,
            **self.extra_info,
        }

    # ------------------------------------------------------------- prediction
    def predict(self, texts: Sequence[str], mode: str = "fast") -> List[dict]:
        if mode not in self.available_modes():
            raise ModeNotAvailable(mode)
        processed = [self.preprocess(t) for t in texts]
        if any(not p.strip() for p in processed):
            raise EmptyAfterPreprocessing("the text has no content left after preprocessing")
        with self._lock:
            probs = np.mean([self.backends[k].predict_proba(processed) for k in self.modes[mode]], axis=0)
        results = []
        for text, row in zip(processed, probs):
            best = int(np.argmax(row))
            results.append({
                "label": self.labels[best],
                "confidence": float(row[best]),
                "probabilities": {label: float(p) for label, p in zip(self.labels, row)},
                "processed_text": text,
                "mode": mode,
            })
        return results
