"""Stand-ins for the real models, so that tests need neither torch nor model weights."""
import numpy as np


class FakeBackend:
    """Returns fixed class probabilities: `favourite` gets `strength`, the rest share the remainder."""

    def __init__(self, labels, favourite, strength=0.7):
        self.labels = list(labels)
        self.favourite = favourite
        self.strength = strength
        self.calls = []

    def predict_proba(self, texts):
        self.calls.append(list(texts))
        k = len(self.labels)
        row = np.full(k, (1 - self.strength) / (k - 1))
        row[self.labels.index(self.favourite)] = self.strength
        return np.tile(row, (len(texts), 1))
