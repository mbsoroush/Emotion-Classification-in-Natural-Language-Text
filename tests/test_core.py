import pytest

from app.core import EmotionPredictor, EmptyAfterPreprocessing, ModeNotAvailable
from tests.fakes import FakeBackend

LABELS = ["ANGRY", "FEAR", "HAPPY", "HATE", "OTHER", "SAD", "SURPRISE"]
MODES = {"fast": ["fabert"], "accurate": ["fabert", "tooka_large"]}


def make(backends, preprocess=lambda t: t.strip()):
    return EmotionPredictor(backends, MODES, preprocess)


def test_fast_mode_uses_only_the_first_model():
    fa, tk = FakeBackend(LABELS, "HAPPY"), FakeBackend(LABELS, "SAD")
    p = make({"fabert": fa, "tooka_large": tk})
    result = p.predict(["سلام"], "fast")[0]
    assert result["label"] == "HAPPY" and tk.calls == []
    assert abs(sum(result["probabilities"].values()) - 1) < 1e-9


def test_accurate_mode_averages_probabilities():
    fa, tk = FakeBackend(LABELS, "HAPPY", 0.8), FakeBackend(LABELS, "HAPPY", 0.6)
    result = make({"fabert": fa, "tooka_large": tk}).predict(["سلام"], "accurate")[0]
    assert result["label"] == "HAPPY" and abs(result["confidence"] - 0.7) < 1e-9


def test_accurate_mode_can_change_the_decision():
    fa, tk = FakeBackend(LABELS, "HAPPY", 0.45), FakeBackend(LABELS, "SAD", 0.9)
    result = make({"fabert": fa, "tooka_large": tk}).predict(["سلام"], "accurate")[0]
    assert result["label"] == "SAD"


def test_unavailable_mode_is_reported():
    p = make({"fabert": FakeBackend(LABELS, "HAPPY")})
    assert p.available_modes() == ["fast"] and p.ready
    with pytest.raises(ModeNotAvailable):
        p.predict(["سلام"], "accurate")


def test_no_models_means_not_ready():
    p = make({})
    assert not p.ready and p.available_modes() == []


def test_models_with_different_label_order_are_rejected():
    with pytest.raises(ValueError):
        make({"fabert": FakeBackend(LABELS, "HAPPY"), "tooka_large": FakeBackend(LABELS[::-1], "HAPPY")})


def test_text_that_is_empty_after_preprocessing_is_rejected():
    p = EmotionPredictor({"fabert": FakeBackend(LABELS, "HAPPY")}, MODES, lambda t: "")
    with pytest.raises(EmptyAfterPreprocessing):
        p.predict(["http://example.com"], "fast")


def test_backend_receives_the_preprocessed_text():
    fa = FakeBackend(LABELS, "HAPPY")
    p = make({"fabert": fa}, preprocess=lambda t: t.upper())
    out = p.predict(["abc"], "fast")[0]
    assert fa.calls == [["ABC"]] and out["processed_text"] == "ABC"


def test_batch_returns_one_result_per_text():
    p = make({"fabert": FakeBackend(LABELS, "FEAR")})
    assert [r["label"] for r in p.predict(["a", "b", "c"], "fast")] == ["FEAR"] * 3
