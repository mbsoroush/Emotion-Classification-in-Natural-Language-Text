import json
import tempfile
from pathlib import Path

from app.loader import load_default_predictor, read_metrics
from tests.fakes import FakeBackend

LABELS = ["ANGRY", "FEAR", "HAPPY", "HATE", "OTHER", "SAD", "SURPRISE"]


def factory(path, max_len):
    return FakeBackend(LABELS, "HAPPY")


def make_models_dir(root, names):
    for name in names:
        (Path(root) / name).mkdir(parents=True)
        (Path(root) / name / "config.json").write_text("{}")


def test_only_fabert_present_gives_only_fast_mode():
    with tempfile.TemporaryDirectory() as d:
        make_models_dir(d, ["fabert"])
        p = load_default_predictor(d, backend_factory=factory)
        assert p.available_modes() == ["fast"]


def test_both_models_give_both_modes():
    with tempfile.TemporaryDirectory() as d:
        make_models_dir(d, ["fabert", "tooka_large"])
        assert load_default_predictor(d, backend_factory=factory).available_modes() == ["fast", "accurate"]


def test_empty_folder_gives_a_predictor_that_is_not_ready():
    with tempfile.TemporaryDirectory() as d:
        assert not load_default_predictor(d, backend_factory=factory).ready


def test_metrics_file_is_reduced_to_the_two_modes():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "test_metrics.json").write_text(json.dumps({"systems": {
            "FaBERT, fast mode": {"test_macro_f1": 0.7, "ci95": [0.6, 0.8], "test_accuracy": 0.7},
            "FaBERT + TookaBERT-Large, accurate mode": {"test_macro_f1": 0.8, "ci95": [0.7, 0.9], "test_accuracy": 0.8},
            "FaBERT, 3-seed average": {"test_macro_f1": 0.75, "ci95": [0.7, 0.8], "test_accuracy": 0.75}}}))
        m = read_metrics(Path(d) / "test_metrics.json")
        assert set(m) == {"fast", "accurate"} and m["fast"]["test_macro_f1"] == 0.7


def test_missing_or_broken_metrics_file_is_ignored():
    with tempfile.TemporaryDirectory() as d:
        assert read_metrics(Path(d) / "nope.json") == {}
        (Path(d) / "bad.json").write_text("not json")
        assert read_metrics(Path(d) / "bad.json") == {}


def test_preprocessing_fingerprint_match_mismatch_and_unknown():
    from app.loader import preprocess_fingerprint
    with tempfile.TemporaryDirectory() as d:
        make_models_dir(d, ["fabert"])
        assert load_default_predictor(d, backend_factory=factory).extra_info["preprocessing_matches_training"] is None
        (Path(d) / "test_metrics.json").write_text(json.dumps({"systems": {}, "preprocess_sha256": preprocess_fingerprint()}))
        assert load_default_predictor(d, backend_factory=factory).extra_info["preprocessing_matches_training"] is True
        (Path(d) / "test_metrics.json").write_text(json.dumps({"systems": {}, "preprocess_sha256": "0" * 64}))
        p = load_default_predictor(d, backend_factory=factory)
        assert p.extra_info["preprocessing_matches_training"] is False and p.info()["preprocessing_matches_training"] is False
