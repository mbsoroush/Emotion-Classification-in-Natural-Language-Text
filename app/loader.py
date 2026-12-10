"""Builds the predictor from a models folder (the `artifacts/` output of the training notebook)."""
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Callable, Optional

from .core import EmotionPredictor
from .preprocess import preprocess

log = logging.getLogger("app")

MODEL_DIRS = {"fabert": "fabert", "tooka_large": "tooka_large"}      # key -> sub-folder of the models folder
MODES = {"fast": ["fabert"], "accurate": ["fabert", "tooka_large"]}  # fixed before the test file was scored


def _hf_backend(path: str, max_len: int):
    from .backends import HFBackend
    return HFBackend(path, max_len=max_len)


def preprocess_fingerprint() -> str:
    """SHA-256 of app/preprocess.py with normalised line endings (the notebook stores the same value in test_metrics.json)."""
    text = (Path(__file__).parent / "preprocess.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_metrics_file(path: Path) -> dict:
    """The raw content of test_metrics.json written by the notebook ({} if it is missing or unreadable)."""
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("could not read %s", path)
        return {}


def reduce_metrics(raw: dict) -> dict:
    """Keep the measured test results of the two modes."""
    out = {}
    for name, values in raw.get("systems", {}).items():
        for mode in MODES:
            if f"{mode} mode" in name:
                out[mode] = {"system": name, **values}
    return out


def read_metrics(path: Path) -> dict:
    return reduce_metrics(read_metrics_file(path))


def load_default_predictor(models_dir: Optional[str] = None, max_len: int = 128,
                           backend_factory: Optional[Callable] = None) -> EmotionPredictor:
    root = Path(models_dir or os.getenv("MODELS_DIR", "models"))
    factory = backend_factory or _hf_backend
    backends = {}
    for key, sub in MODEL_DIRS.items():
        path = root / sub
        if (path / "config.json").exists():
            log.info("loading %s from %s", key, path)
            backends[key] = factory(str(path), max_len)
        else:
            log.warning("model folder %s not found: modes that need '%s' are unavailable", path, key)
    raw = read_metrics_file(root / "test_metrics.json")
    predictor = EmotionPredictor(backends, MODES, preprocess, metrics=reduce_metrics(raw), max_len=max_len)
    if "preprocess_sha256" in raw:
        matches = raw["preprocess_sha256"] == preprocess_fingerprint()
        predictor.extra_info["preprocessing_matches_training"] = matches
        if not matches:
            log.warning("app/preprocess.py differs from the preprocessing code used for training: predictions may be unreliable")
    else:
        predictor.extra_info["preprocessing_matches_training"] = None      # unknown: no fingerprint available
    log.info("ready modes: %s", predictor.available_modes() or "none")
    return predictor
