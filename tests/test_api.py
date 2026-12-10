"""HTTP tests with a fake predictor. They need fastapi and httpx but no torch and no model weights."""
from fastapi.testclient import TestClient

from app.core import EmotionPredictor
from app.main import create_app
from tests.fakes import FakeBackend

LABELS = ["ANGRY", "FEAR", "HAPPY", "HATE", "OTHER", "SAD", "SURPRISE"]
MODES = {"fast": ["fabert"], "accurate": ["fabert", "tooka_large"]}


def client_for(backends):
    predictor = EmotionPredictor(backends, MODES, lambda t: t.strip(), metrics={"fast": {"test_macro_f1": 0.7}})
    return TestClient(create_app(predictor))      # use as a context manager so that the start-up code runs


def full_backends():
    return {"fabert": FakeBackend(LABELS, "HAPPY"), "tooka_large": FakeBackend(LABELS, "HAPPY")}


def test_health_ok():
    with client_for(full_backends()) as client:
        response = client.get("/health")
        assert response.status_code == 200 and response.json()["available_modes"] == ["fast", "accurate"]


def test_health_reports_missing_models():
    with client_for({}) as client:
        response = client.get("/health")
        assert response.status_code == 503 and response.json()["status"] == "no_models"


def test_predict_returns_label_probabilities_and_latency():
    with client_for(full_backends()) as client:
        body = client.post("/predict", json={"text": "امروز خیلی خوشحالم", "mode": "fast"}).json()
        assert body["label"] == "HAPPY" and set(body["probabilities"]) == set(LABELS)
        assert 0 < body["confidence"] <= 1 and body["latency_ms"] >= 0 and body["mode"] == "fast"


def test_default_mode_is_fast():
    with client_for(full_backends()) as client:
        assert client.post("/predict", json={"text": "سلام"}).json()["mode"] == "fast"


def test_blank_text_is_rejected():
    with client_for(full_backends()) as client:
        assert client.post("/predict", json={"text": "   "}).status_code == 422


def test_overlong_text_is_rejected():
    with client_for(full_backends()) as client:
        assert client.post("/predict", json={"text": "الف" * 2001}).status_code == 422


def test_unknown_mode_is_rejected():
    with client_for(full_backends()) as client:
        assert client.post("/predict", json={"text": "سلام", "mode": "turbo"}).status_code == 422


def test_unavailable_mode_gives_503():
    with client_for({"fabert": FakeBackend(LABELS, "HAPPY")}) as client:
        response = client.post("/predict", json={"text": "سلام", "mode": "accurate"})
        assert response.status_code == 503 and "not available" in response.json()["detail"]


def test_batch_endpoint():
    with client_for(full_backends()) as client:
        body = client.post("/predict/batch", json={"texts": ["سلام", "خداحافظ"], "mode": "fast"}).json()
        assert len(body["predictions"]) == 2 and body["mode"] == "fast"


def test_batch_limits():
    with client_for(full_backends()) as client:
        assert client.post("/predict/batch", json={"texts": []}).status_code == 422
        assert client.post("/predict/batch", json={"texts": ["الف"] * 33}).status_code == 422


def test_model_info_lists_modes_labels_and_metrics():
    with client_for(full_backends()) as client:
        info = client.get("/model-info").json()
        assert info["labels"] == LABELS and info["modes"]["accurate"]["available"] is True
        assert info["test_metrics"]["fast"]["test_macro_f1"] == 0.7


def test_web_page_is_served():
    with client_for(full_backends()) as client:
        response = client.get("/")
        assert response.status_code == 200 and 'dir="rtl"' in response.text
        assert client.get("/static/app.js").status_code == 200
