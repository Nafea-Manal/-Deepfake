"""Tests de l'API Flask (chargement réel des modèles)."""

from __future__ import annotations

import io

import pytest

torch = pytest.importorskip("torch")

import app as application  # noqa: E402
from PIL import Image  # noqa: E402

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def client():
    application.load_runtime()
    application.app.config.update(TESTING=True)
    return application.app.test_client()


def _upload(client, data: bytes, name: str = "sample.jpg"):
    return client.post(
        "/api/predict",
        data={"file": (io.BytesIO(data), name)},
        content_type="multipart/form-data",
    )


def test_health_reports_models(client):
    response = client.get("/health")
    payload = response.get_json()

    assert response.status_code in (200, 503)
    assert "models" in payload and "model_card" in payload
    assert payload["model_card"]["img_size"] == application.FAV.img_size
    if response.status_code == 503:
        pytest.skip(f"chargement partiel : {payload['errors']}")
    assert payload["models"]["face_detector"] is True


def test_index_renders_the_upload_form(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Run Analysis" in response.data
    assert b"PIPELINE D'INF" in response.data
    assert b"AUC validation" in response.data


def test_predict_returns_face_and_voice(client, real_sample):
    response = _upload(client, real_sample.read_bytes())
    payload = response.get_json()

    assert response.status_code == 200, payload
    assert payload["status"] == "success"
    assert set(payload["models"]) == {"visage", "voix"}
    assert payload["faces_detected"] >= 1
    assert len(payload["frame_scores"]) == 1
    face = payload["models"]["visage"]
    voice = payload["models"]["voix"]
    assert 0.0 <= face["score"] <= 1.0
    assert face["verdict"] in {"REAL", "FAKE"}
    assert "confidence" not in face and "prob_fake" not in face and "prob_real" not in face
    assert voice["verdict"] == "—"
    assert "confidence" not in voice and voice["score"] is None


def test_predict_is_deterministic(client, fake_sample):
    first = _upload(client, fake_sample.read_bytes()).get_json()
    second = _upload(client, fake_sample.read_bytes()).get_json()

    if first["models"]["visage"]["verdict"] == "—":
        pytest.skip("modèle visage indisponible")
    assert first["models"]["visage"]["score"] == second["models"]["visage"]["score"]


def test_missing_file_is_rejected(client):
    response = client.post("/api/predict", data={}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert response.get_json()["error"] == "missing_file"


def test_image_without_face_returns_422(client):
    buffer = io.BytesIO()
    Image.new("RGB", (256, 256), (90, 90, 90)).save(buffer, format="PNG")
    response = _upload(client, buffer.getvalue(), "flat.png")

    assert response.status_code == 422
    assert response.get_json()["error"] == "no_face"


def test_unreadable_file_returns_400(client):
    response = _upload(client, b"definitely not an image", "broken.bin")
    assert response.status_code == 400
    assert response.get_json()["error"] == "unreadable"


def test_api_404_is_json(client):
    response = client.get("/api/unknown")
    assert response.status_code == 404
    assert response.get_json()["error"] == "not_found"


def test_payload_too_large_returns_413(client):
    original = application.app.config["MAX_CONTENT_LENGTH"]
    application.app.config["MAX_CONTENT_LENGTH"] = 1024
    try:
        response = _upload(client, b"x" * 4096, "big.jpg")
        assert response.status_code == 413
    finally:
        application.app.config["MAX_CONTENT_LENGTH"] = original


def test_demo_without_test_video_returns_404(client, monkeypatch, tmp_path):
    monkeypatch.setattr(application, "DEMO_DIR", tmp_path)
    response = client.post("/demo")
    assert response.status_code == 404


def test_demo_uses_a_test_video(client, monkeypatch, tmp_path):
    (tmp_path / "ERREUR_vraieC_prediteB_test.mp4").write_bytes(b"stub")
    monkeypatch.setattr(application, "DEMO_DIR", tmp_path)
    monkeypatch.setattr(
        application,
        "analyze_video_bytes",
        lambda data, truth=None: application._assemble(
            {"verdict": "REAL", "score": 0.1, "threshold": 0.45, "latency_ms": 1.0},
            {"verdict": "FAKE", "score": 0.9, "threshold": 0.7, "latency_ms": 1.0},
            "B",
            8,
            8,
            __import__("numpy").zeros((224, 224, 3), dtype="uint8"),
            truth,
        ),
    )

    response = client.post("/demo")
    assert response.status_code == 200
    assert "catégorie C".encode("utf-8") in response.data
    assert "prédiction du notebook : B".encode("utf-8") in response.data
    assert b"Cat\xc3\xa9gorie <strong" in response.data
    assert b"Confidence" not in response.data
    assert b"0,0 %" not in response.data


def test_demo_hors_dataset_states_model_not_validated(client, monkeypatch, tmp_path):
    (tmp_path / "HORS_fakeavceleb_clip.mp4").write_bytes(b"stub")
    monkeypatch.setattr(application, "DEMO_DIR", tmp_path)
    monkeypatch.setattr(
        application,
        "analyze_video_bytes",
        lambda data, truth=None: application._assemble(
            {"verdict": "REAL", "score": 0.1, "threshold": 0.45, "latency_ms": 1.0},
            {"verdict": "REAL", "score": 0.2, "threshold": 0.7, "latency_ms": 1.0},
            "A",
            8,
            8,
            __import__("numpy").zeros((224, 224, 3), dtype="uint8"),
            truth,
        ),
    )

    response = client.post("/demo-hors")
    assert response.status_code == 200
    assert "le modèle n'a pas été validé sur ce type de vidéo".encode("utf-8") in response.data
