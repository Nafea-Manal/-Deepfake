"""Détection de deepfakes FakeAVCeleb : EfficientNet-B0 (visage) + CNN log-mel (voix)."""

from __future__ import annotations

import base64
import io
import logging
import os
import random
import re
import socket
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from flask import Flask, flash, jsonify, redirect, render_template, request
from PIL import Image

from deepfake.config import (
    BASE_DIR,
    DEFAULT_MEAN,
    DEFAULT_STD,
    load_fakeav_card,
    load_fakeav_metrics,
)
from deepfake.face import FaceDetector, FaceDetectorUnavailable, largest_face
from deepfake.fakeav import (
    AudioDecodeError,
    CATEGORY_LABELS,
    categorize,
    crop_face_array,
    decode_video,
    load_fakeav_model,
)
from deepfake.preprocess import ImageDecodeError, open_image, to_rgb

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s  %(levelname)-7s %(name)s : %(message)s",
)
log = logging.getLogger("deepfake.app")

FAV = load_fakeav_card()
METRICS = load_fakeav_metrics(FAV)
DEMO_DIR = BASE_DIR / "demo_videos"
HORS_DATASET_PREFIX = "HORS_"

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-only-change-me")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024


class NoFaceDetected(Exception):
    """Aucun visage exploitable dans l'image."""


class FaceDetectorMissing(Exception):
    """Le détecteur de visages de repli n'est pas disponible."""


class VideoDecodeError(Exception):
    """Le fichier est une vidéo mais aucune frame n'a pu être lue."""


@dataclass
class RuntimeState:
    face: object | None = None
    voice: object | None = None
    detector: FaceDetector | None = None
    errors: dict[str, str] = field(default_factory=dict)
    device: str = "cpu"
    torch_version: str = "N/A"
    av_version: str = "N/A"
    audio_available: bool = False


_state = RuntimeState()
_state_lock = threading.Lock()
_inference_lock = threading.Lock()
_loaded = False


def pick_device():
    """CUDA → MPS → CPU."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_runtime() -> RuntimeState:
    """Charge les deux modèles une seule fois ; les erreurs sont exposées."""
    global _loaded
    with _state_lock:
        if _loaded:
            return _state
        _loaded = True

        try:
            import torch

            _state.torch_version = torch.__version__
            _state.device = str(pick_device())
        except ImportError as exc:
            _state.errors["torch"] = f"PyTorch indisponible : {exc}"
            log.error("PyTorch indisponible : %s", exc)

        if "torch" not in _state.errors:
            for kind, attribute, path, label in (
                ("visage", "face", FAV.face_path, "EfficientNet-B0"),
                ("voix", "voice", FAV.voice_path, "CNN voix"),
            ):
                if path is None:
                    _state.errors[kind] = "Dossier resultats_fakeav introuvable"
                    continue
                try:
                    model = load_fakeav_model(kind, path, _state.device)
                    setattr(_state, attribute, model)
                    log.info("%s chargé sur %s", label, _state.device)
                except Exception as exc:
                    _state.errors[kind] = f"{type(exc).__name__}: {exc}"
                    log.error("Échec du chargement %s : %s", kind, exc, exc_info=True)

        try:
            import av

            _state.av_version = av.__version__
            _state.audio_available = True
        except ImportError as exc:
            _state.errors["audio"] = f"PyAV indisponible : {exc}"
            log.error("PyAV indisponible : %s", exc)

        try:
            detector = FaceDetector()
            detector.load()
            _state.detector = detector
        except (FaceDetectorUnavailable, ImportError) as exc:
            log.warning("Détecteur de repli indisponible : %s", exc)

        return _state


def format_prediction(score: float, threshold: float) -> dict:
    """Convertit le score brut du modèle en verdict ; aucune probabilité n'est inférée."""
    value = float(np.clip(score, 0.0, 1.0))
    return {
        "verdict": "FAKE" if value >= threshold else "REAL",
        "score": round(value, 4),
        "threshold": threshold,
        "latency_ms": 0.0,
    }


def _unavailable(reason: str, threshold: float) -> dict:
    return {
        "verdict": "—",
        "score": None,
        "threshold": threshold,
        "latency_ms": 0.0,
        "error": reason,
    }


def _predict_face_scores(images: np.ndarray) -> list[float]:
    import torch

    state = load_runtime()
    if state.face is None:
        raise RuntimeError(state.errors.get("visage", "EfficientNet indisponible"))

    array = np.ascontiguousarray(np.asarray(images, dtype=np.float32)) / 255.0
    tensor = torch.from_numpy(array).permute(0, 3, 1, 2)
    mean = torch.tensor(DEFAULT_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(DEFAULT_STD, dtype=torch.float32).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std

    scores: list[float] = []
    with torch.inference_mode():
        for chunk in tensor.split(16):
            batch = chunk.contiguous(memory_format=torch.channels_last).to(state.device)
            scores.extend(torch.sigmoid(state.face(batch)).flatten().float().cpu().tolist())
    return [float(score) for score in scores]


def _predict_voice(mel: np.ndarray) -> float:
    import torch

    state = load_runtime()
    if state.voice is None:
        raise RuntimeError(state.errors.get("voix", "CNN voix indisponible"))

    tensor = torch.from_numpy(np.ascontiguousarray(mel, dtype=np.float32))[None, None]
    tensor = ((tensor - 0.5) / 0.25).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        logits = state.voice(tensor.to(state.device))
    return float(torch.sigmoid(logits).squeeze().item())


def _run_model(
    name: str, data: np.ndarray, threshold: float
) -> tuple[dict, float | None, list[float]]:
    """Inférence chronométrée, avec repli CPU explicite si le backend GPU échoue."""

    def predict():
        if name == "visage":
            values = _predict_face_scores(data)
            return float(np.mean(values)) if values else 0.0, values
        probability = _predict_voice(data)
        return probability, [probability]

    state = load_runtime()
    try:
        started = time.perf_counter()
        probability, scores = predict()
        elapsed = (time.perf_counter() - started) * 1000.0
    except Exception as exc:
        log.error("Inférence %s en échec : %s", name, exc)
        if state.device != "cpu":
            previous = state.device
            try:
                if state.face is not None:
                    state.face.to("cpu")
                if state.voice is not None:
                    state.voice.to("cpu")
                state.device = "cpu"
                started = time.perf_counter()
                probability, scores = predict()
                elapsed = (time.perf_counter() - started) * 1000.0
                log.warning("Modèles basculés sur CPU après échec du backend %s", previous)
            except Exception as fallback_exc:
                return (
                    _unavailable(f"{type(fallback_exc).__name__}: {fallback_exc}", threshold),
                    None,
                    [],
                )
        else:
            return _unavailable(f"{type(exc).__name__}: {exc}", threshold), None, []

    result = format_prediction(probability, threshold)
    result["latency_ms"] = round(elapsed, 1)
    return result, probability, scores


def encode_preview(face: np.ndarray | Image.Image, quality: int = 92) -> str:
    buffer = io.BytesIO()
    image = face if isinstance(face, Image.Image) else Image.fromarray(face)
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode()


def encode_mel_preview(mel: np.ndarray, width: int = 320, height: int = 96) -> str:
    from PIL import ImageOps

    array = np.clip(np.asarray(mel, dtype=np.float32).T * 255.0, 0, 255).astype(np.uint8)
    image = Image.fromarray(array).resize((width, height), Image.Resampling.BILINEAR)
    image = ImageOps.colorize(image, black="#0b1710", white="#34d399")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def _consensus(first: dict, second: dict) -> bool | None:
    verdicts = {first["verdict"], second["verdict"]}
    if "—" in verdicts:
        return None
    return first["verdict"] == second["verdict"]


def crop_for_image(image: Image.Image, state: RuntimeState) -> tuple[np.ndarray, int]:
    """Recadrage Haar du notebook, avec repli YuNet si aucun visage n'est trouvé."""
    rgb = to_rgb(image)
    try:
        crop, _, found = crop_face_array(rgb, FAV.img_size)
        if found:
            return crop, 1
    except Exception as exc:
        log.warning("Recadrage Haar indisponible : %s", exc)

    if state.detector is None:
        raise FaceDetectorMissing(
            state.errors.get("face_detector", "Détecteur de visages indisponible.")
        )
    face, _, count = largest_face(rgb, state.detector, 0.25)
    if face is None:
        raise NoFaceDetected(
            "Aucun visage détecté. Utilisez une photo ou une vidéo où le visage est visible."
        )
    return np.asarray(face.resize((FAV.img_size, FAV.img_size), Image.Resampling.BILINEAR)), count


def _assemble(
    face_result,
    voice_result,
    category,
    faces,
    frames,
    image,
    truth,
    face_scores=None,
    mel_b64=None,
    demo_source=None,
    hors_dataset=False,
):
    verdict_global = None
    if category == "A":
        verdict_global = "REAL"
    elif category in ("B", "C", "D"):
        verdict_global = "FAKE"

    return {
        "visage": face_result,
        "voix": voice_result,
        "consensus": _consensus(face_result, voice_result),
        "categorie": category,
        "categorie_libelle": CATEGORY_LABELS.get(category) if category else None,
        "verdict_global": verdict_global,
        "image_b64": encode_preview(image),
        "faces_detected": faces,
        "crop_size": FAV.img_size,
        "thresholds": FAV.thresholds,
        "truth": truth,
        "frames": frames,
        "frame_scores": [round(100.0 * score, 1) for score in (face_scores or [])],
        "mel_b64": mel_b64,
        "demo_source": demo_source,
        "hors_dataset": hors_dataset,
    }


def analyze_image(image: Image.Image, truth: str | None = None) -> dict:
    """Photo : visage uniquement, la voix est indisponible sans piste audio."""
    state = load_runtime()
    crop, faces = crop_for_image(image, state)

    with _inference_lock:
        face_result, _, face_scores = _run_model(
            "visage", crop[None, ...], FAV.face_threshold
        )

    voice_result = _unavailable("aucune piste audio dans une image", FAV.voice_threshold)
    return _assemble(
        face_result,
        voice_result,
        None,
        faces,
        None,
        crop,
        truth,
        face_scores=face_scores,
    )


def analyze_video_bytes(data: bytes, truth: str | None = None) -> dict:
    """Vidéo : 8 crops visage + log-mel, puis fusion en quatre catégories."""
    if not load_runtime().audio_available:
        raise VideoDecodeError(
            "Support audio indisponible : pip install av>=12,<19 scipy>=1.9"
        )

    images, mel, hits = decode_video(data, FAV)
    with _inference_lock:
        face_result, face_score, face_scores = _run_model(
            "visage", images, FAV.face_threshold
        )
        voice_result, voice_score, _ = _run_model("voix", mel, FAV.voice_threshold)

    return _assemble(
        face_result,
        voice_result,
        categorize(face_score, voice_score, FAV),
        hits,
        len(images),
        images[len(images) // 2],
        truth,
        face_scores=face_scores,
        mel_b64=encode_mel_preview(mel),
    )


def analyze_bytes(data: bytes, truth: str | None = None) -> dict:
    """Image ou vidéo : décode, puis analyse."""
    try:
        image = open_image(data)
    except ImageDecodeError:
        try:
            return analyze_video_bytes(data, truth=truth)
        except AudioDecodeError as exc:
            raise VideoDecodeError(str(exc)) from exc
    return analyze_image(image, truth=truth)


def render_page(result: dict | None = None, status: int = 200):
    state = load_runtime()
    return (
        render_template(
            "index.html",
            result=result,
            visage_ready=state.face is not None,
            voix_ready=state.voice is not None,
            model_errors=state.errors,
            torch_version=state.torch_version,
            av_version=state.av_version,
            device=state.device,
            img_size=FAV.img_size,
            n_mels=FAV.n_mels,
            frames=FAV.frames,
            sample_rate=FAV.sample_rate,
            thresholds=FAV.thresholds,
            category_labels=CATEGORY_LABELS,
            metrics=METRICS,
            max_upload_mb=app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024),
        ),
        status,
    )


def wants_json() -> bool:
    return request.path.startswith("/api/") or request.accept_mimetypes.best == "application/json"


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_page()

    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        flash("Sélectionnez un fichier image ou vidéo.", "error")
        return redirect("/")

    try:
        result = analyze_bytes(uploaded.read())
    except (NoFaceDetected, FaceDetectorMissing) as exc:
        flash(str(exc), "error")
        return render_page(status=503 if isinstance(exc, FaceDetectorMissing) else 422)
    except VideoDecodeError as exc:
        log.error("Analyse impossible : %s", exc)
        flash(f"Analyse impossible : {exc}", "error")
        return render_page(status=400)
    except Image.DecompressionBombError:
        flash("Image trop grande (limite 40 Mpx).", "error")
        return render_page(status=400)
    except Exception as exc:
        log.exception("Erreur inattendue pendant l'analyse")
        flash(f"Erreur : {exc}", "error")
        return render_page(status=500)

    return render_page(result)


def _demo_videos(hors_dataset: bool) -> list[Path]:
    if not DEMO_DIR.is_dir():
        return []
    videos = sorted(
        path
        for path in DEMO_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".mp4", ".mov", ".mkv"}
    )
    return [
        path
        for path in videos
        if path.name.upper().startswith(HORS_DATASET_PREFIX) == hors_dataset
    ]


def _demo_truth(name: str) -> str | None:
    match = re.search(r"vraie([ABCD])", name, re.IGNORECASE)
    return f"catégorie {match.group(1).upper()}" if match else None


def _notebook_prediction(name: str) -> str | None:
    match = re.search(r"predite([ABCD])", name, re.IGNORECASE)
    return match.group(1).upper() if match else None


def _demo_page(hors_dataset: bool):
    samples = _demo_videos(hors_dataset)
    if not samples:
        if hors_dataset:
            hint = "Placez un clip nommé HORS_*.mp4 dans demo_videos/."
        else:
            hint = "Lancez python preparer_demo.py avec predictions_test.csv pour les copier."
        flash(f"Aucune vidéo de démonstration dans demo_videos/. {hint}", "error")
        return render_page(status=404)

    sample = random.choice(samples)
    try:
        truth = None if hors_dataset else _demo_truth(sample.name)
        result = analyze_video_bytes(sample.read_bytes(), truth=truth)
    except (NoFaceDetected, FaceDetectorMissing) as exc:
        flash(str(exc), "error")
        return render_page(status=422)
    except (VideoDecodeError, AudioDecodeError) as exc:
        log.error("Démo impossible : %s", exc)
        flash(f"Analyse impossible : {exc}", "error")
        return render_page(status=400)
    except Exception as exc:
        log.exception("Erreur pendant la démo")
        flash(f"Erreur démo : {exc}", "error")
        return render_page(status=500)

    result["demo_source"] = sample.name
    result["hors_dataset"] = hors_dataset
    if hors_dataset:
        flash(
            "Vidéo hors FakeAVCeleb : le modèle n'a pas été validé sur ce type de vidéo.",
            "warning",
        )
    else:
        parts = [f"Vidéo du test : {sample.name}"]
        if truth:
            parts.append(f"vérité terrain : {truth}")
        predicted = _notebook_prediction(sample.name)
        if predicted:
            parts.append(f"prédiction du notebook : {predicted}")
        flash(" — ".join(parts), "info")
    return render_page(result)


@app.route("/demo", methods=["POST"])
def demo():
    """Analyse une vidéo du jeu de test issue de predictions_test.csv."""
    return _demo_page(hors_dataset=False)


@app.route("/demo-hors", methods=["POST"])
def demo_hors():
    """Analyse une vidéo hors FakeAVCeleb, sans validation du modèle sur ce domaine."""
    return _demo_page(hors_dataset=True)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"status": "error", "error": "missing_file"}), 400

    try:
        result = analyze_bytes(uploaded.read())
    except NoFaceDetected as exc:
        return jsonify({"status": "error", "error": "no_face", "message": str(exc)}), 422
    except FaceDetectorMissing as exc:
        return jsonify({"status": "error", "error": "detector_unavailable", "message": str(exc)}), 503
    except VideoDecodeError as exc:
        return jsonify({"status": "error", "error": "unreadable", "message": str(exc)}), 400
    except Image.DecompressionBombError:
        return jsonify({"status": "error", "error": "image_too_large"}), 400
    except Exception as exc:
        log.exception("Erreur API")
        return jsonify({"status": "error", "error": "internal_error", "message": str(exc)}), 500

    return jsonify(
        {
            "status": "success",
            "categorie": result["categorie"],
            "categorie_libelle": result["categorie_libelle"],
            "verdict_global": result["verdict_global"],
            "consensus": result["consensus"],
            "faces_detected": result["faces_detected"],
            "frames": result["frames"],
            "frame_scores": result["frame_scores"],
            "thresholds": result["thresholds"],
            "models": {"visage": result["visage"], "voix": result["voix"]},
        }
    )


@app.route("/health")
def health():
    state = load_runtime()
    models = {
        "visage": state.face is not None,
        "voix": state.voice is not None,
        "face_detector": state.detector is not None,
        "audio_decoder": state.audio_available,
    }
    return (
        jsonify(
            {
                "status": "ok" if all(models.values()) else "degraded",
                "models": models,
                "errors": state.errors,
                "device": state.device,
                "model_card": {
                    "img_size": FAV.img_size,
                    "frames": FAV.frames,
                    "thresholds": FAV.thresholds,
                    "mean": list(DEFAULT_MEAN),
                    "std": list(DEFAULT_STD),
                    "source": str(FAV.directory) if FAV.directory else None,
                },
                "versions": {"torch": state.torch_version, "av": state.av_version},
            }
        ),
        200 if state.face is not None and state.voice is not None else 503,
    )


@app.errorhandler(413)
def handle_too_large(_error):
    message = f"Fichier trop volumineux (maximum {app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)} Mo)."
    if wants_json():
        return jsonify({"status": "error", "error": "file_too_large", "message": message}), 413
    flash(message, "error")
    return render_page(status=413)


@app.errorhandler(404)
def handle_not_found(_error):
    if wants_json():
        return jsonify({"status": "error", "error": "not_found"}), 404
    return render_page(status=404)


@app.errorhandler(500)
def handle_server_error(error):
    log.exception("Erreur serveur non gérée : %s", error)
    if wants_json():
        return jsonify({"status": "error", "error": "internal_error"}), 500
    flash("Erreur interne du serveur.", "error")
    return render_page(status=500)


def get_free_port(preferred: int = 5001) -> int:
    """Cherche un port libre, AirPlay occupant souvent 5000 sur macOS."""
    for port in [preferred, 5001, 8080, 8000, 5050, 5000]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred


def main() -> None:
    port = get_free_port(int(os.environ.get("PORT", 5001)))
    host = os.environ.get("HOST", "127.0.0.1")

    if app.secret_key == "dev-only-change-me":
        log.warning("FLASK_SECRET_KEY non défini : clé de développement utilisée.")

    log.info("Chargement des modèles FakeAV…")
    state = load_runtime()
    if state.errors:
        log.warning("Chargement partiel : %s", state.errors)

    print(f"\n  DEEPFAKE LAB — http://localhost:{port}  (device {state.device})\n")
    app.run(host=host, port=port, debug=os.environ.get("FLASK_DEBUG") == "1", threaded=True)


if __name__ == "__main__":
    main()
