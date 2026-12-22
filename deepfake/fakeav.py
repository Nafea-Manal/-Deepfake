"""Inférence FakeAVCeleb : EfficientNet-B0 (visage), CNN log-mel (voix) et fusion A–D."""

from __future__ import annotations

import io
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import FakeAVCard

CATEGORIES = ("A", "B", "C", "D")
CATEGORY_LABELS = {
    "A": "Vidéo réelle · voix réelle",
    "B": "Vidéo réelle · voix synthétique",
    "C": "Vidéo synthétique · voix réelle",
    "D": "Vidéo synthétique · voix synthétique",
}


class AudioDecodeError(RuntimeError):
    """Audio absent, illisible ou trop court pour produire un log-mel."""


_cascade: Any = None
_cascade_lock = threading.Lock()
_mel_cache: dict[tuple[int, int], Any] = {}


def build_face_model():
    """EfficientNet-B0 avec la tête binaire du notebook FakeAVCeleb."""
    import torch.nn as nn
    from torchvision.models import efficientnet_b0

    model = efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.35), nn.Linear(model.classifier[1].in_features, 1)
    )
    return model


def build_voice_model():
    """CNN 4 blocs sur log-mel 128 × 128, identique à ``cnn(1, True)``."""
    import torch.nn as nn

    layers: list[Any] = []
    channels = 1
    for width in (32, 64, 128, 192):
        layers.extend(
            [
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.SiLU(),
                nn.MaxPool2d(2),
                nn.Dropout2d(0.08),
            ]
        )
        channels = width
    layers.extend(
        [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.35), nn.Linear(channels, 1)]
    )
    return nn.Sequential(*layers)


def load_fakeav_model(kind: str, path: Path | str, device: Any = "cpu"):
    """Charge un checkpoint strict (visage ou voix) en mode inférence."""
    import torch

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint {kind} absent : {path}")

    model = build_face_model() if kind == "visage" else build_voice_model()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state_dict = (
        checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    )
    if not isinstance(state_dict, dict):
        raise ValueError(f"Format de checkpoint inattendu dans {path}")

    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _haar_cascade():
    global _cascade
    import cv2

    if _cascade is None:
        with _cascade_lock:
            if _cascade is None:
                xml = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
                try:
                    detector = cv2.CascadeClassifier(xml)
                except AttributeError:
                    return None
                _cascade = detector if not detector.empty() else False
    return _cascade or None


def crop_face_array(
    image: Image.Image, size: int, previous: tuple[float, float, float] | None = None
) -> tuple[np.ndarray, tuple[float, float, float] | None, int]:
    """Recadrage carré Haar du notebook, avec mémorisation de la boîte."""
    width, height = image.size
    box = None
    cascade = _haar_cascade()
    if cascade is not None:
        ratio = min(1.0, 360.0 / max(height, width))
        small = image.convert("L").resize(
            (max(1, round(width * ratio)), max(1, round(height * ratio)))
        )
        gray = np.asarray(small)
        rects = cascade.detectMultiScale(
            gray, scaleFactor=1.12, minNeighbors=4, minSize=(24, 24)
        )
        if len(rects):
            x, y, length, thickness = np.asarray(
                max(rects, key=lambda z: z[2] * z[3])
            ) / ratio
            box = (x + length / 2, y + thickness / 2, 1.35 * max(length, thickness))

    center_x, center_y, side = box or previous or (width / 2, height / 2, min(width, height))
    length = max(1, min(width, height, round(side)))
    x = max(0, min(width - length, round(center_x - length / 2)))
    y = max(0, min(height - length, round(center_y - length / 2)))
    crop = image.crop((x, y, x + length, y + length)).resize(
        (size, size), Image.Resampling.BILINEAR
    )
    return np.asarray(crop, dtype=np.uint8), box or previous, int(box is not None)


def _mel_bank(card: FakeAVCard):
    from scipy.sparse import csr_matrix

    key = (card.n_mels, card.sample_rate)
    if key not in _mel_cache:
        hz = 700 * (
            10 ** np.linspace(0, np.log10(1 + 7000 / 700), card.n_mels + 2) - 1
        )
        frequencies = np.fft.rfftfreq(1024, 1 / card.sample_rate)[None, :]
        low, mid, high = [v[:, None] for v in (hz[:-2], hz[1:-1], hz[2:])]
        weights = np.maximum(
            0, np.minimum((frequencies - low) / (mid - low), (high - frequencies) / (high - mid))
        )
        weights = weights * 2 / (high - low)
        _mel_cache[key] = csr_matrix(weights.astype("float32"))
    return _mel_cache[key]


def logmel(samples: np.ndarray, card: FakeAVCard) -> np.ndarray:
    """Log-mel normalisé, identique à la fonction ``logmel`` du notebook."""
    from scipy.fft import rfft

    signal = np.asarray(samples, dtype=np.float32).reshape(-1)
    sample_rate = card.sample_rate
    if (
        len(signal) < sample_rate // 2
        or not np.isfinite(signal).all()
        or np.abs(signal).max() < 1e-4
    ):
        raise AudioDecodeError("Audio absent, muet ou trop court")

    active = np.flatnonzero(np.abs(signal) > np.abs(signal).max() * 0.01)
    signal = signal[active[0] : active[-1] + 1]
    if len(signal) < sample_rate // 4:
        raise AudioDecodeError("Voix trop courte après découpage")

    length = 4 * sample_rate
    if len(signal) < length:
        signal = np.tile(signal, math.ceil(length / len(signal)))
    start = (len(signal) - length) // 2
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(signal[start : start + length], 512), 1024
    )[::500][: card.n_mels]

    window = np.hanning(1025)[:-1].astype("float32")
    energy = _mel_bank(card) @ (np.abs(rfft(frames * window, axis=1, workers=1)) ** 2).T
    decibels = 10 * np.log10(np.maximum(energy, 1e-10))
    return np.clip(1 + (decibels - decibels.max()) / 80, 0, 1).astype("float32")


def decode_video(data: bytes, card: FakeAVCard) -> tuple[np.ndarray, np.ndarray, int]:
    """Décode une vidéo : crops Haar des frames échantillonnées + log-mel audio."""
    try:
        import av
    except ImportError as exc:
        raise AudioDecodeError("PyAV absent : pip install av>=12,<19") from exc

    try:
        with av.open(io.BytesIO(data)) as container:
            if not container.streams.video or not container.streams.audio:
                raise AudioDecodeError("Piste vidéo ou audio absente")
            video, audio = container.streams.video[0], container.streams.audio[0]
            video.thread_count = 1
            total = int(video.frames or 0)
            if total < 1:
                with av.open(io.BytesIO(data)) as probe:
                    total = sum(1 for _ in probe.decode(video=0))

            indices = set(np.linspace(0, max(0, total - 1), card.frames).round().astype(int))
            resampler = av.AudioResampler(
                format="fltp", layout="mono", rate=card.sample_rate
            )
            images: list[np.ndarray] = []
            samples: list[np.ndarray] = []
            box = None
            hits = 0
            index = 0
            for frame in container.decode(video, audio):
                if isinstance(frame, av.VideoFrame):
                    if index in indices:
                        crop, box, found = crop_face_array(frame.to_image(), card.img_size, box)
                        images.append(crop)
                        hits += found
                    index += 1
                else:
                    samples.extend(
                        chunk.to_ndarray().reshape(-1) for chunk in resampler.resample(frame)
                    )
            samples.extend(
                chunk.to_ndarray().reshape(-1) for chunk in resampler.resample(None)
            )
    except AudioDecodeError:
        raise
    except Exception as exc:
        raise AudioDecodeError(f"Décodage vidéo impossible : {type(exc).__name__}: {exc}") from exc

    if not images or not samples:
        raise AudioDecodeError("Aucune image ou piste audio vide")
    if len(images) < max(1, min(card.frames, total) // 2):
        raise AudioDecodeError("Trop peu d'images décodées")

    selected = np.linspace(0, len(images) - 1, card.frames).round().astype(int)
    return np.stack([images[k] for k in selected]), logmel(np.concatenate(samples), card), hits


def categorize(
    face_score: float | None, voice_score: float | None, card: FakeAVCard
) -> str | None:
    """Applique la fusion 2×2 du notebook : A réel/réel … D faux/faux."""
    if face_score is None or voice_score is None:
        return None
    index = 2 * int(face_score >= card.face_threshold) + int(
        voice_score >= card.voice_threshold
    )
    return CATEGORIES[index]
