"""Parité notebook / application : même vidéo → mêmes images, même spectrogramme, mêmes scores.

Lancer (PowerShell) :
    $env:FAKEAV_PREDICTIONS = "C:\\...\\resultats_fakeav\\complet_XXXX\\predictions_test.csv"
    pytest tests/test_parite.py -v

Sans cette variable, le test est sauté et ne gêne pas les autres tests.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PRED = os.environ.get("FAKEAV_PREDICTIONS", "")
if not Path(PRED).is_file():
    pytest.skip(
        "Définir FAKEAV_PREDICTIONS (predictions_test.csv du notebook)",
        allow_module_level=True,
    )

import app as application  # noqa: E402
from deepfake import fakeav  # noqa: E402
from deepfake.config import load_fakeav_card  # noqa: E402

CARD = load_fakeav_card()
TOLERANCE_SCORE = 0.02

table = pd.read_csv(PRED)
echantillon = table.groupby("categorie").head(2)
lignes = [
    pytest.param(r, id=f"{r.categorie}-{Path(r.chemin).name[:18]}")
    for r in echantillon.itertuples()
    if isinstance(r.chemin, str) and isinstance(r.cache, str)
]


def extraire(chemin: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Extraction de l'application : crops Haar + log-mel."""
    return fakeav.decode_video(Path(chemin).read_bytes(), CARD)


def predire_video(chemin: Path) -> dict:
    """Inférence de l'application : score visage, score voix et catégorie A–D."""
    images, mel, _ = extraire(chemin)
    application.load_runtime()
    with application._inference_lock:
        face_scores = application._predict_face_scores(images)
        voice_score = application._predict_voice(mel)
    face_score = float(np.mean(face_scores))
    return {
        "score_visage": face_score,
        "score_voix": voice_score,
        "classe": fakeav.categorize(face_score, voice_score, CARD),
    }


@pytest.mark.parametrize("r", lignes)
def test_extraction_identique_au_cache(r):
    chemin, cache = Path(r.chemin), Path(r.cache)
    if not chemin.is_file() or not cache.is_file():
        pytest.skip("Vidéo ou cache .npz absent sur cette machine")

    attendu = np.load(cache, allow_pickle=False)
    images, mel, _ = extraire(chemin)
    assert images.shape == attendu["images"].shape
    ecart_images = np.abs(images.astype(int) - attendu["images"].astype(int))
    assert ecart_images.mean() < 0.5, (
        f"images différentes (écart moyen {ecart_images.mean():.2f} sur 255) : recadrage ?"
    )
    assert np.allclose(mel, attendu["son"], atol=1e-3), (
        f"spectrogramme différent (écart max {np.abs(mel - attendu['son']).max():.4f})"
    )


@pytest.mark.parametrize("r", lignes)
def test_scores_identiques_au_notebook(r):
    chemin = Path(r.chemin)
    if not chemin.is_file():
        pytest.skip("Vidéo absente sur cette machine")

    res = predire_video(chemin)
    assert abs(res["score_visage"] - r.score_visage) < TOLERANCE_SCORE, (
        res["score_visage"],
        r.score_visage,
    )
    assert abs(res["score_voix"] - r.score_voix) < TOLERANCE_SCORE, (
        res["score_voix"],
        r.score_voix,
    )
    assert res["classe"] == r.prediction, "même décision que le notebook attendue"
