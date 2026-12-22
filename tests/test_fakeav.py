"""Tests du pipeline FakeAVCeleb : configuration, fusion et log-mel."""

from __future__ import annotations

import shutil
from dataclasses import replace

import numpy as np
import pytest

import resultats
from deepfake.config import load_fakeav_card, load_fakeav_metrics
from deepfake.fakeav import CATEGORIES, categorize, logmel


def test_card_points_to_notebook_checkpoints():
    card = load_fakeav_card()
    assert card.directory is not None
    assert card.face_path.is_file()
    assert card.voice_path.is_file()
    assert card.img_size > 0
    assert card.frames > 0
    assert set(card.thresholds) == {"visage", "voix"}
    assert all(0.0 <= value <= 1.0 for value in card.thresholds.values())


def test_metrics_come_from_notebook_csv():
    metrics = load_fakeav_metrics(load_fakeav_card())

    assert 0.0 <= metrics["validation"]["visage"] <= 1.0
    assert 0.0 <= metrics["validation"]["voix"] <= 1.0
    tasks = {row["tache"] for row in metrics["test"]}
    assert {"Visage", "Voix", "Vidéo réelle ou fausse", "Catégories A à D"} <= tasks
    assert {entry["categorie"] for entry in metrics["categories"]} == {"A", "B", "C", "D"}


def test_metrics_follow_csv_content(tmp_path):
    card = load_fakeav_card()
    for name in ("bilan.csv", "rapport_categories.csv", "modeles_retenus.json"):
        shutil.copy(card.directory / name, tmp_path / name)
    bilan = (tmp_path / "bilan.csv").read_text(encoding="utf-8-sig")
    (tmp_path / "bilan.csv").write_text(
        bilan.replace("0.9695664591306334", "0.1234"), encoding="utf-8"
    )

    metrics = load_fakeav_metrics(replace(card, directory=tmp_path))
    ligne = next(row for row in metrics["test"] if row["tache"] == "Visage")
    assert ligne["f1_macro"] == pytest.approx(0.1234)

    charge = resultats.charger_resultats()
    assert charge["auc_validation_visage"] == metrics["validation"]["visage"]
    assert charge["seuil_visage"] == card.face_threshold


def test_fusion_matches_notebook_categories():
    card = load_fakeav_card()
    assert categorize(0.1, 0.1, card) == CATEGORIES[0]
    assert categorize(0.1, 0.9, card) == CATEGORIES[1]
    assert categorize(0.9, 0.1, card) == CATEGORIES[2]
    assert categorize(0.9, 0.9, card) == CATEGORIES[3]
    assert categorize(None, 0.9, card) is None


def test_logmel_shape_and_range():
    card = load_fakeav_card()
    rng = np.random.default_rng(0)
    samples = 0.3 * np.sin(
        2 * np.pi * 440 * np.arange(4 * card.sample_rate) / card.sample_rate
    )
    samples = samples + 0.01 * rng.normal(size=len(samples))
    mel = logmel(samples.astype("float32"), card)

    assert mel.shape == (card.n_mels, card.n_mels)
    assert mel.dtype == np.float32
    assert 0.0 <= float(mel.min()) <= float(mel.max()) <= 1.0


def test_load_strict_checkpoints():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import torch

    from deepfake.fakeav import load_fakeav_model

    card = load_fakeav_card()
    face = load_fakeav_model("visage", card.face_path, "cpu")
    voice = load_fakeav_model("voix", card.voice_path, "cpu")

    with torch.inference_mode():
        face_score = torch.sigmoid(face(torch.zeros(1, 3, 224, 224))).item()
        voice_score = torch.sigmoid(voice(torch.zeros(1, 1, 128, 128))).item()
    assert np.isfinite(face_score)
    assert np.isfinite(voice_score)
