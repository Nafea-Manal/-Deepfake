"""Configuration partagée : chemins et carte d'inférence FakeAVCeleb."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
FACE_MODEL_PATH = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
FAKEAV_SEARCH_DIRS = ("resultats_fakeav (1)", "resultats_fakeav")

DEFAULT_IMG_SIZE = 224
DEFAULT_MEAN = (0.485, 0.456, 0.406)  # ImageNet
DEFAULT_STD = (0.229, 0.224, 0.225)   # ImageNet


@dataclass(frozen=True)
class FakeAVCard:
    """Contrat d'inférence FakeAVCeleb : checkpoints, seuils, format d'entrée."""

    directory: Path | None = None
    face_file: str = "efficientnet_ajustement.pt"
    face_threshold: float = 0.45
    voice_file: str = "voix_reg_complet.pt"
    voice_threshold: float = 0.7
    img_size: int = 224
    frames: int = 8
    sample_rate: int = 16000
    n_mels: int = 128
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def face_path(self) -> Path | None:
        return self.directory / self.face_file if self.directory else None

    @property
    def voice_path(self) -> Path | None:
        return self.directory / self.voice_file if self.directory else None

    @property
    def thresholds(self) -> dict[str, float]:
        return {"visage": self.face_threshold, "voix": self.voice_threshold}


def find_fakeav_directory() -> Path | None:
    """Trouve le dossier `complet_*` le plus récent issu du notebook."""
    for name in FAKEAV_SEARCH_DIRS:
        root = BASE_DIR / name
        if not root.is_dir():
            continue
        for parent in (root, root / "resultats_fakeav"):
            runs = sorted(path for path in parent.glob("complet_*") if path.is_dir())
            if runs:
                return runs[-1]
            if (parent / "modeles_retenus.json").is_file():
                return parent
    return None


def load_fakeav_card() -> FakeAVCard:
    """Lit `modeles_retenus.json` et `configuration.json` produits par le notebook."""
    directory = find_fakeav_directory()
    selected: dict[str, Any] = {}
    configuration: dict[str, Any] = {}
    if directory:
        for filename, target in (
            ("modeles_retenus.json", selected),
            ("configuration.json", configuration),
        ):
            path = directory / filename
            try:
                target.update(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError, TypeError) as exc:
                raise ValueError(f"{path} illisible : {exc}") from exc

    def positive_int(value: Any, fallback: int) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            return fallback
        return number if number > 0 else fallback

    face = selected.get("visage") or {}
    voice = selected.get("voix") or {}
    return FakeAVCard(
        directory=directory,
        face_file=str(face.get("fichier") or "efficientnet_ajustement.pt"),
        face_threshold=float(selected.get("seuil_visage", 0.45)),
        voice_file=str(voice.get("fichier") or "voix_reg_complet.pt"),
        voice_threshold=float(selected.get("seuil_voix", 0.7)),
        img_size=positive_int(configuration.get("taille"), 224),
        frames=positive_int(configuration.get("images"), 8),
        sample_rate=positive_int(configuration.get("frequence"), 16000),
        n_mels=128,
        raw={"selection": selected, "configuration": configuration},
    )


def load_fakeav_metrics(card: FakeAVCard | None = None) -> dict[str, Any]:
    """Lit les métriques du notebook pour l'encart « résultat du projet »."""
    card = card or load_fakeav_card()
    directory = card.directory
    metrics: dict[str, Any] = {
        "validation": {"visage": None, "voix": None},
        "test": [],
        "categories": [],
        "source": str(directory) if directory else None,
    }
    if directory is None:
        return metrics

    selected = card.raw.get("selection") or {}
    for branch in ("visage", "voix"):
        try:
            metrics["validation"][branch] = float(
                (selected.get(branch) or {}).get("auc_val")
            )
        except (TypeError, ValueError):
            pass

    def rows(filename: str) -> list[dict[str, str]]:
        path = directory / filename
        if not path.is_file():
            return []
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                return list(csv.DictReader(handle))
        except OSError:
            return []

    def number(value: Any) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    for row in rows("bilan.csv"):
        task = (row.get("tache") or "").strip()
        if not task:
            continue
        metrics["test"].append(
            {
                "tache": task,
                "exactitude": number(row.get("exactitude")),
                "auc": number(row.get("auc")),
                "f1_macro": number(row.get("f1_macro")),
            }
        )

    for row in rows("rapport_categories.csv"):
        name = (row.get("") or next(iter(row.values()), "") or "").strip()
        if name not in ("A", "B", "C", "D"):
            continue
        metrics["categories"].append(
            {
                "categorie": name,
                "precision": number(row.get("precision")),
                "rappel": number(row.get("recall")),
                "f1": number(row.get("f1-score")),
            }
        )
    return metrics
