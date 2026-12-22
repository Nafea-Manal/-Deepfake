"""Lecture des résultats du notebook (bilan.csv, rapport_categories.csv, modeles_retenus.json).

Aucun chiffre n'est écrit en main : tout provient du dernier dossier `complet_*`
produit par le notebook, via deepfake.config (source unique de vérité).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from deepfake.config import load_fakeav_card, load_fakeav_metrics

BASE_DIR = Path(__file__).resolve().parent


def charger_resultats() -> dict[str, Any]:
    """Renvoie seuils, AUC de validation, scores du test et F1 par catégorie."""
    card = load_fakeav_card()
    metrics = load_fakeav_metrics(card)
    par_tache = {row["tache"]: row for row in metrics["test"]}

    def ligne(nom: str) -> dict[str, Any]:
        row = par_tache.get(nom, {})
        return {
            "auc": row.get("auc"),
            "f1": row.get("f1_macro"),
            "exactitude": row.get("exactitude"),
        }

    return {
        "source": metrics["source"],
        "seuil_visage": card.face_threshold,
        "seuil_voix": card.voice_threshold,
        "auc_validation_visage": metrics["validation"]["visage"],
        "auc_validation_voix": metrics["validation"]["voix"],
        "poids_visage": card.face_file,
        "poids_voix": card.voice_file,
        "test": {
            "visage": ligne("Visage"),
            "voix": ligne("Voix"),
            "video": ligne("Vidéo réelle ou fausse"),
            "categories": ligne("Catégories A à D"),
        },
        "f1_par_categorie": {
            entry["categorie"]: entry["f1"] for entry in metrics["categories"]
        },
    }


if __name__ == "__main__":
    import json

    print(json.dumps(charger_resultats(), ensure_ascii=False, indent=2))
