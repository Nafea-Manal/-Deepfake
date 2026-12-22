r"""Copie des vidéos du TEST dans demo_videos/ pour la soutenance.

Usage : python preparer_demo.py chemin/vers/predictions_test.csv [--racine CHEMIN_KAGGLE]
   ou : $env:FAKEAVCELEB_ROOT = "C:\...\FakeAVCeleb_v1.2\FakeAVCeleb_v1.2"

- une vidéo bien classée par catégorie (A, B, C, D)
- une vidéo mal classée, pour montrer honnêtement une erreur du modèle

`--racine` (ou FAKEAVCLEB_ROOT) permet de résoudre les chemins du CSV quand les MP4
ont été téléchargés depuis Kaggle sur un autre poste, sans modifier le CSV.

Ajoutez aussi dans demo_videos/ un clip de 5 à 10 s hors FakeAVCeleb nommé HORS_*.mp4
(visage de face et parole, avec votre accord ou vos droits). Pour cette vidéo, précisez :
« le modèle n'a pas été validé sur ce type de vidéo ».

Les vidéos FakeAVCeleb ne doivent PAS être publiées sur GitHub : demo_videos/ est dans .gitignore.
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("predictions", help="predictions_test.csv du notebook")
parser.add_argument("--racine", default=os.environ.get("FAKEAVCELEB_ROOT", ""),
                    help="dossier Kaggle contenant RealVideo-RealAudio, etc.")
args = parser.parse_args()

pred = pd.read_csv(args.predictions)
pred = pred[pred["erreur"].isna() | (pred["erreur"].astype(str).str.strip() == "")]
sortie = Path(__file__).resolve().parent / "demo_videos"
sortie.mkdir(exist_ok=True)
racine = Path(args.racine) if args.racine else None


def resoudre(chemin: str) -> Path:
    """Retrouve le MP4 : chemin du CSV, ou sous la racine Kaggle."""
    direct = Path(chemin)
    if direct.is_file():
        return direct
    if racine is not None:
        parties = direct.as_posix().split("FakeAVCeleb_v1.2/")
        rel = parties[-1] if len(parties) > 1 else direct.as_posix().split("FakeAVCeleb/")[-1]
        candidat = racine / rel
        if candidat.is_file():
            return candidat
    return direct


choix = [
    ("OK", g[g.prediction == g.categorie].iloc[0])
    for _, g in pred.groupby("categorie")
    if (g.prediction == g.categorie).any()
]
erreurs = pred[pred.prediction != pred.categorie]
if len(erreurs):
    choix.append(("ERREUR", erreurs.iloc[0]))

for etat, v in choix:
    source = resoudre(str(v["chemin"]))
    if not source.is_file():
        print("Introuvable :", source)
        continue
    cible = sortie / f"{etat}_vraie{v['categorie']}_predite{v['prediction']}_{source.name}"
    shutil.copy(source, cible)
    print(f"{cible.name} | visage {v['score_visage']:.3f} | voix {v['score_voix']:.3f}")

videos_test = [p for p in sortie.glob("*.mp4") if not p.name.upper().startswith("HORS_")]
videos_hors = [p for p in sortie.glob("HORS_*")]
print(f"\ndemo_videos/ : {len(videos_test)} vidéo(s) du test, {len(videos_hors)} vidéo(s) HORS_*.mp4")
print("À faire : copier un clip de 5 à 10 s en demo_videos/HORS_monclip.mp4")
print("À dire à la soutenance : le modèle n'a pas été validé sur ce type de vidéo.")
