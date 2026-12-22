# Détection de deepfakes — FakeAVCeleb (visage + voix)

Application Flask qui analyse une image ou une vidéo avec les modèles issus du notebook
`FakeAVCeleb_RTX4090_Local.ipynb` et de l'expérience
`resultats_fakeav (1)/resultats_fakeav/complet_20261218_161618`.

## Modèles retenus

| Branche | Architecture | Checkpoint | Seuil | AUC validation |
|---|---|---|---|---|
| Visage | EfficientNet-B0 (ImageNet, tête `Dropout(.35) + Linear(1280, 1)`) | `efficientnet_ajustement.pt` | 0,45 | 0,9936 |
| Voix | CNN 4 blocs sur log-mel 128 × 128 | `voix_reg_complet.pt` | 0,70 | 1,0000 |

Les checkpoints, seuils et paramètres sont lus automatiquement depuis
`modeles_retenus.json` et `configuration.json` (`deepfake/config.py`).

## Pipeline

```
Vidéo → PyAV (vidéo + audio)
  ├─ 8 frames → détection Haar → crops 224 × 224 → EfficientNet → score visage
  └─ audio mono 16 kHz → log-mel 128 × 128 → CNN → score voix
        ↓ fusion A–D
A = vidéo réelle / voix réelle      → AUTHENTIC
B = vidéo réelle / voix fausse      → DEEPFAKE
C = vidéo fausse / voix réelle      → DEEPFAKE
D = vidéo fausse / voix fausse      → DEEPFAKE
```

Une image est analysée par la branche visage seule : la carte voix indique
`Non applicable (pas d'audio)`. Pour la fusion complète, uploader une vidéo avec audio.
Les scores affichés sont les sorties brutes du modèle (« score visage 0,00 (seuil 0,45) »),
pas des probabilités calibrées ; aucun pourcentage de « confiance » n'est affiché.

## Résultats du notebook (split de test)

Les valeurs affichées dans l'interface et ci-dessous sont lues directement depuis les
derniers `bilan.csv`, `rapport_categories.csv` et `modeles_retenus.json` du dossier
`resultats_fakeav*/resultats_fakeav/complet_*` (`deepfake/config.py`, `resultats.py`).
Après un ré-entraînement, l'interface reflète automatiquement les nouveaux chiffres et seuils.

| Tâche | AUC | F1 macro |
|---|---|---|
| Visage | 0,9960 | 0,9696 |
| Voix | 0,9989 | 0,9932 |
| Vidéo réelle ou fausse | 0,9967 | 0,9692 |
| Catégories A–D | — | 0,9628 |

Baseline « toujours faux » : F1 macro 0,4286. Ces valeurs sont aussi affichées dans l'interface.

## Démonstration pour la soutenance

Les photos de `echantillons_20_photos/` viennent de l'échantillon d'entraînement et ne
prouvent rien : la démo utilise donc des **vidéos du test**.

1. Sur le poste où se trouvent les MP4 de FakeAVCeleb, copier les vidéos de démo :
   ```bash
   python preparer_demo.py "…\resultats_fakeav\complet_20261218_161618\predictions_test.csv"
   ```
   Le script copie dans `demo_videos/` une vidéo bien classée par catégorie (A–D) et une
   vidéo mal classée (une erreur du modèle, plus crédible à la soutenance).
   `demo_videos/` est dans `.gitignore` : ne pas publier de vidéos FakeAVCeleb sur GitHub.
2. Ajouter un clip de 5 à 10 s **hors FakeAVCeleb**, avec visage de face et parole,
   nommé `demo_videos/HORS_*.mp4` (votre propre vidéo avec votre accord, ou un clip dont
   vous avez les droits).
3. Dans l'interface, « Démo vidéo du test » analyse une vidéo du test avec fusion A–D ;
   « Démo vidéo hors FakeAVCeleb » affiche explicitement :
   « le modèle n'a pas été validé sur ce type de vidéo ».

La parité notebook / application se vérifie avec `tests/test_parite.py` :
```powershell
$env:FAKEAV_PREDICTIONS = "C:\…\resultats_fakeav\complet_20261218_161618\predictions_test.csv"
pytest tests/test_parite.py -v
```
Sans cette variable, le test est sauté. Il compare images, spectrogramme, scores (tolérance
0,02 entre BF16 GPU et FP32) et décision A–D sur 8 vidéos du test.

## Lancer l'application

```bash
python -m pip install -r requirements.txt
python app.py
# → http://localhost:5001 (port suivant si occupé)
```

Aucun TensorFlow n'est nécessaire : la version active utilise uniquement PyTorch et PyAV.

### Routes

| Méthode | Chemin | Description |
|---|---|---|
| `GET` / `POST` | `/` | Interface (upload, matrice A–D, scores par frame, spectrogramme) |
| `POST` | `/demo` | Vidéo aléatoire du test (`demo_videos/`), avec vérité terrain |
| `POST` | `/demo-hors` | Vidéo hors FakeAVCeleb (`HORS_*.mp4`), mention « non validé » |
| `POST` | `/api/predict` | API JSON |
| `GET` | `/health` | État des modèles, device, versions et erreurs |

### Exemple API

```bash
curl.exe --noproxy "*" -s -F "file=@echantillons_20_photos/01_REAL_id35_0008_face_15135.jpg" http://127.0.0.1:5001/api/predict
```

```json
{
  "status": "success",
  "models": {
    "visage": {"verdict": "REAL", "score": 0.001, "threshold": 0.45, "latency_ms": 12.3},
    "voix": {"verdict": "—", "score": null, "error": "aucune piste audio dans une image"}
  },
  "categorie": null,
  "verdict_global": null,
  "frame_scores": [0.1],
  "thresholds": {"visage": 0.45, "voix": 0.7}
}
```

Le champ `score` est la sortie brute du réseau (non calibrée), pas une probabilité.
L'interface l'affiche sous la forme « score visage 0,00 (seuil 0,45) ».

Codes d'erreur : `400` (`missing_file` / `unreadable`), `413` (`file_too_large`),
`422` (`no_face`), `503` (`detector_unavailable`), `500` (`internal_error`).

### Variables d'environnement

| Variable | Défaut | Description |
|---|---|---|
| `PORT` | `5001` | port préféré (repli automatique si occupé) |
| `HOST` | `127.0.0.1` | interface d'écoute (`0.0.0.0` pour exposer) |
| `FLASK_SECRET_KEY` | clé de développement | secret de session Flask |
| `LOG_LEVEL` | `INFO` | verbosité des journaux |
| `FLASK_DEBUG` | `0` | `1` pour le mode debug Flask |

Le détecteur YuNet est fourni dans `models/face_detection_yunet_2023mar.onnx`.
Pour le retélécharger : `python scripts/download_face_model.py`.

## Structure

```
app.py                         routes Flask et orchestration
preparer_demo.py               copie des vidéos du test dans demo_videos/
resultats.py                   lecture des résultats du notebook
deepfake/config.py             carte FakeAV, seuils, métriques
deepfake/fakeav.py             modèles, Haar, log-mel, fusion A–D
deepfake/face.py               détecteur YuNet (repli)
deepfake/preprocess.py         décodage image et RGB
templates/index.html           interface
tests/                         tests automatisés
FakeAVCeleb_RTX4090_Local.ipynb notebook d'entraînement
resultats_fakeav (1)/          checkpoints, config et CSV de résultats
echantillons_20_photos/        images de l'échantillon (tests uniquement)
demo_videos/                   vidéos du test + clip hors FakeAVCeleb (ignoré par git)
```

## Tests

```bash
python -m compileall -q app.py deepfake tests scripts
python -m pytest -q
```
