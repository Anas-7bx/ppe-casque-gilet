# Détection des EPI : casque et gilet (Sujet 17)

Détecteur YOLOv8-nano qui repère les **casques**, les **gilets** et les **personnes** sur une image, puis indique pour chaque travailleur s'il est **conforme** (casque et gilet portés), **non conforme** ou **indéterminé**. Le modèle est exporté en ONNX et tourne sur CPU ; une démo web analyse des images, des vidéos et la webcam.

| Modèle | Dataset | Classes | Règle de conformité |
| --- | --- | --- | --- |
| **E5 (modèle principal)** | Construction Site Safety (Kaggle `snehilsanyal/construction-site-safety-image-dataset-roboflow`) | helmet, vest, person | casque sur la tête **et** gilet sur le torse |
| E1 (optionnel) | Hard Hat Workers (Kaggle `andrewmvd/hard-hat-detection`), dataset suggéré par le sujet | helmet, head, person | casque sur la tête |

La règle s'adapte toute seule au modèle chargé : si ses classes contiennent `vest`, le gilet est exigé.

## Résultats

| Mesure (jeu de test) | E5 casque + gilet |
| --- | --- |
| mAP@0,5 / mAP@0,5:0,95 | 0,754 / 0,511 |
| Précision / rappel | 0,910 / 0,671 |
| AP@0,5 helmet / vest / person | 0,689 / 0,758 / 0,817 |
| Taille du modèle (.pt) | 6,5 Mo |
| Latence CPU, chaîne complète | voir `reports/results/benchmark_E5_v8n_css.json` (objectif ≤ 100 ms) |

Les chiffres de E5 viennent de `reports/results/tableau.csv`. Pour comparer avec E1, entraîner et évaluer E1 sur Hard Hat Workers (commandes plus bas) : sa ligne s'ajoute au même tableau.

## Les 4 phases du sujet

| Phase | Ce que fait le projet | Fichiers |
| --- | --- | --- |
| 1. Prétraitement | Conversion VOC → YOLO (HHW), renumérotation des classes (CSS), découpage 70/20/10, letterbox 416 | `src/data/convert_voc_to_yolo.py`, `src/data/remap_yolo.py`, `src/utils.py`, `src/data/eda.py` |
| 2. Extraction de caractéristiques | Backbone COCO, cartes P3 / P4 / P5, test zero-shot (E0) | `src/features/visualize_features.py`, `src/zero_shot_person.py` |
| 3. Apprentissage | Fine-tuning YOLOv8n sur 3 classes, évaluation sur le test | `src/train.py`, `src/plot_runs.py`, `src/evaluate.py` |
| 4. Reconnaissance | Export ONNX, inférence CPU écrite à la main, règle casque + gilet, benchmark, vidéo, démo | `src/export.py`, `src/detector.py`, `src/compliance.py`, `src/predict.py`, `src/benchmark.py`, `src/video.py`, `app/streamlit_app.py` |

## Structure

```text
ppe-casque-gilet/
├── app/streamlit_app.py            # démo web : images, vidéo, webcam
├── configs/ppe_v1.yaml             # Hard Hat Workers : helmet, head, person
├── configs/ppe_v2.yaml             # Construction Site Safety : helmet, vest, person
├── data/                           # données (non versionnées)
├── models/                         # poids .pt et .onnx (non versionnés, sur le Drive)
├── reports/results/                # tableau des résultats, benchmark
├── src/
│   ├── utils.py                    # conversions, IoU, letterbox
│   ├── check_env.py                # vérification de l'installation
│   ├── data/inspect_raw.py         # résumé des données brutes
│   ├── data/convert_voc_to_yolo.py # HHW : VOC -> YOLO + découpage
│   ├── data/remap_yolo.py          # CSS : classes du projet + découpage sans fuite
│   ├── data/show_labels.py         # contrôle visuel des annotations
│   ├── data/eda.py                 # analyse exploratoire
│   ├── features/visualize_features.py
│   ├── zero_shot_person.py         # E0 : modèle COCO sans entraînement
│   ├── train.py                    # entraînement (reprise avec --resume)
│   ├── plot_runs.py                # comparaison des courbes
│   ├── evaluate.py                 # évaluation sur le test
│   ├── export.py                   # export ONNX
│   ├── detector.py                 # inférence ONNX + NMS à la main
│   ├── compliance.py               # règle de conformité (casque, gilet)
│   ├── draw.py                     # dessin des résultats
│   ├── predict.py                  # chaîne complète sur images
│   ├── benchmark.py                # latence CPU
│   └── video.py                    # chaîne complète sur vidéo ou webcam en direct
├── tests/                          # 29 tests pytest
├── GUIDE_ETAPES_6_10.md            # passation des étapes 6 à 10
├── GUIDE_ETAPES_11_16.md           # passation des étapes 11 à 16
├── requirements.txt
└── pytest.ini
```

## Installation (Windows, PowerShell)

Toutes les commandes se lancent depuis la racine du projet, avec le venv activé.

```powershell
py install 3.11                       # si Python 3.11 n'est pas installé
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# PyTorch : commande exacte sur pytorch.org (GPU CUDA, ou CPU : pip install torch torchvision)
pip install -r requirements.txt
python src/check_env.py
python -m pytest -q                   # 29 passed
```

Les modèles `E5_v8n_css.pt` et `E5_v8n_css.onnx` ne sont pas dans Git : les copier depuis le Drive de l'équipe dans `models/`.

## Exécution

```powershell
# Données casque + gilet (même découpage sur tous les PC grâce à la graine 42)
kaggle auth login
kaggle datasets download snehilsanyal/construction-site-safety-image-dataset-roboflow -p data\raw\css --unzip
python src/data/inspect_raw.py data/raw/css
python -m src.data.remap_yolo --src data/raw/css --dst data/processed/v2
python -m src.data.show_labels --yaml configs/ppe_v2.yaml --split train --n 12
python -m src.data.eda --yaml configs/ppe_v2.yaml

# Phase 2 : caractéristiques et E0
$img = (Get-ChildItem data\processed\v2\images\test | Select-Object -First 1).FullName
python -m src.features.visualize_features --arch
python -m src.features.visualize_features --image $img
python -m src.zero_shot_person --yaml configs/ppe_v2.yaml --split test

# Phase 3 : apprentissage et évaluation de E5
python -m src.train --name E5_v8n_css --data configs/ppe_v2.yaml
python -m src.plot_runs E5_v8n_css
python -m src.evaluate --model models/E5_v8n_css.pt --data configs/ppe_v2.yaml

# Phase 4 : ONNX, conformité, benchmark, vidéo, démo
python -m src.export --model models/E5_v8n_css.pt --imgsz 416
python -m src.detector --model models/E5_v8n_css.onnx --image $img
python -m src.predict --model models/E5_v8n_css.onnx --source data/processed/v2/images/test
python -m src.benchmark --model models/E5_v8n_css.onnx --source data/processed/v2/images/test
python -m src.video --model models/E5_v8n_css.onnx --source chantier.mp4 --stride 2
python -m src.video --model models/E5_v8n_css.onnx --source 0
python -m streamlit run app/streamlit_app.py
```

Optionnel, modèle E1 sur Hard Hat Workers (dataset suggéré par le sujet) :

```powershell
kaggle datasets download andrewmvd/hard-hat-detection -p data\raw\hhw --unzip
python -m src.data.convert_voc_to_yolo --src data/raw/hhw --dst data/processed/v1 --classes helmet head person --prefix hhw_
python -m src.train --name E1_v8n_416 --data configs/ppe_v1.yaml
python -m src.evaluate --model models/E1_v8n_416.pt --data configs/ppe_v1.yaml
python -m src.export --model models/E1_v8n_416.pt --imgsz 416
```

En cas d'erreur `CUDA out of memory`, ajouter `--batch 16`. En cas d'erreur de multiprocessing sous Windows, ajouter `--workers 0`. Un entraînement interrompu reprend avec `--resume`.

## Règle de conformité

- Un casque appartient à une personne si son centre est dans la **zone tête** (de −10 % à +30 % de la hauteur de la personne, depuis le haut) et si au moins 50 % de sa surface est dans la boîte de la personne. Un gilet suit la même règle avec la **zone torse** (de 20 % à 70 % de la hauteur).
- **Conforme** : casque et gilet. **Non conforme** : il manque au moins l'un des deux (raison affichée : sans casque, sans gilet, sans casque ni gilet). **Indéterminé** : tête ou torse hors de l'image.
- Un casque ou un gilet sans personne détectée crée un travailleur virtuel ; un objet tenu à la main (hors de sa zone) est ignoré.

## Limites connues

- Hard Hat Workers n'annote ni les gilets ni la plupart des personnes : il ne sert qu'au modèle casque seul (E1). Les deux datasets ne sont pas fusionnés, sinon les gilets non annotés seraient appris comme du fond.
- L'AP du casque de E5 (0,689) est la plus basse des trois classes : les casques sont souvent petits dans ce dataset. Pistes : entraînement à 640 px, seuil de confiance propre à chaque classe.
