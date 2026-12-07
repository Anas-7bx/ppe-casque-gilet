# Étapes 6 à 10 — dataset casque + gilet (Construction Site Safety)

Fichiers ajoutés :
- `src/data/remap_yolo.py`, `configs/ppe_v2.yaml`, `tests/test_remap.py` : dataset helmet / vest / person (étape 14 du TP, faite avant pour pouvoir entraîner sur casque + gilet)
- `src/features/visualize_features.py`, `src/zero_shot_person.py` : étape 6 (cartes P3/P4/P5, E0)
- `src/train.py`, `src/plot_runs.py` : étape 7 (modèle E5_v8n_css)
- `src/evaluate.py` : étape 8
- `src/export.py`, `src/detector.py`, `tests/test_detector.py` : étape 9

## Commandes (depuis la racine, venv activé)

```powershell
kaggle datasets download snehilsanyal/construction-site-safety-image-dataset-roboflow -p data\raw\css --unzip
python src/data/inspect_raw.py data/raw/css
python -m src.data.remap_yolo --src data/raw/css --dst data/processed/v2
python -m src.data.show_labels --yaml configs/ppe_v2.yaml --split train --n 12
python -m pytest -q

# Étape 6
$img = (Get-ChildItem data\processed\v2\images\test | Select-Object -First 1).FullName
python -m src.features.visualize_features --arch
python -m src.features.visualize_features --image $img
python -m src.zero_shot_person --yaml configs/ppe_v2.yaml --split test

# Étape 7
python -m src.train --name essai --data configs/ppe_v2.yaml --epochs 2
python -m src.train --name E5_v8n_css --data configs/ppe_v2.yaml
python -m src.plot_runs essai E5_v8n_css
python -m src.features.visualize_features --image $img --model models/E5_v8n_css.pt

# Étape 8
python -m src.evaluate --model models/E5_v8n_css.pt --data configs/ppe_v2.yaml

# Étape 9
python -m src.export --model models/E5_v8n_css.pt --imgsz 416
python -m src.detector --model models/E5_v8n_css.onnx --image $img
```

## Pour la personne qui continue (étapes 10 à 13)
- `git pull`, puis récupérer `models/E5_v8n_css.pt` et `models/E5_v8n_css.onnx` sur le Drive (ils ne sont pas dans Git).
- Le modèle a les classes `{0: helmet, 1: vest, 2: person}` : `compliance.py` activera tout seul la règle casque + gilet.
- `OnnxDetector` (src/detector.py) renvoie `(détections, temps)` ; chaque détection a `.box`, `.score`, `.cls`, `.name`.

## Étape 10 (règle casque + gilet)
Fichiers : `src/compliance.py`, `src/draw.py`, `src/predict.py`, `tests/test_utils.py`, `tests/test_compliance.py`, `tests/test_compliance_gilet.py`

```powershell
python -m pytest -q        # 28 passed
python -m src.predict --model models/E5_v8n_css.onnx --source data/processed/v2/images/test
```
