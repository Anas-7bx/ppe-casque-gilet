# Étapes 11 à 16 — benchmark, vidéo, démo, README

Suite de `GUIDE_ETAPES_6_10.md`. Le modèle utilisé est E5 (`helmet`, `vest`, `person`) : la règle casque + gilet s'active toute seule.

Fichiers ajoutés :
- `src/benchmark.py` : étape 11 (latence CPU de la chaîne complète)
- `src/video.py`, `tests/test_video.py` : étape 12 (vidéo et webcam en direct)
- `app/streamlit_app.py` : étape 13 (démo web : images, vidéo, webcam)
- `README.md` : étape 16 (présentation, résultats, commandes)

## Avant de lancer (sur chaque PC)

1. `git pull`
2. Copier `models/E5_v8n_css.pt` et `models/E5_v8n_css.onnx` depuis le Drive dans `models/` (ils ne sont pas dans Git).
3. Recréer les images de test (le dossier `data/` n'est pas dans Git ; la graine 42 donne le même découpage partout) :

```powershell
kaggle datasets download snehilsanyal/construction-site-safety-image-dataset-roboflow -p data\raw\css --unzip
python -m src.data.remap_yolo --src data/raw/css --dst data/processed/v2
```

4. Installer les dépendances si besoin (`imageio-ffmpeg` sert à écrire les vidéos) : `pip install -r requirements.txt`

## Commandes (depuis la racine, venv activé)

```powershell
python -m pytest -q        # 29 passed (28 + test_video)

# Étape 11 : latence CPU
python -m src.benchmark --model models/E5_v8n_css.onnx --source data/processed/v2/images/test

# Étape 12 : vidéo (fichier) et webcam en direct (touche q pour quitter)
python -m src.video --model models/E5_v8n_css.onnx --source C:\chemin\vers\chantier.mp4 --stride 2
python -m src.video --model models/E5_v8n_css.onnx --source 0

# Étape 13 : démo web (http://localhost:8501), choisir E5_v8n_css.onnx dans la barre latérale
python -m streamlit run app/streamlit_app.py
```

## Résultats attendus

- **Benchmark** : un tableau des temps (prétraitement, inférence, décodage + NMS, conformité, dessin, total) en médiane et 95e centile, les FPS, puis `OK` si le total médian est ≤ 100 ms. Rapport : `reports/results/benchmark_E5_v8n_css.json`. À titre de repère, le même réseau (E1, 416 px) prenait 21,5 ms par image sur un CPU Intel de 11e génération.
- **Vidéo** : dans `reports/videos/` la vidéo annotée `<nom>_annote.mp4`, un CSV image par image et un résumé JSON. Vidéos de chantier gratuites : pexels.com ou pixabay.com, recherche « construction worker » ; en choisir une où certaines personnes n'ont ni casque ni gilet.
- **Démo** : la barre latérale affiche `Règle : casque + gilet` ; le tableau des travailleurs montre la raison du statut et une colonne Gilet ; l'onglet Vidéo trace les conformes et non conformes dans le temps.

Pour partager le benchmark (le dossier `reports/` est ignoré par Git) :

```powershell
git add -f reports/results/benchmark_E5_v8n_css.json
```

## Étape 16 : rapport et soutenance

Figures à rassembler (chaque membre fournit celles de ses étapes) :

| Figure | Fichier |
| --- | --- |
| Annotations vérifiées | `reports/check_labels/ppe_v2_train/` |
| EDA (boîtes par classe, tailles d'objets) | `reports/eda/ppe_v2/` |
| Cartes P3, P4, P5 avant / après fine-tuning | `reports/features/` |
| Courbes d'entraînement | `runs/E5_v8n_css/results.png`, `reports/curves.png` |
| Courbe précision-rappel, matrice de confusion (test) | `runs/test/E5_v8n_css/` |
| Tableau des résultats | `reports/results/tableau.csv` |
| Benchmark CPU | `reports/results/benchmark_E5_v8n_css.json` |
| Exemples de conformité | `reports/predictions/` |
| Démo | captures de Streamlit et une vidéo annotée de `reports/videos/` |

Plan du rapport : introduction (contexte HSE) ; données (Hard Hat Workers, Construction Site Safety, pourquoi deux datasets) ; phase 1 prétraitement ; phase 2 caractéristiques et E0 ; phase 3 apprentissage et résultats ; phase 4 ONNX, règle casque + gilet, benchmark, démo ; analyse d'erreurs ; limites et perspectives ; conclusion.
