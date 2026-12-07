"""Étape 14 — Partie gilet : prépare le dataset Construction Site Safety (Roboflow, déjà au format YOLO).

On garde 3 classes, celles du sujet : helmet (Hardhat), vest (Safety Vest) et person (Person).
Les autres (Mask, NO-Hardhat, NO-Safety Vest, cônes, engins, véhicules) sont ignorées.
Puis on refait un découpage 70 / 20 / 10 reproductible (graine 42).

Roboflow ajoute des copies augmentées d'une même photo (noms « xxx_jpg.rf.<code>.jpg ») :
toutes les copies d'une photo vont dans le même split, sinon le test contiendrait
des images déjà vues à l'entraînement.

Exemple :
    python -m src.data.remap_yolo --src data/raw/css --dst data/processed/v2
"""
import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

# Classes du dataset d'origine, dans l'ordre de ses identifiants (utilisé si aucun data.yaml n'est trouvé)
CSS_NAMES = ["Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest", "Person",
             "Safety Cone", "Safety Vest", "machinery", "vehicle"]
KEEP = {"Hardhat": "helmet", "Safety Vest": "vest", "Person": "person"}  # origine -> projet
TARGET = ["helmet", "vest", "person"]  # identifiants 0, 1, 2
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SPLITS = ("train", "val", "test")


def find_source_names(src):
    """Noms des classes du dataset : lus dans un data.yaml s'il y en a un, sinon CSS_NAMES."""
    for path in sorted(src.rglob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        names = data.get("names") if isinstance(data, dict) else None
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        if names and any(n in KEEP for n in names):
            return list(names), path
    return CSS_NAMES, None


def to_box(values):
    """Une ligne YOLO contient 4 valeurs (boîte) ou un polygone x1 y1 x2 y2 ... (segmentation)."""
    if len(values) == 4:
        xc, yc, w, h = values
        x1, y1, x2, y2 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
    else:
        xs, ys = values[0::2], values[1::2]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)  # reste dans l'image
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def group_key(stem):
    """Les copies augmentées d'une photo Roboflow partagent le début de leur nom."""
    return stem.split(".rf.")[0]


def find_pairs(src):
    """(image, label) : chaque .txt d'un dossier labels a son image dans le dossier images voisin."""
    pairs, seen, missing = [], set(), 0
    for label in sorted(src.rglob("*.txt")):
        if label.parent.name != "labels":
            continue
        img_dir = label.parent.parent / "images"
        image = next((img_dir / (label.stem + e) for e in IMG_EXTS + tuple(x.upper() for x in IMG_EXTS)
                      if (img_dir / (label.stem + e)).exists()), None)
        if image is None:
            missing += 1
        elif label.stem not in seen:  # même image présente deux fois : gardée une fois
            seen.add(label.stem)
            pairs.append((image, label))
    return pairs, missing


def convert_label(path, id_map, min_size=0.002):
    """Lignes du label converties vers les identifiants du projet ; les autres classes sont ignorées."""
    lines, dropped = [], 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        if cls not in id_map:
            dropped += 1
            continue
        xc, yc, w, h = to_box([float(v) for v in parts[1:]])
        if w < min_size or h < min_size:  # boîte trop petite ou hors image
            continue
        lines.append((id_map[cls], xc, yc, w, h))
    return lines, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="dossier du dataset téléchargé")
    ap.add_argument("--dst", type=Path, required=True, help="dossier de sortie, ex. data/processed/v2")
    ap.add_argument("--split", type=float, nargs=3, default=[0.7, 0.2, 0.1])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefix", default="css_")
    args = ap.parse_args()

    names, yaml_path = find_source_names(args.src)
    id_map = {i: TARGET.index(KEEP[n]) for i, n in enumerate(names) if n in KEEP}
    print(f"Classes d'origine lues dans : {yaml_path or 'liste par défaut CSS_NAMES'}")
    for i, n in enumerate(names):
        print(f"  {i:>2} {n:<16} -> {TARGET[id_map[i]] if i in id_map else 'ignorée'}")

    pairs, missing = find_pairs(args.src)
    if not pairs:
        raise SystemExit(f"Aucun couple image/label trouvé dans {args.src} (dossiers images/ et labels/ ?)")

    groups = defaultdict(list)
    for image, label in pairs:
        groups[group_key(image.stem)].append((image, label))
    keys = sorted(groups)
    random.Random(args.seed).shuffle(keys)
    n_train = round(len(keys) * args.split[0])
    n_val = round(len(keys) * args.split[1])
    split_of = {k: "train" if i < n_train else "val" if i < n_train + n_val else "test"
                for i, k in enumerate(keys)}

    for s in SPLITS:
        (args.dst / "images" / s).mkdir(parents=True, exist_ok=True)
        (args.dst / "labels" / s).mkdir(parents=True, exist_ok=True)

    images, boxes, dropped = Counter(), Counter(), 0
    for key, items in groups.items():
        s = split_of[key]
        for image, label in items:
            lines, d = convert_label(label, id_map)
            dropped += d
            name = args.prefix + image.stem
            shutil.copy2(image, args.dst / "images" / s / (name + image.suffix.lower()))
            (args.dst / "labels" / s / f"{name}.txt").write_text(
                "".join(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n" for c, xc, yc, w, h in lines),
                encoding="utf-8")
            images[s] += 1
            for c, *_ in lines:
                boxes[(s, TARGET[c])] += 1

    print(f"{len(pairs)} images ({len(groups)} photos d'origine), {missing} labels sans image, "
          f"{dropped} boîtes d'autres classes ignorées")
    print("Images par split :", {s: images[s] for s in SPLITS})
    for c in TARGET:
        print(f"  {c:<7}", {s: boxes[(s, c)] for s in SPLITS})


if __name__ == "__main__":
    main()
