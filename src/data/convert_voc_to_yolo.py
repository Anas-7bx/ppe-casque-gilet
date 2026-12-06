"""Étape 4 — Convertit un dataset PASCAL VOC (images + XML) au format YOLO.

Exemple :
    python -m src.data.convert_voc_to_yolo --src data/raw/hhw --dst data/processed/v1 \
        --classes helmet head person --prefix hhw_
"""
import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2

from src.utils import IMG_EXTS, write_yolo_labels, xyxy_to_yolo


def find_dir(root, candidates):
    """Premier sous-dossier de root dont le nom est dans candidates."""
    for p in [root, *root.rglob("*")]:
        if p.is_dir() and p.name.lower() in candidates:
            return p
    raise SystemExit(f"Aucun dossier {candidates} trouvé dans {root}")


def parse_voc(xml_path):
    """Lit un XML VOC -> (largeur, hauteur, [(nom_classe, x1, y1, x2, y2), ...])."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = int(float(size.findtext("width", "0"))) if size is not None else 0
    h = int(float(size.findtext("height", "0"))) if size is not None else 0
    objects = []
    for obj in root.iter("object"):
        name = obj.findtext("name", "").strip().lower()
        bb = obj.find("bndbox")
        if bb is None:
            continue
        coords = [float(bb.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax")]
        objects.append((name, *coords))
    return w, h, objects


def main():
    ap = argparse.ArgumentParser(description="VOC -> YOLO avec découpage train/val/test")
    ap.add_argument("--src", type=Path, required=True, help="dossier brut (images + annotations)")
    ap.add_argument("--dst", type=Path, required=True, help="dossier YOLO de sortie")
    ap.add_argument("--classes", nargs="+", required=True,
                    help="classes gardées, dans l'ordre des identifiants (0, 1, 2...)")
    ap.add_argument("--split", nargs=3, type=float, default=[0.7, 0.2, 0.1])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefix", default="", help="préfixe ajouté aux noms de fichiers")
    args = ap.parse_args()

    class_ids = {name.lower(): i for i, name in enumerate(args.classes)}
    img_dir = find_dir(args.src, {"images", "jpegimages"})
    ann_dir = find_dir(args.src, {"annotations"})
    images = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    xmls = sorted(ann_dir.glob("*.xml"))
    print(f"{len(xmls)} XML, {len(images)} images trouvées")

    # Découpage reproductible : même seed = même répartition
    random.Random(args.seed).shuffle(xmls)
    n = len(xmls)
    n_train, n_val = int(n * args.split[0]), int(n * args.split[1])
    splits = {"train": xmls[:n_train], "val": xmls[n_train:n_train + n_val],
              "test": xmls[n_train + n_val:]}

    kept, ignored, skipped_small, missing = Counter(), Counter(), 0, 0
    for split, files in splits.items():
        (args.dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        for xml_path in files:
            img_path = images.get(xml_path.stem)
            if img_path is None:
                missing += 1
                continue
            w, h, objects = parse_voc(xml_path)
            if w <= 0 or h <= 0:  # taille absente du XML : on lit l'image
                h, w = cv2.imread(str(img_path)).shape[:2]
            labels = []
            for name, x1, y1, x2, y2 in objects:
                if name not in class_ids:
                    ignored[name] += 1
                    continue
                # On ramène la boîte dans l'image et on écarte les boîtes dégénérées
                x1, x2 = max(0.0, x1), min(float(w), x2)
                y1, y2 = max(0.0, y1), min(float(h), y2)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    skipped_small += 1
                    continue
                labels.append((class_ids[name], *xyxy_to_yolo((x1, y1, x2, y2), w, h)))
                kept[(split, name)] += 1
            out_name = f"{args.prefix}{img_path.stem}"
            shutil.copy2(img_path, args.dst / "images" / split / f"{out_name}{img_path.suffix.lower()}")
            write_yolo_labels(args.dst / "labels" / split / f"{out_name}.txt", labels)

    print("\nImages par split :", {s: len(f) for s, f in splits.items()})
    print("Boîtes gardées :")
    for name in args.classes:
        row = {s: kept[(s, name.lower())] for s in splits}
        print(f"  {name:<10} {row}")
    print("Classes ignorées :", dict(ignored) or "aucune")
    print(f"Boîtes trop petites écartées : {skipped_small} | images manquantes : {missing}")


if __name__ == "__main__":
    main()