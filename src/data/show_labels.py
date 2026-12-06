"""Étape 4 — Dessine les annotations YOLO sur quelques images pour les vérifier à l'œil.

Exemple :
    python -m src.data.show_labels --yaml configs/ppe_v1.yaml --split train --n 12
"""
import argparse
import random
from pathlib import Path

import cv2
import yaml

from src.utils import list_images, read_yolo_labels, yolo_to_xyxy

COLORS = [(0, 200, 255), (60, 60, 230), (230, 160, 40), (80, 200, 80), (200, 80, 200)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", type=Path, required=True, help="fichier de config du dataset")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=12, help="nombre d'images à dessiner")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.yaml.read_text(encoding="utf-8"))
    root, names = Path(cfg["path"]), cfg["names"]
    img_dir = root / cfg[args.split]
    lbl_dir = Path(str(img_dir).replace("images", "labels"))
    out = args.out or Path("reports/check_labels") / f"{args.yaml.stem}_{args.split}"
    out.mkdir(parents=True, exist_ok=True)

    images = list_images(img_dir)
    random.Random(args.seed).shuffle(images)
    for img_path in images[: args.n]:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        for c, *box in read_yolo_labels(lbl_dir / f"{img_path.stem}.txt"):
            x1, y1, x2, y2 = map(int, yolo_to_xyxy(box, w, h))
            color = COLORS[c % len(COLORS)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, str(names[c]), (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{img_path.stem}.jpg"), img)
    print(f"{min(args.n, len(images))} images annotées dans {out}")


if __name__ == "__main__":
    main()