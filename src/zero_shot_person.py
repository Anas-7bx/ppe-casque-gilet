"""Étape 6 (E0) — Que vaut la classe person du modèle COCO, sans aucun entraînement ?

Exemple :
    python -m src.zero_shot_person --yaml configs/ppe_v2.yaml --split test
"""
import argparse
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO

from src.utils import iou_matrix, list_images, read_yolo_labels, yolo_to_xyxy

COCO_PERSON = 0  # identifiant de 'person' dans les 80 classes COCO


def match(gt, pred, thr=0.5):
    """Appariement glouton : chaque prédiction (triée par score) prend la vérité
    terrain libre de plus forte IoU si IoU >= thr. Retourne (TP, FP, FN)."""
    if len(gt) == 0 or len(pred) == 0:
        return 0, len(pred), len(gt)
    ious = iou_matrix(pred, gt)
    used, tp = set(), 0
    for i in range(len(pred)):  # pred est déjà trié par score décroissant
        j = int(np.argmax(ious[i]))
        if ious[i, j] >= thr and j not in used:
            used.add(j)
            tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.yaml.read_text(encoding="utf-8"))
    person_id = [k for k, v in cfg["names"].items() if v == "person"][0]
    img_dir = Path(cfg["path"]) / cfg[args.split]
    lbl_dir = Path(str(img_dir).replace("images", "labels"))
    images = list_images(img_dir)

    model = YOLO(args.model)
    TP = FP = FN = 0
    for img_path, res in zip(images, model.predict(images, imgsz=args.imgsz, conf=args.conf,
                                                   classes=[COCO_PERSON], device=args.device,
                                                   stream=True, verbose=False)):
        h, w = res.orig_shape
        gt = [yolo_to_xyxy(b, w, h) for c, *b in read_yolo_labels(lbl_dir / f"{img_path.stem}.txt")
              if c == person_id]
        order = res.boxes.conf.cpu().numpy().argsort()[::-1]
        pred = res.boxes.xyxy.cpu().numpy()[order]
        tp, fp, fn = match(np.array(gt), pred)
        TP, FP, FN = TP + tp, FP + fp, FN + fn

    p = TP / max(TP + FP, 1)
    r = TP / max(TP + FN, 1)
    print(f"Images : {len(images)} | personnes annotées : {TP + FN}")
    print(f"TP={TP} FP={FP} FN={FN}")
    print(f"Précision = {p:.3f} | Rappel = {r:.3f} | F1 = {2 * p * r / max(p + r, 1e-9):.3f}")


if __name__ == "__main__":
    main()
