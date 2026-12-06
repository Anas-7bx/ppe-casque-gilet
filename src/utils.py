"""Fonctions partagées par tous les scripts du projet."""
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder):
    """Liste triée des images d'un dossier (non récursif)."""
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


# ---------- Conversions de boîtes ----------
def xyxy_to_yolo(box, img_w, img_h):
    """(x1, y1, x2, y2) en pixels -> (xc, yc, w, h) normalisés entre 0 et 1."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h,
            (x2 - x1) / img_w, (y2 - y1) / img_h)


def yolo_to_xyxy(box, img_w, img_h):
    """(xc, yc, w, h) normalisés -> (x1, y1, x2, y2) en pixels."""
    xc, yc, w, h = box
    return ((xc - w / 2) * img_w, (yc - h / 2) * img_h,
            (xc + w / 2) * img_w, (yc + h / 2) * img_h)


# ---------- Fichiers d'annotations YOLO ----------
def read_yolo_labels(path):
    """Lit un .txt YOLO -> liste de (classe, xc, yc, w, h). Liste vide si absent."""
    path = Path(path)
    if not path.exists():
        return []
    labels = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5:
            labels.append((int(parts[0]), *map(float, parts[1:])))
    return labels


def write_yolo_labels(path, labels):
    """Écrit une liste de (classe, xc, yc, w, h) dans un .txt YOLO."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in labels]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# ---------- IoU ----------
def iou_xyxy(a, b):
    """IoU entre deux boîtes (x1, y1, x2, y2)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def iou_matrix(boxes_a, boxes_b):
    """Matrice d'IoU (N x M) entre deux tableaux de boîtes (N, 4) et (M, 4)."""
    a = np.asarray(boxes_a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float32).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


# ---------- Letterbox ----------
def letterbox(img, size=416, color=(114, 114, 114)):
    """Redimensionne sans déformer puis complète en carré size x size.

    Retourne (image_carrée, r, (pad_x, pad_y)) où r est le facteur d'échelle :
    un point (x, y) de l'image d'origine devient (x * r + pad_x, y * r + pad_y).
    """
    h, w = img.shape[:2]
    r = min(size / w, size / h)
    new_w, new_h = round(w * r), round(h * r)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - new_w) / 2, (size - new_h) / 2
    left, top_pad = round(pad_x - 0.1), round(pad_y - 0.1)
    right, bottom = size - new_w - left, size - new_h - top_pad
    out = cv2.copyMakeBorder(resized, top_pad, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return out, r, (left, top_pad)