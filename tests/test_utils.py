"""Tests des fonctions de base. Lancer : python -m pytest -q"""
import numpy as np

from src.utils import iou_xyxy, letterbox, xyxy_to_yolo, yolo_to_xyxy


def test_conversion_aller_retour():
    box = (340, 150, 380, 190)
    back = yolo_to_xyxy(xyxy_to_yolo(box, 500, 375), 500, 375)
    assert np.allclose(back, box)


def test_iou():
    assert iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(iou_xyxy((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-6


def test_letterbox_taille_et_coordonnees():
    img = np.zeros((375, 500, 3), np.uint8)
    out, r, (px, py) = letterbox(img, 416)
    assert out.shape == (416, 416, 3)
    assert abs(500 * r + 2 * px - 416) <= 1  # largeur remplie
    assert py > 0                            # bandes en haut et en bas
