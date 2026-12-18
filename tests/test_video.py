"""Étape 12 — Test du traitement vidéo avec un faux détecteur (sans modèle). Lancer : python -m pytest -q"""
import cv2
import numpy as np

from src.video import process_video, summarize


def faux_detecteur(frame):
    """Remplace le modèle ONNX : aucune détection, temps nuls."""
    return [], {"pre": 0.0, "inference": 0.0, "post": 0.0}


def test_video_annotee(tmp_path):
    src = tmp_path / "entree.avi"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 10, (65, 49))   # dimensions impaires
    for i in range(10):
        vw.write(np.full((49, 65, 3), i * 20, np.uint8))
    vw.release()

    out = tmp_path / "sortie.mp4"
    rows, fps = process_video(faux_detecteur, src, out, stride=3)
    assert [r["image"] for r in rows] == [0, 3, 6, 9]          # 1 image sur 3
    assert fps == 10

    cap = cv2.VideoCapture(str(out))
    n = 0
    while cap.read()[0]:
        n += 1
    assert n == 4                                               # la vidéo annotée est lisible
    assert summarize(rows)["images_analysees"] == 4
