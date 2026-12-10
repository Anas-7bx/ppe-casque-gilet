"""Étape 9 — Tests du post-traitement du détecteur ONNX (sans fichier .onnx). Lancer : python -m pytest -q"""
import numpy as np

from src.detector import OnnxDetector, nms


def test_nms_supprime_les_doublons():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7])
    assert nms(boxes, scores, 0.45).tolist() == [0, 2]


def faux_detecteur():
    """Un OnnxDetector sans session : on teste seulement postprocess."""
    det = OnnxDetector.__new__(OnnxDetector)
    det.names, det.conf, det.iou = {0: "helmet", 1: "vest", 2: "person"}, 0.35, 0.45
    return det


def test_postprocess_decodage_et_nms_par_classe():
    # 3 propositions au format (1, 4 + 3 classes, N) : cx, cy, w, h puis un score par classe
    props = np.array([
        [100, 100, 40, 40, 0.9, 0.0, 0.0],   # casque
        [102, 101, 40, 40, 0.0, 0.8, 0.0],   # gilet au même endroit : autre classe, gardé
        [101, 100, 40, 40, 0.6, 0.0, 0.0],   # doublon du casque : supprimé
    ], dtype=np.float32)
    output = props.T[None]
    dets = faux_detecteur().postprocess(output, 1.0, (0, 0), (416, 416))
    assert sorted(d.name for d in dets) == ["helmet", "vest"]
    helmet = next(d for d in dets if d.name == "helmet")
    assert np.allclose(helmet.box, (80, 80, 120, 120))


def test_postprocess_annule_le_letterbox():
    props = np.array([[208, 208, 104, 52, 0.0, 0.0, 0.9]], dtype=np.float32)  # une personne
    # image d'origine 832 x 624 -> r = 0.5, bandes de 52 px en haut et en bas
    dets = faux_detecteur().postprocess(props.T[None], 0.5, (0, 52), (624, 832))
    assert dets[0].name == "person"
    assert np.allclose(dets[0].box, (312, 260, 520, 364))
