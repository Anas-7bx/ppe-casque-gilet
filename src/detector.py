"""Étape 9 — Détecteur ONNX écrit à la main : letterbox, inférence, décodage, NMS.

Exemple :
    python -m src.detector --model models/E5_v8n_css.onnx --image chemin/image.jpg
"""
import argparse
import ast
import time
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

from src.utils import iou_matrix, letterbox


@dataclass
class Detection:
    box: tuple  # (x1, y1, x2, y2) en pixels de l'image d'origine
    score: float
    cls: int
    name: str


def nms(boxes, scores, iou_thr):
    """Non-Maximum Suppression : garde la meilleure boîte, supprime celles qui la recouvrent."""
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        best = order[0]
        keep.append(best)
        if order.size == 1:
            break
        ious = iou_matrix(boxes[best:best + 1], boxes[order[1:]])[0]
        order = order[1:][ious < iou_thr]
    return np.array(keep, dtype=int)


class OnnxDetector:
    def __init__(self, onnx_path, conf=0.35, iou=0.45, threads=None):
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name, self.imgsz = inp.name, inp.shape[2]
        meta = self.session.get_modelmeta().custom_metadata_map  # Ultralytics y range les noms
        self.names = ast.literal_eval(meta["names"]) if "names" in meta else {}
        self.conf, self.iou = conf, iou

    def preprocess(self, img_bgr):
        boxed, r, pad = letterbox(img_bgr, self.imgsz)
        x = boxed[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
        x = np.ascontiguousarray(x, dtype=np.float32) / 255.0
        return x[None], r, pad  # ajoute la dimension batch

    def postprocess(self, output, r, pad, orig_shape):
        pred = output[0].T  # (1, 4 + nc, N) -> (N, 4 + nc)
        scores_all = pred[:, 4:]
        cls = scores_all.argmax(1)
        scores = scores_all.max(1)
        keep = scores >= self.conf
        pred, cls, scores = pred[keep], cls[keep], scores[keep]
        if len(pred) == 0:
            return []

        cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

        # NMS par classe : on décale chaque classe pour qu'elles ne se chevauchent jamais
        shifted = boxes + cls[:, None] * 4096.0
        keep = nms(shifted, scores, self.iou)
        boxes, scores, cls = boxes[keep], scores[keep], cls[keep]

        # Retour aux coordonnées de l'image d'origine : on annule le letterbox
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / r
        oh, ow = orig_shape
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, ow)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, oh)

        return [Detection(tuple(map(float, b)), float(s), int(c), self.names.get(int(c), str(c)))
                for b, s, c in zip(boxes, scores, cls)]

    def __call__(self, img_bgr):
        """Retourne (détections, temps en ms par étape)."""
        t0 = time.perf_counter()
        x, r, pad = self.preprocess(img_bgr)
        t1 = time.perf_counter()
        output = self.session.run(None, {self.input_name: x})[0]
        t2 = time.perf_counter()
        dets = self.postprocess(output, r, pad, img_bgr.shape[:2])
        t3 = time.perf_counter()
        times = {"pre": (t1 - t0) * 1e3, "inference": (t2 - t1) * 1e3, "post": (t3 - t2) * 1e3}
        return dets, times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()

    det = OnnxDetector(args.model, conf=args.conf)
    print(f"Entrée du réseau : 1 x 3 x {det.imgsz} x {det.imgsz} | classes : {det.names}")
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Image illisible : {args.image}")
    dets, times = det(img)
    for d in dets:
        print(f"  {d.name:<8} {d.score:.2f}  {tuple(round(v) for v in d.box)}")
    print({k: round(v, 1) for k, v in times.items()}, "ms")


if __name__ == "__main__":
    main()
