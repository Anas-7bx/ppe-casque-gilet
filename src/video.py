"""Étape 12 (bonus) — Vidéo ou webcam, image par image : détection ONNX + conformité + dessin.

Exemples :
    python -m src.video --model models/E5_v8n_css.onnx --source chantier.mp4
    python -m src.video --model models/E5_v8n_css.onnx --source chantier.mp4 --stride 2
    python -m src.video --model models/E5_v8n_css.onnx --source 0          # webcam en direct (q pour quitter)
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from src.compliance import evaluate, uses_vest
from src.detector import OnnxDetector
from src.draw import draw


class Mp4Writer:
    """Écrit une vidéo MP4 H.264, lisible dans tous les navigateurs (ffmpeg fourni par imageio-ffmpeg)."""

    def __init__(self, path, fps, width, height):
        self.size = (width - width % 2, height - height % 2)     # H.264 exige des dimensions paires
        self.gen = imageio_ffmpeg.write_frames(
            str(path), self.size, fps=fps, pix_fmt_in="bgr24", codec="libx264", quality=6,
            macro_block_size=2, ffmpeg_log_level="error", output_params=["-preset", "veryfast"])
        self.gen.send(None)                                        # démarre ffmpeg

    def write(self, frame_bgr):
        w, h = self.size
        self.gen.send(np.ascontiguousarray(frame_bgr[:h, :w]))

    def close(self):
        self.gen.close()


def analyse_frame(detector, frame):
    """Une image : détection + conformité + dessin. Retourne (image annotée, travailleurs, résumé, temps ms)."""
    dets, times = detector(frame)
    t0 = time.perf_counter()
    workers, summary = evaluate(dets, frame.shape, need_vest=uses_vest(detector))
    t1 = time.perf_counter()
    annotated = draw(frame, dets, workers, summary)
    times["conformite"] = (t1 - t0) * 1e3
    times["dessin"] = (time.perf_counter() - t1) * 1e3
    return annotated, workers, summary, times


def process_video(detector, source, out_path, stride=1, max_frames=None, progress=None):
    """Analyse 1 image sur `stride`, écrit la vidéo annotée dans out_path.

    Retourne (une ligne de statistiques par image analysée, fps de la vidéo d'origine).
    progress(index, total) est appelé après chaque image analysée (barre de progression).
    """
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"Impossible d'ouvrir la vidéo {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    writer = Mp4Writer(out_path, fps / stride, width, height)       # même durée que l'original
    rows, index = [], 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                annotated, _, summary, times = analyse_frame(detector, frame)
                writer.write(annotated)
                rows.append({"image": index, "temps_s": round(index / fps, 2),
                             "travailleurs": summary["travailleurs"], "conformes": summary["CONFORME"],
                             "non_conformes": summary["NON_CONFORME"],
                             "indetermines": summary["INDETERMINE"], "taux": summary["taux_conformite"],
                             "latence_ms": round(sum(times.values()), 1)})
                if progress:
                    progress(index + 1, total)
                if max_frames and len(rows) >= max_frames:
                    break
            index += 1
    finally:
        cap.release()
        writer.close()
    return rows, fps


def summarize(rows):
    """Résumé de toute la vidéo à partir des lignes de process_video."""
    if not rows:
        return {"images_analysees": 0}
    lat = [r["latence_ms"] for r in rows]
    with_nc = sum(r["non_conformes"] > 0 for r in rows)
    return {"images_analysees": len(rows),
            "latence_mediane_ms": round(statistics.median(lat), 1),
            "fps_traitement": round(1000 / statistics.median(lat), 1),
            "max_travailleurs": max(r["travailleurs"] for r in rows),
            "images_avec_non_conforme": with_nc,
            "part_images_non_conformes": round(with_nc / len(rows), 3)}


def live(detector, cam_index=0):
    """Webcam en direct dans une fenêtre OpenCV. Touche q pour quitter."""
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise SystemExit(f"Webcam {cam_index} introuvable")
    print("Webcam ouverte : touche q dans la fenêtre pour quitter")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        annotated, *_ = analyse_frame(detector, frame)
        fps = 1 / (time.perf_counter() - t0)
        cv2.putText(annotated, f"{fps:.0f} FPS (CPU)", (8, annotated.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Detection EPI - q pour quitter", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="fichier .onnx")
    ap.add_argument("--source", required=True, help="fichier vidéo, ou numéro de webcam (0)")
    ap.add_argument("--out", type=Path, default=Path("reports/videos"))
    ap.add_argument("--stride", type=int, default=1, help="analyse 1 image sur N (2 = deux fois plus vite)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.45)
    args = ap.parse_args()

    detector = OnnxDetector(args.model, conf=args.conf, iou=args.iou)
    if args.source.isdigit():
        live(detector, int(args.source))
        return

    src = Path(args.source)
    out_video = args.out / f"{src.stem}_annote.mp4"

    def progress(i, total):
        if i % 50 == 1 or i == total:
            print(f"  image {i}/{total or '?'}")

    t0 = time.perf_counter()
    rows, fps = process_video(detector, src, out_video, stride=args.stride, progress=progress)
    resume = summarize(rows)
    resume.update({"video": src.name, "fps_video": round(fps, 2), "stride": args.stride,
                   "duree_traitement_s": round(time.perf_counter() - t0, 1)})
    if rows:
        with open(args.out / f"{src.stem}_images.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.out / f"{src.stem}_resume.json").write_text(json.dumps(resume, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    print(json.dumps(resume, indent=2, ensure_ascii=False))
    print(f"Vidéo annotée : {out_video}")


if __name__ == "__main__":
    main()
