"""Étape 11 — Mesure la latence CPU de la chaîne complète, étape par étape.

Exemple :
    python -m src.benchmark --model models/E5_v8n_css.onnx --source data/processed/v2/images/test
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from src.compliance import evaluate, uses_vest
from src.detector import OnnxDetector
from src.draw import draw
from src.utils import list_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--n", type=int, default=100, help="nombre d'images mesurées")
    ap.add_argument("--warmup", type=int, default=10, help="passes de chauffe non comptées")
    ap.add_argument("--threads", type=int, default=None, help="threads ONNX Runtime")
    args = ap.parse_args()

    detector = OnnxDetector(args.model, threads=args.threads)
    need_vest = uses_vest(detector)
    images = [cv2.imread(str(p)) for p in list_images(args.source)[: args.n]]
    for _ in range(args.warmup):                   # chauffe : caches, allocations mémoire
        detector(images[0])

    rows = []
    for img in images:
        dets, t = detector(img)
        t0 = time.perf_counter()
        workers, summary = evaluate(dets, img.shape, need_vest=need_vest)
        t1 = time.perf_counter()
        draw(img, dets, workers, summary)
        t2 = time.perf_counter()
        t["conformite"], t["dessin"] = (t1 - t0) * 1e3, (t2 - t1) * 1e3
        t["total"] = sum(t.values())
        rows.append(t)

    stats = {}
    print(f"{'étape':<12} {'médiane':>9} {'p95':>9}   (ms, {len(rows)} images)")
    for key in rows[0]:
        values = np.array([r[key] for r in rows])
        stats[key] = {"mediane": round(float(np.median(values)), 2),
                      "p95": round(float(np.percentile(values, 95)), 2)}
        print(f"{key:<12} {stats[key]['mediane']:>9.1f} {stats[key]['p95']:>9.1f}")
    fps = 1000 / stats["total"]["mediane"]
    cpu = platform.processor() or platform.machine()
    print(f"\nFPS (médiane) : {fps:.1f} | CPU : {cpu} | {os.cpu_count()} threads logiques")
    print("Objectif cahier des charges : total <= 100 ms ->",
          "OK" if stats["total"]["mediane"] <= 100 else "NON ATTEINT")

    out = Path("reports/results")
    out.mkdir(parents=True, exist_ok=True)
    report = {"modele": args.model.name, "cpu": cpu, "threads_logiques": os.cpu_count(),
              "images": len(rows), "fps": round(fps, 1), "latence_ms": stats}
    (out / f"benchmark_{args.model.stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
