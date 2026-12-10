"""Étape 10 — Chaîne complète sur une image ou un dossier : détection ONNX + conformité + dessin.

Exemple :
    python -m src.predict --model models/E5_v8n_css.onnx --source data/processed/v2/images/test
"""
import argparse
import json
import time
from pathlib import Path

import cv2

from src.compliance import evaluate, uses_vest
from src.detector import OnnxDetector
from src.draw import draw
from src.utils import list_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="fichier .onnx")
    ap.add_argument("--source", type=Path, required=True, help="image ou dossier d'images")
    ap.add_argument("--out", type=Path, default=Path("reports/predictions"))
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.45)
    args = ap.parse_args()

    detector = OnnxDetector(args.model, conf=args.conf, iou=args.iou)
    need_vest = uses_vest(detector)  # modèle E5 : casque ET gilet exigés
    print(f"Classes : {detector.names} | règle : {'casque + gilet' if need_vest else 'casque'}")
    images = [args.source] if args.source.is_file() else list_images(args.source)
    args.out.mkdir(parents=True, exist_ok=True)

    results = []
    for img_path in images:
        img = cv2.imread(str(img_path))
        dets, times = detector(img)
        t0 = time.perf_counter()
        workers, summary = evaluate(dets, img.shape, need_vest=need_vest)
        times["conformite"] = (time.perf_counter() - t0) * 1e3
        cv2.imwrite(str(args.out / f"{img_path.stem}.jpg"), draw(img, dets, workers, summary))
        times = {k: round(v, 1) for k, v in times.items()}
        results.append({"image": img_path.name, "resume": summary, "temps_ms": times,
                        "travailleurs": [{"box": [round(v) for v in w.box], "score": round(w.score, 3),
                                          "casque": w.helmet > 0, "tete_nue": w.bare_head > 0,
                                          "gilet": w.vest > 0, "statut": w.status, "raison": w.reason,
                                          "virtuel": w.virtual} for w in workers]})
        print(f"{img_path.name:<40} {summary['travailleurs']} trav. | {summary['CONFORME']} conf. | "
              f"{sum(times.values()):.0f} ms")

    (args.out / "resultats.json").write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    print(f"Images annotées et resultats.json dans {args.out}")


if __name__ == "__main__":
    main()
