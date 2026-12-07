"""Étape 8 — Évalue un modèle sur le split test et ajoute une ligne au tableau de résultats.

Exemple :
    python -m src.evaluate --model models/E5_v8n_css.pt --data configs/ppe_v2.yaml
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    model = YOLO(str(args.model))
    m = model.val(data=args.data, split="test", imgsz=args.imgsz, batch=16, device=args.device,
                  project=str(Path("runs/test").resolve()), name=args.model.stem, exist_ok=True)

    row = {"modele": args.model.stem, "imgsz": args.imgsz,
           "mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4),
           "precision": round(float(m.box.mp), 4), "rappel": round(float(m.box.mr), 4),
           "taille_Mo": round(args.model.stat().st_size / 1e6, 2)}
    for i, c in enumerate(m.ap_class_index):  # AP@0,5 de chaque classe
        row[f"AP50_{model.names[int(c)]}"] = round(float(m.box.ap50[i]), 4)

    out = Path("reports/results")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.model.stem}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    table = out / "tableau.csv"  # une ligne par modèle, remplacée si on réévalue
    df = pd.read_csv(table) if table.exists() else pd.DataFrame()
    if not df.empty:
        df = df[df["modele"] != row["modele"]]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(table, index=False)
    print("\n", df.to_string(index=False))


if __name__ == "__main__":
    main()
