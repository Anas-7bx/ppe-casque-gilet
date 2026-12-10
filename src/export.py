"""Étape 9 — Exporte un modèle .pt en ONNX pour l'inférence CPU, puis l'inspecte.

Exemple :
    python -m src.export --model models/E5_v8n_css.pt --imgsz 416
"""
import argparse
from pathlib import Path

import onnxruntime as ort
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=416)
    args = ap.parse_args()

    # Taille fixe (dynamic=False) : plus simple et plus rapide sur CPU
    onnx_path = Path(YOLO(str(args.model)).export(format="onnx", imgsz=args.imgsz, simplify=True,
                                                  dynamic=False))

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp, out = session.get_inputs()[0], session.get_outputs()[0]
    meta = session.get_modelmeta().custom_metadata_map
    print(f"\nFichier : {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} Mo)")
    print(f"Entrée  : {inp.name} {inp.shape}")
    print(f"Sortie  : {out.name} {out.shape}")
    print(f"Classes : {meta.get('names')}")


if __name__ == "__main__":
    main()
