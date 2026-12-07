"""Étape 6 — Affiche l'architecture et les cartes de caractéristiques P3, P4, P5.

Exemples :
    python -m src.features.visualize_features --arch
    python -m src.features.visualize_features --image chemin/vers/image.jpg
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

from src.utils import letterbox


def print_architecture(net):
    """Liste les couches : indice, type, couches d'entrée, nombre de paramètres."""
    print(f"{'idx':>3} {'type':<10} {'entrée':<14} {'params':>9}")
    for i, layer in enumerate(net.model):
        n_params = sum(p.numel() for p in layer.parameters())
        print(f"{i:>3} {layer.__class__.__name__:<10} {str(layer.f):<14} {n_params:>9,}")
    print(f"Total : {sum(p.numel() for p in net.parameters()):,} paramètres")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--image", type=Path, help="image à analyser")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--arch", action="store_true", help="affiche seulement l'architecture")
    args = ap.parse_args()

    yolo = YOLO(args.model)
    net = yolo.model.eval()  # le réseau PyTorch (DetectionModel)
    if args.arch or args.image is None:
        print_architecture(net)
        return

    # 1) Les couches qui alimentent la tête Detect = les cartes P3, P4, P5
    head = net.model[-1]
    feature_layers = head.f  # ex. [15, 18, 21] pour YOLOv8n
    captured = {}

    def make_hook(idx):
        def hook(_module, _inp, out):
            captured[idx] = out.detach()
        return hook

    handles = [net.model[i].register_forward_hook(make_hook(i)) for i in feature_layers]

    # 2) Même prétraitement que pendant l'entraînement : letterbox, RGB, /255, CHW
    img = cv2.imread(str(args.image))
    if img is None:
        raise SystemExit(f"Image illisible : {args.image}")
    boxed, _, _ = letterbox(img, args.imgsz)
    rgb = cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0)
    x = x.to(next(net.parameters()).device)
    with torch.no_grad():
        net(x)
    for h in handles:
        h.remove()

    # 3) Une carte = moyenne des canaux, ramenée à la taille de l'image
    out = Path("reports/features")
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    axes[0].imshow(rgb)
    axes[0].set_title(f"Entrée {args.imgsz}x{args.imgsz}")
    for ax, idx, name in zip(axes[1:], feature_layers, ["P3", "P4", "P5"]):
        fmap = captured[idx][0]  # (C, H, W)
        print(f"{name} (couche {idx}) : {tuple(fmap.shape)}")
        heat = fmap.mean(0).cpu().numpy()
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-9)
        heat = cv2.resize(heat, (args.imgsz, args.imgsz), interpolation=cv2.INTER_NEAREST)
        ax.imshow(rgb)
        ax.imshow(heat, cmap="jet", alpha=0.5)
        ax.set_title(f"{name} : {fmap.shape[0]} canaux, {fmap.shape[1]}x{fmap.shape[2]}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    tag = Path(args.model).stem
    fig.savefig(out / f"{args.image.stem}_{tag}_P3P4P5.png", dpi=110)
    plt.close(fig)

    # 4) Les 8 canaux les plus actifs de P3 : chacun réagit à un motif différent
    p3 = captured[feature_layers[0]][0]
    top = p3.mean((1, 2)).argsort(descending=True)[:8]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, c in zip(axes.flat, top.tolist()):
        ax.imshow(p3[c].cpu().numpy(), cmap="viridis")
        ax.set_title(f"P3 canal {c}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / f"{args.image.stem}_{tag}_P3_canaux.png", dpi=110)
    plt.close(fig)
    print(f"Figures enregistrées dans {out}")


if __name__ == "__main__":
    main()
