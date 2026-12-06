"""Étape 5 — Analyse exploratoire d'un dataset YOLO.

Exemple :
    python -m src.data.eda --yaml configs/ppe_v1.yaml
"""
import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # pas de fenêtre : on enregistre les figures
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from PIL import Image

from src.utils import list_images, read_yolo_labels

SPLITS = ("train", "val", "test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=416, help="taille d'entrée du réseau")
    ap.add_argument("--small", type=int, default=16, help="seuil 'petit objet' en px à imgsz")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.yaml.read_text(encoding="utf-8"))
    root, names = Path(cfg["path"]), cfg["names"]
    out = Path("reports/eda") / args.yaml.stem
    out.mkdir(parents=True, exist_ok=True)

    rows = []                     # une ligne par boîte
    n_images, n_empty = Counter(), Counter()
    objects_per_image = defaultdict(list)
    for split in SPLITS:
        if split not in cfg:
            continue
        img_dir = root / cfg[split]
        lbl_dir = Path(str(img_dir).replace("images", "labels"))
        for img_path in list_images(img_dir):
            with Image.open(img_path) as im:   # lit seulement l'en-tête : rapide
                w, h = im.size
            labels = read_yolo_labels(lbl_dir / f"{img_path.stem}.txt")
            n_images[split] += 1
            n_empty[split] += not labels
            objects_per_image[split].append(len(labels))
            r = args.imgsz / max(w, h)      # facteur du letterbox
            for c, _, _, bw, bh in labels:
                side = math.sqrt(bw * w * r * bh * h * r)   # côté moyen en px à imgsz
                rows.append({"split": split, "classe": names[c], "cote_px": side})

    df = pd.DataFrame(rows)
    print("Images par split :", dict(n_images), "| sans annotation :", dict(n_empty))

    counts = df.pivot_table(index="classe", columns="split", values="cote_px",
                            aggfunc="count", fill_value=0)
    counts = counts[[s for s in SPLITS if s in counts.columns]]  # ordre train, val, test
    print("\nBoîtes par classe et par split :\n", counts)

    small = (df.assign(petit=df["cote_px"] < args.small)
               .groupby("classe")["petit"].mean().mul(100).round(1))
    print(f"\n% d'objets de moins de {args.small} px à {args.imgsz} px :\n", small)
    print("\nTaille médiane (px) :\n", df.groupby("classe")["cote_px"].median().round(1))
    counts.to_csv(out / "counts.csv")

    # Figure 1 : nombre de boîtes par classe
    counts.plot(kind="bar", figsize=(7, 4), title="Boîtes par classe et par split")
    plt.ylabel("nombre de boîtes")
    plt.tight_layout()
    plt.savefig(out / "boites_par_classe.png", dpi=120)
    plt.close()

    # Figure 2 : distribution des tailles d'objets à imgsz
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, grp in df.groupby("classe"):
        ax.hist(grp["cote_px"], bins=50, alpha=0.5, label=name)
    ax.axvline(args.small, color="red", linestyle="--", label=f"{args.small} px")
    ax.set(title=f"Taille des objets après redimensionnement à {args.imgsz} px",
           xlabel="côté moyen de la boîte (px)", ylabel="nombre de boîtes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "tailles_objets.png", dpi=120)
    plt.close(fig)

    # Figure 3 : nombre d'objets par image (train)
    plt.figure(figsize=(7, 4))
    plt.hist(objects_per_image["train"], bins=range(0, 40), color="gray")
    plt.title("Objets par image (train)")
    plt.xlabel("nombre d'objets")
    plt.ylabel("nombre d'images")
    plt.tight_layout()
    plt.savefig(out / "objets_par_image.png", dpi=120)
    plt.close()

    print(f"\nFigures et counts.csv enregistrés dans {out}")


if __name__ == "__main__":
    main()