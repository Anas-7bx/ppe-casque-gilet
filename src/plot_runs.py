"""Étape 7 — Superpose les courbes de plusieurs entraînements pour les comparer.

Exemple :
    python -m src.plot_runs essai E5_v8n_css
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PANELS = [("train/box_loss", "val/box_loss", "Perte de boîte (train : trait plein, val : pointillé)"),
          ("train/cls_loss", "val/cls_loss", "Perte de classe (train : trait plein, val : pointillé)"),
          ("metrics/mAP50(B)", None, "mAP@0,5 sur la validation"),
          ("metrics/mAP50-95(B)", None, "mAP@0,5:0,95 sur la validation")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="noms des dossiers dans runs/")
    args = ap.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for name in args.runs:
        csv = Path("runs") / name / "results.csv"
        if not csv.exists():
            print(f"Introuvable : {csv}")
            continue
        df = pd.read_csv(csv)
        df.columns = df.columns.str.strip()
        for ax, (col, val_col, title) in zip(axes.flat, PANELS):
            line, = ax.plot(df["epoch"], df[col], label=name)
            if val_col:
                ax.plot(df["epoch"], df[val_col], linestyle="--", color=line.get_color())
            ax.set_title(title)
            ax.set_xlabel("époque")
        best = df["metrics/mAP50(B)"].idxmax()
        print(f"{name:<16} meilleure époque {int(df.loc[best, 'epoch']):>3} | "
              f"mAP50 {df.loc[best, 'metrics/mAP50(B)']:.3f} | "
              f"mAP50-95 {df.loc[best, 'metrics/mAP50-95(B)']:.3f}")

    axes[0, 0].legend()
    fig.tight_layout()
    out = Path("reports/curves.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"Figure : {out}")


if __name__ == "__main__":
    main()
