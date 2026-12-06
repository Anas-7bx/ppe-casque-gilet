"""Étape 3 — Résume un dossier de données brutes, sans rien modifier."""
import argparse
from collections import Counter
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description="Résumé d'un dossier de données brutes")
    parser.add_argument("root", type=Path, help="ex. data/raw/hhw")
    args = parser.parse_args()

    if not args.root.exists():
        raise SystemExit(f"Dossier introuvable : {args.root}")

    per_dir, per_ext = Counter(), Counter()
    for f in args.root.rglob("*"):
        if f.is_file():
            per_dir[f.parent.relative_to(args.root).as_posix()] += 1
            per_ext[f.suffix.lower() or "(aucune)"] += 1

    print(f"== {args.root} ==")
    print("\nFichiers par dossier :")
    for d, n in sorted(per_dir.items()):
        print(f"  {d:<50} {n:>6}")

    print("\nFichiers par extension :")
    for ext, n in per_ext.most_common():
        print(f"  {ext:<10} {n:>6}")

    # Un dataset au format YOLO contient un data.yaml avec la liste des classes
    for y in args.root.rglob("*.yaml"):
        with open(y, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        if "names" in cfg:
            names = cfg["names"]
            print(f"\n{y.relative_to(args.root).as_posix()} -> {len(names)} classes : {names}")


if __name__ == "__main__":
    main()