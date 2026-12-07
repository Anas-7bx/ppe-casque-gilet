"""Étape 14 — Test de la conversion du dataset Construction Site Safety (faux dataset au format Roboflow)."""
import sys
from collections import defaultdict

import cv2
import numpy as np

from src.data import remap_yolo

NAMES = remap_yolo.CSS_NAMES  # 0 Hardhat ... 5 Person ... 7 Safety Vest


def make_dataset(root):
    root.mkdir(parents=True)
    (root / "data.yaml").write_text("names: [" + ", ".join(f"'{n}'" for n in NAMES) + "]\n",
                                    encoding="utf-8")
    for split in ("train", "valid"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
    for i in range(10):  # 10 photos, 2 copies augmentées chacune
        split = "train" if i < 8 else "valid"
        for copy in ("aaa", "bbb"):
            stem = f"photo{i}_jpg.rf.{copy}{i}"
            cv2.imwrite(str(root / split / "images" / f"{stem}.jpg"), np.zeros((8, 8, 3), np.uint8))
            (root / split / "labels" / f"{stem}.txt").write_text(
                "0 0.5 0.2 0.1 0.1\n"                       # Hardhat -> helmet (0)
                "7 0.5 0.5 0.3 0.3\n"                       # Safety Vest -> vest (1)
                "2 0.4 0.2 0.1 0.1\n"                       # NO-Hardhat -> ignorée
                "5 0.3 0.2 0.7 0.2 0.7 0.9 0.3 0.9\n",      # Person en polygone -> person (2)
                encoding="utf-8")


def test_conversion_et_decoupage(tmp_path, monkeypatch):
    src, dst = tmp_path / "css", tmp_path / "v2"
    make_dataset(src)
    monkeypatch.setattr(sys, "argv", ["remap_yolo", "--src", str(src), "--dst", str(dst)])
    remap_yolo.main()

    split_of_photo = defaultdict(set)
    labels = list((dst / "labels").rglob("*.txt"))
    assert len(labels) == 20 and len(list((dst / "images").rglob("*.jpg"))) == 20
    for lbl in labels:
        split_of_photo[remap_yolo.group_key(lbl.stem)].add(lbl.parent.name)
        rows = [line.split() for line in lbl.read_text(encoding="utf-8").splitlines()]
        assert [r[0] for r in rows] == ["0", "1", "2"]          # NO-Hardhat a disparu
        xc, yc, w, h = map(float, rows[2][1:])
        assert abs(xc - 0.5) < 1e-6 and abs(h - 0.7) < 1e-6     # polygone -> boîte
    assert all(len(s) == 1 for s in split_of_photo.values())    # copies d'une photo dans le même split
