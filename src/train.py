"""Étapes 7 et 15 — Lance une expérience d'entraînement (fine-tuning) YOLO.

Exemples :
    python -m src.train --name E5_v8n_css --data configs/ppe_v2.yaml
    python -m src.train --name E1_v8n_416 --data configs/ppe_v1.yaml
    python -m src.train --name E2_v8n_freeze --data configs/ppe_v1.yaml --freeze 10
"""
import argparse
import shutil
import time
from pathlib import Path

from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer

_save_model = BaseTrainer.save_model


def save_model_robuste(self):
    """Sauvegarde du checkpoint avec nouvelles tentatives.

    Sous Windows, torch.save échoue parfois au hasard (« I/O operation on closed file ») pendant la
    sérialisation en mémoire. Ultralytics ne réessaie que sur RuntimeError : on réessaie aussi sur
    ValueError, et si tout échoue on saute la sauvegarde de cette époque au lieu d'arrêter l'entraînement.
    """
    for essai in range(3):
        try:
            return _save_model(self)
        except (ValueError, RuntimeError, OSError) as err:
            print(f"\nSauvegarde de l'époque {self.epoch + 1} : échec ({err}), nouvel essai {essai + 1}/3")
            time.sleep(1 + essai)
    print(f"Sauvegarde de l'époque {self.epoch + 1} ignorée ; l'entraînement continue.")
    return False


BaseTrainer.save_model = save_model_robuste


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="nom de l'expérience, ex. E5_v8n_css")
    ap.add_argument("--data", required=True, help="fichier YAML du dataset")
    ap.add_argument("--model", default="yolov8n.pt", help="poids de départ (COCO)")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20, help="arrêt si pas de progrès")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--freeze", type=int, default=0, help="couches gelées (10 = backbone)")
    ap.add_argument("--device", default="0", help="0 = premier GPU, cpu = processeur")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true",
                    help="reprend un entraînement interrompu depuis runs/<name>/weights/last.pt")
    args = ap.parse_args()

    if args.resume:  # mêmes réglages qu'au lancement, relus dans le checkpoint
        last = Path("runs") / args.name / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"Aucun checkpoint à reprendre : {last}")
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(args.model)  # charge l'architecture + les poids pré-entraînés
        model.train(
            data=args.data, imgsz=args.imgsz, epochs=args.epochs, patience=args.patience,
            batch=args.batch, freeze=args.freeze, device=args.device, workers=args.workers,
            seed=42, deterministic=True, project=str(Path("runs").resolve()), name=args.name,
            exist_ok=True,
        )

    # Copie du meilleur checkpoint dans models/ pour les étapes suivantes
    best = Path(model.trainer.best)
    Path("models").mkdir(exist_ok=True)
    shutil.copy2(best, Path("models") / f"{args.name}.pt")
    print(f"\nMeilleur modèle : {best} -> models/{args.name}.pt")


if __name__ == "__main__":
    main()
