"""Entraînement (fine-tuning) d'un détecteur sur D-Fire.

Usage :
    python src/train.py --model yolov8n --epochs 50 --imgsz 640
    python src/train.py --model rtdetr-l --epochs 50 --imgsz 640 --batch 8
"""

import argparse
from pathlib import Path

from model import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolov8n", help="Nom court ou chemin .pt")
    parser.add_argument("--data", default="data/processed/dfire.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", default=None, help="Nom de l'expérience")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="models", help="Dossier de sortie (ex. un dossier Google Drive)")
    args = parser.parse_args()

    model = load_model(args.model)
    name = args.name or f"{args.model}_dfire_{args.imgsz}"

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(Path(args.project).resolve()),  # chemin absolu : sinon Ultralytics ajoute runs/detect/
        name=name,
        seed=args.seed,
        patience=15,  # early stopping
        # Augmentations (à faire varier dans les expériences)
        hsv_v=0.4,    # luminosité
        degrees=0.0,
        fliplr=0.5,
        mosaic=1.0,
    )


if __name__ == "__main__":
    main()
