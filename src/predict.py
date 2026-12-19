"""Prédiction en ligne de commande sur une image, un dossier d'images ou une vidéo.

Enregistre les images annotées et affiche les détections ainsi que la décision d'alerte.

Usage :
    python src/predict.py --source chemin/vers/image.jpg
    python src/predict.py --source chemin/vers/dossier --conf 0.15
"""

import argparse
from pathlib import Path

from model import load_model

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(ROOT / "models" / "firewatch_yolov8n.pt"))
    parser.add_argument("--source", required=True, help="Image, dossier d'images ou vidéo")
    parser.add_argument("--conf", type=float, default=0.15, help="Seuil d'alerte (0,15 = valeur calibrée)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", default=str(ROOT / "results" / "predictions"))
    args = parser.parse_args()

    model = load_model(args.weights)
    n_alerts = n_images = 0
    for r in model.predict(args.source, conf=args.conf, imgsz=args.imgsz, stream=True, verbose=False,
                           save=True, project=str(Path(args.out).resolve()), name="run", exist_ok=True):
        n_images += 1
        name = Path(r.path).name
        if len(r.boxes):
            n_alerts += 1
            dets = ", ".join(f"{model.names[int(c)]} {float(p):.2f}" for c, p in zip(r.boxes.cls, r.boxes.conf))
            print(f"ALERTE  {name}: {dets}")
        else:
            print(f"ok      {name}: rien détecté")
    print(f"\n{n_alerts}/{n_images} image(s) en alerte (seuil {args.conf}). "
          f"Images annotées dans {Path(args.out).resolve() / 'run'}")


if __name__ == "__main__":
    main()
