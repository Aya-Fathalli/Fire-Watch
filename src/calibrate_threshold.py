"""Calibration du seuil d'alerte (expérience d'amélioration).

Évalue le modèle comme un système d'alerte, au niveau de l'image :
- taux de détection : part des images contenant feu ou fumée qui déclenchent une alerte ;
- taux de détection du feu : part des images contenant du feu où une boîte "fire" est prédite ;
- taux de fausses alarmes : part des images sans feu ni fumée qui déclenchent une alerte.

Les prédictions sont calculées une seule fois (conf=0.05), puis filtrées pour chaque seuil.

Usage :
    python src/calibrate_threshold.py --weights models/yolov8n_dfire_640/weights/best.pt \
        --test-dir data/processed/test --out results --name yolov8n
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from model import load_model

FIRE = 1
THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--test-dir", type=Path, default=Path("data/processed/test"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--name", default="model")
    args = parser.parse_args()

    model = load_model(args.weights)
    rows = []
    for r in model.predict(str(args.test_dir / "images"), conf=0.05, imgsz=args.imgsz, stream=True, verbose=False):
        lbl = args.test_dir / "labels" / f"{Path(r.path).stem}.txt"
        classes = {int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip()} if lbl.exists() else set()
        conf, cls = r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
        rows.append({
            "positive": len(classes) > 0,
            "has_fire": FIRE in classes,
            "max_conf": conf.max() if len(conf) else 0.0,
            "max_fire_conf": conf[cls == FIRE].max() if (cls == FIRE).any() else 0.0,
        })
    df = pd.DataFrame(rows)
    print(f"Images positives : {df.positive.sum()} | négatives : {(~df.positive).sum()}")

    res = pd.DataFrame([{
        "threshold": t,
        "detection_rate": (df[df.positive].max_conf >= t).mean(),
        "fire_detection_rate": (df[df.has_fire].max_fire_conf >= t).mean(),
        "false_alarm_rate": (df[~df.positive].max_conf >= t).mean(),
    } for t in THRESHOLDS]).round(3)
    print(res.to_string(index=False))

    args.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out / f"{args.name}_threshold_calibration.csv", index=False)

    plt.figure(figsize=(7, 4))
    plt.plot(res.threshold, res.detection_rate, "o-", label="Taux de détection (images positives)")
    plt.plot(res.threshold, res.fire_detection_rate, "s-", label="Taux de détection du feu")
    plt.plot(res.threshold, res.false_alarm_rate, "^-", label="Taux de fausses alarmes (images négatives)")
    plt.xlabel("Seuil de confiance"); plt.ylabel("Taux"); plt.grid(alpha=.3); plt.legend()
    plt.title(f"{args.name} : calibration du seuil d'alerte")
    plt.savefig(args.out / f"{args.name}_threshold_calibration.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
