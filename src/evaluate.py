"""Évaluation d'un modèle entraîné sur le jeu de test D-Fire.

Calcule :
- les métriques de détection standards (mAP@50, mAP@50-95, précision, rappel) par classe ;
- le taux de fausses alarmes au niveau image sur les images négatives (ni feu ni fumée).

Usage :
    python src/evaluate.py --weights models/yolov8n_dfire_640/weights/best.pt
"""

import argparse
import json
from pathlib import Path

from model import load_model


def false_alarm_rate(model, test_dir: Path, conf: float, imgsz: int) -> float:
    """Proportion d'images négatives où le modèle détecte au moins un objet."""
    negatives = [
        test_dir / "images" / f"{lbl.stem}.jpg"
        for lbl in (test_dir / "labels").glob("*.txt")
        if lbl.stat().st_size == 0
    ]
    negatives = [p for p in negatives if p.exists()]
    if not negatives:
        return float("nan")
    alarms = 0
    for i in range(0, len(negatives), 64):
        results = model.predict(negatives[i:i + 64], conf=conf, imgsz=imgsz, verbose=False)
        alarms += sum(len(r.boxes) > 0 for r in results)
    return alarms / len(negatives)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default="data/processed/dfire.yaml")
    parser.add_argument("--test-dir", type=Path, default=Path("data/processed/test"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25, help="Seuil d'alerte")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    model = load_model(args.weights)
    metrics = model.val(data=args.data, split="test", imgsz=args.imgsz, plots=True)

    report = {
        "weights": args.weights,
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "per_class_mAP50-95": {
            model.names[int(c)]: float(m) for c, m in zip(metrics.box.ap_class_index, metrics.box.maps[metrics.box.ap_class_index])
        },
        "false_alarm_rate": false_alarm_rate(model, args.test_dir, args.conf, args.imgsz),
        "alarm_conf_threshold": args.conf,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"{Path(args.weights).parent.parent.name}_metrics.json"
    out_file.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Résultats enregistrés dans {out_file}")


if __name__ == "__main__":
    main()
