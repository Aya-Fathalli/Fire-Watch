# Modèles

**Le modèle final est inclus** : `firewatch_yolov8n.pt` = `best.pt` de l'expérience `yolov8n_dfire_640` (6,5 Mo), utilisé par la démo et `src/predict.py`. Les autres poids ne sont pas versionnés.

Ultralytics enregistre chaque entraînement dans `models/<nom_experience>/` :

```
models/yolov8n_dfire_640/
├── weights/
│   ├── best.pt    # meilleur modèle (mAP validation)
│   └── last.pt
├── results.csv    # métriques par epoch
└── *.png          # courbes, matrices de confusion, exemples de prédictions
```

## Expériences réalisées

| Nom | Modèle | Epochs | imgsz | batch | Durée (T4) | mAP50 val | Taille |
|---|---|---|---|---|---|---|---|
| `test_run` | YOLOv8n | 5 | 640 | 16 | ~12 min | 0,618 | 6,5 Mo |
| `yolov8n_dfire_640` | YOLOv8n | 25 | 640 | 32 | 1h32 | **0,747** | 6,5 Mo |
| `yolo11n_dfire_640` | YOLO11n | 15 | 640 | 32 | 55 min | 0,715 | 5,5 Mo |

Tous les modèles partent des poids pré-entraînés sur COCO, avec `seed=42` et `patience=15`.

## Expériences abandonnées (manque de temps GPU)

- **RT-DETR-L** : 3 à 4 fois plus lent à entraîner que YOLO nano.
- **Résolution 960** et **augmentations ciblées supplémentaires** : reportées en perspectives.
