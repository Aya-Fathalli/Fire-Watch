# Modèles

Les poids entraînés (`.pt`) ne sont **pas** versionnés sur GitHub (taille). Ultralytics enregistre chaque entraînement dans `models/<nom_experience>/` :

```
models/yolov8n_dfire_640/
├── weights/
│   ├── best.pt    # meilleur modèle (mAP validation)
│   └── last.pt
├── results.csv    # métriques par epoch
└── *.png          # courbes, matrice de confusion
```

## Expériences prévues

| Nom | Modèle | imgsz | Augmentations | Statut |
|---|---|---|---|---|
| `yolov8n_dfire_640` | YOLOv8n | 640 | par défaut | à faire |
| `yolo11n_dfire_640` | YOLO11n | 640 | par défaut | à faire |
| `yolov8s_dfire_640` | YOLOv8s | 640 | par défaut | à faire |
| `rtdetr-l_dfire_640` | RT-DETR-L | 640 | par défaut | à faire |
| `best_dfire_960` | meilleur ci-dessus | 960 | par défaut | à faire |
| `best_dfire_aug` | meilleur ci-dessus | 640 | brouillard, flou, luminosité | à faire |

Les meilleurs poids finaux seront partagés via un lien (Google Drive / Hugging Face) indiqué ici.
