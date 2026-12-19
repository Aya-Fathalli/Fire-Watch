# Résultats

## Fichiers

| Fichier | Contenu |
|---|---|
| `yolov8n_dfire_640_metrics.json` | Métriques de YOLOv8n sur le jeu de test (généré par `src/evaluate.py`) |
| `yolo11n_dfire_640_metrics.json` | Métriques de YOLO11n sur le jeu de test |
| `comparison_epoch15.csv` | Comparaison YOLOv8n / YOLO11n à 15 epochs (validation, extrait de `results.csv`) |
| `yolov8n_threshold_calibration.csv` / `.png` | Calibration du seuil d'alerte (généré par `src/calibrate_threshold.py`) |
| `figures/` | Courbes d'entraînement et matrices de confusion copiées depuis les dossiers d'entraînement |

## Synthèse

| Modèle | Jeu | Précision | Rappel | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| YOLOv8n (25 epochs) | validation | 0,743 | 0,675 | 0,747 | 0,432 |
| YOLOv8n (25 epochs) | **test** | 0,736 | 0,673 | **0,736** | 0,420 |
| YOLO11n (15 epochs) | validation | 0,720 | 0,654 | 0,715 | 0,407 |
| YOLO11n (15 epochs) | **test** | 0,715 | 0,639 | **0,707** | 0,392 |

Référence externe : YOLOv8n fine-tuné sur D-Fire (Hugging Face), mAP50 = 0,754 sur le jeu de test.

**Seuil d'alerte retenu : 0,15** → 95,7 % des images positives et 96,0 % des images de feu détectées, 4,4 % de fausses alarmes (contre 93,7 % de feux détectés et 2,3 % de fausses alarmes au seuil par défaut de 0,25).

L'analyse détaillée est dans la section *Analyse critique* du [README principal](../README.md#9-analyse-critique).
