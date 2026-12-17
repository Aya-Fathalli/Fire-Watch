# Résultats

Ce dossier contiendra les métriques (`*_metrics.json`, générés par `src/evaluate.py`), les figures clés et l'analyse critique des résultats.

## Tableau comparatif (à compléter)

| Modèle | mAP@50 | mAP@50-95 | Précision | Rappel | Taux fausses alarmes | FPS |
|---|---|---|---|---|---|---|
| YOLOv8n | – | – | – | – | – | – |
| YOLO11n | – | – | – | – | – | – |
| YOLOv8s | – | – | – | – | – | – |
| RT-DETR-L | – | – | – | – | – | – |

**Référence externe** : un YOLOv8n fine-tuné sur D-Fire, publié sur Hugging Face, annonce un mAP@50 de 0,754 sur le jeu de test.

## Analyses prévues

- Performances par classe (fumée vs feu)
- Performances selon la taille des objets (petites fumées lointaines)
- Catégorisation des faux positifs (nuages, brouillard, coucher de soleil, lumières…)
- Courbe précision-rappel et choix du seuil d'alerte
- Généralisation sur les images tunisiennes
