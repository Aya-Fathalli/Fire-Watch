# Références

## Dataset

- **D-Fire** — Venâncio, P. V. A. B., Lisboa, A. C., & Barbosa, A. V. (2022). *An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices.* Neural Computing and Applications, 34, 15349–15368.
  Dépôt officiel : https://github.com/gaiasd/DFireDataset
- **Copie Kaggle utilisée** (prête à l'emploi, découpée en train/val/test, référencée dans le README officiel) : https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo

## Architectures

- **YOLO (original)** — Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). *You Only Look Once: Unified, Real-Time Object Detection.* CVPR. https://arxiv.org/abs/1506.02640
- **YOLOv8** — Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8.* https://github.com/ultralytics/ultralytics
- **YOLO11** — Jocher, G., & Qiu, J. (2024). *Ultralytics YOLO11.* https://docs.ultralytics.com/models/yolo11/
- **RT-DETR** (envisagé, non entraîné) — Zhao, Y., et al. (2024). *DETRs Beat YOLOs on Real-time Object Detection.* CVPR. https://arxiv.org/abs/2304.08069

## Méthodes, métriques & outils

- **Transfert d'apprentissage / COCO** — Lin, T.-Y., et al. (2014). *Microsoft COCO: Common Objects in Context.* ECCV. https://arxiv.org/abs/1405.0312 (poids pré-entraînés et définition du mAP@50-95)
- **Albumentations** — Buslaev, A., et al. (2020). *Albumentations: Fast and Flexible Image Augmentations.* Information, 11(2), 125. https://albumentations.ai
- **Documentation Ultralytics** (entraînement, validation, métriques) : https://docs.ultralytics.com
- **PyTorch** — Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS. https://pytorch.org

## Travaux connexes et modèles de comparaison

- Modèles entraînés par les auteurs de D-Fire : https://github.com/pedbrgs/Fire-Detection
- YOLOv8n fine-tuné sur D-Fire (Hugging Face), mAP50 = 0,754 sur le jeu de test, utilisé comme **référence externe** : https://huggingface.co/rabahdev/fire-smoke-yolov8n

## Code tiers utilisé

- La bibliothèque **Ultralytics** (licence AGPL-3.0) fournit l'implémentation des modèles, de l'entraînement et de la validation. Les scripts de `src/` (préparation, évaluation au niveau image, calibration du seuil) et l'analyse sont propres au projet.
- Une partie du code et de la documentation a été rédigée avec l'aide d'un assistant IA (Claude, Anthropic), puis vérifiée et exécutée par l'auteure.
