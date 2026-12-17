"""Chargement des modèles de détection comparés dans le projet."""

from ultralytics import RTDETR, YOLO

# Modèles pré-entraînés sur COCO, fine-tunés ensuite sur D-Fire
AVAILABLE_MODELS = {
    "yolov8n": "yolov8n.pt",
    "yolov8s": "yolov8s.pt",
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
    "rtdetr-l": "rtdetr-l.pt",
}


def load_model(name_or_path: str):
    """Charge un modèle par nom court (ex. 'yolov8n') ou par chemin de poids (.pt)."""
    weights = AVAILABLE_MODELS.get(name_or_path, name_or_path)
    if "rtdetr" in str(weights).lower():
        return RTDETR(weights)
    return YOLO(weights)
