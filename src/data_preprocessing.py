"""Préparation du dataset D-Fire pour l'entraînement avec Ultralytics.

- Crée un split validation stratifié à partir du jeu d'entraînement officiel
- Vérifie la cohérence images <-> labels
- Génère le fichier de configuration dfire.yaml

Usage :
    python src/data_preprocessing.py --raw data/raw --out data/processed --val-ratio 0.15
"""

import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

# À vérifier avec le README officiel de D-Fire
CLASS_NAMES = {0: "smoke", 1: "fire"}
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def image_category(label_path: Path) -> str:
    """Catégorie d'une image : 'fire', 'smoke', 'both' ou 'none'."""
    if not label_path.exists() or label_path.stat().st_size == 0:
        return "none"
    classes = {int(line.split()[0]) for line in label_path.read_text().splitlines() if line.strip()}
    names = {CLASS_NAMES[c] for c in classes}
    if names == {"fire", "smoke"}:
        return "both"
    return names.pop()


def list_pairs(split_dir: Path):
    images = sorted(p for p in (split_dir / "images").iterdir() if p.suffix.lower() in IMG_EXTS)
    return [(img, split_dir / "labels" / f"{img.stem}.txt") for img in images]


def copy_pairs(pairs, dest: Path):
    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "labels").mkdir(parents=True, exist_ok=True)
    for img, lbl in pairs:
        shutil.copy2(img, dest / "images" / img.name)
        target = dest / "labels" / lbl.name
        if lbl.exists():
            shutil.copy2(lbl, target)
        else:
            target.touch()  # image négative : fichier label vide


def stratified_split(pairs, val_ratio: float, seed: int):
    random.seed(seed)
    by_cat = {}
    for pair in pairs:
        by_cat.setdefault(image_category(pair[1]), []).append(pair)
    train, val = [], []
    for items in by_cat.values():
        random.shuffle(items)
        n_val = int(len(items) * val_ratio)
        val += items[:n_val]
        train += items[n_val:]
    return train, val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_pairs = list_pairs(args.raw / "train")
    test_pairs = list_pairs(args.raw / "test")
    print(f"Images trouvées : {len(train_pairs)} train, {len(test_pairs)} test")

    train, val = stratified_split(train_pairs, args.val_ratio, args.seed)
    for name, pairs in [("train", train), ("val", val), ("test", test_pairs)]:
        copy_pairs(pairs, args.out / name)
        stats = Counter(image_category(lbl) for _, lbl in pairs)
        print(f"{name:5s}: {len(pairs):6d} images | {dict(stats)}")

    config = {
        "path": str(args.out.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": CLASS_NAMES,
    }
    with open(args.out / "dfire.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    print(f"Configuration écrite dans {args.out / 'dfire.yaml'}")


if __name__ == "__main__":
    main()
