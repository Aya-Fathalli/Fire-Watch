# Données

Les données ne sont **pas** versionnées sur GitHub (taille trop importante). Ce fichier explique comment les obtenir et les organiser.

## 1. Dataset principal : D-Fire

- **Source** : https://github.com/gaiasd/DFireDataset
- **Contenu** : 21 527 images, 2 classes (`smoke`, `fire`), annotations YOLO (`class x_center y_center width height`, normalisées entre 0 et 1)
- **Split officiel** : 17 221 images d'entraînement, 4 306 images de test
- **Licence** : voir le dépôt officiel — citer l'article des auteurs (voir `docs/references.md`)

### Téléchargement

1. Aller sur la page GitHub de D-Fire et suivre le lien *« Training, validation and test sets »*.
2. Télécharger les archives `train` et `test`.
3. Les extraire dans `data/raw/` :

```
data/raw/
├── train/
│   ├── images/   # *.jpg
│   └── labels/   # *.txt (format YOLO)
└── test/
    ├── images/
    └── labels/
```

> ⚠️ Vérifier l'ordre des classes dans le README officiel de D-Fire (indices `0` et `1`) et l'adapter dans `src/data_preprocessing.py` (`CLASS_NAMES`) si nécessaire.

## 2. Prétraitement

```bash
python src/data_preprocessing.py --raw data/raw --out data/processed --val-ratio 0.15
```

Ce script :
- crée un **split validation** (15 % de l'entraînement, stratifié selon la présence de feu / fumée / rien) ;
- vérifie la cohérence images ↔ labels ;
- génère `data/processed/dfire.yaml`, le fichier de configuration utilisé par Ultralytics.

Structure obtenue :

```
data/processed/
├── dfire.yaml
├── train/{images,labels}
├── val/{images,labels}
└── test/{images,labels}
```

## 3. Jeu complémentaire : images tunisiennes (prévu)

~100 images d'incendies de forêt en Tunisie, collectées depuis des sources libres de droits, annotées avec Roboflow ou CVAT au format YOLO, et placées dans `data/tunisia/{images,labels}`. Utilisées **uniquement pour le test** de généralisation. Les sources de chaque image seront listées dans `data/tunisia/SOURCES.md`.
