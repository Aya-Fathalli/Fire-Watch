# Données

Les données ne sont **pas** versionnées sur GitHub (environ 2,8 Go). Ce fichier explique comment les obtenir et les organiser.

## 1. Dataset : D-Fire

- **Source originale** : https://github.com/gaiasd/DFireDataset (chercheurs de GAIA, *solutions on demand*)
- **Copie utilisée dans ce projet** : version prête à l'emploi sur Kaggle, référencée dans le README officiel de D-Fire
  https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo
- **Licence** : voir le dépôt officiel de D-Fire et la page Kaggle. Le dataset doit être cité via l'article des auteurs (voir `docs/references.md`).

### Caractéristiques

| Caractéristique | Valeur |
|---|---|
| Nombre d'images | 21 527 |
| Classes | `0 = smoke`, `1 = fire` (ordre vérifié visuellement, voir ci-dessous) |
| Annotations | Boîtes englobantes, format YOLO : `classe x_centre y_centre largeur hauteur`, normalisées entre 0 et 1 |
| Images négatives | ~46 % des images ne contiennent ni feu ni fumée (souvent des scènes trompeuses : nuages, brouillard, coucher de soleil). Dans la copie Kaggle, elles **n'ont pas de fichier label** |

### Organisation (copie Kaggle, déjà découpée)

| Split | Images | Rôle |
|---|---|---|
| train | ~14 126 | Apprentissage |
| val | 3 099 | Suivi pendant l'entraînement, choix de `best.pt` |
| test | 4 306 | Évaluation finale uniquement |

```
data/
├── train/{images,labels}
├── val/{images,labels}
└── test/{images,labels}
```

## 2. Téléchargement (Google Colab ou local)

```python
import kagglehub
path = kagglehub.dataset_download("sayedgamal99/smoke-fire-detection-yolo")
DATA = f"{path}/data"
```

Puis créer le fichier de configuration `data/processed/dfire.yaml` :

```yaml
path: <chemin DATA ci-dessus>
train: train/images
val: val/images
test: test/images
names:
  0: smoke
  1: fire
```

Le notebook `notebooks/colab_training.ipynb` fait toutes ces étapes automatiquement.

## 3. Vérifications effectuées

- **Ordre des classes** : le README officiel ne précise pas quel indice correspond à quelle classe. Les boîtes ont été affichées avec leur indice sur plusieurs images, et les statistiques le confirment : dans le jeu de validation, la fumée apparaît dans plus d'images (1 550) mais le feu a plus de boîtes par image (~2,5 contre ~1,1), comme dans le dataset complet.
- **Cohérence images / labels** : comptage par split.

## 4. Alternative : fichiers officiels

Les archives officielles (lien *« Training, validation and test sets »* du dépôt D-Fire) ne contiennent que train et test. Le script `src/data_preprocessing.py` crée alors un split validation stratifié :

```bash
python src/data_preprocessing.py --raw data/raw --out data/processed --val-ratio 0.15
```
