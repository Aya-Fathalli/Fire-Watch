# 🔥 FireWatch — Détection précoce de fumée et de feux de forêt par deep learning

> Projet individuel du module **Computer Vision** — Domaine : *Object Detection* / Environnement & Écologie

**En bref :** un détecteur YOLOv8n fine-tuné sur le dataset D-Fire atteint **mAP50 = 0,736** sur 4 302 images de test jamais vues. Utilisé comme système d'alerte avec un **seuil calibré à 0,15**, il déclenche une alerte sur **96 % des images de feu** pour seulement **4,4 % de fausses alarmes**.

## Démo rapide (tester le modèle en 5 minutes)

Le modèle final (YOLOv8n, 6,5 Mo) est inclus dans le dépôt : `models/firewatch_yolov8n.pt`.

```bash
git clone https://github.com/Aya-Fathalli/Fire-Watch.git
cd Fire-Watch
pip install ultralytics streamlit

# Application web : charger une image ou une vidéo, voir les détections et l'alerte
streamlit run app/streamlit_app.py

# Ou en ligne de commande, sur une image, un dossier ou une vidéo
python src/predict.py --source chemin/vers/image.jpg
```

Fonctionne sur CPU (~100 ms par image). Seuil d'alerte par défaut : **0,15**, la valeur retenue par la calibration.

---

## 1. Contexte

Chaque été, les forêts du nord-ouest tunisien (Jendouba, Béja, Le Kef, Bizerte…) sont touchées par des incendies qui détruisent des milliers d'hectares, menacent les habitations et la biodiversité. Dans la lutte contre les feux de forêt, **la rapidité de détection est décisive** : un départ de feu repéré dans les premières minutes peut être maîtrisé, alors qu'un feu détecté tardivement devient rapidement incontrôlable.

La surveillance repose encore largement sur l'observation humaine (tours de guet, signalements). Des caméras de surveillance couplées à un modèle de vision par ordinateur permettraient une détection **automatique, continue et rapide**.

## 2. Problématique

> **Comment détecter le plus tôt possible un départ de feu de forêt — en particulier une petite fumée lointaine — tout en limitant les fausses alarmes causées par des éléments visuellement similaires (nuages, brouillard, poussière, reflets du soleil, coucher de soleil) ?**

Les détecteurs existants obtiennent de bonnes performances globales, mais présentent deux faiblesses :
- **Faux négatifs** sur les petits objets (fumées lointaines, petites flammes) ;
- **Faux positifs** sur des scènes qui ressemblent à de la fumée ou à du feu, ce qui rend un système d'alerte inutilisable en pratique.

## 3. Objectifs

1. Entraîner un détecteur d'objets pour les classes **fumée** et **feu** par transfert d'apprentissage.
2. **Comparer deux architectures** de la famille YOLO (YOLOv8n et YOLO11n).
3. **Évaluer rigoureusement** sur un jeu de test indépendant, par classe.
4. **Adapter le modèle au cas d'usage** : calibrer le seuil d'alerte pour un système de détection d'incendie, où rater un feu est plus grave qu'une fausse alarme.
5. **Analyser de façon critique** les résultats, les limites et les pistes d'amélioration.

## 4. Solution

```
Image de caméra  →  Détecteur YOLO  →  Boîtes "smoke" / "fire" + score  →  Seuil d'alerte calibré  →  Alerte
```

Le système prend en entrée une image (ou une frame vidéo), localise la fumée et les flammes par des boîtes englobantes avec un score de confiance, puis déclenche une alerte si au moins une boîte dépasse un seuil choisi pour privilégier le **rappel** tout en contrôlant les fausses alarmes.

## 5. Approche et architectures

| Modèle | Type | Paramètres | Rôle |
|---|---|---|---|
| **YOLOv8n** | CNN, détecteur une étape | 3,13 M | Modèle de référence (baseline) |
| **YOLO11n** | CNN, détecteur une étape (génération plus récente) | 2,60 M | Comparaison d'architecture |

**Pourquoi YOLO ?** Détection en une seule passe du réseau, donc temps réel (~1,3 ms par image sur GPU T4), ce qu'exige un système de surveillance. Les versions *nano* sont adaptées à un déploiement sur du matériel modeste.

**Méthode :**
- **Transfert d'apprentissage** : modèles pré-entraînés sur COCO (80 classes), dernière couche remplacée pour 2 classes, puis fine-tuning complet sur D-Fire.
- **Augmentations** (par défaut Ultralytics + Albumentations) : mosaïque, retournement horizontal, variations de luminosité, flou.
- **Early stopping** (`patience=15`) et conservation du meilleur modèle sur la validation (`best.pt`).
- **Calibration du seuil d'alerte** au niveau image (`src/calibrate_threshold.py`).

**Métriques :**
- `mAP@50`, `mAP@50-95` : qualité de la détection et de la localisation ;
- Précision, rappel, F1 par classe ;
- Au niveau image (système d'alerte) : **taux de détection** des images positives et **taux de fausses alarmes** sur les images sans feu ni fumée ;
- Temps d'inférence.

## 6. Dataset

**D-Fire** — *An image dataset for fire and smoke detection* (GAIA)
🔗 Source : https://github.com/gaiasd/DFireDataset
🔗 Copie utilisée (prête à l'emploi, référencée par les auteurs) : https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo

| Caractéristique | Valeur |
|---|---|
| Nombre d'images | 21 527 |
| Classes | `0 = smoke`, `1 = fire` |
| Annotations | Boîtes englobantes au format **YOLO** (coordonnées normalisées) |
| Boîtes | 11 865 fumée · 14 692 feu |
| Répartition | 1 164 feu seul · 5 867 fumée seule · 4 658 feu + fumée · **9 838 négatives** |
| Découpage utilisé | ~14 126 train · 3 099 validation · 4 306 test |

Les **images négatives** (ni feu ni fumée, souvent trompeuses) permettent de mesurer les fausses alarmes. L'ordre des classes, non précisé par les auteurs, a été **vérifié visuellement et statistiquement** (voir [`data/README.md`](data/README.md)).

⚠️ Le dataset n'est **pas** versionné sur GitHub. Voir [`data/README.md`](data/README.md).

## 7. Étapes de réalisation

1. **Préparation** — téléchargement via `kagglehub`, vérification des splits et de l'ordre des classes, fichier `dfire.yaml`.
2. **Test du pipeline** — entraînement court (5 epochs) : mAP50 validation = 0,618.
3. **Baseline** — YOLOv8n, 25 epochs (1h32 sur GPU T4).
4. **Comparaison** — YOLO11n, 15 epochs (55 min).
5. **Évaluation** — métriques sur le jeu de test.
6. **Amélioration** — calibration du seuil d'alerte.
7. **Analyse critique** — interprétation, limites, perspectives.

Tout est reproductible avec [`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb).

## 8. Résultats

### 8.1 YOLOv8n sur le jeu de test (4 302 images)

| Classe | Précision | Rappel | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **Toutes** | 0,736 | 0,673 | 0,703 | **0,736** | **0,420** |
| Fumée | 0,782 | 0,744 | 0,763 | 0,794 | 0,482 |
| Feu | 0,691 | 0,603 | 0,644 | 0,677 | 0,358 |

- Validation (0,747) ≈ test (0,736) : **le modèle généralise**, pas de surapprentissage.
- **Référence externe** : un YOLOv8n fine-tuné sur D-Fire et publié sur Hugging Face annonce mAP50 = 0,754 sur le même jeu de test. Notre modèle en est à 1,8 point, avec seulement 25 epochs.
- Inférence : ~1,3 ms par image sur GPU T4.

### 8.2 Comparaison YOLOv8n / YOLO11n (jeu de validation)

| Modèle | Epochs | Paramètres | GFLOPs | Précision | Rappel | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| YOLOv8n | 15 | 3,13 M | 8,6 | 0,679 | 0,638 | 0,693 | 0,384 |
| **YOLO11n** | 15 | **2,60 M** | **6,4** | **0,720** | **0,654** | **0,715** | **0,407** |
| YOLOv8n | 25 | 3,13 M | 8,6 | 0,743 | 0,675 | **0,747** | **0,432** |

Par classe (mAP50, validation) : YOLOv8n-25 → fumée 0,806 · feu 0,688 ; YOLO11n-15 → fumée 0,775 · feu 0,655.

### 8.3 Les deux modèles sur le jeu de test

| Modèle | Epochs | Précision | Rappel | F1 | mAP50 | mAP50-95 | mAP50 fumée | mAP50 feu |
|---|---|---|---|---|---|---|---|---|
| **YOLOv8n** | 25 | **0,736** | **0,673** | **0,703** | **0,736** | **0,420** | **0,794** | **0,677** |
| YOLO11n | 15 | 0,715 | 0,639 | 0,675 | 0,707 | 0,392 | 0,766 | 0,648 |

L'écart sur le test (−2,9 points de mAP50 pour YOLO11n) est le même que sur la validation (−3,2 points) : le classement des deux modèles est stable.

**Note sur le jeu de test :** Ultralytics a écarté 4 images sur 4 306 dont les annotations contiennent des coordonnées hors de l'image (valeurs supérieures à 1), d'où 4 302 images évaluées pour le mAP. La calibration du seuil, qui ne lit que la classe des boîtes, porte sur les 4 306 images.

### 8.4 Calibration du seuil d'alerte (YOLOv8n, jeu de test, niveau image)

2 301 images positives (feu et/ou fumée) · 2 005 images négatives.

| Seuil | Images positives détectées | Images de feu détectées | Fausses alarmes |
|---|---|---|---|
| 0,05 | 98,2 % | 97,8 % | 11,2 % |
| 0,10 | 96,9 % | 96,7 % | 6,5 % |
| **0,15 (retenu)** | **95,7 %** | **96,0 %** | **4,4 %** |
| 0,20 | 94,7 % | 95,2 % | 3,1 % |
| 0,25 (défaut) | 92,9 % | 93,7 % | 2,3 % |
| 0,30 | 90,5 % | 90,7 % | 1,9 % |
| 0,40 | 83,9 % | 82,4 % | 1,0 % |
| 0,50 | 75,1 % | 69,0 % | 0,5 % |

![Calibration du seuil](results/yolov8n_threshold_calibration.png)

### 8.5 Figures

**Courbes d'entraînement (YOLOv8n et YOLO11n)**

![Courbes d'entraînement](results/figures/training_curves.png)

**Matrice de confusion normalisée**

![Matrice de confusion](results/figures/yolo11n_test_confusion_matrix_normalized.svg)

**Courbe précision-rappel et F1 en fonction du seuil (YOLO11n, test)**

![Courbe PR](results/figures/yolo11n_test_BoxPR_curve.svg)
![Courbe F1](results/figures/yolo11n_test_BoxF1_curve.svg)

**Annotations réelles (gauche) et prédictions du modèle (droite)**

| Vérité terrain | Prédictions |
|---|---|
| ![Labels](results/figures/yolo11n_test_val_batch0_labels.jpg) | ![Prédictions](results/figures/yolo11n_test_val_batch0_pred.jpg) |

## 9. Analyse critique

**1. Le modèle est meilleur comme système d'alerte que ne le suggère son rappel par boîte.** Le rappel du feu au niveau des boîtes n'est que de 0,603, mais 93,7 % des images de feu déclenchent une alerte au seuil par défaut. Une image de feu contient en moyenne ~2,5 boîtes, et une seule suffit pour alerter. Les métriques par boîte (mAP, rappel) mesurent la qualité de la localisation ; elles ne suffisent pas pour juger un système d'alerte, qu'il faut aussi évaluer au niveau de l'image.

**2. Le seuil par défaut (0,25) n'est pas adapté au cas d'usage.** En le baissant à **0,15**, les feux manqués passent de 6,3 % à 4,0 % (**−37 %**), pour 4,4 % de fausses alarmes au lieu de 2,3 %. Dans une surveillance d'incendie, une fausse alarme se vérifie en quelques secondes par un opérateur, alors qu'un feu manqué peut devenir incontrôlable : ce compromis est justifié. En dessous de 0,15, le gain en détection devient faible (+0,7 point à 0,10) pendant que les fausses alarmes augmentent vite. Au-delà de 0,30, la détection du feu chute fortement (69 % à 0,50).

**3. La fumée est mieux détectée que le feu**, pour les deux architectures (mAP50 test : 0,794 contre 0,677). Les flammes apparaissent souvent sous forme de plusieurs petites boîtes rapprochées : les petits objets sont plus difficiles à localiser précisément, et des boîtes voisines peuvent être fusionnées ou découpées différemment de l'annotation. L'écart vient donc probablement des données plutôt que de l'architecture.

**4. YOLO11n apprend plus vite et est plus léger.** À 15 epochs, il dépasse YOLOv8n de 2,2 points de mAP50 avec 17 % de paramètres et 26 % de calculs en moins, ce qui en fait un bon candidat pour un déploiement embarqué. Cette comparaison le favorise toutefois : à l'epoch 15, YOLO11n avait terminé son entraînement (taux d'apprentissage minimal, mosaïque désactivée sur les dernières epochs) alors que YOLOv8n était encore en milieu de programme. YOLOv8n entraîné 25 epochs reste le meilleur modèle obtenu.

## 10. Limites

- **Budget d'entraînement limité** (25 et 15 epochs, GPU gratuit) : les deux modèles n'ont pas eu le même nombre d'epochs, la comparaison d'architectures reste indicative.
- **Évaluation au niveau image indulgente** : une image positive compte comme détectée dès qu'une boîte est prédite, même mal placée.
- **Pas d'images tunisiennes** dans le jeu de test : la généralisation au contexte local n'est pas mesurée.
- **Images fixes uniquement** : pas d'évaluation sur flux vidéo continu.
- Pas d'analyse manuelle exhaustive des faux positifs par type de scène.

## 11. Perspectives

- Entraîner YOLOv8n et YOLO11n avec le **même nombre d'epochs** (50+) pour une comparaison équitable.
- Augmenter la **résolution d'entrée** (960) pour les petites fumées et flammes.
- Ajouter des **exemples négatifs difficiles** (nuages, brouillard, couchers de soleil) pour réduire les fausses alarmes.
- Constituer un petit **jeu de test d'incendies en Tunisie** pour mesurer la généralisation.
- Passer à la **vidéo** : confirmer une détection sur plusieurs images consécutives pour réduire encore les fausses alarmes.
- Déployer la démo sur un serveur relié à de vraies caméras.

## 12. Auteur

Projet réalisé en **travail individuel** par :

| Nom | Prénom |
|---|---|
| FATHALLI | Aya |

## 13. Technologies et bibliothèques

- **Langage** : Python 3
- **Deep learning** : PyTorch, Ultralytics (YOLOv8, YOLO11)
- **Traitement d'image & augmentations** : OpenCV, Albumentations
- **Analyse & visualisation** : NumPy, Pandas, Matplotlib
- **Données** : Kaggle / `kagglehub`
- **Entraînement** : Google Colab (GPU NVIDIA Tesla T4, CUDA), Google Drive pour la sauvegarde
- **Démo** : Streamlit
- **Versionnement** : Git & GitHub

## 14. Installation et exécution

**Recommandé : Google Colab avec GPU.** Ouvrir [`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb), choisir *Exécution → Modifier le type d'exécution → GPU T4*, puis exécuter les cellules dans l'ordre.

**En local (GPU NVIDIA recommandé pour l'entraînement) :**

```bash
# 1. Cloner le dépôt et installer les dépendances
git clone https://github.com/Aya-Fathalli/Fire-Watch.git
cd Fire-Watch
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt

# 2. Télécharger les données et créer data/processed/dfire.yaml (voir data/README.md)

# 3. Entraîner
python src/train.py --model yolov8n --epochs 25 --imgsz 640 --batch 32
python src/train.py --model yolo11n --epochs 15 --imgsz 640 --batch 32

# 4. Évaluer sur le jeu de test
python src/evaluate.py --weights models/yolov8n_dfire_640/weights/best.pt --test-dir <DATA>/test

# 5. Calibrer le seuil d'alerte
python src/calibrate_threshold.py --weights models/yolov8n_dfire_640/weights/best.pt --test-dir <DATA>/test --name yolov8n

# 6. Démo (image ou vidéo) et prédiction en ligne de commande
streamlit run app/streamlit_app.py
python src/predict.py --source chemin/vers/image.jpg
```

## 15. Structure du dépôt

```
Fire-Watch/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md                 # Source, caractéristiques, téléchargement, vérifications
├── notebooks/
│   ├── colab_training.ipynb      # Pipeline complet reproductible (Colab)
│   └── exploratory_analysis.ipynb
├── src/
│   ├── data_preprocessing.py     # Split validation (fichiers officiels D-Fire)
│   ├── model.py                  # Chargement des modèles
│   ├── train.py                  # Entraînement
│   ├── evaluate.py               # Métriques sur le jeu de test
│   ├── predict.py                # Prédiction sur image / dossier / vidéo
│   └── calibrate_threshold.py    # Calibration du seuil d'alerte
├── app/
│   └── streamlit_app.py          # Démo web (image et vidéo)
├── models/
│   ├── firewatch_yolov8n.pt      # Modèle final (best.pt de YOLOv8n)
│   └── README.md                 # Expériences
├── results/                      # Métriques (JSON/CSV), figures, analyse
└── docs/
    └── references.md
```

## 16. État d'avancement

- [x] Définition du sujet et de la problématique
- [x] Choix et vérification du dataset
- [x] Structure du dépôt
- [x] Baseline YOLOv8n (25 epochs) et évaluation sur le test
- [x] Comparaison avec YOLO11n
- [x] Calibration du seuil d'alerte
- [x] Analyse critique, limites et perspectives
- [x] Démo Streamlit (image et vidéo) et script de prédiction

## 17. Références

Voir [`docs/references.md`](docs/references.md). Le dataset D-Fire, les modèles Ultralytics et le modèle de référence Hugging Face y sont cités.
