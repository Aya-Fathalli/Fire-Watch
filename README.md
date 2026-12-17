# 🔥 FireWatch — Détection précoce de fumée et de feux de forêt par deep learning

> Projet individuel du module **Computer Vision** — Domaine : *Object Detection* / Environnement & Écologie

---

## 1. Contexte

Chaque été, les forêts du nord-ouest tunisien (Jendouba, Béja, Le Kef, Bizerte…) sont touchées par des incendies qui détruisent des milliers d'hectares, menacent les habitations et la biodiversité. Dans la lutte contre les feux de forêt, **la rapidité de détection est décisive** : un départ de feu repéré dans les premières minutes peut être maîtrisé, alors qu'un feu détecté tardivement devient rapidement incontrôlable.

La surveillance repose encore largement sur l'observation humaine (tours de guet, signalements). Des caméras de surveillance couplées à un modèle de vision par ordinateur permettraient une détection **automatique, continue et rapide**.

## 2. Problématique

> **Comment détecter le plus tôt possible un départ de feu de forêt — en particulier une petite fumée lointaine — tout en limitant les fausses alarmes causées par des éléments visuellement similaires (nuages, brouillard, poussière, reflets du soleil, coucher de soleil) ?**

Les détecteurs existants obtiennent de bonnes performances globales, mais présentent deux faiblesses majeures :
- **Faux négatifs** sur les petites fumées éloignées (stade précoce, le plus important) ;
- **Faux positifs** sur des scènes qui ressemblent à de la fumée ou à du feu, ce qui rend un système d'alerte inutilisable en pratique.

## 3. Objectifs

1. Entraîner et comparer plusieurs architectures de détection d'objets pour les classes **fumée** et **feu**.
2. **Analyser finement les erreurs** : petits objets, faux positifs sur images négatives, conditions difficiles.
3. **Améliorer** le modèle de référence via des augmentations ciblées, l'ajustement des seuils et le choix de l'architecture.
4. Tester la **généralisation** du modèle sur des images d'incendies en Tunisie (jeu de test complémentaire).
5. Fournir une **démo interactive** (Streamlit) : chargement d'une image ou d'une vidéo → visualisation des détections.

## 4. Solution envisagée

```
Image / vidéo de caméra  →  Prétraitement  →  Détecteur (YOLO / RT-DETR)  →  Boîtes "smoke" / "fire"  →  Alerte
```

Le système prend en entrée une image (ou une frame vidéo), localise la fumée et les flammes par des boîtes englobantes avec un score de confiance, puis déclenche une alerte au-delà d'un seuil calibré pour privilégier le **rappel** (ne pas rater un feu) tout en contrôlant les fausses alarmes.

## 5. Approches et architectures envisagées

| Modèle | Type | Rôle dans le projet |
|---|---|---|
| **YOLOv8** (n / s) | CNN, détecteur une étape | Modèle de référence (baseline) |
| **YOLO11** (n / s) | CNN, détecteur une étape | Version plus récente — gain attendu en précision/vitesse |
| **RT-DETR** | Détecteur à base de *transformer* | Comparaison CNN vs transformer, notamment sur les petites fumées |

**Expérimentations prévues :**
- Fine-tuning des modèles pré-entraînés sur COCO (transfert d'apprentissage).
- **Augmentations ciblées** (Albumentations) : variation de luminosité/contraste, brouillard synthétique, flou, bruit — pour la robustesse.
- Étude de la **résolution d'entrée** (640 vs 960) sur la détection des petites fumées.
- **Calibration du seuil de confiance** pour l'alerte (courbe précision-rappel, taux de fausses alarmes sur images négatives).
- **Analyse des erreurs** : catégorisation manuelle des faux positifs / faux négatifs.

**Métriques d'évaluation :**
- `mAP@50`, `mAP@50-95` (métriques standards de détection)
- Précision, **Rappel** (prioritaire), F1-score par classe
- **Taux de fausses alarmes** au niveau image (sur les images sans feu ni fumée)
- Vitesse d'inférence (FPS) — pertinente pour un déploiement temps réel

## 6. Dataset

**D-Fire** — *An image dataset for fire and smoke detection*
🔗 https://github.com/gaiasd/DFireDataset

| Caractéristique | Valeur |
|---|---|
| Nombre d'images | 21 527 |
| Classes | `smoke`, `fire` |
| Annotations | Boîtes englobantes au format **YOLO** (coordonnées normalisées) |
| Boîtes | 11 865 fumée · 14 692 feu |
| Répartition | 1 164 feu seul · 5 867 fumée seule · 4 658 feu + fumée · **9 838 négatives** |
| Split officiel | 17 221 entraînement · 4 306 test |

Les **9 838 images négatives** (ni feu ni fumée, mais souvent des scènes trompeuses) sont précieuses pour mesurer et réduire les fausses alarmes.

**Jeu complémentaire (prévu)** : ~100 images d'incendies en Tunisie, collectées à partir de sources libres et annotées avec Roboflow/CVAT, pour tester la généralisation.

⚠️ Le dataset n'est **pas** versionné sur GitHub. Voir [`data/README.md`](data/README.md) pour le téléchargement et l'organisation.

## 7. Étapes de réalisation

1. **Exploration des données** — statistiques, distribution des tailles de boîtes, visualisation d'exemples (`notebooks/exploratory_analysis.ipynb`).
2. **Prétraitement** — création du split validation, fichier de configuration YOLO (`src/data_preprocessing.py`).
3. **Baseline** — entraînement de YOLOv8n et évaluation sur le test.
4. **Comparaison d'architectures** — YOLO11, RT-DETR, tailles de modèles, résolutions.
5. **Améliorations** — augmentations ciblées, calibration du seuil.
6. **Évaluation & analyse critique** — métriques, matrices de confusion, analyse des erreurs, test sur images tunisiennes.
7. **Démo** — application Streamlit.
8. **Rapport final** — synthèse des résultats et limites.

## 8. Auteur

Projet réalisé en **travail individuel** par :

| Nom | Prénom |
|---|---|
| FATHALLI | Aya |

## 9. Technologies et bibliothèques

- **Langage** : Python 3.10+
- **Deep learning** : PyTorch, Ultralytics (YOLOv8, YOLO11, RT-DETR)
- **Traitement d'image & augmentations** : OpenCV, Albumentations
- **Analyse & visualisation** : NumPy, Pandas, Matplotlib, Seaborn
- **Annotation** : Roboflow / CVAT
- **Suivi des expériences** : TensorBoard
- **Entraînement** : Google Colab / Kaggle (GPU)
- **Démo** : Streamlit
- **Versionnement** : Git & GitHub

## 10. Installation et exécution (prévisionnelles)

```bash
# 1. Cloner le dépôt
git clone https://github.com/Aya-Fathalli/Fire-Watch.git
cd Fire-Watch

# 2. Créer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Télécharger D-Fire et le placer dans data/raw/ (voir data/README.md), puis préparer les données
python src/data_preprocessing.py --raw data/raw --out data/processed

# 5. Entraîner un modèle
python src/train.py --model yolov8n.pt --epochs 50 --imgsz 640

# 6. Évaluer sur le jeu de test
python src/evaluate.py --weights models/yolov8n_dfire/weights/best.pt

# 7. Lancer la démo
streamlit run app/streamlit_app.py
```

## 11. Structure du dépôt

```
Fire-Watch/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md            # Téléchargement et organisation de D-Fire
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── app/
│   └── streamlit_app.py     # Démo interactive
├── models/
│   └── README.md            # Poids entraînés (non versionnés)
├── results/
│   └── README.md            # Métriques, courbes, analyses
└── docs/
    └── references.md        # Articles et ressources
```

## 12. État d'avancement

- [x] Définition du sujet et de la problématique
- [x] Choix du dataset
- [x] Structure du dépôt
- [ ] Exploration des données
- [ ] Baseline YOLOv8
- [ ] Comparaison des architectures
- [ ] Améliorations et analyse des erreurs
- [ ] Démo Streamlit
- [ ] Rapport final

## 13. Références

Voir [`docs/references.md`](docs/references.md).
