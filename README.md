# OTTO – Multi-Objective Recommender System

![Graphical abstract](images/graphical_abstract.png)

Projet réalisé dans le cadre du Master Big Data et Systèmes Intelligents (BDSI), FSDM – USMBA, Fès.

Compétition Kaggle : [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system)

## 1. Objectif

Prédire, à partir des événements d'une session e-commerce, les 20 produits (`aid`) les plus probables pour chacun des 3 types d'action :

- **clicks** : le prochain produit cliqué
- **carts** : les produits ajoutés au panier
- **orders** : les produits commandés

**Métrique** : Recall@20 pondéré, avec `0.10 × clicks + 0.30 × carts + 0.60 × orders`.
Les orders comptent pour 60 % du score.

## 2. Données

| Élément | Valeur |
|---|---|
| Événements (train) | 216 716 096 |
| Événements (test) | 6 928 123 |
| Sessions (test) | 1 671 803 |
| Produits distincts (train) | 1 855 603 |
| Répartition des types | clicks 89,9 % · carts 7,8 % · orders 2,4 % |
| Longueur médiane d'une session | 6 événements |

Les données JSONL d'origine sont trop lourdes pour la RAM de Kaggle.
J'utilise la version parquet optimisée (`int32`) du dataset
[Otto Full Optimized Memory Footprint](https://www.kaggle.com/datasets/radek1/otto-full-optimized-memory-footprint) de Radek Osmulski.

![Exploration des données](images/01_exploration.png)

## 3. Architecture

```mermaid
flowchart LR
    A[Sessions train / test] --> B[Prétraitement<br/>parquet, int32]
    B --> C[Co-visitation<br/>fenêtre 24 h]
    C --> D[Candidats par session]
    B --> E[Produits de la session<br/>poids par type d'événement]
    D --> F[Scoring par type<br/>clicks / carts / orders]
    E --> F
    F --> G[Top-20 par session et par type]
    G --> H[submission.csv.gz]
    H --> I[Recall@20 pondéré]
```

## 4. Méthode

### V1 : Baseline
Les 20 derniers produits distincts vus dans la session, complétés par les 20 produits les plus populaires du test.

### V2 : Co-visitation
Deux produits sont co-visités s'ils apparaissent dans la même session à moins de 24 h d'écart.

- Données utilisées : test + les 2 000 000 dernières sessions du train (limite de RAM)
- 20 derniers événements par session
- Traitement par morceaux de 50 000 sessions, 30 voisins conservés par produit
- 1 198 487 produits disposent de voisins

Prédiction : pour les 10 derniers produits de la session, on ajoute leurs voisins avec un poids `1 / (rang + 1)` (plus le produit est récent, plus son poids est élevé).

![Construction de la co-visitation](images/02_covisitation.png)

### V3 : Prédiction par type
- **clicks** : même logique que la V2.
- **carts et orders** : chaque produit de la session reçoit un score selon le type de l'événement (click = 1, cart = 6, order = 3), atténué par sa récence. Les voisins de co-visitation sont ajoutés avec un poids plus faible (0,5 pour carts, 0,3 pour orders).

Un produit déjà ajouté au panier a beaucoup plus de chances d'être commandé qu'un produit simplement cliqué.

## 5. Résultats

| Version | Méthode | Score privé | Score public |
|---|---|---|---|
| V1 | Baseline | 0.48048 | 0.47934 |
| V2 | Co-visitation | 0.52755 | 0.52770 |
| V3 | Prédiction par type | **0.55193** | **0.55224** |

Progression : **+0.071** de la V1 à la V3.

![Scores Kaggle](images/03_scores_kaggle.png)

## 6. Limites et perspectives

- La matrice de co-visitation n'utilise que 2M sessions de train (contrainte de mémoire).
- Les poids (`W`, `NB`) sont réglés à la main.
- Pistes d'amélioration : plus de sessions, une co-visitation spécifique aux carts et aux orders, un reranking LightGBM (génération de candidats puis modèle de classement).

## 7. Structure du dépôt

```
.
├── README.md
├── otto_recommender.ipynb      # notebook complet avec les sorties
├── requirements.txt
└── images/
    ├── 01_exploration.png
    ├── 02_covisitation.png
    └── 03_scores_kaggle.png
```

## 8. Exécution

1. Ouvrir le notebook sur Kaggle.
2. Ajouter les entrées : la compétition OTTO et le dataset `otto-full-optimized-memory-footprint` (radek1).
3. Exécuter les cellules dans l'ordre.
4. Soumettre le fichier `submission_v3.csv.gz` généré.

## Auteure

Naima, Master BDSI, FSDM – Université Sidi Mohamed Ben Abdellah, Fès.
