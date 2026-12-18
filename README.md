
```markdown
# ML Reproducible Pipeline — Breast Cancer Classification

Projet ML reproductible avec **DVC**, **pytest** et **GitHub Actions**, réalisé dans le cadre du Master MLDS .

---

## Objectif

Construire un pipeline Machine Learning :

- **reproductible** : mêmes données + mêmes paramètres = mêmes résultats ;
- **testé automatiquement** : données, modèle, prédictions et performance ;
- **automatisé** : les tests sont exécutés à chaque `push` et `pull request` via GitHub Actions.

---

## Dataset

- **Breast Cancer Wisconsin** (intégré à Scikit-learn)
- 569 observations
- 30 variables numériques
- 2 classes : bénigne / maligne
- Problème : classification binaire

---

## Structure du projet

```text
ml-reproducible-pipeline/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── train.csv
│       └── test.csv
│
├── models/
│   └── model.joblib
│
├── reports/
│   └── metrics.json
│
├── src/
│   ├── prepare.py       # préparation des données
│   ├── train.py         # entraînement du modèle
│   └── evaluate.py      # évaluation et métriques
│
├── tests/
│   ├── test_data.py         # tests de qualité des données
│   ├── test_model.py        # tests des prédictions
│   └── test_performance.py  # tests du seuil de performance
│
├── .github/
│   └── workflows/
│       └── ml_ci.yml        # workflow GitHub Actions
│
├── params.yaml          # paramètres centralisés
├── dvc.yaml             # définition du pipeline DVC
├── dvc.lock             # état résolu du pipeline
├── requirements.txt     # dépendances Python
├── README.md
└── .gitignore
```

---

## Installation

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash
# ou : .venv\Scripts\Activate.ps1  # PowerShell

pip install -r requirements.txt
```

---

## Exécution du pipeline

```bash
dvc repro
```

Cela exécute les 3 étapes :

1. `prepare.py` → génère `data/processed/train.csv` et `test.csv`
2. `train.py` → entraîne le modèle et sauvegarde `models/model.joblib`
3. `evaluate.py` → calcule les métriques dans `reports/metrics.json`

---

## Vérification du pipeline

```bash
dvc dag
dvc metrics show
```

---

## Tests

```bash
pytest -v
```

Les tests vérifient :

| Fichier | Contrôles |
|---|---|
| `test_data.py` | données non vides, colonnes attendues, valeurs manquantes, classes |
| `test_model.py` | forme des prédictions, classes autorisées, valeurs finies |
| `test_performance.py` | accuracy ≥ 0.90 |

---

## Intégration continue (CI)

Le workflow GitHub Actions est défini dans :

```text
.github/workflows/ml_ci.yml
```

Il est déclenché à chaque :

- `push` sur `main`
- `pull request` vers `main`

Étapes exécutées automatiquement :

1. Checkout du dépôt
2. Installation de Python 3.11
3. Installation des dépendances
4. `dvc repro`
5. `pytest -v`

---

## Résultats

| Métrique | Valeur |
|---|---|
| Accuracy | 0.9825 |
| Precision | 0.9861 |
| Recall | 0.9861 |
| F1-score | 0.9861 |

---

## Reproductibilité

- `random_state = 42` dans la préparation et l'entraînement
- Versions des bibliothèques fixées dans `requirements.txt`
- Pipeline défini dans `dvc.yaml`
- État du pipeline enregistré dans `dvc.lock`
- Données et modèles suivis par DVC

---


