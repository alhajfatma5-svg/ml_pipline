# ML Reproducible Pipeline — Breast Cancer Wisconsin

Pipeline ML reproductible avec DVC (Master MLDS – Séance 05).

## Structure
- `src/prepare.py`   : préparation des données
- `src/train.py`     : entraînement (Logistic Regression + StandardScaler)
- `src/evaluate.py`  : évaluation et génération des métriques
- `params.yaml`      : paramètres centralisés
- `dvc.yaml`         : définition du pipeline DVC

## Installation
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt