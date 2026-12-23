# Data Card — Breast Cancer Wisconsin

## 1. Dataset Information

| Field | Value |
|---|---|
| Name | Breast Cancer Wisconsin (Diagnostic) |
| Source | scikit-learn built-in (`sklearn.datasets.load_breast_cancer`) |
| Samples | 569 |
| Features | 30 numeric |
| Classes | 2 (malignant = 0, benign = 1) |
| Missing values | None |
| License | BSD-3-Clause (scikit-learn) |

## 2. Collection Method

- Original dataset: University of Wisconsin Hospitals (1990s).
- Collected from digitized images of fine needle aspirate (FNA) of breast mass.
- Features computed from cell nuclei characteristics.

## 3. Variables

- **Radius, texture, perimeter, area** (mean, error, worst)
- **Smoothness, compactness, concavity, concave points, symmetry, fractal dimension** (mean, error, worst)

## 4. Data Quality

- No missing values.
- No duplicates.
- Balanced classes (~63% benign, ~37% malignant).
- All features numeric (positive).

## 5. Potential Biases

- Small dataset (569 samples).
- Collected from a single institution (Wisconsin).
- Limited demographic information.
- No temporal or geographical diversity.

## 6. Preprocessing

- `StandardScaler` applied inside sklearn `Pipeline`.
- Train/test split: 80/20, stratified, `random_state=42`.

## 7. Versioning

- **DVC tracked:** `data/processed/train.csv`, `data/processed/test.csv`
- **Metadata:** `data/processed/*.dvc`
- **Reproducibility:** `dvc repro` regenerates the same splits.

## 8. Usage Restrictions

- Educational and research purposes only.
- Not for clinical deployment.
- Redistribution must respect the original BSD-3-Clause license.