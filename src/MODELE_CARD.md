# Model Card — BreastCancerClassifier

## 1. Model Information

| Field | Value |
|---|---|
| Name | BreastCancerClassifier |
| Registry | MLflow Model Registry |
| Version | V1 (tracked) |
| Alias | champion |
| Type | Binary Classification |
| Algorithm | Logistic Regression + StandardScaler |

## 2. Intended Use

- **Objective:** Predict whether a breast tumor is malignant or benign.
- **Users:** Medical research, educational purposes only.
- **Out of scope:** Clinical diagnosis without human validation.

## 3. Training Data

- **Dataset:** Breast Cancer Wisconsin (built-in scikit-learn)
- **Samples:** 569 observations
- **Features:** 30 numeric features
- **Classes:** 2 (malignant = 0, benign = 1)
- **Split:** 80% train / 20% test (stratified, random_state=42)

## 4. Evaluation Metrics

| Metric | Value |
|---|---|
| Accuracy | 0.9825 |
| Precision | 0.9861 |
| Recall | 0.9861 |
| F1-score | 0.9861 |

## 5. Limitations

- Trained on a small public dataset (569 samples).
- Not validated on external clinical data.
- No fairness analysis across demographic groups.
- Sensitive to distribution shift in input features.

## 6. Ethical Considerations

- Must be used as a decision-support tool, not as a standalone diagnosis.
- Predictions must be reviewed by qualified medical professionals.
- Biases in the training data may affect predictions.

## 7. Usage Conditions

- **License:** Educational use only.
- **Restrictions:** No deployment in clinical production without regulatory approval.
- **Monitoring:** Required for any production deployment (see `monitoring/`).

## 8. Traceability

- **Code:** Git repository (commit hash)
- **Data version:** DVC (`data/processed/*.dvc`)
- **Pipeline:** DVC (`dvc.yaml`, `dvc.lock`)
- **Environment:** `requirements.txt`
- **Deployment:** Docker (`Dockerfile`, `compose.yaml`)
- **Monitoring:** Prometheus (`/metrics`), Evidently (`monitoring/drift_report.py`)