# ML Reproducible Pipeline 


## Table of Contents

1. [Architecture](#architecture)
2. [Project Structure](#project-structure)
3. [Installation](#installation)
4. [One-Command Execution](#one-command-execution)
5. [Pipeline Stages](#pipeline-stages)
6. [Model Registry](#model-registry)
7. [Deployment](#deployment)
8. [Monitoring](#monitoring)
9. [Security and Governance](#security-and-governance)
10. [Traceability](#traceability)
11. [Author](#author)

---

## Architecture

```
Git (versioning) → CI/CD (tests) → DVC (pipeline) → MLflow (registry)
→ FastAPI (API) → Docker (deployment) → Prometheus (monitoring)
```

---

## Project Structure

```text
ml_pipline/
├── src/                     # ML pipeline scripts
│   ├── prepare.py
│   ├── train.py
│   ├── evaluate.py
│   ├── register.py
│   ├── validate.py
│   └── promote.py
├── tests/                   # Automated tests (pytest)
├── app/                     # FastAPI inference service
│   └── main.py
├── monitoring/              # Drift detection + Prometheus config
│   ├── generate_drift.py
│   ├── drift_report.py
│   └── prometheus.yml
├── data/                    # DVC-tracked datasets
├── models/                  # Trained model artefacts
├── reports/                 # Evaluation metrics
├── .github/workflows/       # GitHub Actions CI
├── Dockerfile               # API container image
├── compose.yaml             # Multi-service orchestration
├── dvc.yaml                 # DVC pipeline definition
├── params.yaml              # Centralized parameters
├── requirements.txt         # Python dependencies
├── run_pipeline.py          # One-command full pipeline
├── MODEL_CARD.md            # Model documentation
├── DATA_CARD.md             # Dataset documentation
├── .env.example             # Configuration template
└── README.md
```

---

## Installation

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash
# or: .venv\Scripts\Activate.ps1  # PowerShell

pip install -r requirements.txt
```

---

## One-Command Execution

Run the entire pipeline (DVC + tests + MLflow + Docker + smoke tests) with:

```bash
python run_pipeline.py
```

This executes in order:

1. `dvc repro` — data preparation, training, evaluation, registration
2. F1 threshold check (>= 0.90)
3. `pytest -v` — automated tests
4. `python -m src.validate` — MLflow validation
5. `python -m src.promote` — alias champion
6. `docker compose build` — build images
7. `docker compose up -d` — start services
8. Smoke tests — `/health` and `/ready`

---

## Pipeline Stages

| Stage | Tool | Description |
|---|---|---|
| Data preparation | DVC | Split, clean, save to `data/processed/` |
| Training | DVC | LogisticRegression + StandardScaler |
| Evaluation | DVC | Compute accuracy, precision, recall, F1 |
| Registration | MLflow | Register `BreastCancerClassifier` |
| Validation | MLflow | Check accuracy >= 0.90 and F1 >= 0.90 |
| Promotion | MLflow | Assign alias `champion` |

---

## Model Registry

- **Model:** `BreastCancerClassifier`
- **Tracking URI:** `sqlite:///mlflow.db`
- **Alias:** `champion`
- **MLflow UI:** `http://localhost:5000`

View version and alias:

```bash
python -c "from mlflow.tracking import MlflowClient; c = MlflowClient(tracking_uri='sqlite:///mlflow.db'); print(c.get_registered_model('BreastCancerClassifier').aliases)"
```

---

## Deployment

### Local (without Docker)

```bash
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### With Docker Compose

```bash
docker compose up --build -d
```

Services:

| Service | Port | URL |
|---|---|---|
| MLflow | 5000 | `http://localhost:5000` |
| FastAPI | 8000 | `http://localhost:8000/docs` |
| Prometheus | 9090 | `http://localhost:9090` |

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service info |
| GET | `/health` | Liveness probe |
| GET | `/ready` | Readiness probe |
| GET | `/metrics` | Prometheus metrics |
| POST | `/predict` | Prediction endpoint |

Example prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]}'
```

---

## Monitoring

- **Metrics endpoint:** `http://localhost:8000/metrics`
- **Prometheus UI:** `http://localhost:9090`
- **Drift report:** `python monitoring/drift_report.py` → `monitoring/drift_report.html`

Tracked metrics:

- `api_requests_total` (method, endpoint, status)
- `api_request_duration_seconds` (histogram)
- `model_predictions_total` (predicted_class)

---

## Security and Governance

- **Secrets:** externalized via `.env` (excluded from Git), `.env.example` provided.
- **Configuration:** environment variables (`MLFLOW_TRACKING_URI`, `MODEL_NAME`, `MODEL_ALIAS`).
- **Docker:** non-root user, minimal base image, no secrets in layers.
- **Access control:** RBAC principles (Data Scientist, ML Engineer, Admin, Auditor, API User).
- **Documentation:** `MODEL_CARD.md` and `DATA_CARD.md`.

---

## Traceability

| Element | Location |
|---|---|
| Data | `data/processed/*.dvc` (DVC) |
| Code | Git commits |
| Environment | `requirements.txt` |
| Experiment | `mlflow.db` |
| Model | MLflow Registry (alias `champion`) |
| Deployment | `compose.yaml` |
| Monitoring | Prometheus + Evidently |

---

## Author

**Fatma Idoumou**
Master MLDS — Faculté des Sciences et Techniques
Université de Nouakchott
```
