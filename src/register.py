
import os
import time
import logging

import mlflow
import mlflow.sklearn

import pandas as pd

from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

from starlette.responses import Response
from contextlib import asynccontextmanager


# ============================================================
# 1. CONFIGURATION
# ============================================================

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "BreastCancerClassifier"
)

MODEL_ALIAS = os.getenv(
    "MODEL_ALIAS",
    "champion"
)

# Original Breast Cancer Dataset feature names
FEATURE_NAMES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
]


# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

logger = logging.getLogger("ml-api")


# ============================================================
# 3. PROMETHEUS METRICS
# ============================================================

REQUESTS = Counter(
    "api_requests_total",
    "Total API requests",
    ["method", "endpoint", "status"],
)

LATENCY = Histogram(
    "api_request_duration_seconds",
    "Request processing duration",
)

PREDICTIONS = Counter(
    "model_predictions_total",
    "Total predictions by class",
    ["predicted_class"],
)


# ============================================================
# 4. MODEL VARIABLE
# ============================================================

model = None


# ============================================================
# 5. LOAD MODEL DURING APPLICATION STARTUP
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

        model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

        logger.info("Loading model from MLflow...")
        logger.info("Model URI: %s", model_uri)

        model = mlflow.sklearn.load_model(model_uri)

        logger.info("Model loaded successfully")
        logger.info("Model type: %s", type(model))

    except Exception:
        logger.exception("Failed to load model from MLflow")
        raise

    yield

    logger.info("ML API shutting down")


# ============================================================
# 6. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Breast Cancer ML Inference API",
    description="Machine Learning API using FastAPI, MLflow and Prometheus",
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================
# 7. REQUEST SCHEMA
# ============================================================

class PredictionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    features: list[float] = Field(
        ...,
        min_length=30,
        max_length=30,
        description="30 numeric features from Breast Cancer Dataset",
    )


# ============================================================
# 8. RESPONSE SCHEMA
# ============================================================

class PredictionResponse(BaseModel):

    prediction: int

    label: str

    probability: float

    malignant_probability: float


# ============================================================
# 9. REQUEST MONITORING MIDDLEWARE
# ============================================================

@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    start = time.perf_counter()

    try:
        response = await call_next(request)

        return response

    except Exception:
        logger.exception("Unhandled request exception")
        raise

    finally:
        duration = time.perf_counter() - start

        status_code = getattr(
            locals().get("response"),
            "status_code",
            500
        )

        REQUESTS.labels(
            request.method,
            request.url.path,
            str(status_code),
        ).inc()

        LATENCY.observe(duration)

        logger.info(
            "method=%s path=%s status=%s latency=%.4f",
            request.method,
            request.url.path,
            status_code,
            duration,
        )


# ============================================================
# 10. HOME ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Breast Cancer ML API is running",
        "model": MODEL_NAME,
        "alias": MODEL_ALIAS,
    }


# ============================================================
# 11. LIVENESS ENDPOINT
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "alive"
    }


# ============================================================
# 12. READINESS ENDPOINT
# ============================================================

@app.get("/ready")
def readiness():

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Model is not loaded",
        )

    return {
        "status": "ready",
        "model": MODEL_NAME,
        "alias": MODEL_ALIAS,
    }


# ============================================================
# 13. PROMETHEUS METRICS ENDPOINT
# ============================================================

@app.get("/metrics")
def metrics():

    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


# ============================================================
# 14. PREDICTION ENDPOINT
# ============================================================

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Model is not loaded",
        )

    try:

        # Convert input into a DataFrame
        # This preserves the original feature names and order

        input_data = pd.DataFrame(
            [request.features],
            columns=FEATURE_NAMES,
        )

        # Predict class
        prediction = int(
            model.predict(input_data)[0]
        )

        # Predict probabilities
        probabilities = model.predict_proba(input_data)[0]

        # Dataset labels:
        # 0 = malignant
        # 1 = benign

        malignant_index = list(model.classes_).index(0)

        malignant_probability = float(
            probabilities[malignant_index]
        )

        # Probability of the predicted class
        predicted_index = list(model.classes_).index(
            prediction
        )

        probability = float(
            probabilities[predicted_index]
        )

        # Convert class to human-readable label
        label = (
            "benign"
            if prediction == 1
            else "malignant"
        )

        # Update Prometheus prediction counter
        PREDICTIONS.labels(
            predicted_class=str(prediction)
        ).inc()

        logger.info(
            "Prediction=%s Label=%s MalignantProbability=%.4f",
            prediction,
            label,
            malignant_probability,
        )

        return PredictionResponse(
            prediction=prediction,
            label=label,
            probability=probability,
            malignant_probability=malignant_probability,
        )

    except Exception as error:

        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )
