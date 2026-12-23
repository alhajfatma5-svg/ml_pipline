
import os
import json
import yaml
import joblib
import mlflow
import mlflow.sklearn

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "BreastCancerClassifier"
)

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

EXPERIMENT_NAME = "BreastCancer_Pipeline_Server"


def main():
    # Connect to MLflow Tracking Server
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Load project parameters
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    # Load evaluation metrics
    with open("reports/metrics.json", "r") as file:
        metrics = json.load(file)

    # Load trained model
    model = joblib.load("models/model.joblib")

    # Log experiment and register model
    with mlflow.start_run() as run:

        mlflow.log_params({
            "test_size": params["prepare"]["test_size"],
            "random_state": params["train"]["random_state"],
            "C": params["train"]["C"],
            "max_iter": params["train"]["max_iter"],
        })

        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=MODEL_NAME,
        )

        print("Model registered successfully")
        print(f"Model name: {MODEL_NAME}")
        print(f"Run ID: {run.info.run_id}")
        print(f"Metrics: {metrics}")


if __name__ == "__main__":
    main()
