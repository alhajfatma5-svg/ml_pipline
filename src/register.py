import json
import yaml
import joblib
import mlflow
import mlflow.sklearn

MODEL_NAME = "BreastCancerClassifier"


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("BreastCancer_Pipeline")

    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    with open("reports/metrics.json") as f:
        metrics = json.load(f)

    model = joblib.load("models/model.joblib")

    with mlflow.start_run() as run:
        mlflow.log_param("test_size", params["prepare"]["test_size"])
        mlflow.log_param("random_state", params["train"]["random_state"])
        mlflow.log_param("C", params["train"]["C"])
        mlflow.log_param("max_iter", params["train"]["max_iter"])

        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
        )

        print(f"Registered model: {MODEL_NAME}")
        print(f"Run ID: {run.info.run_id}")
        print(f"Metrics: {metrics}")


if __name__ == "__main__":
    main()