
import mlflow
from mlflow.tracking import MlflowClient

TRACKING_URI = "http://localhost:5000"
MODEL_NAME = "BreastCancerClassifier"

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient()

versions = client.search_model_versions(
    f"name='{MODEL_NAME}'"
)

if not versions:
    print("No model versions found.")
    raise SystemExit(1)

for version in sorted(
    versions,
    key=lambda v: int(v.version),
    reverse=True
):
    print("\n------------------------------")
    print("VERSION:", version.version)
    print("RUN ID:", version.run_id)
    print("SOURCE:", version.source)

    # MLflow 3: source contains the logged model ID
    model_id = version.source.replace("models:/", "")

    print("MODEL ID:", model_id)

    try:
        logged_model = client.get_logged_model(model_id)
        print("MODEL STATUS:", logged_model.status)

        artifacts = client.list_logged_model_artifacts(model_id)

        print("MODEL ARTIFACTS:")

        for artifact in artifacts:
            print(
                artifact.path,
                artifact.is_dir,
                artifact.file_size
            )

        # Test actual model loading
        model_uri = f"models:/{model_id}"
        loaded_model = mlflow.sklearn.load_model(model_uri)

        print("MODEL LOAD: SUCCESS")
        print("MODEL TYPE:", type(loaded_model))

    except Exception as error:
        print("MODEL CHECK FAILED:", repr(error))
