
import sys
from mlflow.tracking import MlflowClient

MODEL_NAME = "BreastCancerClassifier"

THRESHOLDS = {
    "accuracy": 0.90,
    "f1_score": 0.90,
}

client = MlflowClient()

versions = client.search_model_versions(f"name='{MODEL_NAME}'")

if not versions:
    print("No model version found. Run src.register first.")
    sys.exit(1)

latest = max(versions, key=lambda v: int(v.version))

print(f"Model version examined: V{latest.version}")

if not latest.run_id:
    print("Model version has no associated run ID.")
    sys.exit(1)

run = client.get_run(latest.run_id)
metrics = run.data.metrics

passed_all = True

for name, threshold in THRESHOLDS.items():
    value = metrics.get(name)

    if value is None:
        print(f"{name}: metric not found")
        passed_all = False
        continue

    passed = value >= threshold
    status = "PASS" if passed else "FAIL"

    print(
        f"{name}: {value:.4f} "
        f"(threshold: {threshold}) -> {status}"
    )

    if not passed:
        passed_all = False

if passed_all:
    print(f"\nModel V{latest.version} passed validation.")
    sys.exit(0)

print(f"\nModel V{latest.version} rejected.")
sys.exit(1)
