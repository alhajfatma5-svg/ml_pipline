from mlflow.tracking import MlflowClient

MODEL_NAME = "BreastCancerClassifier"


def main():
    client = MlflowClient()

    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        print("No model version found.")
        return

    latest = max(versions, key=lambda v: int(v.version))

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=latest.version,
    )

    if int(latest.version) > 1:
        previous = [
            v for v in versions if int(v.version) == int(latest.version) - 1
        ][0]
        client.set_registered_model_alias(
            name=MODEL_NAME,
            alias="candidate",
            version=previous.version,
        )
        print(f"Alias 'candidate' assigned to V{previous.version}")

    print(f"Alias 'champion' assigned to V{latest.version}")


if __name__ == "__main__":
    main()