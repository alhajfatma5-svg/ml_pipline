import json


def test_model_accuracy():
    with open("reports/metrics.json") as f:
        metrics = json.load(f)

    assert metrics["accuracy"] >= 0.90