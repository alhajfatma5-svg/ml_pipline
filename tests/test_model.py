import joblib
import pandas as pd
import numpy as np


def test_model_predictions():
    model = joblib.load("models/model.joblib")
    df = pd.read_csv("data/processed/test.csv")
    X = df.drop(columns=["target"])

    predictions = model.predict(X)

    assert len(predictions) == len(X)
    assert set(predictions).issubset({0, 1})
    assert np.isfinite(predictions).all()