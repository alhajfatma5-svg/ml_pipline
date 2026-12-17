import pandas as pd


def test_training_data():
    df = pd.read_csv("data/processed/train.csv")

    assert not df.empty
    assert "target" in df.columns
    assert df["target"].notna().all()
    assert df.shape[1] > 1
    assert df.isna().sum().sum() == 0
    assert set(df["target"].unique()).issubset({0, 1})