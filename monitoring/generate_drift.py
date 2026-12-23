import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

REFERENCE_PATH = os.getenv("REFERENCE_DATA", "monitoring/reference_data.csv")
CURRENT_PATH = os.getenv("CURRENT_DATA", "monitoring/current_data.csv")


def main():
    data = load_breast_cancer(as_frame=True)
    df = data.frame.drop(columns=["target"])
    df.to_csv(REFERENCE_PATH, index=False)

    rng = np.random.default_rng(42)
    drifted = df.copy()
    for col in drifted.columns:
        drifted[col] = drifted[col] + rng.normal(
            0, drifted[col].std() * 0.5, len(drifted)
        )
    drifted.to_csv(CURRENT_PATH, index=False)

    print(f"Reference data saved to {REFERENCE_PATH}")
    print(f"Current data saved to {CURRENT_PATH}")


if __name__ == "__main__":
    main()
    