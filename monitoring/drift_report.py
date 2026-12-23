import os
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

REFERENCE_PATH = os.getenv("REFERENCE_DATA", "monitoring/reference_data.csv")
CURRENT_PATH = os.getenv("CURRENT_DATA", "monitoring/current_data.csv")
REPORT_PATH = os.getenv("DRIFT_REPORT", "monitoring/drift_report.html")


def main():
    reference = pd.read_csv(REFERENCE_PATH)
    current = pd.read_csv(CURRENT_PATH)

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    report.save_html(REPORT_PATH)

    result = report.as_dict()
    drift = result["metrics"][0]["result"]
    print(f"Dataset drift detected: {drift.get('dataset_drift')}")
    print(f"Share of drifted columns: {drift.get('share_of_drifted_columns')}")
    print(f"Report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()