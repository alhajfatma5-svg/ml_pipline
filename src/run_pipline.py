# run_pipeline.py
import subprocess
import sys
import json
import time
import urllib.request


def run_command(cmd, description):
    print(f"\n[STEP] {description}")
    print(f"  Command: {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"[FAILED] {description}")
        sys.exit(1)
    print(f"[OK] {description}")


def check_model_threshold():
    print("\n[STEP] Check F1 threshold >= 0.90")
    with open("reports/metrics.json") as f:
        metrics = json.load(f)
    f1 = metrics.get("f1_score", 0)
    if f1 < 0.90:
        print(f"[FAILED] F1 = {f1:.4f} < 0.90")
        sys.exit(1)
    print(f"[OK] F1 = {f1:.4f} >= 0.90")


def smoke_test():
    print("\n[STEP] API smoke test")
    time.sleep(15)
    for url in [
        "http://localhost:8000/health",
        "http://localhost:8000/ready",
    ]:
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                print(f"[OK] {url} -> {r.status}")
        except Exception as e:
            print(f"[FAILED] {url} -> {e}")
            sys.exit(1)


def run_pipeline():
    run_command("dvc repro", "DVC pipeline")
    check_model_threshold()
    run_command("pytest -v", "Automatic tests")
    run_command("python -m src.validate", "MLflow validation")
    run_command("python -m src.promote", "Promotion alias champion")
    run_command("docker compose build", "Docker build")
    run_command("docker compose up -d", "Start services")
    smoke_test()
    print("\n=== FULL PIPELINE COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    run_pipeline()