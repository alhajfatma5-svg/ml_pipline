from mlflow.tracking import MlflowClient

MODEL_NAME = "BreastCancerClassifier"
THRESHOLDS = {
    "accuracy": 0.90,
    "f1_score": 0.90,
}

client = MlflowClient()


versions = client.search_model_versions(f"name='{MODEL_NAME}'")
if not versions:
    print(" Aucune version trouvée. Exécutez d'abord src/register.py")
    exit(1)

latest = max(versions, key=lambda v: int(v.version))
print(f"🔍 Version examinée : V{latest.version}")


run = client.get_run(latest.run_id)
metrics = run.data.metrics

ok = True
for name, threshold in THRESHOLDS.items():
    value = metrics.get(name, 0)
    passed = value >= threshold
    status = "OK" if passed else "ÉCHEC"
    print(f"   {name}: {value:.4f} (seuil {threshold}) → {status}")
    ok = ok and passed

if ok:
    
    print(f"\n Version V{latest.version} VALIDÉE pour promotion")
else:
    print(f"\n Version V{latest.version} REJETÉE")