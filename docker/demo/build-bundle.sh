#!/bin/sh
# Builds the public demo's data and models inside docker/Dockerfile.demo (run once, at
# image build time). Everything goes to /app/demo:
#   raw/         the made-up shop as H&M-style CSVs (configs/demo.yaml), deleted at the end
#   processed/   Parquet files + feature snapshots: seed-db and load-redis read these
#   mlflow.db    the model registry (SQLite) and artifacts/: the trained models
# The steps are the same `shelfsense` commands as the real pipeline, with the smaller
# settings in configs/demo/. It takes a few minutes on a laptop CPU.
set -eu
cd /app
DEMO=/app/demo
P="$DEMO/processed"
R="$DEMO/reports"
mkdir -p "$R"

shelfsense demo-world --out-dir "$DEMO/raw" --config configs/demo.yaml
shelfsense data --raw-dir "$DEMO/raw" --processed-dir "$P"
shelfsense features --processed-dir "$P"

# One MLflow experiment per stage, with its files under /app/demo/artifacts (the path
# the API reads them from later, in the final image).
python - <<'PY'
from mlflow.tracking import MlflowClient

client = MlflowClient()
for name in ("retrieval", "ranking", "bandit"):
    client.create_experiment(name, artifact_location=f"file:///app/demo/artifacts/{name}")
PY

shelfsense train-retriever --processed-dir "$P" --config configs/demo/retrieval.yaml --report "$R/retriever.json"
shelfsense build-index --processed-dir "$P" --config configs/demo/retrieval.yaml --report "$R/index.json"
shelfsense ranker-dataset --processed-dir "$P" --config configs/demo/ranker.yaml --report "$R/ranker_dataset.json"
shelfsense train-ranker --processed-dir "$P" --config configs/demo/ranker.yaml --report "$R/ranker.json" --plot "$R/ranker.png"
shelfsense calibrate-ranker --processed-dir "$P" --config configs/demo/ranker.yaml --report "$R/calibration.json" --plot "$R/calibration.png"
shelfsense bandit-replay --processed-dir "$P" --config configs/demo/bandit.yaml --report "$R/bandit.json" --plot "$R/bandit.png" --log-dir "$DEMO/logs"

# The API serves @production. Move it with the same eval gate as a real release
# (configs/release.yaml): a demo model that fails the gate stops the build.
for model in retriever ranker bandit-policy; do
    shelfsense promote --model "$model" --version 1
done

# Not needed at run time: the CSVs (in Parquet now), the ranker's training rows and the
# bandit's replay logs.
rm -rf "$DEMO/raw" "$P/ranker" "$DEMO/logs"
