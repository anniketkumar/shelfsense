#!/bin/sh
# Starts the public demo's API (docker/Dockerfile.demo). Before the API itself:
# 1. create or update the MySQL tables (waits until MySQL is up: its first start takes
#    a while), 2. load the made-up catalogue and customers into MySQL (safe to repeat),
# 3. copy the features and popular list into Redis (Redis keeps nothing after a restart).
set -eu
cd /app
P=/app/demo/processed

tries=0
until alembic upgrade head; do
    tries=$((tries + 1))
    if [ "$tries" -ge 60 ]; then
        echo "MySQL still not reachable after 5 minutes: giving up." >&2
        exit 1
    fi
    echo "Waiting for MySQL ($tries)..." >&2
    sleep 5
done
shelfsense seed-db --processed-dir "$P"
shelfsense load-redis --processed-dir "$P"

# The same start command as docker/Dockerfile.api.
rm -rf "$PROMETHEUS_MULTIPROC_DIR"
mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
exec uvicorn shelfsense.serving.app:create_app --factory --host 0.0.0.0 --port 8000 \
    --log-config configs/logging.yaml
