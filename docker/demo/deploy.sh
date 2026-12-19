#!/bin/sh
# Build and (re)start the public demo's API server. Run it on the demo server from the
# repository root, after filling in docker/demo/.env (docs/deploy.md):
#   sh docker/demo/deploy.sh
# To update the demo later: git pull, then run it again.
set -eu
if [ ! -f docker/demo/.env ]; then
    echo "docker/demo/.env is missing: copy docker/demo/.env.example and fill it in." >&2
    exit 1
fi
docker build -f docker/Dockerfile.api -t shelfsense-api:local .
docker compose -f docker/demo/compose.yml --env-file docker/demo/.env up -d --build --wait
docker compose -f docker/demo/compose.yml --env-file docker/demo/.env ps
