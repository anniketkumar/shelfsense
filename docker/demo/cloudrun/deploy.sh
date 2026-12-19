#!/bin/sh
# Deploy (or update) the public demo's API on Google Cloud Run. Run it in Google Cloud
# Shell from the repository root, after filling in docker/demo/cloudrun/.env
# (docs/deploy.md):
#   sh docker/demo/cloudrun/deploy.sh
set -eu
DIR=docker/demo/cloudrun
if [ ! -f "$DIR/.env" ]; then
    echo "$DIR/.env is missing: copy $DIR/.env.example and fill it in." >&2
    exit 1
fi
set -a
. "$DIR/.env"
set +a
for name in GITHUB_OWNER DEMO_IMAGE_TAG GCP_REGION MYSQL_PASSWORD MYSQL_ROOT_PASSWORD \
    SHELFSENSE_API_KEY SHELFSENSE_ADMIN_KEY; do
    eval "value=\${$name:-}"
    if [ -z "$value" ]; then
        echo "Set $name in $DIR/.env first." >&2
        exit 1
    fi
done
export SHELFSENSE_ALLOWED_ORIGINS="${SHELFSENSE_ALLOWED_ORIGINS:-}"

# Fill in the dollar-sign values in service.yaml from .env (a missing one stops here).
service=$(mktemp)
python3 -c 'import os, string, sys; sys.stdout.write(string.Template(sys.stdin.read()).substitute(os.environ))' \
    < "$DIR/service.yaml" > "$service"

gcloud services enable run.googleapis.com
gcloud run services replace "$service" --region "$GCP_REGION"
rm -f "$service"
# Anyone may call the service; the API itself still asks for the API key.
gcloud run services add-iam-policy-binding shelfsense-demo --region "$GCP_REGION" \
    --member=allUsers --role=roles/run.invoker >/dev/null
echo "The demo API is at:"
gcloud run services describe shelfsense-demo --region "$GCP_REGION" --format='value(status.url)'
