#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID="${1:-${PROJECT_ID:-}}"
if [[ -z "${PROJECT_ID}" ]]; then
  echo "Usage: PROJECT_ID=<gcp-project-id> $0  (or: $0 <gcp-project-id>)" >&2
  exit 1
fi

REGION="${REGION:-us-east4}"
SA_NAME="${SA_NAME:-linkedin-saved-rag}"
GCS_BUCKET="${GCS_BUCKET:-${PROJECT_ID}-linkedin-rag}"
RUNTIME_SA="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
ENV_CLOUD_FILE="${ENV_CLOUD_FILE:-.env.cloud}"

LIFECYCLE_JSON=""
cleanup() {
  if [[ -n "${LIFECYCLE_JSON}" && -f "${LIFECYCLE_JSON}" ]]; then
    rm -f "${LIFECYCLE_JSON}"
  fi
}
trap cleanup EXIT

ensure_secret() {
  local secret_name="$1"
  if ! gcloud secrets describe "${secret_name}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
    gcloud secrets create "${secret_name}" \
      --project="${PROJECT_ID}" \
      --replication-policy="automatic"
  fi
}

has_enabled_secret_version() {
  local secret_name="$1"
  local versions
  versions="$(gcloud secrets versions list "${secret_name}" \
    --project="${PROJECT_ID}" \
    --filter="state=ENABLED" \
    --format="value(name)" \
    --limit=1)"
  [[ -n "${versions}" ]]
}

echo "Enabling required GCP APIs on project ${PROJECT_ID}..."
gcloud services enable \
  run.googleapis.com \
  storage.googleapis.com \
  secretmanager.googleapis.com \
  artifactregistry.googleapis.com \
  aiplatform.googleapis.com \
  --project="${PROJECT_ID}"

echo "Ensuring GCS bucket gs://${GCS_BUCKET} in ${REGION}..."
if ! gcloud storage buckets describe "gs://${GCS_BUCKET}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${GCS_BUCKET}" \
    --project="${PROJECT_ID}" \
    --location="${REGION}" \
    --uniform-bucket-level-access
fi

echo "Configuring Object Versioning and 30-day Nearline lifecycle rule on raw/..."
gcloud storage buckets update "gs://${GCS_BUCKET}" \
  --project="${PROJECT_ID}" \
  --versioning

LIFECYCLE_JSON="$(mktemp)"
cat > "${LIFECYCLE_JSON}" <<'EOF'
{
  "rule": [
    {
      "action": {
        "type": "SetStorageClass",
        "storageClass": "NEARLINE"
      },
      "condition": {
        "age": 30,
        "matchesPrefix": ["raw/"]
      }
    }
  ]
}
EOF
gcloud storage buckets update "gs://${GCS_BUCKET}" \
  --project="${PROJECT_ID}" \
  --lifecycle-file="${LIFECYCLE_JSON}"

echo "Ensuring runtime service account ${RUNTIME_SA}..."
if ! gcloud iam service-accounts describe "${RUNTIME_SA}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud iam service-accounts create "${SA_NAME}" \
    --project="${PROJECT_ID}" \
    --display-name="LinkedIn Saved RAG Cloud Run Runtime"
fi

echo "Ensuring Secret Manager secrets rag-api-key and qdrant-api-key..."
ensure_secret "rag-api-key"
if ! has_enabled_secret_version "rag-api-key"; then
  RAG_API_KEY="${RAG_API_KEY:-$(openssl rand -hex 32)}"
  printf '%s' "${RAG_API_KEY}" | gcloud secrets versions add "rag-api-key" \
    --project="${PROJECT_ID}" \
    --data-file=-
  echo "Created initial enabled version for secret rag-api-key."
fi

ensure_secret "qdrant-api-key"
if ! has_enabled_secret_version "qdrant-api-key"; then
  if [[ -z "${QDRANT_API_KEY:-}" ]]; then
    if [[ ! -t 0 ]]; then
      echo "Error: QDRANT_API_KEY must be set when running non-interactively and secret qdrant-api-key has no enabled version." >&2
      exit 1
    fi
    read -r -s -p "Enter QDRANT_API_KEY for Secret Manager (qdrant-api-key): " QDRANT_API_KEY
    echo ""
  fi
  if [[ -z "${QDRANT_API_KEY}" ]]; then
    echo "Error: QDRANT_API_KEY cannot be empty." >&2
    exit 1
  fi
  printf '%s' "${QDRANT_API_KEY}" | gcloud secrets versions add "qdrant-api-key" \
    --project="${PROJECT_ID}" \
    --data-file=-
  echo "Created initial enabled version for secret qdrant-api-key."
fi

echo "Binding IAM roles to ${RUNTIME_SA}..."
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${RUNTIME_SA}" \
  --role="roles/aiplatform.user" \
  --condition=None >/dev/null

gcloud storage buckets add-iam-policy-binding "gs://${GCS_BUCKET}" \
  --project="${PROJECT_ID}" \
  --member="serviceAccount:${RUNTIME_SA}" \
  --role="roles/storage.objectAdmin" \
  --condition=None >/dev/null

for secret_name in rag-api-key qdrant-api-key; do
  gcloud secrets add-iam-policy-binding "${secret_name}" \
    --project="${PROJECT_ID}" \
    --member="serviceAccount:${RUNTIME_SA}" \
    --role="roles/secretmanager.secretAccessor" \
    --condition=None >/dev/null
done

if [[ ! -f "${ENV_CLOUD_FILE}" ]]; then
  if [[ -z "${CLOUD_QDRANT_URL:-}" && -t 0 ]]; then
    read -r -p "Enter CLOUD_QDRANT_URL (e.g. https://YOUR-CLUSTER.qdrant.io:6333): " CLOUD_QDRANT_URL
  fi
  CLOUD_QDRANT_URL="${CLOUD_QDRANT_URL:-https://YOUR-CLUSTER.qdrant.io:6333}"
  cat > "${ENV_CLOUD_FILE}" <<EOF
PROJECT_ID=${PROJECT_ID}
RUNTIME_SA=${RUNTIME_SA}
GCS_BUCKET=${GCS_BUCKET}
CLOUD_QDRANT_URL=${CLOUD_QDRANT_URL}
QDRANT_API_KEY=
EOF
  echo "Wrote ${ENV_CLOUD_FILE}."
else
  echo "${ENV_CLOUD_FILE} already exists; leaving it untouched."
fi

echo "GCP bootstrap complete for ${PROJECT_ID}."
echo "Read RAG_API_KEY anytime with: gcloud secrets versions access latest --secret=rag-api-key --project=${PROJECT_ID}"
