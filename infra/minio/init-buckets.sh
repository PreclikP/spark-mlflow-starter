#!/bin/sh
set -eu

MINIO_ENDPOINT="http://minio:9000"
MAX_RETRIES=30
RETRY_DELAY=2

attempt=1
until mc alias set local "${MINIO_ENDPOINT}" "${MINIO_ROOT_USER}" "${MINIO_ROOT_PASSWORD}" >/dev/null 2>&1; do
  if [ "${attempt}" -ge "${MAX_RETRIES}" ]; then
    echo "Timed out waiting for MinIO at ${MINIO_ENDPOINT}" >&2
    exit 1
  fi
  echo "Waiting for MinIO (${attempt}/${MAX_RETRIES})..."
  attempt=$((attempt + 1))
  sleep "${RETRY_DELAY}"
done

mc mb --ignore-existing local/feast-offline
mc mb --ignore-existing local/mlflow
mc ls local
echo "MinIO buckets ready: feast-offline, mlflow"
