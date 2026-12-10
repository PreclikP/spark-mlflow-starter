FROM python:3.11-slim-bookworm

ARG MLFLOW_VERSION=2.22.5

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl ca-certificates && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
      "mlflow==${MLFLOW_VERSION}" \
      "psycopg2-binary>=2.9.9" \
      "boto3>=1.35.0"

RUN groupadd --gid 1000 mlflow && \
    useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash mlflow

USER mlflow

EXPOSE 5000
