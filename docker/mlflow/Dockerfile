FROM python:3.11-slim-bookworm

ARG MLFLOW_VERSION=2.22.5

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl ca-certificates && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

COPY docker/certs/ /tmp/extra-certs/
RUN find /tmp/extra-certs -maxdepth 1 -name '*.crt' -exec cp {} /usr/local/share/ca-certificates/ \; && \
    update-ca-certificates && \
    rm -rf /tmp/extra-certs

ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
ENV REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt
ENV UV_NATIVE_TLS=true

RUN pip install --no-cache-dir \
      "mlflow==${MLFLOW_VERSION}" \
      "sqlalchemy>=2.0.0,<2.1.0" \
      "psycopg2-binary>=2.9.9" \
      "boto3>=1.35.0"

RUN groupadd --gid 1000 mlflow && \
    useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash mlflow

USER mlflow

EXPOSE 5000
