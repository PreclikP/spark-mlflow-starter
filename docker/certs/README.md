# Optional Local Proxy / Antivirus Root CA Certificates

If your workstation sits behind a corporate TLS proxy or antivirus HTTPS scanner (such as Avast Web Shield, Zscaler, or Netskope), place your root CA certificate here in PEM format with a `.crt` extension (for example, `local-root-ca.crt`) before running `docker compose up -d --build`.

- Both `docker/mlflow/Dockerfile` and `docker/spark-jupyter/Dockerfile` automatically install any `*.crt` file in this directory via `update-ca-certificates`.
- `*.crt` and `*.pem` files in this directory are ignored by Git so machine-specific certificates are never committed.
