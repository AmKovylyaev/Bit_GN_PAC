FROM python:3.12-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends cron && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
COPY src/ src/
COPY scripts/ scripts/
COPY testing_workspace/ testing_workspace/

RUN pip install --no-cache-dir -e ".[api]"

COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

RUN mkdir -p /app/logs/episodes

EXPOSE 8000

ENTRYPOINT ["/docker-entrypoint.sh"]
