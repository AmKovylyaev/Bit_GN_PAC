#!/usr/bin/env bash
set -e

# ---- daily AGENTS.md sync via cron ----
CRON_SCHEDULE="${SYNC_CRON:-0 3 * * *}"

# Build environment for cron (cron runs with a minimal env)
printenv | grep -E '^(OPENROUTER_|QDRANT_|WORKSPACE_|LLM_)' > /etc/agent.env

CRON_CMD="cd /app && set -a && . /etc/agent.env && set +a && /usr/local/bin/python scripts/sync_agents_md.py >> /var/log/sync.log 2>&1"
echo "${CRON_SCHEDULE} ${CRON_CMD}" | crontab -
service cron start

# ---- initial sync in background (non-blocking) ----
echo "Starting initial AGENTS.md sync in background..."
python scripts/sync_agents_md.py >> /var/log/sync.log 2>&1 &

# ---- start the API server immediately ----
exec uvicorn bitgn_agent.api:app \
    --host 0.0.0.0 \
    --port 8000 \
    --log-level info
