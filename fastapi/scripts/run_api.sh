#!/usr/bin/env bash
set -euo pipefail

HOST="${ML_HOST:-0.0.0.0}"
PORT="${ML_PORT:-5055}"
APP_MODULE="${ML_APP_MODULE:-app.main:app}"

exec uvicorn "$APP_MODULE" --host "$HOST" --port "$PORT"

