#!/usr/bin/env bash
# Night-before job (for cron): send TOMORROW's full Kalshi MLB lines
# (moneyline, run line, total runs) to the notification webhook.
# Runs from anywhere — it cd's to its own directory.
set -uo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
TOMORROW=$(date -d 'tomorrow' +%F 2>/dev/null || date -v+1d +%F)   # Linux || macOS
mkdir -p logs
$PY lines.py "$TOMORROW" --notify >> "logs/lines-$TOMORROW.log" 2>&1
