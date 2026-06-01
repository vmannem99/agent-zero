#!/usr/bin/env bash
# Morning routine (for cron): review yesterday (records P&L to results.json),
# predict + log today, get today's plays, and push the picks to your
# notification webhook. Full output is appended to logs/morning-<today>.log.
# Runs from anywhere — it cd's to its own directory.
set -uo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
TODAY=$(date +%F)
YESTERDAY=$(date -v-1d +%F 2>/dev/null || date -d yesterday +%F)   # macOS || Linux
mkdir -p logs
OUT="logs/morning-$TODAY.log"

YDAY=$($PY review.py "$YESTERDAY" --from-log 2>&1) || true
$PY predict.py "$TODAY" --log >/dev/null 2>&1 || true
PLAYS=$($PY review.py "$TODAY" --plays 2>&1) || true

# Build the notification: today's plays + yesterday's one-line summary.
SUMMARY=$(printf '%s\n' "$YDAY" | grep -E '^(model|bets):' || echo "(no results for $YESTERDAY)")
MSG=$(printf 'MLB picks — %s\n\n%s\n\nYesterday (%s):\n%s\n' "$TODAY" "$PLAYS" "$YESTERDAY" "$SUMMARY")

# Persist full output, then push the notification.
{ echo "==== $(date) ===="; printf '%s\n' "$YDAY"; printf '%s\n' "$PLAYS"; } >> "$OUT"
printf '%s' "$MSG" | $PY notify.py
