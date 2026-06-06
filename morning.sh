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

YDAY=$($PY review.py "$YESTERDAY" --from-log 2>&1) || true   # scores + records yesterday
$PY predict.py "$TODAY" --log >/dev/null 2>&1 || true
PLAYS=$($PY review.py "$TODAY" --plays --no-totals 2>&1) || true   # moneyline only to Discord
LIFETIME=$($PY review.py --history 2>&1 | tail -1) || true   # cumulative model%/bets%/net

# Build the notification: today's plays, yesterday's result, lifetime PnL.
# (run after --from-log so the lifetime totals already include yesterday.)
SUMMARY=$(printf '%s\n' "$YDAY" | grep -E '^(model|bets):' || echo "(no results for $YESTERDAY)")
MSG=$(printf '```\nMLB picks — %s\n\n%s\n\nYesterday (%s):\n%s\n\nLifetime: %s\n```\n' \
  "$TODAY" "$PLAYS" "$YESTERDAY" "$SUMMARY" "$LIFETIME")

# Persist full output, then push the notification.
{ echo "==== $(date) ===="; printf '%s\n' "$YDAY"; printf '%s\n' "$PLAYS"; printf '%s\n' "$LIFETIME"; } >> "$OUT"
printf '%s' "$MSG" | $PY notify.py
