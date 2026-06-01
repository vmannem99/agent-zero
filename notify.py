"""Send a text message to a Discord or Slack incoming webhook.

Reads the message from argv or stdin. Configure via .env:
  NOTIFY_WEBHOOK_URL=https://...      # Discord or Slack incoming webhook
  NOTIFY_KIND=discord                 # discord | slack  (default discord)

Used by morning.sh to push the day's picks. No-ops (with a warning) if
NOTIFY_WEBHOOK_URL is unset, so the routine still runs without notifications.
"""
import json
import os
import sys
import urllib.request

from dotenv import load_dotenv


def send(message):
    load_dotenv()
    url = os.getenv("NOTIFY_WEBHOOK_URL")
    if not url:
        print("NOTIFY_WEBHOOK_URL not set; skipping notification", file=sys.stderr)
        return False
    kind = (os.getenv("NOTIFY_KIND") or "discord").lower()
    key = "text" if kind == "slack" else "content"   # Discord uses "content"
    message = (message or "").strip()[:1900]          # Discord caps at 2000 chars
    url = url.replace("discordapp.com", "discord.com")  # legacy domain → canonical
    data = json.dumps({key: message}).encode()
    req = urllib.request.Request(
        url, data=data, headers={
            "Content-Type": "application/json",
            # Discord/Cloudflare 403s the default Python-urllib User-Agent.
            "User-Agent": "agent-zero/1.0",
        },
    )
    try:
        urllib.request.urlopen(req, timeout=15)
        return True
    except Exception as e:
        print(f"notify failed: {type(e).__name__}: {e}", file=sys.stderr)
        return False


if __name__ == "__main__":
    msg = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else sys.stdin.read()
    sys.exit(0 if send(msg) else 1)
