"""Print all Kalshi MLB lines — moneyline, run line (spread), and total runs —
for a day of baseball.

  python lines.py                 # today
  python lines.py 2026-06-01      # a specific date

One table per game; prices are the YES side in cents. For totals, each row is
the Over price (the under is the NO side ≈ 100−ask). For the run line,
`LAD -1.5` is "LAD wins by over 1.5 runs".
"""
import argparse
import datetime
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src", "clients"))

from kalshi_client import KalshiClient


def _cents(m, field):
    v = (m or {}).get(field + "_dollars")
    if v in (None, ""):
        return None
    try:
        return round(float(v) * 100)
    except (TypeError, ValueError):
        return None


def _cell(m, field):
    v = _cents(m, field)
    return str(v) if v is not None else "—"


def _game_rows(away, home, money, spreads, totals):
    """Build (market, selection, market_dict) rows for one game."""
    rows = []
    mm = money.get((away, home), {})
    for code in (away, home):
        if mm.get(code):
            rows.append(("moneyline", code, mm[code]))
    sp = (spreads.get((away, home)) or {}).get("lines", {})
    for team, line in sorted(sp):
        rows.append(("run line", f"{team} -{line:g}", sp[(team, line)]))
    tot = (totals.get((away, home)) or {}).get("over", {})
    for line in sorted(tot):
        rows.append(("total", f"Over {line:g}", tot[line]))
    return rows


def _game_block(away, home, money, spreads, totals):
    """One game's table as a string (header + rows), or None if no markets."""
    rows = _game_rows(away, home, money, spreads, totals)
    if not rows:
        return None
    tw = max(len("market"), max(len(r[0]) for r in rows))
    sw = max(len("selection"), max(len(r[1]) for r in rows))
    out = [f"{away} @ {home}",
           f"  {'market':<{tw}}  {'selection':<{sw}}  {'bid':>4}  {'ask':>4}  {'last':>4}",
           f"  {'-'*tw}  {'-'*sw}  {'-'*4}  {'-'*4}  {'-'*4}"]
    for market, sel, m in rows:
        out.append(f"  {market:<{tw}}  {sel:<{sw}}  "
                   f"{_cell(m, 'yes_bid'):>4}  {_cell(m, 'yes_ask'):>4}  {_cell(m, 'last_price'):>4}")
    return "\n".join(out)


def _fetch(date):
    c = KalshiClient()
    return (c.get_mlb_winner_markets(date),
            c.get_mlb_total_markets(date),
            c.get_mlb_spread_markets(date))


def print_lines(date):
    money, totals, spreads = _fetch(date)
    games = sorted(set(money) | set(totals) | set(spreads))
    print(f"\nKalshi MLB lines for {date}  ({len(games)} games)   [YES prices in ¢]")
    if not games:
        print("  no open markets")
        return
    for away, home in games:
        block = _game_block(away, home, money, spreads, totals)
        print("\n" + (block or f"{away} @ {home}\n  (no markets)"))


def notify_lines(date):
    """Send the lines to the configured webhook, packing game tables into
    code-block messages under Discord's 2000-char limit."""
    import notify
    money, totals, spreads = _fetch(date)
    games = sorted(set(money) | set(totals) | set(spreads))
    notify.send(f"⚾ Kalshi MLB lines for {date} ({len(games)} games) — YES bid/ask in ¢")
    if not games:
        return
    LIMIT = 1800
    buf, size = [], 0
    for away, home in games:
        block = _game_block(away, home, money, spreads, totals)
        if not block:
            continue
        if buf and size + len(block) + 2 > LIMIT:
            notify.send("```\n" + "\n\n".join(buf) + "\n```")
            buf, size = [], 0
        buf.append(block)
        size += len(block) + 2
    if buf:
        notify.send("```\n" + "\n\n".join(buf) + "\n```")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("date", nargs="?", default=None, help="YYYY-MM-DD (default: today)")
    p.add_argument("--notify", action="store_true",
                   help="Send the lines to the NOTIFY_* webhook (Discord/Slack) instead of printing.")
    args = p.parse_args()
    date = args.date or datetime.date.today().isoformat()
    if args.notify:
        notify_lines(date)
    else:
        print_lines(date)


if __name__ == "__main__":
    main()
