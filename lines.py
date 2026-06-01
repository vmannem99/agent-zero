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


def print_lines(date):
    c = KalshiClient()
    money = c.get_mlb_winner_markets(date)
    totals = c.get_mlb_total_markets(date)
    spreads = c.get_mlb_spread_markets(date)

    games = sorted(set(money) | set(totals) | set(spreads))
    print(f"\nKalshi MLB lines for {date}  ({len(games)} games)   [YES prices in ¢]")
    if not games:
        print("  no open markets")
        return

    for away, home in games:
        rows = _game_rows(away, home, money, spreads, totals)
        print(f"\n{away} @ {home}")
        if not rows:
            print("  (no markets)")
            continue
        tw = max(len("market"), max(len(r[0]) for r in rows))
        sw = max(len("selection"), max(len(r[1]) for r in rows))
        print(f"  {'market':<{tw}}  {'selection':<{sw}}  {'bid':>4}  {'ask':>4}  {'last':>4}")
        print(f"  {'-'*tw}  {'-'*sw}  {'-'*4}  {'-'*4}  {'-'*4}")
        for market, sel, m in rows:
            print(f"  {market:<{tw}}  {sel:<{sw}}  "
                  f"{_cell(m, 'yes_bid'):>4}  {_cell(m, 'yes_ask'):>4}  {_cell(m, 'last_price'):>4}")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("date", nargs="?", default=None, help="YYYY-MM-DD (default: today)")
    args = p.parse_args()
    print_lines(args.date or datetime.date.today().isoformat())


if __name__ == "__main__":
    main()
