"""Place value bets from predict.py on Kalshi.

Default is DRY RUN — orders are printed but not sent. Pass --live to actually place.

Usage:
  python bet.py                       # today, dry-run, defaults
  python bet.py 2026-05-17            # specific date, dry-run
  python bet.py 2026-05-17 --live     # actually submit orders
  python bet.py --live --bet-size 1 --max-spend 10 --min-edge 12

Each kept pick becomes a LIMIT BUY YES order at the current ask. Sizing:
  contracts = max(1, floor(bet_size_dollars / (ask / 100)))
  Pick is dropped (or trimmed) if it would push slate spend past --max-spend.

client_order_id is deterministic per (date, ticker, ask, contracts), so re-running
the script with the same picks/prices is idempotent — Kalshi dedupes the order.
"""
import argparse
import datetime
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src", "clients"))

import predict
from kalshi_client import KalshiClient


def make_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("date", nargs="?", default=None, help="YYYY-MM-DD (default: today)")
    p.add_argument("--live", action="store_true", help="Place real orders (default: dry-run)")
    p.add_argument("--min-edge", type=float, default=10.0, help="Min model-edge in pp to bet (default 10)")
    p.add_argument("--bet-size", type=float, default=2.0, help="Target $ per bet (default 2)")
    p.add_argument("--max-spend", type=float, default=20.0, help="Cap total $ spent on the slate (default 20)")
    p.add_argument("--min-ask", type=int, default=5, help="Skip picks with ask < this many cents (default 5)")
    p.add_argument("--max-ask", type=int, default=90, help="Skip picks with ask > this many cents (default 90)")
    return p


def value_picks(results, min_edge):
    """Pull picks from predict results that meet the edge threshold, sorted by edge desc."""
    picks = []
    for r in results:
        g = r["game"]
        km = r.get("kalshi") or {}
        p_home = r.get("p_home_win")
        if p_home is None:
            continue
        sides = [
            ("away", 1 - p_home, km.get("away"), g["away_team"]),
            ("home", p_home,     km.get("home"), g["home_team"]),
        ]
        for _, p, market, team in sides:
            if not market:
                continue
            ask_d = market.get("yes_ask_dollars")
            if ask_d in (None, ""):
                continue
            try:
                ask = round(float(ask_d) * 100)
            except (TypeError, ValueError):
                continue
            edge = p * 100 - ask
            if edge < min_edge:
                continue
            picks.append({
                "ticker": market["ticker"],
                "team": team,
                "matchup": f"{g['away_team']} @ {g['home_team']}",
                "ask": ask,
                "model_pct": p * 100,
                "edge": edge,
            })
    picks.sort(key=lambda x: x["edge"], reverse=True)
    return picks


def size_picks(picks, bet_size, max_spend, min_ask, max_ask):
    """Attach contracts + cost to each pick. Drop or trim to fit max_spend."""
    out = []
    spent = 0.0
    for p in picks:
        if p["ask"] < min_ask or p["ask"] > max_ask:
            continue
        price = p["ask"] / 100.0
        contracts = max(1, int(bet_size / price))
        cost = contracts * price
        if spent + cost > max_spend:
            # Trim to whatever fits, or skip if even 1 contract overshoots.
            remaining = max_spend - spent
            contracts = int(remaining / price)
            if contracts < 1:
                continue
            cost = contracts * price
        spent += cost
        out.append({**p, "contracts": contracts, "cost": cost})
    return out, spent


def order_id(date, pick):
    return f"{date}-{pick['ticker']}-{pick['ask']}c-{pick['contracts']}"


def print_bet_plan(date, sized, total_spend, live):
    mode = "LIVE" if live else "DRY-RUN"
    print("=" * 70)
    print(f"BET PLAN ({mode}) — {date}   {len(sized)} bets, total cost ${total_spend:.2f}")
    print("=" * 70)
    if not sized:
        print("  (no qualifying picks)")
        return
    for b in sized:
        print(f"  BUY {b['contracts']:>3} YES @ {b['ask']}¢   "
              f"${b['cost']:>5.2f}   edge +{b['edge']:>5.1f}pp   "
              f"{b['team']}  ({b['matchup']})")


def place_bets(client, date, sized):
    print()
    print("Placing orders...")
    results = []
    for b in sized:
        cid = order_id(date, b)
        resp = client.place_order(
            ticker=b["ticker"], action="buy", side="yes",
            count=b["contracts"], type="limit", yes_price=b["ask"],
            client_order_id=cid,
        )
        ok = resp is not None
        order_info = (resp or {}).get("order", {}) if isinstance(resp, dict) else {}
        oid = order_info.get("order_id", "—")
        status = order_info.get("status", "?")
        flag = "OK" if ok else "FAIL"
        print(f"  [{flag}] {b['team']:<25} {b['contracts']} @ {b['ask']}¢   "
              f"order_id={oid}  status={status}  cid={cid}")
        results.append((b, resp))
    return results


def main():
    args = make_parser().parse_args()
    date = args.date or datetime.date.today().isoformat()

    results = predict.predict_slate(date)
    if not results:
        return

    picks = value_picks(results, args.min_edge)
    sized, total_spend = size_picks(
        picks, bet_size=args.bet_size, max_spend=args.max_spend,
        min_ask=args.min_ask, max_ask=args.max_ask,
    )
    print_bet_plan(date, sized, total_spend, args.live)

    if not args.live:
        print()
        print("(dry-run; pass --live to place)")
        return
    if not sized:
        return

    client = KalshiClient()
    print(f"\nEnv: {client.env}  Base: {client.base_url}")
    bal = client.get_balance() or {}
    bal_cents = bal.get("balance", 0)
    print(f"Balance: ${bal_cents/100:.2f}")

    if client.env == "prod":
        print(f"\n⚠️  PRODUCTION environment — these are REAL orders for REAL money.")
        print(f"   About to place {len(sized)} bets totaling ${total_spend:.2f}.")
        try:
            answer = input("   Type PROD to confirm, anything else to abort: ").strip()
        except (EOFError, KeyboardInterrupt):
            answer = ""
        if answer != "PROD":
            print("   Aborted.")
            return

    place_bets(client, date, sized)


if __name__ == "__main__":
    main()
