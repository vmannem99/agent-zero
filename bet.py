"""Place value bets from predict.py on Kalshi.

Default is DRY RUN — orders are printed but not sent. Pass --live to actually place.

Usage:
  python bet.py                       # today, dry-run, defaults
  python bet.py 2026-05-17            # specific date, dry-run
  python bet.py 2026-05-17 --live     # actually submit orders
  python bet.py --live --bet-size 1 --max-spend 10 --min-edge 0.8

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
    p.add_argument("--min-edge", type=float, default=predict.MIN_RUN_EDGE,
                   help=f"Min run-edge (projected minus market-implied run margin) to bet "
                        f"(default {predict.MIN_RUN_EDGE})")
    p.add_argument("--bet-size", type=float, default=None,
                   help="Optional: flat $ per bet (default: bankroll-derived unit sizing)")
    p.add_argument("--max-spend", type=float, default=None,
                   help="Optional cap on total $ spent (default: full bankroll in unit mode)")
    p.add_argument("--min-ask", type=int, default=5, help="Skip picks with ask < this many cents (default 5)")
    p.add_argument("--max-ask", type=int, default=90, help="Skip picks with ask > this many cents (default 90)")
    p.add_argument("--buffer-cents", type=int, default=2,
                   help="On --live, re-fetch ask just before each order and limit at "
                        "fresh_ask + N¢ (default 2). Capped at edge breakeven so you "
                        "never overpay past your model's edge.")
    return p


def value_picks(results, min_edge):
    """Pull picks whose run-edge meets the threshold, sorted by edge desc.

    Edge is in RUNS: our projected run margin for the side minus the margin the
    de-vigged Kalshi price implies (predict.run_edge).
    """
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
        for side, p, market, team in sides:
            if not market:
                continue
            ask_d = market.get("yes_ask_dollars")
            if ask_d in (None, ""):
                continue
            try:
                ask = round(float(ask_d) * 100)
            except (TypeError, ValueError):
                continue
            edge = predict.run_edge(r, side)
            if edge is None or edge < min_edge:
                continue
            picks.append({
                "ticker": market["ticker"],
                "team": team,
                "matchup": f"{g['away_team']} @ {g['home_team']}",
                "ask": ask,
                "model_pct": p * 100,
                "edge": edge,  # run edge
            })
    picks.sort(key=lambda x: x["edge"], reverse=True)
    return picks


def size_picks_flat(picks, bet_size, max_spend, min_ask, max_ask):
    """Old behavior: each pick gets ~bet_size dollars, drop/trim against max_spend."""
    out = []
    spent = 0.0
    for p in picks:
        if p["ask"] < min_ask or p["ask"] > max_ask:
            continue
        price = p["ask"] / 100.0
        contracts = max(1, int(bet_size / price))
        cost = contracts * price
        if max_spend is not None and spent + cost > max_spend:
            remaining = max_spend - spent
            contracts = int(remaining / price)
            if contracts < 1:
                continue
            cost = contracts * price
        spent += cost
        out.append({**p, "contracts": contracts, "cost": cost, "units": None})
    return out, spent


def size_picks_units(picks, bankroll, min_ask, max_ask):
    """Bankroll-derived sizing: unit_size = bankroll / total_units across qualifying picks.

    Each pick gets `units_for_edge(edge) * unit_size` dollars, rounded down to whole
    contracts. Picks with ask outside [min_ask, max_ask] are filtered before sizing
    so they don't dilute the unit count.
    """
    eligible = [p for p in picks if min_ask <= p["ask"] <= max_ask]
    if not eligible or bankroll <= 0:
        return [], 0.0, None
    total_units = sum(predict._units_for_run_edge(p["edge"]) for p in eligible) or 1
    unit_size = bankroll / total_units
    out = []
    spent = 0.0
    for p in eligible:
        units = predict._units_for_run_edge(p["edge"])
        if units <= 0:
            continue
        price = p["ask"] / 100.0
        target_cost = units * unit_size
        contracts = int(target_cost / price)
        if contracts < 1:
            continue
        cost = contracts * price
        spent += cost
        out.append({**p, "contracts": contracts, "cost": cost, "units": units})
    return out, spent, unit_size


def order_id(date, pick):
    return f"{date}-{pick['ticker']}-{pick['ask']}c-{pick['contracts']}"


def print_bet_plan(date, sized, total_spend, live, unit_size=None):
    mode = "LIVE" if live else "DRY-RUN"
    header = f"BET PLAN ({mode}) — {date}   {len(sized)} bets, total cost ${total_spend:.2f}"
    if unit_size is not None:
        header += f"   (1u = ${unit_size:,.4f})"
    print("=" * 80)
    print(header)
    print("=" * 80)
    if not sized:
        print("  (no qualifying picks)")
        return
    for b in sized:
        unit_tag = f" {b['units']}u" if b.get("units") is not None else "   "
        print(f"  BUY {b['contracts']:>4} YES @ {b['ask']}¢   "
              f"${b['cost']:>7.2f}{unit_tag}   edge +{b['edge']:>4.1f}r   "
              f"{b['team']}  ({b['matchup']})")


def place_bets(client, date, sized, buffer_cents=0):
    """Place each sized order. If buffer_cents > 0, re-fetch the ask immediately
    before each order and limit at min(fresh_ask + buffer, breakeven - 1)."""
    print()
    print("Placing orders...")
    results = []
    for b in sized:
        snapshot_ask = b["ask"]
        breakeven = int(b["model_pct"])      # floor of model probability in cents
        limit = snapshot_ask
        fresh_ask = None

        if buffer_cents > 0:
            fresh = client.get_market(b["ticker"]) or {}
            fresh_market = fresh.get("market", fresh)
            fresh_ask_d = fresh_market.get("yes_ask_dollars")
            if not fresh_ask_d:
                print(f"  [SKIP] {b['team']:<25} no fresh ask available")
                results.append((b, None))
                continue
            try:
                fresh_ask = round(float(fresh_ask_d) * 100)
            except (TypeError, ValueError):
                print(f"  [SKIP] {b['team']:<25} unparseable fresh ask {fresh_ask_d!r}")
                results.append((b, None))
                continue
            edge_ceiling = max(1, breakeven - 1)
            if fresh_ask > edge_ceiling:
                print(f"  [SKIP] {b['team']:<25} fresh ask {fresh_ask}¢ above edge "
                      f"breakeven {breakeven}¢ — no longer +EV")
                results.append((b, None))
                continue
            limit = min(fresh_ask + buffer_cents, edge_ceiling)

        cid = f"{date}-{b['ticker']}-{limit}c-{b['contracts']}"
        resp = client.place_order(
            ticker=b["ticker"], action="buy", side="yes",
            count=b["contracts"], type="limit", yes_price=limit,
            client_order_id=cid,
        )
        ok = resp is not None
        order_info = (resp or {}).get("order", {}) if isinstance(resp, dict) else {}
        oid = order_info.get("order_id", "—")
        status = order_info.get("status", "?")
        flag = "OK" if ok else "FAIL"
        price_note = f"{limit}¢"
        if fresh_ask is not None and fresh_ask != snapshot_ask:
            price_note += f" (snapshot {snapshot_ask}¢ → fresh {fresh_ask}¢)"
        print(f"  [{flag}] {b['team']:<25} {b['contracts']} @ {price_note}   "
              f"order_id={oid}  status={status}")
        results.append((b, resp))
    return results


def main():
    args = make_parser().parse_args()
    date = args.date or datetime.date.today().isoformat()

    results = predict.predict_slate(date)
    if not results:
        return

    picks = value_picks(results, args.min_edge)

    # Two sizing modes:
    #   --bet-size set  → flat $ per pick (legacy)
    #   --bet-size None → bankroll-derived unit sizing (default)
    unit_size = None
    if args.bet_size is not None:
        sized, total_spend = size_picks_flat(
            picks, bet_size=args.bet_size,
            max_spend=args.max_spend if args.max_spend is not None else float("inf"),
            min_ask=args.min_ask, max_ask=args.max_ask,
        )
    else:
        # Fetch bankroll once; cap by --max-spend if user provided one.
        client = KalshiClient()
        bal = client.get_balance() or {}
        bankroll = (bal.get("balance", 0) or 0) / 100.0
        if args.max_spend is not None:
            bankroll = min(bankroll, args.max_spend)
        print(f"\nEnv: {client.env}  Base: {client.base_url}")
        print(f"Balance: ${(bal.get('balance', 0) or 0)/100:.2f}   "
              f"Sizing pool: ${bankroll:,.2f}")
        sized, total_spend, unit_size = size_picks_units(
            picks, bankroll=bankroll, min_ask=args.min_ask, max_ask=args.max_ask,
        )

    print_bet_plan(date, sized, total_spend, args.live, unit_size=unit_size)

    if not args.live:
        print()
        print("(dry-run; pass --live to place)")
        return
    if not sized:
        return

    # In flat mode we haven't constructed a client yet.
    if args.bet_size is not None:
        client = KalshiClient()
        print(f"\nEnv: {client.env}  Base: {client.base_url}")
        bal = client.get_balance() or {}
        print(f"Balance: ${(bal.get('balance', 0) or 0)/100:.2f}")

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

    place_bets(client, date, sized, buffer_cents=args.buffer_cents)


if __name__ == "__main__":
    main()
