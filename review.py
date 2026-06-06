"""Per-day results review: model projection vs. actual outcome.

Runs the predictor for every finished game on a past date and prints a table:
the matchup, the projected winner (with model %), the projected score, the
projected run difference, and the actual winner + final score, with a ✓/✗ on
whether the projected winner was right.

  proj score : away – home expected runs (exact decimals)
  diff       : proj home runs − away runs (signed; + favors home)
  actual     : actual winner + final score in away–home order
  bet        : ✓ when the projected winner is projected to win by ≥ BET_THRESHOLD
               runs AND the projected winner isn't on the NO_BET_TEAMS list
  bet won    : for bet games only, ✓/✗ on whether the projected winner won

The bottom summary reports the record of the bet games only.

NOTE on point-in-time correctness (same caveat as backtest.py): pitcher/batter
season stats are fetched as of NOW, not as of the game date, so reviewing an
old game uses end-of-season numbers. Lineups/bullpens are date-windowed.

Usage:
  python review.py 2025-08-01
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src", "clients"))

import predict
import backtest
import mlb_client as mlb


# Bet when the projected winner is projected to win by at least this many runs.
BET_THRESHOLD = 1.5

# Never bet on these teams (by Kalshi code) even when projected to win.
NO_BET_TEAMS = {"PIT", "KC"}


def _is_bet(r):
    """Whether we'd bet this game: big enough projected margin AND the projected
    winner isn't on the no-bet list."""
    return abs(r["diff"]) >= BET_THRESHOLD and r["proj_winner"] not in NO_BET_TEAMS

# Fixed column widths so rows can stream as each game is computed (we can't
# auto-fit because we don't have all rows up front). (key, header, width).
COLUMNS = [
    ("game", "game", 11),
    ("proj winner", "proj winner", 12),
    ("proj score", "proj score", 13),
    ("diff", "diff", 6),
    ("actual", "actual", 11),
    ("result", "result", 7),
    ("bet", "bet", 4),
    ("bet won", "bet won", 7),
]


def _code(team_id, fallback):
    return predict.KALSHI_TEAM_CODE.get(team_id, (fallback or "?")[:3].upper())


def _fmt_row(cells):
    return "  ".join(f"{cells[k]:<{w}}" for k, _, w in COLUMNS)


def _cells(r):
    bet = _is_bet(r)
    return {
        "game": r["game"],
        "proj winner": f"{r['proj_winner']} {r['win_pct']:.1f}%",
        "proj score": f"{r['mu_away']:.1f} - {r['mu_home']:.1f}",
        "diff": f"{r['diff']:+.1f}",
        "actual": f"{r['actual_winner']} {r['away_runs']}-{r['home_runs']}",
        "result": "✓" if r["hit"] else "✗",
        "bet": "✓" if bet else "",
        "bet won": ("✓" if r["hit"] else "✗") if bet else "",
    }


def review_day(date):
    """Review finished games on `date`, printing each row as it is computed.

    Returns the list of row dicts. Prints the table header up front, one row
    per game as its prediction finishes, then a summary line.
    """
    season = int(date[:4])
    header = {k: h for k, h, _ in COLUMNS}
    line = "  ".join("-" * w for _, _, w in COLUMNS)

    print(f"\nResults for {date}", flush=True)
    print("=" * len(line), flush=True)
    print(_fmt_row(header), flush=True)
    print(line, flush=True)

    rows = []
    for g in mlb.get_schedule(date):
        if g.get("status") != "Final":
            continue
        if not g["home_starter_id"] or not g["away_starter_id"]:
            continue
        score = backtest._final_score(g["game_pk"])
        if score is None:
            continue
        home_runs, away_runs = score
        if home_runs == away_runs:
            continue  # no ties in regulation
        try:
            r = predict.predict_game(g, season)
        except Exception as e:
            print(f"  skip {g['away_team']} @ {g['home_team']}: {type(e).__name__}: {e}", flush=True)
            continue
        p_home = r.get("p_home_win")
        if p_home is None:
            continue

        home_code = _code(g["home_team_id"], g["home_team"])
        away_code = _code(g["away_team_id"], g["away_team"])
        proj_home = p_home >= 0.5
        actual_home = home_runs > away_runs
        row = {
            "game": f"{away_code} @ {home_code}",
            "proj_winner": home_code if proj_home else away_code,
            "win_pct": (p_home if proj_home else 1 - p_home) * 100,
            "mu_away": r["mu_away"],
            "mu_home": r["mu_home"],
            "diff": r["mu_home"] - r["mu_away"],
            "actual_winner": home_code if actual_home else away_code,
            "away_runs": away_runs,
            "home_runs": home_runs,
            "hit": proj_home == actual_home,
        }
        rows.append(row)
        print(_fmt_row(_cells(row)), flush=True)

    print(line, flush=True)
    if not rows:
        print("no finished games with a prediction", flush=True)
    else:
        correct = sum(1 for r in rows if r["hit"])
        print(f"model:  {correct}/{len(rows)} correct ({correct / len(rows) * 100:.1f}%)", flush=True)
        bets = [r for r in rows if _is_bet(r)]
        if bets:
            won = sum(1 for r in bets if r["hit"])
            print(f"bets:   {won}/{len(bets)} won ({won / len(bets) * 100:.1f}%)   "
                  f"[bet when proj margin ≥ {BET_THRESHOLD}, excl. {', '.join(sorted(NO_BET_TEAMS))}]", flush=True)
        else:
            print(f"bets:   none (no game projected to win by ≥ {BET_THRESHOLD} runs)", flush=True)
    print("(diff = proj home − away runs; + favors home)", flush=True)
    return rows


# Columns for the log-based review (predictions you actually logged + outcomes).
LOG_COLUMNS = [
    ("game", "game", 11),
    ("proj", "proj", 10),
    ("score", "score", 6),
    ("edge", "edge", 6),
    ("play", "play", 8),
    ("actual", "actual", 10),
    ("mdl", "mdl", 4),
    ("won", "won", 4),
    ("pnl", "P&L(u)", 7),
]


def _fmt_log_row(cells):
    return "  ".join(f"{cells[k]:<{w}}" for k, _, w in LOG_COLUMNS)


def _results_path():
    return os.path.join(predict.LOG_DIR, "results.json")


def record_results(date, model_correct, model_total, bets_won, bets_total, net_units):
    """Upsert one day's model/bets/PnL summary into the running results file
    (keyed by date, so re-reviewing a day overwrites rather than duplicates)."""
    path = _results_path()
    os.makedirs(predict.LOG_DIR, exist_ok=True)
    hist = {}
    if os.path.exists(path):
        try:
            with open(path) as f:
                hist = json.load(f)
        except (OSError, ValueError):
            hist = {}
    hist[date] = {
        "model_correct": model_correct, "model_total": model_total,
        "bets_won": bets_won, "bets_total": bets_total,
        "net_units": round(net_units, 2),
    }
    with open(path, "w") as f:
        json.dump(dict(sorted(hist.items())), f, indent=2)


def show_history():
    """Print the running results history (one row per reviewed day) + totals."""
    path = _results_path()
    if not os.path.exists(path):
        print(f"No results history yet at {path}  (run review.py <date> --from-log first)")
        return
    with open(path) as f:
        hist = json.load(f)
    if not hist:
        print("results history is empty")
        return
    print(f"\nResults history ({len(hist)} days)")
    print(f"  {'date':<12} {'model':>8} {'bets':>8} {'net':>9}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*9}")
    tmc = tmt = twb = tbt = 0
    tnet = 0.0
    for date in sorted(hist):
        r = hist[date]
        tmc += r["model_correct"]; tmt += r["model_total"]
        twb += r["bets_won"]; tbt += r["bets_total"]; tnet += r["net_units"]
        model_rec = f"{r['model_correct']}/{r['model_total']}"
        bets_rec = f"{r['bets_won']}/{r['bets_total']}"
        print(f"  {date:<12} {model_rec:>8} {bets_rec:>8} {r['net_units']:>+8.2f}u")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*9}")
    print(f"  {'TOTAL':<12} {f'{tmc}/{tmt}':>8} {f'{twb}/{tbt}':>8} {tnet:>+8.2f}u")
    mp = f"{tmc/tmt*100:.1f}%" if tmt else "—"
    bp = f"{twb/tbt*100:.1f}%" if tbt else "—"
    print(f"  model {mp} | bets {bp} | net {tnet:+.2f}u")


def review_from_log(date):
    """Review a day by reading logs/predict-<date>.json and fetching actuals.

    Uses the predictions/Kalshi prices captured when you ran `predict.py --log`
    (no recompute, no point-in-time leak), scores the model and your bets, and
    reports bet record + P&L. P&L is in units (1u = $1 nominal): a winning bet
    of u units at ask a¢ returns u·(100−a)/a; a loss returns −u.
    Returns the list of scored row dicts.
    """
    path = os.path.join(predict.LOG_DIR, f"predict-{date}.json")
    if not os.path.exists(path):
        print(f"No prediction log at {path}  (run: python predict.py {date} --log)")
        return []
    with open(path) as f:
        recs = json.load(f).get("games", [])

    # Resolve each logged game to a final score via the schedule (by game_pk,
    # falling back to matchup name for older logs without game_pk).
    sched = mlb.get_schedule(date)
    by_pk = {g["game_pk"]: g for g in sched}
    by_name = {}
    for g in sched:
        by_name.setdefault((g["away_team"], g["home_team"]), []).append(g["game_pk"])

    header = {k: h for k, h, _ in LOG_COLUMNS}
    line = "  ".join("-" * w for _, _, w in LOG_COLUMNS)
    print(f"\nResults for {date} (from log)")
    print("=" * len(line))
    print(_fmt_log_row(header))
    print(line)

    rows = []
    for rec in recs:
        pk = rec.get("game_pk")
        if pk is None:
            pks = by_name.get((rec["away_team"], rec["home_team"]))
            pk = pks.pop(0) if pks else None
        if pk is None or by_pk.get(pk, {}).get("status") != "Final":
            continue
        score = backtest._final_score(pk)
        if score is None:
            continue
        home_runs, away_runs = score
        if home_runs == away_runs:
            continue

        away_code = rec.get("away_code") or rec["away_team"][:3].upper()
        home_code = rec.get("home_code") or rec["home_team"][:3].upper()
        p_home = rec.get("p_home_win")
        if p_home is None:
            continue
        proj_home = p_home >= 0.5
        actual_home = home_runs > away_runs
        model_hit = proj_home == actual_home

        units = rec.get("bet_units") or 0
        bet_side = rec.get("bet_side")
        bet_won = pnl = None
        if units > 0 and bet_side:
            bet_won = bet_side == ("home" if actual_home else "away")
            ask = rec["kalshi_home_ask"] if bet_side == "home" else rec["kalshi_away_ask"]
            pnl = units * (100 - ask) / ask if bet_won else -units

        rows.append({"model_hit": model_hit, "units": units, "bet_won": bet_won, "pnl": pnl})
        edge = rec.get("run_edge")
        cells = {
            "game": f"{away_code} @ {home_code}",
            "proj": f"{(home_code if proj_home else away_code)} {(p_home if proj_home else 1-p_home)*100:.0f}%",
            "score": f"{rec.get('score_away','?')}-{rec.get('score_home','?')}",
            "edge": f"+{edge:.1f}r" if edge is not None else "—",
            "play": f"{(home_code if bet_side == 'home' else away_code)} {units}u" if units > 0 else "—",
            "actual": f"{(home_code if actual_home else away_code)} {away_runs}-{home_runs}",
            "mdl": "✓" if model_hit else "✗",
            "won": ("✓" if bet_won else "✗") if bet_won is not None else "",
            "pnl": f"{pnl:+.2f}" if pnl is not None else "",
        }
        print(_fmt_log_row(cells))

    print(line)
    if not rows:
        print("no finished games matched in the log")
        return rows
    mc = sum(1 for r in rows if r["model_hit"])
    print(f"model:  {mc}/{len(rows)} correct ({mc/len(rows)*100:.1f}%)")
    bets = [r for r in rows if r["units"] > 0]
    w = sum(1 for r in bets if r["bet_won"])
    net = sum((r["pnl"] or 0.0) for r in bets)
    if bets:
        print(f"bets:   {w}/{len(bets)} won ({w/len(bets)*100:.1f}%)   net {net:+.2f}u")
    else:
        print("bets:   none placed in the log")
    record_results(date, mc, len(rows), w, len(bets), net)
    print(f"(recorded to {os.path.relpath(_results_path())})")
    return rows


PRED_COLUMNS = [
    ("game", "game", 11),
    ("winner", "winner", 9),
    ("score", "score", 6),
    ("total", "total", 6),
    ("mdl", "mdl Δ", 6),
    ("kal", "kal Δ", 6),
    ("edge", "edge", 6),
    ("play", "play", 8),
]


def predictions_from_log(date):
    """Print every game's prediction from logs/predict-<date>.json (no results
    fetched). Returns the raw record list."""
    path = os.path.join(predict.LOG_DIR, f"predict-{date}.json")
    if not os.path.exists(path):
        print(f"No prediction log at {path}  (run: python predict.py {date} --log)")
        return []
    with open(path) as f:
        recs = json.load(f).get("games", [])

    def fmt(cells):
        return "  ".join(f"{cells[k]:<{w}}" for k, _, w in PRED_COLUMNS)

    header = {k: h for k, h, _ in PRED_COLUMNS}
    line = "  ".join("-" * w for _, _, w in PRED_COLUMNS)
    print(f"\nPredictions for {date} (from log)  ({len(recs)} games)")
    print("=" * len(line))
    print(fmt(header))
    print(line)
    for rec in recs:
        away = rec.get("away_code") or rec["away_team"][:3].upper()
        home = rec.get("home_code") or rec["home_team"][:3].upper()
        p_home = rec.get("p_home_win")
        if p_home is None:
            continue
        proj_home = p_home >= 0.5
        mu_a, mu_h = rec.get("mu_away"), rec.get("mu_home")
        units = rec.get("bet_units") or 0
        bet_side = rec.get("bet_side")
        edge = rec.get("run_edge")
        kal = rec.get("run_diff_kalshi")
        print(fmt({
            "game": f"{away} @ {home}",
            "winner": f"{(home if proj_home else away)} {(p_home if proj_home else 1-p_home)*100:.0f}%",
            "score": f"{rec.get('score_away','?')}-{rec.get('score_home','?')}",
            "total": f"{rec.get('total'):.1f}" if rec.get("total") is not None else "—",
            "mdl": f"{mu_h - mu_a:+.1f}" if (mu_a is not None and mu_h is not None) else "—",
            "kal": f"{kal:+.1f}" if kal is not None else "—",
            "edge": f"+{edge:.1f}r" if edge is not None else "—",
            "play": f"{(home if bet_side == 'home' else away)} {units}u" if units > 0 else "—",
        }))
    print(line)
    print("(Δ = home − away runs, + favors home)")
    return recs


def plays_from_log(date, include_totals=True):
    """Summary of the recommended plays in logs/predict-<date>.json: the game,
    the team to pick, and the units. Bets only (units > 0), biggest first.
    Set include_totals=False for moneyline plays only. Returns the play dicts."""
    path = os.path.join(predict.LOG_DIR, f"predict-{date}.json")
    if not os.path.exists(path):
        print(f"No prediction log at {path}  (run: python predict.py {date} --log)")
        return []
    with open(path) as f:
        recs = json.load(f).get("games", [])

    plays = []
    for rec in recs:
        away_code = rec.get("away_code") or rec["away_team"][:3].upper()
        home_code = rec.get("home_code") or rec["home_team"][:3].upper()
        game = f"{away_code} @ {home_code}"
        # Moneyline play
        units = rec.get("bet_units") or 0
        if units > 0:
            pick = home_code if rec.get("bet_side") == "home" else away_code
            plays.append({"game": game, "pick": pick,
                          "units": units, "edge": rec.get("run_edge") or 0})
        # Totals (over/under) play
        t_units = rec.get("total_units") or 0
        if include_totals and t_units > 0:
            tag = "O" if rec.get("total_side") == "over" else "U"
            pick = f"{tag}{rec.get('total_line'):g}"
            plays.append({"game": game, "pick": pick,
                          "units": t_units, "edge": rec.get("total_edge") or 0})
    plays.sort(key=lambda p: (p["units"], p["edge"]), reverse=True)

    print(f"\nPlays for {date} (from log)")
    if not plays:
        print("  no plays (no game cleared the bet threshold)")
        return plays
    gw = max(len("game"), max(len(p["game"]) for p in plays))
    pw = max(len("pick"), max(len(p["pick"]) for p in plays))
    print("=" * (gw + pw + 14))
    print(f"  {'game':<{gw}}  {'pick':>{pw}}  {'units':>5}")
    print(f"  {'-'*gw}  {'-'*pw}  {'-'*5}")
    for p in plays:
        print(f"  {p['game']:<{gw}}  {p['pick']:>{pw}}  {p['units']}u")
    print(f"  {'-'*gw}  {'-'*pw}  {'-'*5}")
    print(f"  total: {sum(p['units'] for p in plays)}u across {len(plays)} plays")
    return plays


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("date", nargs="?", help="YYYY-MM-DD (a past date with finished games)")
    p.add_argument("--from-log", action="store_true",
                   help="Read predictions from logs/predict-<date>.json instead of "
                        "recomputing; also scores your logged bets + P&L and records "
                        "the day's model/bets/net to logs/results.json.")
    p.add_argument("--plays", action="store_true",
                   help="Just list the recommended plays (game, pick, units) from "
                        "logs/predict-<date>.json. No results fetched.")
    p.add_argument("--predictions", action="store_true",
                   help="Print every game's prediction from logs/predict-<date>.json "
                        "(winner, score, total, run diffs, edge). No results fetched.")
    p.add_argument("--history", action="store_true",
                   help="Print the running results history (logs/results.json): "
                        "per-day and cumulative model record, bets record, and net units.")
    p.add_argument("--no-totals", action="store_true",
                   help="With --plays, list moneyline plays only (skip over/unders).")
    args = p.parse_args()
    if args.history:
        show_history()
        return
    if not args.date:
        p.error("date is required (unless --history)")
    if args.predictions:
        predictions_from_log(args.date)
    elif args.plays:
        plays_from_log(args.date, include_totals=not args.no_totals)
    elif args.from_log:
        review_from_log(args.date)
    else:
        review_day(args.date)


if __name__ == "__main__":
    main()
