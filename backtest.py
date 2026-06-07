"""Backtest harness: replay past slates and measure model calibration.

For each Final game in [--start, --end], runs predict_game and compares the
model's home-win probability to the actual outcome.

Outputs:
  - Brier score (lower is better; baseline = p*(1-p) of overall home win rate)
  - Log-loss   (lower is better)
  - Reliability table: model_p bucketed into deciles vs actual win rate

NOTE on point-in-time correctness: pitcher SEASON stats (FIP/ERA/IP) and the
Statcast est_woba/woba luck factors are fetched as of NOW, not as of the
prediction date, so backtesting a June game uses end-of-season versions — mildly
optimistic. Lineup/bullpen/BvP usage IS date-windowed, and the recent-form
component of the pitcher rate is computed point-in-time (game-log filtered to
starts before the game date), so those parts are honest — only the season-level
rate/IP and the season Statcast factors leak.

Usage:
  python backtest.py                              # last 31 days through yesterday
  python backtest.py --start 2025-08-01 --end 2025-08-31
"""
import argparse
import datetime
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src", "clients"))

import predict
import calibration
import mlb_client as mlb


def _final_score(game_pk):
    """Return (home_runs, away_runs) for a final game, or None if unavailable."""
    box = mlb.get_boxscore(game_pk)
    try:
        h = int(box["teams"]["home"]["teamStats"]["batting"]["runs"])
        a = int(box["teams"]["away"]["teamStats"]["batting"]["runs"])
        return h, a
    except (KeyError, TypeError, ValueError):
        return None


def _iter_dates(start, end):
    d = start
    while d <= end:
        yield d
        d += datetime.timedelta(days=1)


def collect(start_date, end_date):
    rows = []
    skipped_no_sp = 0
    skipped_not_final = 0
    skipped_error = 0
    dates = list(_iter_dates(start_date, end_date))
    for i, d in enumerate(dates, 1):
        date_str = d.isoformat()
        season = d.year
        games = mlb.get_schedule(date_str)
        day_added = 0
        for g in games:
            if g.get("status") != "Final":
                skipped_not_final += 1
                continue
            if not g["home_starter_id"] or not g["away_starter_id"]:
                skipped_no_sp += 1
                continue
            score = _final_score(g["game_pk"])
            if score is None:
                skipped_error += 1
                continue
            home_runs, away_runs = score
            if home_runs == away_runs:
                continue  # MLB doesn't tie in regulation; defensive guard
            try:
                r = predict.predict_game(g, season)
            except Exception as e:
                skipped_error += 1
                print(f"  [{date_str}] skip {g['away_team']} @ {g['home_team']}: {type(e).__name__}: {e}", flush=True)
                continue
            if r.get("p_home_win") is None:
                skipped_error += 1
                continue
            rows.append({
                "date": date_str,
                "matchup": f"{g['away_team']} @ {g['home_team']}",
                "p_home": r["p_home_win"],
                # Uncalibrated Skellam output, recorded so calibration can be
                # (re)fit independently of whatever calibrator is loaded now.
                "p_skellam": r.get("p_skellam", r["p_home_win"]),
                "home_won": 1 if home_runs > away_runs else 0,
                "mu_home": r["mu_home"],
                "mu_away": r["mu_away"],
                "actual_home": home_runs,
                "actual_away": away_runs,
            })
            day_added += 1
        print(f"[{i}/{len(dates)}] {date_str}: +{day_added} games  (total {len(rows)})", flush=True)
    return rows, {
        "skipped_no_sp": skipped_no_sp,
        "skipped_not_final": skipped_not_final,
        "skipped_error": skipped_error,
    }


def accuracy(rows, key="p_home"):
    """Count of games where the model's favored side (p>=0.5) actually won.

    Returns (n_correct, n_decisive). Games at exactly p=0.5 are no-calls and
    excluded from n_decisive. Ties don't occur (filtered in collect()).
    """
    correct = 0
    decisive = 0
    for r in rows:
        p = r[key]
        if p == 0.5:
            continue
        decisive += 1
        pick_home = p > 0.5
        if pick_home == bool(r["home_won"]):
            correct += 1
    return correct, decisive


def brier(rows, key="p_home"):
    return sum((r[key] - r["home_won"]) ** 2 for r in rows) / len(rows)


def logloss(rows, key="p_home", eps=1e-9):
    return -sum(
        r["home_won"] * math.log(max(eps, r[key])) +
        (1 - r["home_won"]) * math.log(max(eps, 1 - r[key]))
        for r in rows
    ) / len(rows)


def reliability(rows, key="p_home", bins=10):
    buckets = [[] for _ in range(bins)]
    for r in rows:
        idx = min(int(r[key] * bins), bins - 1)
        buckets[idx].append(r)
    out = []
    for i, b in enumerate(buckets):
        lo, hi = i / bins, (i + 1) / bins
        n = len(b)
        if n == 0:
            out.append((lo, hi, 0, None, None))
            continue
        mean_p = sum(x[key] for x in b) / n
        actual = sum(x["home_won"] for x in b) / n
        out.append((lo, hi, n, mean_p, actual))
    return out


def print_report(rows, stats):
    n = len(rows)
    print()
    print("=" * 72)
    print(f"BACKTEST — {n} games scored "
          f"(skipped: {stats['skipped_no_sp']} no-SP, "
          f"{stats['skipped_not_final']} not-final, "
          f"{stats['skipped_error']} error)")
    print("=" * 72)
    if not n:
        print("  no games matched")
        return

    baseline_p = sum(r["home_won"] for r in rows) / n
    baseline_brier = baseline_p * (1 - baseline_p)
    # Entropy of the marginal — what log-loss you'd get always predicting baseline_p.
    baseline_ll = -(
        baseline_p * math.log(max(1e-9, baseline_p)) +
        (1 - baseline_p) * math.log(max(1e-9, 1 - baseline_p))
    )
    calib = calibration.load()
    calib_note = (f"calibrated (A={calib[0]:.3f}, B={calib[1]:+.3f})"
                  if calib else "uncalibrated — fit with --fit-calibration")
    # "raw" = uncalibrated Skellam; "deployed" = what predict.py actually emits
    # (calibrated + agent). With no calibrator loaded the two columns match.
    print(f"  baseline home win rate : {baseline_p:.3f}")
    print(f"  calibration            : {calib_note}")
    print()
    print(f"  {'metric':<12} {'raw':>9}  {'deployed':>9}  {'baseline':>9}")
    print(f"  {'-'*12} {'-'*9}  {'-'*9}  {'-'*9}")
    print(f"  {'Brier':<12} {brier(rows, 'p_skellam'):>9.4f}  "
          f"{brier(rows, 'p_home'):>9.4f}  {baseline_brier:>9.4f}")
    print(f"  {'Log-loss':<12} {logloss(rows, 'p_skellam'):>9.4f}  "
          f"{logloss(rows, 'p_home'):>9.4f}  {baseline_ll:>9.4f}")
    raw_c, raw_d = accuracy(rows, "p_skellam")
    dep_c, dep_d = accuracy(rows, "p_home")
    # Accuracy baseline: always pick the more common winner.
    base_acc = max(baseline_p, 1 - baseline_p)
    print(f"  {'Accuracy':<12} {raw_c/raw_d if raw_d else 0:>9.4f}  "
          f"{dep_c/dep_d if dep_d else 0:>9.4f}  {base_acc:>9.4f}")
    print()
    print(f"  picked correctly (deployed): {dep_c}/{dep_d} "
          f"({dep_c/dep_d*100:.1f}%)" if dep_d else "  picked correctly: n/a")
    print()
    print(f"  reliability (deployed probabilities)")
    print(f"  {'bucket':<12} {'n':>4}  {'mean p':>7}  {'actual':>7}  {'diff':>7}")
    print(f"  {'-'*12} {'-'*4}  {'-'*7}  {'-'*7}  {'-'*7}")
    for lo, hi, count, mean_p, actual in reliability(rows, "p_home"):
        if count == 0:
            print(f"  {lo:.2f}-{hi:.2f}    {0:>4}      —        —        —")
            continue
        diff = actual - mean_p
        print(f"  {lo:.2f}-{hi:.2f}    {count:>4}    {mean_p:.3f}    {actual:.3f}   {diff:+.3f}")
    print()


def _pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return None
    return cov / math.sqrt(vx * vy)


def print_margin_report(rows, bins=10):
    """Bin games by model win prob and compare the margin implied by that prob
    to the ACTUAL average run margin. Answers: does an X% pick really win by
    the runs the prob implies? The same implied_margin() applies to a de-vigged
    Kalshi % — Kalshi historicals just aren't fetchable for finished games."""
    n = len(rows)
    print()
    print("=" * 72)
    print(f"MARGIN — win prob vs. actual run margin ({n} games)")
    print("=" * 72)
    if not n:
        print("  no games")
        return

    # Correlations against the actual (home-perspective) run margin.
    actual = [r["actual_home"] - r["actual_away"] for r in rows]
    proj = [r["mu_home"] - r["mu_away"] for r in rows]
    r_proj = _pearson(proj, actual)
    print(f"  Pearson r, projected margin vs actual margin : "
          f"{r_proj:+.3f}" if r_proj is not None else "  (n/a)")
    print(f"  implied margins computed at total = 8.5")
    print()
    print(f"  {'prob bin':<12} {'n':>4}  {'mean p':>7}  {'implied':>8}  {'actual':>8}  {'diff':>7}")
    print(f"  {'-'*12} {'-'*4}  {'-'*7}  {'-'*8}  {'-'*8}  {'-'*7}")
    buckets = [[] for _ in range(bins)]
    for r in rows:
        buckets[min(int(r["p_home"] * bins), bins - 1)].append(r)
    for i, b in enumerate(buckets):
        lo, hi = i / bins, (i + 1) / bins
        if not b:
            print(f"  {lo:.2f}-{hi:.2f}    {0:>4}      —         —         —        —")
            continue
        mean_p = sum(x["p_home"] for x in b) / len(b)
        implied = sum(predict.implied_margin(x["p_home"], 8.5) for x in b) / len(b)
        act = sum((x["actual_home"] - x["actual_away"]) for x in b) / len(b)
        print(f"  {lo:.2f}-{hi:.2f}    {len(b):>4}    {mean_p:.3f}   {implied:+8.2f}  {act:+8.2f}  {act-implied:+.2f}")
    print()


def print_totals_report(rows, bins=8):
    """Projected total (μ_home+μ_away) vs ACTUAL total runs: bias, MAE,
    correlation, and a reliability table binned by projected total."""
    n = len(rows)
    print()
    print("=" * 72)
    print(f"TOTALS — projected total vs. actual total runs ({n} games)")
    print("=" * 72)
    if not n:
        print("  no games")
        return
    proj = [r["mu_home"] + r["mu_away"] for r in rows]
    act = [r["actual_home"] + r["actual_away"] for r in rows]
    bias = sum(p - a for p, a in zip(proj, act)) / n          # + => over-projects
    mae = sum(abs(p - a) for p, a in zip(proj, act)) / n
    over_rate = sum(1 for p, a in zip(proj, act) if a > p) / n  # actual exceeded proj
    print(f"  mean projected total : {sum(proj)/n:.2f}")
    print(f"  mean actual total    : {sum(act)/n:.2f}")
    print(f"  bias (proj − actual) : {bias:+.2f}   ({'over' if bias>0 else 'under'}-projects)")
    print(f"  MAE                  : {mae:.2f} runs")
    print(f"  actual > projected   : {over_rate*100:.0f}% of games")
    rp = _pearson(proj, act)
    print(f"  Pearson r            : {rp:+.3f}" if rp is not None else "  Pearson r: n/a")
    print()
    print(f"  {'proj total':<12} {'n':>4}  {'mean proj':>9}  {'mean actual':>11}  {'diff':>7}")
    print(f"  {'-'*12} {'-'*4}  {'-'*9}  {'-'*11}  {'-'*7}")
    # Fixed-width run buckets from 6 to 14.
    edges = [0, 7, 8, 9, 10, 11, 100]
    labels = ["<7", "7-8", "8-9", "9-10", "10-11", "11+"]
    for i in range(len(edges) - 1):
        b = [r for r, p in zip(rows, proj) if edges[i] <= p < edges[i+1]]
        if not b:
            continue
        mp = sum(x["mu_home"] + x["mu_away"] for x in b) / len(b)
        ma = sum(x["actual_home"] + x["actual_away"] for x in b) / len(b)
        print(f"  {labels[i]:<12} {len(b):>4}  {mp:>9.2f}  {ma:>11.2f}  {ma-mp:>+7.2f}")
    print()


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    today = datetime.date.today()
    p.add_argument("--start", default=(today - datetime.timedelta(days=31)).isoformat(),
                   help="YYYY-MM-DD (default: 31 days ago)")
    p.add_argument("--end", default=(today - datetime.timedelta(days=1)).isoformat(),
                   help="YYYY-MM-DD (default: yesterday)")
    p.add_argument("--fit-calibration", action="store_true",
                   help="Fit Platt scaling on these games' raw outputs and save to "
                        "calibration.json (predict.py picks it up automatically). "
                        "Fit and evaluate on disjoint date ranges to avoid overfitting.")
    p.add_argument("--margin", action="store_true",
                   help="Also print a table binning games by win prob and comparing "
                        "the implied run margin to the actual average run margin.")
    p.add_argument("--totals", action="store_true",
                   help="Also print projected-total vs actual-total stats "
                        "(bias, MAE, reliability) to evaluate the over/under model.")
    args = p.parse_args()
    start = datetime.date.fromisoformat(args.start)
    end = datetime.date.fromisoformat(args.end)
    print(f"Backtesting {start.isoformat()} → {end.isoformat()}")
    rows, stats = collect(start, end)
    print_report(rows, stats)
    if args.margin:
        print_margin_report(rows)
    if args.totals:
        print_totals_report(rows)

    if args.fit_calibration:
        if len(rows) < 2:
            print("Not enough games to fit calibration.")
            return
        try:
            a, b = calibration.fit([r["p_skellam"] for r in rows],
                                   [r["home_won"] for r in rows])
        except ValueError as e:
            print(f"Calibration fit failed: {e}")
            return
        calibration.save(a, b, meta={
            "fit_start": start.isoformat(),
            "fit_end": end.isoformat(),
            "n_games": len(rows),
        })
        print(f"Fit calibration on {len(rows)} games: "
              f"A={a:.4f}, B={b:+.4f}  →  {calibration.CALIBRATION_PATH}")
        # Show the in-sample effect of the calibrator we just fit.
        for r in rows:
            r["p_cal"] = calibration.apply(r["p_skellam"])
        print(f"  in-sample Brier : {brier(rows, 'p_skellam'):.4f} (raw) "
              f"→ {brier(rows, 'p_cal'):.4f} (calibrated)")
        print(f"  in-sample LogLs : {logloss(rows, 'p_skellam'):.4f} (raw) "
              f"→ {logloss(rows, 'p_cal'):.4f} (calibrated)")
        print("  NOTE: in-sample numbers flatter the model; re-run backtest on a "
              "different date range to validate.")


if __name__ == "__main__":
    main()
