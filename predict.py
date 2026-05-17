"""MLB slate predictor: ERA + BvP only.

For each scheduled game on a date:
  - Predicted starting lineup = top 9 batters by PA in team's last 14 days
  - Predicted relievers       = top 3 by appearances in opp team's last 14 days
  - Starter expected IP       = season IP / GS
  - Bullpen expected IP       = max(0, 9 - SP_IP)

  runs_vs_SP = (SP_ERA / 9) * SP_IP * (lineup_OPS_vs_SP / 0.715)
  runs_vs_BP = (BP_ERA / 9) * BP_IP * (lineup_OPS_vs_BP / 0.715)
  μ_team     = runs_vs_SP + runs_vs_BP

Lineup OPS vs a pitcher is AB-weighted across the predicted lineup; batters
with zero career AB vs that pitcher are skipped. If the lineup has no AB
history at all, fall back to league OPS (neutral multiplier).

Win prob via Skellam(μ_home, μ_away). Totals via Poisson(μ_home + μ_away).
"""
import os
import sys
import datetime
from collections import Counter

from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src", "clients"))
import mlb_client as mlb
from kalshi_client import KalshiClient

# MLB Stats API team_id → Kalshi team code used in KXMLBGAME tickers.
KALSHI_TEAM_CODE = {
    109: "AZ",  144: "ATL", 110: "BAL", 111: "BOS", 112: "CHC", 145: "CWS",
    113: "CIN", 114: "CLE", 115: "COL", 116: "DET", 117: "HOU", 118: "KC",
    108: "LAA", 119: "LAD", 146: "MIA", 158: "MIL", 142: "MIN", 121: "NYM",
    147: "NYY", 133: "ATH", 143: "PHI", 134: "PIT", 135: "SD",  137: "SF",
    136: "SEA", 138: "STL", 139: "TB",  140: "TEX", 141: "TOR", 120: "WSH",
}

LEAGUE_OPS = 0.715
LEAGUE_ERA = 4.30        # MLB-wide ERA fallback for SP with no recent stats
LEAGUE_BP_ERA = 4.00     # bullpens average slightly lower than starters
LEAGUE_IP_PER_START = 5.3
LINEUP_SIZE = 9
RELIEVERS_PER_TEAM = 3
LOOKBACK_DAYS = 14
LINES = (7.5, 8.5, 9.5, 10.5)


def _date_window(date_str):
    end = datetime.date.fromisoformat(date_str) - datetime.timedelta(days=1)
    start = end - datetime.timedelta(days=LOOKBACK_DAYS - 1)
    return start.isoformat(), end.isoformat()


def _team_recent_finals(team_id, date_str):
    start, end = _date_window(date_str)
    games = mlb.get_team_schedule(team_id, start, end)
    return [g for g in games if g["status"] == "Final"]


def predict_lineup(team_id, date_str):
    """Top-LINEUP_SIZE batters by appearances in team's batting order over last 14d."""
    counter = Counter()
    for g in _team_recent_finals(team_id, date_str):
        box = mlb.get_boxscore(g["game_pk"])
        for side in ("home", "away"):
            t = box.get("teams", {}).get(side, {})
            if t.get("team", {}).get("id") != team_id:
                continue
            for pid in t.get("battingOrder", []) or []:
                counter[int(pid)] += 1
    return [pid for pid, _ in counter.most_common(LINEUP_SIZE)]


def predict_relievers(team_id, date_str):
    """Top-RELIEVERS_PER_TEAM relievers by appearances in last 14d.

    A pitcher is counted as a reliever for a game if they appeared and were
    NOT first in the team's pitcher list (the starter).
    """
    counter = Counter()
    for g in _team_recent_finals(team_id, date_str):
        box = mlb.get_boxscore(g["game_pk"])
        for side in ("home", "away"):
            t = box.get("teams", {}).get(side, {})
            if t.get("team", {}).get("id") != team_id:
                continue
            pitchers = t.get("pitchers", []) or []
            for pid in pitchers[1:]:
                counter[int(pid)] += 1
    return [(pid, n) for pid, n in counter.most_common(RELIEVERS_PER_TEAM)]


def lineup_ops_vs(batter_ids, pitcher_id):
    """AB-weighted lineup OPS vs a pitcher. Returns (ops, total_ab)."""
    if not pitcher_id:
        return LEAGUE_OPS, 0
    weighted_sum = 0.0
    total_ab = 0
    for bid in batter_ids:
        line = mlb.get_bvp(bid, pitcher_id)
        if line["ab"] > 0 and line["ops"] is not None:
            weighted_sum += line["ops"] * line["ab"]
            total_ab += line["ab"]
    if total_ab == 0:
        return LEAGUE_OPS, 0
    return weighted_sum / total_ab, total_ab


def bullpen_era_and_ops(reliever_appearances, batter_ids, season):
    """Appearance-weighted bullpen ERA, and AB-weighted lineup OPS vs that pen.

    reliever_appearances: [(pitcher_id, appearance_count), ...]
    For ERA, individual relievers fall back to prior season if current is empty;
    if no season has data, that reliever contributes LEAGUE_BP_ERA.
    """
    if not reliever_appearances:
        return LEAGUE_BP_ERA, LEAGUE_OPS, 0
    weighted_era_num = 0.0
    era_w = 0
    weighted_ops_num = 0.0
    total_ab = 0
    for pid, appearances in reliever_appearances:
        line, _ = mlb.get_pitcher_season_with_fallback(pid, season)
        era = _to_float(line.get("era"))
        if era is None:
            era = LEAGUE_BP_ERA
        weighted_era_num += era * appearances
        era_w += appearances
        for bid in batter_ids:
            bvp = mlb.get_bvp(bid, pid)
            if bvp["ab"] > 0 and bvp["ops"] is not None:
                weighted_ops_num += bvp["ops"] * bvp["ab"] * appearances
                total_ab += bvp["ab"] * appearances
    bp_era = (weighted_era_num / era_w) if era_w else LEAGUE_BP_ERA
    bp_ops = (weighted_ops_num / total_ab) if total_ab else LEAGUE_OPS
    return bp_era, bp_ops, total_ab


def _ip_to_true(ip_value):
    """MLB API returns IP as X.Y where Y is thirds (.1=1/3, .2=2/3)."""
    if ip_value is None:
        return None
    s = str(ip_value)
    if "." in s:
        whole, frac = s.split(".")
        try:
            return int(whole) + int(frac) / 3.0
        except ValueError:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def _starter_ip_per_start(season_line):
    try:
        gs = int(season_line.get("gamesStarted") or 0)
    except (TypeError, ValueError):
        return None
    ip = _ip_to_true(season_line.get("inningsPitched"))
    if not gs or not ip:
        return None
    return ip / gs


def _to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def compute_team_runs(*, batter_ids, opp_starter_id, opp_relievers, season):
    """Returns dict with μ broken into SP and BP components, plus diagnostics."""
    sp_season, sp_season_used = (
        mlb.get_pitcher_season_with_fallback(opp_starter_id, season)
        if opp_starter_id else ({}, None)
    )
    sp_era = _to_float(sp_season.get("era"))
    sp_ip = _starter_ip_per_start(sp_season)
    sp_era_fallback = sp_era is None
    sp_ip_fallback = sp_ip is None
    if sp_era is None:
        sp_era = LEAGUE_ERA
    if sp_ip is None:
        sp_ip = LEAGUE_IP_PER_START

    sp_ops, sp_ab = lineup_ops_vs(batter_ids, opp_starter_id)
    bp_era, bp_ops, bp_ab = bullpen_era_and_ops(opp_relievers, batter_ids, season)

    sp_factor = sp_ops / LEAGUE_OPS
    bp_factor = bp_ops / LEAGUE_OPS

    runs_vs_sp = (sp_era / 9.0) * sp_ip * sp_factor
    bp_ip = max(0.0, 9.0 - sp_ip)
    runs_vs_bp = (bp_era / 9.0) * bp_ip * bp_factor

    return {
        "mu": runs_vs_sp + runs_vs_bp,
        "sp_era": sp_era, "sp_ip": sp_ip, "sp_ops": sp_ops, "sp_ab": sp_ab,
        "sp_season_used": sp_season_used,
        "sp_era_fallback": sp_era_fallback,
        "sp_ip_fallback": sp_ip_fallback,
        "runs_vs_sp": runs_vs_sp,
        "bp_era": bp_era, "bp_ip": bp_ip, "bp_ops": bp_ops, "bp_ab": bp_ab,
        "runs_vs_bp": runs_vs_bp,
    }


def predict_game(g, season):
    home_lineup = predict_lineup(g["home_team_id"], g["date"])
    away_lineup = predict_lineup(g["away_team_id"], g["date"])
    home_pen = predict_relievers(g["home_team_id"], g["date"])
    away_pen = predict_relievers(g["away_team_id"], g["date"])

    home = compute_team_runs(
        batter_ids=home_lineup,
        opp_starter_id=g["away_starter_id"],
        opp_relievers=away_pen,
        season=season,
    )
    away = compute_team_runs(
        batter_ids=away_lineup,
        opp_starter_id=g["home_starter_id"],
        opp_relievers=home_pen,
        season=season,
    )

    mu_home, mu_away = home["mu"], away["mu"]
    total_mu = mu_home + mu_away
    p_home_win = 1.0 - float(stats.skellam.cdf(0, mu_home, mu_away)) if mu_home and mu_away else None
    p_over = {N: 1.0 - float(stats.poisson.cdf(int(N), total_mu)) for N in LINES} if total_mu else {}

    return {
        "game": g,
        "home": home, "away": away,
        "mu_home": mu_home, "mu_away": mu_away, "total_mu": total_mu,
        "p_home_win": p_home_win, "p_over": p_over,
    }


def _fmt_pct(p):
    return "  —  " if p is None else f"{p*100:5.1f}%"


def print_game(r):
    g = r["game"]

    def _ask(m):
        v = (m or {}).get("yes_ask_dollars")
        if v is None or v == "":
            return None
        try:
            return round(float(v) * 100)
        except (TypeError, ValueError):
            return None

    km = r.get("kalshi") or {}
    away_ask = _ask(km.get("away"))
    home_ask = _ask(km.get("home"))
    p_home = r["p_home_win"]
    p_away = (1 - p_home) if p_home is not None else None

    def _fmt_ask(a):
        return f"ask {a}¢" if a is not None else "no price"
    def _fmt_p(p):
        return f"{p*100:.1f}%" if p is not None else "—"

    name_w = max(len(g["home_team"]), len(g["away_team"]))

    def _tags(p, ask, is_winner):
        bits = []
        if is_winner:
            bits.append("(winner)")
        if p is not None and ask is not None and (p * 100 - ask) >= 10:
            bits.append("VALUE BET")
        return (" " + " ".join(bits)) if bits else ""

    is_home_winner = p_home is not None and p_home >= 0.5
    away_tag = _tags(p_away, away_ask, not is_home_winner if p_home is not None else False)
    home_tag = _tags(p_home, home_ask, is_home_winner)

    print(f"{g['away_team']} @ {g['home_team']}")
    print(f"  {g['away_team']:<{name_w}}   {_fmt_ask(away_ask):<11}   model {_fmt_p(p_away)}{away_tag}")
    print(f"  {g['home_team']:<{name_w}}   {_fmt_ask(home_ask):<11}   model {_fmt_p(p_home)}{home_tag}")
    print()


def _fetch_kalshi_winner_markets(date):
    """Returns dict (away_code, home_code) → {away_code: market, home_code: market}, or {} on failure."""
    try:
        return KalshiClient().get_mlb_winner_markets(date)
    except Exception as e:
        print(f"  (Kalshi lookup failed: {type(e).__name__}: {e})\n")
        return {}


def _attach_kalshi(r, kalshi_markets):
    g = r["game"]
    away_code = KALSHI_TEAM_CODE.get(g["away_team_id"])
    home_code = KALSHI_TEAM_CODE.get(g["home_team_id"])
    if not (away_code and home_code):
        r["kalshi_status"] = "no team-code mapping"
        return
    markets = kalshi_markets.get((away_code, home_code))
    if not markets:
        r["kalshi_status"] = "no open market for this game"
        return
    r["kalshi"] = {"away": markets.get(away_code), "home": markets.get(home_code)}


def _ask_cents(market):
    v = (market or {}).get("yes_ask_dollars")
    if v is None or v == "":
        return None
    try:
        return round(float(v) * 100)
    except (TypeError, ValueError):
        return None


def _collect_picks(r):
    """Returns [(matchup, team, ask, model_pct, edge_pp), ...] for the two sides of a game.

    Edge is None if no ask. Picks without ask are still returned so they can be sorted last.
    """
    g = r["game"]
    matchup = f"{g['away_team']} @ {g['home_team']}"
    km = r.get("kalshi") or {}
    away_ask = _ask_cents(km.get("away"))
    home_ask = _ask_cents(km.get("home"))
    p_home = r.get("p_home_win")
    if p_home is None:
        return []
    p_away = 1 - p_home
    return [
        (matchup, g["away_team"], away_ask, p_away * 100,
         (p_away * 100 - away_ask) if away_ask is not None else None),
        (matchup, g["home_team"], home_ask, p_home * 100,
         (p_home * 100 - home_ask) if home_ask is not None else None),
    ]


def print_value_ranking(results):
    picks = []
    for r in results:
        picks.extend(_collect_picks(r))
    # Picks with an edge first (sorted desc), then picks with no ask (None edge) last.
    picks_with_edge = [p for p in picks if p[4] is not None]
    picks_no_edge = [p for p in picks if p[4] is None]
    picks_with_edge.sort(key=lambda p: p[4], reverse=True)

    if not picks:
        return

    print("=" * 70)
    print("VALUE RANKING (model % minus ask ¢, best edge first)")
    print("=" * 70)
    name_w = max(len(p[1]) for p in picks)
    for matchup, team, ask, model_pct, edge in picks_with_edge:
        tag = " VALUE BET" if edge >= 10 else ""
        print(f"  {edge:+6.1f}pp   {team:<{name_w}}  ask {ask}¢  model {model_pct:.1f}%   ({matchup}){tag}")
    for matchup, team, ask, model_pct, edge in picks_no_edge:
        print(f"     —     {team:<{name_w}}  no price   model {model_pct:.1f}%   ({matchup})")
    print()


def predict_slate(date=None):
    if date is None:
        date = datetime.date.today().isoformat()
    season = int(date[:4])

    games = mlb.get_schedule(date)
    kalshi_markets = _fetch_kalshi_winner_markets(date)
    print(f"Slate for {date} ({len(games)} games)\n")
    results = []
    for g in games:
        if not g["home_starter_id"] or not g["away_starter_id"]:
            print(f"  {g['away_team']} @ {g['home_team']}: SKIP (no probable starter)\n")
            continue
        try:
            r = predict_game(g, season)
        except Exception as e:
            print(f"  {g['away_team']} @ {g['home_team']}: SKIP ({type(e).__name__}: {e})\n")
            continue
        _attach_kalshi(r, kalshi_markets)
        results.append(r)
        print_game(r)
    print_value_ranking(results)
    return results


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else None
    predict_slate(target)
