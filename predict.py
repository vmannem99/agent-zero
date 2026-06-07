"""MLB slate predictor: pitcher talent (FIP + recent form) + BvP, Statcast-adjusted.

For each scheduled game on a date:
  - Predicted starting lineup = top 9 batters by PA in team's last 14 days
  - Predicted relievers       = top 3 by appearances in opp team's last 14 days
  - Starter expected IP       = season IP / GS
  - Bullpen expected IP       = max(0, 9 - SP_IP)

  runs_vs_SP = (SP_RATE / 9) * SP_IP * (lineup_OPS_vs_SP / 0.715)
  runs_vs_BP = (BP_RATE / 9) * BP_IP * (lineup_OPS_vs_BP / 0.715)
  μ_team     = runs_vs_SP + runs_vs_BP

Pitcher RATE (#2) is no longer raw ERA. It blends FIP (component ERA from
HR/BB/HBP/K, less luck-driven than ERA) with ERA, then blends that season number
with the same metric over the pitcher's last few starts (recent form, computed
point-in-time from the game log). Starters get recent form; the bullpen uses
season only. See pitcher_talent_rate().

Statcast (#4): each batter's offensive baseline and each pitcher's rate are
multiplied by a clamped est_woba/woba luck factor from Baseball Savant — strips
the over/under-performance that raw OPS and FIP can't see. See savant_client.

Lineup OPS vs a pitcher is the mean across the predicted lineup of each
batter's expected OPS, where that per-batter number is the career BvP OPS
shrunk toward the batter's platoon-split OPS (vs the pitcher's throwing hand)
by BVP_PRIOR_AB at-bats of prior. So a batter with little/no head-to-head
history leans on his vs-LHP/vs-RHP split, and one with a deep BvP sample leans
on the matchup. The split falls back to overall season OPS when unavailable,
then to league OPS.

Win prob via Skellam(μ_home, μ_away). Totals via Poisson(μ_home + μ_away).
"""
import argparse
import json
import os
import sys
import datetime
from collections import Counter

from scipy import stats, optimize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src", "clients"))
import mlb_client as mlb
import savant_client as savant
from kalshi_client import KalshiClient
from agent import agent_adjust, apply_delta
import calibration

# MLB Stats API team_id → Kalshi team code used in KXMLBGAME tickers.
KALSHI_TEAM_CODE = {
    109: "AZ",  144: "ATL", 110: "BAL", 111: "BOS", 112: "CHC", 145: "CWS",
    113: "CIN", 114: "CLE", 115: "COL", 116: "DET", 117: "HOU", 118: "KC",
    108: "LAA", 119: "LAD", 146: "MIA", 158: "MIL", 142: "MIN", 121: "NYM",
    147: "NYY", 133: "ATH", 143: "PHI", 134: "PIT", 135: "SD",  137: "SF",
    136: "SEA", 138: "STL", 139: "TB",  140: "TEX", 141: "TOR", 120: "WSH",
}

# Per-stadium run multiplier applied to BOTH teams' expected runs in a game.
# Keyed by HOME team_id (the park they play in). ~1.0 is neutral; >1 inflates
# offense (Coors), <1 suppresses it (Oracle, T-Mobile). Approximate recent
# (multi-year) run park factors — tune against the backtest. Unlisted parks
# and neutral-site games default to 1.0. NOTE: neutral-site games (London,
# Field of Dreams, A's in Sacramento) use the home team's factor, which is a
# minor inaccuracy for those rare games.
PARK_FACTORS = {
    115: 1.12,  # COL Coors Field
    113: 1.08,  # CIN Great American Ball Park
    111: 1.07,  # BOS Fenway Park
    109: 1.03,  # AZ  Chase Field
    143: 1.03,  # PHI Citizens Bank Park
    147: 1.02,  # NYY Yankee Stadium
    141: 1.02,  # TOR Rogers Centre
    133: 1.02,  # ATH (Sutter Health Park, Sacramento) — hitter-friendly, uncertain
    112: 1.01,  # CHC Wrigley Field
    145: 1.01,  # CWS Rate Field
    117: 1.01,  # HOU Daikin Park (Minute Maid)
    140: 1.01,  # TEX Globe Life Field
    144: 1.00,  # ATL Truist Park
    110: 1.00,  # BAL Camden Yards
    118: 1.00,  # KC  Kauffman Stadium
    108: 1.00,  # LAA Angel Stadium
    158: 1.00,  # MIL American Family Field
    142: 1.00,  # MIN Target Field
    120: 1.00,  # WSH Nationals Park
    114: 0.98,  # CLE Progressive Field
    119: 0.98,  # LAD Dodger Stadium
    134: 0.98,  # PIT PNC Park
    116: 0.97,  # DET Comerica Park
    146: 0.97,  # MIA loanDepot park
    121: 0.97,  # NYM Citi Field
    138: 0.97,  # STL Busch Stadium
    139: 0.96,  # TB  Tropicana Field
    135: 0.95,  # SD  Petco Park
    136: 0.94,  # SEA T-Mobile Park
    137: 0.93,  # SF  Oracle Park
}


def park_factor(home_team_id):
    """Run multiplier for the home team's park; 1.0 if unknown."""
    return PARK_FACTORS.get(home_team_id, 1.0)

LEAGUE_OPS = 0.715
LEAGUE_ERA = 4.30        # MLB-wide ERA fallback for SP with no recent stats
LEAGUE_BP_ERA = 4.00     # bullpens average slightly lower than starters
LEAGUE_IP_PER_START = 5.3
LINEUP_SIZE = 9
RELIEVERS_PER_TEAM = 3
LOOKBACK_DAYS = 14
# Career BvP is noisy on small samples, so each batter's BvP OPS is shrunk
# toward their platoon-split OPS (vs the starter's hand) by this many at-bats
# of prior. A batter needs BVP_PRIOR_AB head-to-head ABs for half-weight on BvP.
BVP_PRIOR_AB = 20
LINES = (7.5, 8.5, 9.5, 10.5)

# --- #2 Pitcher talent: component ERA (FIP) + recent form ---
# FIP = (13·HR + 3·(BB+HBP) − 2·K) / IP + FIP_CONSTANT. The constant lifts FIP
# onto the ERA run scale (league FIP ≈ league ERA); ~3.15 is typical for modern
# MLB. A pitcher's season rate blends FIP with ERA (FIP_WEIGHT toward FIP);
# starters then blend that with the same metric over their last few starts.
# Set FIP_WEIGHT=0 to recover raw ERA, RECENT_FORM_WEIGHT=0 to drop recent form.
FIP_CONSTANT = 3.15
FIP_WEIGHT = 0.5            # season rate = FIP_WEIGHT·FIP + (1−FIP_WEIGHT)·ERA
RECENT_FORM_STARTS = 5      # how many recent starts define "recent form"
RECENT_FORM_WEIGHT = 0.35   # rate = (1−w)·season + w·recent  (0 disables)
MIN_RECENT_IP = 10.0        # need this many recent IP before trusting recent form

# --- #4 Statcast luck correction (est_woba / woba from Baseball Savant) ---
# The clamped factor is interpolated toward 1.0 by these weights, so 0 disables
# the signal and 1 applies it in full. Batter factor scales his OPS baseline;
# pitcher factor scales his run rate (both for SP and each reliever).
STATCAST_BATTER_WEIGHT = 1.0
STATCAST_PITCHER_WEIGHT = 1.0

# --- Recommended play sizing ---
UNIT_SIZE_DOLLARS = 150.0  # what 1 unit means in $; edit to your bankroll
# Edge is measured in RUNS: our projected run margin for a side minus the run
# margin the de-vigged Kalshi price implies. Bigger run edge → more units. The
# last entry's threshold (0.3) is the minimum run edge required to bet at all.
RUN_EDGE_LADDER = [
    (2.5, 4),   # ≥2.5 run edge → 4u
    (2.0, 3),   # ≥2.0 → 3u
    (1.5, 2),   # ≥1.5 → 2u
    (1.0, 1),   # ≥1.0 (minimum to bet) → 1u
]
MIN_RUN_EDGE = RUN_EDGE_LADDER[-1][0]

# Totals (over/under) sizing, in RUNS: our projected total minus the market's
# implied total. Separate ladder so it's tunable independently of moneylines.
TOTAL_EDGE_LADDER = [
    (2.5, 4),
    (2.0, 3),
    (1.5, 2),
    (1.0, 1),   # minimum total-run edge to bet
]
MIN_TOTAL_EDGE = TOTAL_EDGE_LADDER[-1][0]

# --log writes one JSON file of the day's predictions here for later review.
LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")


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


def _batter_prior_ops(batter_id, pitcher_id, season):
    """Baseline OPS to shrink BvP toward: the batter's OPS vs the pitcher's
    throwing hand (platoon split), since splits are large and systematic.
    Falls back to overall season OPS when the split is unavailable (no PA vs
    that hand yet, or unknown pitcher hand), then None.

    The chosen baseline is scaled by the batter's Statcast luck factor (#4) so a
    hitter whose results outran his contact quality is regressed toward what he
    actually earned. BvP itself (small head-to-head sample) is left untouched —
    only this talent prior is de-lucked."""
    hand = mlb.get_pitcher_hand(pitcher_id) if pitcher_id else None
    base = None
    if hand:
        split, _ = mlb.get_batter_split_with_fallback(batter_id, season, hand)
        if split.get("ops") is not None:
            base = split["ops"]
    if base is None:
        season_line, _ = mlb.get_batter_season_with_fallback(batter_id, season)
        base = season_line.get("ops")
    if base is None:
        return None
    return base * _statcast_batter_mult(batter_id, season)


def _batter_ops_vs(batter_id, pitcher_id, season):
    """One batter's expected OPS vs a pitcher.

    Career BvP OPS shrunk toward the batter's platoon-split OPS (vs the
    pitcher's hand) by BVP_PRIOR_AB at-bats of prior:
      (bvp_ops*bvp_ab + prior_ops*K) / (bvp_ab + K).
    Falls back to whichever signal exists. Returns (ops, bvp_ab); ops is
    None only if the batter has neither BvP nor a prior line.
    """
    bvp = mlb.get_bvp(batter_id, pitcher_id) if pitcher_id else {"ab": 0, "ops": None}
    bvp_ab, bvp_ops = bvp["ab"], bvp["ops"]
    prior_ops = _batter_prior_ops(batter_id, pitcher_id, season)

    if prior_ops is None:
        return (bvp_ops, bvp_ab) if bvp_ops is not None else (None, 0)
    if not bvp_ops or bvp_ab == 0:
        return prior_ops, 0
    blended = (bvp_ops * bvp_ab + prior_ops * BVP_PRIOR_AB) / (bvp_ab + BVP_PRIOR_AB)
    return blended, bvp_ab


def lineup_ops_vs(batter_ids, pitcher_id, season):
    """Lineup OPS vs a pitcher: mean of each batter's BvP blended with their
    platoon split. Batters with no data at all fall back to league OPS.
    Returns (ops, total_bvp_ab) — total_bvp_ab is a diagnostic of how much
    head-to-head history backed the estimate.
    """
    if not batter_ids:
        return LEAGUE_OPS, 0
    ops_sum = 0.0
    total_ab = 0
    for bid in batter_ids:
        ops, ab = _batter_ops_vs(bid, pitcher_id, season)
        ops_sum += ops if ops is not None else LEAGUE_OPS
        total_ab += ab
    return ops_sum / len(batter_ids), total_ab


def bullpen_era_and_ops(reliever_appearances, batter_ids, season):
    """Appearance-weighted bullpen run RATE, and AB-weighted lineup OPS vs pen.

    reliever_appearances: [(pitcher_id, appearance_count), ...]
    Each reliever's rate is the FIP/ERA blend (season only — no recent form for
    the pen) times his Statcast luck factor. Relievers fall back to prior season
    if current is empty; if no season has data, they contribute LEAGUE_BP_ERA.
    """
    if not reliever_appearances:
        return LEAGUE_BP_ERA, LEAGUE_OPS, 0
    weighted_era_num = 0.0
    era_w = 0
    weighted_ops_num = 0.0
    ops_w = 0
    total_ab = 0
    for pid, appearances in reliever_appearances:
        line, _ = mlb.get_pitcher_season_with_fallback(pid, season)
        rate = _season_rate(line)
        if rate is None:
            rate = LEAGUE_BP_ERA
        rate *= _statcast_pitcher_mult(pid, season)
        weighted_era_num += rate * appearances
        era_w += appearances
        # Appearance-weight each reliever's lineup OPS (BvP blended w/ the
        # batters' split vs THIS reliever's hand).
        pen_ops, ab = lineup_ops_vs(batter_ids, pid, season)
        weighted_ops_num += pen_ops * appearances
        ops_w += appearances
        total_ab += ab
    bp_era = (weighted_era_num / era_w) if era_w else LEAGUE_BP_ERA
    bp_ops = (weighted_ops_num / ops_w) if ops_w else LEAGUE_OPS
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


def _statcast_batter_mult(batter_id, season):
    """Clamped est_woba/woba luck factor for a hitter, interpolated toward 1.0
    by STATCAST_BATTER_WEIGHT. Multiplies his OPS baseline. 1.0 = no change."""
    if STATCAST_BATTER_WEIGHT <= 0 or not batter_id:
        return 1.0
    f = savant.batter_xwoba_factor(batter_id, season)
    return 1.0 + STATCAST_BATTER_WEIGHT * (f - 1.0)


def _statcast_pitcher_mult(pitcher_id, season):
    """Clamped est_woba/woba-allowed luck factor for a pitcher, interpolated
    toward 1.0 by STATCAST_PITCHER_WEIGHT. Multiplies his run rate. 1.0 = no
    change; <1 regresses a lucky-against line up... (see savant_client)."""
    if STATCAST_PITCHER_WEIGHT <= 0 or not pitcher_id:
        return 1.0
    f = savant.pitcher_xwoba_factor(pitcher_id, season)
    return 1.0 + STATCAST_PITCHER_WEIGHT * (f - 1.0)


def _fip(hr, bb, hbp, k, ip):
    """Fielding-Independent Pitching on the ERA scale, or None if no IP."""
    if not ip or ip <= 0:
        return None
    return (13 * hr + 3 * (bb + hbp) - 2 * k) / ip + FIP_CONSTANT


def _blend_fip_era(fip, era):
    """FIP_WEIGHT toward FIP; whichever exists if only one does; None if neither."""
    if fip is None:
        return era
    if era is None:
        return fip
    return FIP_WEIGHT * fip + (1 - FIP_WEIGHT) * era


def _season_rate(season_line):
    """Blended FIP/ERA run rate from a season pitching line, or None."""
    if not season_line:
        return None

    def _i(key):
        try:
            return int(season_line.get(key, 0) or 0)
        except (TypeError, ValueError):
            return 0

    ip = _ip_to_true(season_line.get("inningsPitched"))
    fip = _fip(_i("homeRuns"), _i("baseOnBalls"), _i("hitByPitch"),
               _i("strikeOuts"), ip)
    return _blend_fip_era(fip, _to_float(season_line.get("era")))


def _recent_rate(pitcher_id, season, before_date):
    """Blended FIP/ERA over the pitcher's last RECENT_FORM_STARTS starts before
    `before_date` (point-in-time). None if too few recent innings."""
    log = mlb.get_pitcher_gamelog(pitcher_id, season, before_date=before_date)
    if not log:
        return None
    recent = log[-RECENT_FORM_STARTS:]
    ip = sum(g["ip"] for g in recent)
    if ip < MIN_RECENT_IP:
        return None
    fip = _fip(sum(g["hr"] for g in recent), sum(g["bb"] for g in recent),
               sum(g["hbp"] for g in recent), sum(g["k"] for g in recent), ip)
    era = 9.0 * sum(g["er"] for g in recent) / ip
    return _blend_fip_era(fip, era)


def pitcher_talent_rate(pitcher_id, season_line, season, before_date=None,
                        use_recent=True):
    """Run rate (ERA scale) for a pitcher: season FIP/ERA blend, optionally
    nudged toward recent-form FIP/ERA. None if the season line has no usable
    rate (caller substitutes a league fallback)."""
    rate = _season_rate(season_line)
    if rate is None:
        return None
    if use_recent and before_date and pitcher_id and RECENT_FORM_WEIGHT > 0:
        recent = _recent_rate(pitcher_id, season, before_date)
        if recent is not None:
            rate = (1 - RECENT_FORM_WEIGHT) * rate + RECENT_FORM_WEIGHT * recent
    return rate


def compute_team_runs(*, batter_ids, opp_starter_id, opp_relievers, season, date=None):
    """Returns dict with μ broken into SP and BP components, plus diagnostics."""
    sp_season, sp_season_used = (
        mlb.get_pitcher_season_with_fallback(opp_starter_id, season)
        if opp_starter_id else ({}, None)
    )
    # Starter run rate = FIP/ERA blend, nudged by recent form (point-in-time as
    # of the game date), then scaled by the starter's Statcast luck factor.
    sp_rate = pitcher_talent_rate(opp_starter_id, sp_season, season,
                                  before_date=date, use_recent=True)
    sp_ip = _starter_ip_per_start(sp_season)
    sp_era_fallback = sp_rate is None
    sp_ip_fallback = sp_ip is None
    if sp_rate is None:
        sp_rate = LEAGUE_ERA
    if sp_ip is None:
        sp_ip = LEAGUE_IP_PER_START
    sp_rate *= _statcast_pitcher_mult(opp_starter_id, season)

    sp_ops, sp_ab = lineup_ops_vs(batter_ids, opp_starter_id, season)
    bp_era, bp_ops, bp_ab = bullpen_era_and_ops(opp_relievers, batter_ids, season)

    sp_factor = sp_ops / LEAGUE_OPS
    bp_factor = bp_ops / LEAGUE_OPS

    runs_vs_sp = (sp_rate / 9.0) * sp_ip * sp_factor
    bp_ip = max(0.0, 9.0 - sp_ip)
    runs_vs_bp = (bp_era / 9.0) * bp_ip * bp_factor

    return {
        "mu": runs_vs_sp + runs_vs_bp,
        # "sp_era"/"bp_era" now hold the blended, Statcast-adjusted run RATE
        # (kept under the old keys so logging/review keep working).
        "sp_era": sp_rate, "sp_ip": sp_ip, "sp_ops": sp_ops, "sp_ab": sp_ab,
        "sp_season_used": sp_season_used,
        "sp_era_fallback": sp_era_fallback,
        "sp_ip_fallback": sp_ip_fallback,
        "runs_vs_sp": runs_vs_sp,
        "bp_era": bp_era, "bp_ip": bp_ip, "bp_ops": bp_ops, "bp_ab": bp_ab,
        "runs_vs_bp": runs_vs_bp,
    }


def _skellam_home_win(mu_home, mu_away):
    """P(home wins), conditioned on a decided game.

    The Skellam pmf puts real mass on an exact tie (run diff = 0), but MLB
    games don't end tied (extra innings). Rather than dump that tie mass onto
    one side, we condition on the game being decided: renormalize by the two
    outright-win probabilities. This naturally gives the stronger team a bit
    more of the tie mass. Returns None if μ is missing.
    """
    if not mu_home or not mu_away:
        return None
    p_home = 1.0 - float(stats.skellam.cdf(0, mu_home, mu_away))   # P(diff >= 1)
    p_away = float(stats.skellam.cdf(-1, mu_home, mu_away))        # P(diff <= -1)
    decided = p_home + p_away
    if decided <= 0:
        return None
    return p_home / decided


def devig(p_team, p_opp):
    """Normalize two raw implied probabilities (e.g. Kalshi asks as fractions)
    so they sum to 1, removing the bid/ask spread. Returns the team's fair
    probability, or None if both sides are missing."""
    if p_team is None or p_opp is None:
        return None
    s = p_team + p_opp
    return (p_team / s) if s > 0 else None


def implied_margin(p, total=8.5):
    """Run margin implied by a win probability under the Skellam model.

    Inverts `_skellam_home_win`: for a fixed game total, finds the margin d
    (favored team's expected runs minus the other's) that yields win prob p.
    Symmetric about 0.5 (p<0.5 → negative margin). `total` matters because run
    margins scale with √total — same prob implies a bigger margin in a
    high-scoring game. Use a game's projected total for precision, else ~8.5.
    """
    if p is None:
        return None
    if abs(p - 0.5) < 1e-9:
        return 0.0
    if p < 0.5:
        return -implied_margin(1.0 - p, total)
    hi = total * 0.98  # d → total drives the underdog's μ → 0 (prob → 1)
    f = lambda d: _skellam_home_win((total + d) / 2.0, (total - d) / 2.0) - p
    if f(hi) < 0:      # p so extreme even a near-shutout can't reach it
        return hi
    return float(optimize.brentq(f, 0.0, hi))


def run_edge(r, side):
    """Run-margin edge for betting `side` ('home' or 'away').

    = our projected run margin for that side − the margin the de-vigged Kalshi
    price implies (both at the game's projected total, so they're comparable).
    Positive means our model expects that side to win by more runs than the
    market is pricing. Exactly one side is positive per game (they're negatives
    of each other). Returns None if either Kalshi ask is missing.
    """
    km = r.get("kalshi") or {}
    home_ask = _ask_cents(km.get("home"))
    away_ask = _ask_cents(km.get("away"))
    if not (home_ask and away_ask) or r.get("p_home_win") is None:
        return None
    total = r.get("total_mu") or 8.5
    fair_home = devig(home_ask / 100.0, away_ask / 100.0)
    kalshi_margin_home = implied_margin(fair_home, total)
    edge_home = (r["mu_home"] - r["mu_away"]) - kalshi_margin_home
    return edge_home if side == "home" else -edge_home


def _price_cents(m, field):
    """Read a Kalshi `<field>_dollars` price as integer cents, or None."""
    v = (m or {}).get(field + "_dollars")
    if v in (None, ""):
        return None
    try:
        return round(float(v) * 100)
    except (TypeError, ValueError):
        return None


def _over_prob(m):
    """Market-implied P(Over) for a totals market = YES mid price, or None."""
    b, a = _price_cents(m, "yes_bid"), _price_cents(m, "yes_ask")
    if a is not None and b is not None:
        return (a + b) / 200.0
    if a is not None:
        return a / 100.0
    if b is not None:
        return b / 100.0
    last = _price_cents(m, "last_price")
    return last / 100.0 if last else None


def _market_implied_total(over_markets):
    """Total the market implies = the line where P(Over) crosses 0.5, found by
    interpolating across the posted Over lines. None if it can't be bracketed."""
    pts = sorted((line, _over_prob(m)) for line, m in over_markets.items()
                 if _over_prob(m) is not None)
    for (l1, p1), (l2, p2) in zip(pts, pts[1:]):
        # P(Over) decreases as the line rises; find the 0.5 crossing.
        if (p1 - 0.5) * (p2 - 0.5) <= 0 and p1 != p2:
            return l1 + (p1 - 0.5) / (p1 - p2) * (l2 - l1)
    return None


def total_play(r):
    """Over/under play from the run-edge on the projected total.

    edge = model total (μ_home+μ_away) − market-implied total. Positive → Over.
    Returns {side, line, edge, units, ask, market_total} or None if there's no
    usable Kalshi total market for the game.
    """
    over_markets = r.get("kalshi_total") or {}
    total_mu = r.get("total_mu")
    if not over_markets or not total_mu:
        return None
    market_total = _market_implied_total(over_markets)
    if market_total is None:
        return None
    edge = total_mu - market_total
    side = "over" if edge >= 0 else "under"
    line = min(over_markets, key=lambda L: abs(L - market_total))  # bet the main line
    m = over_markets[line]
    ask = _price_cents(m, "yes_ask") if side == "over" else _price_cents(m, "no_ask")
    return {
        "side": side, "line": line, "edge": abs(edge),
        "units": _units_for_total_edge(abs(edge)),
        "ask": ask, "market_total": market_total,
    }


def predict_game(g, season, use_agent=True):
    home_lineup = predict_lineup(g["home_team_id"], g["date"])
    away_lineup = predict_lineup(g["away_team_id"], g["date"])
    home_pen = predict_relievers(g["home_team_id"], g["date"])
    away_pen = predict_relievers(g["away_team_id"], g["date"])

    home = compute_team_runs(
        batter_ids=home_lineup,
        opp_starter_id=g["away_starter_id"],
        opp_relievers=away_pen,
        season=season,
        date=g["date"],
    )
    away = compute_team_runs(
        batter_ids=away_lineup,
        opp_starter_id=g["home_starter_id"],
        opp_relievers=home_pen,
        season=season,
        date=g["date"],
    )

    # Park scales the run environment for both teams equally (same stadium).
    park = park_factor(g.get("home_team_id"))
    mu_home = home["mu"] * park
    mu_away = away["mu"] * park
    total_mu = mu_home + mu_away
    p_skellam = _skellam_home_win(mu_home, mu_away)
    p_over = {N: 1.0 - float(stats.poisson.cdf(int(N), total_mu)) for N in LINES} if total_mu else {}

    # Calibrate the raw Skellam probability (identity if no calibrator is fit),
    # then let the agent nudge the calibrated value. p_home_win_raw is the
    # pre-agent baseline; p_skellam is the pre-calibration model output.
    p_home_win = calibration.apply(p_skellam)

    result = {
        "game": g,
        "home": home, "away": away,
        "mu_home": mu_home, "mu_away": mu_away, "total_mu": total_mu,
        "park_factor": park,
        "p_home_win": p_home_win, "p_over": p_over,
        "p_home_win_raw": p_home_win,
        "p_skellam": p_skellam,
    }
    if use_agent:
        adj = agent_adjust(result, g)
        result["agent"] = adj
        if p_home_win is not None and adj["delta_logodds"]:
            result["p_home_win"] = apply_delta(p_home_win, adj["delta_logodds"])
    return result


def _fmt_pct(p):
    return "  —  " if p is None else f"{p*100:5.1f}%"


def print_game(r):
    """Per-game mini report: rounded score, model %, Kalshi %, winner, total,
    and the projected winner's edge (model % − Kalshi %)."""
    g = r["game"]
    away, home = g["away_team"], g["home_team"]
    km = r.get("kalshi") or {}
    away_ask = _ask_cents(km.get("away"))   # Kalshi implied % for away (cents == %)
    home_ask = _ask_cents(km.get("home"))   # ... and for home

    p_home = r["p_home_win"]
    print(f"{away} @ {home}")
    if p_home is None:
        print("  (no model prediction)\n")
        return
    p_away = 1 - p_home
    mu_away, mu_home, total_mu = r["mu_away"], r["mu_home"], r["total_mu"]

    name_w = max(len(home), len(away), len("team"))

    def _model(p):
        return f"{p * 100:.1f}%"

    def _kalshi(a):
        return f"{a}%" if a is not None else "—"

    print(f"  {'team':<{name_w}}  {'score':>5}  {'exp':>5}  {'model':>7}  {'kalshi':>7}")
    print(f"  {away:<{name_w}}  {round(mu_away):>5}  {mu_away:>5.1f}  {_model(p_away):>7}  {_kalshi(away_ask):>7}")
    print(f"  {home:<{name_w}}  {round(mu_home):>5}  {mu_home:>5.1f}  {_model(p_home):>7}  {_kalshi(home_ask):>7}")
    print(f"  {'-' * (name_w + 32)}")

    home_wins = p_home >= 0.5
    winner = home if home_wins else away
    print(f"  winner: {winner}      total: {total_mu:.1f}")

    # Run diff (home perspective, + favors home): our projected margin vs the
    # margin the de-vigged Kalshi price implies, both at the game total so the
    # difference between them (the run edge) is the bet signal.
    model_diff = mu_home - mu_away
    edge_home = run_edge(r, "home")
    if edge_home is not None:
        kalshi_diff = model_diff - edge_home   # = market-implied home margin
        print(f"  run diff (home):  model {model_diff:+.1f}   kalshi {kalshi_diff:+.1f}")
        # Bet the side our model favors by more runs than the market.
        bet_side = "home" if edge_home >= 0 else "away"
        bet_team = home if bet_side == "home" else away
        bet_edge = abs(edge_home)
        units = _units_for_run_edge(bet_edge)
        if units:
            print(f"  run edge: +{bet_edge:.1f}r on {bet_team}  → {units}u")
        else:
            print(f"  run edge: +{bet_edge:.1f}r on {bet_team}  (below {MIN_RUN_EDGE}r, no bet)")
    else:
        print(f"  run diff (home):  model {model_diff:+.1f}   kalshi —")

    tp = total_play(r)
    if tp is not None:
        label = f"{tp['side']} {tp['line']:g}"
        if tp["units"]:
            print(f"  total: model {total_mu:.1f} vs mkt {tp['market_total']:.1f}  "
                  f"→ {label} +{tp['edge']:.1f}r  {tp['units']}u")
        else:
            print(f"  total: model {total_mu:.1f} vs mkt {tp['market_total']:.1f}  "
                  f"(+{tp['edge']:.1f}r, below {MIN_TOTAL_EDGE}r)")
    print()


def _fetch_kalshi_winner_markets(date):
    """Returns dict (away_code, home_code) → {away_code: market, home_code: market}, or {} on failure."""
    try:
        return KalshiClient().get_mlb_winner_markets(date)
    except Exception as e:
        print(f"  (Kalshi lookup failed: {type(e).__name__}: {e})\n")
        return {}


def _fetch_kalshi_total_markets(date):
    """Returns dict (away_code, home_code) → {'over': {line: market}}, or {} on failure."""
    try:
        return KalshiClient().get_mlb_total_markets(date)
    except Exception as e:
        print(f"  (Kalshi totals lookup failed: {type(e).__name__}: {e})\n")
        return {}


def _attach_kalshi_total(r, total_markets):
    g = r["game"]
    entry = total_markets.get((KALSHI_TEAM_CODE.get(g["away_team_id"]),
                               KALSHI_TEAM_CODE.get(g["home_team_id"])))
    if entry:
        r["kalshi_total"] = entry.get("over", {})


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
    """Returns a pick dict per side of a game: {matchup, team, side, ask,
    model_pct, run_edge}. run_edge is the run-margin edge (None if no Kalshi
    asks). Returns [] if the game has no model prediction.
    """
    g = r["game"]
    matchup = f"{g['away_team']} @ {g['home_team']}"
    km = r.get("kalshi") or {}
    p_home = r.get("p_home_win")
    if p_home is None:
        return []
    picks = []
    for side, p, team in (("away", 1 - p_home, g["away_team"]),
                          ("home", p_home, g["home_team"])):
        picks.append({
            "matchup": matchup,
            "team": team,
            "side": side,
            "ask": _ask_cents(km.get(side)),
            "model_pct": p * 100,
            "run_edge": run_edge(r, side),
        })
    return picks


def _units_for_run_edge(edge_runs):
    for threshold, units in RUN_EDGE_LADDER:
        if edge_runs >= threshold:
            return units
    return 0


def _units_for_total_edge(edge_runs):
    for threshold, units in TOTAL_EDGE_LADDER:
        if edge_runs >= threshold:
            return units
    return 0


def _fetch_bankroll():
    """Current Kalshi balance in dollars, or None on failure."""
    try:
        bal = KalshiClient().get_balance() or {}
        return bal.get("balance", 0) / 100.0
    except Exception:
        return None


def print_recommended_plays(results):
    # Unified play list: moneyline (run edge) + totals (over/under run edge).
    plays = []  # {label, ask, edge, units}
    for r in results:
        for pk in _collect_picks(r):
            if pk["run_edge"] is None or pk["run_edge"] < MIN_RUN_EDGE or pk["ask"] is None:
                continue
            plays.append({"label": pk["team"], "ask": pk["ask"],
                          "edge": pk["run_edge"], "units": _units_for_run_edge(pk["run_edge"])})
        tp = total_play(r)
        if tp and tp["units"] and tp["ask"]:
            g = r["game"]
            a = KALSHI_TEAM_CODE.get(g.get("away_team_id")) or g["away_team"][:3].upper()
            h = KALSHI_TEAM_CODE.get(g.get("home_team_id")) or g["home_team"][:3].upper()
            plays.append({"label": f"{a}@{h} {tp['side']} {tp['line']:g}", "ask": tp["ask"],
                          "edge": tp["edge"], "units": tp["units"]})
    plays = [p for p in plays if p["units"] > 0]
    plays.sort(key=lambda p: p["edge"], reverse=True)
    if not plays:
        return

    # Dynamic unit size: bankroll / total units = "bet the whole bankroll across plays."
    total_units = sum(p["units"] for p in plays) or 1
    bankroll = _fetch_bankroll()
    if bankroll is not None and bankroll > 0:
        unit_size = bankroll / total_units
        source = f"bankroll ${bankroll:,.2f} ÷ {total_units}u"
    else:
        unit_size = UNIT_SIZE_DOLLARS
        source = "static fallback (no bankroll)"

    print("=" * 92)
    print(f"RECOMMENDED PLAYS — 1 unit = ${unit_size:,.2f}   ({source})   [edge in runs]")
    print("=" * 92)
    name_w = max(len(p["label"]) for p in plays)
    sum_units = 0
    total_cost = 0.0
    total_payout = 0.0
    for p in plays:
        units, ask = p["units"], p["ask"]
        cost = units * unit_size
        payout = cost / (ask / 100.0)        # gross payout if YES wins
        profit = payout - cost               # net winnings if YES wins
        sum_units += units
        total_cost += cost
        total_payout += payout
        print(f"  {p['label']:<{name_w}}   {units}u  cost ${cost:>9,.2f}   "
              f"ask {ask}¢   edge +{p['edge']:>4.1f}r   "
              f"payout ${payout:>10,.2f}  (+${profit:>9,.2f})")
    print(f"  {'TOTAL':<{name_w}}   {sum_units}u  cost ${total_cost:>9,.2f}                              "
          f"payout ${total_payout:>10,.2f}  (+${total_payout - total_cost:>9,.2f})")
    print()


def _log_record(r):
    """Flatten a prediction result into a JSON-serializable dict for logging."""
    g = r["game"]
    km = r.get("kalshi") or {}
    away_ask = _ask_cents(km.get("away"))
    home_ask = _ask_cents(km.get("home"))
    p_home = r.get("p_home_win")
    mu_away, mu_home = r["mu_away"], r["mu_home"]

    def _r(x, n=3):
        return round(x, n) if x is not None else None

    rec = {
        "game_pk": g.get("game_pk"),
        "away_team": g["away_team"],
        "home_team": g["home_team"],
        "away_code": KALSHI_TEAM_CODE.get(g.get("away_team_id")),
        "home_code": KALSHI_TEAM_CODE.get(g.get("home_team_id")),
        "park_factor": r.get("park_factor"),
        "mu_away": _r(mu_away), "mu_home": _r(mu_home),
        "score_away": round(mu_away) if mu_away is not None else None,
        "score_home": round(mu_home) if mu_home is not None else None,
        "total": _r(r.get("total_mu")),
        "p_home_win": _r(p_home, 4),
        "p_away_win": _r(1 - p_home, 4) if p_home is not None else None,
        "kalshi_away_ask": away_ask,
        "kalshi_home_ask": home_ask,
    }
    redge = run_edge(r, "home")
    if redge is not None:
        bet_side = "home" if redge >= 0 else "away"
        rec.update({
            "run_diff_model": _r(mu_home - mu_away),
            "run_diff_kalshi": _r((mu_home - mu_away) - redge),
            "run_edge": _r(abs(redge)),
            "bet_side": bet_side,
            "bet_team": g["home_team"] if bet_side == "home" else g["away_team"],
            "bet_units": _units_for_run_edge(abs(redge)),
        })
    tp = total_play(r)
    if tp is not None:
        rec.update({
            "total_market": _r(tp["market_total"], 2),
            "total_side": tp["side"],
            "total_line": tp["line"],
            "total_edge": _r(tp["edge"]),
            "total_units": tp["units"],
        })
    return rec


def write_log(date, results):
    """Write the day's predictions to logs/predict-<date>.json. Returns the path."""
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"predict-{date}.json")
    payload = {
        "date": date,
        "calibration": calibration.load(),
        "games": [_log_record(r) for r in results],
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


def predict_slate(date=None, use_agent=True, log=False):
    if date is None:
        date = datetime.date.today().isoformat()
    season = int(date[:4])

    games = mlb.get_schedule(date)
    kalshi_markets = _fetch_kalshi_winner_markets(date)
    kalshi_totals = _fetch_kalshi_total_markets(date)
    calib = calibration.load()
    calib_note = f"calibrated (A={calib[0]:.3f}, B={calib[1]:+.3f})" if calib else "uncalibrated"
    print(f"Slate for {date} ({len(games)} games)  [{calib_note}]\n")
    results = []
    for g in games:
        if not g["home_starter_id"] or not g["away_starter_id"]:
            print(f"  {g['away_team']} @ {g['home_team']}: SKIP (no probable starter)\n")
            continue
        try:
            r = predict_game(g, season, use_agent=use_agent)
        except Exception as e:
            print(f"  {g['away_team']} @ {g['home_team']}: SKIP ({type(e).__name__}: {e})\n")
            continue
        _attach_kalshi(r, kalshi_markets)
        _attach_kalshi_total(r, kalshi_totals)
        results.append(r)
        print_game(r)
    print_recommended_plays(results)
    if log:
        path = write_log(date, results)
        print(f"Logged {len(results)} predictions → {path}")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("date", nargs="?", default=None, help="YYYY-MM-DD (default: today)")
    p.add_argument("--no-agent", action="store_true", help="Skip the agentic adjustment layer (deterministic only)")
    p.add_argument("--log", action="store_true",
                   help="Write the day's predictions (runs, scores, probs, Kalshi, run edge) "
                        "to logs/predict-<date>.json")
    args = p.parse_args()
    predict_slate(args.date, use_agent=not args.no_agent, log=args.log)
