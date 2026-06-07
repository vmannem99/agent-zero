"""Baseball Savant (Statcast) expected-stats client.

Pulls season expected_statistics leaderboards (batters and pitchers) and exposes
a single number per player: the ratio of expected wOBA to actual wOBA. That
ratio strips luck from results — a hitter with woba .350 but est_woba .320 got
lucky (factor 0.914, regress down); a pitcher who allowed woba .310 on est_woba
.290 was lucky-against (factor 0.935, regress his rate down).

Used by predict.py to nudge each batter's offensive baseline and each pitcher's
run rate toward what their contact quality actually deserved.

Data source: https://baseballsavant.mlb.com/leaderboard/expected_statistics
The CSV exposes MLBAM `player_id`, matching the ids used everywhere else.

POINT-IN-TIME CAVEAT: the leaderboard is season-to-date as of *now*, so a
backtest of an old date sees end-of-season expected stats — the same mild
optimism the season-ERA path in backtest.py already documents. For going-forward
slates it's correct.

Caching: the parsed leaderboard is memoized in-process. The raw CSV is also
cached on disk under data/cache/; a file older than CACHE_TTL_SECONDS (or for a
past season, ever-fresh) is refetched so a live daily run stays current.
"""
import io
import os
import time

import pandas as pd
import requests

_URL = "https://baseballsavant.mlb.com/leaderboard/expected_statistics"
_HEADERS = {"User-Agent": "Mozilla/5.0 (agent-zero mlb predictor)"}
_CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cache")
CACHE_TTL_SECONDS = 12 * 3600
MIN_PA = 40                # below this many PA, est_woba/woba is too noisy → 1.0
FACTOR_CLAMP = (0.85, 1.15)  # cap the luck correction so one number can't swing μ wildly

# In-process: (kind, season) -> {player_id: factor}
_factor_cache = {}


def _cache_path(kind, season):
    return os.path.join(_CACHE_DIR, f"savant-xstats-{kind}-{season}.csv")


def _fetch_csv(kind, season):
    """Return the leaderboard CSV text for kind in {'batter','pitcher'}, season.

    Reads a fresh-enough on-disk cache if present, else fetches and caches.
    """
    path = _cache_path(kind, season)
    if os.path.exists(path):
        age = time.time() - os.path.getmtime(path)
        if age < CACHE_TTL_SECONDS:
            with open(path, "r") as f:
                return f.read()
    params = {
        "type": kind, "year": season, "position": "", "team": "",
        "filterType": "bip", "min": "10", "csv": "true",
    }
    r = requests.get(_URL, params=params, headers=_HEADERS, timeout=30)
    r.raise_for_status()
    text = r.text
    try:
        os.makedirs(_CACHE_DIR, exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
    except OSError:
        pass  # caching is best-effort; never fail a prediction over it
    return text


def _load_factors(kind, season):
    """Build {player_id: clamped est_woba/woba} for a season, cached in-process.

    Players below MIN_PA, or with a non-positive woba, map to no entry (callers
    fall back to 1.0). Returns {} if the leaderboard can't be fetched/parsed —
    the model then runs exactly as it did before Statcast was added.
    """
    key = (kind, season)
    if key in _factor_cache:
        return _factor_cache[key]
    factors = {}
    try:
        df = pd.read_csv(io.StringIO(_fetch_csv(kind, season)))
        for row in df.itertuples(index=False):
            d = row._asdict()
            pa = d.get("pa") or 0
            woba = d.get("woba")
            est = d.get("est_woba")
            pid = d.get("player_id")
            if pid is None or pa < MIN_PA or not woba or woba <= 0 or est is None:
                continue
            f = est / woba
            factors[int(pid)] = max(FACTOR_CLAMP[0], min(FACTOR_CLAMP[1], f))
    except Exception:
        factors = {}  # any failure → empty map → callers no-op to 1.0
    _factor_cache[key] = factors
    return factors


def batter_xwoba_factor(batter_id, season):
    """est_woba/woba for a hitter (>1 = under-performed, regress his OPS up;
    <1 = got lucky, regress down). 1.0 if unknown / too few PA."""
    if not batter_id:
        return 1.0
    return _load_factors("batter", season).get(int(batter_id), 1.0)


def pitcher_xwoba_factor(pitcher_id, season):
    """est_woba/woba allowed by a pitcher.

    The pitcher's run rate is multiplied by this directly: <1 means he allowed
    weaker contact than his results show (was unlucky / is better than his line)
    so his rate regresses down; >1 means he got lucky and his rate regresses up.
    1.0 if unknown / too few batters faced."""
    if not pitcher_id:
        return 1.0
    return _load_factors("pitcher", season).get(int(pitcher_id), 1.0)
