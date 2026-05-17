"""Thin wrapper around the public MLB Stats API.

Endpoints used:
  /api/v1/schedule          schedule + probable starters for a date
  /api/v1/people/{id}/stats season pitching stats; batter-vs-pitcher splits
  /api/v1/schedule          per-team schedule lookup (for last-N games)
  /api/v1/game/{pk}/boxscore  lineups + pitchers used in a single game

All responses are memoized in-process so a single predict run doesn't
re-fetch the same URL. No on-disk caching.
"""
import datetime
import requests

BASE = "https://statsapi.mlb.com/api/v1"
_session = requests.Session()
_cache = {}


def _get(path, params=None):
    key = (path, tuple(sorted((params or {}).items())))
    if key in _cache:
        return _cache[key]
    r = _session.get(BASE + path, params=params, timeout=15)
    r.raise_for_status()
    data = r.json()
    _cache[key] = data
    return data


def get_schedule(date):
    """Games on a date with probable pitchers hydrated."""
    data = _get("/schedule", {
        "sportId": 1,
        "date": date,
        "hydrate": "probablePitcher",
    })
    out = []
    for d in data.get("dates", []):
        for g in d.get("games", []):
            teams = g.get("teams", {})
            home = teams.get("home", {})
            away = teams.get("away", {})
            out.append({
                "game_pk": g["gamePk"],
                "date": g["gameDate"][:10],
                "start_time": g["gameDate"],
                "venue": g.get("venue", {}).get("name"),
                "home_team_id": home.get("team", {}).get("id"),
                "home_team": home.get("team", {}).get("name"),
                "away_team_id": away.get("team", {}).get("id"),
                "away_team": away.get("team", {}).get("name"),
                "home_starter_id": (home.get("probablePitcher") or {}).get("id"),
                "home_starter_name": (home.get("probablePitcher") or {}).get("fullName"),
                "away_starter_id": (away.get("probablePitcher") or {}).get("id"),
                "away_starter_name": (away.get("probablePitcher") or {}).get("fullName"),
            })
    return out


def get_team_schedule(team_id, start_date, end_date):
    """All games for a team in [start_date, end_date], past or future."""
    data = _get("/schedule", {
        "sportId": 1,
        "teamId": team_id,
        "startDate": start_date,
        "endDate": end_date,
    })
    games = []
    for d in data.get("dates", []):
        for g in d.get("games", []):
            games.append({
                "game_pk": g["gamePk"],
                "date": g["gameDate"][:10],
                "status": g.get("status", {}).get("abstractGameState"),
            })
    return games


def get_boxscore(game_pk):
    """Full boxscore. Contains batting order (battingOrder) and pitchers used."""
    return _get(f"/game/{game_pk}/boxscore")


def get_pitcher_season(pitcher_id, season):
    """Season pitching line: ERA, GS, IP, etc. Returns {} if missing."""
    try:
        data = _get(f"/people/{pitcher_id}/stats", {
            "stats": "season",
            "group": "pitching",
            "season": season,
        })
    except requests.HTTPError:
        return {}
    for s in data.get("stats", []):
        for split in s.get("splits", []):
            return split.get("stat", {}) or {}
    return {}


def get_pitcher_season_with_fallback(pitcher_id, season, max_lookback=3):
    """Walk back up to max_lookback seasons until we find one with a real ERA.

    Returns (stats_dict, season_used). season_used is None if no usable season.
    """
    for s in range(season, season - max_lookback - 1, -1):
        line = get_pitcher_season(pitcher_id, s)
        if line.get("era") is not None:
            return line, s
    return {}, None


def get_bvp(batter_id, pitcher_id):
    """Career batter-vs-pitcher line.

    The `vsPlayer` endpoint returns a `vsPlayerTotal` split with career
    aggregates. Returns {'ab': int, 'ops': float} — ops is None if no AB.
    """
    try:
        data = _get(f"/people/{batter_id}/stats", {
            "stats": "vsPlayer",
            "opposingPlayerId": pitcher_id,
            "group": "hitting",
            "sportId": 1,
        })
    except requests.HTTPError:
        return {"ab": 0, "ops": None}
    for s in data.get("stats", []):
        if s.get("type", {}).get("displayName") != "vsPlayerTotal":
            continue
        for split in s.get("splits", []):
            stat = split.get("stat", {}) or {}
            ab = int(stat.get("atBats", 0) or 0)
            if ab == 0:
                continue
            obp = stat.get("obp")
            slg = stat.get("slg")
            if slg is None:
                continue
            ops = float(slg) + (float(obp) if obp is not None else 0.0)
            return {"ab": ab, "ops": ops}
    return {"ab": 0, "ops": None}
