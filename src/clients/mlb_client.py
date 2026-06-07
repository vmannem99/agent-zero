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
                "status": g.get("status", {}).get("abstractGameState"),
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


def get_pitcher_gamelog(pitcher_id, season, before_date=None):
    """Per-start pitching lines for a season, oldest first.

    Each entry: {date, ip, er, k, bb, hr, hbp} with ip as a true float (thirds
    decoded). Used to compute recent-form FIP/ERA. Pass `before_date`
    (YYYY-MM-DD) to keep it point-in-time correct in backtests — only games
    strictly before that date are returned. Empty list if unavailable.
    """
    if not pitcher_id:
        return []
    try:
        data = _get(f"/people/{pitcher_id}/stats", {
            "stats": "gameLog",
            "group": "pitching",
            "season": season,
        })
    except requests.HTTPError:
        return []
    out = []
    for s in data.get("stats", []):
        for split in s.get("splits", []):
            d = split.get("date")
            if before_date and d and d >= before_date:
                continue
            st = split.get("stat", {}) or {}

            def _i(key):
                try:
                    return int(st.get(key, 0) or 0)
                except (TypeError, ValueError):
                    return 0

            ip = st.get("inningsPitched")
            out.append({
                "date": d,
                "ip": _ip_to_true(ip) or 0.0,
                "er": _i("earnedRuns"),
                "k": _i("strikeOuts"),
                "bb": _i("baseOnBalls"),
                "hr": _i("homeRuns"),
                "hbp": _i("hitByPitch"),
            })
    out.sort(key=lambda x: x["date"] or "")
    return out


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


def get_pitcher_season_with_fallback(pitcher_id, season, max_lookback=3):
    """Walk back up to max_lookback seasons until we find one with a real ERA.

    Returns (stats_dict, season_used). season_used is None if no usable season.
    """
    for s in range(season, season - max_lookback - 1, -1):
        line = get_pitcher_season(pitcher_id, s)
        if line.get("era") is not None:
            return line, s
    return {}, None


def get_batter_season(batter_id, season):
    """Season hitting line. Returns {'ab': int, 'ops': float|None}.

    Uses the API's `ops` field when present, else reconstructs it from
    obp + slg. ops is None if the batter has no usable line that season.
    """
    try:
        data = _get(f"/people/{batter_id}/stats", {
            "stats": "season",
            "group": "hitting",
            "season": season,
        })
    except requests.HTTPError:
        return {"ab": 0, "ops": None}
    for s in data.get("stats", []):
        for split in s.get("splits", []):
            stat = split.get("stat", {}) or {}
            ab = int(stat.get("atBats", 0) or 0)
            ops = stat.get("ops")
            try:
                ops = float(ops) if ops is not None else None
            except (TypeError, ValueError):
                ops = None
            if ops is None:
                obp, slg = stat.get("obp"), stat.get("slg")
                if slg is not None:
                    ops = float(slg) + (float(obp) if obp is not None else 0.0)
            return {"ab": ab, "ops": ops}
    return {"ab": 0, "ops": None}


def get_batter_season_with_fallback(batter_id, season, max_lookback=1):
    """Walk back up to max_lookback seasons until we find a usable OPS line.

    Returns (stats_dict, season_used). season_used is None if nothing usable.
    """
    for s in range(season, season - max_lookback - 1, -1):
        line = get_batter_season(batter_id, s)
        if line.get("ops") is not None and line.get("ab", 0) > 0:
            return line, s
    return {"ab": 0, "ops": None}, None


def get_pitcher_hand(pitcher_id):
    """Pitcher's throwing hand 'L' or 'R', or None if unavailable."""
    if not pitcher_id:
        return None
    try:
        data = _get(f"/people/{pitcher_id}")
    except requests.HTTPError:
        return None
    people = data.get("people") or []
    if not people:
        return None
    return (people[0].get("pitchHand") or {}).get("code")


def get_batter_splits(batter_id, season):
    """Batter OPS split vs LHP/RHP for a season.

    Returns {'L': {'ab': int, 'ops': float|None}, 'R': {...}}; a hand is absent
    if the batter has no split line for it. ops reconstructed from obp+slg if
    the API omits it.
    """
    try:
        data = _get(f"/people/{batter_id}/stats", {
            "stats": "statSplits",
            "group": "hitting",
            "season": season,
            "sitCodes": "vl,vr",
        })
    except requests.HTTPError:
        return {}
    out = {}
    for s in data.get("stats", []):
        for split in s.get("splits", []):
            hand = {"vl": "L", "vr": "R"}.get((split.get("split") or {}).get("code"))
            if hand is None:
                continue
            stat = split.get("stat", {}) or {}
            ab = int(stat.get("atBats", 0) or 0)
            ops = stat.get("ops")
            try:
                ops = float(ops) if ops is not None else None
            except (TypeError, ValueError):
                ops = None
            if ops is None:
                obp, slg = stat.get("obp"), stat.get("slg")
                if slg is not None:
                    ops = float(slg) + (float(obp) if obp is not None else 0.0)
            out[hand] = {"ab": ab, "ops": ops}
    return out


def get_batter_split_with_fallback(batter_id, season, hand, max_lookback=1):
    """Walk back seasons for the batter's OPS line vs `hand` ('L'/'R').

    Returns (line, season_used); line is {'ab':0,'ops':None} if nothing usable.
    """
    for s in range(season, season - max_lookback - 1, -1):
        line = get_batter_splits(batter_id, s).get(hand)
        if line and line.get("ops") is not None and line.get("ab", 0) > 0:
            return line, s
    return {"ab": 0, "ops": None}, None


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
