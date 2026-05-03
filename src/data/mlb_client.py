import requests
import datetime

BASE_URL = "https://statsapi.mlb.com/api/v1"


def _get(endpoint, params=None):
    response = requests.get(BASE_URL + endpoint, params=params)
    response.raise_for_status()
    return response.json()


def get_schedule(date=None):
    """
    Returns today's MLB games with basic metadata.
    date: 'YYYY-MM-DD' string, defaults to today.
    """
    if date is None:
        date = datetime.date.today().strftime("%Y-%m-%d")

    data = _get("/schedule", params={"sportId": 1, "date": date})

    games = []
    for day in data.get("dates", []):
        for game in day.get("games", []):
            games.append({
                "game_pk": game["gamePk"],
                "status": game["status"]["detailedState"],
                "start_time": game["gameDate"],
                "venue": game["venue"]["name"],
                "home_team": game["teams"]["home"]["team"]["name"],
                "home_team_id": game["teams"]["home"]["team"]["id"],
                "away_team": game["teams"]["away"]["team"]["name"],
                "away_team_id": game["teams"]["away"]["team"]["id"],
            })
    return games


def get_lineups(game_pk):
    """
    Returns confirmed starting lineups and probable pitchers for a game.
    Only populated once lineups are official (~60-90 min before first pitch).
    """
    data = _get(f"/game/{game_pk}/boxscore")

    result = {}
    for side in ("home", "away"):
        team = data["teams"][side]
        batting_order = [
            {
                "name": team["players"][f"ID{pid}"]["person"]["fullName"],
                "position": team["players"][f"ID{pid}"]["position"]["abbreviation"],
                "batting_order": team["players"][f"ID{pid}"].get("battingOrder"),
            }
            for pid in team.get("battingOrder", [])
        ]
        pitcher_id = team.get("pitchers", [None])[0]
        pitcher = None
        if pitcher_id:
            p = team["players"].get(f"ID{pitcher_id}", {})
            pitcher = {
                "name": p.get("person", {}).get("fullName"),
                "id": pitcher_id,
            }
        result[side] = {
            "team": team["team"]["name"],
            "batting_order": batting_order,
            "starting_pitcher": pitcher,
        }
    return result


def get_bullpen_usage(team_id, days=3):
    """
    Returns pitchers who appeared in games over the last N days, with pitch counts.
    Useful for detecting bullpen fatigue.
    """
    today = datetime.date.today()
    start = (today - datetime.timedelta(days=days)).strftime("%Y-%m-%d")
    end = today.strftime("%Y-%m-%d")

    data = _get("/schedule", params={
        "sportId": 1,
        "teamId": team_id,
        "startDate": start,
        "endDate": end,
        "hydrate": "linescore",
    })

    game_pks = [
        game["gamePk"]
        for day in data.get("dates", [])
        for game in day.get("games", [])
        if game["status"]["detailedState"] == "Final"
    ]

    usage = {}
    for game_pk in game_pks:
        boxscore = _get(f"/game/{game_pk}/boxscore")
        for side in ("home", "away"):
            team = boxscore["teams"][side]
            if team["team"]["id"] != team_id:
                continue
            for pid in team.get("pitchers", []):
                player = team["players"].get(f"ID{pid}", {})
                name = player.get("person", {}).get("fullName", str(pid))
                stats = player.get("stats", {}).get("pitching", {})
                pitches = stats.get("pitchesThrown", 0)
                if name not in usage:
                    usage[name] = {"appearances": 0, "total_pitches": 0}
                usage[name]["appearances"] += 1
                usage[name]["total_pitches"] += pitches

    return usage


def get_probable_pitchers(date=None):
    """
    Returns probable starters announced by each team (available 1-2 days early).
    Compare against get_lineups() to detect last-minute pitcher changes.
    """
    if date is None:
        date = datetime.date.today().strftime("%Y-%m-%d")

    data = _get("/schedule", params={
        "sportId": 1,
        "date": date,
        "hydrate": "probablePitcher(note)",
    })

    result = []
    for day in data.get("dates", []):
        for game in day.get("games", []):
            probables = {}
            for side in ("home", "away"):
                pitcher = game["teams"][side].get("probablePitcher")
                probables[side] = {
                    "name": pitcher["fullName"] if pitcher else None,
                    "id": pitcher["id"] if pitcher else None,
                }
            result.append({
                "game_pk": game["gamePk"],
                "home_team": game["teams"]["home"]["team"]["name"],
                "away_team": game["teams"]["away"]["team"]["name"],
                "probable_pitchers": probables,
            })
    return result


def detect_pitcher_change(game_pk, probable_pitchers):
    """
    Compares probable pitchers against the official boxscore starters.
    Returns a dict with change flags if a mismatch is detected.
    probable_pitchers: output from get_probable_pitchers() for this game_pk.
    """
    lineups = get_lineups(game_pk)
    changes = {}

    for side in ("home", "away"):
        probable = probable_pitchers.get(side, {})
        official = lineups[side]["starting_pitcher"]

        probable_id = probable.get("id")
        official_id = official.get("id") if official else None

        if probable_id and official_id and probable_id != official_id:
            changes[side] = {
                "changed": True,
                "probable": probable.get("name"),
                "actual": official.get("name") if official else None,
            }
        else:
            changes[side] = {"changed": False}

    return changes


def get_team_recent_stats(team_id, days=14, end_date=None):
    """
    Aggregated team hitting + pitching stats over the last N days.
    Returns dict with 'hitting' and 'pitching' sub-dicts (raw MLB stat fields).
    Key fields: hitting.runs, hitting.gamesPlayed, pitching.earnedRuns, pitching.inningsPitched.
    """
    if end_date is None:
        end_date = datetime.date.today()
    elif isinstance(end_date, str):
        end_date = datetime.date.fromisoformat(end_date)
    start_date = end_date - datetime.timedelta(days=days)

    result = {
        "team_id": team_id,
        "start": start_date.isoformat(),
        "end": end_date.isoformat(),
    }
    for group in ("hitting", "pitching"):
        data = _get(f"/teams/{team_id}/stats", params={
            "stats": "byDateRange",
            "group": group,
            "startDate": start_date.isoformat(),
            "endDate": end_date.isoformat(),
            "season": end_date.year,
        })
        splits = data.get("stats", [{}])[0].get("splits", [])
        result[group] = splits[0].get("stat", {}) if splits else {}

    return result


def get_pitcher_season_stats(player_id, season=None):
    """
    Season-long pitching stats for a starter.
    Key fields: era, whip, strikeOuts, baseOnBalls, homeRuns, inningsPitched, gamesStarted.
    """
    if season is None:
        season = datetime.date.today().year

    data = _get(f"/people/{player_id}/stats", params={
        "stats": "season",
        "group": "pitching",
        "season": season,
    })
    splits = data.get("stats", [{}])[0].get("splits", [])
    return splits[0].get("stat", {}) if splits else {}


def get_pitcher_recent_starts(player_id, n=3, season=None):
    """
    Most recent N starts (gamesStarted > 0) with per-outing pitching line.
    Sorted newest first.
    """
    if season is None:
        season = datetime.date.today().year

    data = _get(f"/people/{player_id}/stats", params={
        "stats": "gameLog",
        "group": "pitching",
        "season": season,
    })
    splits = data.get("stats", [{}])[0].get("splits", [])
    starts = [s for s in splits if s.get("stat", {}).get("gamesStarted", 0) > 0]
    starts.sort(key=lambda s: s.get("date", ""), reverse=True)
    return [
        {
            "date": s.get("date"),
            "opponent": s.get("opponent", {}).get("name"),
            "ip": s.get("stat", {}).get("inningsPitched"),
            "er": s.get("stat", {}).get("earnedRuns"),
            "k": s.get("stat", {}).get("strikeOuts"),
            "bb": s.get("stat", {}).get("baseOnBalls"),
            "hr": s.get("stat", {}).get("homeRuns"),
            "era": s.get("stat", {}).get("era"),
        }
        for s in starts[:n]
    ]


def get_transactions(date=None):
    """
    Returns transactions (injuries, IL moves, call-ups) for a given date.
    Useful for catching late scratches.
    """
    if date is None:
        date = datetime.date.today().strftime("%Y-%m-%d")

    data = _get("/transactions", params={"sportId": 1, "date": date})
    return [
        {
            "type": t.get("typeDesc"),
            "player": t.get("player", {}).get("fullName"),
            "team": t.get("toTeam", t.get("fromTeam", {}) or {}).get("name"),
            "description": t.get("description"),
            "date": t.get("date"),
        }
        for t in data.get("transactions", [])
    ]


if __name__ == "__main__":
    import json

    print("=== Today's Schedule ===")
    games = get_schedule()
    for g in games:
        print(f"  {g['away_team']} @ {g['home_team']} — {g['status']} ({g['start_time']})")

    if games:
        first = games[0]
        print(f"\n=== Probable Pitchers ===")
        probables = get_probable_pitchers()
        for g in probables:
            print(f"  {g['away_team']} @ {g['home_team']}")
            print(f"    Away SP: {g['probable_pitchers']['away']['name'] or 'TBD'}")
            print(f"    Home SP: {g['probable_pitchers']['home']['name'] or 'TBD'}")

        print(f"\n=== Lineups: {first['away_team']} @ {first['home_team']} ===")
        lineups = get_lineups(first["game_pk"])
        for side in ("away", "home"):
            l = lineups[side]
            sp = l["starting_pitcher"]
            print(f"  {l['team']} SP: {sp['name'] if sp else 'TBD'}")
            for p in l["batting_order"]:
                print(f"    {p['batting_order'] or '?'}. {p['name']} ({p['position']})")

        print(f"\n=== Pitcher Change Detection: {first['away_team']} @ {first['home_team']} ===")
        game_probables = next((g["probable_pitchers"] for g in probables if g["game_pk"] == first["game_pk"]), {})
        changes = detect_pitcher_change(first["game_pk"], game_probables)
        for side, info in changes.items():
            if info["changed"]:
                print(f"  *** {side.upper()} PITCHER CHANGE: {info['probable']} → {info['actual']}")
            else:
                print(f"  {side.upper()}: No change")

        print(f"\n=== Bullpen Usage (last 3 days): {first['home_team']} ===")
        usage = get_bullpen_usage(first["home_team_id"])
        for name, stats in usage.items():
            print(f"  {name}: {stats['appearances']} app, {stats['total_pitches']} pitches")
