import requests
import datetime

MLB_BASE = "https://statsapi.mlb.com/api/v1"
UMP_BASE = "https://umpscorecards.com"

_umpire_cache = None


def _load_umpire_data():
    global _umpire_cache
    if _umpire_cache is None:
        resp = requests.get(f"{UMP_BASE}/api/umpires", timeout=10)
        resp.raise_for_status()
        _umpire_cache = {u["umpire"].lower(): u for u in resp.json()["rows"]}
    return _umpire_cache


def get_umpire_assignments(date=None):
    """
    Returns the home plate umpire for each game today via MLB Stats API.
    """
    if date is None:
        date = datetime.date.today().strftime("%Y-%m-%d")

    data = requests.get(f"{MLB_BASE}/schedule", params={
        "sportId": 1,
        "date": date,
        "hydrate": "officials",
    }).json()

    assignments = []
    for day in data.get("dates", []):
        for game in day.get("games", []):
            home_plate_ump = None
            for official in game.get("officials", []):
                if official.get("officialType") == "Home Plate":
                    home_plate_ump = {
                        "name": official["official"]["fullName"],
                        "id": official["official"]["id"],
                    }
                    break
            assignments.append({
                "game_pk": game["gamePk"],
                "home_team": game["teams"]["home"]["team"]["name"],
                "away_team": game["teams"]["away"]["team"]["name"],
                "home_plate_ump": home_plate_ump,
            })
    return assignments


def get_umpire_stats(ump_name):
    """
    Returns career tendency stats for an umpire from umpscorecards.com API.
    """
    data = _load_umpire_data()
    row = data.get(ump_name.lower())

    if not row:
        return {"name": ump_name, "error": "not found"}

    return {
        "name": ump_name,
        "games": row.get("n"),
        "accuracy_pct": row.get("overall_accuracy_wmean"),
        "consistency": row.get("consistency_wmean"),
        "accuracy_above_expected": row.get("accuracy_above_x_wmean"),
        "run_impact_per_game": row.get("total_run_impact_mean"),
        "home_favor": row.get("favor_abs_mean"),
        "weighted_score": row.get("weighted_score"),
    }


def assess_umpire_edge(ump_stats):
    """
    Returns heuristic signals based on umpire tendencies.
    Tight zone = fewer Ks = favors UNDER on strikeout props, slightly favors OVER on runs.
    Wide zone = more Ks = favors OVER on K props, slightly favors UNDER on runs.
    """
    signals = []
    score = 0

    accuracy_above = ump_stats.get("accuracy_above_expected")
    if accuracy_above is not None:
        try:
            val = float(accuracy_above)
            if val > 1.0:
                signals.append(f"Wide zone (+{val:.1f} accuracy above expected) → favors K props, UNDER on runs")
                score -= 0.5
            elif val < -1.0:
                signals.append(f"Tight zone ({val:.1f} accuracy above expected) → fewer Ks, OVER lean on runs")
                score += 0.5
        except (ValueError, TypeError):
            pass

    run_impact = ump_stats.get("run_impact_per_game")
    if run_impact is not None:
        try:
            val = float(run_impact)
            if val > 0.3:
                signals.append(f"High run impact per game (+{val:.2f}) → games tend to go OVER")
                score += 0.5
            elif val < -0.3:
                signals.append(f"Low run impact per game ({val:.2f}) → games tend to go UNDER")
                score -= 0.5
        except (ValueError, TypeError):
            pass

    return {"signals": signals, "score": score}


if __name__ == "__main__":
    print("=== Today's Umpire Assignments ===")
    assignments = get_umpire_assignments()

    if not assignments:
        print("No games today or assignments not yet posted.")
    else:
        for game in assignments:
            ump = game["home_plate_ump"]
            ump_name = ump["name"] if ump else "TBD"
            print(f"\n{game['away_team']} @ {game['home_team']}")
            print(f"  HP Ump: {ump_name}")

            if ump:
                stats = get_umpire_stats(ump_name)
                edge = assess_umpire_edge(stats)
                if stats.get("error"):
                    print(f"  Stats: {stats['error']}")
                else:
                    for key, val in stats.items():
                        if key not in ("name", "url", "error"):
                            print(f"  {key}: {val}")
                for signal in edge["signals"]:
                    print(f"  → {signal}")
