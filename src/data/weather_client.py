import requests
import os
import datetime
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "../../src/clients/.env"))

BASE_URL = "https://api.openweathermap.org/data/2.5"

# MLB ballpark coordinates: (lat, lon)
BALLPARKS = {
    "Yankee Stadium": (40.8296, -73.9262),
    "Fenway Park": (42.3467, -71.0972),
    "Wrigley Field": (41.9484, -87.6553),
    "Dodger Stadium": (34.0739, -118.2400),
    "Oracle Park": (37.7786, -122.3893),
    "Busch Stadium": (38.6226, -90.1928),
    "Camden Yards": (39.2838, -76.6218),
    "Truist Park": (33.8907, -84.4677),
    "Great American Ball Park": (39.0979, -84.5082),
    "American Family Field": (43.0280, -87.9712),
    "Target Field": (44.9817, -93.2781),
    "Coors Field": (39.7559, -104.9942),
    "Chase Field": (33.4453, -112.0667),
    "Petco Park": (32.7076, -117.1570),
    "T-Mobile Park": (47.5914, -122.3325),
    "Globe Life Field": (32.7473, -97.0832),
    "Minute Maid Park": (29.7572, -95.3555),
    "Angel Stadium": (33.8003, -117.8827),
    "Oakland Coliseum": (37.7516, -122.2005),
    "Kauffman Stadium": (39.0517, -94.4803),
    "Comerica Park": (42.3390, -83.0485),
    "Progressive Field": (41.4962, -81.6852),
    "PNC Park": (40.4469, -80.0057),
    "Citizens Bank Park": (39.9061, -75.1665),
    "Citi Field": (40.7571, -73.8458),
    "loanDepot park": (25.7781, -80.2197),
    "Nationals Park": (38.8730, -77.0074),
    "Tropicana Field": (27.7683, -82.6534),
    "Rogers Centre": (43.6414, -79.3894),
    "Guaranteed Rate Field": (41.8300, -87.6339),
}


def _get_api_key():
    key = os.getenv("OPENWEATHER_API_KEY")
    if not key:
        raise ValueError("OPENWEATHER_API_KEY not set in .env")
    return key


def get_weather_for_venue(venue_name, game_time_utc=None):
    """
    Returns weather conditions at a ballpark at game time.
    game_time_utc: ISO string or datetime. If None, returns current weather.

    Key fields returned:
      - temp_f: temperature in Fahrenheit
      - wind_speed_mph: wind speed
      - wind_deg: wind direction in degrees (0=N, 90=E, 180=S, 270=W)
      - wind_direction: cardinal direction string
      - condition: e.g. 'Clear', 'Rain', 'Clouds'
      - rain_mm: precipitation in last hour (mm), 0 if none
      - outdoor: False if dome/retractable roof (weather irrelevant)
    """
    DOMES = {"Chase Field", "Tropicana Field", "Rogers Centre", "loanDepot park",
             "Globe Life Field", "American Family Field", "Minute Maid Park"}

    coords = BALLPARKS.get(venue_name)
    if not coords:
        return {"venue": venue_name, "error": "unknown venue", "outdoor": None}

    if venue_name in DOMES:
        return {"venue": venue_name, "outdoor": False, "condition": "dome"}

    api_key = _get_api_key()
    lat, lon = coords

    if game_time_utc:
        # Use forecast endpoint for future games
        if isinstance(game_time_utc, str):
            game_time_utc = datetime.datetime.fromisoformat(game_time_utc.replace("Z", "+00:00"))

        resp = requests.get(f"{BASE_URL}/forecast", params={
            "lat": lat, "lon": lon, "appid": api_key, "units": "imperial"
        })
        resp.raise_for_status()
        data = resp.json()
        if "list" not in data:
            return {"venue": venue_name, "error": data.get("message", "bad response"), "outdoor": True}

        best = min(
            data["list"],
            key=lambda f: abs(datetime.datetime.fromtimestamp(f["dt"], tz=datetime.timezone.utc) - game_time_utc),
            default=None
        )
        raw = best
    else:
        resp = requests.get(f"{BASE_URL}/weather", params={
            "lat": lat, "lon": lon, "appid": api_key, "units": "imperial"
        })
        resp.raise_for_status()
        raw = resp.json()
        if "main" not in raw:
            return {"venue": venue_name, "error": raw.get("message", "bad response"), "outdoor": True}

    if not raw:
        return {"venue": venue_name, "error": "no forecast data", "outdoor": True}

    wind_speed = raw.get("wind", {}).get("speed", 0)
    wind_deg = raw.get("wind", {}).get("deg", 0)
    rain_mm = raw.get("rain", {}).get("1h", raw.get("rain", {}).get("3h", 0))
    condition = raw.get("weather", [{}])[0].get("main", "Unknown")
    temp = raw.get("main", {}).get("temp") or raw.get("temp", None)

    return {
        "venue": venue_name,
        "outdoor": True,
        "temp_f": temp,
        "wind_speed_mph": wind_speed,
        "wind_deg": wind_deg,
        "wind_direction": _deg_to_cardinal(wind_deg),
        "condition": condition,
        "rain_mm": rain_mm,
    }


def assess_weather_edge(weather):
    """
    Returns a dict of heuristic signals based on weather conditions.
    Positive score = favor OVER, negative = favor UNDER.
    """
    if not weather.get("outdoor"):
        return {"signals": [], "score": 0}

    signals = []
    score = 0

    wind_speed = weather.get("wind_speed_mph", 0)
    wind_deg = weather.get("wind_deg", 0)
    condition = weather.get("condition", "")
    rain_mm = weather.get("rain_mm", 0)

    if wind_speed >= 15:
        # Blowing out (roughly E→W or toward CF) favors overs
        if 45 <= wind_deg <= 135:
            signals.append(f"Wind blowing out at {wind_speed:.0f} mph → favors OVER")
            score += 1
        else:
            signals.append(f"Wind blowing in at {wind_speed:.0f} mph → favors UNDER")
            score -= 1

    if condition in ("Rain", "Drizzle", "Thunderstorm"):
        signals.append(f"Precipitation ({condition}) → favors UNDER")
        score -= 1

    if rain_mm > 2:
        signals.append(f"Heavy rain {rain_mm:.1f}mm → favors UNDER, possible delay")
        score -= 1

    temp_f = weather.get("temp_f", 72)
    if temp_f and temp_f < 45:
        signals.append(f"Cold ({temp_f:.0f}°F) → ball doesn't carry, favors UNDER")
        score -= 1
    elif temp_f and temp_f > 85:
        signals.append(f"Hot ({temp_f:.0f}°F) → ball carries, slight OVER lean")
        score += 0.5

    return {"signals": signals, "score": score}


def _deg_to_cardinal(deg):
    directions = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return directions[round(deg / 45) % 8]


if __name__ == "__main__":
    venues = ["Wrigley Field", "Yankee Stadium", "Chase Field"]
    for venue in venues:
        weather = get_weather_for_venue(venue)
        edge = assess_weather_edge(weather)
        print(f"\n{venue}:")
        if weather.get("outdoor") is False:
            print("  Dome — weather irrelevant")
            continue
        if weather.get("error"):
            print(f"  Error: {weather['error']}")
            continue
        temp = weather.get('temp_f')
        temp_str = f"{temp:.0f}°F" if temp is not None else "?°F"
        print(f"  {weather['condition']}, {temp_str}, "
              f"wind {weather.get('wind_speed_mph', 0):.0f} mph {weather.get('wind_direction', '')}")
        if edge["signals"]:
            for s in edge["signals"]:
                print(f"  → {s}")
        else:
            print("  → No significant weather edge")
