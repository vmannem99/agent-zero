import base64
import datetime
import re
import requests
import os
from dotenv import load_dotenv
from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.backends import default_backend

BASE_URLS = {
    "demo": "https://demo-api.kalshi.co",
    "prod": "https://api.elections.kalshi.com",
}


class KalshiClient:
    def __init__(self, env=None):
        load_dotenv()
        self.env = (env or os.getenv("KALSHI_ENVIRONMENT", "demo")).lower()
        if self.env not in BASE_URLS:
            raise ValueError(f"KALSHI_ENVIRONMENT must be one of {list(BASE_URLS)}, got {self.env!r}")
        self.base_url = BASE_URLS[self.env]

        # Per-env credential vars, with fallback to legacy un-prefixed vars.
        prefix = f"KALSHI_{self.env.upper()}_"
        self.api_key_id = os.getenv(prefix + "KEY_ID") or os.getenv("KALSHI_KEY_ID")
        self.private_key_path = os.getenv(prefix + "PRIVATE_KEY_PATH") or os.getenv("KALSHI_PRIVATE_KEY_PATH")
        if not self.api_key_id or not self.private_key_path:
            raise RuntimeError(
                f"Missing Kalshi credentials for env={self.env!r}. "
                f"Set {prefix}KEY_ID and {prefix}PRIVATE_KEY_PATH in .env."
            )

        self.private_key = self._load_private_key()

    def _load_private_key(self):
        with open(self.private_key_path, "rb") as key_file:
            return serialization.load_pem_private_key(
                key_file.read(),
                password=None,
                backend=default_backend()
            )

    def _get_headers(self, method, path):
        # Time in milliseconds
        timestamp = str(int(datetime.datetime.now().timestamp() * 1000))
        
        # Kalshi requires signing: timestamp + method + path (no query params)
        path_for_signing = path.split('?')[0]
        msg_string = timestamp + method + path_for_signing
        
        # RSA-PSS signing
        signature = self.private_key.sign(
            msg_string.encode('utf-8'),
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH
            ),
            hashes.SHA256()
        )
        sig_str = base64.b64encode(signature).decode('utf-8')

        return {
            'KALSHI-ACCESS-KEY': self.api_key_id,
            'KALSHI-ACCESS-SIGNATURE': sig_str,
            'KALSHI-ACCESS-TIMESTAMP': timestamp,
            'Content-Type': 'application/json'
        }

    def _request(self, method, endpoint, params=None, body=None):
        url = self.base_url + endpoint
        headers = self._get_headers(method, endpoint)
        response = requests.request(method, url, headers=headers, params=params, json=body)

        if response.status_code not in (200, 201):
            print(f"Error {response.status_code}: {response.text}")
            return None
        return response.json()

    # --- READ METHODS ---

    def get_balance(self):
        """Returns your current balance and portfolio value in cents."""
        return self._request("GET", "/trade-api/v2/portfolio/balance")

    def get_positions(self):
        """Returns all your current active positions."""
        return self._request("GET", "/trade-api/v2/portfolio/positions")

    def get_orders(self, ticker=None):
        """Returns your order history. Optionally filter by ticker."""
        params = {"ticker": ticker} if ticker else {}
        return self._request("GET", "/trade-api/v2/portfolio/orders", params=params)

    def get_market(self, ticker):
        """Get details for a specific market (e.g., 'FED-24DEC-T3.50')."""
        return self._request("GET", f"/trade-api/v2/markets/{ticker}")

    def get_events(self, series_ticker=None, status="open", with_nested_markets=False, limit=200):
        """List events, paginated. Pass series_ticker to filter (e.g. 'KXMLBGAME')."""
        out = []
        cursor = None
        while True:
            params = {"limit": limit, "status": status}
            if series_ticker:
                params["series_ticker"] = series_ticker
            if with_nested_markets:
                params["with_nested_markets"] = "true"
            if cursor:
                params["cursor"] = cursor
            data = self._request("GET", "/trade-api/v2/events", params=params)
            if not data:
                break
            out.extend(data.get("events", []) or [])
            cursor = data.get("cursor")
            if not cursor:
                break
        return out

    def get_event(self, event_ticker, with_nested_markets=True):
        """Get a single event, optionally including its markets."""
        params = {"with_nested_markets": "true"} if with_nested_markets else None
        return self._request("GET", f"/trade-api/v2/events/{event_ticker}", params=params)

    # --- WRITE METHODS ---

    def place_order(self, *, ticker, action, side, count, type, yes_price=None,
                    no_price=None, client_order_id=None, expiration_ts=None):
        """Place an order. action='buy'|'sell', side='yes'|'no', type='limit'|'market'.

        For limit orders, pass yes_price (1-99) OR no_price (1-99) in integer cents.
        client_order_id makes the call idempotent — Kalshi dedupes by it.
        """
        body = {
            "ticker": ticker,
            "action": action,
            "side": side,
            "count": int(count),
            "type": type,
        }
        if yes_price is not None:
            body["yes_price"] = int(yes_price)
        if no_price is not None:
            body["no_price"] = int(no_price)
        if client_order_id:
            body["client_order_id"] = client_order_id
        if expiration_ts:
            body["expiration_ts"] = int(expiration_ts)
        return self._request("POST", "/trade-api/v2/portfolio/orders", body=body)

    def cancel_order(self, order_id):
        return self._request("DELETE", f"/trade-api/v2/portfolio/orders/{order_id}")

    def get_order(self, order_id):
        return self._request("GET", f"/trade-api/v2/portfolio/orders/{order_id}")

    def get_fills(self, ticker=None, limit=200):
        params = {"limit": limit}
        if ticker:
            params["ticker"] = ticker
        return self._request("GET", "/trade-api/v2/portfolio/fills", params=params)

    # --- READ METHODS (cont.) ---

    def get_mlb_winner_markets(self, date_str):
        """Map of (away_code, home_code) → {team_code: market_dict} for KXMLBGAME on a date.

        date_str is ISO (YYYY-MM-DD). Markets include yes_ask/yes_bid/last_price.
        """
        d = datetime.date.fromisoformat(date_str)
        prefix = f"KXMLBGAME-{d.strftime('%y%b%d').upper()}"  # e.g. KXMLBGAME-26MAY17
        events = self.get_events(series_ticker="KXMLBGAME", status="open", with_nested_markets=True)
        out = {}
        for e in events:
            tkr = e.get("event_ticker") or ""
            if not tkr.startswith(prefix):
                continue
            markets = {}
            for m in e.get("markets", []) or []:
                code = (m.get("ticker") or "").rsplit("-", 1)[-1]
                if code:
                    markets[code] = m
            if len(markets) == 2:
                codes = list(markets.keys())
                # ticker format: prefix + HHMM + AWAY + HOME
                tail = tkr[len(prefix) + 4:]  # strip HHMM
                away = next((c for c in codes if tail.startswith(c)), None)
                home = next((c for c in codes if c != away), None)
                if away and home:
                    out[(away, home)] = markets
        return out

    @staticmethod
    def _mlb_event_prefix(series, date_str):
        d = datetime.date.fromisoformat(date_str)
        return f"{series}-{d.strftime('%y%b%d').upper()}"  # e.g. KXMLBTOTAL-26JUN01

    @staticmethod
    def _parse_matchup(sub_title):
        """'LAD vs AZ (Jun 1)' -> ('LAD', 'AZ') = (away, home), or None."""
        m = re.match(r"\s*([A-Z0-9]+)\s+vs\s+([A-Z0-9]+)", sub_title or "")
        return (m.group(1), m.group(2)) if m else None

    def get_mlb_total_markets(self, date_str):
        """Map (away_code, home_code) → {'event_ticker': str, 'over': {line: market}}
        for KXMLBTOTAL (total runs) on a date.

        Each market's YES is "Over <line> runs scored"; the under is the NO side.
        line is the float strike (e.g. 7.5). Markets carry yes_ask/yes_bid/last_price.
        """
        prefix = self._mlb_event_prefix("KXMLBTOTAL", date_str)
        events = self.get_events(series_ticker="KXMLBTOTAL", status="open", with_nested_markets=True)
        out = {}
        for e in events:
            if not (e.get("event_ticker") or "").startswith(prefix):
                continue
            teams = self._parse_matchup(e.get("sub_title", ""))
            if not teams:
                continue
            over = {}
            for m in e.get("markets", []) or []:
                strike = m.get("floor_strike")
                if strike is not None:
                    over[float(strike)] = m
            out[teams] = {"event_ticker": e.get("event_ticker"), "over": over}
        return out

    def get_mlb_spread_markets(self, date_str):
        """Map (away_code, home_code) → {'event_ticker': str, 'lines': {(team, line): market}}
        for KXMLBSPREAD (run line) on a date.

        Each market's YES is "<team> wins by over <line> runs"; team is the Kalshi
        code, line the float strike (e.g. 1.5). Markets carry yes_ask/yes_bid.
        """
        prefix = self._mlb_event_prefix("KXMLBSPREAD", date_str)
        events = self.get_events(series_ticker="KXMLBSPREAD", status="open", with_nested_markets=True)
        out = {}
        for e in events:
            if not (e.get("event_ticker") or "").startswith(prefix):
                continue
            teams = self._parse_matchup(e.get("sub_title", ""))
            if not teams:
                continue
            lines = {}
            for m in e.get("markets", []) or []:
                suffix = (m.get("ticker") or "").rsplit("-", 1)[-1]  # e.g. 'AZ4'
                team = re.sub(r"\d+$", "", suffix)                   # strip line index → 'AZ'
                strike = m.get("floor_strike")
                if team and strike is not None:
                    lines[(team, float(strike))] = m
            out[teams] = {"event_ticker": e.get("event_ticker"), "lines": lines}
        return out

    def get_markets(self, series_ticker=None, event_ticker=None, status="open", limit=200):
        """List markets, paginated. Filter by series_ticker or event_ticker."""
        out = []
        cursor = None
        while True:
            params = {"limit": limit, "status": status}
            if series_ticker:
                params["series_ticker"] = series_ticker
            if event_ticker:
                params["event_ticker"] = event_ticker
            if cursor:
                params["cursor"] = cursor
            data = self._request("GET", "/trade-api/v2/markets", params=params)
            if not data:
                break
            out.extend(data.get("markets", []) or [])
            cursor = data.get("cursor")
            if not cursor:
                break
        return out