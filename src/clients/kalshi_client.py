import base64
import datetime
import requests
import os
from dotenv import load_dotenv
from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.backends import default_backend

class KalshiClient:
    def __init__(self):
        load_dotenv()
        self.api_key_id = os.getenv('KALSHI_KEY_ID')
        self.private_key_path = os.getenv('KALSHI_PRIVATE_KEY_PATH')
        self.env = os.getenv('KALSHI_ENVIRONMENT', 'demo').lower()
        
        if self.env == 'prod':
            self.base_url = 'https://trading-api.kalshi.com'
        else:
            self.base_url = 'https://demo-api.kalshi.co'
            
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

    def _request(self, method, endpoint, params=None):
        url = self.base_url + endpoint
        headers = self._get_headers(method, endpoint)
        response = requests.request(method, url, headers=headers, params=params)
        
        if response.status_code != 200:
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

    def get_events(self, limit=10, status="open"):
        """Get a list of events (grouped markets)."""
        params = {"limit": limit, "status": status}
        return self._request("GET", "/trade-api/v2/events", params=params)