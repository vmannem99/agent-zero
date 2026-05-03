#!/usr/bin/env python3
import os
import sys
from dotenv import load_dotenv

clients_dir = os.path.join(os.path.dirname(__file__), "src/clients")
sys.path.insert(0, clients_dir)
load_dotenv(os.path.join(clients_dir, ".env"))
os.chdir(clients_dir)  # so VM.pem relative path resolves

from kalshi_client import KalshiClient

client = KalshiClient()
data = client.get_balance()

if data:
    balance = data.get("balance", 0)
    print(f"Balance: ${balance / 100:.2f}")
