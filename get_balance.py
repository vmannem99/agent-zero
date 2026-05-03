#!/usr/bin/env python3
import os
import sys
from dotenv import load_dotenv

root_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(root_dir, "src/clients"))
load_dotenv(os.path.join(root_dir, ".env"))
os.chdir(root_dir)  # so MarketMakerVM.pem relative path resolves

from kalshi_client import KalshiClient

client = KalshiClient()
data = client.get_balance()

if data:
    balance = data.get("balance", 0)
    print(f"Balance: ${balance / 100:.2f}")
