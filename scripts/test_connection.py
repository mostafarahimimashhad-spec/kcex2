"""Connection check for the public KCEX API (read-only). Run: python scripts/test_connection.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kcex_client import KCEXClient  # noqa: E402
import config  # noqa: E402

c = KCEXClient()
print("API bases:", config.API_BASES)
tickers = c.tickers()
big = [t for t in tickers if t["turnover"] >= config.MIN_TURNOVER_USDT]
print("data source:", tickers[0]["price_source"])
print(f"tickers={len(tickers)} with 24h turnover >= {config.MIN_TURNOVER_USDT:,.0f}: {len(big)}")
h1, h4 = c.klines_1h_4h("BTCUSDT", 200, 120)
c15 = c.klines("BTCUSDT", "Min15", 120)
print(f"BTCUSDT candles: 15m={len(c15)} 1h={len(h1)} 4h={len(h4)} last={h1[-1]}")
print("Connection OK. No order endpoint was called.")
