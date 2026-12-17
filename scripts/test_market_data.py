#!/usr/bin/env python3
"""Read-only preflight for MEXC Futures public market data.

Checks ticker and recent BTC candles before a costly historical backtest.
No API key, account endpoint, or order endpoint is used.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import FALLBACK_API_BASES
from kcex_client import KCEXClient, KCEXError, parse_klines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC_USDT")
    parser.add_argument("--output", default="data_diagnostic.json")
    args = parser.parse_args()

    client = KCEXClient()
    symbol = args.symbol.upper().replace("USDT", "_USDT") if "_" not in args.symbol.upper() else args.symbol.upper()
    now = int(time.time())
    checks = []

    try:
        rows = client._tickers_fallback()
        checks.append({"name": "ticker", "ok": bool(rows), "rows": len(rows),
                       "sample": rows[0]["symbol"] if rows else None})
    except Exception as exc:
        checks.append({"name": "ticker", "ok": False, "error": str(exc)[:700]})

    # Test the documented direct 4h endpoint and the hourly fallback separately.
    for interval, step in (("Hour4", 14400), ("Min60", 3600)):
        params = {"interval": interval, "start": now - step * 8, "end": now}
        try:
            payload = client._get(f"/contract/kline/{symbol}", params, bases=FALLBACK_API_BASES)
            candles = parse_klines(payload)
            checks.append({"name": interval, "ok": len(candles) >= 2,
                           "rows": len(candles), "first_time": candles[0]["time"] if candles else None,
                           "last_time": candles[-1]["time"] if candles else None,
                           "params": params})
        except Exception as exc:
            checks.append({"name": interval, "ok": False, "error": str(exc)[:900],
                           "params": params})

    hourly_ok = any(x["name"] == "Min60" and x["ok"] for x in checks)
    direct_4h_ok = any(x["name"] == "Hour4" and x["ok"] for x in checks)
    ticker_ok = any(x["name"] == "ticker" and x["ok"] for x in checks)
    result = {
        "provider": "MEXC Futures public REST",
        "base_urls": FALLBACK_API_BASES,
        "symbol": symbol,
        "timestamp_utc": now,
        "checks": checks,
        "backtest_preflight_passed": ticker_ok and (direct_4h_ok or hourly_ok),
        "usable_candle_interval": "Hour4" if direct_4h_ok else ("Min60 -> aggregate_4h" if hourly_ok else None),
        "note": "If false, do not run historical backtest: source did not return usable market candles."
    }
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["backtest_preflight_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
