"""Market data adapter. KCEX is tried first; configured free fallback is used if blocked."""
import time
from kcex_client import KCEXClient

def fetch_universe(client, limit=30, min_turnover=5_000_000):
    rows=[x for x in client.tickers() if x.get("symbol","").endswith("USDT") and
          float(x.get("turnover") or 0)>=min_turnover]
    rows.sort(key=lambda x:float(x.get("turnover") or 0),reverse=True)
    return rows[:limit]

def fetch_4h_history(client, symbol, days=380):
    # 6 x 4h bars per day plus warm-up buffer for daily EMA200.
    n=max(6*days, 6*230)
    rows=client.klines(symbol,"Hour4",limit=n)
    now=int(time.time())
    # Remove current incomplete 4h candle.
    return [r for r in rows if int(r["time"])+14400<=now]
