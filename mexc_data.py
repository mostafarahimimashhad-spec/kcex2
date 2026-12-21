import time
import requests
import pandas as pd
import numpy as np

BASE = "https://api.mexc.com"

class MEXCError(RuntimeError):
    pass

def _get(path, params=None, retries=5, pause=0.5):
    url = BASE + path
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=25, headers={"User-Agent":"Mozilla/5.0 edge-research/1.0"})
            if r.status_code in (403, 429, 418, 502, 503, 504):
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                time.sleep(pause * (attempt + 1) * 2)
                continue
            r.raise_for_status()
            data = r.json()
            return data
        except Exception as e:
            last = str(e)
            time.sleep(pause * (attempt + 1))
    raise MEXCError(f"{url} failed after retries: {last}")

def _futures_kline(symbol, start_s, end_s, interval="Hour4"):
    # Keep each request below the documented 2,000-candle ceiling.
    step = 4 * 60 * 60
    chunk = 1500 * step
    frames = []
    cursor = start_s
    while cursor < end_s:
        chunk_end = min(end_s, cursor + chunk)
        raw = _get(f"/api/v1/contract/kline/{symbol}",
                   {"interval":interval, "start":cursor, "end":chunk_end})
        if not raw.get("success", False):
            raise MEXCError(f"Futures kline {symbol}: {raw}")
        d = raw.get("data") or {}
        if d and "time" in d and d["time"]:
            df = pd.DataFrame({
                "time": pd.to_datetime(d["time"], unit="s", utc=True),
                "f_open": d.get("open"), "f_high": d.get("high"),
                "f_low": d.get("low"), "f_close": d.get("close")
            })
            for c in ["f_open","f_high","f_low","f_close"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            frames.append(df)
        cursor = chunk_end + step
        time.sleep(0.08)
    if not frames:
        raise MEXCError(f"Empty/malformed futures kline for {symbol}")
    return pd.concat(frames, ignore_index=True).dropna(subset=["f_open","f_close"]).drop_duplicates("time").sort_values("time")

def _spot_kline(symbol, start_ms, end_ms):
    spot_symbol = symbol.replace("_","")
    rows, cursor = [], start_ms
    while cursor < end_ms:
        data = _get("/api/v3/klines", {
            "symbol": spot_symbol, "interval":"4h",
            "startTime":cursor, "endTime":end_ms, "limit":1000
        })
        if not isinstance(data, list) or not data:
            break
        rows.extend(data)
        last_open = int(data[-1][0])
        nxt = last_open + 4*60*60*1000
        if nxt <= cursor:
            break
        cursor = nxt
        if len(data) < 1000:
            break
        time.sleep(0.08)
    if not rows:
        raise MEXCError(f"No spot candles for {spot_symbol}")
    df = pd.DataFrame(rows, columns=["time_ms","open","high","low","close","volume","close_ms","quote_volume"])
    df["time"] = pd.to_datetime(df["time_ms"], unit="ms", utc=True)
    df = df.rename(columns={"open":"s_open","high":"s_high","low":"s_low","close":"s_close"})
    for c in ["s_open","s_high","s_low","s_close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["time","s_open","s_high","s_low","s_close"]].drop_duplicates("time").sort_values("time")

def _funding_history(symbol, start_ms, end_ms):
    all_rows = []
    page = 1
    while page <= 20:
        raw = _get("/api/v1/contract/funding_rate/history", {
            "symbol":symbol, "page_num":page, "page_size":1000
        })
        if not raw.get("success", False):
            raise MEXCError(f"Funding history {symbol}: {raw}")
        data = raw.get("data") or {}
        rows = data.get("resultList") or []
        if not rows:
            break
        all_rows.extend(rows)
        total = int(data.get("totalPage", page))
        if page >= total or len(rows) == 0:
            break
        page += 1
        time.sleep(0.08)
    if not all_rows:
        return pd.DataFrame(columns=["time","funding_rate"])
    f = pd.DataFrame(all_rows)
    f["time"] = pd.to_datetime(pd.to_numeric(f["settleTime"]), unit="ms", utc=True)
    f["funding_rate"] = pd.to_numeric(f["fundingRate"], errors="coerce")
    f = f.dropna(subset=["funding_rate"]).drop_duplicates("time").sort_values("time")
    return f[(f.time >= pd.to_datetime(start_ms,unit="ms",utc=True)-pd.Timedelta(days=2)) &
             (f.time <= pd.to_datetime(end_ms,unit="ms",utc=True))][["time","funding_rate"]]

def download_symbol(symbol, start_ms, end_ms, interval="Hour4"):
    # Contract endpoint accepts Unix seconds and returns at most 2,000 candles per request.
    start_s, end_s = start_ms//1000, end_ms//1000
    f = _futures_kline(symbol, start_s, end_s, interval)
    s = _spot_kline(symbol, start_ms, end_ms)
    fund = _funding_history(symbol, start_ms, end_ms)
    df = f.merge(s, on="time", how="inner")
    if df.empty:
        raise MEXCError(f"No overlapping spot/futures candles for {symbol}")
    # Funding is only known after its settlement record is published. Shift one settlement event
    # so the backtest never consumes the rate at the same settlement timestamp.
    if not fund.empty:
        fund = fund.sort_values("time").copy()
        fund["funding_known_time"] = fund["time"] + pd.Timedelta(minutes=1)
        fund["funding_rate_known"] = fund["funding_rate"]
        df = pd.merge_asof(df.sort_values("time"),
                           fund[["funding_known_time","funding_rate_known"]].sort_values("funding_known_time"),
                           left_on="time", right_on="funding_known_time", direction="backward")
        df["funding_rate"] = df["funding_rate_known"].fillna(0.0)
        df = df.drop(columns=["funding_known_time","funding_rate_known"])
        # Separate actual settlement cashflows from the forward-filled feature.
        # Only charge funding once, at the settlement candle, not on every 4h bar.
        events = fund[["time","funding_rate"]].rename(columns={"funding_rate":"funding_event_rate"})
        df = df.merge(events, on="time", how="left")
        df["funding_event_rate"] = df["funding_event_rate"].fillna(0.0)
    else:
        df["funding_rate"] = 0.0
        df["funding_event_rate"] = 0.0
    df["symbol"] = symbol
    df["basis_bps"] = (df["f_close"] / df["s_close"] - 1.0) * 10000.0
    return df.sort_values("time").reset_index(drop=True)
