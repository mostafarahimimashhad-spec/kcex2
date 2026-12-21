"""Pre-registered daily trend backtest (long/flat, weekly rebalance) on MEXC futures.
Default run hides the last 365 days. Use --final ONCE to score them."""
import argparse, time
import numpy as np
import pandas as pd
import requests

BASE = "https://contract.mexc.com"
SYMBOLS = "BTC ETH SOL XRP BNB DOGE ADA AVAX LINK LTC BCH DOT".split()
LOOKBACKS = (30, 90, 180)          # fixed in advance; do not tune
COST_PER_SIDE = 0.0009             # 4 bps fee + 5 bps slippage (assumption)
HOLDOUT_DAYS = 365
START = pd.Timestamp("2020-01-01", tz="UTC")

def get(path, params=None):
    for attempt in range(5):
        try:
            r = requests.get(BASE + path, params=params, timeout=30)
            r.raise_for_status()
            j = r.json()
            if not j.get("success"):
                raise RuntimeError(str(j)[:200])
            return j["data"]
        except Exception as exc:
            err = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{path}: {err}")

def daily_opens_closes(sym, end):
    frames, cur = [], int(START.timestamp())
    stop = int(end.timestamp())
    while cur < stop:
        nxt = min(cur + 1000 * 86400, stop)
        d = get(f"/api/v1/contract/kline/{sym}", {"interval": "Day1", "start": cur, "end": nxt})
        if d and d.get("time"):
            frames.append(pd.DataFrame({"time": d["time"], "open": d["open"], "close": d["close"]}))
        cur = nxt
        time.sleep(0.1)
    if not frames:
        raise RuntimeError(f"{sym}: no candles")
    df = pd.concat(frames).drop_duplicates("time").sort_values("time")
    df.index = pd.to_datetime(df.pop("time"), unit="s", utc=True)
    df = df.astype(float)
    df = df[df.index < end]                      # drop the forming candle
    gaps = len(pd.date_range(df.index[0], end - pd.Timedelta("1D"))) - len(df)
    if gaps > 0.01 * len(df):
        raise RuntimeError(f"{sym}: {gaps} missing days")
    return df

def funding(sym):
    rows, page = [], 1
    while True:
        d = get("/api/v1/contract/funding_rate/history",
                {"symbol": sym, "page_num": page, "page_size": 100})
        rows += d.get("resultList") or []
        if page >= int(d.get("totalPage", 1)):
            break
        page += 1
        time.sleep(0.1)
    if not rows:
        raise RuntimeError(f"{sym}: no funding history")
    f = pd.DataFrame(rows)
    f.index = pd.to_datetime(f["settleTime"].astype("int64"), unit="ms", utc=True)
    return f["fundingRate"].astype(float).groupby(f.index.floor("D")).sum()

def backtest(opens, closes, fund, cost=COST_PER_SIDE):
    """Signal at Sunday's close, filled at Monday's open."""
    n = closes.shape[1]
    score = sum((closes > closes.shift(k)).astype(float) for k in LOOKBACKS) / len(LOOKBACKS)
    score = score.where(closes.shift(max(LOOKBACKS)).notna(), 0.0)
    weekly = score[score.index.dayofweek == 6] / n
    w = weekly.reindex(closes.index).ffill().shift(1).fillna(0.0)
    ret = (opens.shift(-1) / opens - 1).fillna(0.0)
    turnover = w.diff().abs().fillna(w.abs()).sum(axis=1)
    strat = (w * (ret - fund)).sum(axis=1) - turnover * cost
    # benchmark: always long every listed coin, same 1/N slots, same funding
    hold = (opens.notna().astype(float) / n * (ret - fund)).sum(axis=1)
    return strat.iloc[:-1], hold.iloc[:-1], turnover.iloc[:-1]

def stats(r):
    eq = (1 + r).cumprod()
    years = len(r) / 365
    sd = r.std()
    return {"days": len(r), "total_%": (eq.iloc[-1] - 1) * 100,
            "cagr_%": (eq.iloc[-1] ** (1 / years) - 1) * 100,
            "sharpe": r.mean() / sd * np.sqrt(365) if sd > 0 else 0.0,
            "max_dd_%": (eq / eq.cummax().clip(lower=1) - 1).min() * 100}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    today = pd.Timestamp.now(tz="UTC").floor("D")
    cut = today - pd.Timedelta(days=HOLDOUT_DAYS)
    end = today if args.final else cut
    o, c, f = {}, {}, {}
    for s in SYMBOLS:
        sym = s + "_USDT"
        k = daily_opens_closes(sym, end)
        o[s], c[s] = k["open"], k["close"]
        fr = funding(sym).reindex(k.index)
        print(f"{sym}: {k.index[0].date()} -> {k.index[-1].date()}, "
              f"funding coverage {fr.notna().mean():.0%}")
        # days without history are charged a typical 0.03%/day, not zero
        f[s] = fr.fillna(0.0003)
    o, c = pd.DataFrame(o).sort_index(), pd.DataFrame(c).sort_index()
    f = pd.DataFrame(f).reindex(c.index).fillna(0.0)
    for label, cost in (("base cost", COST_PER_SIDE), ("double cost", 2 * COST_PER_SIDE)):
        strat, hold, turn = backtest(o, c, f, cost)
        first = c.index[max(LOOKBACKS) + 7]
        mask = strat.index >= (cut if args.final else first)
        print(f"\n== {'HOLDOUT' if args.final else 'DEVELOPMENT'} | {label}")
        print(pd.DataFrame({"trend": stats(strat[mask]), "buy_hold": stats(hold[mask])}).round(2))
        print(f"turnover per year: {turn[mask].mean() * 365:.1f}x")
        if not args.final:
            print("trend by year %:", ((1 + strat[mask]).groupby(strat[mask].index.year).prod() - 1).mul(100).round(1).to_dict())

if __name__ == "__main__":
    main()
