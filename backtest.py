"""Replay the live signal logic over the last N days of KCEX history.

Usage:  python backtest.py --days 30 --symbols 40 --step-min 15 --telegram

The decision code is the very same `pipeline.evaluate_symbol` the live bot uses,
and trades are followed with the same TP/SL rules as `tracker.evaluate`
(stop is assumed to hit first when stop and target are inside one candle).

Research design (to avoid fooling ourselves):
  * every candidate is recorded WITHOUT trend gates plus the gate flags, so each gate
    combination can be evaluated afterwards on the same signals;
  * each signal is replayed for several risk:reward targets (GRID_RRS);
  * the window is split in time: the first part is "in-sample" (where a setup is picked)
    and the last OOS_FRACTION is "out-of-sample" (never used for picking).

Known limits (printed in the report): no historical order-book / open-interest /
funding data, symbols are today's most liquid ones (survivorship), fills are at the
5m close of the signal candle, spread is not modelled (fee + slippage only).
"""
from __future__ import annotations

import argparse
import bisect
import csv
import math
import os
import sys
import threading
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import config
import tracker
from analysis_engine import LONG, SHORT
from bot import eligible_contracts, merge_flow
from kcex_client import KcexAPIError, KcexClient, normalize_ticker
from history_sources import VISION_SYMBOLS, load_vision_symbol
from pipeline import NON_CRYPTO_NO_BTC_FILTER, evaluate_symbol
from signal_log import symbol_group

INTERVALS = {"Min5": 300, "Min15": 900, "Min60": 3600}


class ThrottledKcexClient(KcexClient):
    """KCEX client that respects the public API rate limit (code 510).

    All threads share one clock: at most one request per `min_interval` seconds,
    and a rejected request is retried with growing waits.
    """

    def __init__(self, min_interval: float = 0.5, retries: int = 8) -> None:
        super().__init__()
        self.min_interval = min_interval
        self.retries = retries
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def _wait_slot(self) -> None:
        with self._lock:
            now = time.time()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self.min_interval
        if wait > 0:
            time.sleep(wait)

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        delay = 2.0
        for attempt in range(self.retries + 1):
            self._wait_slot()
            try:
                return super()._get(path, params)
            except KcexAPIError as exc:
                limited = "510" in str(exc) or "frequency" in str(exc).lower()
                if not limited or attempt >= self.retries:
                    raise
                # push the shared clock back so every thread slows down
                with self._lock:
                    self._next_slot = max(self._next_slot, time.time() + delay)
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
        raise KcexAPIError("rate limit retries exhausted")


class Series:
    def __init__(self, candles: list[dict[str, float]], step: int) -> None:
        self.candles = candles
        self.step = step
        self.times = [c["time"] for c in candles]

    def upto(self, t: float, limit: int) -> list[dict[str, float]]:
        idx = bisect.bisect_right(self.times, t - self.step)  # candles fully closed by t
        return self.candles[max(0, idx - limit):idx]


def load_symbol(client: Any, api_symbol: str, start: int, end: int) -> dict[str, Series] | None:
    """Download 5m/15m/1h history. If the API silently caps rows per request, retry with smaller chunks.

    Coverage is measured between the first and last candle we actually got, so a coin that
    was listed only recently is fine, while holes caused by a per-request cap are detected.
    """
    out: dict[str, Series] = {}
    try:
        for interval, step in INTERVALS.items():
            warm = step * (config.KLINE_LIMIT + 5)
            rows: list[dict[str, float]] = []
            for chunk in (900, 400, 150):
                rows = client.get_klines_range(api_symbol, interval, start - warm, end, chunk=chunk)
                if len(rows) >= 2:
                    span = (rows[-1]["time"] - rows[0]["time"]) / step + 1
                    if len(rows) >= 0.9 * span:
                        break
                else:
                    break
            else:
                print(f"INCOMPLETE DATA | {api_symbol} {interval}: {len(rows)} candles with holes")
                return None
            if len(rows) < 80:
                return None
            out[interval] = Series(rows, step)
    except Exception as exc:  # noqa: BLE001
        print(f"DOWNLOAD FAILED | {api_symbol}: {type(exc).__name__}: {exc}")
        return None
    return out


def make_ticker(base: dict[str, Any], c5: list, c1h: list) -> dict[str, Any]:
    t = dict(base)
    t["last_price"] = c5[-1]["close"]
    if len(c1h) >= 25 and c1h[-25]["close"] > 0:
        t["change_pct"] = (c1h[-1]["close"] / c1h[-25]["close"] - 1.0) * 100.0
    last24 = c1h[-24:]
    if last24:
        t["high_24h"] = max(c["high"] for c in last24)
        t["low_24h"] = min(c["low"] for c in last24)
    t["funding_rate"] = None
    t["open_interest"] = None
    t["bid"] = t["ask"] = t["bid_size"] = t["ask_size"] = None
    return t


def _load_kcex(client: Any, n_symbols: int, start: int, end: int) -> tuple[dict[str, dict[str, Series]], dict[str, dict[str, Any]], int]:
    contracts, _ = eligible_contracts(client.get_contracts())
    tickers: dict[str, dict[str, Any]] = {}
    for raw in client.get_tickers():
        nt = normalize_ticker(raw)
        if nt:
            tickers[nt["symbol"]] = nt
    ranked = sorted(
        (s for s in contracts if s in tickers and (tickers[s].get("turnover_usdt") or 0) >= config.MIN_24H_TURNOVER_USDT),
        key=lambda s: tickers[s]["turnover_usdt"], reverse=True,
    )
    chosen = ranked[:n_symbols]
    if "BTCUSDT" in contracts and "BTCUSDT" not in chosen:
        chosen.append("BTCUSDT")
    data: dict[str, dict[str, Series]] = {}
    with ThreadPoolExecutor(max_workers=config.FETCH_WORKERS) as pool:
        futures = {s: pool.submit(load_symbol, client, str(contracts[s]["_api_symbol"]), start, end) for s in chosen}
        for symbol, fut in futures.items():
            series = fut.result()
            if series:
                data[symbol] = series
    return data, tickers, len(chosen)


def _load_vision(n_symbols: int, start: int, end: int) -> tuple[dict[str, dict[str, Series]], dict[str, dict[str, Any]], int]:
    chosen = list(VISION_SYMBOLS[:max(n_symbols, 1)])
    if "BTCUSDT" not in chosen:
        chosen.append("BTCUSDT")
    tickers: dict[str, dict[str, Any]] = {}
    for sym in chosen:
        raw = {"symbol": sym[:-4] + "_USDT", "lastPrice": "1", "riseFallRate": "0", "amount24": "500000000"}
        nt = normalize_ticker(raw)
        if nt:
            tickers[nt["symbol"]] = nt
    data: dict[str, dict[str, Series]] = {}

    def work(sym: str) -> dict[str, Series] | None:
        try:
            raw_rows = load_vision_symbol(sym, start, end)
        except Exception as exc:  # noqa: BLE001
            print(f"VISION DOWNLOAD FAILED | {sym}: {type(exc).__name__}: {exc}")
            return None
        if not raw_rows:
            print(f"VISION NO DATA | {sym}")
            return None
        return {k: Series(v, INTERVALS[k]) for k, v in raw_rows.items()}

    with ThreadPoolExecutor(max_workers=min(4, config.FETCH_WORKERS)) as pool:
        futures = {sym: pool.submit(work, sym) for sym in chosen}
        for sym, fut in futures.items():
            series = fut.result()
            if series:
                data[sym] = series
    return data, tickers, len(chosen)


def run_backtest(client: Any, days: float, n_symbols: int, step_min: int, out_dir: str,
                 start_ts: float | None = None, end_ts: float | None = None,
                 source: str = "kcex") -> dict[str, Any]:
    end = int(end_ts if end_ts else time.time())
    start = int(start_ts) if start_ts else end - int(days * 86400)
    days = (end - start) / 86400.0
    print(f"BACKTEST | window {datetime.fromtimestamp(start, timezone.utc):%Y-%m-%d} -> "
          f"{datetime.fromtimestamp(end, timezone.utc):%Y-%m-%d} | source={source} | {n_symbols} symbols | step {step_min} min")

    data: dict[str, dict[str, Series]] = {}
    tickers: dict[str, dict[str, Any]] = {}
    used = source
    enough = lambda got, asked: got >= max(3, asked // 4)  # noqa: E731
    if source in ("kcex", "auto"):
        data, tickers, asked = _load_kcex(client, n_symbols, start, end)
        print(f"BACKTEST | KCEX data loaded for {len(data)}/{asked} symbols")
        if not enough(len(data), asked):
            if source == "kcex":
                raise RuntimeError(f"too few symbols downloaded ({len(data)}/{asked}); API limit, history depth or network problem")
            print("BACKTEST | KCEX history is not available for this period -> falling back to Binance public data")
            data = {}
    if source == "binance_vision" or (source == "auto" and not data):
        used = "binance_vision"
        data, tickers, asked = _load_vision(n_symbols, start, end)
        print(f"BACKTEST | Binance data loaded for {len(data)}/{asked} symbols")
        if not enough(len(data), asked):
            raise RuntimeError(f"too few symbols downloaded ({len(data)}/{asked}) from Binance public data")
    btc = data.get("BTCUSDT")

    # ---- simulation state ----
    open_trades: list[dict[str, Any]] = []
    closed: list[dict[str, Any]] = []
    cooldown: dict[tuple[str, str], float] = {}
    sl_lock: dict[str, float] = {}
    loss_streak, pause_until = 0, 0.0
    daily: dict[str, float] = {"day": -1.0, "r": 0.0, "pause": 0.0}
    cooldown_s = config.SIGNAL_COOLDOWN_MINUTES * 60
    max_send = min(4, config.MAX_SIGNALS_PER_SCAN)
    rejects: dict[str, int] = {}
    steps = 0
    t = start - (start % 300) + 300
    t0 = time.time()

    def close_trade(sig: dict[str, Any], price: float, t_now: float) -> None:
        result = str(sig["result"])
        price = float(sig["tp3"]) if result == "TP3" else float(price)
        gross = tracker.r_multiple(sig, result, price)
        cost_r = float(sig["cost_ratio"])
        sig["gross_r"], sig["net_r"], sig["closed_at_bt"] = gross, gross - cost_r, t_now
        closed.append(sig)
        day = float(int(t_now // 86400))
        if daily["day"] != day:
            daily["day"], daily["r"] = day, 0.0
        daily["r"] += gross
        if config.DAILY_LOSS_LIMIT_R > 0 and daily["r"] <= -config.DAILY_LOSS_LIMIT_R:
            daily["pause"] = max(daily["pause"], (day + 1) * 86400.0)

    while t <= end:
        steps += 1
        # 1) follow open trades with 5m candles
        for sig in list(open_trades):
            s5 = data[sig["symbol"]]["Min5"]
            lo = bisect.bisect_left(s5.times, float(sig["checked_until"]) - 300)
            hi = bisect.bisect_right(s5.times, t - 300)
            events = tracker.evaluate(sig, s5.candles[lo:hi], t, 300)
            for name, _price, _ts in events:
                if name == "SL":
                    loss_streak += 1
                    sl_lock[sig["symbol"]] = t + config.SYMBOL_SL_LOCK_HOURS * 3600
                elif name in ("TP", "TP1", "TP2", "TP3"):
                    loss_streak = 0
            if sig["status"] == tracker.CLOSED:
                last = events[-1][1] if events else s5.candles[hi - 1]["close"]
                open_trades.remove(sig)
                close_trade(sig, last, t)
            elif t - float(sig["created_at"]) > config.TRACK_MAX_HOURS * 3600:
                sig["status"], sig["result"] = tracker.CLOSED, "EXPIRED"
                open_trades.remove(sig)
                close_trade(sig, s5.candles[hi - 1]["close"], t)
        if loss_streak >= config.LOSS_STREAK_PAUSE_COUNT:
            pause_until, loss_streak = t + config.LOSS_STREAK_PAUSE_MINUTES * 60, 0

        # 2) new signals (not while paused)
        if t >= pause_until and t >= daily["pause"]:
            block_long = block_short = False
            if btc and config.BTC_FILTER_ENABLED:
                b15 = btc["Min15"].upto(t, 40)
                if len(b15) >= 6:
                    chg = (b15[-1]["close"] / b15[-5]["close"] - 1.0) * 100.0
                    block_long, block_short = chg <= -config.BTC_FILTER_MOVE_PCT, chg >= config.BTC_FILTER_MOVE_PCT
            candidates: list[dict[str, Any]] = []
            for symbol, series in data.items():
                c5 = series["Min5"].upto(t, config.KLINE_LIMIT)
                c15 = series["Min15"].upto(t, config.KLINE_LIMIT)
                c1h = series["Min60"].upto(t, config.KLINE_LIMIT)
                if min(len(c5), len(c15), len(c1h)) < 80:
                    continue
                ticker = make_ticker(tickers[symbol], c5, c1h)
                flow, oi_change, _ = merge_flow(ticker, {}, symbol, None, None, {})

                def precheck(direction: str, symbol: str = symbol) -> str | None:
                    if t < sl_lock.get(symbol, 0.0):
                        return "sl_locked"
                    if any(s["symbol"] == symbol and s["direction"] == direction for s in open_trades):
                        return "cooldown_suppressed"
                    if t - cooldown.get((symbol, direction), -1e18) < cooldown_s:
                        return "cooldown_suppressed"
                    return None

                try:
                    cand, reject, _detail = evaluate_symbol(
                        symbol, ticker, c5, c15, c1h, flow, oi_change,
                        block_long=block_long, block_short=block_short, precheck=precheck,
                        btc_c1h=btc["Min60"].upto(t, config.KLINE_LIMIT) if btc else None,
                        apply_trend_gates=False,  # gates are evaluated afterwards on the same signals
                    )
                except Exception as exc:  # noqa: BLE001
                    rejects["errors"] = rejects.get("errors", 0) + 1
                    continue
                if cand is None:
                    rejects[reject] = rejects.get(reject, 0) + 1
                else:
                    candidates.append(cand)
            candidates.sort(key=lambda c: (
                float(c["master_vote"].get("consensus_pct", 0.0)), float(c.get("quality_score", 0.0)),
                float(c["decision"].get("confidence", 0.0)), float(c["ticker"].get("turnover_usdt") or 0.0)),
                reverse=True)
            open_dir = {LONG: 0, SHORT: 0}
            for s in open_trades:
                open_dir[s["direction"]] += 1
            sent = 0
            for cand in candidates:
                if sent >= max_send:
                    break
                if open_dir[cand["direction"]] >= config.MAX_OPEN_SAME_DIRECTION:
                    rejects["corr_capped"] = rejects.get("corr_capped", 0) + 1
                    continue
                risk, symbol, direction = cand["risk"], cand["symbol"], cand["direction"]
                open_dir[direction] += 1
                sent += 1
                cooldown[(symbol, direction)] = t
                open_trades.append({
                    "symbol": symbol, "direction": direction, "group": symbol_group(symbol),
                    "entry": float(risk["entry"]), "sl": float(risk["sl"]), "sl_initial": float(risk["sl"]),
                    "tp1": float(risk["tp1"]), "tp2": float(risk["tp2"]), "tp3": float(risk["tp3"]),
                    "status": tracker.OPEN, "tp_hit": 0, "created_at": t, "checked_until": t,
                    "risk_pct": float(risk["risk_pct"]),
                    "cost_ratio": (2 * config.TAKER_FEE_PCT + config.ASSUMED_SLIPPAGE_PCT) / max(1e-9, float(risk["risk_pct"])),
                    "triggers": "|".join(cand.get("triggers") or []),
                    "votes_pct": float(cand["master_vote"].get("consensus_pct", 0.0)),
                    "trend": dict(cand.get("trend") or {}),
                })
        if steps % 200 == 0:
            print(f"BACKTEST PROGRESS | step {steps} | signals so far {len(closed) + len(open_trades)} | {time.time() - t0:.0f}s")
        t += step_min * 60

    # trades still open at the end are reported separately
    for trade in closed:
        trade["grid"] = replay_grid(trade, data[trade["symbol"]]["Min5"])
    covered = sorted((end - series["Min5"].candles[0]["time"]) / 86400.0 for series in data.values())
    report = summarize(closed, open_trades, rejects, days, len(data), covered_days=covered[len(covered) // 2])
    report["window"] = f"{datetime.fromtimestamp(start, timezone.utc):%Y-%m-%d} → {datetime.fromtimestamp(end, timezone.utc):%Y-%m-%d}"
    report["source"] = used
    write_outputs(closed, report, out_dir)
    return report


def grid_rrs() -> list[float]:
    values = []
    for part in str(config.GRID_RRS).split(","):
        try:
            values.append(float(part))
        except ValueError:
            continue
    if config.TARGET_RR not in values:
        values.append(float(config.TARGET_RR))
    return sorted(set(values))


def replay_grid(trade: dict[str, Any], series5: Series) -> dict[float, tuple[str, float]]:
    """Replay one signal for every risk:reward target. Returns {rr: (outcome, net_r)}.

    outcome: "TP", "SL" or "EXP" (nothing hit within TRACK_MAX_HOURS, closed at market).
    Stop wins if stop and target are inside the same 5m candle.
    """
    entry, sl = float(trade["entry"]), float(trade["sl_initial"])
    risk = abs(entry - sl)
    long_side = trade["direction"] == LONG
    lo = bisect.bisect_left(series5.times, float(trade["created_at"]))
    n_candles = int(config.TRACK_MAX_HOURS * 3600 / 300)
    window = series5.candles[lo:lo + n_candles]
    cost = float(trade["cost_ratio"])
    out: dict[float, tuple[str, float]] = {}
    for rr in grid_rrs():
        target = entry + rr * risk if long_side else entry - rr * risk
        result: tuple[str, float] | None = None
        for c in window:
            stop_hit = c["low"] <= sl if long_side else c["high"] >= sl
            tp_hit = c["high"] >= target if long_side else c["low"] <= target
            if stop_hit:
                result = ("SL", -1.0 - cost)
                break
            if tp_hit:
                result = ("TP", rr - cost)
                break
        if result is None:
            if window:
                last = window[-1]["close"]
                move = (last - entry) if long_side else (entry - last)
                result = ("EXP", move / risk - cost)
            else:
                result = ("EXP", -cost)
        out[rr] = result
    return out


def _pf(values: list[float]) -> float:
    wins = sum(v for v in values if v > 0)
    losses = -sum(v for v in values if v < 0)
    return wins / losses if losses else float("inf")


def _max_dd(values: list[float]) -> float:
    peak = cum = worst = 0.0
    for v in values:
        cum += v
        peak = max(peak, cum)
        worst = max(worst, peak - cum)
    return worst


FILTER_SETS: dict[str, list[str]] = {
    "بدون فیلتر ترند": [],
    "ema200": ["ema200"],
    "tsmom": ["tsmom"],
    "ema200+tsmom": ["ema200", "tsmom"],
    "ema200+tsmom+btc": ["ema200", "tsmom", "btc"],
    "همه (+donchian)": ["ema200", "tsmom", "donchian", "btc"],
}


def _t_stat(values: list[float]) -> float:
    """Average / standard error: how many 'noise units' the average result is above zero."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    se = (var / n) ** 0.5
    return mean / se if se > 0 else 0.0


def cell_stats(trades: list[dict[str, Any]], gates: list[str], rr: float) -> dict[str, float]:
    chosen = [t for t in trades if all(t.get("trend", {}).get(g, False) for g in gates)]
    outcomes = [t["grid"][rr] for t in chosen if rr in t.get("grid", {})]
    n = len(outcomes)
    wins = sum(1 for o, _ in outcomes if o == "TP")
    losses = sum(1 for o, _ in outcomes if o == "SL")
    expired = n - wins - losses
    nets = [r for _, r in outcomes]
    return {
        "n": n, "wins": wins, "losses": losses, "expired": expired,
        "win_rate": wins / (wins + losses) if wins + losses else 0.0,
        "avg_r": sum(nets) / n if n else 0.0, "total_r": sum(nets),
        "pf": _pf(nets), "max_dd": _max_dd(nets),
        "t_stat": _t_stat(nets),
        "avg_cost": (sum(float(t["cost_ratio"]) for t in chosen) / len(chosen)) if chosen else 0.0,
    }


def summarize(closed: list[dict[str, Any]], still_open: list[dict[str, Any]], rejects: dict[str, int],
              days: float, symbols: int, covered_days: float | None = None) -> dict[str, Any]:
    closed = sorted(closed, key=lambda s: s["closed_at_bt"])
    n = len(closed)
    positive = sum(1 for s in closed if s["result"] == "TP" or int(s["tp_hit"]) >= 1)
    negative = sum(1 for s in closed if s["result"] == "SL" and int(s["tp_hit"]) == 0)
    nets = [s["net_r"] for s in closed]

    def group_stats(key) -> dict[str, dict[str, float]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for s in closed:
            groups.setdefault(str(key(s)), []).append(s)
        return {k: {"n": len(v), "tp1_rate": sum(1 for s in v if s["result"] == "TP" or int(s["tp_hit"]) >= 1) / len(v),
                    "avg_net_r": sum(s["net_r"] for s in v) / len(v)} for k, v in sorted(groups.items())}

    report: dict[str, Any] = {
        "days": days, "covered_days": covered_days if covered_days is not None else days,
        "symbols": symbols, "signals": n, "still_open": len(still_open),
        "positive_tp1_plus": positive, "negative_sl": negative,
        "tp2_plus": sum(1 for s in closed if int(s["tp_hit"]) >= 2),
        "tp3": sum(1 for s in closed if s["result"] == "TP3"),
        "breakeven": sum(1 for s in closed if s["result"] == "BE"),
        "expired": sum(1 for s in closed if s["result"] == "EXPIRED"),
        "tp1_rate": positive / n if n else 0.0,
        "avg_net_r": sum(nets) / n if n else 0.0, "total_net_r": sum(nets),
        "profit_factor": _pf(nets), "max_drawdown_r": _max_dd(nets),
        "by_direction": group_stats(lambda s: s["direction"]),
        "by_group": group_stats(lambda s: s["group"]),
        "by_trigger": group_stats(lambda s: (s["triggers"].split("|")[0] if s["triggers"] else "-")),
        "by_hour6": group_stats(lambda s: f"{int((s['created_at'] % 86400) // 21600) * 6:02d}-{int((s['created_at'] % 86400) // 21600) * 6 + 6:02d}h"),
        "rejects": rejects,
    }
    by_symbol: dict[str, float] = {}
    for s in closed:
        by_symbol[s["symbol"]] = by_symbol.get(s["symbol"], 0.0) + s["net_r"]
    ordered = sorted(by_symbol.items(), key=lambda kv: kv[1])
    report["worst_symbols"] = ordered[:5]
    report["best_symbols"] = ordered[-5:][::-1]

    # ---- research matrix: gate set x risk:reward, in-sample vs out-of-sample ----
    trades_with_grid = [s for s in closed if s.get("grid")]
    rr_list = grid_rrs()
    report["rr_list"] = rr_list
    if trades_with_grid:
        t_first = min(s["created_at"] for s in trades_with_grid)
        t_last = max(s["created_at"] for s in trades_with_grid)
        split = t_last - (t_last - t_first) * config.OOS_FRACTION
    else:
        split = 0.0
    insample = [s for s in trades_with_grid if s["created_at"] < split]
    oos = [s for s in trades_with_grid if s["created_at"] >= split]
    matrix: dict[str, dict[float, dict[str, dict[str, float]]]] = {}
    best = None
    for name, gates in FILTER_SETS.items():
        matrix[name] = {}
        for rr in rr_list:
            ins, out = cell_stats(insample, gates, rr), cell_stats(oos, gates, rr)
            allp = cell_stats(trades_with_grid, gates, rr)
            matrix[name][rr] = {"in": ins, "out": out, "all": allp}
            if ins["n"] >= config.MIN_TRADES_FOR_PICK and (best is None or ins["avg_r"] > best[3]["avg_r"]):
                best = (name, rr, gates, ins, out)
    report["matrix"] = matrix
    report["pick"] = None if best is None else {"filter": best[0], "rr": best[1], "in": best[3], "out": best[4]}
    live_gates = [g for g in config.TREND_GATE_SET.split(",") if g.strip()] if config.TREND_GATES_ENABLED else []
    report["live_cell"] = {
        "gates": live_gates, "rr": float(config.TARGET_RR),
        "all": cell_stats(trades_with_grid, live_gates, float(config.TARGET_RR)),
        "out": cell_stats(oos, live_gates, float(config.TARGET_RR)),
    }
    # ---- extra robustness analyses for the live setting ----
    rr_live = float(config.TARGET_RR)
    live_trades = [t for t in trades_with_grid if all(t.get("trend", {}).get(g, False) for g in live_gates) and rr_live in t["grid"]]
    months: dict[str, float] = {}
    for t in live_trades:
        key = datetime.fromtimestamp(t["created_at"], timezone.utc).strftime("%Y-%m")
        months[key] = months.get(key, 0.0) + t["grid"][rr_live][1]
    report["monthly"] = {"months": len(months), "positive": sum(1 for v in months.values() if v > 0), "detail": dict(sorted(months.items()))}
    per_symbol: dict[str, float] = {}
    for t in live_trades:
        per_symbol[t["symbol"]] = per_symbol.get(t["symbol"], 0.0) + t["grid"][rr_live][1]
    total_live = sum(per_symbol.values())
    top3 = sum(sorted(per_symbol.values(), reverse=True)[:3])
    report["top3_share"] = (top3 / total_live) if total_live > 0 else None
    live_all = report["live_cell"]["all"]
    report["stress_avg_r"] = live_all["avg_r"] - live_all["avg_cost"]  # costs doubled

    def live_group(key) -> dict[str, dict[str, float]]:
        groups: dict[str, list[tuple[str, float]]] = {}
        for t in live_trades:
            groups.setdefault(str(key(t)), []).append(t["grid"][rr_live])
        out_groups = {}
        for name, outcomes in sorted(groups.items()):
            w = sum(1 for o, _ in outcomes if o == "TP")
            l = sum(1 for o, _ in outcomes if o == "SL")
            out_groups[name] = {"n": len(outcomes), "win_rate": w / (w + l) if w + l else 0.0,
                                "avg_r": sum(r for _, r in outcomes) / len(outcomes)}
        return out_groups

    weekdays = ["دوشنبه", "سه‌شنبه", "چهارشنبه", "پنجشنبه", "جمعه", "شنبه", "یکشنبه"]
    report["live_by_weekday"] = live_group(lambda t: weekdays[datetime.fromtimestamp(t["created_at"], timezone.utc).weekday()])
    report["live_by_stop"] = live_group(lambda t: "حد ضرر کم (<0.8٪)" if t["risk_pct"] < 0.8 else ("متوسط (0.8-1.5٪)" if t["risk_pct"] <= 1.5 else "گشاد (>1.5٪)"))
    report["live_by_direction"] = live_group(lambda t: t["direction"])
    report["split_in_n"], report["split_out_n"] = len(insample), len(oos)
    report["avg_cost_r"] = (sum(float(s["cost_ratio"]) for s in closed) / n) if n else 0.05
    return report


def write_outputs(closed: list[dict[str, Any]], report: dict[str, Any], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    fields = ["symbol", "direction", "group", "created_at", "entry", "sl_initial", "tp1", "result", "tp_hit",
              "gross_r", "net_r", "risk_pct", "votes_pct", "triggers", "ema200", "tsmom", "donchian", "btc"]
    with open(os.path.join(out_dir, "backtest_trades.csv"), "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for s in sorted(closed, key=lambda x: x["created_at"]):
            row = dict(s)
            for gate in ("ema200", "tsmom", "donchian", "btc"):
                row[gate] = int(bool(s.get("trend", {}).get(gate, False)))
            writer.writerow(row)
    with open(os.path.join(out_dir, "backtest_matrix.csv"), "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filter", "rr", "period", "n", "wins", "losses", "expired", "win_rate", "avg_r", "total_r", "profit_factor"])
        for name, by_rr in report.get("matrix", {}).items():
            for rr, periods in by_rr.items():
                for period, c in periods.items():
                    writer.writerow([name, rr, period, c["n"], c["wins"], c["losses"], c["expired"],
                                     f"{c['win_rate']:.3f}", f"{c['avg_r']:.3f}", f"{c['total_r']:.2f}", f"{c['pf']:.2f}"])
    with open(os.path.join(out_dir, "backtest_report.txt"), "w", encoding="utf-8") as handle:
        handle.write(format_report(report, full=True))


def _cell_line(label: str, c: dict[str, float]) -> str:
    if not c["n"]:
        return f"{label}: بدون سیگنال"
    return (f"{label}: {c['n']} سیگنال | ✅ {c['wins']} | ❌ {c['losses']} | ⌛ {c['expired']} | "
            f"برد {c['win_rate'] * 100:.0f}٪ | میانگین {c['avg_r']:+.2f}R | جمع {c['total_r']:+.1f}R")


def format_report(r: dict[str, Any], full: bool = True) -> str:
    live = r.get("live_cell", {})
    rr = live.get("rr", config.TARGET_RR)
    gates = "+".join(live.get("gates", [])) or "بدون فیلتر ترند"
    avg_cost = r.get("avg_cost_r", 0.05)
    breakeven = (1 + avg_cost) / (1 + rr) * 100
    lines = [
        f"بک‌تست: {r['covered_days']:.0f} روز داده (درخواست {r['days']:g}) | {r['symbols']} ارز | همان منطق ربات",
        f"بازه: {r.get('window', '-')} | منبع داده: {'صرافی KCEX' if r.get('source') != 'binance_vision' else 'داده‌ی عمومی Binance (KCEX تاریخچه‌ی این بازه را نداشت یا انتخاب شد)'}",
        "━━━━━━━━━━━━━━━━━━━━━━",
        f"تنظیم فعلی ربات: یک هدف، ریسک:سود = 1:{rr:g} | فیلتر ترند: {gates}",
        f"برای سودآوری، نرخ برد باید بیشتر از {breakeven:.0f}٪ باشد (بعد از هزینه).",
        "",
    ]
    if live:
        lines.append(_cell_line("کل دوره", live["all"]))
        lines.append(_cell_line("فقط دوره‌ی تست (خارج از نمونه)", live["out"]))
    if live and live["all"]["n"]:
        stress = r.get("stress_avg_r", 0.0)
        lines.append(f"اگر هزینه‌ها ۲ برابر شود: میانگین {stress:+.2f}R " + ("(هنوز مثبت)" if stress > 0 else "(منفی می‌شود؛ حساس به هزینه)"))
        mo = r.get("monthly", {})
        if mo.get("months"):
            lines.append(f"ماه‌های مثبت: {mo['positive']} از {mo['months']}")
        share = r.get("top3_share")
        if share is not None:
            lines.append(f"سهم ۳ نماد برتر از کل سود: {share * 100:.0f}٪" + (" (وابسته به چند ارز)" if share > 0.6 else ""))
    pick = r.get("pick")
    lines.append("")
    if pick:
        lines.append(f"بهترین ترکیب در دوره‌ی آموزش: {pick['filter']} با ریسک:سود 1:{pick['rr']:g}")
        lines.append(_cell_line("  آموزش", pick["in"]))
        lines.append(_cell_line("  تست (دیده‌نشده)", pick["out"]))
        neighbors = r.get("matrix", {}).get(pick["filter"], {})
        if neighbors:
            lines.append("  همسایه‌ها در دوره‌ی تست: " + " | ".join(f"1:{k:g} → {v['out']['avg_r']:+.2f}R" for k, v in neighbors.items()))
        t_out = pick["out"].get("t_stat", 0.0)
        ok = pick["in"]["avg_r"] > 0 and pick["out"]["n"] >= 50 and pick["out"]["avg_r"] > 0 and t_out >= 1.64
        lines.append(f"آماره‌ی اطمینان تست: {t_out:.2f} (برای قابل‌اعتماد بودن باید ≥ 1.64 و حداقل ۵۰ سیگنال باشد)")
        if ok:
            lines.append("✅ در دوره‌ی تست هم مثبت و از نظر آماری معنادار؛ نشانه‌ی خوب (هنوز تضمین نیست).")
        elif pick["out"]["avg_r"] > 0:
            lines.append("⚠️ در دوره‌ی تست کمی مثبت است ولی با نویسه (شانس) قابل تشخیص نیست؛ هنوز اعتماد نکنید.")
        else:
            lines.append("❌ در دوره‌ی تست مثبت نماند؛ این ترکیب قابل اعتماد نیست.")
    else:
        lines.append("هیچ ترکیبی نمونه‌ی کافی (حداقل %d سیگنال) در دوره‌ی آموزش نداشت." % config.MIN_TRADES_FOR_PICK)
    lines += [
        "",
        "محدودیت‌ها: داده‌ی تاریخی اوردربوک/OI/فاندینگ نبود؛ ارزها همان پرگردش‌های امروزند؛ ورود روی بسته‌شدن کندل ۵m؛ اسپرد حساب نشده؛ اگر SL و TP در یک کندل باشند SL فرض شده؛ انتخاب بهترین ترکیب از بین چندین ترکیب خودش خطای انتخاب دارد، پس فقط دوره‌ی تست معتبر است.",
        "نتیجه‌ی گذشته تضمین آینده نیست.",
    ]
    if not full:
        return "\n".join(lines)
    lines += ["", "━━━ جدول کامل: فیلتر × ریسک:سود (آموزش | تست) ━━━"]
    for name, by_rr in r.get("matrix", {}).items():
        lines.append(f"[{name}]")
        for rr_value, periods in by_rr.items():
            i, o = periods["in"], periods["out"]
            lines.append(f"  1:{rr_value:g}  آموزش {i['n']}س {i['avg_r']:+.2f}R برد{i['win_rate'] * 100:.0f}٪ | تست {o['n']}س {o['avg_r']:+.2f}R برد{o['win_rate'] * 100:.0f}٪")
    mo = r.get("monthly", {})
    if mo.get("detail"):
        lines += ["", "━━━ نتیجه‌ی ماهانه‌ی تنظیم فعلی (R) ━━━"] + [f"  {m}: {v:+.1f}R" for m, v in mo["detail"].items()]
    for title, key in (("جهت", "live_by_direction"), ("روز هفته", "live_by_weekday"), ("عرض حد ضرر", "live_by_stop")):
        if r.get(key):
            lines.append(f"تنظیم فعلی بر اساس {title}:")
            for name, v in r[key].items():
                lines.append(f"  {name}: {v['n']} سیگنال | برد {v['win_rate'] * 100:.0f}٪ | میانگین {v['avg_r']:+.2f}R")
    lines += ["", "━━━ جزئیات تنظیم فعلی ━━━",
              f"سیگنال بسته‌شده: {r['signals']} (باز: {r['still_open']}) | مثبت {r['positive_tp1_plus']} | منفی {r['negative_sl']} | منقضی {r['expired']}",
              f"میانگین {r['avg_net_r']:+.2f}R | جمع {r['total_net_r']:+.1f}R | PF {r['profit_factor']:.2f} | بیشترین افت {r['max_drawdown_r']:.1f}R"]
    for title, key in (("جهت", "by_direction"), ("گروه", "by_group"), ("تریگر", "by_trigger"), ("ساعت UTC", "by_hour6")):
        lines.append(f"بر اساس {title}:")
        for name, v in r[key].items():
            lines.append(f"  {name}: {v['n']} سیگنال | مثبت {v['tp1_rate'] * 100:.0f}٪ | میانگین {v['avg_net_r']:+.2f}R")
    lines.append("بدترین نمادها: " + ", ".join(f"{sym} {v:+.1f}R" for sym, v in r["worst_symbols"]))
    lines.append("بهترین نمادها: " + ", ".join(f"{sym} {v:+.1f}R" for sym, v in r["best_symbols"]))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=float, default=30)
    parser.add_argument("--symbols", type=int, default=40)
    parser.add_argument("--step-min", type=int, default=15)
    parser.add_argument("--start", default="", help="window start, YYYY-MM-DD (UTC)")
    parser.add_argument("--end", default="", help="window end, YYYY-MM-DD (UTC)")
    parser.add_argument("--source", default="kcex", choices=["kcex", "binance_vision", "auto"])
    parser.add_argument("--out", default="backtest_out")
    parser.add_argument("--telegram", action="store_true")
    args = parser.parse_args()
    def to_ts(text: str) -> float | None:
        return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() if text else None

    report = run_backtest(ThrottledKcexClient(), args.days, args.symbols, args.step_min, args.out,
                          start_ts=to_ts(args.start), end_ts=(to_ts(args.end) + 86399) if args.end else None,
                          source=args.source)
    text = format_report(report, full=False)
    full_text = format_report(report, full=True)
    print(full_text)
    # 1) Always show the report on the GitHub run page (Summary tab), no Telegram needed.
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        try:
            with open(summary_path, "a", encoding="utf-8") as handle:
                handle.write("```\n" + full_text + "\n```\n")
        except OSError as exc:
            print(f"SUMMARY WRITE ERROR | {exc}")
    # 2) Telegram: plain text in chunks (no HTML parsing problems).
    if args.telegram:
        if not (os.getenv("TELEGRAM_TOKEN") and os.getenv("TELEGRAM_CHAT_ID")):
            print("TELEGRAM SKIPPED | TELEGRAM_TOKEN / TELEGRAM_CHAT_ID secrets are missing")
        else:
            import html
            from telegram_sender import send_message
            chunks, current = [], ""
            for line in text.split("\n"):
                if len(current) + len(line) + 1 > 3000:
                    chunks.append(current)
                    current = ""
                current += line + "\n"
            if current.strip():
                chunks.append(current)
            for i, chunk in enumerate(chunks, 1):
                try:
                    send_message(html.escape(chunk))
                    print(f"TELEGRAM SENT | part {i}/{len(chunks)}")
                    time.sleep(1)
                except Exception as exc:  # noqa: BLE001
                    print(f"TELEGRAM ERROR | part {i}: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
