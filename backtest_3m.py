#!/usr/bin/env python3
"""Three-month, zero-fee replay of bot.py.

The bot's own ``evaluate_symbol`` (votes, support/resistance filter, pullback,
breakout, cooldowns, state handling) is executed unchanged on historical
candles.  The only thing replaced is the data source: ``bot.fetch_klines`` is
patched to return the candles that were already CLOSED at the simulated scan
time, so nothing from the future can leak into a decision.

Simulated scan = every closed 4H candle (the bot's cron runs every 4 hours).
Trade handling mirrors main()/monitor_trades():
  * a same-direction open trade blocks a new one until TP1 is hit
  * an opposite signal closes the open trade at the candle close (REVERSED)
  * SL is checked before TPs inside one candle (conservative)
  * trades older than MAX_TRADE_AGE_HOURS are closed at the candle close

Costs: fees and slippage are zero by design.  Entry = close of the signal candle.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import bot

SECONDS = {"Day1": 86400, "Hour4": 14400}
SCAN_DELAY_SECONDS = 420          # cron runs a few minutes after the candle closes
KLINE_CHUNK = 900                 # candles per API request

BT_DAYS = int(os.getenv("BT_DAYS", "90"))
BT_WARMUP_DAYS = int(os.getenv("BT_WARMUP_DAYS", "10"))
BT_WORKERS = max(1, int(os.getenv("BT_WORKERS", str(os.cpu_count() or 2))))
BT_CACHE_DIR = Path(os.getenv("BT_CACHE_DIR", "backtest_cache"))
BT_OUT_DIR = Path(os.getenv("BT_OUT_DIR", "backtest_3m_results"))
BT_USE_CACHE = os.getenv("BT_USE_CACHE", "1").strip().lower() in ("1", "true", "yes")

# --------------------------------------------------------------------------- #
# Exit models.  Fractions are {target number: share of the position}.
# --------------------------------------------------------------------------- #
MODELS: dict[str, tuple[str, dict[int, float], bool]] = {
    "bot": ("منطق خود ربات: SL ثابت، خروج کامل در TP3", {3: 1.0}, False),
    "scale": ("خروج پله‌ای ⅓ در هر TP، SL ثابت", {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}, False),
    "scale_be": ("خروج پله‌ای ⅓ + SL به نقطه ورود بعد از TP1", {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}, True),
    "tp1": ("خروج کامل در TP1", {1: 1.0}, False),
    "tp2": ("خروج کامل در TP2", {2: 1.0}, False),
}

# Process-local data feed (filled before the worker pool forks).
FEED_DATA: dict[tuple[str, str], pd.DataFrame] = {}
FEED_TS: dict[tuple[str, str], np.ndarray] = {}
FEED_NOW = 0


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _parse_kline(data: Any, symbol: str, interval: str) -> pd.DataFrame:
    if isinstance(data, dict):
        keys = ["time", "open", "high", "low", "close", "vol"]
        missing = [k for k in keys if k not in data]
        if missing:
            raise RuntimeError(f"{symbol} {interval}: response missing fields {missing}")
        df = pd.DataFrame({k: data[k] for k in keys}).rename(columns={"vol": "volume"})
    elif isinstance(data, list):
        df = pd.DataFrame(data)
        if df.shape[1] < 6:
            raise RuntimeError(f"{symbol} {interval}: unexpected kline row shape")
        df = df.iloc[:, :6]
        df.columns = ["time", "open", "high", "low", "close", "volume"]
    else:
        raise RuntimeError(f"{symbol} {interval}: unexpected kline format")
    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.dropna()


def fetch_range(symbol: str, interval: str, start: int, end: int) -> pd.DataFrame:
    """Download candles in [start, end] (unix seconds), paging through the API."""
    seconds = SECONDS[interval]
    url = f"{bot.BASE_URL}/api/v1/contract/kline/{symbol}"
    parts: list[pd.DataFrame] = []
    cursor = start
    while cursor < end:
        stop = min(end, cursor + KLINE_CHUNK * seconds)
        try:
            payload = bot._request_kline(url, {"interval": interval, "start": cursor, "end": stop}, symbol, interval)
            parts.append(_parse_kline(payload["data"], symbol, interval))
        except RuntimeError as exc:
            # A window before the coin was listed has no candles: that is normal.
            if "no candle data" not in str(exc):
                raise
        cursor = stop
    if not parts:
        raise RuntimeError(f"{symbol} {interval}: no candles in the requested range")
    df = pd.concat(parts).sort_values("time").drop_duplicates("time")
    return df.reset_index(drop=True)


def load_symbol_data(symbol: str, interval: str, start: int, end: int) -> pd.DataFrame:
    BT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = BT_CACHE_DIR / f"{symbol}_{interval}_{start}_{end}.csv"
    if BT_USE_CACHE and cache.exists():
        return pd.read_csv(cache)
    df = fetch_range(symbol, interval, start, end)
    df.to_csv(cache, index=False)
    return df


def install_feed(symbol: str, interval: str, raw: pd.DataFrame) -> None:
    seconds = SECONDS[interval]
    raw = raw.sort_values("time").drop_duplicates("time")
    ts = raw["time"].to_numpy(dtype="int64")
    frame = raw.drop(columns=["time"]).astype(float)
    frame.index = pd.to_datetime(ts, unit="s", utc=True)
    frame.index.name = "time"
    FEED_DATA[(symbol, interval)] = frame
    FEED_TS[(symbol, interval)] = ts
    _ = seconds


def fake_fetch_klines(symbol: str, interval: str, bars: int) -> pd.DataFrame:
    """Drop-in for bot.fetch_klines: only candles closed at FEED_NOW, newest ``bars`` + a few."""
    seconds = SECONDS[interval]
    ts = FEED_TS[(symbol, interval)]
    closed = int(np.searchsorted(ts + seconds, FEED_NOW, side="right"))
    first = max(0, closed - (bars + 4))
    out = FEED_DATA[(symbol, interval)].iloc[first:closed]
    minimum = 205 if interval == "Hour4" else 220
    if len(out) < minimum:
        raise bot.InsufficientHistory(f"{symbol} {interval}: not enough CLOSED candles ({len(out)}; minimum {minimum})")
    return out.copy()


# --------------------------------------------------------------------------- #
# Exit simulation
# --------------------------------------------------------------------------- #
def model_r(
    direction: str, entry: float, stop: float, tps: tuple[float, float, float], risk: float,
    highs: np.ndarray, lows: np.ndarray, end_price: float,
    fractions: dict[int, float], be_after_tp1: bool,
) -> float:
    """Result of one trade in R (risk units) under one exit model, with zero costs.

    Candles are walked in order; inside a candle the stop is checked first.  A
    stop moved to entry after TP1 only applies from the next candle.  Whatever is
    still open after the last candle exits at ``end_price``.
    """
    sign = 1.0 if direction == "LONG" else -1.0
    remaining = dict(fractions)
    result = 0.0
    for high, low in zip(highs, lows):
        stopped = low <= stop if sign > 0 else high >= stop
        if stopped:
            return result + sum(remaining.values()) * sign * (stop - entry) / risk
        moved_stop = False
        for number in sorted(remaining):
            target = tps[number - 1]
            if (high >= target) if sign > 0 else (low <= target):
                result += remaining.pop(number) * sign * (target - entry) / risk
                if number == 1 and be_after_tp1:
                    moved_stop = True
        if moved_stop:
            stop = entry
        if not remaining:
            return result
    return result + sum(remaining.values()) * sign * (end_price - entry) / risk


def _close_trade(trade: dict[str, Any], kind: str, end_i: int, end_price: float,
                 highs: np.ndarray, lows: np.ndarray, ts4: np.ndarray) -> dict[str, Any]:
    walk = slice(trade["entry_i"] + 1, end_i + 1)
    tps = (trade["tp1"], trade["tp2"], trade["tp3"])
    row = {k: v for k, v in trade.items() if k not in ("entry_i",)}
    row.update({
        "end_kind": kind,
        "end_time": pd.Timestamp(int(ts4[end_i]) + SECONDS["Hour4"], unit="s", tz="UTC").isoformat(),
        "end_price": float(end_price),
        "bars_held": int(end_i - trade["entry_i"]),
    })
    for name, (_, fractions, be) in MODELS.items():
        row[f"r_{name}"] = model_r(
            trade["direction"], trade["entry"], trade["stop_loss"], tps, trade["risk_distance"],
            highs[walk], lows[walk], end_price, fractions, be,
        )
    return row


def simulate_symbol(args: tuple[str, int, int, int]) -> dict[str, Any]:
    """Replay one symbol from ``warm_from`` to ``scan_to`` exactly like consecutive bot runs."""
    global FEED_NOW
    symbol, warm_from, scan_from, scan_to = args
    ts4 = FEED_TS[(symbol, "Hour4")]
    frame = FEED_DATA[(symbol, "Hour4")]
    highs, lows, closes = (frame[c].to_numpy(dtype=float) for c in ("high", "low", "close"))
    stats = {"scans": 0, "skipped": 0, "errors": 0, "signals": 0, "blocked_same_dir": 0, "reversed": 0}
    last_states: dict[str, Any] = {}
    pullback_last: dict[str, str] = {}
    local_state: dict[str, Any] = {"pullback_last": pullback_last}
    sent_ids: set[str] = set()
    open_trades: list[dict[str, Any]] = []
    done: list[dict[str, Any]] = []
    last_i = -1

    for i in range(len(ts4)):
        close_time = int(ts4[i]) + SECONDS["Hour4"]
        if close_time < warm_from or close_time > scan_to:
            continue
        FEED_NOW = close_time + SCAN_DELAY_SECONDS
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                signals, observed = bot.evaluate_symbol(symbol, last_states, False, pullback_last)
        except bot.InsufficientHistory:
            stats["skipped"] += 1
            continue
        except Exception:  # noqa: BLE001 - counted and reported, never silent
            stats["errors"] += 1
            continue
        stats["scans"] += 1
        last_i = i

        # --- same bookkeeping as main() ------------------------------------
        new_last = dict(last_states)
        for key, current in observed.items():
            previous = last_states.get(key)
            try:
                previous_value = int(previous) if previous is not None else None
            except (TypeError, ValueError):
                previous_value = None
            if current == 0 or current == previous_value:
                new_last[key] = current
        fresh: list[dict[str, Any]] = []
        for signal in signals:
            if signal["id"] in sent_ids:
                bot.consume_signal(signal, sent_ids, new_last, local_state)
            else:
                fresh.append(signal)

        # --- monitor open trades on the candle that just closed -------------
        for trade in list(open_trades):
            if trade["entry_i"] >= i:
                continue
            long_side = trade["direction"] == "LONG"
            high, low = highs[i], lows[i]
            if (low <= trade["stop_loss"]) if long_side else (high >= trade["stop_loss"]):
                done.append(_close_trade(trade, "SL_HIT", i, trade["stop_loss"], highs, lows, ts4))
                open_trades.remove(trade)
                continue
            for number in (1, 2, 3):
                target = trade[f"tp{number}"]
                if ((high >= target) if long_side else (low <= target)) and not trade.get(f"tp{number}_hit"):
                    trade[f"tp{number}_hit"] = True
            if trade.get("tp3_hit"):
                done.append(_close_trade(trade, "TP3_HIT", i, trade["tp3"], highs, lows, ts4))
                open_trades.remove(trade)
        for trade in list(open_trades):
            if bot.MAX_TRADE_AGE_HOURS > 0 and (int(ts4[i]) - int(ts4[trade["entry_i"]])) >= bot.MAX_TRADE_AGE_HOURS * 3600:
                done.append(_close_trade(trade, "EXPIRED", i, closes[i], highs, lows, ts4))
                open_trades.remove(trade)

        # --- new signals -----------------------------------------------------
        if fresh:
            stats["signals"] += len(fresh)
            packets, _ = bot.build_trade_packets(symbol, fresh, "BT", 0)
            packets = [
                p for p in packets
                if not any(t["direction"] == p["direction"] and not t.get("tp1_hit") for t in open_trades)
            ]
            if not packets:
                stats["blocked_same_dir"] += 1
            else:
                opposite = [t for t in open_trades if t["direction"] != packets[0]["direction"]]
                if opposite:
                    for trade in opposite:
                        done.append(_close_trade(trade, "REVERSED", i, closes[i], highs, lows, ts4))
                        open_trades.remove(trade)
                    stats["reversed"] += len(opposite)
                else:
                    for packet in packets:
                        kinds = {str(tid).split(":")[1] for tid in packet["trigger_ids"]}
                        kind = "PULLBACK" if "PULLBACK" in kinds else "BREAKOUT" if "BREAKOUT" in kinds else "REGULAR"
                        open_trades.append({
                            "symbol": symbol,
                            "direction": packet["direction"],
                            "kind": kind,
                            "entry_time": pd.Timestamp(close_time, unit="s", tz="UTC").isoformat(),
                            "in_window": close_time >= scan_from,
                            "entry": float(packet["entry"]),
                            "stop_loss": float(packet["stop_loss"]),
                            "tp1": float(packet["tp1"]), "tp2": float(packet["tp2"]), "tp3": float(packet["tp3"]),
                            "risk_distance": float(packet["risk_distance"]),
                            "risk_pct": float(packet["risk_distance"]) / float(packet["entry"]) * 100.0,
                            "long_pct": packet["long_pct"], "short_pct": packet["short_pct"],
                            "triggers": "|".join(packet["strategy_labels"]),
                            "votes": json.dumps(packet["strategy_votes"], ensure_ascii=False),
                            "golden_score": int(packet.get("golden_score", 0)),
                            "golden_reasons": "|".join(packet.get("golden_reasons", [])),
                            "entry_i": i, "tp1_hit": False, "tp2_hit": False, "tp3_hit": False,
                        })
            for signal in fresh:
                bot.consume_signal(signal, sent_ids, new_last, local_state)
        last_states = new_last

    for trade in open_trades:  # still open when the data ends: marked to market, reported separately
        if last_i >= 0:
            done.append(_close_trade(trade, "OPEN_AT_END", last_i, closes[last_i], highs, lows, ts4))
    return {"symbol": symbol, "trades": done, "stats": stats}


# --------------------------------------------------------------------------- #
# Statistics + report
# --------------------------------------------------------------------------- #
def r_stats(r: np.ndarray, order: np.ndarray, pct: np.ndarray) -> dict[str, float]:
    n = len(r)
    if n == 0:
        return {"n": 0}
    gain, loss = float(r[r > 0].sum()), float(-r[r < 0].sum())
    curve = np.concatenate([[0.0], np.cumsum(r[np.argsort(order, kind="stable")])])
    drawdown = float((np.maximum.accumulate(curve) - curve).max())
    rng = np.random.default_rng(7)
    means = r[rng.integers(0, n, size=(5000, n))].mean(axis=1)
    return {
        "n": n, "win_pct": 100.0 * float((r > 0).sum()) / n, "avg_r": float(r.mean()), "total_r": float(r.sum()),
        "pf": gain / loss if loss > 0 else math.inf, "max_dd_r": drawdown,
        "ci_lo": float(np.percentile(means, 2.5)), "ci_hi": float(np.percentile(means, 97.5)),
        "p_not_profitable": float((means <= 0).mean()),
        "avg_pct_of_price": float((r * pct).mean()),
    }


def _fmt(s: dict[str, float]) -> str:
    if not s.get("n"):
        return "—"
    pf = "∞" if math.isinf(s["pf"]) else f"{s['pf']:.2f}"
    return (f"{s['n']} | {s['win_pct']:.0f}% | {s['avg_r']:+.3f} | {s['total_r']:+.1f} | {pf} | "
            f"{s['max_dd_r']:.1f}")


def verdict(s: dict[str, float]) -> str:
    if not s.get("n"):
        return "هیچ معامله‌ی بسته‌شده‌ای وجود ندارد."
    if s["ci_lo"] > 0:
        return "سودده و از نظر آماری معنادار (کران پایین بازه‌ی ۹۵٪ بالای صفر است)."
    if s["avg_r"] > 0:
        return "ظاهراً سودده، اما نمونه کوچک است و بازه‌ی ۹۵٪ زیر صفر هم می‌رود؛ هنوز قابل‌اتکا نیست."
    if s["ci_hi"] < 0:
        return "زیان‌ده و از نظر آماری معنادار."
    return "میانگین صفر یا منفی؛ سودآوری ثابت نشده."


def build_report(trades: pd.DataFrame, meta: dict[str, Any]) -> str:
    inside = trades[trades["in_window"]]
    closed = inside[inside["end_kind"] != "OPEN_AT_END"].copy()
    still_open = inside[inside["end_kind"] == "OPEN_AT_END"]
    order = pd.to_datetime(closed["end_time"]).astype("int64").to_numpy() if len(closed) else np.array([])
    pct = closed["risk_pct"].to_numpy() if len(closed) else np.array([])
    lines = [
        f"# بک‌تست {meta['days']} روزه — بدون کارمزد و بدون اسلیپیج",
        "",
        f"بازه: {meta['from']} تا {meta['to']} (UTC) | نمادها: {meta['symbols']} | اسکن هر ۴ ساعت | ورود = قیمت بسته‌شدن کندل سیگنال",
        f"معاملات بسته‌شده: **{len(closed)}** | هنوز باز در پایان داده: {len(still_open)} (جدا گزارش می‌شوند) | "
        f"سیگنال خام: {meta['signals']} | بلوکه (هم‌جهت باز): {meta['blocked']} | معکوس‌شده: {meta['reversed']} | خطای داده: {meta['errors']}",
        "",
        "نتایج بر حسب R هستند: ‏۱R = فاصله‌ی ورود تا حد ضرر. «میانگین R» همان امید ریاضی هر معامله است.",
        "",
        "## ۱) مقایسه‌ی مدل‌های خروج",
        "",
        "| مدل | تعداد | برد | میانگین R | جمع R | PF | بیشترین افت (R) |",
        "|---|---|---|---|---|---|---|",
    ]
    all_stats: dict[str, dict[str, float]] = {}
    for name, (label, _, _) in MODELS.items():
        s = r_stats(closed[f"r_{name}"].to_numpy(), order, pct) if len(closed) else {"n": 0}
        all_stats[name] = s
        lines.append(f"| {label} | {_fmt(s)} |")
    primary = all_stats["bot"]
    lines += ["", f"**حکم (مدل خود ربات):** {verdict(primary)}"]
    if primary.get("n"):
        lines += [
            f"بازه‌ی اطمینان ۹۵٪ برای میانگین R: ‏[{primary['ci_lo']:+.3f} ، {primary['ci_hi']:+.3f}] | "
            f"احتمال اینکه واقعاً سودده نباشد (بوت‌استرپ): {100 * primary['p_not_profitable']:.0f}%",
            f"با ریسک ۱٪ حساب در هر معامله و جمع ساده (بدون سود مرکب): {primary['total_r']:+.1f}٪ در این بازه.",
            f"میانگین فاصله‌ی حد ضرر: {closed['risk_pct'].mean():.2f}٪ قیمت. میانگین سود هر معامله بدون کارمزد: "
            f"{primary['avg_pct_of_price']:+.3f}٪ قیمت؛ یعنی اگر مجموع کارمزد رفت‌وبرگشت از این عدد بیشتر شود، سودی نمی‌ماند.",
        ]
        best = max(all_stats, key=lambda k: all_stats[k].get("avg_r", -9) if all_stats[k].get("n") else -9)
        lines.append(f"بهترین مدل خروج در این نمونه: «{MODELS[best][0]}» با میانگین {all_stats[best]['avg_r']:+.3f}R "
                     f"(انتخاب بهترین مدل بعد از دیدن نتیجه خودش خوش‌بینی می‌آورد).")
    for title, column in (("۲) به تفکیک ماه ورود", None), ("۳) به تفکیک جهت", "direction"), ("۴) به تفکیک نوع سیگنال", "kind")):
        lines += ["", f"## {title} (مدل ربات)", "", "| گروه | تعداد | برد | میانگین R | جمع R | PF | افت |", "|---|---|---|---|---|---|---|"]
        if not len(closed):
            continue
        keys = closed["entry_time"].str[:7] if column is None else closed[column]
        for key, group in closed.groupby(keys):
            idx = group.index
            s = r_stats(group["r_bot"].to_numpy(), pd.to_datetime(group["end_time"]).astype("int64").to_numpy(),
                        group["risk_pct"].to_numpy())
            lines.append(f"| {key} | {_fmt(s)} |")
    if len(closed):
        per_symbol = closed.groupby("symbol")["r_bot"].agg(["count", "sum"]).sort_values("sum")
        per_symbol = per_symbol[per_symbol["count"] >= 3]
        lines += ["", "## ۵) نمادها (حداقل ۳ معامله، مدل ربات)", ""]
        if len(per_symbol):
            worst, best = per_symbol.head(5), per_symbol.tail(5).iloc[::-1]
            lines.append("بهترین: " + "، ".join(f"{s} ({row['sum']:+.1f}R از {int(row['count'])})" for s, row in best.iterrows()))
            lines.append("بدترین: " + "، ".join(f"{s} ({row['sum']:+.1f}R از {int(row['count'])})" for s, row in worst.iterrows()))
        ends = closed["end_kind"].value_counts()
        lines += ["", "## ۶) نحوه‌ی بسته‌شدن معاملات", "", "، ".join(f"{k}: {v}" for k, v in ends.items())]
        tp_rates = [f"TP{n}: {100 * closed[f'tp{n}_hit'].mean():.0f}%" for n in (1, 2, 3)]
        lines.append("درصد معاملاتی که به هدف رسیدند (قبل از بسته‌شدن): " + "، ".join(tp_rates))
    if len(still_open):
        mtm = float(still_open["r_bot"].sum())
        lines += ["", f"معاملات باز در پایان داده ({len(still_open)} عدد) به قیمت روز: جمع {mtm:+.1f}R (در آمار بالا نیامده‌اند)."]
    lines += [
        "", "## محدودیت‌های این آزمون (مهم)", "",
        "۱. بدون کارمزد، اسلیپیج و فاندینگ؛ اجرای واقعی بهتر از این نمی‌شود.",
        "۲. فهرست نمادها همان فهرست امروز ربات است (۳۰ نماد پرگردش فعلی). نمادهایی که در این سه ماه افت کرده یا حذف شده‌اند "
        "در فهرست نیستند، پس نتیجه کمی خوش‌بینانه است (سوگیری بقا).",
        "۳. داخل یک کندل ۴ ساعته ترتیب برخورد SL و TP معلوم نیست؛ مثل خود ربات، اول SL حساب شده (محافظه‌کارانه).",
        "۴. معاملات چند نماد هم‌زمان معمولاً به BTC وابسته‌اند؛ پس آمار مستقل‌تر از آنچه به نظر می‌رسد نیست و بازه‌ی اطمینان در عمل پهن‌تر است.",
        "۵. سه ماه فقط یک رژیم بازار است. سودِ این بازه ضمانت ماه بعد نیست و زیانِ آن هم لزوماً حکم نهایی نیست.",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(symbols: list[str], scan_from: int, scan_to: int, warm_from: int, workers: int) -> tuple[pd.DataFrame, dict[str, int]]:
    jobs = [(s, warm_from, scan_from, scan_to) for s in symbols if (s, "Hour4") in FEED_DATA and (s, "Day1") in FEED_DATA]
    if workers > 1 and len(jobs) > 1:
        with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
            results = pool.map(simulate_symbol, jobs, chunksize=1)
    else:
        results = [simulate_symbol(job) for job in jobs]
    rows = [t for r in results for t in r["trades"]]
    totals = {k: sum(r["stats"][k] for r in results) for k in ("scans", "skipped", "errors", "signals", "blocked_same_dir", "reversed")}
    return pd.DataFrame(rows), totals


def main() -> None:
    started = time.time()
    bot.fetch_klines = fake_fetch_klines  # same evaluate_symbol, historical data source
    end_ts = int(time.time()) // SECONDS["Hour4"] * SECONDS["Hour4"]
    if os.getenv("BT_END", "").strip():
        end_ts = int(pd.Timestamp(os.environ["BT_END"], tz="UTC").timestamp()) // SECONDS["Hour4"] * SECONDS["Hour4"]
    scan_from = end_ts - BT_DAYS * 86400
    warm_from = scan_from - BT_WARMUP_DAYS * 86400
    daily_start = warm_from - 330 * 86400
    h4_start = warm_from - 372 * SECONDS["Hour4"]

    override = [s.strip().upper() for s in os.getenv("BT_SYMBOLS", "").split(",") if s.strip()]
    symbols = override or bot.resolve_symbols()
    print(f"[INFO] symbols={len(symbols)} window={pd.Timestamp(scan_from, unit='s', tz='UTC')} -> {pd.Timestamp(end_ts, unit='s', tz='UTC')}", flush=True)

    usable: list[str] = []
    for symbol in symbols:
        try:
            install_feed(symbol, "Day1", load_symbol_data(symbol, "Day1", daily_start, end_ts))
            install_feed(symbol, "Hour4", load_symbol_data(symbol, "Hour4", h4_start, end_ts))
            usable.append(symbol)
        except Exception as exc:  # noqa: BLE001
            print(f"[SKIP] {symbol}: {type(exc).__name__}: {exc}", flush=True)
    if not usable:
        raise SystemExit("No symbol data could be downloaded; check the network / MEXC_BASE_URL.")

    trades, totals = run(usable, scan_from, end_ts, warm_from, BT_WORKERS)
    BT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "days": BT_DAYS, "symbols": len(usable),
        "from": pd.Timestamp(scan_from, unit="s", tz="UTC").strftime("%Y-%m-%d"),
        "to": pd.Timestamp(end_ts, unit="s", tz="UTC").strftime("%Y-%m-%d"),
        "signals": totals["signals"], "blocked": totals["blocked_same_dir"],
        "reversed": totals["reversed"], "errors": totals["errors"],
    }
    if trades.empty:
        report = "# بک‌تست: هیچ معامله‌ای ساخته نشد.\n\n" + json.dumps({**meta, **totals}, ensure_ascii=False)
    else:
        trades.to_csv(BT_OUT_DIR / "trades.csv", index=False)
        report = build_report(trades, meta)
    (BT_OUT_DIR / "REPORT_FA.md").write_text(report, encoding="utf-8")
    (BT_OUT_DIR / "run_meta.json").write_text(json.dumps({**meta, **totals}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)
    print(f"[INFO] done in {time.time() - started:.0f}s; scans={totals['scans']} skipped={totals['skipped']} errors={totals['errors']}")


if __name__ == "__main__":
    main()
