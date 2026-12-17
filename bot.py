#!/usr/bin/env python3
"""Four-strategy crypto signal bot. Alert-only: it never places orders."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

BASE_URL = (os.getenv("MEXC_BASE_URL", "https://contract.mexc.com").strip().rstrip("/")
            or "https://contract.mexc.com")
TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
STATE_PATH = Path(os.getenv("STATE_FILE", "data/sent_signals.json"))
REQUEST_DELAY_SECONDS = max(0.0, float(os.getenv("REQUEST_DELAY_SECONDS", "0.15")))
API_MAX_RETRIES = max(0, int(os.getenv("API_MAX_RETRIES", "3")))
API_TIMEOUT_SECONDS = max(5, int(os.getenv("API_TIMEOUT_SECONDS", "25")))
TELEGRAM_SEND_DELAY_SECONDS = max(0.0, float(os.getenv("TELEGRAM_SEND_DELAY_SECONDS", "1.05")))
STOP_ATR_MULTIPLIER = max(0.1, float(os.getenv("STOP_ATR_MULTIPLIER", "1.5")))
SIGNAL_TIMEZONE = os.getenv("SIGNAL_TIMEZONE", "Europe/Berlin").strip() or "UTC"

SYMBOLS = [
    s.strip().upper()
    for s in os.getenv(
        "SYMBOLS",
        "BTC_USDT,ETH_USDT,ZEC_USDT,SOL_USDT,XRP_USDT,PEPE_USDT,HYPE_USDT,SUI_USDT,DOGE_USDT,TAO_USDT,NEAR_USDT,WLD_USDT,LINK_USDT,LTC_USDT,ENA_USDT,QNT_USDT",
    ).split(",")
    if s.strip()
]

STRATEGIES = {
    "EMA_12_26_D": ("EMA 12/26 روزانه", "1D"),
    "ADX_25_DI_D": ("ADX بالای 25 + DI روزانه", "1D"),
    "GOLDEN_DEATH_50_200_4H": ("Golden/Death Cross SMA 50/200", "4H"),
    "TRIPLE_EMA_10_20_50_4H": ("Triple EMA 10/20/50", "4H"),
}

# Latest closed 4H candle snapshot, used only for entries and follow-up.
LATEST_MARKET: dict[str, dict[str, Any]] = {}

# Diagnostics only; these counters never affect strategy calculations.
DIAG_COUNTS = {
    key: {"evaluated": 0, "new_signal": 0, "unchanged": 0, "neutral": 0, "insufficient": 0}
    for key in STRATEGIES
}


def reset_diagnostics() -> None:
    for counts in DIAG_COUNTS.values():
        for name in counts:
            counts[name] = 0


def should_emit_signal(previous_state: int | None, current_state: int) -> bool:
    """Alert once for a first observed active state or when its direction changes."""
    return current_state != 0 and (previous_state is None or current_state != previous_state)


def adx_calc(df: pd.DataFrame, n: int = 14):
    h, l, c = (df[x].astype(float) for x in ("high", "low", "close"))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / atr.replace(0, np.nan)
    mdi = 100 * mdm.ewm(alpha=1 / n, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / n, adjust=False).mean()
    return adx, pdi, mdi


def state_from_entries(entry_long: pd.Series, entry_short: pd.Series) -> pd.Series:
    """Keep the existing state until an opposite entry is confirmed."""
    el = np.nan_to_num(entry_long.to_numpy(dtype=float), nan=0).astype(bool)
    es = np.nan_to_num(entry_short.to_numpy(dtype=float), nan=0).astype(bool)
    out = np.zeros(len(el), dtype=np.int8)
    cur = 0
    for i in range(len(el)):
        if cur == 1 and es[i]:
            cur = -1
        elif cur == -1 and el[i]:
            cur = 1
        elif cur == 0:
            if el[i]:
                cur = 1
            elif es[i]:
                cur = -1
        out[i] = cur
    return pd.Series(out, index=entry_long.index, dtype=int)



def build_trade_levels(entry: float, direction: str, atr: float) -> dict[str, float]:
    """Build alert-only levels using 1.5 ATR risk and 1R/2R/3R targets."""
    if not np.isfinite(entry) or entry <= 0:
        raise ValueError(f"Invalid entry price: {entry}")
    if not np.isfinite(atr) or atr <= 0:
        raise ValueError(f"Invalid ATR value: {atr}")
    risk = atr * STOP_ATR_MULTIPLIER
    if direction == "LONG":
        levels = {
            "entry": entry,
            "stop_loss": entry - risk,
            "tp1": entry + risk,
            "tp2": entry + 2 * risk,
            "tp3": entry + 3 * risk,
            "risk_distance": risk,
        }
    elif direction == "SHORT":
        levels = {
            "entry": entry,
            "stop_loss": entry + risk,
            "tp1": entry - risk,
            "tp2": entry - 2 * risk,
            "tp3": entry - 3 * risk,
            "risk_distance": risk,
        }
    else:
        raise ValueError(f"Unsupported direction: {direction}")
    if levels["stop_loss"] <= 0 or levels["tp3"] <= 0:
        raise ValueError("Calculated stop/target price is not positive")
    return levels


def vote_percentages(votes: dict[str, int]) -> dict[str, float]:
    """Return strategy-vote shares over the full four-strategy set.

    Missing/neutral strategy states count as neutral. These are alignment shares,
    not statistically calibrated win probabilities.
    """
    total = max(1, len(STRATEGIES))
    long_count = sum(1 for key in STRATEGIES if votes.get(key, 0) == 1)
    short_count = sum(1 for key in STRATEGIES if votes.get(key, 0) == -1)
    neutral_count = total - long_count - short_count
    return {
        "long_pct": round(100.0 * long_count / total, 1),
        "short_pct": round(100.0 * short_count / total, 1),
        "neutral_pct": round(100.0 * neutral_count / total, 1),
    }

def _request_kline(url: str, params: dict[str, int | str], symbol: str, interval: str) -> dict[str, Any]:
    """Request MEXC candles with bounded retries for transient errors/rate limits."""
    last_error: Exception | None = None
    for attempt in range(API_MAX_RETRIES + 1):
        if REQUEST_DELAY_SECONDS:
            time.sleep(REQUEST_DELAY_SECONDS)
        try:
            response = requests.get(url, params=params, timeout=API_TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            last_error = exc
            if attempt >= API_MAX_RETRIES:
                break
            wait = min(2 ** attempt, 8)
            print(f"[WARN] {symbol} {interval} network error; retry {attempt + 1}/{API_MAX_RETRIES} in {wait}s: {exc}")
            time.sleep(wait)
            continue

        if response.status_code == 429 or response.status_code >= 500:
            last_error = requests.HTTPError(f"HTTP {response.status_code}: {response.text[:300]}")
            if attempt >= API_MAX_RETRIES:
                break
            retry_after = response.headers.get("Retry-After", "")
            try:
                wait = max(1, min(int(float(retry_after)), 15)) if retry_after else min(2 ** attempt, 8)
            except ValueError:
                wait = min(2 ** attempt, 8)
            print(f"[WARN] {symbol} {interval} HTTP {response.status_code}; retry {attempt + 1}/{API_MAX_RETRIES} in {wait}s")
            time.sleep(wait)
            continue

        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError(f"{symbol} {interval}: MEXC returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise RuntimeError(f"{symbol} {interval}: unexpected API response type {type(payload).__name__}")
        if not payload.get("success") or not payload.get("data"):
            raise RuntimeError(
                f"{symbol} {interval}: MEXC returned no candle data "
                f"(code={payload.get('code')}, message={payload.get('msg') or payload.get('message')})"
            )
        return payload

    raise RuntimeError(f"{symbol} {interval}: market-data request failed after retries: {last_error}")


def fetch_klines(symbol: str, interval: str, bars: int) -> pd.DataFrame:
    seconds_by_interval = {"Day1": 86400, "Hour4": 14400}
    if interval not in seconds_by_interval:
        raise ValueError(f"Unsupported candle interval: {interval}")
    seconds = seconds_by_interval[interval]
    end = int(time.time())
    start = end - seconds * (bars + 5)
    url = f"{BASE_URL}/api/v1/contract/kline/{symbol}"
    payload = _request_kline(
        url,
        {"interval": interval, "start": start, "end": end},
        symbol,
        interval,
    )
    data = payload["data"]

    if isinstance(data, dict):
        keys = ["time", "open", "high", "low", "close", "vol"]
        missing = [key for key in keys if key not in data]
        if missing:
            raise RuntimeError(f"{symbol} {interval}: MEXC response missing fields {missing}")
        df = pd.DataFrame({key: data[key] for key in keys})
        df = df.rename(columns={"vol": "volume"})
    elif isinstance(data, list):
        df = pd.DataFrame(data)
        if df.shape[1] < 6:
            raise RuntimeError(f"{symbol} {interval}: unexpected kline row shape ({df.shape[1]} columns)")
        df = df.iloc[:, :6]
        df.columns = ["time", "open", "high", "low", "close", "volume"]
    else:
        raise RuntimeError(f"{symbol} {interval}: unexpected MEXC kline data format")

    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    for column in ("open", "high", "low", "close", "volume"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna().sort_values("time").drop_duplicates("time")

    # API timestamps identify candle opens; exclude the still-forming candle.
    df = df[df["time"] + seconds <= end]
    df.index = pd.to_datetime(df.pop("time"), unit="s", utc=True)

    minimum = 205 if interval == "Hour4" else 220
    if len(df) < minimum:
        raise RuntimeError(
            f"{symbol} {interval}: not enough CLOSED candles ({len(df)}; minimum {minimum})"
        )
    return df


def evaluate_symbol(
    symbol: str,
    previous_states: dict[str, int] | None = None,
    force_refresh: bool = False,
):
    """Return newly alertable regimes and each strategy's latest observed state.

    ``force_refresh`` is used only once when upgrading the signal format, so
    currently active regimes receive a fresh Entry/SL/TP plan.
    """
    previous_states = previous_states or {}
    daily = fetch_klines(symbol, "Day1", 320)
    h4 = fetch_klines(symbol, "Hour4", 360)
    out = []

    # Strategy formulas and indicators intentionally remain unchanged.
    dc = daily.close.astype(float)
    e12 = dc.ewm(span=12, adjust=False).mean()
    e26 = dc.ewm(span=26, adjust=False).mean()
    ema_state = pd.Series(np.where(e12 > e26, 1, -1), index=daily.index)
    out.append(("EMA_12_26_D", daily, ema_state, {"EMA12": float(e12.iloc[-1]), "EMA26": float(e26.iloc[-1])}))

    adx, pdi, mdi = adx_calc(daily)
    adx_state = state_from_entries((adx > 25) & (pdi > mdi), (adx > 25) & (mdi > pdi))
    out.append(("ADX_25_DI_D", daily, adx_state, {"ADX14": float(adx.iloc[-1]), "DI+": float(pdi.iloc[-1]), "DI-": float(mdi.iloc[-1])}))

    c = h4.close.astype(float)
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    golden_state = pd.Series(np.where(sma50 > sma200, 1, -1), index=h4.index).where(sma200.notna(), 0)
    out.append(("GOLDEN_DEATH_50_200_4H", h4, golden_state, {"SMA50": float(sma50.iloc[-1]), "SMA200": float(sma200.iloc[-1])}))

    e10, e20, e50 = (c.ewm(span=x, adjust=False).mean() for x in (10, 20, 50))
    triple_state = state_from_entries((e10 > e20) & (e20 > e50), (e10 < e20) & (e20 < e50))
    out.append(("TRIPLE_EMA_10_20_50_4H", h4, triple_state, {"EMA10": float(e10.iloc[-1]), "EMA20": float(e20.iloc[-1]), "EMA50": float(e50.iloc[-1])}))


    # Entry and risk levels use the latest fully closed 4H candle for every strategy.
    high = h4.high.astype(float)
    low = h4.low.astype(float)
    close = h4.close.astype(float)
    previous_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    atr_series = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    atr_value = float(atr_series.iloc[-1])
    if not np.isfinite(atr_value) or atr_value <= 0:
        raise RuntimeError(f"{symbol}: ATR(14) on closed 4H candles is unavailable")
    LATEST_MARKET[symbol] = {
        "high": float(high.iloc[-1]),
        "low": float(low.iloc[-1]),
        "close": float(close.iloc[-1]),
        "atr": atr_value,
        "candle_time": h4.index[-1].isoformat(),
        # Keep the fetched closed-candle history so tracker events can be
        # recovered even when a scheduled run or Telegram delivery was missed.
        "candles": [
            {"high": float(row.high), "low": float(row.low), "candle_time": timestamp.isoformat()}
            for timestamp, row in h4.iterrows()
        ],
    }

    signals: list[dict[str, Any]] = []
    observed_states: dict[str, int] = {}
    for key, frame, state_series, details in out:
        state_series = state_series.dropna()
        counts = DIAG_COUNTS[key]
        if len(state_series) < 2:
            counts["insufficient"] += 1
            print(f"[DIAG] {symbol} | {key} | insufficient_state_history={len(state_series)}")
            continue

        prev_candle = int(state_series.iloc[-2])
        current = int(state_series.iloc[-1])
        state_key = f"{symbol}:{key}"
        saved_value = previous_states.get(state_key)
        try:
            previous_run = int(saved_value) if saved_value is not None else None
        except (TypeError, ValueError):
            previous_run = None

        counts["evaluated"] += 1
        observed_states[state_key] = current
        if current == 0:
            counts["neutral"] += 1
            result = "neutral_state"
        elif should_emit_signal(previous_run, current):
            counts["new_signal"] += 1
            result = "initial_active_state" if previous_run is None else "direction_changed_since_last_scan"
        elif force_refresh and current != 0:
            counts["new_signal"] += 1
            result = "one_time_signal_format_refresh"
        else:
            counts["unchanged"] += 1
            result = "same_direction_as_last_scan"

        print(
            f"[DIAG] {symbol} | {key} | previous_closed_candle={prev_candle} "
            f"current={current} previous_scan={previous_run} result={result} "
            f"candle={frame.index[-1].isoformat()}"
        )

        if should_emit_signal(previous_run, current) or (force_refresh and current != 0):
            candle_time = frame.index[-1]
            id_suffix = ":format-v2" if force_refresh else ""
            signals.append({
                "id": f"{symbol}:{key}:{int(candle_time.timestamp())}:{current}{id_suffix}",
                "symbol": symbol,
                "strategy": key,
                "strategy_label": STRATEGIES[key][0],
                "timeframe": STRATEGIES[key][1],
                "direction": "LONG" if current > 0 else "SHORT",
                "price": float(frame.close.iloc[-1]),
                "candle_time": candle_time.isoformat(),
                "details": details,
                "_state_key": state_key,
                "_state_value": current,
            })

    latest_votes = {
        key: int(series.dropna().iloc[-1])
        for key, frame, series, details in out
        if len(series.dropna())
    }
    vote_stats = vote_percentages(latest_votes)
    market = LATEST_MARKET[symbol]
    for signal in signals:
        levels = build_trade_levels(market["close"], signal["direction"], market["atr"])
        signal.update(levels)
        signal.update(vote_stats)
        signal["strategy_votes"] = dict(latest_votes)
        signal["entry_candle_time"] = market["candle_time"]
        signal["atr_4h"] = market["atr"]

    return signals, observed_states


def load_state() -> dict[str, Any]:
    default: dict[str, Any] = {
        "sent_ids": [],
        "last_states": {},
        "active_trades": {},
        "trade_history": [],
        "daily_counter": {},
        "signal_format_version": 0,
    }
    if not STATE_PATH.exists():
        return default
    try:
        saved = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            return default
        default["sent_ids"] = saved.get("sent_ids", []) if isinstance(saved.get("sent_ids", []), list) else []
        default["last_states"] = saved.get("last_states", {}) if isinstance(saved.get("last_states", {}), dict) else {}
        default["active_trades"] = saved.get("active_trades", {}) if isinstance(saved.get("active_trades", {}), dict) else {}
        default["trade_history"] = saved.get("trade_history", []) if isinstance(saved.get("trade_history", []), list) else []
        default["daily_counter"] = saved.get("daily_counter", {}) if isinstance(saved.get("daily_counter", {}), dict) else {}
        try:
            default["signal_format_version"] = int(saved.get("signal_format_version", 0) or 0)
        except (TypeError, ValueError):
            default["signal_format_version"] = 0
        return default
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARN] Could not read state file; starting with empty state: {exc}")
        return default


def save_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE_PATH.with_suffix(STATE_PATH.suffix + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(STATE_PATH)


def send_telegram(message: str) -> bool:
    if not TOKEN or not CHAT_ID:
        print("\n[TELEGRAM NOT CONFIGURED]\n" + message)
        return False
    if TELEGRAM_SEND_DELAY_SECONDS:
        time.sleep(TELEGRAM_SEND_DELAY_SECONDS)
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    response = requests.post(
        url,
        json={
            "chat_id": CHAT_ID,
            "text": message,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=25,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram API rejected the message: {payload}")
    return True


def build_trade_packets(symbol: str, signals: list[dict[str, Any]], day: str, first_counter: int):
    """Combine same-direction strategy triggers into one independently tracked trade."""
    by_direction: dict[str, list[dict[str, Any]]] = {"LONG": [], "SHORT": []}
    for signal in signals:
        by_direction.setdefault(signal["direction"], []).append(signal)

    packets: list[dict[str, Any]] = []
    counter = first_counter
    for direction in ("LONG", "SHORT"):
        members = by_direction.get(direction, [])
        if not members:
            continue
        lead = members[0]
        counter += 1
        number = f"{day}-{counter:03d}"
        packets.append({
            "signal_id": f"{symbol}:{direction}:{number}",
            "number": number,
            "symbol": symbol,
            "direction": direction,
            "entry": lead["entry"],
            "stop_loss": lead["stop_loss"],
            "tp1": lead["tp1"],
            "tp2": lead["tp2"],
            "tp3": lead["tp3"],
            "risk_distance": lead["risk_distance"],
            "long_pct": lead["long_pct"],
            "short_pct": lead["short_pct"],
            "neutral_pct": lead["neutral_pct"],
            "strategy_votes": dict(lead["strategy_votes"]),
            "trigger_ids": [item["id"] for item in members],
            "strategy_labels": list(dict.fromkeys(item["strategy_label"] for item in members)),
            "entry_candle_time": lead["entry_candle_time"],
            "atr_4h": lead["atr_4h"],
        })
    return packets, counter


def format_group(symbol: str, packets: list[dict[str, Any]]) -> str:
    """Format all newly triggered direction-specific trades for one symbol."""
    blocks: list[str] = []
    for packet in packets:
        direction_label = "🟢 LONG" if packet["direction"] == "LONG" else "🔴 SHORT"
        trigger_labels = "، ".join(packet["strategy_labels"]) or "نامشخص"
        blocks.append(
            f"{direction_label} | <b>{symbol}</b>\n"
            f"شماره سیگنال: <b>{packet['number']}</b>\n"
            f"استراتژی‌های صادرکننده: {trigger_labels}\n"
            f"ورود (بسته‌شدن 4H): <code>{packet['entry']:.8g}</code>\n"
            f"حد ضرر: <code>{packet['stop_loss']:.8g}</code>\n"
            f"TP1: <code>{packet['tp1']:.8g}</code>\n"
            f"TP2: <code>{packet['tp2']:.8g}</code>\n"
            f"TP3: <code>{packet['tp3']:.8g}</code>\n"
            f"هم‌جهتی ۴ استراتژی: LONG {packet['long_pct']:.1f}% | "
            f"SHORT {packet['short_pct']:.1f}% | خنثی {packet['neutral_pct']:.1f}%\n"
            f"کندل ورود: {packet['entry_candle_time']}\n"
            f"پیگیری: بررسی TP و SL پس از بسته‌شدن هر کندل 4H"
        )
    return "\n\n".join(blocks) + "\n\n" + (
        "⚠️ درصدها سهم رأی استراتژی‌ها هستند، نه احتمال بردِ اثبات‌شده. "
        "حدها با ATR(14) چهار‌ساعته محاسبه شده‌اند. سفارش خودکار ثبت نمی‌شود."
    )


def format_signal(signal: dict[str, Any]) -> str:
    """Backward-compatible formatter for one strategy-triggered signal."""
    day = str(signal.get("candle_time", "00000000").replace("-", "").replace(":", "").replace("T", "")[:8])
    packets, _ = build_trade_packets(signal["symbol"], [signal], day, 0)
    return format_group(signal["symbol"], packets)


def register_trade(state: dict[str, Any], packet: dict[str, Any]) -> None:
    trades = state.setdefault("active_trades", {})
    trades[packet["signal_id"]] = {
        "signal_id": packet["signal_id"],
        "number": packet["number"],
        "symbol": packet["symbol"],
        "direction": packet["direction"],
        "entry": packet["entry"],
        "stop_loss": packet["stop_loss"],
        "tp1": packet["tp1"],
        "tp2": packet["tp2"],
        "tp3": packet["tp3"],
        "long_pct": packet["long_pct"],
        "short_pct": packet["short_pct"],
        "neutral_pct": packet["neutral_pct"],
        "strategy_labels": packet["strategy_labels"],
        "status": "OPEN",
        "tp1_hit": False,
        "tp2_hit": False,
        "tp3_hit": False,
        "opened_at": packet["entry_candle_time"],
        "last_checked_candle": packet["entry_candle_time"],
    }


def _archive_trade(state: dict[str, Any], trade_key: str, trade: dict[str, Any], status: str, candle_time: str) -> None:
    archived = dict(trade)
    archived["status"] = status
    archived["closed_at"] = candle_time
    archived["closed_level"] = "SL" if status == "SL_HIT" else "TP3"
    state.setdefault("trade_history", []).append(archived)
    state["trade_history"] = state["trade_history"][-1000:]
    state.setdefault("active_trades", {}).pop(trade_key, None)


def monitor_trades(state: dict[str, Any]) -> None:
    """Track every unseen closed 4H candle and retry undelivered hit events."""
    trades = state.setdefault("active_trades", {})
    for trade_key, trade in list(trades.items()):
        symbol = trade.get("symbol") or trade_key.split(":", 1)[0]
        market = LATEST_MARKET.get(symbol)
        if not market:
            continue
        previous_checked = str(trade.get("last_checked_candle", trade.get("opened_at", "")))
        candles = market.get("candles") or [{
            "high": market["high"],
            "low": market["low"],
            "candle_time": market["candle_time"],
        }]
        candles = sorted(candles, key=lambda candle: str(candle["candle_time"]))
        is_long = trade["direction"] == "LONG"

        for candle in candles:
            candle_time = str(candle["candle_time"])
            if candle_time <= previous_checked:
                continue
            high, low = float(candle["high"]), float(candle["low"])
            sl_hit = low <= float(trade["stop_loss"]) if is_long else high >= float(trade["stop_loss"])

            # Conservative ordering: if SL and one or more targets occur in
            # this OHLC candle, report SL only because intrabar order is unknown.
            if sl_hit:
                try:
                    delivered = send_telegram(
                        f"🛑 <b>حد ضرر خورد</b> | {symbol} | {trade['direction']}\n"
                        f"شماره: <b>{trade.get('number', trade_key)}</b>\n"
                        f"SL: <code>{float(trade['stop_loss']):.8g}</code>"
                    )
                except Exception as exc:
                    print(f"[WARN] tracker Telegram failed {symbol}: {exc}")
                    delivered = False
                if delivered:
                    _archive_trade(state, trade_key, trade, "SL_HIT", candle_time)
                # Failed delivery leaves last_checked on the prior candle, so
                # the hit will be re-evaluated from historical candles next run.
                break

            all_events_delivered = True
            for number in (1, 2, 3):
                key = f"tp{number}"
                target = float(trade[key])
                hit = high >= target if is_long else low <= target
                if hit and not trade.get(f"{key}_hit", False):
                    try:
                        delivered = send_telegram(
                            f"🎯 <b>TP{number} خورد</b> | {symbol} | {trade['direction']}\n"
                            f"شماره: <b>{trade.get('number', trade_key)}</b>\n"
                            f"هدف: <code>{target:.8g}</code>"
                        )
                    except Exception as exc:
                        print(f"[WARN] tracker Telegram failed {symbol}: {exc}")
                        delivered = False
                    if delivered:
                        trade[f"{key}_hit"] = True
                    else:
                        all_events_delivered = False
                        break

            if not all_events_delivered:
                # Retry this exact candle on the next run. TP flags already set
                # for earlier successful sends avoid duplicate hit messages.
                break
            if trade.get("tp3_hit"):
                _archive_trade(state, trade_key, trade, "TP3_HIT", candle_time)
                break

            trade["last_checked_candle"] = candle_time
            previous_checked = candle_time


def build_scan_status(state: dict[str, Any]) -> list[str]:
    """Short per-scan report: which way each open signal is moving (display only)."""
    lines: list[str] = []
    for trade in state.get("active_trades", {}).values():
        market = LATEST_MARKET.get(trade.get("symbol"))
        if not market:
            continue
        price = float(market["close"])
        entry = float(trade["entry"])
        if entry <= 0:
            continue
        is_long = trade["direction"] == "LONG"
        move_pct = (price - entry) / entry * 100
        pnl_pct = move_pct if is_long else -move_pct
        arrow = "▲" if move_pct > 0 else ("▼" if move_pct < 0 else "▬")
        side = "🟢" if is_long else "🔴"
        if pnl_pct > 0:
            toward = "✅ سمت تارگت"
        elif pnl_pct < 0:
            toward = "⚠️ سمت حد ضرر"
        else:
            toward = "➖ روی ورود"
        hits = sum(1 for n in (1, 2, 3) if trade.get(f"tp{n}_hit"))
        hits_text = f" | TP{hits}✔" if hits else ""
        last_price = trade.get("last_price")
        since = ""
        if last_price:
            delta = price - float(last_price)
            since = " | از اسکن قبل " + ("▲" if delta > 0 else ("▼" if delta < 0 else "▬"))
        trade["last_price"] = price
        lines.append(
            f"{side} {trade['symbol']} {trade['direction']} #{trade.get('number', '')}: "
            f"{arrow} {move_pct:+.2f}% {toward}{hits_text}{since}"
        )
    return lines


def send_scan_status(state: dict[str, Any]) -> None:
    lines = build_scan_status(state)
    if not lines:
        return
    header = "📊 <b>وضعیت سیگنال‌های باز</b>\n"
    chunks: list[str] = []
    current = header
    for line in lines:
        if len(current) + len(line) + 1 > 3800:
            chunks.append(current)
            current = header
        current += line + "\n"
    chunks.append(current)
    for chunk in chunks:
        try:
            send_telegram(chunk.rstrip())
        except Exception as exc:
            print(f"[WARN] scan status Telegram failed: {type(exc).__name__}: {exc}")
            break


def _signal_day_key() -> str:
    try:
        local_now = datetime.now(ZoneInfo(SIGNAL_TIMEZONE))
    except ZoneInfoNotFoundError:
        print(f"[WARN] Unknown SIGNAL_TIMEZONE={SIGNAL_TIMEZONE}; falling back to UTC")
        local_now = datetime.now(timezone.utc)
    return local_now.strftime("%Y%m%d")


def main() -> None:
    reset_diagnostics()
    LATEST_MARKET.clear()
    state = load_state()
    sent_ids = set(state.get("sent_ids", []))
    last_states = dict(state.get("last_states", {}))
    new_last_states = dict(last_states)
    new_signals: list[dict[str, Any]] = []
    state.setdefault("active_trades", {})
    state.setdefault("trade_history", [])
    state.setdefault("daily_counter", {})
    format_upgrade_pending = int(state.get("signal_format_version", 0) or 0) < 2
    if format_upgrade_pending:
        print("[INFO] Signal format v2 migration: active regimes will be re-issued once with Entry/SL/TP.")
    successful_symbols = 0
    failed_symbols = 0
    sent_count = 0
    send_failed_count = 0

    print(f"[INFO] Four Strategy Crypto Signals started; symbols={len(SYMBOLS)}")
    print(f"[INFO] Market data provider: MEXC Futures; base_url={BASE_URL}")
    print(f"[INFO] Telegram configured: {'yes' if TOKEN and CHAT_ID else 'no'}")
    print(f"[INFO] State file: {STATE_PATH}")

    for symbol in SYMBOLS:
        try:
            symbol_signals, observed = evaluate_symbol(
                symbol, last_states, force_refresh=format_upgrade_pending
            )
            successful_symbols += 1
            for key, current in observed.items():
                previous = last_states.get(key)
                try:
                    previous_value = int(previous) if previous is not None else None
                except (TypeError, ValueError):
                    previous_value = None
                if current == 0 or current == previous_value:
                    new_last_states[key] = current
            for signal in symbol_signals:
                if signal["id"] in sent_ids:
                    new_last_states[signal["_state_key"]] = signal["_state_value"]
                else:
                    new_signals.append(signal)
        except Exception as exc:
            failed_symbols += 1
            print(f"[ERROR] {symbol}: {type(exc).__name__}: {exc}")

    # Monitor only candles fetched successfully in this run; never stale snapshots.
    monitor_trades(state)

    print(f"[DIAG] Symbol scan summary: successful={successful_symbols} failed={failed_symbols} total={len(SYMBOLS)}")
    print("[DIAG] Strategy evaluation summary:")
    for key, counts in DIAG_COUNTS.items():
        print(
            f"[DIAG] {key}: evaluated={counts['evaluated']} new_signal={counts['new_signal']} "
            f"unchanged={counts['unchanged']} neutral={counts['neutral']} insufficient={counts['insufficient']}"
        )

    signals_by_symbol: dict[str, list[dict[str, Any]]] = {}
    for signal in new_signals:
        signals_by_symbol.setdefault(signal["symbol"], []).append(signal)

    day = _signal_day_key()
    day_counter = int(state["daily_counter"].get(day, 0) or 0)
    for symbol, symbol_signals in signals_by_symbol.items():
        packets, proposed_counter = build_trade_packets(symbol, symbol_signals, day, day_counter)
        if not packets:
            continue
        message = format_group(symbol, packets)
        try:
            delivered = send_telegram(message)
        except Exception as exc:
            send_failed_count += len(symbol_signals)
            names = ", ".join(signal["strategy"] for signal in symbol_signals)
            print(
                f"[ERROR] Telegram send failed for {symbol} [{names}]: "
                f"{type(exc).__name__}: {exc}"
            )
            continue
        if delivered:
            for signal in symbol_signals:
                sent_ids.add(signal["id"])
                new_last_states[signal["_state_key"]] = signal["_state_value"]
            for packet in packets:
                register_trade(state, packet)
            day_counter = proposed_counter
            state["daily_counter"][day] = day_counter
            sent_count += len(symbol_signals)
            print(
                f"[SENT] {symbol}: {len(symbol_signals)} strategy trigger(s), "
                f"{len(packets)} trade plan(s) delivered in one message"
            )
        else:
            send_failed_count += len(symbol_signals)

    send_scan_status(state)

    state["sent_ids"] = list(sent_ids)[-2500:]
    state["last_states"] = new_last_states
    if format_upgrade_pending and failed_symbols == 0 and send_failed_count == 0:
        state["signal_format_version"] = 2
    save_state(state)

    print(
        f"Finished. New strategy triggers: {len(new_signals)} / scanned symbols: {len(SYMBOLS)} "
        f"| telegram_sent={sent_count} telegram_failed={send_failed_count}"
    )
    if successful_symbols == 0 and SYMBOLS:
        raise SystemExit("All symbols failed during market-data retrieval/analysis; see [ERROR] lines above.")
    if send_failed_count:
        raise SystemExit("At least one signal could not be delivered to Telegram; failed states were left pending for retry.")
    if not new_signals:
        print("[INFO] No new regime was detected. Existing directions are not repeated every scan.")


if __name__ == "__main__":
    main()
