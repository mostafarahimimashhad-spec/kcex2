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

BASE_URL = (os.getenv("MEXC_BASE_URL", "https://contract.mexc.com").strip().rstrip("/")
            or "https://contract.mexc.com")
TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
STATE_PATH = Path(os.getenv("STATE_FILE", "data/sent_signals.json"))
REQUEST_DELAY_SECONDS = max(0.0, float(os.getenv("REQUEST_DELAY_SECONDS", "0.15")))
API_MAX_RETRIES = max(0, int(os.getenv("API_MAX_RETRIES", "3")))
API_TIMEOUT_SECONDS = max(5, int(os.getenv("API_TIMEOUT_SECONDS", "25")))
TELEGRAM_SEND_DELAY_SECONDS = max(0.0, float(os.getenv("TELEGRAM_SEND_DELAY_SECONDS", "1.05")))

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


def evaluate_symbol(symbol: str, previous_states: dict[str, int] | None = None):
    """Return newly alertable regimes and each strategy's latest observed state."""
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
        else:
            counts["unchanged"] += 1
            result = "same_direction_as_last_scan"

        print(
            f"[DIAG] {symbol} | {key} | previous_closed_candle={prev_candle} "
            f"current={current} previous_scan={previous_run} result={result} "
            f"candle={frame.index[-1].isoformat()}"
        )

        if should_emit_signal(previous_run, current):
            candle_time = frame.index[-1]
            signals.append({
                "id": f"{symbol}:{key}:{int(candle_time.timestamp())}:{current}",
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

    return signals, observed_states


def load_state() -> dict[str, Any]:
    default: dict[str, Any] = {"sent_ids": [], "last_states": {}}
    if not STATE_PATH.exists():
        return default
    try:
        saved = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            return default
        sent_ids = saved.get("sent_ids", [])
        last_states = saved.get("last_states", {})
        default["sent_ids"] = sent_ids if isinstance(sent_ids, list) else []
        default["last_states"] = last_states if isinstance(last_states, dict) else {}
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


def format_signal(signal: dict[str, Any]) -> str:
    direction = "🟢 LONG" if signal["direction"] == "LONG" else "🔴 SHORT"
    details = "\n".join(
        f"• {key}: {value:.4f}"
        for key, value in signal["details"].items()
        if isinstance(value, (int, float)) and np.isfinite(value)
    )
    return (
        f"{direction} | <b>{signal['symbol']}</b>\n"
        f"استراتژی: {signal['strategy_label']}\n"
        f"تایم‌فریم: {signal['timeframe']}\n"
        f"قیمت بسته‌شدن: <code>{signal['price']:.8g}</code>\n"
        f"زمان کندل: {signal['candle_time']}\n{details}\n"
        f"منبع قیمت: MEXC Futures\n"
        f"⚠️ فقط هشدار سیگنال؛ سفارش خودکار ثبت نمی‌شود."
    )


def main() -> None:
    reset_diagnostics()
    state = load_state()
    sent_ids = set(state.get("sent_ids", []))
    last_states = dict(state.get("last_states", {}))
    new_last_states = dict(last_states)
    new_signals: list[dict[str, Any]] = []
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
            symbol_signals, observed = evaluate_symbol(symbol, last_states)
            successful_symbols += 1
            # Neutral and already-known states can be saved immediately. A newly
            # active direction is saved only after Telegram confirms delivery.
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

    print(f"[DIAG] Symbol scan summary: successful={successful_symbols} failed={failed_symbols} total={len(SYMBOLS)}")
    print("[DIAG] Strategy evaluation summary:")
    for key, counts in DIAG_COUNTS.items():
        print(
            f"[DIAG] {key}: evaluated={counts['evaluated']} new_signal={counts['new_signal']} "
            f"unchanged={counts['unchanged']} neutral={counts['neutral']} insufficient={counts['insufficient']}"
        )

    # Group several strategy alerts for the same symbol into one Telegram
    # message. This avoids flooding the chat during the first baseline scan.
    grouped_signals: dict[str, list[dict[str, Any]]] = {}
    for signal in new_signals:
        grouped_signals.setdefault(signal["symbol"], []).append(signal)

    for symbol, symbol_signals in grouped_signals.items():
        message = "\n\n".join(format_signal(signal) for signal in symbol_signals)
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
            sent_count += len(symbol_signals)
            print(f"[SENT] {symbol}: {len(symbol_signals)} signal(s) delivered in one message")
        else:
            send_failed_count += len(symbol_signals)

    state["sent_ids"] = list(sent_ids)[-2500:]
    state["last_states"] = new_last_states
    save_state(state)

    print(
        f"Finished. New signals: {len(new_signals)} / scanned symbols: {len(SYMBOLS)} "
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
