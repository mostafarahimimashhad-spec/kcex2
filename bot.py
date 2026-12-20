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
# Minimum number of strategies (out of 4) that must agree with the signal direction.
MIN_AGREEING_STRATEGIES = max(1, int(os.getenv("MIN_AGREEING_STRATEGIES", "3")))
# Setup filter: volume + support/resistance (floors and ceilings).
USE_SETUP_FILTER = os.getenv("USE_SETUP_FILTER", "1").strip().lower() not in ("0", "false", "no", "")
# Volume is a helper, never a blocker: if buying/selling pressure agrees with the
# indicators, fewer agreeing strategies are needed.
MIN_AGREEING_WITH_VOLUME = max(1, int(os.getenv("MIN_AGREEING_WITH_VOLUME", "2")))
VOLUME_HELP_RATIO = max(0.0, float(os.getenv("VOLUME_HELP_RATIO", "1.0")))  # last-3-candle volume / prior-20 average
VOLUME_NET_MIN = max(0.0, float(os.getenv("VOLUME_NET_MIN", "0.2")))        # net buy/sell share of volume
ZONE_ATR = max(0.1, float(os.getenv("ZONE_ATR", "1.0")))                  # max distance from the S/R level, in ATR
MIN_ROOM_R = max(0.0, float(os.getenv("MIN_ROOM_R", "1.0")))              # free room to the opposite level, in R
SR_STOP_BUFFER_ATR = max(0.0, float(os.getenv("SR_STOP_BUFFER_ATR", "0.3")))
USE_SR_STOP = os.getenv("USE_SR_STOP", "1").strip().lower() not in ("0", "false", "no", "")
# Pullback signals: an already-active trend (same vote rules) that returns to support/resistance.
PULLBACK_ENABLED = os.getenv("PULLBACK_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")
PULLBACK_COOLDOWN_HOURS = max(0.0, float(os.getenv("PULLBACK_COOLDOWN_HOURS", "48")))
BREAKOUT_ENABLED = os.getenv("BREAKOUT_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")
BREAKOUT_COOLDOWN_HOURS = max(0.0, float(os.getenv("BREAKOUT_COOLDOWN_HOURS", "24")))
# A level counts only if it is a real floor/ceiling: score >= this (4H swing = 1, daily swing / 20d / 7d / yesterday = 2).
MIN_LEVEL_SCORE = max(1, int(os.getenv("MIN_LEVEL_SCORE", "2")))
# A strategy flip older than this is "stale": it no longer triggers a regular signal (pullback/breakout handle it).
REGIME_FRESH_CANDLES_4H = max(0, int(os.getenv("REGIME_FRESH_CANDLES_4H", "12")))
REGIME_FRESH_CANDLES_D = max(0, int(os.getenv("REGIME_FRESH_CANDLES_D", "3")))
# Open trades are closed (with a message) after this many hours without reaching SL or TP3.
MAX_TRADE_AGE_HOURS = max(0.0, float(os.getenv("MAX_TRADE_AGE_HOURS", "168")))
# Extra liquid coins are added automatically from MEXC's 24h turnover ranking (0 = off).
DYNAMIC_SYMBOLS_COUNT = max(0, int(os.getenv("DYNAMIC_SYMBOLS_COUNT", "30")))
DYNAMIC_MIN_TURNOVER = max(0.0, float(os.getenv("DYNAMIC_MIN_TURNOVER", "20000000")))
# Per-scan status of OPEN trades only (progress toward TP / SL); never lists every scanned coin.
SEND_SCAN_STATUS = os.getenv("SEND_SCAN_STATUS", "1").strip().lower() in ("1", "true", "yes")

# Golden signal: only ONE open golden at a time; reversal exit is golden-only.
GOLDEN_EXIT_ENABLED = os.getenv("GOLDEN_EXIT_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")
GOLDEN_EXIT_MIN_HOURS = max(0.0, float(os.getenv("GOLDEN_EXIT_MIN_HOURS", "24")))   # trade must be at least this old
GOLDEN_EXIT_MIN_OPPOSING = max(1, int(os.getenv("GOLDEN_EXIT_MIN_OPPOSING", "3")))  # opposing votes (of 4) = reversal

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

# Latest strategy votes / trends per symbol (used only for the golden reversal exit).
LATEST_VOTES: dict[str, dict[str, Any]] = {}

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



def build_trade_levels(entry: float, direction: str, atr: float, risk: float | None = None) -> dict[str, float]:
    """Build alert-only levels: 1.5 ATR risk (or an explicit S/R-based risk) and 1R/2R/3R targets."""
    if not np.isfinite(entry) or entry <= 0:
        raise ValueError(f"Invalid entry price: {entry}")
    if not np.isfinite(atr) or atr <= 0:
        raise ValueError(f"Invalid ATR value: {atr}")
    if risk is None:
        risk = atr * STOP_ATR_MULTIPLIER
    if not np.isfinite(risk) or risk <= 0:
        raise ValueError(f"Invalid risk distance: {risk}")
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

def volume_pressure(h4: pd.DataFrame) -> dict[str, Any]:
    """Volume helper: who is pushing with real volume over the last 3 closed 4H candles.

    vote = +1 (buying pressure), -1 (selling pressure) or 0 (unclear / thin volume).
    """
    volume = h4["volume"].astype(float)
    last = h4.iloc[-3:]
    vol = last["volume"].astype(float).to_numpy()
    sign = np.sign((last["close"].astype(float) - last["open"].astype(float)).to_numpy())
    total = float(vol.sum())
    net = float((vol * sign).sum() / total) if total > 0 else 0.0
    base = float(volume.iloc[-23:-3].mean())
    ratio = float(vol.mean()) / base if base > 0 else 0.0
    vote = 0
    if ratio >= VOLUME_HELP_RATIO:
        if net >= VOLUME_NET_MIN:
            vote = 1
        elif net <= -VOLUME_NET_MIN:
            vote = -1
    return {"vote": vote, "net": round(net, 2), "ratio": round(ratio, 2)}


def filter_by_vote_majority(
    signals: list[dict[str, Any]],
    votes: dict[str, int],
    min_agree: int | None = None,
    volume_vote: int = 0,
    min_agree_with_volume: int | None = None,
) -> list[dict[str, Any]]:
    """Allow only one direction per symbol: the side with more strategy votes.

    - LONG votes == SHORT votes (e.g. 2-2 or 1-1)  -> no signal at all.
    - Otherwise only signals in the majority direction survive, so LONG and
      SHORT are never sent together for the same symbol.
    - The majority side needs `min_agree` votes, or only `min_agree_with_volume`
      when the volume pressure agrees with that direction (volume helps, never blocks).
    """
    need = MIN_AGREEING_STRATEGIES if min_agree is None else max(1, min_agree)
    need_vol = MIN_AGREEING_WITH_VOLUME if min_agree_with_volume is None else max(1, min_agree_with_volume)
    long_count = sum(1 for key in STRATEGIES if votes.get(key, 0) == 1)
    short_count = sum(1 for key in STRATEGIES if votes.get(key, 0) == -1)
    if long_count == short_count:
        return []
    direction = "LONG" if long_count > short_count else "SHORT"
    if volume_vote == (1 if direction == "LONG" else -1):
        need = min(need, need_vol)
    if max(long_count, short_count) < need:
        return []
    return [signal for signal in signals if signal["direction"] == direction]


def swing_levels(df: pd.DataFrame, window: int, lookback: int) -> tuple[list[float], list[float]]:
    """Confirmed swing highs/lows (fractals) over the last `lookback` closed candles."""
    part = df.iloc[-lookback:]
    hi = part["high"].to_numpy(dtype=float)
    lo = part["low"].to_numpy(dtype=float)
    highs: list[float] = []
    lows: list[float] = []
    for i in range(window, len(part) - window):
        if hi[i] >= hi[i - window:i + window + 1].max():
            highs.append(float(hi[i]))
        if lo[i] <= lo[i - window:i + window + 1].min():
            lows.append(float(lo[i]))
    return highs, lows


def cluster_levels(items: list[tuple[float, int]], tolerance: float) -> list[tuple[float, int]]:
    """Merge nearby levels; the score of a cluster is the sum of its members' weights."""
    if not items:
        return []
    items = sorted(items)
    clusters: list[list[tuple[float, int]]] = [[items[0]]]
    for item in items[1:]:
        if item[0] - clusters[-1][0][0] <= tolerance:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    return [(sum(p for p, _ in c) / len(c), sum(w for _, w in c)) for c in clusters]


def find_sr_levels(h4: pd.DataFrame, daily: pd.DataFrame, atr: float | None = None) -> tuple[list[float], list[float]]:
    """Return (resistance/ceiling levels, support/floor levels).

    Sources: 4H swings (weight 1), daily swings and the 20-day floor/ceiling
    (weight 2), and the 7-day / yesterday extremes (weight 1: they are recent and
    unproven, so they only count when another level confirms them). The newest
    candles never form their own level: the last 12h are excluded from the 7-day
    extreme and yesterday is excluded from the 20-day one, so a fresh new low is
    not mistaken for a "support". With `atr`, nearby levels are merged and only
    levels with score >= MIN_LEVEL_SCORE are kept.
    """
    h4_hi, h4_lo = swing_levels(h4, 5, 250)
    d_hi, d_lo = swing_levels(daily, 3, 120)
    d20 = daily.iloc[-21:-1] if len(daily) > 21 else daily
    w7 = h4.iloc[-45:-3] if len(h4) > 45 else h4
    high_items = [(x, 1) for x in h4_hi] + [(x, 2) for x in d_hi] + [
        (float(d20["high"].max()), 2), (float(w7["high"].max()), 1), (float(daily["high"].iloc[-1]), 1),
    ]
    low_items = [(x, 1) for x in h4_lo] + [(x, 2) for x in d_lo] + [
        (float(d20["low"].min()), 2), (float(w7["low"].min()), 1), (float(daily["low"].iloc[-1]), 1),
    ]
    if atr is None:
        return [p for p, _ in high_items], [p for p, _ in low_items]
    tolerance = 0.4 * atr
    highs = [p for p, score in cluster_levels(high_items, tolerance) if score >= MIN_LEVEL_SCORE]
    lows = [p for p, score in cluster_levels(low_items, tolerance) if score >= MIN_LEVEL_SCORE]
    return highs, lows


def analyze_setup(direction: str, close: float, atr: float, h4: pd.DataFrame, daily: pd.DataFrame) -> dict[str, Any]:
    """Check support/resistance for one direction (volume is reported, never a blocker).

    LONG needs price at/just above a support (floor) with free room up to the
    next resistance; SHORT is the mirror image.
    """
    pressure = volume_pressure(h4)
    highs, lows = find_sr_levels(h4, daily, atr)
    result: dict[str, Any] = {
        "ok": False, "reason": "", "volume_ratio": pressure["ratio"],
        "volume_vote": pressure["vote"], "volume_net": pressure["net"],
        "support": None, "resistance": None, "risk": None, "room_r": None, "zone_atr": None,
    }

    if direction == "LONG":
        near = [x for x in lows if x <= close + 0.15 * atr]
        level = max(near) if near else None
        far = [x for x in highs if x > close]
        opposite = min(far) if far else None
        if level is None:
            result["reason"] = "no_support_below_price"
            return result
        distance = (close - level) / atr
        stop = level - SR_STOP_BUFFER_ATR * atr
        result["support"], result["resistance"] = level, opposite
    else:
        near = [x for x in highs if x >= close - 0.15 * atr]
        level = min(near) if near else None
        far = [x for x in lows if x < close]
        opposite = max(far) if far else None
        if level is None:
            result["reason"] = "no_resistance_above_price"
            return result
        distance = (level - close) / atr
        stop = level + SR_STOP_BUFFER_ATR * atr
        result["resistance"], result["support"] = level, opposite

    result["zone_atr"] = round(distance, 2)
    if USE_SR_STOP:
        risk = min(max(abs(close - stop), 1.0 * atr), 2.5 * atr)
    else:
        risk = atr * STOP_ATR_MULTIPLIER
    result["risk"] = risk
    if opposite is not None:
        result["room_r"] = round(abs(opposite - close) / risk, 2)

    if distance > ZONE_ATR:
        result["reason"] = f"far_from_level {distance:.2f} ATR > {ZONE_ATR}"
    elif result["room_r"] is not None and result["room_r"] < MIN_ROOM_R:
        result["reason"] = f"no_room_to_opposite_level {result['room_r']}R < {MIN_ROOM_R}R"
    else:
        result["ok"] = True
    return result


def analyze_breakout(direction: str, atr: float, h4: pd.DataFrame, daily: pd.DataFrame) -> dict[str, Any]:
    """Did the last closed 4H candle break a real ceiling (LONG) / floor (SHORT)?

    The level must be a clustered major level computed WITHOUT the breakout
    candle, the previous close must still be on the other side of it, and the
    close must be beyond it by at least 0.1 ATR (but not more than 1 ATR, so
    late/overextended entries are skipped). The broken level becomes the stop
    reference; free room to the next major level must be at least MIN_ROOM_R.
    """
    pressure = volume_pressure(h4)
    close = float(h4["close"].iloc[-1])
    prev_close = float(h4["close"].iloc[-2])
    highs, lows = find_sr_levels(h4.iloc[:-1], daily, atr)
    result: dict[str, Any] = {
        "ok": False, "reason": "", "volume_ratio": pressure["ratio"],
        "volume_vote": pressure["vote"], "volume_net": pressure["net"],
        "support": None, "resistance": None, "risk": None, "room_r": None, "zone_atr": None,
    }
    if direction == "LONG":
        crossed = [x for x in highs if prev_close <= x <= close - 0.1 * atr and close - x <= atr]
        if not crossed:
            result["reason"] = "no_ceiling_broken"
            return result
        level = max(crossed)
        above = [x for x in highs if x > close]
        opposite = min(above) if above else None
        stop = level - SR_STOP_BUFFER_ATR * atr
        result["support"], result["resistance"] = level, opposite
        result["zone_atr"] = round((close - level) / atr, 2)
    else:
        crossed = [x for x in lows if prev_close >= x >= close + 0.1 * atr and x - close <= atr]
        if not crossed:
            result["reason"] = "no_floor_broken"
            return result
        level = min(crossed)
        below = [x for x in lows if x < close]
        opposite = max(below) if below else None
        stop = level + SR_STOP_BUFFER_ATR * atr
        result["resistance"], result["support"] = level, opposite
        result["zone_atr"] = round((level - close) / atr, 2)
    risk = min(max(abs(close - stop), 1.0 * atr), 2.5 * atr) if USE_SR_STOP else atr * STOP_ATR_MULTIPLIER
    result["risk"] = risk
    result["level"] = level
    if opposite is not None:
        result["room_r"] = round(abs(opposite - close) / risk, 2)
        if result["room_r"] < MIN_ROOM_R:
            result["reason"] = f"no_room_after_breakout {result['room_r']}R < {MIN_ROOM_R}R"
            return result
    result["ok"] = True
    return result


def build_analysis_text(direction: str, agree: int, analysis: dict[str, Any], kind: str = "ZONE") -> str:
    """One short Persian analysis line set shown under the signal."""
    side = "لانگ" if direction == "LONG" else "شورت"
    if kind == "BREAKOUT":
        want = 1 if direction == "LONG" else -1
        vote = analysis.get("volume_vote", 0)
        helper = "حجم تأییدکننده است" if vote == want else ("حجم خلاف جهت است ⚠️" if vote == -want else "حجم خنثی")
        name = "سقف" if direction == "LONG" else "کف"
        parts = [
            f"{agree} از ۴ استراتژی {side}",
            f"شکست {name} <code>{analysis['level']:.8g}</code> با بسته‌شدن کندل 4H",
            f"{helper} ({analysis.get('volume_ratio', 0):.2f}× میانگین)",
        ]
        nxt = analysis.get("resistance") if direction == "LONG" else analysis.get("support")
        if nxt is not None and analysis.get("room_r") is not None:
            parts.append(f"تا سطح بعدی <code>{nxt:.8g}</code> حدود {analysis['room_r']}R جا هست")
        return "تحلیل: " + "، ".join(parts)
    level_name = "حمایت" if direction == "LONG" else "مقاومت"
    level = analysis.get("support") if direction == "LONG" else analysis.get("resistance")
    opposite_name = "مقاومت" if direction == "LONG" else "حمایت"
    opposite = analysis.get("resistance") if direction == "LONG" else analysis.get("support")
    parts = [f"{agree} از ۴ استراتژی {side}"]
    if level is not None:
        parts.append(f"قیمت نزدیک {level_name} <code>{level:.8g}</code> ({analysis.get('zone_atr', 0):.2f} ATR)")
    want = 1 if direction == "LONG" else -1
    vote = analysis.get("volume_vote", 0)
    if vote == want:
        helper = "حجم تأییدکننده است"
    elif vote == -want:
        helper = "حجم خلاف جهت است ⚠️"
    else:
        helper = "حجم خنثی"
    parts.append(f"{helper} ({analysis.get('volume_ratio', 0):.2f}× میانگین)")
    if opposite is not None and analysis.get("room_r") is not None:
        parts.append(f"تا {opposite_name} <code>{opposite:.8g}</code> حدود {analysis['room_r']}R جا هست")
    return "تحلیل: " + "، ".join(parts)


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


class InsufficientHistory(RuntimeError):
    """Coin is too new for the strategies (not enough closed candles); skipped quietly."""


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
        raise InsufficientHistory(
            f"{symbol} {interval}: not enough CLOSED candles ({len(df)}; minimum {minimum})"
        )
    return df


def pullback_on_cooldown(
    pullback_last: dict[str, str] | None, symbol: str, direction: str, candle_time: Any,
    suffix: str = "", hours: float | None = None,
) -> bool:
    limit_hours = PULLBACK_COOLDOWN_HOURS if hours is None else hours
    last = (pullback_last or {}).get(f"{symbol}:{direction}{suffix}")
    if not last or limit_hours <= 0:
        return False
    try:
        last_ts = pd.Timestamp(last)
        now_ts = pd.Timestamp(candle_time)
        if last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize("UTC")
        if now_ts.tzinfo is None:
            now_ts = now_ts.tz_localize("UTC")
    except (ValueError, TypeError):
        return False
    return (now_ts - last_ts) < pd.Timedelta(hours=limit_hours)


def consume_signal(signal: dict[str, Any], sent_ids: set, last_states: dict[str, Any], state: dict[str, Any]) -> None:
    """Mark a signal as handled (sent, or intentionally skipped) so it never repeats."""
    sent_ids.add(signal["id"])
    key = signal.get("_state_key")
    if key:
        last_states[key] = signal["_state_value"]
    if signal.get("strategy") in ("PULLBACK", "BREAKOUT"):
        stamp = signal.get("entry_candle_time") or signal.get("candle_time")
        suffix = ":BO" if signal["strategy"] == "BREAKOUT" else ""
        state.setdefault("pullback_last", {})[f"{signal['symbol']}:{signal['direction']}{suffix}"] = stamp


def golden_signal_score(
    direction: str,
    votes: dict[str, int],
    daily_trend: int,
    h4_trend: int,
    h4_adx: float,
) -> tuple[int, list[str]]:
    """Rank an already-generated signal for demo-only golden selection.

    This score never filters ordinary signals. It prioritizes the research
    findings: daily/4H trend alignment and strong 4H ADX. High volume is not
    rewarded because the holdout results did not support a high-volume filter.
    ADX-DI and Golden/Death disagreement is not independently penalized.
    """
    side = 1 if direction == "LONG" else -1
    score = 0
    reasons: list[str] = []
    if h4_trend == side:
        score += 20
        reasons.append("روند ۴ساعته هم‌جهت")
    elif h4_trend == -side:
        score -= 8
        reasons.append("روند ۴ساعته مخالف")
    if daily_trend == side:
        score += 15
        reasons.append("روند روزانه هم‌جهت")
    elif daily_trend == -side:
        score -= 8
        reasons.append("روند روزانه مخالف")
    if h4_trend == side and daily_trend == side:
        score += 15
        reasons.append("هم‌جهتی روند روزانه و ۴ساعته")
    if np.isfinite(h4_adx) and h4_adx >= 25:
        score += 25
        reasons.append("ADX چهار‌ساعته حداقل ۲۵")
    agreeing = sum(1 for value in votes.values() if value == side)
    if agreeing >= 3:
        score += 10
        reasons.append(f"{agreeing} رأی موافق")
    if agreeing == 4:
        score += 5
        reasons.append("هر ۴ رأی موافق")
    # Daily EMA and 4H Triple EMA already define the two trend directions
    # above; do not double-count the same information as separate bonuses.
    return score, reasons


def evaluate_symbol(
    symbol: str,
    previous_states: dict[str, int] | None = None,
    force_refresh: bool = False,
    pullback_last: dict[str, str] | None = None,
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
        values = state_series.to_numpy()
        changed_at = np.nonzero(values != current)[0]
        age_candles = (len(values) - 1 - int(changed_at[-1])) if len(changed_at) else len(values)
        fresh_limit = REGIME_FRESH_CANDLES_D if STRATEGIES[key][1] == "1D" else REGIME_FRESH_CANDLES_4H
        is_fresh = fresh_limit <= 0 or age_candles <= fresh_limit
        if current == 0:
            counts["neutral"] += 1
            result = "neutral_state"
        elif should_emit_signal(previous_run, current) and not is_fresh:
            counts["unchanged"] += 1
            result = f"stale_regime_change_skipped age={age_candles}"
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

        if (should_emit_signal(previous_run, current) and is_fresh) or (force_refresh and current != 0):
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
    h4_adx_series, _, _ = adx_calc(h4)
    h4_adx_value = float(h4_adx_series.iloc[-1]) if len(h4_adx_series) else float("nan")
    daily_trend_direction = int(ema_state.iloc[-1]) if len(ema_state) else 0
    h4_trend_direction = int(triple_state.iloc[-1]) if len(triple_state) else 0
    LATEST_VOTES[symbol] = {
        "votes": dict(latest_votes),
        "daily_trend": daily_trend_direction,
        "h4_trend": h4_trend_direction,
        "candle_time": h4.index[-1].isoformat(),
    }
    before = len(signals)
    helper = volume_pressure(h4)
    signals = filter_by_vote_majority(signals, latest_votes, volume_vote=helper["vote"])
    if len(signals) != before:
        print(
            f"[DIAG] {symbol} | vote_filter dropped {before - len(signals)} signal(s) "
            f"(LONG {vote_stats['long_pct']}% / SHORT {vote_stats['short_pct']}% | volume_vote={helper['vote']})"
        )
    market = LATEST_MARKET[symbol]
    analyses: dict[str, dict[str, Any]] = {}
    if USE_SETUP_FILTER:
        kept: list[dict[str, Any]] = []
        for signal in signals:
            direction = signal["direction"]
            if direction not in analyses:
                analyses[direction] = analyze_setup(direction, market["close"], market["atr"], h4, daily)
                a = analyses[direction]
                print(
                    f"[DIAG] {symbol} | setup {direction} ok={a['ok']} {a['reason']} "
                    f"vol={a['volume_ratio']}x support={a['support']} resistance={a['resistance']} "
                    f"zone_atr={a['zone_atr']} room_r={a['room_r']}"
                )
            if analyses[direction]["ok"]:
                kept.append(signal)
        signals = kept

        # Extra setups on an already active trend (same vote rules as regular signals):
        #  1) BREAKOUT: the last 4H candle closed through a real ceiling/floor.
        #  2) PULLBACK: price is back at support/resistance and the last 4H candle confirms.
        if (PULLBACK_ENABLED or BREAKOUT_ENABLED) and not signals:
            last_open, last_close = float(h4["open"].iloc[-1]), float(h4["close"].iloc[-1])
            candle_ts = h4.index[-1]
            for direction in ("LONG", "SHORT"):
                if not filter_by_vote_majority([{"direction": direction}], latest_votes, volume_vote=helper["vote"]):
                    continue
                chosen: tuple[str, str, dict[str, Any]] | None = None

                if BREAKOUT_ENABLED:
                    if pullback_on_cooldown(pullback_last, symbol, direction, candle_ts, ":BO", BREAKOUT_COOLDOWN_HOURS):
                        print(f"[DIAG] {symbol} | breakout {direction} skipped: cooldown")
                    else:
                        breakout = analyze_breakout(direction, market["atr"], h4, daily)
                        print(
                            f"[DIAG] {symbol} | breakout {direction} ok={breakout['ok']} {breakout['reason']} "
                            f"room_r={breakout['room_r']}"
                        )
                        if breakout["ok"]:
                            chosen = ("BREAKOUT", "شکست سقف" if direction == "LONG" else "شکست کف", breakout)

                if chosen is None and PULLBACK_ENABLED:
                    if pullback_on_cooldown(pullback_last, symbol, direction, candle_ts):
                        print(f"[DIAG] {symbol} | pullback {direction} skipped: cooldown")
                    else:
                        bounced = last_close > last_open if direction == "LONG" else last_close < last_open
                        if not bounced:
                            print(f"[DIAG] {symbol} | pullback {direction} skipped: last 4H candle does not confirm")
                        else:
                            analysis = analyses.get(direction) or analyze_setup(
                                direction, market["close"], market["atr"], h4, daily
                            )
                            analyses[direction] = analysis
                            print(
                                f"[DIAG] {symbol} | pullback {direction} ok={analysis['ok']} {analysis['reason']} "
                                f"support={analysis['support']} resistance={analysis['resistance']} "
                                f"zone_atr={analysis['zone_atr']} room_r={analysis['room_r']}"
                            )
                            if analysis["ok"]:
                                label = "پولبک به حمایت" if direction == "LONG" else "پولبک به مقاومت"
                                chosen = ("PULLBACK", label, analysis)

                if chosen is None:
                    continue
                kind, label, analysis = chosen
                signals.append({
                    "id": f"{symbol}:{kind}:{direction}:{int(candle_ts.timestamp())}",
                    "symbol": symbol,
                    "strategy": kind,
                    "strategy_label": label,
                    "timeframe": "4H",
                    "direction": direction,
                    "price": float(h4.close.iloc[-1]),
                    "candle_time": candle_ts.isoformat(),
                    "details": {},
                    "_state_key": None,
                    "_state_value": 0,
                    "_analysis": analysis,
                })
    for signal in signals:
        analysis = signal.pop("_analysis", None) or analyses.get(signal["direction"])
        levels = build_trade_levels(
            market["close"], signal["direction"], market["atr"],
            risk=analysis["risk"] if analysis and USE_SETUP_FILTER else None,
        )
        signal.update(levels)
        if analysis:
            agree = sum(1 for key in STRATEGIES if latest_votes.get(key, 0) == (1 if signal["direction"] == "LONG" else -1))
            signal["analysis_text"] = build_analysis_text(
                signal["direction"], agree, analysis,
                kind="BREAKOUT" if signal.get("strategy") == "BREAKOUT" else "ZONE",
            )
            signal["volume_ratio"] = analysis["volume_ratio"]
            signal["support"] = analysis["support"]
            signal["resistance"] = analysis["resistance"]
        signal.update(vote_stats)
        signal["strategy_votes"] = dict(latest_votes)
        context = {
            "daily_trend_direction": daily_trend_direction,
            "h4_trend_direction": h4_trend_direction,
            "h4_adx": round(h4_adx_value, 2) if np.isfinite(h4_adx_value) else None,
            "daily_trend_aligned": daily_trend_direction == (1 if signal["direction"] == "LONG" else -1),
            "h4_trend_aligned": h4_trend_direction == (1 if signal["direction"] == "LONG" else -1),
        }
        score, score_reasons = golden_signal_score(
            signal["direction"], latest_votes, daily_trend_direction,
            h4_trend_direction, h4_adx_value,
        )
        signal["golden_score"] = score
        signal["golden_reasons"] = score_reasons
        signal["market_context"] = context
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
        "pullback_last": {},
        "baseline_pending": False,
        "golden_history": None,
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
        default["pullback_last"] = saved.get("pullback_last", {}) if isinstance(saved.get("pullback_last", {}), dict) else {}
        default["baseline_pending"] = bool(saved.get("baseline_pending", False))
        default["golden_history"] = saved.get("golden_history") if isinstance(saved.get("golden_history"), list) else None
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
            "analysis_text": lead.get("analysis_text", ""),
            "golden_score": max(int(item.get("golden_score", 0)) for item in members),
            "golden_reasons": list(max(members, key=lambda item: int(item.get("golden_score", 0))).get("golden_reasons", [])),
            "market_context": dict(lead.get("market_context", {})),
            "is_golden": False,
        })
    return packets, counter


def level_pct(entry: float, level: float, direction: str) -> float:
    """Signed % of a level from entry, in profit direction (SL negative, TPs positive)."""
    entry = float(entry)
    if entry <= 0:
        return 0.0
    move = (float(level) - entry) / entry * 100
    return move if direction == "LONG" else -move


def level_line(label: str, packet: dict[str, Any], key: str) -> str:
    """One message line: price + % from entry (+ R multiple of the stop distance)."""
    try:
        price = float(packet[key])
        entry = float(packet["entry"])
        pct = level_pct(entry, price, packet["direction"])
        risk = abs(entry - float(packet["stop_loss"]))
        r_text = f" | {abs(price - entry) / risk:.1f}R" if risk > 0 and key != "stop_loss" else ""
        return f"{label}: <code>{price:.8g}</code> (<b>{pct:+.2f}%</b>{r_text})"
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return f"{label}: <code>{packet.get(key)}</code>"


def format_group(symbol: str, packets: list[dict[str, Any]]) -> str:
    """Format all newly triggered direction-specific trades for one symbol."""
    blocks: list[str] = []
    for packet in packets:
        direction_label = "🟢 LONG" if packet["direction"] == "LONG" else "🔴 SHORT"
        trigger_labels = "، ".join(packet["strategy_labels"]) or "نامشخص"
        golden_header = (
            f"🌟 <b>سیگنال طلایی این دوره اسکن | امتیاز {packet.get('golden_score', 0)}</b>\n"
            f"دلایل: {'، '.join(packet.get('golden_reasons', [])) or 'بالاترین امتیاز بین سیگنال‌های همین دوره'}\n"
            if packet.get("is_golden") else ""
        )
        analysis = f"{packet['analysis_text']}\n" if packet.get("analysis_text") else ""
        blocks.append(
            golden_header
            + f"{direction_label} | <b>{symbol}</b>\n"
            + f"شماره سیگنال: <b>{packet['number']}</b>\n"
            + f"استراتژی‌های صادرکننده: {trigger_labels}\n"
            + f"ورود (بسته‌شدن 4H): <code>{packet['entry']:.8g}</code>\n"
            + level_line("حد ضرر", packet, "stop_loss") + "\n"
            + level_line("TP1", packet, "tp1") + "\n"
            + level_line("TP2", packet, "tp2") + "\n"
            + level_line("TP3", packet, "tp3") + "\n"
            + f"هم‌جهتی ۴ استراتژی: LONG {packet['long_pct']:.1f}% | "
            + f"SHORT {packet['short_pct']:.1f}% | خنثی {packet['neutral_pct']:.1f}%\n"
            + analysis
            + f"کندل ورود: {packet['entry_candle_time']}\n"
            + "پیگیری: بررسی TP و SL پس از بسته‌شدن هر کندل 4H"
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
        "is_golden": bool(packet.get("is_golden", False)),
        "golden_score": int(packet.get("golden_score", 0)),
        "golden_reasons": list(packet.get("golden_reasons", [])) if packet.get("is_golden") else [],
        "status": "OPEN",
        "tp1_hit": False,
        "tp2_hit": False,
        "tp3_hit": False,
        "opened_at": packet["entry_candle_time"],
        "last_checked_candle": packet["entry_candle_time"],
    }


def trade_result_pct(trade: dict[str, Any], price: float) -> float:
    entry = float(trade["entry"])
    move = (float(price) - entry) / entry * 100 if entry > 0 else 0.0
    return move if trade["direction"] == "LONG" else -move


def _archive_trade(
    state: dict[str, Any], trade_key: str, trade: dict[str, Any], status: str, candle_time: str,
    price: float | None = None,
) -> None:
    archived = dict(trade)
    if price is not None:
        archived["closed_price"] = float(price)
        archived["result_pct"] = round(trade_result_pct(trade, price), 3)
    elif status == "SL_HIT" and trade.get("stop_loss") is not None:
        archived["closed_price"] = float(trade["stop_loss"])
        archived["result_pct"] = round(level_pct(trade["entry"], trade["stop_loss"], trade["direction"]), 3)
    elif status == "TP3_HIT" and trade.get("tp3") is not None:
        archived["closed_price"] = float(trade["tp3"])
        archived["result_pct"] = round(level_pct(trade["entry"], trade["tp3"], trade["direction"]), 3)
    archived["status"] = status
    archived["closed_at"] = candle_time
    archived["closed_level"] = {"SL_HIT": "SL", "TP3_HIT": "TP3"}.get(status, status)
    state.setdefault("trade_history", []).append(archived)
    state["trade_history"] = state["trade_history"][-1000:]
    if archived.get("is_golden") and "result_pct" in archived:
        golden_log = state.get("golden_history")
        if not isinstance(golden_log, list):
            golden_log = []
        golden_log.append(_golden_record(archived))
        state["golden_history"] = golden_log[-5000:]
    state.setdefault("active_trades", {}).pop(trade_key, None)


def _market_snapshot(h4: pd.DataFrame) -> dict[str, Any]:
    """Minimal closed-4H snapshot (enough for SL/TP tracking and status)."""
    return {
        "high": float(h4.high.iloc[-1]),
        "low": float(h4.low.iloc[-1]),
        "close": float(h4.close.iloc[-1]),
        "atr": None,
        "candle_time": h4.index[-1].isoformat(),
        "candles": [
            {"high": float(row.high), "low": float(row.low), "candle_time": timestamp.isoformat()}
            for timestamp, row in h4.iterrows()
        ],
    }


def refresh_open_trade_markets(state: dict[str, Any]) -> None:
    """Make sure EVERY open trade has fresh candles, even if its coin is no longer
    in this scan's symbol list (the dynamic top-volume list changes every run).
    Without this, such trades were silently skipped: no SL/TP check, no status."""
    by_symbol: dict[str, list[dict[str, Any]]] = {}
    for trade in state.get("active_trades", {}).values():
        if trade.get("symbol"):
            by_symbol.setdefault(trade["symbol"], []).append(trade)
    for symbol, trades in sorted(by_symbol.items()):
        if symbol in LATEST_MARKET:
            for trade in trades:
                trade["missing_scans"] = 0
            continue
        try:
            LATEST_MARKET[symbol] = _market_snapshot(fetch_klines(symbol, "Hour4", 360))
            for trade in trades:
                trade["missing_scans"] = 0
            print(f"[TRACK] {symbol}: not in scan list; fetched candles for {len(trades)} open trade(s)")
        except Exception as exc:
            print(f"[WARN] tracking data unavailable for {symbol}: {type(exc).__name__}: {exc}")
            for trade in trades:
                trade["missing_scans"] = int(trade.get("missing_scans", 0) or 0) + 1
                if trade["missing_scans"] == 3:
                    try:
                        send_telegram(
                            f"⚠️ <b>پیگیری متوقف شد</b> | {symbol} | {trade.get('direction')}\n"
                            f"شماره: <b>{trade.get('number', '')}</b>\n"
                            "داده قیمت این کوین در ۳ اسکن پشت‌سرهم دریافت نشد "
                            "(احتمالاً از صرافی حذف یا موقتاً در دسترس نیست). دستی چک کنید."
                        )
                    except Exception as send_exc:
                        print(f"[WARN] missing-data Telegram failed: {send_exc}")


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
            # Best / worst excursion since entry (in % of entry, profit direction).
            try:
                fav = level_pct(trade["entry"], high if is_long else low, trade["direction"])
                adv = level_pct(trade["entry"], low if is_long else high, trade["direction"])
                trade["best_pct"] = round(max(float(trade.get("best_pct", 0.0)), fav), 3)
                trade["worst_pct"] = round(min(float(trade.get("worst_pct", 0.0)), adv), 3)
            except (KeyError, TypeError, ValueError):
                pass
            sl_hit = low <= float(trade["stop_loss"]) if is_long else high >= float(trade["stop_loss"])

            # Conservative ordering: if SL and one or more targets occur in
            # this OHLC candle, report SL only because intrabar order is unknown.
            if sl_hit:
                try:
                    delivered = send_telegram(
                        f"{'🌟 ' if trade.get('is_golden') else ''}🛑 <b>حد ضرر خورد</b> | {symbol} | {trade['direction']}\n"
                        f"شماره: <b>{trade.get('number', trade_key)}</b>\n"
                        f"SL: <code>{float(trade['stop_loss']):.8g}</code> ({level_pct(trade['entry'], trade['stop_loss'], trade['direction']):+.2f}%)"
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
                            f"{'🌟 ' if trade.get('is_golden') else ''}🎯 <b>TP{number} خورد</b> | {symbol} | {trade['direction']}\n"
                            f"شماره: <b>{trade.get('number', trade_key)}</b>\n"
                            f"هدف: <code>{target:.8g}</code> ({level_pct(trade['entry'], target, trade['direction']):+.2f}%)"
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


def expire_old_trades(state: dict[str, Any]) -> None:
    """Close trades that reached neither SL nor TP3 within MAX_TRADE_AGE_HOURS."""
    if MAX_TRADE_AGE_HOURS <= 0:
        return
    for trade_key, trade in list(state.get("active_trades", {}).items()):
        market = LATEST_MARKET.get(trade.get("symbol"))
        if not market:
            continue
        try:
            opened = pd.Timestamp(trade["opened_at"])
            now_ts = pd.Timestamp(market["candle_time"])
            if opened.tzinfo is None:
                opened = opened.tz_localize("UTC")
            if now_ts.tzinfo is None:
                now_ts = now_ts.tz_localize("UTC")
        except (KeyError, ValueError, TypeError):
            continue
        if (now_ts - opened) < pd.Timedelta(hours=MAX_TRADE_AGE_HOURS):
            continue
        price = float(market["close"])
        result = trade_result_pct(trade, price)
        hits = sum(1 for n in (1, 2, 3) if trade.get(f"tp{n}_hit"))
        try:
            delivered = send_telegram(
                f"{'🌟 ' if trade.get('is_golden') else ''}⏱ <b>معامله منقضی شد</b> | {trade['symbol']} | {trade['direction']}\n"
                f"شماره: <b>{trade.get('number', trade_key)}</b>\n"
                f"بعد از {MAX_TRADE_AGE_HOURS / 24:g} روز به SL و TP3 نرسید؛ پیشنهاد: ببندید.\n"
                f"قیمت فعلی: <code>{price:.8g}</code> | نتیجه: <b>{result:+.2f}%</b>"
                + (f" | TP{hits}✔" if hits else "")
            )
        except Exception as exc:
            print(f"[WARN] expiry Telegram failed {trade.get('symbol')}: {exc}")
            delivered = False
        if delivered:
            _archive_trade(state, trade_key, trade, "EXPIRED", market["candle_time"], price=price)


# ---------------------------------------------------------------------------
# Golden signal: single open slot, reversal exit, dedicated stats and tracking
# ---------------------------------------------------------------------------
def _golden_record(archived: dict[str, Any]) -> dict[str, Any]:
    return {
        "number": archived.get("number"),
        "symbol": archived.get("symbol"),
        "direction": archived.get("direction"),
        "status": archived.get("status"),
        "result_pct": float(archived.get("result_pct", 0.0) or 0.0),
        "tp1_hit": bool(archived.get("tp1_hit", False)),
        "opened_at": archived.get("opened_at"),
        "closed_at": archived.get("closed_at"),
    }


def golden_open_trades(state: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (key, trade) for key, trade in state.get("active_trades", {}).items()
        if trade.get("is_golden") and trade.get("status", "OPEN") == "OPEN"
    ]


def ensure_golden_history(state: dict[str, Any]) -> None:
    """Build the golden log once from older trade_history entries (state migration)."""
    if isinstance(state.get("golden_history"), list):
        return
    records: list[dict[str, Any]] = []
    for item in state.get("trade_history", []):
        if not item.get("is_golden"):
            continue
        archived = dict(item)
        if "result_pct" not in archived:
            try:
                if archived.get("status") == "SL_HIT":
                    archived["result_pct"] = level_pct(archived["entry"], archived["stop_loss"], archived["direction"])
                elif archived.get("status") == "TP3_HIT":
                    archived["result_pct"] = level_pct(archived["entry"], archived["tp3"], archived["direction"])
            except (KeyError, TypeError, ValueError):
                pass
        if "result_pct" in archived:
            records.append(_golden_record(archived))
    state["golden_history"] = records


def golden_stats(state: dict[str, Any]) -> dict[str, Any]:
    records = state.get("golden_history") or []
    results = [float(r.get("result_pct", 0.0) or 0.0) for r in records]
    wins = sum(1 for x in results if x > 0)
    losses = sum(1 for x in results if x < 0)
    total = len(results)
    return {
        "total": total,
        "wins": wins,
        "losses": losses,
        "flat": total - wins - losses,
        "win_rate": (wins / total * 100.0) if total else 0.0,
        "net_pct": sum(results),
        "avg_pct": (sum(results) / total) if total else 0.0,
        "best_pct": max(results) if results else 0.0,
        "worst_pct": min(results) if results else 0.0,
        "tp1_touched": sum(1 for r in records if r.get("tp1_hit")),
        "gross_win": sum(x for x in results if x > 0),
        "gross_loss": sum(x for x in results if x < 0),
    }


def golden_stats_text(state: dict[str, Any]) -> str:
    st = golden_stats(state)
    if not st["total"]:
        return "📈 <b>آمار سیگنال طلایی:</b> هنوز هیچ سیگنال طلایی بسته نشده."
    lines = [
        "📈 <b>آمار سیگنال طلایی (از ابتدا، جدا از بقیه)</b>",
        f"تعداد بسته‌شده: <b>{st['total']}</b> | ✅ مثبت: <b>{st['wins']}</b> | ❌ منفی: <b>{st['losses']}</b>"
        + (f" | ➖ صفر: {st['flat']}" if st["flat"] else ""),
        f"درصد موفقیت: <b>{st['win_rate']:.0f}%</b> | رسیده به TP1: {st['tp1_touched']}",
        f"جمع سود: <b>{st['gross_win']:+.2f}%</b> | جمع ضرر: <b>{st['gross_loss']:+.2f}%</b>",
        f"{'🟢' if st['net_pct'] >= 0 else '🔴'} <b>نتیجه خالص کل: {st['net_pct']:+.2f}%</b>"
        f" | میانگین هر معامله: {st['avg_pct']:+.2f}%",
        f"بهترین: {st['best_pct']:+.2f}% | بدترین: {st['worst_pct']:+.2f}%",
    ]
    return "\n".join(lines)


def golden_reversal_reason(trade: dict[str, Any], info: dict[str, Any] | None) -> str | None:
    """Return a Persian reason if the market has turned against an open golden trade."""
    if not info:
        return None
    side = 1 if trade.get("direction") == "LONG" else -1
    votes = info.get("votes", {})
    opposing = sum(1 for value in votes.values() if value == -side)
    daily, h4 = info.get("daily_trend", 0), info.get("h4_trend", 0)
    reasons: list[str] = []
    if opposing >= GOLDEN_EXIT_MIN_OPPOSING:
        reasons.append(f"{opposing} از ۴ استراتژی خلاف جهت معامله شدند")
    if daily == -side and h4 == -side:
        reasons.append("روند روزانه و ۴ساعته هر دو برگشتند")
    return " + ".join(reasons) if reasons else None


def check_golden_exits(state: dict[str, Any]) -> None:
    """Golden-only: if a long-running golden trade shows reversal conditions, tell the user to exit.

    This frees the single golden slot, so a new golden can be issued in the same scan.
    """
    if not GOLDEN_EXIT_ENABLED:
        return
    for trade_key, trade in golden_open_trades(state):
        symbol = trade["symbol"]
        market = LATEST_MARKET.get(symbol)
        if not market:
            continue
        if symbol not in LATEST_VOTES:
            try:
                evaluate_symbol(symbol, {})  # refreshes LATEST_VOTES/LATEST_MARKET only; signals ignored
            except Exception as exc:
                print(f"[WARN] golden exit check: votes unavailable for {symbol}: {type(exc).__name__}: {exc}")
                continue
            market = LATEST_MARKET.get(symbol) or market
        try:
            opened = pd.Timestamp(trade["opened_at"])
            now_ts = pd.Timestamp(market["candle_time"])
            if opened.tzinfo is None:
                opened = opened.tz_localize("UTC")
            if now_ts.tzinfo is None:
                now_ts = now_ts.tz_localize("UTC")
            age_hours = (now_ts - opened).total_seconds() / 3600
        except (KeyError, ValueError, TypeError):
            continue
        if age_hours < GOLDEN_EXIT_MIN_HOURS:
            continue
        reason = golden_reversal_reason(trade, LATEST_VOTES.get(symbol))
        if not reason:
            continue
        price = float(market["close"])
        result = trade_result_pct(trade, price)
        hits = sum(1 for n in (1, 2, 3) if trade.get(f"tp{n}_hit"))
        try:
            delivered = send_telegram(
                f"🌟🚪 <b>خروج از سیگنال طلایی</b> | {symbol} | {trade['direction']}\n"
                f"شماره: <b>{trade.get('number', trade_key)}</b>\n"
                f"احتمال برگشت بازار: {reason}\n"
                f"قیمت خروج: <code>{price:.8g}</code> | ورود: <code>{float(trade['entry']):.8g}</code>\n"
                f"نتیجه: <b>{result:+.2f}%</b>" + (f" | TP{hits}✔" if hits else "") + "\n"
                "این معامله بسته شد؛ سیگنال طلایی بعدی (اگر باشد) مجاز است."
            )
        except Exception as exc:
            print(f"[WARN] golden exit Telegram failed {symbol}: {exc}")
            delivered = False
        if delivered:
            _archive_trade(state, trade_key, trade, "GOLDEN_EXIT", market["candle_time"], price=price)
            print(f"[GOLDEN] exit {symbol} {trade['direction']} result={result:+.2f}% reason={reason}")


def golden_extra_lines(trade: dict[str, Any]) -> list[str]:
    """Extra lines for the dedicated golden follow-up (display only)."""
    lines: list[str] = []
    score = trade.get("golden_score")
    reasons = "، ".join(trade.get("golden_reasons") or [])
    if score is not None:
        lines.append(f"🌟 امتیاز طلایی: <b>{score}</b>" + (f" | {reasons}" if reasons else ""))
    info = LATEST_VOTES.get(trade.get("symbol"))
    if info:
        side = 1 if trade.get("direction") == "LONG" else -1
        votes = info.get("votes", {})
        agree = sum(1 for v in votes.values() if v == side)
        against = sum(1 for v in votes.values() if v == -side)

        def _t(value: int) -> str:
            return "هم‌جهت ✅" if value == side else ("مخالف ⚠️" if value == -side else "خنثی")

        warn = "  🚨 شرایط برگشت" if golden_reversal_reason(trade, info) else ""
        lines.append(
            f"🧭 رأی استراتژی‌ها: {agree} موافق | {against} مخالف | روزانه {_t(info.get('daily_trend', 0))} | ۴ساعته {_t(info.get('h4_trend', 0))}{warn}"
        )
    return lines


def fetch_dynamic_symbols(count: int, min_turnover: float) -> list[str]:
    """Top USDT perpetuals by 24h turnover from MEXC (empty list on any problem)."""
    if count <= 0:
        return []
    try:
        response = requests.get(f"{BASE_URL}/api/v1/contract/ticker", timeout=API_TIMEOUT_SECONDS)
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(rows, dict):
            rows = [rows]
        if not isinstance(rows, list):
            raise RuntimeError("unexpected ticker payload")
        ranked: list[tuple[float, str]] = []
        for row in rows:
            symbol = str(row.get("symbol", "")).upper()
            try:
                turnover = float(row.get("amount24", 0) or 0)
            except (TypeError, ValueError):
                continue
            if symbol.endswith("_USDT") and turnover >= min_turnover:
                ranked.append((turnover, symbol))
        ranked.sort(reverse=True)
        return [symbol for _, symbol in ranked[:count]]
    except Exception as exc:
        print(f"[WARN] dynamic symbol list unavailable, using the fixed list only: {type(exc).__name__}: {exc}")
        return []


def resolve_symbols() -> list[str]:
    merged = list(SYMBOLS)
    for symbol in fetch_dynamic_symbols(DYNAMIC_SYMBOLS_COUNT, DYNAMIC_MIN_TURNOVER):
        if symbol not in merged:
            merged.append(symbol)
    return merged


def progress_text(trade: dict[str, Any], price: float) -> str:
    """How far the price is toward the next TP (in profit) or toward the stop (in loss), in %."""
    try:
        entry = float(trade["entry"])
    except (KeyError, TypeError, ValueError):
        return ""
    is_long = trade.get("direction") == "LONG"
    gain = (price - entry) if is_long else (entry - price)
    if gain > 0:
        for n in (1, 2, 3):
            target = trade.get(f"tp{n}")
            if target and not trade.get(f"tp{n}_hit"):
                distance = abs(float(target) - entry)
                if distance > 0:
                    return f" ({min(100.0, gain / distance * 100):.0f}٪ تا TP{n})"
                break
    elif gain < 0:
        stop = trade.get("stop_loss")
        if stop:
            distance = abs(entry - float(stop))
            if distance > 0:
                return f" ({min(100.0, -gain / distance * 100):.0f}٪ تا حد ضرر)"
    return ""


def _fmt_age(trade: dict[str, Any], market: dict[str, Any]) -> str:
    try:
        opened = pd.Timestamp(trade["opened_at"])
        now_ts = pd.Timestamp(market["candle_time"])
        if opened.tzinfo is None:
            opened = opened.tz_localize("UTC")
        if now_ts.tzinfo is None:
            now_ts = now_ts.tz_localize("UTC")
        hours = max(0, int((now_ts - opened).total_seconds() // 3600))
    except (KeyError, ValueError, TypeError):
        return ""
    return f"{hours // 24}d {hours % 24}h" if hours >= 24 else f"{hours}h"


def _progress_bar(trade: dict[str, Any], price: float, width: int = 11) -> str:
    """Text gauge: SL ... entry ... TP1 (after TP1: entry ... next target)."""
    try:
        sign = 1.0 if trade["direction"] == "LONG" else -1.0
        entry = float(trade["entry"])
        if trade.get("tp1_hit"):
            lower, left = entry, "ورود"
            nxt = next((n for n in (2, 3) if not trade.get(f"tp{n}_hit") and trade.get(f"tp{n}")), None)
            if nxt is None:
                return ""
            upper, right = float(trade[f"tp{nxt}"]), f"TP{nxt}"
        else:
            lower, left = float(trade["stop_loss"]), "SL"
            upper, right = float(trade["tp1"]), "TP1"
        lo, hi, cur = sign * lower, sign * upper, sign * price
        if hi <= lo:
            return ""
        pos = min(1.0, max(0.0, (cur - lo) / (hi - lo)))
        idx = round(pos * (width - 1))
        body = "".join("●" if i == idx else "─" for i in range(width))
        return f"{left} ├{body}┤ {right}"
    except (KeyError, TypeError, ValueError):
        return ""


def _dist_pct(price: float, level: float, direction: str, toward_up: bool) -> float:
    """% the price still has to travel to reach `level` (0 if already beyond)."""
    if price <= 0:
        return 0.0
    gap = (level - price) / price * 100 if toward_up else (price - level) / price * 100
    return max(0.0, gap)


def build_scan_status(state: dict[str, Any], golden: bool | None = None) -> list[str]:
    """Detailed per-scan report: one block per open signal (display only).

    The golden trade always comes first. ``golden=True`` returns only golden
    blocks, ``golden=False`` only the others, ``None`` everything.
    """
    lines: list[str] = []
    trades = sorted(state.get("active_trades", {}).values(), key=lambda item: 0 if item.get("is_golden") else 1)
    if golden is True:
        trades = [item for item in trades if item.get("is_golden")]
    elif golden is False:
        trades = [item for item in trades if not item.get("is_golden")]
    for trade in trades:
        symbol = trade.get("symbol")
        market = LATEST_MARKET.get(symbol)
        side = "🟢" if trade.get("direction") == "LONG" else "🔴"
        star = "🌟 " if trade.get("is_golden") else ""
        head = f"{star}{side} <b>{symbol}</b> {trade.get('direction')} #{trade.get('number', '')}"
        if not market:
            last = trade.get("last_price")
            lines.append(
                f"{head}\n⚠️ داده قیمت در این اسکن دریافت نشد"
                + (f" | آخرین قیمت ثبت‌شده: <code>{float(last):.8g}</code>" if last else "")
            )
            continue
        price = float(market["close"])
        entry = float(trade["entry"])
        if entry <= 0:
            continue
        is_long = trade["direction"] == "LONG"
        direction = trade["direction"]
        move_pct = (price - entry) / entry * 100
        pnl_pct = move_pct if is_long else -move_pct
        arrow = "▲" if move_pct > 0 else ("▼" if move_pct < 0 else "▬")
        if pnl_pct > 0:
            toward = "✅ سمت تارگت" + progress_text(trade, price)
        elif pnl_pct < 0:
            toward = "⚠️ سمت حد ضرر" + progress_text(trade, price)
        else:
            toward = "➖ روی ورود"

        # R multiple (profit / initial risk)
        r_text = ""
        stop = trade.get("stop_loss")
        if stop:
            risk_pct = abs(entry - float(stop)) / entry * 100
            if risk_pct > 0:
                r_text = f" ({pnl_pct / risk_pct:+.2f}R)"

        age = _fmt_age(trade, market)
        hits = sum(1 for n in (1, 2, 3) if trade.get(f"tp{n}_hit"))
        hits_text = f" | TP{hits}✔" if hits else ""
        out = [head + (f" | ⏱ {age}" if age else "") + hits_text]
        out.append(f"💰 قیمت: <code>{price:.8g}</code> | ورود: <code>{entry:.8g}</code>")
        out.append(f"{'📈' if pnl_pct >= 0 else '📉'} سود/زیان: <b>{pnl_pct:+.2f}%</b>{r_text} {arrow} {toward}")

        # How much further to SL / each remaining target (in % of current price)
        parts: list[str] = []
        if stop:
            gap = _dist_pct(price, float(stop), direction, toward_up=not is_long)
            beyond = (price <= float(stop)) if is_long else (price >= float(stop))
            parts.append(
                f"🛑 تا SL: <b>{gap:.2f}%</b> (<code>{float(stop):.8g}</code>)"
                + (" ⚠️ رد شده، تأیید با کندل 4H" if beyond else "")
            )
        for n in (1, 2, 3):
            target = trade.get(f"tp{n}")
            if not target or trade.get(f"tp{n}_hit"):
                continue
            gap = _dist_pct(price, float(target), direction, toward_up=is_long)
            parts.append(f"🎯 TP{n}: <b>{gap:.2f}%</b> (<code>{float(target):.8g}</code>)")
        if parts:
            out.append("تا هر سطح: " + " | ".join(parts))

        bar = _progress_bar(trade, price)
        if bar:
            out.append(bar)

        best = max(float(trade.get("best_pct", 0.0) or 0.0), pnl_pct)
        worst = min(float(trade.get("worst_pct", 0.0) or 0.0), pnl_pct)
        out.append(f"بهترین: <b>{best:+.2f}%</b> | بدترین: <b>{worst:+.2f}%</b>")

        last_price = trade.get("last_price")
        if last_price and float(last_price) > 0:
            delta_pct = (price - float(last_price)) / float(last_price) * 100
            arrow2 = "▲" if delta_pct > 0 else ("▼" if delta_pct < 0 else "▬")
            out.append(f"از اسکن قبل {arrow2} {delta_pct:+.2f}%")
        if trade.get("is_golden"):
            out.extend(golden_extra_lines(trade))
        trade["last_price"] = price
        lines.append("\n".join(out))
    return lines


def _chunk_lines(header: str, lines: list[str]) -> list[str]:
    chunks: list[str] = []
    current = header
    for line in lines:
        if len(current) + len(line) + 2 > 3800:
            chunks.append(current)
            current = header
        current += line + "\n\n"
    chunks.append(current)
    return chunks


def build_golden_status(state: dict[str, Any]) -> str:
    """Dedicated golden follow-up message: open golden first, then golden-only stats."""
    ensure_golden_history(state)
    blocks = build_scan_status(state, golden=True)
    if not blocks and not state.get("golden_history"):
        return ""
    parts = ["🌟 <b>پیگیری ویژه سیگنال طلایی</b>", ""]
    if blocks:
        parts.extend(blocks)
    else:
        parts.append("الان سیگنال طلایی بازی وجود ندارد؛ در اسکن بعدی اگر شرایط باشد صادر می‌شود.")
    parts += ["", golden_stats_text(state)]
    return "\n".join(parts)


def send_scan_status(state: dict[str, Any]) -> None:
    # 1) Golden follow-up always first and separate.
    try:
        golden_message = build_golden_status(state)
    except Exception as exc:  # display only; never break the scan
        print(f"[WARN] golden status build failed: {type(exc).__name__}: {exc}")
        golden_message = ""
    if golden_message:
        try:
            send_telegram(golden_message[:4000])
        except Exception as exc:
            print(f"[WARN] golden status Telegram failed: {type(exc).__name__}: {exc}")
    # 2) All other open signals.
    lines = build_scan_status(state, golden=False)
    if not lines:
        return
    for chunk in _chunk_lines("📊 <b>وضعیت سیگنال‌های باز</b>\n", lines):
        try:
            send_telegram(chunk.rstrip())
        except Exception as exc:
            print(f"[WARN] scan status Telegram failed: {type(exc).__name__}: {exc}")
            break


def open_trades_for(state: dict[str, Any], symbol: str) -> list[tuple[str, dict[str, Any]]]:
    return [
        (key, trade) for key, trade in state.get("active_trades", {}).items()
        if trade.get("symbol") == symbol and trade.get("status", "OPEN") == "OPEN"
    ]


def format_close_suggestion(symbol: str, new_direction: str, opposite: list[tuple[str, dict[str, Any]]], agree_text: str) -> str:
    """Message telling the user to close the open trade because the market flipped."""
    market = LATEST_MARKET.get(symbol) or {}
    price = market.get("close")
    lines: list[str] = []
    for _, trade in opposite:
        entry = float(trade["entry"])
        pnl = ""
        if price and entry > 0:
            move = (float(price) - entry) / entry * 100
            pnl = f"\nنتیجه فعلی: <b>{move if trade['direction'] == 'LONG' else -move:+.2f}%</b>"
        lines.append(
            f"معامله باز: {trade['direction']} #{trade.get('number', '')} | ورود <code>{entry:.8g}</code>{pnl}"
        )
    now_price = f"\nقیمت فعلی: <code>{float(price):.8g}</code>" if price else ""
    return (
        f"🔄 <b>پیشنهاد بستن معامله</b> | <b>{symbol}</b>\n"
        + "\n".join(lines)
        + f"\nاستراتژی‌ها برگشتند به {new_direction} ({agree_text})."
        + now_price
        + "\nسیگنال جدید صادر نشد؛ فقط معامله قبلی را ببندید."
    )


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
    LATEST_VOTES.clear()
    state = load_state()
    ensure_golden_history(state)
    sent_ids = set(state.get("sent_ids", []))
    last_states = dict(state.get("last_states", {}))
    new_last_states = dict(last_states)
    new_signals: list[dict[str, Any]] = []
    state.setdefault("active_trades", {})
    state.setdefault("trade_history", [])
    state.setdefault("daily_counter", {})
    baseline_pending = bool(state.get("baseline_pending", False))
    format_upgrade_pending = int(state.get("signal_format_version", 0) or 0) < 2 and not baseline_pending
    if baseline_pending:
        print(
            "[INFO] Per-key baseline recovery: first-seen strategy states "
            "will be recorded silently; existing keys remain live."
        )
    elif format_upgrade_pending:
        print("[INFO] Signal format v2 migration: active regimes will be re-issued once with Entry/SL/TP.")
    successful_symbols = 0
    failed_symbols = 0
    skipped_symbols = 0
    sent_count = 0
    send_failed_count = 0

    symbols = resolve_symbols()
    print(f"[INFO] Four Strategy Crypto Signals started; symbols={len(symbols)} (fixed={len(SYMBOLS)})")
    print(f"[INFO] Market data provider: MEXC Futures; base_url={BASE_URL}")
    print(f"[INFO] Telegram configured: {'yes' if TOKEN and CHAT_ID else 'no'}")
    print(f"[INFO] State file: {STATE_PATH}")

    for symbol in symbols:
        try:
            symbol_signals, observed = evaluate_symbol(
                symbol, last_states, force_refresh=format_upgrade_pending,
                pullback_last=state.get("pullback_last", {}),
            )
            successful_symbols += 1
            for key, current in observed.items():
                previous = last_states.get(key)
                try:
                    previous_value = int(previous) if previous is not None else None
                except (TypeError, ValueError):
                    previous_value = None

                # Baseline each strategy key independently. A missing key is
                # initialized silently; it must not block already-known keys.
                if key not in last_states or current == 0 or current == previous_value:
                    new_last_states[key] = current

            for signal in symbol_signals:
                state_key = signal.get("_state_key")
                if baseline_pending and state_key and state_key not in last_states:
                    # During an explicit state reset, suppress only first-seen
                    # active regimes. In normal runs, first-seen signals remain
                    # eligible as they were before the reset-recovery change.
                    # Fresh BREAKOUT/PULLBACK events have no state key and remain eligible.
                    print(
                        f"[BASELINE] {symbol} {state_key}: "
                        "first-seen regime recorded; no historical alert."
                    )
                    continue
                if signal["id"] in sent_ids:
                    consume_signal(signal, sent_ids, new_last_states, state)
                else:
                    new_signals.append(signal)
        except InsufficientHistory as exc:
            skipped_symbols += 1
            print(f"[SKIP] {symbol}: {exc}")
        except Exception as exc:
            failed_symbols += 1
            print(f"[ERROR] {symbol}: {type(exc).__name__}: {exc}")

    # Existing trades remain monitored while individual strategy keys are baselined.
    # First-seen keys alone are suppressed; known keys keep normal signal flow.
    refresh_open_trade_markets(state)
    monitor_trades(state)
    expire_old_trades(state)
    check_golden_exits(state)  # golden-only reversal exit; frees the golden slot before selection below

    print(f"[DIAG] Symbol scan summary: successful={successful_symbols} failed={failed_symbols} skipped={skipped_symbols} total={len(symbols)}")
    print("[DIAG] Strategy evaluation summary:")
    for key, counts in DIAG_COUNTS.items():
        print(
            f"[DIAG] {key}: evaluated={counts['evaluated']} new_signal={counts['new_signal']} "
            f"unchanged={counts['unchanged']} neutral={counts['neutral']} insufficient={counts['insufficient']}"
        )

    signals_by_symbol: dict[str, list[dict[str, Any]]] = {}
    for signal in new_signals:
        signals_by_symbol.setdefault(signal["symbol"], []).append(signal)

    # Pick exactly one demo-only golden candidate across this complete scan.
    # This annotation never removes, suppresses, or changes ordinary signals.
    golden_candidates: list[dict[str, Any]] = []
    for candidate_symbol, candidate_signals in signals_by_symbol.items():
        candidate_open = open_trades_for(state, candidate_symbol)
        candidate_packets, _ = build_trade_packets(candidate_symbol, candidate_signals, "GOLDEN", 0)
        candidate_packets = [
            packet for packet in candidate_packets
            if not any(
                trade["direction"] == packet["direction"] and not trade.get("tp1_hit")
                for _, trade in candidate_open
            )
        ]
        if not candidate_packets:
            continue
        # Match the existing sender's opposite-position rule exactly.
        if any(trade["direction"] != candidate_packets[0]["direction"] for _, trade in candidate_open):
            continue
        eligible_ids = {trigger_id for packet in candidate_packets for trigger_id in packet["trigger_ids"]}
        golden_candidates.extend(signal for signal in candidate_signals if signal["id"] in eligible_ids)
    golden_signal_id = None
    busy_golden = golden_open_trades(state)
    if busy_golden:
        # One golden at a time: the previous golden must close (SL/TP3/expiry/exit) first.
        golden_candidates = []
        print(
            "[GOLDEN] slot busy: "
            + ", ".join(f"{t['symbol']} {t['direction']} #{t.get('number', '')}" for _, t in busy_golden)
            + "; new signals go out as ordinary signals"
        )
    if golden_candidates:
        golden_pick = max(
            golden_candidates,
            key=lambda item: (int(item.get("golden_score", 0)), str(item.get("symbol", "")), str(item.get("id", ""))),
        )
        golden_signal_id = golden_pick["id"]
        print(f"[GOLDEN] selected={golden_pick['symbol']} {golden_pick['direction']} score={golden_pick.get('golden_score', 0)} id={golden_signal_id}")
    else:
        if not busy_golden:
            print("[GOLDEN] no eligible new signal in this scan; ordinary signal flow unchanged")

    day = _signal_day_key()
    day_counter = int(state["daily_counter"].get(day, 0) or 0)
    for symbol, symbol_signals in signals_by_symbol.items():
        packets, proposed_counter = build_trade_packets(symbol, symbol_signals, day, day_counter)
        if not packets:
            continue

        # Already holding the same direction -> do not open a duplicate.
        open_now = open_trades_for(state, symbol)
        # A same-direction trade blocks a new one only while it is still at full risk (TP1 not hit yet).
        packets = [
            p for p in packets
            if not any(t["direction"] == p["direction"] and not t.get("tp1_hit") for _, t in open_now)
        ]
        for packet in packets:
            packet["is_golden"] = golden_signal_id is not None and golden_signal_id in packet.get("trigger_ids", [])

        if not packets:
            for signal in symbol_signals:
                consume_signal(signal, sent_ids, new_last_states, state)
            continue

        # Opposite open trade -> send a close suggestion instead of a new signal.
        opposite = [(k, t) for k, t in open_now if t["direction"] != packets[0]["direction"]]
        if opposite:
            direction = packets[0]["direction"]
            agree = round((packets[0]["long_pct"] if direction == "LONG" else packets[0]["short_pct"]) / 25)
            try:
                delivered = send_telegram(
                    format_close_suggestion(symbol, direction, opposite, f"{agree} از ۴ رأی")
                )
            except Exception as exc:
                send_failed_count += len(symbol_signals)
                print(f"[ERROR] Telegram close suggestion failed for {symbol}: {type(exc).__name__}: {exc}")
                continue
            if delivered:
                for trade_key, _ in opposite:
                    trade = state["active_trades"].get(trade_key)
                    if trade:
                        _archive_trade(
                            state, trade_key, trade, "REVERSED", packets[0]["entry_candle_time"],
                            price=(LATEST_MARKET.get(symbol) or {}).get("close"),
                        )
                for signal in symbol_signals:
                    consume_signal(signal, sent_ids, new_last_states, state)
                print(f"[SENT] {symbol}: close suggestion for {len(opposite)} open trade(s); no new signal")
            else:
                send_failed_count += len(symbol_signals)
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
                consume_signal(signal, sent_ids, new_last_states, state)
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

    if baseline_pending:
        # A partial scan is enough: successful strategy keys have their own baseline.
        # Skipped/failed symbols will be initialized silently when they first return.
        if successful_symbols > 0:
            state["baseline_pending"] = False
            state["signal_format_version"] = 2
            print(
                f"[INFO] Per-key baseline advanced: {successful_symbols} symbol(s) scanned; "
                f"{skipped_symbols} skipped and {failed_symbols} failed will baseline independently."
            )
        else:
            state["baseline_pending"] = True
            print("[WARN] No symbol could be baselined; legacy baseline flag remains for the next scan.")

    if SEND_SCAN_STATUS:
        send_scan_status(state)

    state["sent_ids"] = list(sent_ids)[-2500:]
    state["last_states"] = new_last_states
    if format_upgrade_pending and failed_symbols == 0 and skipped_symbols == 0 and send_failed_count == 0:
        state["signal_format_version"] = 2
    save_state(state)

    print(
        f"Finished. New strategy triggers: {len(new_signals)} / scanned symbols: {len(symbols)} "
        f"| telegram_sent={sent_count} telegram_failed={send_failed_count}"
    )
    if successful_symbols == 0 and symbols:
        raise SystemExit("All symbols failed during market-data retrieval/analysis; see [ERROR] lines above.")
    if send_failed_count:
        raise SystemExit("At least one signal could not be delivered to Telegram; failed states were left pending for retry.")
    if not new_signals:
        print("[INFO] No new regime was detected. Existing directions are not repeated every scan.")


if __name__ == "__main__":
    main()
