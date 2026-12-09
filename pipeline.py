"""Council pipeline: trend voters pick the direction, supporting components inform.

Flow per coin (Bitcoin is never evaluated):
  1. 24h turnover >= MIN_24H_TURNOVER_USDT (default 10M USDT)
  2. Eight weighted core indicators across timeframes -> LONG/SHORT needs the configured weighted share
  3. soft early-signal gates: fast charts lean the same way, higher timeframes are not strongly opposed,
     slow charts not mostly against, price not stretched
  4. risk levels (ATR/structure stop, 3 targets) + optional pullback limit entry
  5. ~55 supporting components -> "X% agree" shown on the Telegram card
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import config
import indicators as ind
from analysis_engine import LONG, NEUTRAL, SHORT, atr, make_risk_levels
from council import (
    build_support_votes, build_trend_votes, group_share,
    summarize_support, summarize_trend,
)
from entry_planner import make_pullback_limit_entry, trade_cost_ratio

Result = tuple[dict[str, Any] | None, str | None, str]


def _early_gate_reason(fast_now: float, htf_against: float) -> str | None:
    """Return a rejection reason when fast/HTF alignment misses quality settings."""
    if fast_now < config.EARLY_FAST_MIN_PCT:
        return "early_rejected"
    if htf_against > config.EARLY_HTF_MAX_OPPOSE_PCT:
        return "htf_opposed_rejected"
    return None


def _quality_gate_reason(quality_score: float) -> str | None:
    """Enforce the configured minimum candidate quality score."""
    return "quality_score_rejected" if quality_score < config.MIN_QUALITY_SCORE else None


def _nearest_levels(candles: list[dict[str, float]], price: float) -> tuple[float, float]:
    sample = candles[-80:]
    supports = [float(c["low"]) for c in sample if 0 < float(c["low"]) < price]
    resistances = [float(c["high"]) for c in sample if float(c["high"]) > price]
    return (max(supports) if supports else 0.0,
            min(resistances) if resistances else float("inf"))


def _quality(trend_pct: float, support: dict[str, Any], turnover: float) -> float:
    liq = 0.0
    if turnover > 0 and config.MIN_24H_TURNOVER_USDT > 0:
        liq = max(0.0, min(100.0, 50.0 + 20.0 * math.log10(max(1.0, turnover / config.MIN_24H_TURNOVER_USDT))))
    if support["active"] >= config.MIN_SUPPORT_ACTIVE:
        return 0.55 * trend_pct + 0.35 * support["agree_pct"] + 0.10 * liq
    return 0.85 * trend_pct + 0.15 * liq


def evaluate_symbol(
    symbol: str,
    ticker: dict[str, Any],
    candles_5m: list[dict[str, float]],
    candles_15m: list[dict[str, float]],
    candles_1h: list[dict[str, float]],
    flow_data: dict[str, Any],
    oi_change: float | None,
    precheck: Callable[[str], str | None] | None = None,
    market_context: dict[str, Any] | None = None,
    symbol_intel: dict[str, Any] | None = None,
    now: float | None = None,
    **_ignored: Any,
) -> Result:
    """Return a qualified candidate or a single rejection reason."""
    if config.is_excluded_symbol(symbol):
        return None, "excluded_symbol", ""
    try:
        turnover = float(ticker.get("turnover_usdt"))
    except (TypeError, ValueError):
        return None, "turnover_missing", ""
    if turnover < config.MIN_24H_TURNOVER_USDT:
        return None, "below_turnover", ""

    votes = build_trend_votes(candles_5m, candles_15m, candles_1h, ticker, flow_data, oi_change)

    # A compact, weighted indicator model: fewer duplicate votes, more weight
    # to higher timeframes and the indicators with stronger practical value.
    indicator_weights = {
        "ema_20_50": 2.0, "macd_line": 1.8, "supertrend": 1.8,
        "adx_dmi": 1.5, "swing_structure": 1.6, "vwap_position": 1.2,
        "rsi_trend": 1.0, "obv_trend": 0.9,
    }
    timeframe_weights = {"5m": 0.45, "15m": 0.85, "1h": 1.5, "4h": 1.8}
    weighted = {LONG: 0.0, SHORT: 0.0}
    available_weight = 0.0
    evidence = []
    labels = {
        "ema_20_50": "EMA 20/50", "macd_line": "MACD",
        "supertrend": "Supertrend", "adx_dmi": "ADX/DMI",
        "swing_structure": "ساختار بازار", "vwap_position": "VWAP",
        "rsi_trend": "RSI", "obv_trend": "حجم OBV",
    }
    for key, vote in votes.items():
        if ":" not in key:
            continue
        tf, name = key.split(":", 1)
        if name not in indicator_weights or tf not in timeframe_weights or vote not in (LONG, SHORT, NEUTRAL):
            continue
        weight = indicator_weights[name] * timeframe_weights[tf]
        available_weight += weight
        if vote in (LONG, SHORT):
            weighted[vote] += weight
    if available_weight <= 0:
        return None, "data_rejected", "no weighted indicator data"
    long_pct = weighted[LONG] / available_weight * 100.0
    short_pct = weighted[SHORT] / available_weight * 100.0
    threshold_pct = config.MIN_WEIGHTED_DIRECTION_PCT
    direction = LONG if long_pct >= threshold_pct and long_pct > short_pct else (
        SHORT if short_pct >= threshold_pct and short_pct > long_pct else NEUTRAL
    )
    detail = f"weighted_long={long_pct:.0f}% weighted_short={short_pct:.0f}%"
    if direction == NEUTRAL:
        return None, "consensus_rejected", detail
    trend_pct = long_pct if direction == LONG else short_pct

    # Human-readable reasons: only the strongest, direction-aligned indicators.
    for name in indicator_weights:
        aligned = []
        for tf in ("4h", "1h", "15m", "5m"):
            if votes.get(f"{tf}:{name}") == direction:
                aligned.append(tf)
        if aligned:
            evidence.append(f"{labels[name]} ({'/'.join(aligned)})")

    if precheck is not None:
        reason = precheck(direction)
        if reason:
            return None, reason, ""

    # ---- early-signal gates ------------------------------------------------
    fast_now = group_share(votes, direction, ("5m", "15m"))
    # Use the configured quality thresholds. Older hard-coded 40/70 values
    # silently overrode the stricter 55/50 settings in config.py.
    opposite = SHORT if direction == LONG else LONG
    htf_against = group_share(votes, opposite, ("1h", "4h"))
    early_rejection = _early_gate_reason(fast_now, htf_against)
    if early_rejection == "early_rejected":
        return None, early_rejection, (
            f"fast_charts={fast_now:.0f}%<required={config.EARLY_FAST_MIN_PCT:.0f}%"
        )
    if early_rejection == "htf_opposed_rejected":
        return None, early_rejection, (
            f"slow_charts_against={htf_against:.0f}%>max={config.EARLY_HTF_MAX_OPPOSE_PCT:.0f}%"
        )
    # The fast charts must not be fading: compare with ~30 minutes ago.
    older = build_trend_votes(candles_5m[:-6] if len(candles_5m) > 46 else candles_5m,
                              candles_15m[:-2], [], fast_only=True)
    fast_prev = group_share(older, direction, ("5m", "15m")) if older else fast_now
    if fast_now + 1e-9 < fast_prev - 25.0:
        return None, "early_rejected", f"fast_charts_fading {fast_prev:.0f}%->{fast_now:.0f}%"

    live_price = ticker.get("last_price")
    try:
        live_price = float(live_price)
    except (TypeError, ValueError):
        live_price = float(candles_15m[-1]["close"]) if candles_15m else 0.0
    if live_price <= 0 or not math.isfinite(live_price):
        return None, "invalid_price", ""

    atr_15m = atr(candles_15m)
    if atr_15m is None or not math.isfinite(atr_15m) or atr_15m <= 0:
        return None, "volatility_rejected", "15m ATR unavailable"
    atr_pct = atr_15m / live_price * 100.0
    if atr_pct > config.MAX_ATR_PCT:
        return None, "volatility_rejected", f"atr={atr_pct:.1f}%"

    closes15 = ind.closes(candles_15m)
    ema20 = ind.ema_list(closes15, 20)[-1]
    if ema20 is not None:
        ext = (live_price - ema20) / atr_15m * (1 if direction == LONG else -1)
        if ext > config.COUNCIL_MAX_EXT_ATR:
            return None, "late_entry_rejected", f"extension={ext:.2f} ATR"
    r15 = ind.rsi_list(closes15)[-1]
    if r15 is not None and ((direction == LONG and r15 > config.COUNCIL_MAX_RSI_15M)
                            or (direction == SHORT and r15 < 100 - config.COUNCIL_MAX_RSI_15M)):
        return None, "late_entry_rejected", f"rsi15={r15:.0f}"
    last_range = float(candles_15m[-1]["high"]) - float(candles_15m[-1]["low"])
    if last_range > 2.5 * atr_15m:
        return None, "spike_rejected", "15m candle range exceeds 2.5 ATR"

    # ---- risk / entry options ----------------------------------------------
    support, resistance = _nearest_levels(candles_15m[:-1], live_price)
    options: list[dict[str, Any]] = []
    market_risk = make_risk_levels(direction, live_price, atr_15m, support, resistance)
    if market_risk:
        _, cost_ratio = trade_cost_ratio(ticker, market_risk)
        if cost_ratio <= config.MAX_COST_RISK_RATIO:
            options.append({"entry_type": "MARKET", "risk": market_risk,
                            "quality_adjustment": 0.0, "distance_atr": 0.0})
    limit_plan = make_pullback_limit_entry(direction, candles_15m, atr_15m, support, resistance, live_price)
    if limit_plan:
        limit_risk = dict(limit_plan["risk"])
        _, lcr = trade_cost_ratio(ticker, limit_risk)
        if lcr <= config.MAX_COST_RISK_RATIO:
            gap = float(limit_plan.get("distance_atr", 0.0))
            options.append({"entry_type": "LIMIT", "risk": limit_risk,
                            "quality_adjustment": max(0.0, 2.5 - abs(gap - 0.55) * 2.0),
                            "distance_atr": gap})
    if not options:
        return None, "risk_or_room_rejected", "no valid entry with room for TP3"

    if symbol_intel and direction == LONG and symbol_intel.get("critical_bearish") and float(
            symbol_intel.get("official_share", 0.0) or 0.0) > 0:
        return None, "critical_news_risk", "official security/solvency headline"

    # ---- supporting components (information only) -----------------------------
    ctx = {
        "c5": candles_5m, "c15": candles_15m, "c1h": candles_1h, "ticker": ticker,
        "flow": flow_data or {}, "oi_change": oi_change, "intel": symbol_intel or {},
        "market": market_context or {}, "price": live_price, "atr15": atr_15m,
        "support": support, "resistance": resistance,
        "min_turnover": config.MIN_24H_TURNOVER_USDT, "now": now or time.time(),
    }
    support_votes = build_support_votes(ctx, direction)
    support_sum = summarize_support(support_votes)

    quality = _quality(trend_pct, support_sum, turnover)
    # MIN_QUALITY_SCORE existed in config but was not enforced by the active
    # pipeline. Make the configured minimum a real entry gate.
    quality_rejection = _quality_gate_reason(quality)
    if quality_rejection:
        return None, quality_rejection, (
            f"quality={quality:.1f}<required={config.MIN_QUALITY_SCORE:.1f}"
        )
    for option in options:
        option["quality_score"] = max(0.0, min(100.0, quality + float(option["quality_adjustment"])))
        _, cr = trade_cost_ratio(ticker, option["risk"])
        option["risk"]["cost_ratio"] = cr
    default_option = next((x for x in options if x["entry_type"] == "MARKET"), options[0])

    consensus = {
        "direction": direction, "long_pct": long_pct, "short_pct": short_pct,
        "neutral_pct": max(0.0, 100.0 - long_pct - short_pct),
        "valid_votes": sum(1 for v in votes.values() if v is not None), "total_slots": len(votes),
        "passed": True, "threshold_pct": threshold_pct, "weighted_score": trend_pct,
    }

    metrics = {
        "atr": atr_15m, "atr_pct": atr_pct, "entry_reference": live_price,
        "recent_support": support, "recent_resistance": resistance,
        "fast_share": fast_now, "htf_against": htf_against,
    }
    return {
        "symbol": symbol, "direction": direction, "ticker": ticker,
        "consensus": consensus, "support": support_sum, "metrics": metrics,
        "risk": default_option["risk"], "entry_type": default_option["entry_type"],
        "entry_options": options, "oi_change": oi_change,
        "quality_score": quality,
        "master_vote": {"direction": direction, "passed": True, "consensus_pct": trend_pct},
        "triggers": ["weighted_indicators"], "signal_reasons": evidence, "weighted_score": round(trend_pct, 1), "symbol_intel": symbol_intel or {},
        "market_context": market_context or {},
    }, None, ""
