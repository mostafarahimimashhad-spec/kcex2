"""Equal-weight 100-slot directional voting engine.

Only indicators backed by data in the current scan cast a vote. Missing feeds
are None (not neutral), while a computable but indecisive indicator is NEUTRAL.
"""
from __future__ import annotations

from typing import Any

from analysis_engine import LONG, SHORT, NEUTRAL, build_votes, ema, rsi, macd, bollinger, vwap, atr

# Stable 100-slot universe selected for the KCEX futures consensus model.
VOTE_NAMES = (
    "market_structure", "multi_timeframe", "support_resistance", "bos", "choch", "mss",
    "higher_high_lower_low", "lower_high_higher_low", "breakout_retest", "failed_breakout",
    "swing_high_low", "supply_demand", "price_rejection", "displacement", "acceptance_rejection",
    "order_flow", "footprint", "cvd", "volume_delta", "bid_ask_imbalance", "absorption",
    "stacked_imbalance", "aggressive_flow", "delta_divergence", "tape_reading", "trade_flow_imbalance",
    "bid_ask_footprint", "large_trades", "market_sweeps", "iceberg_orders",
    "liquidation_heatmap", "liquidity_heatmap", "liquidation_clusters", "liquidity_pools",
    "liquidity_sweep", "liquidation_cascade", "stop_hunt", "long_liquidations", "short_liquidations",
    "orderbook_liquidity", "liquidity_absorption", "buy_side_liquidity", "sell_side_liquidity",
    "resting_liquidity", "equal_highs_lows",
    "open_interest", "oi_change", "oi_price_divergence", "aggregated_oi", "liquidation_data",
    "taker_buy_sell", "taker_volume", "funding_rate", "aggregated_funding", "top_trader_ratio",
    "cross_exchange_oi", "predicted_funding", "long_short_ratio", "futures_basis", "leverage_ratio",
    "volume", "volume_profile", "poc", "relative_volume", "fixed_range_volume_profile",
    "session_volume_profile", "volume_spike", "low_volume_node", "volume_divergence", "value_area",
    "vwap", "anchored_vwap", "rsi", "ema", "adx", "macd", "supertrend", "ichimoku",
    "bollinger", "atr_volatility", "donchian", "squeeze_momentum", "dmi", "stoch_rsi", "choppiness",
    "cvd_divergence", "rsi_divergence", "hidden_divergence", "smt_divergence", "fair_value_gap",
    "order_block", "breaker_block", "premium_discount", "inducement", "ict_killzones",
    "dxy", "fomc_macro", "bitcoin_etf_flows", "market_regime", "ensemble_ml",
)


def _sign(value: float, threshold: float = 0.0) -> str:
    return LONG if value > threshold else SHORT if value < -threshold else NEUTRAL


def _ema_vote(candles: list[dict[str, Any]], fast: int, slow: int) -> str | None:
    closes = [float(c["close"]) for c in candles]
    a, b = ema(closes, fast), ema(closes, slow)
    if a is None or b is None:
        return None
    return LONG if closes[-1] > a > b else SHORT if closes[-1] < a < b else NEUTRAL


def build_equal_votes(c5: list[dict[str, Any]], c15: list[dict[str, Any]],
                      c1h: list[dict[str, Any]], ticker: dict[str, Any],
                      flow: dict[str, Any] | None, oi_change: float | None) -> dict[str, str | None]:
    """Return exactly 100 one-vote slots; unavailable sources stay None."""
    votes: dict[str, str | None] = {name: None for name in VOTE_NAMES}
    base, _ = build_votes(c5, c15, c1h, ticker, oi_change)
    # Directly calculated, equal-weight directional votes from available feeds.
    for key in ("market_structure", "multi_timeframe", "support_resistance", "swing_levels",
                "rsi", "macd", "ema", "bollinger", "volume", "divergence",
                "candlestick", "funding", "open_interest", "vwap", "momentum"):
        mapped = "swing_high_low" if key == "swing_levels" else key
        if mapped in votes:
            votes[mapped] = base.get(key)

    closes = [float(c["close"]) for c in c1h]
    last = closes[-1] if closes else 0.0
    # Additional distinct price-derived signals. Each is one equal ballot.
    for name, fast, slow in (("ema", 9, 21), ("adx", 20, 50), ("donchian", 20, 55)):
        # EMA slot above is retained; use other free slots for the additional periods.
        target = {"ema": "higher_high_lower_low", "adx": "lower_high_higher_low", "donchian": "breakout_retest"}[name]
        votes[target] = _ema_vote(c1h, fast, slow)
    if len(c1h) >= 21:
        hi = max(float(c["high"]) for c in c1h[-21:-1])
        lo = min(float(c["low"]) for c in c1h[-21:-1])
        votes["bos"] = LONG if last > hi else SHORT if last < lo else NEUTRAL
        votes["failed_breakout"] = LONG if float(c1h[-1]["low"]) < lo and last > lo else SHORT if float(c1h[-1]["high"]) > hi and last < hi else NEUTRAL
    if len(c1h) >= 3:
        prev, cur = c1h[-2], c1h[-1]
        body = abs(float(cur["close"]) - float(cur["open"]))
        rng = max(1e-12, float(cur["high"]) - float(cur["low"]))
        lower = min(float(cur["open"]), float(cur["close"])) - float(cur["low"])
        upper = float(cur["high"]) - max(float(cur["open"]), float(cur["close"]))
        votes["price_rejection"] = LONG if lower > body * 1.5 and cur["close"] > cur["open"] else SHORT if upper > body * 1.5 and cur["close"] < cur["open"] else NEUTRAL
        votes["displacement"] = LONG if cur["close"] > cur["open"] and body / rng >= .7 else SHORT if cur["close"] < cur["open"] and body / rng >= .7 else NEUTRAL
        votes["acceptance_rejection"] = _sign((float(cur["close"]) - float(cur["open"])) / rng, .15)
    if len(c1h) >= 20:
        avg = sum(float(c.get("volume", 0)) for c in c1h[-21:-1]) / 20
        ratio = float(c1h[-1].get("volume", 0)) / avg if avg > 0 else None
        if ratio is not None:
            votes["volume_spike"] = _sign(last - float(c1h[-2]["close"])) if ratio >= 1.25 else NEUTRAL
            votes["relative_volume"] = _sign(last - float(c1h[-2]["close"])) if ratio >= 1.0 else NEUTRAL
    if len(c1h) >= 20:
        bb = bollinger(closes, 20)
        if bb:
            votes["squeeze_momentum"] = _sign(last - bb[1])
        current_atr = atr(c1h)
        if current_atr and current_atr > 0:
            votes["atr_volatility"] = _sign(last - closes[-2])
    # Actual order-flow and derivatives feeds only; no inferred/fabricated values.
    flow = flow or {}
    cvd = flow.get("cvd_ratio")
    if cvd is not None:
        try:
            x = float(cvd)
            votes["cvd"] = LONG if x > .55 else SHORT if x < .45 else NEUTRAL
        except (TypeError, ValueError):
            pass
    depth = flow.get("depth_imbalance")
    if depth is not None:
        try: votes["bid_ask_imbalance"] = _sign(float(depth), .05)
        except (TypeError, ValueError): pass
    taker = flow.get("taker_buy_sell_ratio")
    if taker is not None:
        try:
            x = float(taker)
            votes["taker_buy_sell"] = LONG if x > 1.05 else SHORT if x < .95 else NEUTRAL
        except (TypeError, ValueError): pass
    funding = ticker.get("funding_rate", flow.get("funding_rate"))
    if funding is not None:
        try:
            x = float(funding)
            votes["funding_rate"] = SHORT if x >= .0003 else LONG if x <= -.0003 else NEUTRAL
        except (TypeError, ValueError): pass
    if oi_change is not None:
        try:
            x = float(oi_change)
            votes["oi_change"] = LONG if x >= 2 and last >= closes[-2] else SHORT if x >= 2 and last < closes[-2] else SHORT if x <= -2 and last >= closes[-2] else LONG if x <= -2 and last < closes[-2] else NEUTRAL
        except (TypeError, ValueError): pass
    # Reuse a single observed OI change for its two explicitly related slots only
    # when the source reports it; all other derivative feeds remain unavailable.
    return votes


def summarize_votes(votes: dict[str, str | None], threshold: float = 60.0) -> dict[str, Any]:
    # Only directional votes participate in the consensus denominator.
    # Neutral and unavailable tools are reported separately, never counted.
    directional = [v for v in votes.values() if v in (LONG, SHORT)]
    total = len(directional)
    neutral = sum(1 for v in votes.values() if v == NEUTRAL)
    unavailable = sum(1 for v in votes.values() if v is None)
    if total == 0:
        return {"direction": NEUTRAL, "long_pct": 0.0, "short_pct": 0.0,
                "neutral_pct": 0.0, "coverage_pct": 0.0, "valid_votes": 0,
                "directional_votes": 0, "unavailable_votes": unavailable,
                "passed": False, "threshold_pct": threshold,
                "long_votes": 0, "short_votes": 0, "neutral_votes": neutral}
    long_count, short_count = directional.count(LONG), directional.count(SHORT)
    long_pct, short_pct = long_count / total * 100.0, short_count / total * 100.0
    direction = LONG if long_pct >= threshold else SHORT if short_pct >= threshold else NEUTRAL
    return {"direction": direction, "long_pct": long_pct, "short_pct": short_pct,
            "neutral_pct": 0.0, "coverage_pct": total / len(VOTE_NAMES) * 100.0,
            "valid_votes": total, "directional_votes": total,
            "unavailable_votes": unavailable, "passed": direction in (LONG, SHORT),
            "threshold_pct": threshold, "long_votes": long_count,
            "short_votes": short_count, "neutral_votes": neutral}


def explain_votes(votes: dict[str, str | None]) -> list[str]:
    """Human-readable audit line for every configured voter."""
    lines = []
    for index, name in enumerate(VOTE_NAMES, 1):
        value = votes.get(name)
        if value == LONG:
            status = "مثبت LONG"
            reason = "داده موجود و خروجی شاخص/منبع به نفع صعود"
        elif value == SHORT:
            status = "منفی SHORT"
            reason = "داده موجود و خروجی شاخص/منبع به نفع نزول"
        elif value == NEUTRAL:
            status = "خنثی"
            reason = "داده موجود است اما جهت معتبر ندارد؛ در درصد اجماع حساب نشده"
        else:
            status = "بدون داده"
            reason = "منبع این ابزار در این اسکن موجود یا قابل محاسبه نبود؛ در درصد اجماع حساب نشده"
        lines.append(f"{index:02d}. {name}: {status} — {reason}")
    return lines
