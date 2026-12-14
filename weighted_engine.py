"""Weighted 1h/4h signal engine.

Final score (0-100) for a direction:
    20%  indicator consensus (EMA, MACD, RSI, Supertrend, ADX/DMI, OBV, VWAP on 1h + 4h)
    40%  highs/lows and support/resistance (proximity, level strength, room to the next level)
    10%  Bitcoin trend filter (1h + 4h)
    30%  signal in the direction of the coin's own 1h + 4h trend

Stop loss sits beyond the supporting level. TP1 sits just before the first meaningful
opposing level and must leave at least MIN_TP1_R_ROOM of room, otherwise there is no signal.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import config
import indicators as ind
from analysis_engine import LONG, SHORT
from entry_planner import trade_cost_ratio

Result = tuple["dict[str, Any] | None", "str | None", str]

VOTE_WEIGHTS = {"ema": 2.0, "macd": 1.5, "supertrend": 1.8, "adx": 1.5,
                "rsi": 1.0, "obv": 0.8, "vwap": 1.0}
TF_WEIGHTS_INDICATORS = {"4h": 0.6, "1h": 0.4}
TF_WEIGHTS_TREND = {"4h": 0.55, "1h": 0.45}
VOTE_LABELS = {"ema": "EMA", "macd": "MACD", "supertrend": "Supertrend", "adx": "ADX/DMI",
               "rsi": "RSI", "obv": "OBV", "vwap": "VWAP"}


def _sign(direction: str) -> int:
    return 1 if direction == LONG else -1


def _last(values: list) -> float | None:
    for value in reversed(values):
        if value is not None:
            return float(value)
    return None


def atr_last(candles: list[dict[str, float]], period: int = 14) -> float | None:
    if len(candles) < period + 2:
        return None
    value = _last(ind.atr_list(candles, period))
    return value if value is not None and math.isfinite(value) and value > 0 else None


# --------------------------------------------------------------------------- indicators (20%)
def indicator_votes(candles: list[dict[str, float]], vwap_period: int) -> dict[str, int]:
    """+1 long, -1 short, 0 neutral. Missing data is simply absent."""
    votes: dict[str, int] = {}
    if len(candles) < 60:
        return votes
    closes = ind.closes(candles)
    price = closes[-1]
    e20, e50 = _last(ind.ema_list(closes, 20)), _last(ind.ema_list(closes, 50))
    if e20 is not None and e50 is not None:
        votes["ema"] = 1 if (e20 > e50 and price > e50) else -1 if (e20 < e50 and price < e50) else 0
    _line, _sig, hist = ind.macd_parts(closes)
    h = _last(hist)
    if h is not None:
        votes["macd"] = 1 if h > 0 else -1 if h < 0 else 0
    r = _last(ind.rsi_list(closes))
    if r is not None:
        votes["rsi"] = 1 if 52.0 <= r <= 75.0 else -1 if 25.0 <= r <= 48.0 else 0
    st = ind.supertrend_dir(candles)
    if st in (1, -1):
        votes["supertrend"] = int(st)
    dmi = ind.dmi_adx(candles)
    if dmi is not None:
        pdi, mdi, adx = dmi
        votes["adx"] = 0 if adx < 18.0 else (1 if pdi > mdi else -1)
    obv = ind.obv_list(candles)
    obv_ma = _last(ind.sma_list(obv, 20))
    if obv_ma is not None and obv[-1] != obv_ma:
        votes["obv"] = 1 if obv[-1] > obv_ma else -1
    vwap = ind.vwap_calc(candles, vwap_period)
    if vwap is not None and vwap > 0:
        votes["vwap"] = 1 if price > vwap else -1
    return votes


def _direction_share(votes: dict[str, int], sign: int) -> float | None:
    """Weighted share of ALL present votes that point the signal's way (neutral stays in the base)."""
    total = sum(VOTE_WEIGHTS[k] for k in votes)
    if total <= 0:
        return None
    agree = sum(VOTE_WEIGHTS[k] for k, v in votes.items() if v == sign)
    return agree / total * 100.0


def indicator_score(votes_4h: dict[str, int], votes_1h: dict[str, int], sign: int) -> float:
    parts = [(TF_WEIGHTS_INDICATORS["4h"], _direction_share(votes_4h, sign)),
             (TF_WEIGHTS_INDICATORS["1h"], _direction_share(votes_1h, sign))]
    parts = [(w, s) for w, s in parts if s is not None]
    if not parts:
        return 0.0
    return sum(w * s for w, s in parts) / sum(w for w, _ in parts)


# --------------------------------------------------------------------------- trend (30% / BTC 10%)
def trend_state(candles: list[dict[str, float]]) -> float | None:
    """Trend of one timeframe in [-1, +1] (EMA stack, price vs EMA50, EMA50 slope, HH/HL structure)."""
    if len(candles) < 60:
        return None
    closes = ind.closes(candles)
    ema20, ema50 = ind.ema_list(closes, 20), ind.ema_list(closes, 50)
    e20, e50, e50_prev = ema20[-1], ema50[-1], ema50[-6] if len(ema50) > 6 else None
    if e20 is None or e50 is None or e50_prev is None:
        return None
    stack = 1.0 if e20 > e50 else -1.0
    position = 1.0 if closes[-1] > e50 else -1.0
    slope = 1.0 if e50 > e50_prev else -1.0 if e50 < e50_prev else 0.0

    highs, lows = ind.highs(candles), ind.lows(candles)
    ph, pl = ind.pivots(highs, 3, 3, True), ind.pivots(lows, 3, 3, False)
    structure = 0.0
    if len(ph) >= 2 and len(pl) >= 2:
        hh = 1.0 if highs[ph[-1]] > highs[ph[-2]] else -1.0
        hl = 1.0 if lows[pl[-1]] > lows[pl[-2]] else -1.0
        structure = (hh + hl) / 2.0
    score = 0.35 * stack + 0.20 * position + 0.15 * slope + 0.30 * structure
    dmi = ind.dmi_adx(candles)
    if dmi is not None and dmi[2] < 15.0:
        score *= 0.6  # no trend strength: lean is weak
    return max(-1.0, min(1.0, score))


def _lean_score(state: float | None, sign: int) -> float:
    """Map a [-1, 1] trend state to a 0-100 score for the trade direction (50 = neutral)."""
    if state is None:
        return 50.0
    return (sign * state + 1.0) / 2.0 * 100.0


def own_trend_score(t4: float | None, t1: float | None, sign: int) -> float:
    parts = [(TF_WEIGHTS_TREND["4h"], t4), (TF_WEIGHTS_TREND["1h"], t1)]
    parts = [(w, s) for w, s in parts if s is not None]
    if not parts:
        return 50.0
    state = sum(w * s for w, s in parts) / sum(w for w, _ in parts)
    return _lean_score(state, sign)


def btc_context(btc_1h: list[dict[str, float]] | None, btc_4h: list[dict[str, float]] | None) -> dict[str, Any]:
    t1 = trend_state(btc_1h) if btc_1h else None
    t4 = trend_state(btc_4h) if btc_4h else None
    values = [x for x in (t4, t1) if x is not None]
    state = sum(values) / len(values) if values else None
    return {"state": state, "t4": t4, "t1": t1}


def btc_score(ctx: dict[str, Any] | None, sign: int) -> float:
    if not ctx or ctx.get("state") is None:
        return 50.0
    return _lean_score(float(ctx["state"]), sign)


# --------------------------------------------------------------------------- levels (40%)
def build_levels(c1h: list[dict[str, float]], c4h: list[dict[str, float]], atr: float) -> list[dict[str, float]]:
    """Swing highs/lows (4h counts double), 24h and 7d range extremes, clustered within 0.35 ATR."""
    raw: list[tuple[float, float]] = []

    def add_pivots(candles: list[dict[str, float]], left: int, right: int, weight: float) -> None:
        highs, lows = ind.highs(candles), ind.lows(candles)
        for i in ind.pivots(highs, left, right, True):
            raw.append((highs[i], weight))
        for i in ind.pivots(lows, left, right, False):
            raw.append((lows[i], weight))

    add_pivots(c4h, 2, 2, 2.0)
    add_pivots(c1h, 3, 3, 1.0)
    for bars in (24, 168):
        seg = c1h[-bars:]
        if len(seg) >= min(bars, 24):
            raw.append((max(ind.highs(seg)), 1.5))
            raw.append((min(ind.lows(seg)), 1.5))
    raw = [(p, w) for p, w in raw if p > 0 and math.isfinite(p)]
    raw.sort()
    tolerance = 0.35 * atr
    clusters: list[list[tuple[float, float]]] = []
    for price, weight in raw:
        if clusters and price - clusters[-1][-1][0] <= tolerance:
            clusters[-1].append((price, weight))
        else:
            clusters.append([(price, weight)])
    levels = []
    for cluster in clusters:
        strength = sum(w for _, w in cluster)
        price = sum(p * w for p, w in cluster) / strength
        levels.append({"price": price, "strength": strength})
    return levels


def plan_trade(direction: str, price: float, atr: float, levels: list[dict[str, float]]) -> tuple[dict[str, Any] | None, str]:
    """Entry near the supporting level, stop beyond it, TP1 before the first real obstacle."""
    sg = _sign(direction)
    behind = sorted((lv for lv in levels if sg * (price - lv["price"]) >= 0),
                    key=lambda lv: sg * (price - lv["price"]))
    if not behind:
        return None, "no_level"
    base = behind[0]
    dist_atr = sg * (price - base["price"]) / atr
    if dist_atr <= config.ENTRY_MARKET_MAX_ATR:
        entry_type, entry = "MARKET", price
    elif dist_atr <= config.ENTRY_LIMIT_MAX_ATR:
        entry_type, entry = "LIMIT", base["price"] + sg * config.ENTRY_LIMIT_BUFFER_ATR * atr
    else:
        return None, "far_from_level"

    stop = base["price"] - sg * config.SL_LEVEL_BUFFER_ATR * atr
    if sg * (entry - stop) < config.MIN_SL_ATR * atr:
        stop = entry - sg * config.MIN_SL_ATR * atr
    risk = sg * (entry - stop)
    if risk <= 0 or risk > config.MAX_SL_ATR * atr or risk / entry * 100.0 > config.MAX_STOP_RISK_PCT:
        return None, "stop_too_far"

    ahead = sorted((lv for lv in levels if sg * (lv["price"] - entry) > 0.1 * atr),
                   key=lambda lv: sg * (lv["price"] - entry))
    buffer = config.TP_BUFFER_ATR * atr

    def r_of(value: float) -> float:
        return sg * (value - entry) / risk

    tp1 = None
    tp1_level = None
    used = -1
    for i, lv in enumerate(ahead):
        candidate = lv["price"] - sg * buffer
        if r_of(candidate) >= config.MIN_TP1_R_ROOM:
            tp1, tp1_level, used = candidate, lv, i
            break
        if lv["strength"] >= config.STRONG_LEVEL_STRENGTH:
            return None, "no_room_tp1"  # a strong level blocks the way before TP1 has room
    if tp1 is None:
        tp1 = entry + sg * config.TP1_FALLBACK_R * risk  # only weak minor levels (or none) ahead
    if r_of(tp1) > config.MAX_TP1_R:
        tp1 = entry + sg * config.MAX_TP1_R * risk
    r1 = r_of(tp1)
    if r1 < config.MIN_TP1_R_ROOM - 1e-9:
        return None, "no_room_tp1"

    def next_target(min_r: float, fallback_r: float, cap_r: float, start: int) -> tuple[float, int]:
        for j in range(start + 1, len(ahead)):
            candidate = ahead[j]["price"] - sg * buffer
            r = r_of(candidate)
            if min_r <= r <= cap_r:
                return candidate, j
        return entry + sg * fallback_r * risk, start

    tp2, used2 = next_target(r1 + 0.5, max(r1 + 0.8, 2.2), 4.0, used)
    r2 = r_of(tp2)
    tp3, _ = next_target(r2 + 0.6, max(r2 + 0.8, 3.0), 6.0, used2)

    return {
        "entry_type": entry_type, "entry": entry, "sl": stop, "tp1": tp1, "tp2": tp2, "tp3": tp3,
        "risk": risk, "risk_pct": risk / entry * 100.0, "r1": r1, "r2": r_of(tp2), "r3": r_of(tp3),
        "base_price": base["price"], "base_strength": base["strength"], "base_dist_atr": dist_atr,
        "tp1_level_strength": tp1_level["strength"] if tp1_level else 0.0,
    }, ""


def levels_score(plan: dict[str, Any]) -> float:
    """0-100: proximity to the supporting level 40, level strength 25, room to TP1 35."""
    proximity = 40.0 * max(0.0, min(1.0, 1.0 - (plan["base_dist_atr"] - 0.6) / (config.ENTRY_LIMIT_MAX_ATR - 0.6)))
    if plan["base_dist_atr"] <= 0.6:
        proximity = 40.0
    strength = 25.0 * min(1.0, plan["base_strength"] / 4.0)
    span = max(0.1, 3.0 - config.MIN_TP1_R_ROOM)
    room = 35.0 * max(0.0, min(1.0, (plan["r1"] - config.MIN_TP1_R_ROOM) / span))
    return proximity + strength + room


# --------------------------------------------------------------------------- evaluation
def _weights() -> dict[str, float]:
    raw = {"indicators": config.W_INDICATORS, "levels": config.W_LEVELS,
           "btc": config.W_BTC, "trend": config.W_TREND}
    total = sum(raw.values()) or 1.0
    return {k: v / total * 100.0 for k, v in raw.items()}


def evaluate_weighted(
    symbol: str,
    ticker: dict[str, Any],
    c1h: list[dict[str, float]],
    c4h: list[dict[str, float]],
    btc: dict[str, Any] | None = None,
    precheck: Callable[[str], str | None] | None = None,
) -> Result:
    """Return (candidate, rejection_reason, detail). Both directions are scored; the better one wins."""
    if config.is_excluded_symbol(symbol):
        return None, "excluded_symbol", ""
    try:
        turnover = float(ticker.get("turnover_usdt"))
        price = float(ticker.get("last_price"))
    except (TypeError, ValueError):
        return None, "invalid_price", ""
    if turnover < config.MIN_24H_TURNOVER_USDT:
        return None, "below_turnover", ""
    if price <= 0 or not math.isfinite(price):
        return None, "invalid_price", ""
    if len(c1h) < 80 or len(c4h) < 60:
        return None, "data_rejected", f"1h={len(c1h)} 4h={len(c4h)}"
    atr = atr_last(c1h)
    if atr is None:
        return None, "data_rejected", "1h ATR unavailable"
    if atr / price * 100.0 > config.MAX_ATR_1H_PCT:
        return None, "volatility_rejected", f"atr1h={atr / price * 100.0:.1f}%"

    weights = _weights()
    votes_4h, votes_1h = indicator_votes(c4h, 30), indicator_votes(c1h, 48)
    t4, t1 = trend_state(c4h), trend_state(c1h)
    levels = build_levels(c1h, c4h, atr)

    best: dict[str, Any] | None = None
    notes: list[str] = []
    for direction in (LONG, SHORT):
        sg = _sign(direction)
        trend_s = own_trend_score(t4, t1, sg)
        btc_s = btc_score(btc, sg)
        if trend_s < config.MIN_TREND_SCORE:
            notes.append(f"{direction}:trend={trend_s:.0f}")
            continue
        if btc is not None and btc.get("state") is not None and btc_s <= config.BTC_HARD_BLOCK_SCORE:
            notes.append(f"{direction}:btc={btc_s:.0f}")
            continue
        plan, why = plan_trade(direction, price, atr, levels)
        if plan is None:
            notes.append(f"{direction}:{why}")
            continue
        ind_s = indicator_score(votes_4h, votes_1h, sg)
        lvl_s = levels_score(plan)
        parts = {
            "indicators": weights["indicators"] * ind_s / 100.0,
            "levels": weights["levels"] * lvl_s / 100.0,
            "btc": weights["btc"] * btc_s / 100.0,
            "trend": weights["trend"] * trend_s / 100.0,
        }
        total = sum(parts.values())
        if best is None or total > best["score"]:
            best = {"direction": direction, "score": total, "parts": parts, "plan": plan,
                    "ind_pct": ind_s, "lvl_pct": lvl_s, "btc_pct": btc_s, "trend_pct": trend_s}
    detail = " ".join(notes)
    if best is None:
        # Pick the most informative rejection family for diagnostics.
        if any(":trend=" in n for n in notes) and not any(":no_level" in n or ":far" in n or ":stop" in n or ":no_room" in n for n in notes):
            return None, "trend_rejected", detail
        if any(":btc=" in n for n in notes):
            return None, "btc_rejected", detail
        if any(":no_room" in n for n in notes):
            return None, "risk_or_room_rejected", detail
        return None, "structure_rejected", detail
    if best["score"] < config.MIN_FINAL_SCORE:
        return None, "score_rejected", f"{best['direction']} score={best['score']:.1f}<{config.MIN_FINAL_SCORE:.0f}"

    direction, plan = best["direction"], best["plan"]
    if precheck is not None:
        reason = precheck(direction)
        if reason:
            return None, reason, ""
    risk = {k: plan[k] for k in ("entry", "sl", "tp1", "tp2", "tp3", "risk_pct")}
    _spread, cost_ratio = trade_cost_ratio(ticker, risk, plan["entry_type"])
    if cost_ratio > config.MAX_COST_RISK_RATIO:
        return None, "cost_rejected", f"cost/risk={cost_ratio:.2f}"
    risk["cost_ratio"] = cost_ratio

    sg = _sign(direction)
    reasons = [f"{VOTE_LABELS[k]}" for k, v in votes_4h.items() if v == sg and votes_1h.get(k) == sg]
    candidate = {
        "symbol": symbol, "direction": direction, "ticker": ticker,
        "entry_type": plan["entry_type"], "risk": risk, "plan": plan,
        "score": round(best["score"], 1), "quality_score": best["score"],
        "parts": {k: round(v, 1) for k, v in best["parts"].items()},
        "weights": {k: round(v, 1) for k, v in weights.items()},
        "metrics": {"atr": atr, "atr_pct": atr / price * 100.0, "cost_ratio": cost_ratio,
                    "spread_pct": _spread},
        "master_vote": {"direction": direction, "passed": True, "consensus_pct": best["ind_pct"]},
        "triggers": ["weighted_levels_trend"], "signal_reasons": reasons,
        "indicator_votes": {**{f"4h:{k}": v for k, v in votes_4h.items()},
                            **{f"1h:{k}": v for k, v in votes_1h.items()}},
    }
    return candidate, None, detail
