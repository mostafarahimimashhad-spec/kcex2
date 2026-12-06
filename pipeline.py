"""Single decision pipeline shared by the live scanner (bot.py) and backtest.py.

Given candles for one symbol at one moment it returns either a signal
candidate or the name of the gate that rejected it.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import config
from analysis_engine import (
    LONG, NEUTRAL, SHORT,
    build_votes, calculate_consensus, calculate_master_vote_consensus, entry_quality_filters,
    indicator_vote_gate, professional_confluence_gate, score_signal_quality,
    structural_direction_gate,
)
from entry_planner import make_early_entry, trade_cost_ratio
from professional_engine import analyze_professional, blend_decision
from trend_filters import passes, trend_features

NON_CRYPTO_NO_BTC_FILTER = {"BTCUSDT", "XAUUSDT", "XAUTUSDT", "PAXGUSDT", "XAGUSDT", "COPPERUSDT", "NATGASUSDT"}

Result = tuple[dict[str, Any] | None, str | None, str]


def evaluate_symbol(
    symbol: str,
    ticker: dict[str, Any],
    candles_5m: list[dict[str, float]],
    candles_15m: list[dict[str, float]],
    candles_1h: list[dict[str, float]],
    flow_data: dict[str, Any],
    oi_change: float | None,
    block_long: bool = False,
    block_short: bool = False,
    precheck: Callable[[str], str | None] | None = None,
    btc_c1h: list[dict[str, float]] | None = None,
    apply_trend_gates: bool = True,
    market_context: dict[str, Any] | None = None,
    symbol_intel: dict[str, Any] | None = None,
) -> Result:
    """Return (candidate, None, "") or (None, reject_stat_key, detail)."""
    # The indicator ballot is calculated from 1h candles. The actual 5m/15m
    # series remain separate inputs for entry timing and confirmation.
    votes, metrics = build_votes(candles_5m, candles_15m, candles_1h, ticker, oi_change)
    base_consensus = calculate_consensus(votes)
    if config.PRO_ANALYSIS_ENABLED:
        professional = analyze_professional(
            candles_5m, candles_15m, candles_1h, ticker,
            flow_data=flow_data, oi_change_pct=oi_change,
        )
    else:
        professional = {
            "direction": NEUTRAL, "bias": 0.0, "confidence": 50.0,
            "coverage_pct": 0.0, "groups": {}, "features": {}, "evidence": [],
        }
    decision = blend_decision(base_consensus, professional)

    master_vote = calculate_master_vote_consensus(votes, professional)
    direction = str(master_vote.get("direction", NEUTRAL))
    if not master_vote.get("passed"):
        return None, "composite_rejected", ""
    if direction not in (LONG, SHORT):
        return None, "consensus_rejected", ""

    if symbol not in NON_CRYPTO_NO_BTC_FILTER and (
        (direction == LONG and block_long) or (direction == SHORT and block_short)
    ):
        return None, "btc_rejected", ""

    trend = trend_features(direction, candles_1h, btc_c1h, symbol in NON_CRYPTO_NO_BTC_FILTER)
    if apply_trend_gates and config.TREND_GATES_ENABLED and not passes(trend):
        # Allow a genuine hourly liquidity-sweep reversal through the long-term
        # momentum gates only when the 1h professional engine confirms it.
        features_now = professional.get("features", {}) or {}
        structure_1h = features_now.get("structure_1h", {}) or {}
        extreme = features_now.get("extreme_context", {}) or {}
        reversal_ok = bool(
            (structure_1h.get("sweep") in {"BULLISH_SWEEP", "BEARISH_SWEEP"}
             or str(structure_1h.get("bos", "")).endswith("LONG")
             or str(structure_1h.get("bos", "")).endswith("SHORT"))
            and professional.get("direction") == direction
            and abs(float(professional.get("bias", 0.0) or 0.0)) >= 0.18
        )
        # 4h remains a context/quality input and is not a hard veto for a
        # well-confirmed 1h reversal or a high-quality countertrend setup.
        failed_required = [k for k in trend if k in {"ema200", "tsmom", "donchian", "btc"} and not trend[k]]
        if failed_required and not reversal_ok:
            return None, "trend_rejected", ",".join(failed_required)

    structure_ok, structure_reasons, structure_details = structural_direction_gate(
        direction, professional, votes, metrics
    )
    if not structure_ok:
        return None, "structure_rejected", ",".join(structure_reasons)
    metrics.update(structure_details)

    decision = dict(decision)
    blended_direction = str(decision.get("direction", NEUTRAL))
    decision["direction"] = direction
    decision["master_consensus_pct"] = float(master_vote.get("consensus_pct", 0.0))
    decision["master_coverage_pct"] = float(master_vote.get("coverage_pct", 0.0))
    decision["disagreement"] = bool(decision.get("disagreement")) or (
        blended_direction in (LONG, SHORT) and blended_direction != direction
    )

    _, _, indicator_details = indicator_vote_gate(direction, votes)
    _, _, professional_details = professional_confluence_gate(direction, professional)
    metrics.update(indicator_details)
    metrics.update(professional_details)
    metrics["master_consensus_pct"] = float(master_vote.get("consensus_pct", 0.0))
    metrics["master_coverage_pct"] = float(master_vote.get("coverage_pct", 0.0))

    entry_reference = float(metrics.get("entry_reference", candles_15m[-1]["close"]))
    features = professional.get("features", {})
    support_options = [float(x) for x in (metrics.get("recent_support"), features.get("recent_support"))
                       if isinstance(x, (int, float)) and 0 < float(x) < entry_reference]
    resistance_options = [float(x) for x in (metrics.get("recent_resistance"), features.get("recent_resistance"))
                          if isinstance(x, (int, float)) and float(x) > entry_reference]
    support = max(support_options) if support_options else 0.0
    resistance = min(resistance_options) if resistance_options else float("inf")
    metrics["recent_support"] = support
    metrics["recent_resistance"] = resistance

    if precheck is not None:
        reason = precheck(direction)
        if reason:
            return None, reason, ""

    atr_for_quality = metrics.get("atr", float("nan"))
    quality_ok, quality_reasons, quality_details = entry_quality_filters(
        direction, candles_5m, candles_15m, candles_1h,
        atr_for_quality if math.isfinite(atr_for_quality) else 0.0,
        support, resistance,
    )
    if not quality_ok:
        return None, "quality_rejected", ",".join(quality_reasons)
    metrics.update(quality_details)
    metrics["trend_4h_match"] = 1.0 if trend.get("4h") else 0.0

    atr_pct = metrics.get("atr_pct", float("nan"))
    if not math.isfinite(atr_pct) or atr_pct <= 0 or atr_pct > config.MAX_ATR_PCT:
        return None, "volatility_rejected", ""

    plan = make_early_entry(
        direction, candles_5m, candles_15m, metrics["atr"], support, resistance,
        live_price=ticker.get("last_price"),
    )
    if not plan:
        return None, "early_rejected", ""
    risk = dict(plan["risk"])
    spread_pct, cost_ratio = trade_cost_ratio(ticker, risk)
    if cost_ratio > config.MAX_COST_RISK_RATIO:
        return None, "cost_rejected", f"spread={spread_pct:.3f}% cost/risk={cost_ratio:.2f}"
    metrics["spread_pct"] = spread_pct
    metrics["cost_ratio"] = cost_ratio

    # Severe verified/major-source security or solvency news can veto a LONG.
    # Social chatter alone is never allowed to trigger this hard veto.
    symbol_intel = symbol_intel or {}
    if direction == LONG and symbol_intel.get("critical_bearish") and float(symbol_intel.get("official_share", 0.0) or 0.0) > 0:
        return None, "critical_news_risk", "official security/solvency headline"

    quality_score, quality_components = score_signal_quality(
        direction, base_consensus, professional, decision, metrics, risk
    )
    metrics.update(quality_components)

    # External intelligence is deliberately a ranking adjustment, not a
    # replacement for technical structure or a standalone signal generator.
    if symbol_intel and int(symbol_intel.get("headline_count", 0) or 0) > 0:
        sign = 1.0 if direction == LONG else -1.0
        news_alignment = float(symbol_intel.get("score", 0.0) or 0.0) * sign
        news_cap = 2.0 if float(symbol_intel.get("social_share", 0.0) or 0.0) >= 0.75 else 4.0
        quality_score += max(-news_cap, min(news_cap, news_alignment * news_cap))
    from market_intelligence import directional_adjustment
    quality_score += directional_adjustment(direction, market_context)
    quality_score = max(0.0, min(100.0, quality_score))
    metrics["quality_score"] = quality_score
    metrics["news_score"] = float(symbol_intel.get("score", 0.0) or 0.0) if symbol_intel else 0.0
    metrics["news_headlines"] = float(symbol_intel.get("headline_count", 0) or 0) if symbol_intel else 0.0
    metrics["market_risk_on"] = 1.0 if (market_context or {}).get("regime") == "RISK_ON" else 0.0
    metrics["market_risk_off"] = 1.0 if (market_context or {}).get("regime") == "RISK_OFF" else 0.0
    if quality_score < config.MIN_QUALITY_SCORE:
        return None, "quality_score_rejected", f"quality={quality_score:.1f} < {config.MIN_QUALITY_SCORE:.1f}"

    change = ticker.get("change_pct")
    extreme = change is not None and (change >= config.LONG_EXTREME_CHANGE_PCT or change <= config.SHORT_EXTREME_CHANGE_PCT)
    priority_text = "🔥 حرکت ۲۴ساعته بسیار شدید" if extreme else "💧 بازار نقدشونده · تحلیل چندعاملی"
    return {
        "symbol": symbol, "direction": direction, "ticker": ticker,
        "consensus": base_consensus, "votes": votes, "metrics": metrics,
        "risk": risk, "oi_change": oi_change, "priority": priority_text,
        "professional": professional, "decision": decision,
        "quality_score": quality_score, "master_vote": master_vote,
        "triggers": plan["triggers"], "trend": trend,
        "symbol_intel": symbol_intel, "market_context": market_context or {},
    }, None, ""
