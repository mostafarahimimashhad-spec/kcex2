"""Broad crypto-market regime using public KCEX breadth and hourly candles."""
from __future__ import annotations

from typing import Any

from analysis_engine import LONG, SHORT, NEUTRAL, ema
from professional_engine import resample_4h


def _four_hour_bias(candles_1h: list[dict[str, float]] | None) -> str:
    if not candles_1h or len(candles_1h) < 160:
        return NEUTRAL
    candles_4h = resample_4h(candles_1h)
    if len(candles_4h) < 50:
        return NEUTRAL
    closes = [float(row["close"]) for row in candles_4h]
    fast, slow = ema(closes, 20), ema(closes, 50)
    if fast is None or slow is None:
        return NEUTRAL
    if closes[-1] > fast > slow:
        return LONG
    if closes[-1] < fast < slow:
        return SHORT
    return NEUTRAL


def build_market_context(
    btc_1h: list[dict[str, float]] | None,
    eth_1h: list[dict[str, float]] | None,
    tickers: dict[str, dict[str, Any]],
    min_turnover: float = 1_000_000.0,
) -> dict[str, Any]:
    """Produce risk-on/risk-off context without hard-vetoing every altcoin."""
    btc_bias = _four_hour_bias(btc_1h)
    eth_bias = _four_hour_bias(eth_1h)
    changes: list[float] = []
    for symbol, row in tickers.items():
        if symbol in {"BTCUSDT", "ETHUSDT"}:
            continue
        turnover = row.get("turnover_usdt")
        change = row.get("change_pct")
        try:
            if turnover is not None and float(turnover) >= min_turnover and change is not None:
                changes.append(float(change))
        except (TypeError, ValueError):
            continue
    advancing = sum(1 for value in changes if value > 0)
    breadth = advancing / len(changes) * 100.0 if changes else None

    if btc_bias == LONG and eth_bias == LONG and (breadth is None or breadth >= 52.0):
        regime = "RISK_ON"
        label = "بازار کلان متمایل به صعود"
    elif btc_bias == SHORT and eth_bias == SHORT and (breadth is None or breadth <= 48.0):
        regime = "RISK_OFF"
        label = "بازار کلان متمایل به نزول"
    else:
        regime = "MIXED"
        label = "بازار کلان ترکیبی / بدون اجماع"
    return {
        "regime": regime,
        "label": label,
        "btc_4h": btc_bias,
        "eth_4h": eth_bias,
        "breadth_pct": breadth,
        "breadth_sample": len(changes),
    }


def directional_adjustment(direction: str, context: dict[str, Any] | None) -> float:
    """Small ranking adjustment; market context is never a standalone signal."""
    if not isinstance(context, dict):
        return 0.0
    regime = context.get("regime")
    if regime == "RISK_ON":
        return 2.5 if direction == LONG else -2.0 if direction == SHORT else 0.0
    if regime == "RISK_OFF":
        return 2.5 if direction == SHORT else -2.0 if direction == LONG else 0.0
    return 0.0
