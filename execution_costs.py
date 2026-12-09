"""Execution-fee assumptions for the KCEX backtest model."""
from __future__ import annotations

from tracker import target_allocations


def estimated_taker_fee_pct(
    entry_type: str,
    result: str,
    tp_hit: int,
    target_count: int,
    taker_fee_pct: float,
) -> float:
    """Return round-trip Taker commission as % of the original position notional.

    Assumptions: resting LIMIT entries and TP limit exits are Maker (0%);
    MARKET entries are Taker; remaining size closed by SL/BE/TIME_EXIT/EXPIRED
    is Taker. This is a backtest assumption, not exchange fill-history data.
    """
    allocations = target_allocations(target_count)
    hit_count = min(len(allocations), max(0, int(tp_hit)))
    remaining_fraction = max(0.0, 1.0 - sum(allocations[:hit_count])) if allocations else 1.0
    entry_taker_fraction = 1.0 if str(entry_type or "MARKET").upper() == "MARKET" else 0.0
    exit_taker_fraction = (
        remaining_fraction
        if str(result or "").upper() in ("SL", "BE", "TIME_EXIT", "EXPIRED")
        else 0.0
    )
    return float(taker_fee_pct) * (entry_taker_fraction + exit_taker_fraction)
