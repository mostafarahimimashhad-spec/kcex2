"""Deterministic quality ranking and one active setup per unique symbol."""
from __future__ import annotations

import math
from typing import Any


def rank_entry_options(signal_candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand market/limit options and rank them by strategy quality."""
    ranked: list[dict[str, Any]] = []
    for candidate in signal_candidates:
        options = candidate.get("entry_options") or [{
            "entry_type": candidate.get("entry_type", "MARKET"),
            "risk": candidate.get("risk"),
            "quality_score": candidate.get("quality_score", 0.0),
        }]
        for option in options:
            if not isinstance(option, dict) or not isinstance(option.get("risk"), dict):
                continue
            try:
                tp1 = float(option["risk"].get("tp1"))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(tp1) or tp1 <= 0:
                continue
            item = dict(candidate)
            item["entry_type"] = str(option.get("entry_type", "MARKET")).upper()
            item["risk"] = option["risk"]
            item["quality_score"] = float(option.get("quality_score", candidate.get("quality_score", 0.0)) or 0.0)
            item["limit_distance_atr"] = float(option.get("distance_atr", 0.0) or 0.0)
            ranked.append(item)

    ranked.sort(
        key=lambda item: (
            float(item.get("quality_score", 0.0)),
            float((item.get("master_vote") or {}).get("consensus_pct", 0.0)),
            float((item.get("ticker") or {}).get("turnover_usdt") or 0.0),
        ),
        reverse=True,
    )
    return ranked


def select_ranked_options(
    ranked_options: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Select the best entry option for every symbol; there is no scan cap."""
    selected: list[dict[str, Any]] = []
    used_symbols: set[str] = set()
    for item in ranked_options:
        symbol = str(item.get("symbol") or "")
        if not symbol or symbol in used_symbols:
            continue
        used_symbols.add(symbol)
        selected.append(item)
    # Second return value remains for compatibility with existing stats callers.
    return selected, 0
