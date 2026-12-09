"""Deterministic quality ranking and per-batch signal caps."""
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
    max_signals: int = 2,
    max_limits: int = 1,
    max_same_direction: int = 3,
    open_by_direction: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Select unique symbols, capped at 2 total and 1 pending limit per period."""
    total_cap = min(2, max(0, int(max_signals)))
    limit_cap = min(1, max(0, int(max_limits)))
    direction_counts = dict(open_by_direction or {})
    selected: list[dict[str, Any]] = []
    used_symbols: set[str] = set()
    limit_count = 0
    direction_capped = 0

    for item in ranked_options:
        if len(selected) >= total_cap:
            break
        symbol = str(item.get("symbol") or "")
        direction = str(item.get("direction") or "")
        entry_type = str(item.get("entry_type") or "MARKET").upper()
        if not symbol or symbol in used_symbols:
            continue
        if entry_type == "LIMIT" and limit_count >= limit_cap:
            continue
        if direction_counts.get(direction, 0) >= max_same_direction:
            direction_capped += 1
            continue
        used_symbols.add(symbol)
        if entry_type == "LIMIT":
            limit_count += 1
        direction_counts[direction] = direction_counts.get(direction, 0) + 1
        selected.append(item)

    return selected, direction_capped
