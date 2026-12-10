"""Persistent vote journal for every accepted/generated signal evaluation."""
from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from council import FAST_SUBSET, TF_VOTERS

DEFAULT_PATH = "indicator_votes.csv"

# Stable columns make blank / unavailable votes explicit and keep every run
# directly joinable, even when a timeframe or data feed has no usable value.
VOTE_KEYS = set()
for timeframe in ("15m", "1h", "4h"):
    VOTE_KEYS.update(f"{timeframe}:{name}" for name in TF_VOTERS)
VOTE_KEYS.update(f"5m:{name}" for name in FAST_SUBSET)
VOTE_KEYS.update({
    "mtf:ema_20_50", "mtf:macd_line", "mtf:swing_structure",
    "flow:cvd", "flow:bid_ask_imbalance", "flow:taker_buy_sell", "flow:oi_price_trend",
})
VOTE_FIELDS = [f"vote_{key.replace(':', '_')}" for key in sorted(VOTE_KEYS)]
BASE_FIELDS = [
    "evaluation_id", "evaluation_time_utc", "symbol", "turnover_usdt", "price",
    "accepted", "selected", "direction", "rejection_reason", "detail",
    "weighted_long_pct", "weighted_short_pct", "trend_pct", "quality_score",
    "trade_status", "trade_result", "gross_r", "net_r",
]
FIELDS = BASE_FIELDS + VOTE_FIELDS


def flatten(row: dict[str, Any]) -> dict[str, Any]:
    result = {key: row.get(key, "") for key in BASE_FIELDS}
    votes = row.get("indicator_votes") or {}
    for key in VOTE_KEYS:
        value = votes.get(key)
        result[f"vote_{key.replace(':', '_')}"] = "" if value is None else value
    # Also retain any future vote key introduced by the council.
    for key, value in votes.items():
        column = f"vote_{str(key).replace(':', '_')}"
        if column not in result:
            result[column] = "" if value is None else value
    return result


def append_rows(rows: list[dict[str, Any]], path: str | Path = DEFAULT_PATH) -> int:
    if not rows:
        return 0
    path = str(path)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fieldnames = list(FIELDS)
    for row in rows:
        for key in (row.get("indicator_votes") or {}):
            column = f"vote_{str(key).replace(':', '_')}"
            if column not in fieldnames:
                fieldnames.append(column)
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    existing_rows: list[dict[str, Any]] = []
    existing_fields: list[str] = []
    if exists:
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            existing_fields = list(reader.fieldnames or [])
            existing_rows = list(reader)
    # When a new council version adds a voter, widen the existing journal once
    # instead of silently shifting/missing columns in subsequent append runs.
    if exists and not set(fieldnames).issubset(existing_fields):
        merged_fields = list(dict.fromkeys(existing_fields + fieldnames))
        temp_path = path + ".schema.tmp"
        with open(temp_path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=merged_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(existing_rows)
            writer.writerows(flatten(row) for row in rows)
        os.replace(temp_path, path)
        return len(rows)
    with open(path, "a", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=existing_fields or fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(flatten(row))
    return len(rows)


def write_rows(rows: list[dict[str, Any]], path: str | Path) -> int:
    """Write a complete standalone evaluation file (used by backtests)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(FIELDS)
    for row in rows:
        for key in (row.get("indicator_votes") or {}):
            column = f"vote_{str(key).replace(':', '_')}"
            if column not in fieldnames:
                fieldnames.append(column)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(flatten(row))
    return len(rows)


def utc_iso(timestamp: float) -> str:
    return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).isoformat(timespec="seconds")
