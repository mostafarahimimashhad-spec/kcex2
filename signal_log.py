"""CSV journal of every signal and its outcome (R multiple), for later analysis."""
from __future__ import annotations

import csv
import os
import time
from datetime import datetime, timezone
from typing import Any

import config
from evaluation_log import VOTE_FIELDS

FIELDS = [
    "id", "daily_no", "trade_date", "time_utc", "hour_utc", "symbol", "group", "direction", "entry_type", "batch_id",
    "entry", "sl", "tp1", "tp2", "tp3", "risk_pct", "votes_pct", "quality", "triggers", "atr_pct", "btc_1h_pct", "turnover_usdt",
    "change_24h_pct", "spread_pct", "cost_ratio", "evaluation_id",
    "result", "r_multiple", "tp_hit", "closed_utc",
] + VOTE_FIELDS
NON_CRYPTO = {"XAUUSDT", "XAUTUSDT", "PAXGUSDT", "XAGUSDT", "COPPERUSDT", "NATGASUSDT", "CLUSDT", "BZUSDT"}


def symbol_group(symbol: str) -> str:
    if symbol in NON_CRYPTO:
        return "commodity"
    return "crypto"


def _path() -> str:
    return config.SIGNAL_LOG_FILE


def read_rows(path: str | None = None) -> list[dict[str, str]]:
    path = path or _path()
    try:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    except OSError:
        return []


def write_rows(rows: list[dict[str, Any]], path: str | None = None) -> None:
    path = path or _path()
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in FIELDS})
    os.replace(temp, path)


def add_open(row: dict[str, Any]) -> None:
    rows = read_rows()
    if any(r.get("id") == row.get("id") for r in rows):
        return
    now = datetime.now(timezone.utc)
    row = dict(row)
    votes = row.pop("indicator_votes", {}) or {}
    for key, value in votes.items():
        row[f"vote_{str(key).replace(':', '_')}"] = "" if value is None else value
    row.setdefault("time_utc", now.strftime("%Y-%m-%d %H:%M"))
    row.setdefault("hour_utc", now.hour)
    row.setdefault("result", "")
    rows.append(row)
    write_rows(rows)


def set_result(signal_id: str, result: str, r_multiple: float | None, tp_hit: int) -> None:
    rows = read_rows()
    for row in rows:
        if row.get("id") == signal_id:
            row["result"] = result
            row["r_multiple"] = "" if r_multiple is None else f"{r_multiple:.3f}"
            row["tp_hit"] = tp_hit
            row["closed_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
            break
    else:
        return
    write_rows(rows)


def merge_rows(remote: list[dict[str, str]], scanned: list[dict[str, str]]) -> list[dict[str, str]]:
    """Union by id; a row that has a result always beats one without."""
    merged: dict[str, dict[str, str]] = {}
    order: list[str] = []
    for source in (remote, scanned):
        for row in source:
            key = row.get("id", "")
            if not key:
                continue
            if key not in merged:
                merged[key] = row
                order.append(key)
            elif row.get("result") and not merged[key].get("result"):
                merged[key] = row
    return [merged[k] for k in order]


def summary(rows: list[dict[str, str]] | None = None) -> dict[str, Any]:
    rows = read_rows() if rows is None else rows
    closed = [r for r in rows if r.get("result") and r.get("r_multiple") not in ("", None)]
    if not closed:
        return {"closed": 0}
    rs = [float(r["r_multiple"]) for r in closed]
    wins = [x for x in rs if x > 0]
    losses = [x for x in rs if x < 0]
    return {
        "closed": len(closed),
        "win_rate": len(wins) / len(closed),
        "avg_r": sum(rs) / len(rs),
        "total_r": sum(rs),
        "profit_factor": (sum(wins) / -sum(losses)) if losses else float("inf"),
    }
