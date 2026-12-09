"""Summarize whether each recorded directional indicator vote agreed with realized trade outcome."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def _is_number(value: Any) -> bool:
    try:
        return value is not None and str(value).strip() != "" and float(value) == float(value)
    except (TypeError, ValueError):
        return False


def build_indicator_audit(rows: list[dict[str, Any]], *,
                          status_key: str = "status",
                          closed_status: str = "closed",
                          gross_key: str = "r_gross",
                          direction_key: str = "direction") -> list[dict[str, Any]]:
    """Return one row per indicator/timeframe using closed trades only.

    A LONG/SHORT vote is marked correct when it points in the direction of a
    positive realized gross-R trade, or against the chosen direction when that
    trade realizes negative gross-R. Neutral/missing votes and zero-R outcomes
    are excluded. This is a trade-outcome diagnostic, not a counterfactual
    reverse-strategy backtest.
    """
    vote_cols = sorted({key for row in rows for key in row if key.startswith("vote_")})
    closed = []
    for row in rows:
        if str(row.get(status_key, "")).lower() != closed_status.lower():
            continue
        if not _is_number(row.get(gross_key)):
            continue
        try:
            gross = float(row.get(gross_key))
        except (TypeError, ValueError):
            continue
        direction = str(row.get(direction_key, "")).upper()
        if direction not in ("LONG", "SHORT") or abs(gross) < 1e-12:
            continue
        closed.append((row, direction, gross))

    out: list[dict[str, Any]] = []
    for col in vote_cols:
        samples = []
        for row, direction, gross in closed:
            vote = str(row.get(col, "")).upper()
            if vote not in ("LONG", "SHORT"):
                continue
            aligned = vote == direction
            correct = (gross > 0) if aligned else (gross < 0)
            samples.append((vote, aligned, correct, gross))
        if not samples:
            continue
        aligned_rows = [item for item in samples if item[1]]
        opposed_rows = [item for item in samples if not item[1]]
        n = len(samples)
        name = col[len("vote_"):]
        if "_" in name:
            timeframe, indicator = name.split("_", 1)
        else:
            timeframe, indicator = "unknown", name
        correct_n = sum(item[2] for item in samples)
        out.append({
            "timeframe": timeframe,
            "indicator": indicator,
            "samples": n,
            "long_votes": sum(item[0] == "LONG" for item in samples),
            "short_votes": sum(item[0] == "SHORT" for item in samples),
            "aligned_with_bot": len(aligned_rows),
            "opposed_to_bot": len(opposed_rows),
            "correct_predictions": correct_n,
            "wrong_predictions": n - correct_n,
            "directional_accuracy_pct": round(correct_n / n * 100.0, 2),
            "aligned_trade_count": len(aligned_rows),
            "aligned_trade_win_pct": round(sum(item[3] > 0 for item in aligned_rows) / len(aligned_rows) * 100.0, 2) if aligned_rows else "",
            "aligned_avg_gross_r": round(sum(item[3] for item in aligned_rows) / len(aligned_rows), 4) if aligned_rows else "",
            "opposed_trade_count": len(opposed_rows),
            "opposed_trade_loss_pct": round(sum(item[3] < 0 for item in opposed_rows) / len(opposed_rows) * 100.0, 2) if opposed_rows else "",
            "opposed_avg_gross_r": round(sum(item[3] for item in opposed_rows) / len(opposed_rows), 4) if opposed_rows else "",
        })
    out.sort(key=lambda x: (x["samples"] >= 30, x["directional_accuracy_pct"], x["samples"]), reverse=True)
    return out


def write_indicator_audit(path: str | Path, rows: list[dict[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:
    report = build_indicator_audit(rows, **kwargs)
    if report:
        fields = list(report[0].keys())
    else:
        fields = ["timeframe", "indicator", "samples", "long_votes", "short_votes",
                  "aligned_with_bot", "opposed_to_bot", "correct_predictions", "wrong_predictions",
                  "directional_accuracy_pct", "aligned_trade_count", "aligned_trade_win_pct",
                  "aligned_avg_gross_r", "opposed_trade_count", "opposed_trade_loss_pct",
                  "opposed_avg_gross_r"]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report)
    return report
