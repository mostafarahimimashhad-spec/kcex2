#!/usr/bin/env python3
"""Chronological trade-ledger replay for KCEX quality/adaptive filters.

This is NOT a candle-level strategy backtest. It replays an exported trades.csv
and applies filters using only fields available at signal time plus prior
closed-trade outcomes for the adaptive symbol gate. Use it as a screening test
until OHLCV-based execution replay is available.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Iterable


@dataclass
class Trade:
    signal_time: str
    symbol: str
    direction: str
    status: str
    r_net: float
    quality: float | None
    trend_pct: float | None
    support_agree: float | None
    entry_type: str = ""

    @property
    def closed(self) -> bool:
        return self.status.lower() in {"closed", "filled", "complete", "completed"}

    @property
    def won(self) -> bool:
        return self.r_net > 0


def _number(row: dict, key: str) -> float | None:
    raw = row.get(key, "")
    if raw is None or str(raw).strip() in {"", "nan", "NaN", "None"}:
        return None
    try:
        value = float(raw)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def load_trades(path: str | Path) -> list[Trade]:
    """Load exported trades.csv; only closed/filled rows enter PnL metrics."""
    rows: list[Trade] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"signal_time", "symbol", "direction", "status", "r_net"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        for row in reader:
            rows.append(Trade(
                signal_time=str(row["signal_time"]).strip(),
                symbol=str(row["symbol"]).strip().upper(),
                direction=str(row["direction"]).strip().upper(),
                status=str(row["status"]).strip(),
                r_net=_number(row, "r_net") or 0.0,
                quality=_number(row, "quality"),
                trend_pct=_number(row, "trend_pct"),
                support_agree=_number(row, "support_agree"),
                entry_type=str(row.get("entry_type", "")).strip().upper(),
            ))
    rows.sort(key=lambda t: (t.signal_time, t.symbol, t.direction))
    return rows


def metrics(trades: Iterable[Trade]) -> dict:
    xs = [t for t in trades if t.closed]
    n = len(xs)
    wins = [t.r_net for t in xs if t.r_net > 0]
    losses = [t.r_net for t in xs if t.r_net < 0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    curve = peak = max_dd = 0.0
    losing_streak = streak = 0
    for t in xs:
        curve += t.r_net
        peak = max(peak, curve)
        max_dd = max(max_dd, peak - curve)
        if t.r_net < 0:
            streak += 1
            losing_streak = max(losing_streak, streak)
        else:
            streak = 0
    return {
        "trades": n,
        "wins": len(wins),
        "win_rate_pct": round(100 * len(wins) / n, 2) if n else 0.0,
        "total_r_net": round(sum(t.r_net for t in xs), 4),
        "avg_r_net": round(sum(t.r_net for t in xs) / n, 4) if n else 0.0,
        "profit_factor": round(gross_profit / gross_loss, 4) if gross_loss else (None if not gross_profit else "inf"),
        "max_drawdown_r": round(max_dd, 4),
        "max_losing_streak": losing_streak,
    }


def replay(
    trades: list[Trade],
    quality_min: float = 66.0,
    adaptive_min_history: int = 5,
    adaptive_min_avg_r: float = 0.0,
) -> dict:
    """Compare baseline, quality-only, and walk-forward adaptive selection.

    Adaptive decision at signal time uses only already-closed trades for that
    symbol. Symbols with insufficient history pass (cold-start policy).
    Every closed row updates history after its own decision.
    """
    baseline: list[Trade] = []
    quality_only: list[Trade] = []
    quality_adaptive: list[Trade] = []
    history: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=50))
    decisions = []

    for t in trades:
        if not t.closed:
            continue
        baseline.append(t)
        q_ok = t.quality is not None and t.quality >= quality_min
        if q_ok:
            quality_only.append(t)

        prior = list(history[t.symbol])
        adaptive_ok = (
            len(prior) < adaptive_min_history
            or (sum(prior) / len(prior)) >= adaptive_min_avg_r
        )
        if q_ok and adaptive_ok:
            quality_adaptive.append(t)

        decisions.append({
            "signal_time": t.signal_time,
            "symbol": t.symbol,
            "direction": t.direction,
            "quality": t.quality,
            "quality_pass": q_ok,
            "prior_symbol_trades": len(prior),
            "prior_symbol_avg_r": round(sum(prior) / len(prior), 4) if prior else None,
            "adaptive_pass": adaptive_ok,
            "r_net": t.r_net,
        })
        # Update history only after deciding on this trade (no look-ahead).
        history[t.symbol].append(t.r_net)

    return {
        "settings": {
            "quality_min": quality_min,
            "adaptive_min_history": adaptive_min_history,
            "adaptive_min_avg_r": adaptive_min_avg_r,
            "adaptive_cold_start": "allow until minimum prior closed trades",
            "adaptive_history_window": 50,
        },
        "baseline": metrics(baseline),
        "quality_only": metrics(quality_only),
        "quality_adaptive": metrics(quality_adaptive),
        "walk_forward_decisions": decisions,
        "notes": [
            "Ledger replay only; it does not regenerate signals from OHLCV candles.",
            "Only closed/filled trades contribute to PnL metrics.",
            "Adaptive symbol decisions use prior closed trades only; no future outcomes are used.",
            "Cancelled/unfilled limit orders are excluded from PnL metrics.",
            "A positive result here is not proof of out-of-sample or live profitability.",
        ],
    }


def write_outputs(result: dict, output_dir: str | Path) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "quality_backtest_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "KCEX QUALITY / ADAPTIVE TRADE-LEDGER REPLAY",
        "=" * 48,
        "",
        f"Quality threshold: {result['settings']['quality_min']}",
        f"Adaptive history: {result['settings']['adaptive_min_history']} prior closed trades",
        f"Adaptive minimum prior average R: {result['settings']['adaptive_min_avg_r']}",
        "",
        f"{'Variant':<22} {'Trades':>7} {'Win%':>8} {'Total R':>10} {'Avg R':>9} {'PF':>8} {'Max DD':>9}",
        "-" * 78,
    ]
    for key, label in [
        ("baseline", "Baseline"),
        ("quality_only", "Quality only"),
        ("quality_adaptive", "Quality + Adaptive"),
    ]:
        m = result[key]
        pf = m["profit_factor"]
        pf_text = str(pf)
        lines.append(
            f"{label:<22} {m['trades']:>7} {m['win_rate_pct']:>7.2f}% "
            f"{m['total_r_net']:>10.4f} {m['avg_r_net']:>9.4f} {pf_text:>8} "
            f"{m['max_drawdown_r']:>9.4f}"
        )
    lines += ["", "IMPORTANT:", *[f"- {x}" for x in result["notes"]]]
    (out / "quality_backtest_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (out / "quality_backtest_decisions.csv").open("w", encoding="utf-8", newline="") as f:
        fields = list(result["walk_forward_decisions"][0]) if result["walk_forward_decisions"] else [
            "signal_time", "symbol", "direction", "quality", "quality_pass",
            "prior_symbol_trades", "prior_symbol_avg_r", "adaptive_pass", "r_net"
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result["walk_forward_decisions"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trades", required=True, help="Path to exported trades.csv")
    parser.add_argument("--out", default="backtest-output", help="Output directory")
    parser.add_argument("--quality-min", type=float, default=66.0)
    parser.add_argument("--adaptive-min-history", type=int, default=5)
    parser.add_argument("--adaptive-min-avg-r", type=float, default=0.0)
    args = parser.parse_args()
    if args.adaptive_min_history < 1:
        parser.error("--adaptive-min-history must be >= 1")
    result = replay(
        load_trades(args.trades),
        quality_min=args.quality_min,
        adaptive_min_history=args.adaptive_min_history,
        adaptive_min_avg_r=args.adaptive_min_avg_r,
    )
    write_outputs(result, args.out)
    print((Path(args.out) / "quality_backtest_report.txt").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
