#!/usr/bin/env python3
"""Compare five weighted-vote variants using the existing historical replay.

This is an isolated research runner. It does not modify bot.py or live signal rules.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

import bot
import backtest_3m

ROOT = Path(__file__).resolve().parent
OUT = Path(os.getenv("WEIGHT_SWEEP_OUT", "weight_sweep_results"))
OUT.mkdir(parents=True, exist_ok=True)

# The keys must match bot.STRATEGIES exactly.
WEIGHT_SETS = {
    "baseline_equal": {
        "EMA_12_26_D": 25, "ADX_25_DI_D": 25,
        "GOLDEN_DEATH_50_200_4H": 25, "TRIPLE_EMA_10_20_50_4H": 25,
    },
    "A_daily_heavy": {
        "EMA_12_26_D": 35, "ADX_25_DI_D": 35,
        "GOLDEN_DEATH_50_200_4H": 15, "TRIPLE_EMA_10_20_50_4H": 15,
    },
    "B_ema_daily_heavy": {
        "EMA_12_26_D": 40, "ADX_25_DI_D": 30,
        "GOLDEN_DEATH_50_200_4H": 15, "TRIPLE_EMA_10_20_50_4H": 15,
    },
    "C_4h_heavy": {
        "EMA_12_26_D": 15, "ADX_25_DI_D": 15,
        "GOLDEN_DEATH_50_200_4H": 30, "TRIPLE_EMA_10_20_50_4H": 40,
    },
    "D_balanced": {
        "EMA_12_26_D": 30, "ADX_25_DI_D": 25,
        "GOLDEN_DEATH_50_200_4H": 20, "TRIPLE_EMA_10_20_50_4H": 25,
    },
}

# Match the current bot's old 3-of-4 rule; when volume confirms, match 2-of-4.
MIN_VOTE_PCT = float(os.getenv("WEIGHT_MIN_VOTE_PCT", "75"))
MIN_VOTE_WITH_VOLUME_PCT = float(os.getenv("WEIGHT_MIN_VOTE_WITH_VOLUME_PCT", "50"))

def make_weighted_filter(weights):
    total = sum(weights.values())
    normalized = {k: 100.0 * v / total for k, v in weights.items()}

    def weighted_filter(signals, votes, min_agree=None, volume_vote=0,
                        min_agree_with_volume=None):
        long_score = sum(normalized[k] for k in bot.STRATEGIES
                         if votes.get(k, 0) == 1)
        short_score = sum(normalized[k] for k in bot.STRATEGIES
                          if votes.get(k, 0) == -1)
        if abs(long_score - short_score) < 1e-10:
            return []
        direction = "LONG" if long_score > short_score else "SHORT"
        threshold = MIN_VOTE_PCT
        if volume_vote == (1 if direction == "LONG" else -1):
            threshold = min(threshold, MIN_VOTE_WITH_VOLUME_PCT)
        if max(long_score, short_score) + 1e-10 < threshold:
            return []
        return [s for s in signals if s.get("direction") == direction]
    return weighted_filter

def stats_for(path: Path):
    csv = path / "trades.csv"
    if not csv.exists():
        return {"trades": 0, "win_pct": None, "avg_r": None, "total_r": 0,
                "profit_factor": None, "max_drawdown_r": None}
    df = pd.read_csv(csv)
    if "in_window" in df:
        df = df[df["in_window"].astype(str).str.lower().isin(["true", "1"])]
    if "end_kind" in df:
        df = df[df["end_kind"] != "OPEN_AT_END"]
    if "r_bot" not in df or df.empty:
        return {"trades": 0, "win_pct": None, "avg_r": None, "total_r": 0,
                "profit_factor": None, "max_drawdown_r": None}
    r = pd.to_numeric(df["r_bot"], errors="coerce").dropna()
    if r.empty:
        return {"trades": 0, "win_pct": None, "avg_r": None, "total_r": 0,
                "profit_factor": None, "max_drawdown_r": None}
    if "end_time" in df:
        order = pd.to_datetime(df.loc[r.index, "end_time"], errors="coerce")
        r = r.loc[order.sort_values(kind="stable").index]
    gains = float(r[r > 0].sum())
    losses = float(-r[r < 0].sum())
    curve = np.r_[0.0, r.cumsum().to_numpy()]
    dd = float((np.maximum.accumulate(curve) - curve).max())
    return {
        "trades": int(len(r)),
        "win_pct": round(100 * float((r > 0).mean()), 2),
        "avg_r": round(float(r.mean()), 5),
        "total_r": round(float(r.sum()), 3),
        "profit_factor": round(gains / losses, 4) if losses > 0 else None,
        "max_drawdown_r": round(dd, 3),
    }

def main():
    required = set(bot.STRATEGIES)
    for name, weights in WEIGHT_SETS.items():
        if set(weights) != required:
            raise RuntimeError(f"{name}: weights do not match bot.STRATEGIES")
        print(f"\n===== {name}: {weights} =====", flush=True)
        bot.filter_by_vote_majority = make_weighted_filter(weights)
        run_dir = OUT / name
        run_dir.mkdir(parents=True, exist_ok=True)
        backtest_3m.BT_OUT_DIR = run_dir
        # The backtest's historical candle cache is shared, so the first run
        # downloads candles and later variants replay the same cached data.
        with contextlib.redirect_stdout(io.StringIO()):
            backtest_3m.main()
        result = stats_for(run_dir)
        result["weights"] = weights
        result["name"] = name
        (run_dir / "weighted_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False), flush=True)

    results = [json.loads((OUT / n / "weighted_summary.json").read_text(encoding="utf-8"))
               for n in WEIGHT_SETS]
    # Ranking rewards expectancy and PF while penalizing drawdown.
    # It is a sorting aid, not a claim of statistical significance.
    valid = [x for x in results if x["trades"] >= int(os.getenv("WEIGHT_MIN_TRADES", "100"))
             and x["avg_r"] is not None and x["profit_factor"] is not None]
    valid.sort(key=lambda x: (
        x["avg_r"] > 0,
        x["avg_r"],
        x["profit_factor"],
        -(x["max_drawdown_r"] or 0)
    ), reverse=True)
    for rank, item in enumerate(valid, 1):
        item["rank"] = rank
    summary = {
        "days": os.getenv("BT_DAYS", "365"),
        "end_date": os.getenv("BT_END", ""),
        "symbols_source": "same symbols and same historical replay settings for every variant",
        "threshold_without_volume_pct": MIN_VOTE_PCT,
        "threshold_with_volume_pct": MIN_VOTE_WITH_VOLUME_PCT,
        "minimum_trades_for_ranking": int(os.getenv("WEIGHT_MIN_TRADES", "100")),
        "ranking": valid,
        "all_results": results,
        "warning": "No fees/slippage/funding in the inherited backtest. Selecting the best of several variants can overfit; validate the winner on a later unseen period.",
    }
    (OUT / "WEIGHT_SWEEP_SUMMARY.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        f"# مقایسه وزن رأی‌ها — {summary['days']} روز",
        "",
        "| رتبه | ترکیب | تعداد معامله | برد٪ | میانگین R | جمع R | PF | افت بیشینه R |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    rank_map = {x["name"]: x["rank"] for x in valid}
    for x in results:
        lines.append(
            f"| {rank_map.get(x['name'], '—')} | {x['name']} | {x['trades']} | "
            f"{x['win_pct'] if x['win_pct'] is not None else '—'} | "
            f"{x['avg_r'] if x['avg_r'] is not None else '—'} | {x['total_r']} | "
            f"{x['profit_factor'] if x['profit_factor'] is not None else '—'} | "
            f"{x['max_drawdown_r'] if x['max_drawdown_r'] is not None else '—'} |"
        )
    lines += [
        "",
        "رتبه‌بندی فقط وقتی انجام می‌شود که تعداد معاملات به حداقل تعیین‌شده برسد.",
        "هزینه معاملات و فاندینگ در بک‌تست اصلی صفر است؛ نتیجه برای اجرای واقعی خوش‌بینانه است.",
        "بهترین ترکیب باید روی بازه زمانی جداگانه و دیده‌نشده دوباره اعتبارسنجی شود.",
    ]
    (OUT / "REPORT_WEIGHT_SWEEP_FA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)

if __name__ == "__main__":
    main()
