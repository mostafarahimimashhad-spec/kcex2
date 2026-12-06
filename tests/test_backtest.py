import os
import random
import tempfile
import time
import unittest
from unittest.mock import patch

import config
from analysis_engine import LONG, SHORT
from backtest import run_backtest, format_report


class FakeHistoryClient:
    """Synthetic regime-switching market so the replay has something to trade."""

    def __init__(self, n=8, seed=3):
        self.n = n
        self.rng = random.Random(seed)
        self.cache = {}

    def get_contracts(self):
        rows = [{"symbol": f"C{i}_USDT", "quoteCoin": "USDT", "settleCoin": "USDT", "state": 0} for i in range(self.n)]
        rows.append({"symbol": "BTC_USDT", "quoteCoin": "USDT", "settleCoin": "USDT", "state": 0})
        return rows

    def get_tickers(self):
        rows = [{"symbol": f"C{i}_USDT", "lastPrice": "100", "riseFallRate": "0.01", "amount24": str(5e7 - i * 1e6)} for i in range(self.n)]
        rows.append({"symbol": "BTC_USDT", "lastPrice": "100", "riseFallRate": "0.01", "amount24": "9e9"})
        return rows

    def get_klines_range(self, symbol, interval, start, end):
        step = {"Min5": 300, "Min15": 900, "Min60": 3600}[interval]
        key = (symbol, interval)
        if key not in self.cache:
            rows, price, drift = [], 100.0, 0.0
            t = start - start % step
            while t + step <= end:
                if self.rng.random() < 0.02:
                    drift = self.rng.choice([-0.0015, 0.0, 0.0015, 0.003])
                o = price
                price *= 1 + self.rng.gauss(drift, 0.004 * (step / 300) ** 0.5)
                rows.append({"time": float(t), "open": o, "high": max(o, price) * 1.001,
                             "low": min(o, price) * 0.999, "close": price,
                             "volume": 100 * (1 + abs(self.rng.gauss(0, 0.7)))})
                t += step
            self.cache[key] = rows
        return [r for r in self.cache[key] if start <= r["time"] <= end]


def stub_evaluate(symbol, ticker, c5, c15, c1h, flow, oi_change, block_long=False, block_short=False, precheck=None, **kwargs):
    """Deterministic stand-in for the pipeline: emits a signal now and then."""
    from analysis_engine import make_risk_levels
    key = int(c5[-1]["time"] // 300) + sum(map(ord, symbol))
    if key % 9 != 0:
        return None, "composite_rejected", ""
    direction = LONG if (key // 9) % 2 == 0 else SHORT
    if precheck and precheck(direction):
        return None, "cooldown_suppressed", ""
    entry = c5[-1]["close"]
    risk = make_risk_levels(direction, entry, entry * 0.01, 0.0, float("inf"))
    if not risk:
        return None, "early_rejected", ""
    return {"symbol": symbol, "direction": direction, "ticker": ticker, "risk": risk, "triggers": ["break_5m"],
            "master_vote": {"consensus_pct": 60.0}, "quality_score": 50.0, "decision": {"confidence": 60.0}}, None, ""


class BacktestTests(unittest.TestCase):
    def test_real_pipeline_replay_runs_without_errors(self):
        with tempfile.TemporaryDirectory() as out, patch.object(config, "FETCH_WORKERS", 2):
            report = run_backtest(FakeHistoryClient(n=4), days=4, n_symbols=4, step_min=30, out_dir=out)
        self.assertEqual(report["rejects"].get("errors", 0), 0)
        self.assertIn("بک‌تست", format_report(report))

    def test_backtest_only_quality_floor_rejects_weak_candidates(self):
        with tempfile.TemporaryDirectory() as out, patch.object(config, "FETCH_WORKERS", 2), \
             patch("backtest.evaluate_symbol", side_effect=stub_evaluate):
            report = run_backtest(
                FakeHistoryClient(n=6), days=6, n_symbols=6, step_min=30,
                out_dir=out, min_quality_score=60.0,
            )
        self.assertEqual(report["signals"], 0)
        self.assertGreater(report["rejects"].get("quality_floor_rejected", 0), 0)
        self.assertEqual(report["min_quality_score"], 60.0)

    def test_trade_accounting_is_consistent(self):
        import csv
        with tempfile.TemporaryDirectory() as out, patch.object(config, "FETCH_WORKERS", 2), \
             patch("backtest.evaluate_symbol", side_effect=stub_evaluate):
            report = run_backtest(FakeHistoryClient(n=6), days=6, n_symbols=6, step_min=30, out_dir=out)
            with open(os.path.join(out, "backtest_trades.csv"), encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertGreater(report["signals"], 10)
        self.assertEqual(len(rows), report["signals"])
        positive = sum(1 for r in rows if int(r["tp_hit"]) >= 1)
        negative = sum(1 for r in rows if r["result"] == "SL" and int(r["tp_hit"]) == 0)
        flat = sum(1 for r in rows if r["result"] == "EXPIRED" and int(r["tp_hit"]) == 0)
        self.assertEqual(positive, report["positive_tp1_plus"])
        self.assertEqual(negative, report["negative_sl"])
        self.assertEqual(positive + negative + flat, report["signals"])
        for r in rows:
            if r["result"] == "SL" and int(r["tp_hit"]) == 0:
                self.assertAlmostEqual(float(r["gross_r"]), -1.0, places=2)
                self.assertLess(float(r["net_r"]), -1.0)  # costs make a loss slightly worse
            if r["result"] == "TP":
                self.assertAlmostEqual(float(r["gross_r"]), config.TARGET_RR, places=2)
        self.assertLessEqual(report["max_drawdown_r"], report["signals"] * 1.5)


if __name__ == "__main__":
    unittest.main()
