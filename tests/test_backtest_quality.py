import csv
import tempfile
import unittest
from pathlib import Path

from backtest_quality import Trade, load_trades, metrics, replay, write_outputs


class BacktestQualityTests(unittest.TestCase):
    def make_trade(self, time, symbol, r, quality=80, status="closed", direction="LONG"):
        return Trade(
            signal_time=time, symbol=symbol, direction=direction, status=status,
            r_net=r, quality=quality, trend_pct=75, support_agree=70,
        )

    def test_quality_filter_keeps_only_threshold_passes(self):
        rows = [
            self.make_trade("2026-01-01 00:00", "AAA", 1.0, 70),
            self.make_trade("2026-01-01 00:15", "BBB", -1.0, 60),
        ]
        result = replay(rows, quality_min=66)
        self.assertEqual(result["baseline"]["trades"], 2)
        self.assertEqual(result["quality_only"]["trades"], 1)
        self.assertEqual(result["quality_adaptive"]["trades"], 1)

    def test_adaptive_filter_uses_only_prior_trades(self):
        rows = [
            self.make_trade("2026-01-01 00:00", "BAD", -1.0, 90),
            self.make_trade("2026-01-01 00:15", "BAD", -1.0, 90),
            self.make_trade("2026-01-01 00:30", "BAD", -1.0, 90),
            self.make_trade("2026-01-01 00:45", "BAD", -1.0, 90),
            self.make_trade("2026-01-01 01:00", "BAD", -1.0, 90),
            self.make_trade("2026-01-01 01:15", "BAD", 2.0, 90),
        ]
        result = replay(rows, quality_min=66, adaptive_min_history=5, adaptive_min_avg_r=0)
        decisions = result["walk_forward_decisions"]
        self.assertTrue(all(x["adaptive_pass"] for x in decisions[:5]))
        self.assertFalse(decisions[5]["adaptive_pass"])
        self.assertEqual(result["quality_only"]["trades"], 6)
        self.assertEqual(result["quality_adaptive"]["trades"], 5)

    def test_unfilled_orders_are_excluded_from_pnl(self):
        rows = [
            self.make_trade("2026-01-01 00:00", "AAA", 1.0),
            self.make_trade("2026-01-01 00:15", "BBB", -5.0, status="cancelled"),
        ]
        result = replay(rows)
        self.assertEqual(result["baseline"]["trades"], 1)
        self.assertEqual(result["baseline"]["total_r_net"], 1.0)

    def test_load_trades_csv(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "trades.csv"
            with p.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=[
                    "signal_time", "symbol", "direction", "status", "r_net",
                    "quality", "trend_pct", "support_agree", "entry_type"
                ])
                w.writeheader()
                w.writerow({
                    "signal_time": "2026-01-01 00:00", "symbol": "aaa",
                    "direction": "long", "status": "closed", "r_net": "0.5",
                    "quality": "75", "trend_pct": "70", "support_agree": "80",
                    "entry_type": "LIMIT"
                })
            rows = load_trades(p)
            self.assertEqual(rows[0].symbol, "AAA")
            self.assertEqual(rows[0].direction, "LONG")
            self.assertEqual(rows[0].r_net, 0.5)

    def test_outputs_are_written(self):
        rows = [self.make_trade("2026-01-01 00:00", "AAA", 0.5)]
        result = replay(rows)
        with tempfile.TemporaryDirectory() as td:
            write_outputs(result, td)
            self.assertTrue((Path(td) / "quality_backtest_report.json").exists())
            self.assertTrue((Path(td) / "quality_backtest_report.txt").exists())
            self.assertTrue((Path(td) / "quality_backtest_decisions.csv").exists())


if __name__ == "__main__":
    unittest.main()
