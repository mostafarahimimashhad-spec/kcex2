import csv
import gzip
import sys
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis_engine import LONG, SHORT
from backtest_365d import CandleSeries
from counterfactual_audit import CounterfactualAudit


def make_series(n=290, start=1_700_000_000, overrides=None):
    overrides = overrides or {}
    rows = []
    for i in range(n):
        candle = {"time": float(start + i * 300), "open": 100.0, "high": 100.2,
                  "low": 99.8, "close": 100.0, "volume": 10.0,
                  "quote_volume": 1000.0}
        candle.update(overrides.get(i, {}))
        rows.append(candle)
    return CandleSeries.from_rows(rows)


class CounterfactualAuditTests(unittest.TestCase):
    def test_long_target_ladder_hits_tp3_with_expected_partial_r(self):
        start = 1_700_000_000
        data = make_series(overrides={
            1: {"high": 101.2, "low": 100.1, "close": 101.0},
            2: {"high": 102.2, "low": 100.1, "close": 102.0},
            3: {"high": 103.2, "low": 100.1, "close": 103.0},
        })
        with tempfile.TemporaryDirectory() as temp_dir:
            audit = CounterfactualAudit(temp_dir, {"X": data}, start, start + 289 * 300)
            result = audit._simulate_direction(data, 0, 100.0, 1.0, LONG)
            self.assertEqual(result[1]["result"], "TP3")
            self.assertEqual(result[1]["tp_hit"], 3)
            self.assertAlmostEqual(result[1]["gross_r"], 1.2666666667, places=5)
            audit.finalize()

    def test_only_one_partial_target_per_ohlc_candle(self):
        start = 1_700_000_000
        overrides = {1: {"high": 103.2, "low": 100.1, "close": 103.0}}
        # Later candles stay above entry, so the moved-to-BE stop is not hit.
        for i in range(2, 13):
            overrides[i] = {"high": 100.2, "low": 100.1, "close": 100.15}
        data = make_series(overrides=overrides)
        with tempfile.TemporaryDirectory() as temp_dir:
            audit = CounterfactualAudit(temp_dir, {"X": data}, start, start + 289 * 300)
            result = audit._simulate_direction(data, 0, 100.0, 1.0, LONG)
            self.assertEqual(result[1]["tp_hit"], 1)
            self.assertEqual(result[1]["result"], "OPEN_TP1")
            audit.finalize()

    def test_closed_trade_result_is_kept_even_if_later_horizon_has_gap(self):
        start = 1_700_000_000
        rows = make_series(n=30, overrides={
            1: {"high": 101.2, "low": 100.1, "close": 100.8},
            2: {"high": 100.2, "low": 99.9, "close": 100.0},
            3: {"high": 120.0, "low": 80.0, "close": 100.0},
        }).rows()
        rows.pop(5)
        data = CandleSeries.from_rows(rows)
        with tempfile.TemporaryDirectory() as temp_dir:
            audit = CounterfactualAudit(temp_dir, {"X": data}, start, start + 29 * 300)
            result = audit._simulate_direction(data, 0, 100.0, 1.0, LONG)
            self.assertEqual(result[1]["result"], "BE")
            self.assertEqual(result[1]["data_status"], "EXITED_BEFORE_DATA_GAP")
            self.assertAlmostEqual(result[1]["gross_r"], 0.4 / 1.5, places=6)
            # Extremes after the simulated position closed must not affect MFE.
            self.assertLess(result[1]["max_favorable_r"], 2.0)
            audit.finalize()

    def test_short_mfe_mae_use_correct_candle_extremes(self):
        start = 1_700_000_000
        data = make_series(overrides={1: {"high": 101.0, "low": 98.0, "close": 99.0}})
        with tempfile.TemporaryDirectory() as temp_dir:
            audit = CounterfactualAudit(temp_dir, {"X": data}, start, start + 289 * 300)
            result = audit._simulate_direction(data, 0, 100.0, 1.0, SHORT)
            self.assertAlmostEqual(result[1]["max_favorable_r"], 2.0 / 1.5, places=6)
            self.assertAlmostEqual(result[1]["max_adverse_r"], 1.0 / 1.5, places=6)
            audit.finalize()

    def test_ambiguous_first_bar_prefers_stop(self):
        start = 1_700_000_000
        data = make_series(overrides={1: {"high": 101.2, "low": 98.4, "close": 100.0}})
        with tempfile.TemporaryDirectory() as temp_dir:
            audit = CounterfactualAudit(temp_dir, {"X": data}, start, start + 289 * 300)
            result = audit._simulate_direction(data, 0, 100.0, 1.0, LONG)
            self.assertEqual(result[1]["result"], "SL")
            self.assertAlmostEqual(result[1]["gross_r"], -1.0)
            audit.finalize()

    def test_missing_candle_is_not_synthesized(self):
        start = 1_700_000_000
        rows = make_series(n=290).rows()
        rows.pop(5)
        data = CandleSeries.from_rows(rows)
        with tempfile.TemporaryDirectory() as temp_dir:
            audit = CounterfactualAudit(temp_dir, {"X": data}, start, start + 289 * 300)
            result = audit._simulate_direction(data, 0, 100.0, 1.0, SHORT)
            self.assertEqual(result[1]["data_status"], "DATA_GAP")
            audit.finalize()

    def test_record_writes_numeric_votes_and_both_directions(self):
        start = 1_700_000_000
        data = make_series()
        stamp = datetime.fromtimestamp(start + 300, timezone.utc).isoformat(timespec="seconds")
        row = {
            "evaluation_id": "X:1", "evaluation_time_utc": stamp, "symbol": "XUSDT",
            "turnover_usdt": 20_000_000, "price": 100.0, "accepted": False,
            "selected": False, "direction": "", "rejection_reason": "consensus_rejected",
            "detail": "", "weighted_long_pct": 48.0, "weighted_short_pct": 47.0,
            "trend_pct": "", "quality_score": "", "atr_15m": 1.0, "atr_pct": 1.0,
            "support_level": 99.0, "resistance_level": 102.0,
            "support_distance_atr": 1.0, "resistance_distance_atr": 2.0,
            "volume_ratio_20": 1.2, "indicator_votes": {"5m:ema_20_50": LONG, "15m:macd_line": SHORT},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            audit = CounterfactualAudit(temp_dir, {"XUSDT": data}, start, start + 289 * 300)
            audit.record(row, data, 0)
            summary = audit.finalize()
            self.assertEqual(summary["all_evaluations"], 1)
            self.assertEqual(summary["counterfactual_direction_rows"], 2)
            with gzip.open(Path(temp_dir) / "all_evaluations.csv.gz", "rt", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["vote_5m_ema_20_50"], "1")
            self.assertEqual(rows[0]["vote_15m_macd_line"], "-1")
            with gzip.open(Path(temp_dir) / "counterfactual_results.csv.gz", "rt", encoding="utf-8", newline="") as handle:
                cf_rows = list(csv.DictReader(handle))
            self.assertEqual({x["direction"] for x in cf_rows}, {LONG, SHORT})
            self.assertTrue((Path(temp_dir) / "indicator_edge_analysis.csv").exists())
            self.assertTrue((Path(temp_dir) / "indicator_stability.csv").exists())
            self.assertTrue((Path(temp_dir) / "indicator_symbol_analysis.csv").exists())
            self.assertTrue((Path(temp_dir) / "indicator_vote_counts.csv").exists())


if __name__ == "__main__":
    unittest.main()
