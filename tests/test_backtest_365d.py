import sys
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backtest_365d import CandleSeries, Replay, aggregate_ohlcv, parse_mexc_kline_payload


def sample_rows(n=24, start=1_699_999_200, step=300):
    rows = []
    for i in range(n):
        p = 100.0 + i
        rows.append({"time": float(start + i * step), "open": p, "high": p + 2,
                     "low": p - 1, "close": p + 1, "volume": 10.0,
                     "quote_volume": 1000.0 + i})
    return rows


class Backtest365Tests(unittest.TestCase):
    def test_parse_mexc_arrays_and_quote_amount(self):
        payload = {"success": True, "data": {
            "time": [1700000000, 1700000300], "open": [10, 11], "high": [12, 13],
            "low": [9, 10], "close": [11, 12], "vol": [5, 6], "amount": [55, 72]
        }}
        rows = parse_mexc_kline_payload(payload)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["quote_volume"], 72)
        self.assertEqual(rows[0]["time"], 1700000000.0)

    def test_parse_uses_quote_volume_estimate_when_amount_missing(self):
        payload = {"success": True, "data": {
            "time": [1700000000], "open": [10], "high": [12],
            "low": [9], "close": [11], "vol": [5]
        }}
        row = parse_mexc_kline_payload(payload)[0]
        self.assertEqual(row["quote_volume"], 55)

    def test_aggregate_15m_requires_three_contiguous_candles(self):
        rows = sample_rows(6)
        series = CandleSeries.from_rows(rows)
        aggregated = aggregate_ohlcv(series, 3)
        self.assertEqual(len(aggregated), 2)
        self.assertEqual(aggregated.highs[0], 104.0)
        self.assertEqual(aggregated.lows[0], 99.0)
        self.assertEqual(aggregated.volumes[0], 30.0)
        self.assertEqual(aggregated.quote_volumes[0], 3003.0)

    def test_aggregation_drops_incomplete_or_gapped_group(self):
        rows = sample_rows(6)
        del rows[1]
        series = CandleSeries.from_rows(rows)
        aggregated = aggregate_ohlcv(series, 3)
        self.assertEqual(len(aggregated), 1)
        self.assertEqual(aggregated.times[0], rows[3]["time"] // 900 * 900)

    def test_columnar_rows_round_trip(self):
        original = sample_rows(4)
        restored = CandleSeries.from_rows(original).rows()
        self.assertEqual(len(restored), 4)
        self.assertEqual(restored[-1]["close"], original[-1]["close"])

    def test_open_and_pending_records_survive_beyond_two_hours(self):
        start = 1_700_000_000
        start -= start % 300
        rows = [{"time": float(start + i * 300), "open": 100.0, "high": 100.1,
                 "low": 99.9, "close": 100.0, "volume": 10.0,
                 "quote_volume": 1000.0} for i in range(50)]
        series = CandleSeries.from_rows(rows)
        replay = Replay({"ETHUSDT": series}, start, start + 49 * 300, scan_bars=3)
        base_record = {"symbol": "ETHUSDT", "direction": "LONG", "entry_type": "LIMIT",
                       "entry": 99.0, "sl": 98.0, "tp1": 102.0, "tp2": 103.6,
                       "tp3": 105.2, "created_at": start}
        pending = {"record": dict(base_record), "risk": {"entry": 99.0, "sl": 98.0,
                    "tp1": 102.0}, "created_at": start, "status": "pending", "sig": None}
        open_record = dict(base_record, entry_type="MARKET", entry=100.0, sl=98.0,
                           signal_time="2023-11-14 00:00")
        open_sig = {"symbol": "ETHUSDT", "direction": "LONG", "entry": 100.0, "sl": 98.0,
                    "sl_initial": 98.0, "tp1": 102.0, "tp2": 103.6, "tp3": 105.2,
                    "status": "open", "tp_hit": 0, "created_at": start,
                    "activated_at": start, "checked_until": start}
        opened = {"record": open_record, "risk": {"entry": 100.0, "sl": 98.0,
                  "tp1": 102.0}, "created_at": start, "status": "open", "sig": open_sig}
        replay.active = [pending, opened]
        candle_time = start + 40 * 300  # more than 3 hours later
        replay._advance(candle_time + 300, candle_time)
        self.assertIn(pending, replay.active)
        self.assertIn(opened, replay.active)
        self.assertEqual(pending["status"], "pending")
        self.assertEqual(opened["status"], "open")
        self.assertEqual(replay.completed, [])

    def test_replay_streams_rejected_evaluations_to_counterfactual_audit(self):
        import tempfile
        from datetime import datetime, timezone
        from unittest.mock import patch
        from counterfactual_audit import CounterfactualAudit

        start = 1_700_000_000
        start -= start % 300
        rows = []
        for i in range(17 * 288):
            price = 100.0 + i * 0.0001
            rows.append({"time": float(start + i * 300), "open": price,
                         "high": price + 0.1, "low": price - 0.1,
                         "close": price, "volume": 1000.0,
                         "quote_volume": 100000.0})
        series = CandleSeries.from_rows(rows)
        test_start = start + 15 * 86400
        test_end = test_start + 86400

        def rejected(*args, **kwargs):
            callback = kwargs.get("evaluation_callback")
            now = float(kwargs.get("now") or test_start)
            if callback:
                callback({
                    "evaluation_id": f"ETHUSDT:{int(now * 1000)}",
                    "evaluation_time_utc": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"),
                    "symbol": "ETHUSDT", "turnover_usdt": 28_800_000.0,
                    "price": 101.0, "accepted": False, "selected": False,
                    "direction": "", "rejection_reason": "consensus_rejected", "detail": "",
                    "weighted_long_pct": 48.0, "weighted_short_pct": 47.0,
                    "quality_score": "", "atr_15m": 0.2, "atr_pct": 0.2,
                    "indicator_votes": {"5m:ema_20_50": "LONG"},
                })
            return None, "consensus_rejected", ""

        with tempfile.TemporaryDirectory() as temp_dir:
            audit = CounterfactualAudit(temp_dir, {"ETHUSDT": series}, test_start, test_end)
            replay = Replay({"ETHUSDT": series}, test_start, test_end, scan_bars=3, audit=audit)
            with patch("backtest_365d.evaluate_symbol", side_effect=rejected):
                summary = replay.run()
            audit_summary = audit.finalize()
            summary.update(audit_summary)
            self.assertGreater(summary["all_eligible_evaluations"], 0)
            self.assertEqual(summary["all_eligible_evaluations"], summary["symbol_evaluations"])
            self.assertEqual(summary["counterfactual_direction_rows"], 2 * summary["all_eligible_evaluations"])
            self.assertTrue((Path(temp_dir) / "all_evaluations.csv.gz").exists())
            self.assertTrue((Path(temp_dir) / "counterfactual_results.csv.gz").exists())

    def test_replay_runs_scans_using_completed_ohlcv_windows(self):
        start = 1_700_000_000
        start -= start % 300
        rows = []
        for i in range(16 * 288):
            price = 100.0 + i * 0.001
            rows.append({"time": float(start + i * 300), "open": price,
                         "high": price + 0.2, "low": price - 0.2,
                         "close": price + 0.05, "volume": 1000.0,
                         "quote_volume": 100000.0})
        series = CandleSeries.from_rows(rows)
        test_start = start + 15 * 86400
        test_end = test_start + 86400
        with patch("backtest_365d.evaluate_symbol", return_value=(None, "unit_reject", "")):
            replay = Replay({"ETHUSDT": series}, test_start, test_end, scan_bars=3)
            summary = replay.run()
        self.assertGreater(summary["scans"], 0)
        self.assertGreater(summary["symbol_evaluations"], 0)
        self.assertEqual(summary["rejection_counts"]["unit_reject"], summary["symbol_evaluations"])


if __name__ == "__main__":
    unittest.main()
