import os
import tempfile
import time
import unittest
from unittest.mock import patch

import config
import signal_log
import tracker
from analysis_engine import LONG, SHORT, make_risk_levels
from entry_planner import trade_cost_ratio
from state_manager import (
    _merge_state, lock_symbol_after_sl, symbol_sl_locked, trading_paused,
)


class CostAndStopTests(unittest.TestCase):
    def test_wide_spread_with_small_stop_is_too_expensive(self):
        ticker = {"bid": 99.9, "ask": 100.1}
        spread, ratio = trade_cost_ratio(ticker, {"risk_pct": 0.5})
        self.assertAlmostEqual(spread, 0.2, places=3)
        self.assertGreater(ratio, config.MAX_COST_RISK_RATIO)

    def test_tight_spread_and_normal_stop_is_acceptable(self):
        _, ratio = trade_cost_ratio({"bid": 99.99, "ask": 100.01}, {"risk_pct": 1.0})
        self.assertLess(ratio, config.MAX_COST_RISK_RATIO)

    def test_minimum_stop_percent_is_enforced(self):
        risk = make_risk_levels(LONG, 100.0, 0.2, 0.0, float("inf"))
        # ATR is tiny -> stop would be < MIN_STOP_PCT and exceed the ATR cap -> rejected
        self.assertIsNone(risk)
        risk = make_risk_levels(LONG, 100.0, 0.5, 0.0, float("inf"))
        self.assertIsNotNone(risk)
        self.assertGreaterEqual(risk["risk_pct"], config.MIN_STOP_PCT - 1e-9)


class LossProtectionTests(unittest.TestCase):
    def test_symbol_lock_after_stop_loss(self):
        state = {}
        self.assertFalse(symbol_sl_locked(state, "ABCUSDT"))
        lock_symbol_after_sl(state, "ABC_USDT")
        self.assertTrue(symbol_sl_locked(state, "ABCUSDT"))

    def test_lock_merge_keeps_latest(self):
        merged = _merge_state({"sl_lock": {"A": 10.0}, "pause_until": 5.0}, {"sl_lock": {"A": 20.0, "B": 1.0}, "pause_until": 9.0})
        self.assertEqual(merged["sl_lock"], {"A": 20.0, "B": 1.0})
        self.assertEqual(merged["pause_until"], 9.0)

    def test_four_stops_in_a_row_pause_signals(self):
        state = {}
        risk = {"entry": 100.0, "sl": 98.0, "tp1": 102.0, "tp2": 103.6, "tp3": 105.2}
        for i in range(4):
            tracker.add_tracked(state, f"S{i}USDT", f"S{i}_USDT", LONG, risk)

        class Client:
            def get_klines(self, symbol, interval, limit):
                return [{"time": time.time() - 30, "open": 99, "high": 100, "low": 97.5, "close": 98, "volume": 1.0}]

        sent = []
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(config, "SIGNAL_LOG_FILE", os.path.join(folder, "log.csv")), \
             patch("tracker.time.sleep", return_value=None):
            tracker.check_tracked(state, Client(), {}, sent.append)
        self.assertTrue(trading_paused(state))
        # Default: only SL/TP messages are sent, no pause notice.
        self.assertFalse(any("توقف موقت" in m for m in sent))
        self.assertEqual(len(sent), 4)
        self.assertTrue(all("حد ضرر" in m for m in sent))
        self.assertEqual(state["loss_streak"], 0)

    def test_win_resets_loss_streak(self):
        state = {"loss_streak": 3}
        risk = {"entry": 100.0, "sl": 98.0, "tp1": 102.0, "tp2": 103.6, "tp3": 105.2}
        tracker.add_tracked(state, "WINUSDT", "WIN_USDT", LONG, risk)

        class Client:
            def get_klines(self, symbol, interval, limit):
                return [{"time": time.time() - 30, "open": 100, "high": 102.5, "low": 100, "close": 102, "volume": 1.0}]

        with tempfile.TemporaryDirectory() as folder, \
             patch.object(config, "SIGNAL_LOG_FILE", os.path.join(folder, "log.csv")), \
             patch("tracker.time.sleep", return_value=None):
            tracker.check_tracked(state, Client(), {}, lambda m: None)
        self.assertEqual(state["loss_streak"], 0)
        self.assertFalse(trading_paused(state))


class SignalLogTests(unittest.TestCase):
    def test_open_close_cycle_and_r_multiple(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(config, "SIGNAL_LOG_FILE", os.path.join(folder, "log.csv")):
            signal_log.add_open({"id": "A", "symbol": "AUSDT", "direction": "LONG", "entry": 100})
            signal_log.add_open({"id": "A", "symbol": "AUSDT", "direction": "LONG", "entry": 100})  # no dup
            self.assertEqual(len(signal_log.read_rows()), 1)
            sig = {"entry": 100.0, "sl_initial": 98.0, "sl": 98.0, "direction": LONG, "tp3": 105.2,
                   "result": "TP3", "tp_hit": 3, "symbol": "AUSDT"}
            tracker.finalize_close("A", sig, 105.2)
            row = signal_log.read_rows()[0]
            self.assertEqual(row["result"], "TP3")
            self.assertAlmostEqual(float(row["r_multiple"]), 2.6, places=2)
            summary = signal_log.summary()
            self.assertEqual(summary["closed"], 1)
            self.assertEqual(summary["win_rate"], 1.0)

    def test_short_stop_is_minus_one_r_and_expiry_uses_price(self):
        sig = {"entry": 100.0, "sl_initial": 102.0, "sl": 102.0, "direction": SHORT, "tp3": 94.8}
        self.assertEqual(tracker.r_multiple(sig, "SL", 102.0), -1.0)
        self.assertAlmostEqual(tracker.r_multiple(sig, "EXPIRED", 99.0), 0.5)

    def test_merge_prefers_rows_with_result(self):
        remote = [{"id": "A", "result": ""}, {"id": "B", "result": "SL"}]
        scanned = [{"id": "A", "result": "TP3"}, {"id": "C", "result": ""}]
        merged = {r["id"]: r for r in signal_log.merge_rows(remote, scanned)}
        self.assertEqual(merged["A"]["result"], "TP3")
        self.assertEqual(merged["B"]["result"], "SL")
        self.assertIn("C", merged)


_SAVED = {}


def setUpModule():
    """These tests cover the legacy multi-target behaviour and the raw pipeline."""
    import config as _config
    _SAVED["single"] = _config.SINGLE_TARGET_MODE
    _SAVED["trend"] = _config.TREND_GATES_ENABLED
    _config.SINGLE_TARGET_MODE = False
    _config.TREND_GATES_ENABLED = False


def tearDownModule():
    import config as _config
    _config.SINGLE_TARGET_MODE = _SAVED["single"]
    _config.TREND_GATES_ENABLED = _SAVED["trend"]



if __name__ == "__main__":
    unittest.main()
