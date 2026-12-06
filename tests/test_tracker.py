import unittest
from unittest.mock import patch

import config
import tracker
from analysis_engine import LONG, SHORT


def sig(direction=LONG):
    risk = {"entry": 100.0, "sl": 98.0, "tp1": 102.0, "tp2": 103.6, "tp3": 105.2} if direction == LONG else \
           {"entry": 100.0, "sl": 102.0, "tp1": 98.0, "tp2": 96.4, "tp3": 94.8}
    state = {}
    key = tracker.add_tracked(state, "TESTUSDT", "TEST_USDT", direction, risk)
    record = state["tracked_signals"][key]
    record["checked_until"] = 0.0
    return record


def candle(t, low, high):
    return {"time": float(t), "open": low, "high": high, "low": low, "close": high, "volume": 1.0}


class TrackerTests(unittest.TestCase):
    def test_long_tp1_then_tp2_then_tp3_in_order(self):
        s = sig(LONG)
        events = tracker.evaluate(s, [candle(60, 100, 102.1), candle(120, 101, 103.7), candle(180, 102, 105.3)], 1000.0)
        self.assertEqual([e[0] for e in events], ["TP1", "TP2", "TP3"])
        self.assertEqual(s["status"], "closed")
        self.assertEqual(s["result"], "TP3")

    def test_stop_loss_is_reported_for_long(self):
        s = sig(LONG)
        events = tracker.evaluate(s, [candle(60, 97.9, 100.5)], 1000.0)
        self.assertEqual([e[0] for e in events], ["SL"])
        self.assertEqual(s["status"], "closed")

    def test_short_targets_and_stop(self):
        s = sig(SHORT)
        self.assertEqual([e[0] for e in tracker.evaluate(s, [candle(60, 97.9, 100.0)], 1000.0)], ["TP1"])
        s2 = sig(SHORT)
        self.assertEqual([e[0] for e in tracker.evaluate(s2, [candle(60, 99.0, 102.1)], 1000.0)], ["SL"])

    def test_same_candle_with_stop_and_target_counts_as_stop_first(self):
        s = sig(LONG)
        events = tracker.evaluate(s, [candle(60, 97.0, 103.0)], 1000.0)
        self.assertEqual([e[0] for e in events], ["SL"])

    def test_stop_moves_to_breakeven_after_tp1_and_reports_be(self):
        s = sig(LONG)
        with patch.object(config, "TRACK_MOVE_SL_TO_BE_AFTER_TP1", True):
            first = tracker.evaluate(s, [candle(60, 99.5, 102.2)], 1000.0)
            self.assertEqual([e[0] for e in first], ["TP1"])
            self.assertEqual(s["sl"], 100.0)
            # The very candle that produced TP1 cannot trigger the new break-even stop.
            self.assertEqual(s["status"], "open")
            second = tracker.evaluate(s, [candle(1000, 99.9, 101.0)], 2000.0)
            self.assertEqual([e[0] for e in second], ["BE"])
            self.assertEqual(s["result"], "BE")

    def test_nothing_happens_inside_the_range(self):
        s = sig(LONG)
        self.assertEqual(tracker.evaluate(s, [candle(60, 99.0, 101.0)], 1000.0), [])
        self.assertEqual(s["status"], "open")

    def test_check_tracked_sends_one_message_per_event_and_closes(self):
        state = {}
        risk = {"entry": 100.0, "sl": 98.0, "tp1": 102.0, "tp2": 103.6, "tp3": 105.2}
        tracker.add_tracked(state, "TESTUSDT", "TEST_USDT", LONG, risk)

        class Client:
            def get_klines(self, symbol, interval, limit):
                import time as _t
                now = _t.time()
                return [candle(now - 30, 99.0, 105.5)]

        sent = []
        with patch("tracker.time.sleep", return_value=None):
            count = tracker.check_tracked(state, Client(), {}, sent.append)
        self.assertEqual(count, 3)
        self.assertEqual(len(sent), 3)
        self.assertIn("TP1", sent[0])
        self.assertEqual(tracker.open_signals(state), {})
        self.assertEqual(state["stats"]["tp1"], 1)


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
