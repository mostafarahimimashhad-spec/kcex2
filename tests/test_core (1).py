"""Basic regression tests. Run: python -m unittest discover -s tests -v"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from analysis_engine import LONG, SHORT, make_risk_levels
from entry_planner import early_triggers
from tracker import evaluate


def candles(n, price=100.0, step=300, start=1_700_000_000, rng=0.2):
    out = []
    for i in range(n):
        out.append({"time": start + i * step, "open": price, "high": price + rng,
                    "low": price - rng, "close": price, "volume": 100.0})
    return out


class RiskTests(unittest.TestCase):
    def test_long_stop_at_least_min_atr(self):
        r = make_risk_levels(LONG, 100.0, 1.0, 99.9, 120.0)
        self.assertIsNotNone(r)
        self.assertGreaterEqual((100.0 - r["sl"]) / 1.0, config.MIN_STOP_ATR_MULT - 1e-9)
        self.assertLess(r["sl"], 100.0)
        self.assertGreater(r["tp1"], 100.0)

    def test_short_stop_at_least_min_atr(self):
        r = make_risk_levels(SHORT, 100.0, 1.0, 80.0, 100.1)
        self.assertIsNotNone(r)
        self.assertGreaterEqual((r["sl"] - 100.0) / 1.0, config.MIN_STOP_ATR_MULT - 1e-9)
        self.assertLess(r["tp1"], 100.0)

    def test_target_is_configured_rr(self):
        r = make_risk_levels(LONG, 100.0, 1.0, 98.0, 150.0)
        risk = 100.0 - r["sl"]
        self.assertAlmostEqual((r["tp1"] - 100.0) / risk, config.TARGET_RR, places=6)

    def test_rejects_when_no_room_to_target(self):
        self.assertIsNone(make_risk_levels(LONG, 100.0, 1.0, 98.0, 100.5))

    def test_invalid_input(self):
        self.assertIsNone(make_risk_levels(LONG, 0.0, 1.0, 1.0, 2.0))
        self.assertIsNone(make_risk_levels(LONG, 100.0, 0.0, 99.0, 120.0))


class TriggerTests(unittest.TestCase):
    def test_triggers_are_15m_only(self):
        trig = early_triggers(LONG, candles(80, step=900))
        self.assertFalse(any(t.endswith("_5m") for t in trig))

    def test_break_15m_fires(self):
        rows = candles(80, step=900)
        rows[-1] = {"time": rows[-1]["time"], "open": 100.0, "high": 102.0, "low": 99.9, "close": 101.5, "volume": 300.0}
        self.assertIn("break_15m", early_triggers(LONG, rows))
        self.assertNotIn("break_15m", early_triggers(SHORT, rows))

    def test_4h_gate_follows_trend(self):
        from trend_filters import trend_features
        up = [{"time": 3600.0 * i, "open": 100 + i * 0.1, "high": 100.3 + i * 0.1,
               "low": 99.8 + i * 0.1, "close": 100.1 + i * 0.1, "volume": 10.0} for i in range(400)]
        down = [{"time": 3600.0 * i, "open": 140 - i * 0.1, "high": 140.2 - i * 0.1,
                 "low": 139.7 - i * 0.1, "close": 139.9 - i * 0.1, "volume": 10.0} for i in range(400)]
        self.assertTrue(trend_features(LONG, up, None, True)["4h"])
        self.assertFalse(trend_features(SHORT, up, None, True)["4h"])
        self.assertTrue(trend_features(SHORT, down, None, True)["4h"])
        self.assertFalse(trend_features(LONG, down, None, True)["4h"])


class TrackerTests(unittest.TestCase):
    def _sig(self, direction):
        return {"direction": direction, "entry": 100.0, "sl": 98.0, "sl_initial": 98.0,
                "tp1": 103.0, "tp2": 103.0, "tp3": 103.0, "created_at": 0.0,
                "checked_until": 0.0, "tp_hit": 0, "status": "open"}

    def test_long_take_profit(self):
        sig = self._sig(LONG)
        ev = evaluate(sig, [{"time": 60, "open": 100, "high": 103.5, "low": 99.5, "close": 103}], 200.0)
        self.assertEqual(ev[0][0], "TP")

    def test_long_stop_loss(self):
        sig = self._sig(LONG)
        ev = evaluate(sig, [{"time": 60, "open": 100, "high": 100.5, "low": 97.5, "close": 98}], 200.0)
        self.assertEqual(ev[0][0], "SL")

    def test_stop_wins_inside_same_candle(self):
        sig = self._sig(LONG)
        ev = evaluate(sig, [{"time": 60, "open": 100, "high": 104, "low": 97, "close": 100}], 200.0)
        self.assertEqual(ev[0][0], "SL")

    def test_short_take_profit(self):
        sig = self._sig(SHORT)
        sig.update(sl=102.0, sl_initial=102.0, tp1=97.0, tp2=97.0, tp3=97.0)
        ev = evaluate(sig, [{"time": 60, "open": 100, "high": 100.5, "low": 96.5, "close": 97}], 200.0)
        self.assertEqual(ev[0][0], "TP")


class ConfigTests(unittest.TestCase):
    def test_weights_sum(self):
        self.assertAlmostEqual(sum(config.VOTE_WEIGHTS.values()), 100.0)
        self.assertAlmostEqual(sum(config.PRO_GROUP_WEIGHTS.values()), 100.0)
        self.assertAlmostEqual(sum(config.COMPOSITE_SECTION_WEIGHTS.values()), 100.0)

    def test_signal_cap(self):
        self.assertLessEqual(config.MAX_SIGNALS_PER_SCAN, 4)


if __name__ == "__main__":
    unittest.main()
