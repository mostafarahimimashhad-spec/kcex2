import unittest

from analysis_engine import LONG, SHORT
from entry_planner import early_triggers, make_early_entry


def flat(count, interval, price=100.0, volume=100.0):
    return [{
        "time": float(i * interval), "open": price, "high": price + 0.2,
        "low": price - 0.2, "close": price, "volume": volume,
    } for i in range(count)]


class EarlyEntryTests(unittest.TestCase):
    def _breakout_series(self, direction=LONG):
        c5 = flat(60, 300)
        c15 = flat(60, 900)
        sign = 1 if direction == LONG else -1
        last = c5[-1]
        last["open"] = 100.0
        last["close"] = 100.0 + sign * 0.6
        last["high"] = max(last["open"], last["close"]) + 0.05
        last["low"] = min(last["open"], last["close"]) - 0.05
        last["volume"] = 400.0
        return c5, c15

    def test_long_break_of_micro_range_is_an_early_trigger(self):
        c5, c15 = self._breakout_series(LONG)
        self.assertIn("break_5m", early_triggers(LONG, c5, c15))
        self.assertNotIn("break_5m", early_triggers(SHORT, c5, c15))

    def test_short_break_is_an_early_trigger(self):
        c5, c15 = self._breakout_series(SHORT)
        self.assertIn("break_5m", early_triggers(SHORT, c5, c15))

    def test_early_entry_uses_current_price_and_has_valid_levels(self):
        c5, c15 = self._breakout_series(LONG)
        plan = make_early_entry(LONG, c5, c15, 0.5, 98.5, 110.0, live_price=100.62)
        self.assertIsNotNone(plan)
        self.assertAlmostEqual(plan["entry"], 100.62)
        risk = plan["risk"]
        self.assertLess(risk["sl"], plan["entry"])
        self.assertGreater(risk["tp1"], plan["entry"])
        self.assertGreater(risk["tp3"], risk["tp2"])

    def test_no_trigger_means_no_entry(self):
        c5, c15 = flat(60, 300), flat(60, 900)
        self.assertIsNone(make_early_entry(LONG, c5, c15, 0.5, 98.5, 110.0))

    def test_extended_move_is_rejected(self):
        c5, c15 = self._breakout_series(LONG)
        # Price far above EMA20(15m) in ATR terms -> already late.
        self.assertIsNone(make_early_entry(LONG, c5, c15, 0.1, 98.5, 110.0, live_price=100.62))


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
