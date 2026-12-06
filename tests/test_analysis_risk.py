import unittest

import config
from analysis_engine import LONG, SHORT, make_risk_levels


class StructuralRiskTests(unittest.TestCase):
    def test_long_stop_is_below_swing_support_with_atr_buffer(self):
        risk = make_risk_levels(LONG, 100.0, 2.0, 97.0, 105.0)
        self.assertIsNotNone(risk)
        self.assertLess(risk["sl"], 97.0)
        self.assertGreaterEqual(risk["stop_atr"], config.MIN_STOP_ATR_MULT)
        self.assertLessEqual(risk["stop_atr"], config.MAX_STOP_ATR_MULT)

    def test_short_stop_is_above_swing_resistance_with_atr_buffer(self):
        risk = make_risk_levels(SHORT, 100.0, 2.0, 95.0, 103.0)
        self.assertIsNotNone(risk)
        self.assertGreater(risk["sl"], 103.0)
        self.assertGreaterEqual(risk["stop_atr"], config.MIN_STOP_ATR_MULT)
        self.assertLessEqual(risk["stop_atr"], config.MAX_STOP_ATR_MULT)

    def test_far_structural_stop_falls_back_to_tight_atr_stop(self):
        risk = make_risk_levels(LONG, 100.0, 2.0, 90.0, 115.0)
        self.assertIsNotNone(risk)
        self.assertAlmostEqual(risk["stop_atr"], config.ATR_STOP_MULT)
        self.assertLessEqual(risk["stop_atr"], config.MAX_STOP_ATR_MULT)
        short = make_risk_levels(SHORT, 100.0, 2.0, 85.0, 110.0)
        self.assertIsNotNone(short)
        self.assertAlmostEqual(short["stop_atr"], config.ATR_STOP_MULT)

    def test_missing_structure_does_not_invent_support_or_resistance(self):
        long_risk = make_risk_levels(LONG, 100.0, 2.0, 0.0, float("inf"))
        short_risk = make_risk_levels(SHORT, 100.0, 2.0, 0.0, float("inf"))
        self.assertIsNotNone(long_risk)
        self.assertIsNotNone(short_risk)
        self.assertAlmostEqual(long_risk["stop_atr"], config.MIN_STOP_ATR_MULT)
        self.assertAlmostEqual(short_risk["stop_atr"], config.MIN_STOP_ATR_MULT)

    def test_rejects_trade_when_opposing_level_blocks_tp1(self):
        self.assertIsNone(make_risk_levels(LONG, 100.0, 2.0, 97.0, 101.0))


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
