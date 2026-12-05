import math
import unittest

import config
from professional_engine import (
    LONG, NEUTRAL, SHORT, analyze_professional, blend_decision, resample_4h,
)


def make_candles(count, interval, base=100.0, slope=0.025):
    rows = []
    previous = base
    for i in range(count):
        close = base + slope * i + math.sin(i / 5.0) * 0.42 + math.sin(i / 13.0) * 0.18
        open_price = previous + math.sin(i / 3.0) * 0.04
        high = max(open_price, close) + 0.24 + (i % 5) * 0.012
        low = min(open_price, close) - 0.24 - (i % 4) * 0.01
        rows.append({
            "time": float(i * interval),
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": 100.0 + (i % 7) * 9.0,
        })
        previous = close
    return rows


class ProfessionalEngineTests(unittest.TestCase):
    def setUp(self):
        self.c5 = make_candles(180, 300)
        self.c15 = make_candles(180, 900)
        self.c1h = make_candles(240, 3600)

    def test_four_hour_resampling_keeps_only_complete_utc_buckets(self):
        candles = make_candles(20, 3600)
        result = resample_4h(candles)
        self.assertEqual(len(result), 5)
        self.assertEqual(result[0]["time"], 0.0)
        self.assertEqual(result[0]["volume"], sum(x["volume"] for x in candles[:4]))

    def test_professional_analysis_produces_independent_factor_groups(self):
        result = analyze_professional(
            self.c5, self.c15, self.c1h,
            {"last_price": self.c15[-1]["close"], "funding_rate": None},
            flow_data={"source": "KCEX_NATIVE", "sources": ["KCEX_NATIVE"]},
        )
        self.assertIn(result["direction"], {LONG, SHORT, NEUTRAL})
        self.assertIn("regime", result["groups"])
        self.assertIn("structure", result["groups"])
        self.assertIn("smc", result["groups"])
        self.assertIn("quant", result["groups"])
        self.assertIn("flow", result["groups"])
        self.assertIn("derivatives", result["groups"])
        self.assertIn("momentum", result["groups"])
        self.assertIn("volume_profile", result["features"])
        self.assertIn("anchored_vwap", result["features"])
        self.assertIn("liquidity_map", result["features"])
        self.assertIn("squeeze_context", result["features"])
        fib_levels = result["features"].get("fib", {}).get("levels", {})
        if fib_levels:
            self.assertIn("1.272", fib_levels)
            self.assertIn("1.618", fib_levels)
        self.assertGreaterEqual(result["coverage_pct"], 0.0)
        self.assertLessEqual(result["coverage_pct"], 100.0)

    def test_missing_derivatives_feed_is_not_counted_as_derivatives_votes(self):
        result = analyze_professional(
            self.c5, self.c15, self.c1h,
            {"last_price": self.c15[-1]["close"]},
            flow_data={}, oi_change_pct=None,
        )
        self.assertFalse(result["groups"]["derivatives"]["available"])

    def test_external_orderflow_is_used_only_when_present(self):
        recent = __import__("time").time()
        result = analyze_professional(
            self.c5, self.c15, self.c1h,
            {"last_price": self.c15[-1]["close"]},
            flow_data={
                "cvd_ratio": 0.34,
                "depth_imbalance": 0.22,
                "last_trade_time": recent,
                "sources": ["BINANCE_UM"],
            },
        )
        notes = result["groups"]["flow"]["notes"]
        self.assertTrue(any("CVD" in note for note in notes))
        self.assertTrue(any("دفتر سفارش" in note for note in notes))

    def test_missing_professional_data_does_not_create_fake_counter_votes(self):
        decision = blend_decision(
            {"direction": LONG, "long_pct": 74.0, "short_pct": 26.0, "coverage_pct": 100.0},
            {"direction": NEUTRAL, "bias": 0.0, "coverage_pct": 0.0},
        )
        self.assertEqual(decision["direction"], LONG)
        self.assertAlmostEqual(decision["confidence"], 74.0)
        self.assertEqual(decision["professional_coverage_pct"], 0.0)

    def test_blending_uses_observed_coverage_and_reduces_confidence_on_conflict(self):
        agreeing = blend_decision(
            {"long_pct": 75.0, "short_pct": 25.0, "coverage_pct": 100.0},
            {"bias": 0.7, "coverage_pct": 80.0},
        )
        disagreeing = blend_decision(
            {"long_pct": 75.0, "short_pct": 25.0, "coverage_pct": 100.0},
            {"bias": -0.8, "coverage_pct": 80.0},
        )
        self.assertEqual(agreeing["direction"], LONG)
        self.assertTrue(disagreeing["disagreement"])
        self.assertLess(disagreeing["confidence"], agreeing["confidence"])


if __name__ == "__main__":
    unittest.main()
