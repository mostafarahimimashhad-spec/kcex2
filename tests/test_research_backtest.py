import unittest

import research_backtest as rb


class ResearchBacktestTests(unittest.TestCase):
    def test_ema_waits_for_full_period(self):
        values = [float(x) for x in range(1, 221)]
        result = rb.ema(values, 200)
        self.assertIsNone(result[198])
        self.assertIsNotNone(result[199])
        self.assertIsNotNone(result[-1])

    def test_four_hour_aggregation_uses_only_complete_buckets(self):
        rows = []
        for i in range(9):
            rows.append({
                "time": float(i * 3600), "open": 100.0 + i,
                "high": 102.0 + i, "low": 99.0 + i,
                "close": 101.0 + i, "volume": 10.0,
            })
        result = rb.aggregate_4h(rows)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["close"], 104.0)
        self.assertEqual(result[1]["close"], 108.0)

    def test_stop_wins_when_stop_and_target_hit_same_candle(self):
        candles = []
        for i in range(260):
            close = 100.0 + 0.1 * i
            candles.append({
                "time": float(i * 3600), "open": close - 0.05,
                "high": close + 0.05, "low": close - 0.05,
                "close": close, "volume": 100.0,
            })
        candles[200]["volume"] = 200.0
        # The next candle spans both the 1R stop and 3R target.
        entry = candles[201]["open"]
        candles[201]["high"] = entry + 5.0
        candles[201]["low"] = entry - 5.0
        closed, _opened = rb.simulate_symbol(
            "TESTUSDT", candles, start=201 * 3600, end=259 * 3600,
            btc_close_times=[201.0 * 3600], btc_regime_values=[1],
        )
        self.assertTrue(closed)
        self.assertEqual(closed[0]["exit_reason"], "SL")
        self.assertAlmostEqual(closed[0]["gross_r"], -1.0, places=6)


if __name__ == "__main__":
    unittest.main()
