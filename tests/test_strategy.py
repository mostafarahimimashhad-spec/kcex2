import unittest
from strategy import (ema, aggregate_daily, signal_at, daily_bias,
                      daily_bias_series, adx_di, volume_breakout_quality,
                      adx_direction_quality, stop_fill_price)


def make_4h(day, closes=None, volumes=None):
    rows = []
    for i in range(6):
        close = closes[i] if closes else 100.0 + i
        volume = volumes[i] if volumes else 10.0
        rows.append({"time": day * 86400 + i * 14400, "open": close - 0.2,
                     "high": close + 1.0, "low": close - 1.0,
                     "close": close, "volume": volume})
    return rows


class StrategyTests(unittest.TestCase):
    def test_ema_warmup(self):
        self.assertIsNone(ema([1, 2, 3], 4)[-1])
        self.assertAlmostEqual(ema([1, 2, 3, 4], 4)[-1], 2.5)

    def test_daily_requires_six_contiguous_bars(self):
        rows = make_4h(0)[:5]
        self.assertEqual(aggregate_daily(rows), [])
        complete = make_4h(0)
        self.assertEqual(len(aggregate_daily(complete)), 1)
        complete[3]["time"] += 3600
        self.assertEqual(aggregate_daily(complete), [])

    def test_bias_series_warmup(self):
        daily = [{"time": i * 86400, "close": 100 + i, "open": 100 + i,
                  "high": 102 + i, "low": 99 + i, "volume": 1} for i in range(210)]
        rows4h = [{"time": i * 14400, "close": 100 + i / 6, "open": 100,
                   "high": 102, "low": 99, "volume": 1} for i in range(6 * 210)]
        bias = daily_bias_series(daily, rows4h)
        self.assertEqual(len(bias), len(rows4h))
        self.assertEqual(bias[0], 0)

    def test_adx_direction_for_uptrend(self):
        rows = []
        for i in range(50):
            close = 100 + i * 2
            rows.append({"time": i * 86400, "open": close - 1,
                         "high": close + 1, "low": close - 2,
                         "close": close, "volume": 100})
        adx, plus_di, minus_di = adx_di(rows, 14)
        self.assertIsNotNone(adx[-1])
        self.assertGreater(plus_di[-1], minus_di[-1])
        self.assertTrue(adx_direction_quality(adx[-1], plus_di[-1], minus_di[-1], "LONG", 18))
        self.assertFalse(adx_direction_quality(adx[-1], plus_di[-1], minus_di[-1], "SHORT", 18))

    def test_volume_confirmation_uses_prior_bars(self):
        rows = [{"time": i * 14400, "open": 100, "high": 102,
                 "low": 99, "close": 101, "volume": 10} for i in range(20)]
        rows.append({"time": 20 * 14400, "open": 100, "high": 103,
                     "low": 99, "close": 102.5, "volume": 15})
        self.assertTrue(volume_breakout_quality(rows, 20, "LONG"))
        self.assertFalse(volume_breakout_quality(rows, 20, "SHORT"))

    def test_stop_gap_fill_is_conservative(self):
        self.assertEqual(stop_fill_price("LONG", 100, 97), 97)
        self.assertEqual(stop_fill_price("LONG", 100, 102), 100)
        self.assertEqual(stop_fill_price("SHORT", 100, 103), 103)
        self.assertEqual(stop_fill_price("SHORT", 100, 98), 100)

    def test_signal_at_preserves_both_sides(self):
        # Construct enough bars to exercise channel breakout with an explicit bias.
        rows = []
        for i in range(30):
            base = 100.0
            rows.append({"time": i * 14400, "open": base, "high": 101.0,
                         "low": 99.0, "close": 100.0, "volume": 10.0})
        rows[-1].update({"high": 103.0, "close": 102.0})
        daily = []
        long_sig = signal_at(rows, daily, 29, atr_value=1.0, bias=1)
        self.assertEqual(long_sig["side"], "LONG")
        rows[-1].update({"low": 97.0, "close": 98.0})
        short_sig = signal_at(rows, daily, 29, atr_value=1.0, bias=-1)
        self.assertEqual(short_sig["side"], "SHORT")


if __name__ == "__main__":
    unittest.main()
