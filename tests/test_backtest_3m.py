import unittest

import numpy as np
import pandas as pd

import backtest_3m as bt


def arr(*values):
    return np.array(values, dtype=float)


class ModelRTests(unittest.TestCase):
    TPS = (102.0, 104.0, 106.0)

    def r(self, direction, highs, lows, model, end_price=100.0, entry=100.0, stop=98.0, tps=TPS):
        _, fractions, be = bt.MODELS[model]
        return bt.model_r(direction, entry, stop, tps, abs(entry - stop), arr(*highs), arr(*lows),
                          end_price, fractions, be)

    def test_long_runs_to_tp3(self):
        highs, lows = [103, 107], [100, 101]
        self.assertAlmostEqual(self.r("LONG", highs, lows, "bot"), 3.0)
        self.assertAlmostEqual(self.r("LONG", highs, lows, "scale"), 2.0)
        self.assertAlmostEqual(self.r("LONG", highs, lows, "tp1"), 1.0)
        self.assertAlmostEqual(self.r("LONG", highs, lows, "tp2"), 2.0)

    def test_stop_is_checked_before_targets_inside_one_candle(self):
        for model in bt.MODELS:
            self.assertAlmostEqual(self.r("LONG", [105], [97], model), -1.0, msg=model)

    def test_break_even_stop_after_tp1(self):
        highs, lows = [102.5, 101.0], [100.5, 99.0]
        self.assertAlmostEqual(self.r("LONG", highs, lows, "scale_be"), 1 / 3)
        # fixed stop: price never reaches 98, so the rest exits at end_price (entry)
        self.assertAlmostEqual(self.r("LONG", highs, lows, "scale", end_price=100.0), 1 / 3)
        highs, lows = [102.5, 101.0, 100.0], [100.5, 99.0, 97.0]
        self.assertAlmostEqual(self.r("LONG", highs, lows, "scale"), 1 / 3 - 2 / 3)

    def test_break_even_does_not_apply_inside_the_tp1_candle(self):
        # TP1 and a dip to entry in the same candle: the stop only moves from the next candle.
        self.assertAlmostEqual(self.r("LONG", [102.5, 103.0], [99.0, 100.5], "scale_be", end_price=103.0),
                               1 / 3 + (2 / 3) * 1.5)

    def test_short_mirrors_long(self):
        tps = (98.0, 96.0, 94.0)
        kwargs = dict(entry=100.0, stop=102.0, tps=tps)
        self.assertAlmostEqual(self.r("SHORT", [100, 99], [97, 93], "bot", **kwargs), 3.0)
        self.assertAlmostEqual(self.r("SHORT", [103], [99], "bot", **kwargs), -1.0)

    def test_unfinished_trade_exits_at_end_price(self):
        self.assertAlmostEqual(self.r("LONG", [101], [99.5], "bot", end_price=101.0), 0.5)
        self.assertAlmostEqual(self.r("SHORT", [101], [99.5], "bot", end_price=101.0, entry=100.0, stop=102.0,
                                      tps=(98.0, 96.0, 94.0)), -0.5)


def synthetic(seconds, n, seed, start_ts):
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.normal(0, 0.004, n // 40 + 1), 40)[:n]
    close = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.012, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.006, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.006, n))
    return pd.DataFrame({
        "time": start_ts + seconds * np.arange(n), "open": open_, "high": high, "low": low, "close": close,
        "volume": rng.uniform(900, 1100, n),
    })


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.end = 1_800_000_000 // 14400 * 14400
        bt.FEED_DATA.clear()
        bt.FEED_TS.clear()
        self.symbols = ["AAA_USDT", "BBB_USDT"]
        for k, symbol in enumerate(self.symbols):
            d = synthetic(86400, 520, 10 + k, self.end - 520 * 86400)
            h = synthetic(14400, 3300, 20 + k, self.end - 3300 * 14400)
            bt.install_feed(symbol, "Day1", d)
            bt.install_feed(symbol, "Hour4", h)

    def test_feed_never_returns_unclosed_candles(self):
        now = self.end - 40 * 14400 + 420
        bt.FEED_NOW = now
        for interval, seconds in (("Hour4", 14400), ("Day1", 86400)):
            df = bt.fake_fetch_klines("AAA_USDT", interval, 300)
            self.assertLessEqual(int(df.index[-1].timestamp()) + seconds, now)
            self.assertTrue(df.index.is_monotonic_increasing)

    def test_feed_raises_on_short_history(self):
        bt.FEED_NOW = self.end - 3290 * 14400
        with self.assertRaises(bt.bot.InsufficientHistory):
            bt.fake_fetch_klines("AAA_USDT", "Hour4", 360)

    def test_replay_runs_and_trade_records_are_consistent(self):
        original = bt.bot.fetch_klines
        bt.bot.fetch_klines = bt.fake_fetch_klines
        try:
            scan_to = self.end
            scan_from = scan_to - 30 * 86400
            trades, totals = bt.run(self.symbols, scan_from, scan_to, scan_from - 5 * 86400, workers=1)
        finally:
            bt.bot.fetch_klines = original
        self.assertEqual(totals["errors"], 0)
        self.assertGreater(totals["scans"], 100)
        for _, t in trades.iterrows():
            risk = abs(t["entry"] - t["stop_loss"])
            self.assertAlmostEqual(risk, t["risk_distance"], places=6)
            sign = 1 if t["direction"] == "LONG" else -1
            self.assertGreater(sign * (t["tp1"] - t["entry"]), 0)
            self.assertGreater(sign * (t["entry"] - t["stop_loss"]), 0)
            if t["end_kind"] == "SL_HIT":
                self.assertAlmostEqual(t["r_bot"], -1.0, places=6)
            if t["end_kind"] == "TP3_HIT":
                self.assertAlmostEqual(t["r_bot"], 3.0, places=6)
            self.assertLessEqual(t["r_tp1"], 1.0 + 1e-9)
            self.assertLessEqual(t["r_tp2"], 2.0 + 1e-9)
            self.assertLessEqual(t["r_scale"], 3.0 + 1e-9)

    def test_report_builds(self):
        rows = []
        rng = np.random.default_rng(1)
        for k in range(40):
            r = float(rng.choice([-1.0, 3.0, 0.4]))
            rows.append({
                "symbol": "AAA_USDT", "direction": "LONG" if k % 2 else "SHORT", "kind": "REGULAR",
                "entry_time": f"2026-0{1 + k % 3}-10T00:00:00+00:00", "in_window": True,
                "entry": 100.0, "stop_loss": 98.0, "tp1": 102.0, "tp2": 104.0, "tp3": 106.0, "risk_distance": 2.0,
                "risk_pct": 2.0, "end_kind": "SL_HIT" if r < 0 else "TP3_HIT",
                "end_time": f"2026-0{1 + k % 3}-1{k % 9}T04:00:00+00:00", "tp1_hit": True, "tp2_hit": True,
                "tp3_hit": r > 0, **{f"r_{name}": r for name in bt.MODELS},
            })
        text = bt.build_report(pd.DataFrame(rows), {"days": 90, "from": "a", "to": "b", "symbols": 1,
                                                    "signals": 40, "blocked": 0, "reversed": 0, "errors": 0})
        self.assertIn("حکم", text)
        self.assertIn("محدودیت", text)


if __name__ == "__main__":
    unittest.main()
