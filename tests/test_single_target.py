import tempfile
import time
import unittest
from unittest.mock import patch

import config
import tracker
from analysis_engine import LONG, SHORT, make_risk_levels
from backtest import Series, replay_grid, run_backtest, summarize
from trend_filters import passes, trend_features


def hourly(count, start=100.0, drift=0.002):
    rows, price = [], start
    for i in range(count):
        o = price
        price *= 1 + drift
        rows.append({"time": float(i * 3600), "open": o, "high": max(o, price) * 1.001,
                     "low": min(o, price) * 0.999, "close": price, "volume": 100.0})
    return rows


class SingleTargetRiskTests(unittest.TestCase):
    def test_one_target_at_configured_reward_to_risk(self):
        with patch.object(config, "SINGLE_TARGET_MODE", True), patch.object(config, "TARGET_RR", 1.5):
            risk = make_risk_levels(LONG, 100.0, 1.0, 98.0, float("inf"))
            short = make_risk_levels(SHORT, 100.0, 1.0, 0.0, 102.0)
        distance = risk["entry"] - risk["sl"]
        self.assertAlmostEqual(risk["tp1"] - risk["entry"], 1.5 * distance, places=6)
        self.assertEqual(risk["tp1"], risk["tp2"])
        self.assertEqual(risk["tp1"], risk["tp3"])
        self.assertAlmostEqual(short["entry"] - short["tp1"], 1.5 * (short["sl"] - short["entry"]), places=6)

    def test_target_beyond_the_opposing_level_is_rejected(self):
        with patch.object(config, "SINGLE_TARGET_MODE", True), patch.object(config, "TARGET_RR", 1.5):
            self.assertIsNone(make_risk_levels(LONG, 100.0, 1.0, 98.0, 101.5))


class SingleTargetTrackerTests(unittest.TestCase):
    def _sig(self, direction=LONG):
        risk = {"entry": 100.0, "sl": 98.0, "tp1": 103.0, "tp2": 103.0, "tp3": 103.0} if direction == LONG else \
               {"entry": 100.0, "sl": 102.0, "tp1": 97.0, "tp2": 97.0, "tp3": 97.0}
        state = {}
        key = tracker.add_tracked(state, "TESTUSDT", "TEST_USDT", direction, risk)
        sig = state["tracked_signals"][key]
        sig["checked_until"] = 0.0
        return sig

    def candle(self, t, low, high):
        return {"time": float(t), "open": low, "high": high, "low": low, "close": high, "volume": 1.0}

    def test_target_closes_trade_as_positive_with_no_breakeven_step(self):
        with patch.object(config, "SINGLE_TARGET_MODE", True):
            sig = self._sig()
            events = tracker.evaluate(sig, [self.candle(60, 99.5, 101.0), self.candle(120, 100.5, 103.2)], 1000.0)
            self.assertEqual([e[0] for e in events], ["TP"])
            self.assertEqual(sig["result"], "TP")
            self.assertEqual(sig["status"], "closed")
            self.assertAlmostEqual(tracker.r_multiple(sig, "TP", 103.2), 1.5, places=2)

    def test_stop_closes_trade_as_negative(self):
        with patch.object(config, "SINGLE_TARGET_MODE", True):
            sig = self._sig(SHORT)
            events = tracker.evaluate(sig, [self.candle(60, 99.0, 102.2)], 1000.0)
            self.assertEqual([e[0] for e in events], ["SL"])
            self.assertEqual(tracker.r_multiple(sig, "SL", 102.0), -1.0)

    def test_stop_wins_when_both_levels_are_in_one_candle(self):
        with patch.object(config, "SINGLE_TARGET_MODE", True):
            sig = self._sig()
            self.assertEqual([e[0] for e in tracker.evaluate(sig, [self.candle(60, 97.0, 104.0)], 1000.0)], ["SL"])

    def test_stats_line_shows_positive_negative_and_win_rate(self):
        with patch.object(config, "SINGLE_TARGET_MODE", True):
            line = tracker.stats_line({"stats": {"tp": 6, "sl": 4}})
        self.assertIn("مثبت = 6", line)
        self.assertIn("منفی = 4", line)
        self.assertIn("60", line)


class TrendFilterTests(unittest.TestCase):
    def test_uptrend_confirms_long_and_rejects_short(self):
        candles = hourly(230, drift=0.002)
        up = trend_features(LONG, candles, candles, False)
        self.assertTrue(up["ema200"] and up["tsmom"] and up["btc"])
        down = trend_features(SHORT, candles, candles, False)
        self.assertFalse(down["ema200"] or down["tsmom"] or down["btc"])
        self.assertTrue(passes(up, ["ema200", "tsmom"]))
        self.assertFalse(passes(down, ["ema200", "tsmom"]))

    def test_downtrend_confirms_short(self):
        candles = hourly(230, drift=-0.002)
        f = trend_features(SHORT, candles, candles, False)
        self.assertTrue(f["ema200"] and f["tsmom"] and f["donchian"])
        self.assertFalse(trend_features(LONG, candles, candles, False)["tsmom"])

    def test_missing_data_is_not_confirmation_and_btc_like_symbols_skip_btc_gate(self):
        short_history = hourly(100)
        f = trend_features(LONG, short_history, None, False)
        self.assertFalse(f["ema200"] or f["tsmom"] or f["btc"])
        self.assertTrue(trend_features(LONG, short_history, None, True)["btc"])


class GridReplayTests(unittest.TestCase):
    def _trade(self):
        return {"direction": LONG, "entry": 100.0, "sl_initial": 98.0, "created_at": 0.0, "cost_ratio": 0.0}

    def _series(self, highs_lows):
        rows = [{"time": float(i * 300), "open": 100.0, "high": h, "low": l, "close": (h + l) / 2, "volume": 1.0}
                for i, (h, l) in enumerate(highs_lows)]
        return Series(rows, 300)

    def test_each_reward_to_risk_resolves_on_its_own(self):
        # price first reaches +2 (1R) then +3 (1.5R), later +4.5 (2.25R), never the stop
        series = self._series([(100.5, 99.5), (102.2, 100.0), (103.2, 101.0), (104.4, 102.0), (104.6, 103.0)])
        grid = replay_grid(self._trade(), series)
        self.assertEqual(grid[1.0][0], "TP")
        self.assertEqual(grid[1.5][0], "TP")
        self.assertEqual(grid[2.0][0], "TP")
        self.assertEqual(grid[3.0][0], "EXP")  # +6 never reached, closed at market

    def test_stop_before_target_is_a_loss_for_every_target(self):
        series = self._series([(100.5, 97.5), (110.0, 100.0)])
        grid = replay_grid(self._trade(), series)
        self.assertTrue(all(outcome == "SL" for outcome, _ in grid.values()))
        self.assertTrue(all(abs(r + 1.0) < 1e-9 for _, r in grid.values()))


class FakeHistory:
    """Small trending market so the end-to-end run produces some signals with the stub."""
    def __init__(self):
        import random
        self.rng = random.Random(5)
        self.cache = {}

    def get_contracts(self):
        return [{"symbol": f"C{i}_USDT", "quoteCoin": "USDT", "settleCoin": "USDT", "state": 0} for i in range(4)] + \
               [{"symbol": "BTC_USDT", "quoteCoin": "USDT", "settleCoin": "USDT", "state": 0}]

    def get_tickers(self):
        return [{"symbol": f"C{i}_USDT", "lastPrice": "100", "riseFallRate": "0.01", "amount24": "5e7"} for i in range(4)] + \
               [{"symbol": "BTC_USDT", "lastPrice": "100", "riseFallRate": "0.01", "amount24": "9e9"}]

    def get_klines_range(self, symbol, interval, start, end, chunk=900):
        step = {"Min5": 300, "Min15": 900, "Min60": 3600}[interval]
        key = (symbol, interval)
        if key not in self.cache:
            rows, price, t = [], 100.0, start - start % step
            while t + step <= end:
                o = price
                price *= 1 + self.rng.gauss(0.0002, 0.004 * (step / 300) ** 0.5)
                rows.append({"time": float(t), "open": o, "high": max(o, price) * 1.001,
                             "low": min(o, price) * 0.999, "close": price, "volume": 100.0})
                t += step
            self.cache[key] = rows
        return [r for r in self.cache[key] if start <= r["time"] <= end]


def stub_pipeline(symbol, ticker, c5, c15, c1h, flow, oi_change, block_long=False, block_short=False,
                  precheck=None, btc_c1h=None, apply_trend_gates=True):
    key = int(c5[-1]["time"] // 300) + sum(map(ord, symbol))
    if key % 11 != 0:
        return None, "composite_rejected", ""
    direction = LONG if (key // 11) % 2 == 0 else SHORT
    if precheck and precheck(direction):
        return None, "cooldown_suppressed", ""
    entry = c5[-1]["close"]
    risk = make_risk_levels(direction, entry, entry * 0.01, 0.0, float("inf"))
    if not risk:
        return None, "early_rejected", ""
    trend = trend_features(direction, c1h, btc_c1h, False)
    return {"symbol": symbol, "direction": direction, "ticker": ticker, "risk": risk, "triggers": ["break_5m"],
            "master_vote": {"consensus_pct": 60.0}, "quality_score": 50.0, "decision": {"confidence": 60.0},
            "trend": trend}, None, ""


class SingleTargetBacktestTests(unittest.TestCase):
    def test_end_to_end_report_has_matrix_pick_and_consistent_counts(self):
        with tempfile.TemporaryDirectory() as out, patch.object(config, "SINGLE_TARGET_MODE", True), \
             patch.object(config, "FETCH_WORKERS", 2), patch("backtest.evaluate_symbol", side_effect=stub_pipeline), \
             patch.object(config, "MIN_TRADES_FOR_PICK", 5):
            report = run_backtest(FakeHistory(), days=14, n_symbols=4, step_min=30, out_dir=out)
            import os
            self.assertTrue(os.path.isfile(os.path.join(out, "backtest_matrix.csv")))
        self.assertGreater(report["signals"], 20)
        self.assertEqual(report["positive_tp1_plus"] + report["negative_sl"] + report["expired"], report["signals"])
        live = report["live_cell"]["all"]
        self.assertEqual(live["wins"] + live["losses"] + live["expired"], live["n"])
        self.assertLessEqual(live["n"], report["signals"])  # the live trend gates can only remove signals
        self.assertIn("matrix", report)
        self.assertEqual(report["split_in_n"] + report["split_out_n"], report["signals"])
        from backtest import format_report
        short = format_report(report, full=False)
        self.assertIn("بهترین ترکیب", short)
        self.assertIn("تضمین", short)


if __name__ == "__main__":
    unittest.main()
