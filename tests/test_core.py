"""Regression tests for the trend-aligned, staged-target signal system.

Run: python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from analysis_engine import LONG, SHORT, make_risk_levels
from entry_planner import early_triggers
from pipeline import _confirm_15m, evaluate_symbol
from tracker import (
    OPEN, PENDING, CLOSED, CANCELLED, evaluate,
    _limit_activation, r_multiple, _batch_summary, check_tracked,
)
import tracker
from unittest.mock import patch
from trend_filters import aligned_trend
from signal_selection import rank_entry_options, select_ranked_options


def candles(n, price=100.0, step=300, start=1_700_000_000, rng=0.2, drift=0.0):
    start = int(start // step * step)
    out = []
    for i in range(n):
        value = price + drift * i
        out.append({"time": start + i * step, "open": value,
                    "high": value + rng, "low": value - rng,
                    "close": value, "volume": 100.0})
    return out


class RiskTests(unittest.TestCase):
    def test_long_stop_at_least_min_atr_and_three_targets(self):
        r = make_risk_levels(LONG, 100.0, 1.0, 99.9, 120.0)
        self.assertIsNotNone(r)
        self.assertGreaterEqual((100.0 - r["sl"]) / 1.0, config.MIN_STOP_ATR_MULT - 1e-9)
        self.assertLess(r["sl"], 100.0)
        self.assertGreater(r["tp1"], 100.0)
        risk = 100.0 - r["sl"]
        self.assertAlmostEqual((r["tp1"] - 100.0) / risk, 1.0, places=6)
        self.assertAlmostEqual((r["tp2"] - 100.0) / risk, 1.8, places=6)
        self.assertAlmostEqual((r["tp3"] - 100.0) / risk, 2.6, places=6)

    def test_short_stop_at_least_min_atr_and_three_targets(self):
        r = make_risk_levels(SHORT, 100.0, 1.0, 80.0, 100.1)
        self.assertIsNotNone(r)
        self.assertGreaterEqual((r["sl"] - 100.0) / 1.0, config.MIN_STOP_ATR_MULT - 1e-9)
        self.assertLess(r["tp1"], 100.0)
        risk = r["sl"] - 100.0
        self.assertAlmostEqual((100.0 - r["tp1"]) / risk, 1.0, places=6)
        self.assertAlmostEqual((100.0 - r["tp2"]) / risk, 1.8, places=6)
        self.assertAlmostEqual((100.0 - r["tp3"]) / risk, 2.6, places=6)

    def test_rejects_when_no_room_to_target(self):
        self.assertIsNone(make_risk_levels(LONG, 100.0, 1.0, 98.0, 100.5))

    def test_invalid_input(self):
        self.assertIsNone(make_risk_levels(LONG, 0.0, 1.0, 1.0, 2.0))
        self.assertIsNone(make_risk_levels(LONG, 100.0, 0.0, 99.0, 120.0))


class TrendTests(unittest.TestCase):
    def test_4h_and_1h_aligned_uptrend_is_long(self):
        rows = candles(220, price=100.0, step=3600, rng=0.25, drift=0.20)
        trend = aligned_trend(rows)
        self.assertEqual(trend["4h"], LONG)
        self.assertEqual(trend["1h"], LONG)
        self.assertEqual(trend["direction"], LONG)

    def test_4h_and_1h_aligned_downtrend_is_short(self):
        rows = candles(220, price=180.0, step=3600, rng=0.25, drift=-0.20)
        trend = aligned_trend(rows)
        self.assertEqual(trend["4h"], SHORT)
        self.assertEqual(trend["1h"], SHORT)
        self.assertEqual(trend["direction"], SHORT)

    def test_unaligned_timeframes_are_neutral(self):
        rows = candles(220, price=180.0, step=3600, rng=0.25, drift=-0.20)
        # A recently weakening / mixed 1h regime cannot authorize a trade
        # against the still bearish 4h trend. The combined result stays neutral.
        base = rows[-20]["close"]
        for j, row in enumerate(rows[-20:]):
            value = base + j * 0.8
            row.update(open=value - 0.1, high=value + 0.2, low=value - 0.2, close=value)
        trend = aligned_trend(rows)
        self.assertEqual(trend["4h"], "NEUTRAL")
        self.assertEqual(trend["1h"], LONG)
        self.assertEqual(trend["direction"], "NEUTRAL")


class EntryConfirmationTests(unittest.TestCase):
    def test_long_requires_breakout_and_volume(self):
        rows = candles(40, step=900, rng=0.1)
        rows[-1] = {"time": rows[-1]["time"], "open": 100.1, "high": 102.0,
                    "low": 99.9, "close": 101.8, "volume": 200.0}
        ok, ratio, triggers = _confirm_15m(LONG, rows)
        self.assertTrue(ok)
        self.assertGreaterEqual(ratio, config.MIN_15M_VOLUME_RATIO)
        self.assertIn("break_15m", triggers)
        self.assertIn("volume_confirm_15m", triggers)

    def test_short_requires_breakdown_and_volume(self):
        rows = candles(40, step=900, rng=0.1)
        rows[-1] = {"time": rows[-1]["time"], "open": 99.9, "high": 100.1,
                    "low": 98.0, "close": 98.2, "volume": 200.0}
        ok, ratio, triggers = _confirm_15m(SHORT, rows)
        self.assertTrue(ok)
        self.assertGreaterEqual(ratio, config.MIN_15M_VOLUME_RATIO)

    def test_low_volume_rejects_breakout(self):
        rows = candles(40, step=900, rng=0.1)
        rows[-1] = {"time": rows[-1]["time"], "open": 100.1, "high": 102.0,
                    "low": 99.9, "close": 101.8, "volume": 50.0}
        ok, _, _ = _confirm_15m(LONG, rows)
        self.assertFalse(ok)


class PipelineTests(unittest.TestCase):
    def _market_inputs(self):
        one_hour = candles(220, price=100.0, step=3600, rng=0.4, drift=0.25)
        base_price = one_hour[-1]["close"] - 11.9
        fifteen = []
        start = int(1_700_000_000 // 900 * 900)
        for i in range(120):
            value = base_price + i * 0.1
            fifteen.append({
                "time": float(start + i * 900), "open": value - 0.03,
                "high": value + 0.3, "low": value - 0.3,
                "close": value, "volume": 100.0,
            })
        last = fifteen[-1]
        base = last["close"]
        last.update(open=base - 0.05, high=base + 0.45,
                    low=base - 0.35, close=base + 0.4, volume=250.0)
        ticker = {"symbol": "TESTUSDT", "last_price": last["close"],
                  "turnover_usdt": 50_000_000.0, "bid": None, "ask": None}
        btc_down = candles(220, price=200.0, step=3600, rng=0.4, drift=-0.25)
        return ticker, fifteen, one_hour, btc_down

    def test_confirmed_coin_long_not_vetoed_by_opposing_bitcoin(self):
        ticker, fifteen, one_hour, btc_down = self._market_inputs()
        candidate, reject, detail = evaluate_symbol(
            "TESTUSDT", ticker, [], fifteen, one_hour, {}, None,
            block_long=True, btc_c1h=btc_down,
        )
        self.assertIsNone(candidate)
        self.assertEqual(reject, "consensus_rejected")
        self.assertIn("valid=", detail)

    def test_turnover_below_20m_is_rejected(self):
        ticker, fifteen, one_hour, btc_down = self._market_inputs()
        ticker["turnover_usdt"] = 19_999_999.0
        candidate, reject, _ = evaluate_symbol(
            "TESTUSDT", ticker, [], fifteen, one_hour, {}, None, btc_c1h=btc_down
        )
        self.assertIsNone(candidate)
        self.assertEqual(reject, "below_turnover")

    def test_opposing_timeframes_block_signal(self):
        ticker, fifteen, one_hour, btc_down = self._market_inputs()
        downtrend = candles(220, price=180.0, step=3600, rng=0.4, drift=-0.25)
        candidate, reject, _ = evaluate_symbol(
            "TESTUSDT", ticker, [], fifteen, downtrend, {}, None, btc_c1h=btc_down
        )
        self.assertIsNone(candidate)
        self.assertEqual(reject, "entry_confirmation_rejected")


class TriggerCompatibilityTests(unittest.TestCase):
    def test_triggers_are_15m_only(self):
        trig = early_triggers(LONG, candles(80, step=900))
        self.assertFalse(any(t.endswith("_5m") for t in trig))


class TrackerTests(unittest.TestCase):
    def _sig(self, direction=LONG):
        if direction == LONG:
            return {"direction": LONG, "entry": 100.0, "sl": 98.0, "sl_initial": 98.0,
                    "tp1": 102.0, "tp2": 103.6, "tp3": 105.2,
                    "created_at": 0.0, "activated_at": 0.0,
                    "checked_until": 0.0, "tp_hit": 0, "status": OPEN}
        return {"direction": SHORT, "entry": 100.0, "sl": 102.0, "sl_initial": 102.0,
                "tp1": 98.0, "tp2": 96.4, "tp3": 94.8,
                "created_at": 0.0, "activated_at": 0.0,
                "checked_until": 0.0, "tp_hit": 0, "status": OPEN}

    def test_long_tp1_moves_remaining_stop_to_breakeven(self):
        sig = self._sig()
        ev = evaluate(sig, [{"time": 60, "open": 100, "high": 102.2, "low": 99.5, "close": 102}], 120.0)
        self.assertEqual([x[0] for x in ev], ["TP1"])
        self.assertEqual(sig["tp_hit"], 1)
        self.assertEqual(sig["sl"], 100.0)
        self.assertEqual(sig["status"], OPEN)

    def test_only_one_target_is_credited_per_candle(self):
        sig = self._sig()
        ev = evaluate(sig, [{"time": 60, "open": 100, "high": 106, "low": 99.5, "close": 105}], 120.0)
        self.assertEqual([x[0] for x in ev], ["TP1"])
        self.assertEqual(sig["tp_hit"], 1)

    def test_be_after_tp1_preserves_partial_profit(self):
        sig = self._sig()
        evaluate(sig, [{"time": 60, "open": 100, "high": 102.2, "low": 99.5, "close": 102}], 120.0)
        ev = evaluate(sig, [{"time": 120, "open": 101, "high": 101.2, "low": 99.8, "close": 100}], 180.0)
        self.assertEqual([x[0] for x in ev], ["BE"])
        self.assertEqual(sig["status"], CLOSED)
        self.assertAlmostEqual(r_multiple(sig, "BE", 100.0), 0.4, places=6)

    def test_three_targets_produce_1_72R(self):
        sig = self._sig()
        bars = [
            {"time": 60, "open": 100, "high": 102.2, "low": 99.5, "close": 102},
            {"time": 120, "open": 102.1, "high": 103.8, "low": 101.8, "close": 103.7},
            {"time": 180, "open": 103.7, "high": 105.4, "low": 103.5, "close": 105.3},
        ]
        all_events = []
        for idx, bar in enumerate(bars):
            all_events += evaluate(sig, [bar], (idx + 2) * 60.0)
        self.assertEqual([x[0] for x in all_events], ["TP1", "TP2", "TP3"])
        self.assertEqual(sig["status"], CLOSED)
        self.assertAlmostEqual(r_multiple(sig, "TP3", 105.2), 1.72, places=6)

    def test_stop_wins_inside_same_candle(self):
        sig = self._sig()
        ev = evaluate(sig, [{"time": 60, "open": 100, "high": 106, "low": 97, "close": 100}], 120.0)
        self.assertEqual(ev[0][0], "SL")

    def test_short_take_profit(self):
        sig = self._sig(SHORT)
        ev = evaluate(sig, [{"time": 60, "open": 100, "high": 100.5, "low": 97.5, "close": 98}], 120.0)
        self.assertEqual(ev[0][0], "TP1")

    def test_limit_activation_when_entry_only_touched(self):
        sig = self._sig()
        sig.update(status=PENDING, entry=99.0, tp1=102.0, created_at=100.0)
        candles_1m = [{"time": 160.0, "open": 100, "high": 100.5, "low": 98.8, "close": 99.2}]
        active, reason = _limit_activation(sig, candles_1m, 99.2, 200.0, 60.0)
        self.assertTrue(active)
        self.assertIsNone(reason)
        self.assertEqual(sig["status"], OPEN)

    def test_limit_cancelled_if_target_and_entry_touch_same_candle(self):
        sig = self._sig()
        sig.update(status=PENDING, entry=99.0, tp1=102.0, created_at=100.0)
        candles_1m = [{"time": 160.0, "open": 100, "high": 102.5, "low": 98.8, "close": 101}]
        active, reason = _limit_activation(sig, candles_1m, 101.0, 200.0, 60.0)
        self.assertFalse(active)
        self.assertEqual(reason, "LIMIT_CANCELLED_TARGET_MISSED")

    def test_limit_expires_after_configured_two_hours(self):
        self.assertEqual(config.PENDING_LIMIT_MAX_HOURS, 2.0)


    def test_limit_fill_and_stop_in_same_candle_counts_as_stop(self):
        sig = self._sig(LONG)
        sig.update(status=PENDING, created_at=100.0, entry=100.0, sl=98.0,
                   tp1=102.0, tp2=103.6, tp3=105.2)
        candle = {"time": 120.0, "open": 100.5, "high": 101.0,
                  "low": 97.5, "close": 98.5, "volume": 10.0}
        activated, reason = _limit_activation(sig, [candle], None, 200.0, 60.0)
        self.assertTrue(activated)
        self.assertIsNone(reason)
        self.assertTrue(sig.get("activation_stop_hit"))

    def test_tracker_time_exits_at_observed_market_price_after_two_hours(self):
        now = 1_800_000.0
        sig = self._sig(LONG)
        sig.update(
            symbol="TESTUSDT", api_symbol="TESTUSDT", entry_type="MARKET",
            batch_id="B1", status=OPEN, created_at=now - 8000,
            activated_at=now - 7201, checked_until=now - 7201, rev=now - 7201,
            sl=98.0, sl_initial=98.0, tp1=102.0, tp2=103.6, tp3=105.2,
        )

        class FakeClient:
            def get_klines(self, symbol, interval, limit):
                return []

        state = {"tracked_signals": {"sig1": sig}, "active_batch_id": "B1", "stats": {}}
        messages = []
        with patch.object(tracker.time, "time", return_value=now), \
             patch.object(tracker, "finalize_close", return_value=None):
            check_tracked(
                state, FakeClient(), {"TESTUSDT": {"last_price": 100.5}},
                messages.append,
            )
        self.assertEqual(sig["status"], CLOSED)
        self.assertEqual(sig["result"], "TIME_EXIT")
        self.assertEqual(sig["exit_price"], 100.5)
        self.assertTrue(any("نتیجه در قیمت بازار ثبت شد" in m for m in messages))
        self.assertTrue(any("سفارش فروش/بستن پوزیشن واقعی" in m for m in messages))
        self.assertIsNone(state["active_batch_id"])

    def test_batch_summary_waits_until_every_signal_terminal(self):
        state = {"tracked_signals": {
            "a": {"batch_id": "B1", "status": CLOSED, "symbol": "AAAUSDT", "direction": LONG,
                  "result": "TP3", "entry": 100, "sl_initial": 98, "tp_hit": 3,
                  "tp1": 102, "tp2": 103.6, "tp3": 105.2, "exit_price": 105.2},
            "b": {"batch_id": "B1", "status": OPEN, "symbol": "BBBUSDT", "direction": LONG},
        }}
        self.assertIsNone(_batch_summary(state, "B1"))
        state["tracked_signals"]["b"].update(status=CANCELLED, result="LIMIT_CANCELLED_TIMEOUT")
        summary = _batch_summary(state, "B1")
        self.assertIn("گزارش نهایی دوره سیگنال‌ها", summary)
        self.assertIn("لیمیت‌های لغوشده", summary)


class SelectionTests(unittest.TestCase):
    def test_selects_at_most_three_and_one_limit(self):
        candidates = [
            {"symbol": "AAAUSDT", "direction": LONG, "quality_score": 99,
             "master_vote": {"consensus_pct": 99}, "ticker": {"turnover_usdt": 90},
             "entry_options": [{"entry_type": "LIMIT", "risk": {"entry": 10}, "quality_score": 99}]},
            {"symbol": "BBBUSDT", "direction": LONG, "quality_score": 98,
             "master_vote": {"consensus_pct": 98}, "ticker": {"turnover_usdt": 80},
             "entry_options": [{"entry_type": "LIMIT", "risk": {"entry": 20}, "quality_score": 98}]},
            {"symbol": "CCCUSDT", "direction": SHORT, "quality_score": 97,
             "master_vote": {"consensus_pct": 97}, "ticker": {"turnover_usdt": 70},
             "entry_options": [{"entry_type": "MARKET", "risk": {"entry": 30}, "quality_score": 97}]},
            {"symbol": "DDDUSDT", "direction": LONG, "quality_score": 96,
             "master_vote": {"consensus_pct": 96}, "ticker": {"turnover_usdt": 60},
             "entry_options": [{"entry_type": "MARKET", "risk": {"entry": 40}, "quality_score": 96}]},
            {"symbol": "EEEUSDT", "direction": SHORT, "quality_score": 95,
             "master_vote": {"consensus_pct": 95}, "ticker": {"turnover_usdt": 50},
             "entry_options": [{"entry_type": "MARKET", "risk": {"entry": 50}, "quality_score": 95}]},
        ]
        ranked = rank_entry_options(candidates)
        selected, capped = select_ranked_options(ranked, max_signals=10, max_limits=10, max_same_direction=3)
        self.assertEqual(len(selected), 3)
        self.assertEqual(sum(x["entry_type"] == "LIMIT" for x in selected), 1)
        self.assertEqual(len({x["symbol"] for x in selected}), 3)
        self.assertEqual(capped, 0)


class ConfigTests(unittest.TestCase):
    def test_signal_and_limit_caps(self):
        self.assertLessEqual(config.MAX_SIGNALS_PER_SCAN, 3)
        self.assertLessEqual(config.MAX_LIMIT_SIGNALS_PER_SCAN, 1)
        self.assertEqual(config.TRACK_MAX_HOURS, 2.0)
        self.assertEqual(config.MIN_24H_TURNOVER_USDT, 20_000_000.0)
        self.assertAlmostEqual(sum(config.TP_ALLOCATION), 1.0)

    def test_btc_filter_is_penalty_not_hard_gate(self):
        self.assertGreaterEqual(config.BTC_FILTER_SOFT_PENALTY, 0.0)


if __name__ == "__main__":
    unittest.main()
