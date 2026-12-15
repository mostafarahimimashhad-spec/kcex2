"""Regression tests for the trend-aligned, staged-target signal system.

Run: python -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from analysis_engine import LONG, SHORT, make_risk_levels
from entry_planner import early_triggers
from pipeline import evaluate_symbol
from tracker import (
    OPEN, PENDING, CLOSED, CANCELLED, evaluate,
    _limit_activation, r_multiple, _batch_summary, check_tracked, add_tracked,
    daily_flat_time_reached,
)
import tracker
from unittest.mock import patch
from trend_filters import aligned_trend
from signal_selection import rank_entry_options, select_ranked_options
from state_manager import _merge_tracked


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
        for index, multiple in enumerate(config.TP_R_MULTIPLIERS, start=1):
            self.assertAlmostEqual((r[f"tp{index}"] - 100.0) / risk, multiple, places=6)

    def test_short_stop_at_least_min_atr_and_three_targets(self):
        r = make_risk_levels(SHORT, 100.0, 1.0, 80.0, 100.1)
        self.assertIsNotNone(r)
        self.assertGreaterEqual((r["sl"] - 100.0) / 1.0, config.MIN_STOP_ATR_MULT - 1e-9)
        self.assertLess(r["tp1"], 100.0)
        risk = r["sl"] - 100.0
        for index, multiple in enumerate(config.TP_R_MULTIPLIERS, start=1):
            self.assertAlmostEqual((100.0 - r[f"tp{index}"]) / risk, multiple, places=6)

    def test_no_room_does_not_reject_and_keeps_tp1(self):
        r = make_risk_levels(LONG, 100.0, 1.0, 98.0, 100.5)
        self.assertIsNotNone(r)
        self.assertIn("tp1", r)

    def test_tp2_and_tp3_are_optional_when_structure_room_is_limited(self):
        baseline = make_risk_levels(LONG, 100.0, 1.0, 99.0, 150.0)
        self.assertIsNotNone(baseline)
        risk = 100.0 - baseline["sl"]
        limited = make_risk_levels(LONG, 100.0, 1.0, 99.0, 100.0 + risk * 1.5)
        self.assertIsNotNone(limited)
        self.assertIn("tp1", limited)
        self.assertNotIn("tp2", limited)
        self.assertNotIn("tp3", limited)

    def test_tp2_can_exist_without_tp3(self):
        baseline = make_risk_levels(SHORT, 100.0, 1.0, 50.0, 101.0)
        self.assertIsNotNone(baseline)
        risk = baseline["sl"] - 100.0
        limited = make_risk_levels(SHORT, 100.0, 1.0, 100.0 - risk * 2.0, 101.0)
        self.assertIsNotNone(limited)
        self.assertIn("tp1", limited)
        self.assertIn("tp2", limited)
        self.assertNotIn("tp3", limited)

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

    def test_add_tracked_requires_tp1_and_accepts_missing_later_targets(self):
        state = {}
        key = add_tracked(
            state, "AAAUSDT", "AAAUSDT", LONG,
            {"entry": 100.0, "sl": 98.0, "tp1": 102.0}, batch_id="B1",
        )
        tracked = state["tracked_signals"][key]
        self.assertEqual(tracked["tp1"], 102.0)
        self.assertNotIn("tp2", tracked)
        self.assertNotIn("tp3", tracked)
        with self.assertRaises(ValueError):
            add_tracked(state, "BBBUSDT", "BBBUSDT", LONG,
                        {"entry": 100.0, "sl": 98.0}, batch_id="B2")

    def test_tp1_only_closes_trade_and_realizes_full_size(self):
        sig = self._sig(LONG)
        sig.pop("tp2")
        sig.pop("tp3")
        ev = evaluate(sig, [{"time": 60, "open": 100, "high": 102.2, "low": 99.5, "close": 102}], 120.0)
        self.assertEqual([x[0] for x in ev], ["TP1"])
        self.assertEqual(sig["status"], CLOSED)
        self.assertEqual(sig["result"], "TP1")
        self.assertAlmostEqual(r_multiple(sig, "TP1", 102.0), 1.0, places=6)

    def test_two_targets_allocate_remaining_size_to_tp2(self):
        sig = self._sig(LONG)
        sig.pop("tp3")
        sig["tp_hit"] = 1
        sig["sl"] = 100.0
        self.assertAlmostEqual(r_multiple(sig, "TIME_EXIT", 100.0), 0.4, places=6)
        self.assertAlmostEqual(r_multiple(sig, "DAY_END", 100.0), 0.4, places=6)
        ev = evaluate(sig, [{"time": 120, "open": 102.1, "high": 103.8, "low": 101.8, "close": 103.7}], 180.0)
        self.assertEqual([x[0] for x in ev], ["TP2"])
        self.assertEqual(sig["status"], CLOSED)
        self.assertAlmostEqual(r_multiple(sig, "TP2", 103.6), 1.48, places=6)

    def test_daily_cutoff_closes_open_trade_and_sends_daily_summary(self):
        trade_day = "2026-12-14"
        cutoff = datetime(2026, 12, 14, 23, 56, tzinfo=ZoneInfo("Europe/Helsinki"))
        now = cutoff.timestamp()
        sig = self._sig(LONG)
        sig.update(
            symbol="TESTUSDT", api_symbol="TESTUSDT", entry_type="MARKET",
            batch_id="B1", status=OPEN, created_at=now - 5000,
            activated_at=now - 5000, checked_until=now - 300,
            rev=now - 300, trade_date=trade_day,
        )

        class FakeClient:
            def get_klines(self, symbol, interval, limit):
                return []

        state = {"tracked_signals": {"sig1": sig}, "active_batch_id": "B1", "stats": {}}
        messages = []
        with patch.object(config, "DAILY_FLATTEN_ENABLED", True), \
             patch.object(config, "DAILY_REPORTS_ENABLED", True), \
             patch.object(config, "TELEGRAM_SEND_DELAY_SECONDS", 0), \
             patch.object(tracker.time, "time", return_value=now), \
             patch.object(tracker, "finalize_close", return_value=None):
            check_tracked(state, FakeClient(), {"TESTUSDT": {"last_price": 100.5}}, messages.append)

        with patch.object(config, "DAILY_FLATTEN_ENABLED", True):
            self.assertTrue(daily_flat_time_reached(now))
        self.assertEqual(sig["status"], CLOSED)
        self.assertEqual(sig["result"], "DAY_END")
        self.assertEqual(sig["exit_price"], 100.5)
        self.assertIn(trade_day, state["daily_reported_dates"])
        self.assertIsNone(state["active_batch_id"])
        self.assertTrue(any("پایان روز" in message for message in messages))
        self.assertTrue(any("گزارش پایان روز" in message for message in messages))

    def test_tracker_does_not_time_exit_after_two_hours(self):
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
        self.assertEqual(sig["status"], OPEN)
        self.assertNotEqual(sig.get("result"), "TIME_EXIT")
        self.assertFalse(any("نتیجه در قیمت بازار ثبت شد" in m for m in messages))
        self.assertEqual(state["active_batch_id"], "B1")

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
    def test_ranker_rejects_signal_without_required_tp1(self):
        ranked = rank_entry_options([{
            "symbol": "AAAUSDT", "direction": LONG,
            "entry_options": [{"entry_type": "MARKET", "risk": {"entry": 100.0, "sl": 98.0}}],
        }])
        self.assertEqual(ranked, [])

    def test_signal_selection_has_no_total_or_limit_cap(self):
        candidates = [
            {"symbol": "AAAUSDT", "direction": LONG, "quality_score": 99,
             "master_vote": {"consensus_pct": 99}, "ticker": {"turnover_usdt": 90},
             "entry_options": [{"entry_type": "LIMIT", "risk": {"entry": 10, "tp1": 11}, "quality_score": 99}]},
            {"symbol": "BBBUSDT", "direction": LONG, "quality_score": 98,
             "master_vote": {"consensus_pct": 98}, "ticker": {"turnover_usdt": 80},
             "entry_options": [{"entry_type": "LIMIT", "risk": {"entry": 20, "tp1": 21}, "quality_score": 98}]},
            {"symbol": "CCCUSDT", "direction": SHORT, "quality_score": 97,
             "master_vote": {"consensus_pct": 97}, "ticker": {"turnover_usdt": 70},
             "entry_options": [{"entry_type": "MARKET", "risk": {"entry": 30, "tp1": 31}, "quality_score": 97}]},
            {"symbol": "DDDUSDT", "direction": LONG, "quality_score": 96,
             "master_vote": {"consensus_pct": 96}, "ticker": {"turnover_usdt": 60},
             "entry_options": [{"entry_type": "MARKET", "risk": {"entry": 40, "tp1": 41}, "quality_score": 96}]},
            {"symbol": "EEEUSDT", "direction": SHORT, "quality_score": 95,
             "master_vote": {"consensus_pct": 95}, "ticker": {"turnover_usdt": 50},
             "entry_options": [{"entry_type": "MARKET", "risk": {"entry": 50, "tp1": 51}, "quality_score": 95}]},
        ]
        ranked = rank_entry_options(candidates)
        selected, capped = select_ranked_options(ranked)
        self.assertEqual(len(selected), 5)
        self.assertEqual(sum(x["entry_type"] == "LIMIT" for x in selected), 2)
        self.assertEqual(len({x["symbol"] for x in selected}), 5)
        self.assertEqual(capped, 0)


class PersistenceTests(unittest.TestCase):
    def test_closed_signal_cannot_be_resurrected_by_stale_open_snapshot(self):
        merged = _merge_tracked(
            {"sig": {"status": "closed", "result": "SL", "rev": 100}},
            {"sig": {"status": "open", "rev": 200}},
        )
        self.assertEqual(merged["sig"]["status"], "closed")
        self.assertEqual(merged["sig"]["result"], "SL")

    def test_vote_journal_records_rejected_evaluations_and_migrates_schema(self):
        import csv
        import tempfile
        import evaluation_log
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "indicator_votes.csv"
            evaluation_log.append_rows([{
                "evaluation_id": "old", "accepted": False,
                "rejection_reason": "consensus_rejected",
                "indicator_votes": {"5m:ema_20_50": LONG},
            }], path)
            evaluation_log.append_rows([{
                "evaluation_id": "new", "accepted": True, "selected": True,
                "indicator_votes": {"flow:cvd": SHORT},
            }], path)
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["evaluation_id"] for row in rows], ["old", "new"])
            self.assertEqual(rows[0]["accepted"], "False")
            self.assertEqual(rows[0]["vote_5m_ema_20_50"], LONG)
            self.assertEqual(rows[1]["vote_flow_cvd"], SHORT)

    def test_signal_journal_persists_each_indicator_vote(self):
        import tempfile
        import signal_log
        with tempfile.TemporaryDirectory() as temp_dir:
            path = str(Path(temp_dir) / "signals.csv")
            with patch.object(config, "SIGNAL_LOG_FILE", path):
                signal_log.add_open({
                    "id": "sig-1", "symbol": "AAAUSDT", "direction": LONG,
                    "evaluation_id": "AAAUSDT:123", "indicator_votes": {
                        "5m:ema_9_21": LONG, "15m:macd_line": SHORT, "flow:cvd": None,
                    },
                })
                rows = signal_log.read_rows(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["vote_5m_ema_9_21"], LONG)
            self.assertEqual(rows[0]["vote_15m_macd_line"], SHORT)
            self.assertEqual(rows[0]["vote_flow_cvd"], "")


class ConfigTests(unittest.TestCase):
    def test_maximum_ten_signals_per_scan_is_configurable(self):
        self.assertEqual(config.MAX_SIGNALS_PER_SCAN, 10)
        for name in ("MAX_LIMIT_SIGNALS_PER_SCAN", "MAX_CANDIDATES_PER_SCAN",
                     "MAX_OPEN_SAME_DIRECTION"):
            self.assertFalse(hasattr(config, name))
        # The threshold is intentionally environment-configurable; only require
        # a valid non-negative value rather than assuming the default in CI.
        self.assertGreaterEqual(config.MIN_24H_TURNOVER_USDT, 0.0)
        self.assertEqual(config.MIN_WEIGHTED_DIRECTION_PCT, 55.0)
        self.assertAlmostEqual(sum(config.TP_ALLOCATION), 1.0)

    def test_consensus_threshold_and_bitcoin_exclusion(self):
        self.assertEqual(config.MIN_CONSENSUS_PCT, 60.0)
        self.assertTrue(config.is_excluded_symbol("BTCUSDT"))
        self.assertTrue(config.is_excluded_symbol("BTC_USDT"))
        self.assertFalse(config.is_excluded_symbol("ETHUSDT"))


if __name__ == "__main__":
    unittest.main()
