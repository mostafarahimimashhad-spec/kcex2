"""Regression tests for the rebuilt weighted strategy and signal tracker."""
from __future__ import annotations

import unittest
import os
from unittest.mock import patch

import config
import tracker
from analysis_engine import LONG, SHORT, NEUTRAL
import bot
from bot import eligible_contracts
from kcex_compat_client import KcexClient as PublicFuturesClient
from entry_planner import make_pullback_limit_entry
from pipeline import _select_setup
from tracker import CLOSED, OPEN, PENDING, check_tracked, prune_closed, evaluate


class WeightedStrategyTests(unittest.TestCase):
    def test_requested_weights_and_threshold(self):
        self.assertEqual(
            config.INDICATOR_VOTE_WEIGHT + config.SR_VOTE_WEIGHT
            + config.BTC_VOTE_WEIGHT + config.TREND_VOTE_WEIGHT,
            100.0,
        )
        self.assertEqual(config.INDICATOR_VOTE_WEIGHT, 20.0)
        self.assertEqual(config.SR_VOTE_WEIGHT, 40.0)
        self.assertEqual(config.BTC_VOTE_WEIGHT, 10.0)
        self.assertEqual(config.TREND_VOTE_WEIGHT, 30.0)
        # The workflow intentionally supplies its own threshold (70); the
        # runtime must honor that value rather than silently overriding it.
        self.assertAlmostEqual(
            config.MIN_MASTER_SCORE, float(os.getenv("MIN_MASTER_SCORE", "75"))
        )

    def test_continuation_setup_requires_directional_htf_alignment(self):
        setup = _select_setup(
            {"1h": LONG, "4h": LONG},
            {"bos": "NONE", "sweep": "NONE"},
            {"bos": "NONE", "sweep": "NONE"},
        )
        self.assertEqual(setup, (LONG, "CONTINUATION", 100.0))

    def test_neutral_four_hour_can_support_reduced_continuation_vote(self):
        setup = _select_setup(
            {"1h": SHORT, "4h": NEUTRAL},
            {"bos": "NONE", "sweep": "NONE"},
            {"bos": "NONE", "sweep": "NONE"},
        )
        self.assertEqual(setup, (SHORT, "CONTINUATION", 80.0))

    def test_reversal_requires_confirmed_choch_against_four_hour(self):
        confirmed = _select_setup(
            {"1h": SHORT, "4h": LONG},
            {"bos": "CHOCH_SHORT", "sweep": "NONE"},
            {"bos": "BOS_SHORT", "sweep": "NONE"},
        )
        rejected = _select_setup(
            {"1h": SHORT, "4h": LONG},
            {"bos": "BOS_SHORT", "sweep": "NONE"},
            {"bos": "BOS_SHORT", "sweep": "NONE"},
        )
        self.assertEqual(confirmed, (SHORT, "REVERSAL", 78.0))
        self.assertIsNone(rejected)

    def test_neutral_one_hour_reversal_needs_lower_tf_structure(self):
        setup = _select_setup(
            {"1h": NEUTRAL, "4h": SHORT},
            {"bos": "CHOCH_LONG", "sweep": "NONE"},
            {"bos": "BOS_LONG", "sweep": "NONE"},
        )
        self.assertEqual(setup, (LONG, "REVERSAL", 72.0))


    def test_mexc_public_api_is_direct_default_and_uses_current_contract_route(self):
        with patch.object(config, "MARKET_DATA_PROVIDER", "MEXC"):
            client = PublicFuturesClient()
        self.assertTrue(client._primary_down)
        self.assertTrue(client.using_fallback)
        calls = []
        def fake_get(path, params=None, bases=None):
            calls.append(path)
            if path == "/contract/detail/country":
                return {"data": [{"symbol": "ETH_USDT", "quoteCoin": "USDT", "settleCoin": "USDT"}]}
            raise AssertionError(f"unexpected endpoint {path}")
        with patch.object(client, "_get", side_effect=fake_get):
            rows = client.get_contracts()
        self.assertEqual(calls, ["/contract/detail/country"])
        self.assertEqual(rows[0]["symbol"], "ETH_USDT")

    def test_mexc_contract_route_falls_back_to_legacy_detail_path(self):
        with patch.object(config, "MARKET_DATA_PROVIDER", "MEXC"):
            client = PublicFuturesClient()
        calls = []
        # The client catches only its own API exception for the legacy retry.
        from kcex_compat_client import KcexAPIError
        def compatible_get(path, params=None, bases=None):
            calls.append(path)
            if path == "/contract/detail/country":
                raise KcexAPIError("current route unavailable")
            return {"data": [{"symbol": "SOL_USDT"}]}
        with patch.object(client, "_get", side_effect=compatible_get):
            rows = client.get_contracts()
        self.assertEqual(calls, ["/contract/detail/country", "/contract/detail"])
        self.assertEqual(rows[0]["symbol"], "SOL_USDT")

    def test_limit_entry_uses_15m_level_but_1h_risk_structure(self):
        candles = []
        for i in range(25):
            close = 100.0 + i * 0.01
            candles.append({"time": i * 900, "open": close - 0.05, "high": close + 0.10,
                            "low": close - 0.10, "close": close, "volume": 10.0})
        fake_risk = {"entry": 99.1, "sl": 97.0, "tp1": 102.0, "risk_pct": 2.1}
        with patch("entry_planner.make_risk_levels", return_value=fake_risk) as make_risk:
            plan = make_pullback_limit_entry(
                LONG, candles, 1.0, 99.0, 120.0, 100.2,
                risk_atr=3.0, risk_support=97.0, risk_resistance=120.0,
            )
        self.assertIsNotNone(plan)
        args = make_risk.call_args.args
        self.assertEqual(args[2:], (3.0, 97.0, 120.0))

    def test_non_crypto_contract_types_are_excluded_but_missing_type_is_kept(self):
        contracts = [
            {"symbol": "BTC_USDT", "state": 0, "quoteCoin": "USDT", "settleCoin": "USDT"},
            {"symbol": "ETH_USDT", "state": 0, "quoteCoin": "USDT", "settleCoin": "USDT", "typeLabel": 0},
            {"symbol": "ABC_USDT", "state": 0, "quoteCoin": "USDT", "settleCoin": "USDT", "typeLabel": 1},
            {"symbol": "XYZ_USDT", "state": 0, "quoteCoin": "USDT", "settleCoin": "USDT", "typeLabel": 2},
            {"symbol": "ALT_USDT", "state": 0, "quoteCoin": "USDT", "settleCoin": "USDT"},
        ]
        eligible, reasons = eligible_contracts(contracts)
        self.assertIn("ETHUSDT", eligible)
        self.assertIn("ALTUSDT", eligible)
        self.assertNotIn("ABCUSDT", eligible)
        self.assertNotIn("XYZUSDT", eligible)
        self.assertEqual(reasons["non_crypto_instrument"], 2)


class TrackerReliabilityTests(unittest.TestCase):
    def _signal(self, now: float, status: str = OPEN) -> dict:
        return {
            "symbol": "TESTUSDT", "api_symbol": "TEST_USDT", "direction": LONG,
            "entry_type": "MARKET", "entry": 100.0, "sl": 98.0, "sl_initial": 98.0,
            "tp1": 102.0, "tp2": 104.0, "tp3": 106.0,
            "status": status, "tp_hit": 0, "created_at": now - 3600,
            "activated_at": now - 3600, "checked_until": now - 300,
            "rev": now - 300, "closed_at": None, "result": None,
            "batch_id": "B1", "trade_date": "2026-12-14",
        }

    def test_evaluate_does_not_advance_cursor_without_bars(self):
        sig = self._signal(1_800_000.0)
        before = sig["checked_until"]
        self.assertEqual(evaluate(sig, [], 1_800_600.0), [])
        self.assertEqual(sig["checked_until"], before)

    def test_evaluate_advances_only_to_latest_real_candle_end(self):
        sig = self._signal(1_800_000.0)
        before = sig["checked_until"]
        candles = [{"time": 1_799_940.0, "open": 100.0, "high": 100.5,
                    "low": 99.5, "close": 100.1, "volume": 10.0}]
        evaluate(sig, candles, 1_900_000.0, step=60.0)
        self.assertEqual(sig["checked_until"], 1_800_000.0)
        self.assertGreater(sig["checked_until"], before)

    def test_data_fetch_failure_keeps_cursor_and_does_not_close_signal(self):
        now = 1_800_000.0
        sig = self._signal(now)
        cursor = sig["checked_until"]

        class OfflineClient:
            def get_klines(self, symbol, interval, limit):
                raise RuntimeError("network unavailable")

        state = {"tracked_signals": {"sig": sig}, "stats": {}}
        with patch.object(tracker.time, "time", return_value=now), \
             patch.object(config, "TELEGRAM_SEND_DELAY_SECONDS", 0):
            check_tracked(state, OfflineClient(), {"TESTUSDT": {"last_price": 100.5}}, lambda _: None)
        self.assertEqual(sig["status"], OPEN)
        self.assertEqual(sig["checked_until"], cursor)

    def test_closed_signal_retries_failed_telegram_event_next_run(self):
        now = 1_800_000.0
        sig = self._signal(now)
        sig["checked_until"] = now - 120
        sig["tp1"] = 101.0
        candle = {"time": now - 120, "open": 100.0, "high": 101.2,
                  "low": 99.8, "close": 101.1, "volume": 100.0}

        class Client:
            def get_klines(self, symbol, interval, limit):
                return [candle]

        state = {"tracked_signals": {"sig": sig}, "stats": {}}
        attempts = {"count": 0}
        def fail_once(message: str):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("Telegram down")
        with patch.object(tracker.time, "time", return_value=now), \
             patch.object(config, "TELEGRAM_SEND_DELAY_SECONDS", 0):
            check_tracked(state, Client(), {}, fail_once)
            self.assertEqual(sig["status"], OPEN)  # TP1 is partial because TP2/TP3 remain
            self.assertTrue(sig.get("pending_notifications"))
            delivered = []
            check_tracked(state, Client(), {}, delivered.append)
        self.assertEqual(len(delivered), 1)
        self.assertFalse(sig.get("pending_notifications"))

    def test_tracker_backfills_missed_minute_candles_before_advancing_cursor(self):
        now = 1_800_000.0
        sig = self._signal(now)
        sig["checked_until"] = now - 900
        sig["tp1"] = 101.0
        bars = []
        for timestamp in range(int(now - 900), int(now), 60):
            high = 101.2 if timestamp == int(now - 900) else 100.5
            bars.append({"time": float(timestamp), "open": 100.2, "high": high,
                         "low": 100.1, "close": 100.3, "volume": 10.0})

        class Client:
            def get_klines(self, symbol, interval, limit):
                return bars[-2:]
            def get_klines_range(self, symbol, interval, start, end, chunk=240):
                self.range_called = (symbol, interval, start, end, chunk)
                return bars

        client = Client()
        state = {"tracked_signals": {"sig": sig}, "stats": {}}
        with patch.object(tracker.time, "time", return_value=now), \
             patch.object(config, "TELEGRAM_SEND_DELAY_SECONDS", 0):
            check_tracked(state, client, {}, lambda _: None)
        self.assertEqual(state["stats"]["tp1"], 1)
        self.assertEqual(sig["checked_until"], now)
        self.assertEqual(client.range_called[1], "Min1")

    def test_terminal_signal_notification_is_retried_without_live_positions(self):
        now = 1_800_000.0
        sig = self._signal(now, CLOSED)
        sig.update({"closed_at": now - 60, "pending_notifications": [
            {"text": "missed SL event", "created_at": now - 60}
        ]})

        class Client:
            def get_tickers(self):
                raise RuntimeError("ticker endpoint down")

        state = {"tracked_signals": {"sig": sig}, "active_batch_id": None, "stats": {}}
        delivered = []
        with patch.object(config, "TRACKING_ENABLED", True), \
             patch.object(config, "TELEGRAM_SEND_DELAY_SECONDS", 0), \
             patch.object(bot, "load_state", return_value=state), \
             patch.object(bot, "save_state", return_value=None), \
             patch.object(bot, "send_with_retry", side_effect=delivered.append), \
             patch.object(tracker.time, "time", return_value=now):
            bot.run_tracking_only(Client())
        self.assertEqual(delivered, ["missed SL event"])
        self.assertFalse(sig.get("pending_notifications"))

    def test_terminal_signal_with_pending_notice_is_not_pruned(self):
        now = 1_800_000.0
        sig = self._signal(now, CLOSED)
        sig.update({"closed_at": 1.0, "pending_notifications": [{"text": "missed event", "created_at": 1.0}]})
        state = {"tracked_signals": {"sig": sig}, "active_batch_id": None}
        with patch.object(config, "TRACK_CLOSED_KEEP_HOURS", -1):
            prune_closed(state)
        self.assertIn("sig", state["tracked_signals"])

    def test_daily_flatten_is_disabled_by_default(self):
        now = 1_800_000.0
        sig = self._signal(now)
        class EmptyClient:
            def get_klines(self, symbol, interval, limit):
                return []
        state = {"tracked_signals": {"sig": sig}, "stats": {}}
        with patch.object(config, "DAILY_FLATTEN_ENABLED", False), \
             patch.object(tracker.time, "time", return_value=now):
            self.assertFalse(tracker.daily_flat_time_reached(now))
            check_tracked(state, EmptyClient(), {"TESTUSDT": {"last_price": 100.5}}, lambda _: None)
        self.assertEqual(sig["status"], OPEN)


    def test_tracking_runs_even_when_ticker_endpoint_is_down(self):
        now = 1_800_000.0
        sig = self._signal(now)
        sig["checked_until"] = now - 120
        sig["tp1"] = 101.0
        candle = {"time": now - 120, "open": 100.0, "high": 101.2,
                  "low": 99.8, "close": 101.1, "volume": 100.0}
        class Client:
            def get_tickers(self):
                raise RuntimeError("ticker endpoint down")
            def get_klines(self, symbol, interval, limit):
                return [candle]
        state = {"tracked_signals": {"sig": sig}, "stats": {}}
        notices = []
        with patch.object(config, "TRACKING_ENABLED", True), \
             patch.object(config, "TELEGRAM_SEND_DELAY_SECONDS", 0), \
             patch.object(tracker.time, "time", return_value=now), \
             patch.object(bot, "load_state", return_value=state), \
             patch.object(bot, "save_state", return_value=None), \
             patch.object(bot, "send_with_retry", side_effect=notices.append):
            bot.run_tracking_only(Client())
        self.assertEqual(state["stats"]["tp1"], 1)
        self.assertTrue(any("TP1" in msg for msg in notices))

    def test_pending_order_does_not_advance_cursor_without_data_or_touch(self):
        now = 1_800_000.0
        sig = self._signal(now, PENDING)
        sig.update({"entry_type": "LIMIT", "entry": 99.0, "tp1": 102.0,
                    "activated_at": None, "checked_until": now - 300})
        cursor = sig["checked_until"]
        class OfflineClient:
            def get_klines(self, symbol, interval, limit):
                raise RuntimeError("offline")
        state = {"tracked_signals": {"sig": sig}, "stats": {}}
        with patch.object(tracker.time, "time", return_value=now):
            check_tracked(state, OfflineClient(), {"TESTUSDT": {"last_price": 100.0}}, lambda _: None)
        self.assertEqual(sig["status"], PENDING)
        self.assertEqual(sig["checked_until"], cursor)


if __name__ == "__main__":
    unittest.main()
