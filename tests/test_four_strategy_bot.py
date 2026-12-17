import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import bot


def setUpModule():
    # Legacy tests use a synthetic straight-line trend with flat volume:
    # turn the new volume/S-R filter off for them and keep the status message on.
    bot._saved = (bot.USE_SETUP_FILTER, bot.SEND_SCAN_STATUS)
    bot.USE_SETUP_FILTER = False
    bot.SEND_SCAN_STATUS = True


def tearDownModule():
    bot.USE_SETUP_FILTER, bot.SEND_SCAN_STATUS = bot._saved


class FourStrategyBotTests(unittest.TestCase):
    def test_strategy_set_is_the_existing_four_strategies(self):
        self.assertEqual(
            set(bot.STRATEGIES),
            {"EMA_12_26_D", "ADX_25_DI_D", "GOLDEN_DEATH_50_200_4H", "TRIPLE_EMA_10_20_50_4H"},
        )

    def test_state_from_entries_keeps_existing_state_until_opposite_entry(self):
        idx = pd.RangeIndex(5)
        long_entries = pd.Series([True, False, False, False, False], index=idx)
        short_entries = pd.Series([False, False, True, False, False], index=idx)
        self.assertEqual(bot.state_from_entries(long_entries, short_entries).tolist(), [1, 1, -1, -1, -1])

    def test_first_scan_announces_active_state_once(self):
        self.assertTrue(bot.should_emit_signal(None, 1))
        self.assertTrue(bot.should_emit_signal(None, -1))
        self.assertFalse(bot.should_emit_signal(None, 0))

    def test_same_direction_does_not_repeat(self):
        self.assertFalse(bot.should_emit_signal(1, 1))
        self.assertFalse(bot.should_emit_signal(-1, -1))

    def test_direction_change_creates_new_signal(self):
        self.assertTrue(bot.should_emit_signal(1, -1))
        self.assertTrue(bot.should_emit_signal(-1, 1))

    def test_neutral_state_does_not_create_alert(self):
        self.assertFalse(bot.should_emit_signal(1, 0))
        self.assertFalse(bot.should_emit_signal(-1, 0))

    def test_evaluate_symbol_bootstraps_current_trends_then_deduplicates(self):
        daily_index = pd.date_range("2025-01-01", periods=320, freq="D", tz="UTC")
        h4_index = pd.date_range("2026-01-01", periods=360, freq="4h", tz="UTC")

        def make_frame(index):
            close = np.linspace(10.0, 100.0, len(index))
            return pd.DataFrame(
                {
                    "open": close * 0.999,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "volume": np.full(len(index), 1000.0),
                },
                index=index,
            )

        daily = make_frame(daily_index)
        h4 = make_frame(h4_index)
        bot.reset_diagnostics()
        with patch("bot.fetch_klines", side_effect=[daily, h4]):
            signals, observed = bot.evaluate_symbol("BTC_USDT", {})
        self.assertTrue(signals)
        self.assertEqual(len(signals), 4)
        self.assertEqual(set(observed), {f"BTC_USDT:{key}" for key in bot.STRATEGIES})

        bot.reset_diagnostics()
        with patch("bot.fetch_klines", side_effect=[daily, h4]):
            repeated, observed_again = bot.evaluate_symbol("BTC_USDT", observed)
        self.assertEqual(repeated, [])
        self.assertEqual(observed_again, observed)

    def test_format_refresh_reissues_active_states_even_when_direction_is_unchanged(self):
        daily_index = pd.date_range("2025-01-01", periods=320, freq="D", tz="UTC")
        h4_index = pd.date_range("2026-01-01", periods=360, freq="4h", tz="UTC")

        def make_frame(index):
            close = np.linspace(10.0, 100.0, len(index))
            return pd.DataFrame(
                {
                    "open": close * 0.999,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "volume": np.full(len(index), 1000.0),
                },
                index=index,
            )

        daily, h4 = make_frame(daily_index), make_frame(h4_index)
        bot.reset_diagnostics()
        prior = {f"BTC_USDT:{key}": 1 for key in bot.STRATEGIES}
        with patch("bot.fetch_klines", side_effect=[daily, h4]):
            signals, observed = bot.evaluate_symbol("BTC_USDT", prior, force_refresh=True)
        self.assertEqual(len(signals), 4)
        self.assertTrue(all(signal["id"].endswith(":format-v2") for signal in signals))
        self.assertTrue(all(signal["entry"] > 0 and signal["stop_loss"] > 0 for signal in signals))

    def test_old_state_is_migrated_and_active_signals_are_reissued_once(self):
        daily_index = pd.date_range("2025-01-01", periods=320, freq="D", tz="UTC")
        h4_index = pd.date_range("2026-01-01", periods=360, freq="4h", tz="UTC")

        def make_frame(index):
            close = np.linspace(10.0, 100.0, len(index))
            return pd.DataFrame(
                {
                    "open": close * 0.999,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "volume": np.full(len(index), 1000.0),
                },
                index=index,
            )

        daily, h4 = make_frame(daily_index), make_frame(h4_index)
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "sent_signals.json"
            old_state = {
                "sent_ids": ["old-signal-id"],
                "last_states": {f"BTC_USDT:{key}": 1 for key in bot.STRATEGIES},
            }
            state_path.write_text(json.dumps(old_state), encoding="utf-8")
            with (
                patch.object(bot, "STATE_PATH", state_path),
                patch.object(bot, "SYMBOLS", ["BTC_USDT"]),
                patch("bot.fetch_klines", side_effect=[daily, h4]),
                patch("bot.send_telegram", return_value=True) as sender,
            ):
                bot.main()
                # One signal message plus one short open-signal status message.
                self.assertEqual(sender.call_count, 2)
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["signal_format_version"], 2)
            self.assertTrue(any(item.endswith(":format-v2") for item in saved["sent_ids"]))
            self.assertEqual(len(saved["active_trades"]), 1)

    def test_main_saves_delivered_states_and_does_not_repeat_them(self):
        daily_index = pd.date_range("2025-01-01", periods=320, freq="D", tz="UTC")
        h4_index = pd.date_range("2026-01-01", periods=360, freq="4h", tz="UTC")

        def make_frame(index):
            close = np.linspace(10.0, 100.0, len(index))
            return pd.DataFrame(
                {
                    "open": close * 0.999,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "volume": np.full(len(index), 1000.0),
                },
                index=index,
            )

        daily, h4 = make_frame(daily_index), make_frame(h4_index)
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "sent_signals.json"
            with (
                patch.object(bot, "STATE_PATH", state_path),
                patch.object(bot, "SYMBOLS", ["BTC_USDT"]),
                patch("bot.fetch_klines", side_effect=[daily, h4]),
                patch("bot.send_telegram", return_value=True) as sender,
            ):
                bot.main()
                # Four strategy alerts bundled for the symbol + one status message.
                self.assertEqual(sender.call_count, 2)

            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["sent_ids"]), 4)
            self.assertEqual(len(saved["last_states"]), 4)
            self.assertEqual(saved["signal_format_version"], 2)

            with (
                patch.object(bot, "STATE_PATH", state_path),
                patch.object(bot, "SYMBOLS", ["BTC_USDT"]),
                patch("bot.fetch_klines", side_effect=[daily, h4]),
                patch("bot.send_telegram", return_value=True) as sender,
            ):
                bot.main()
                # No new signals; only the open-signal status message is sent.
                self.assertEqual(sender.call_count, 1)
                self.assertIn("وضعیت سیگنال‌های باز", sender.call_args[0][0])



class VoteMajorityFilterTests(unittest.TestCase):
    @staticmethod
    def _sig(direction):
        return {"direction": direction}

    def test_tie_gives_no_signal(self):
        votes = {"EMA_12_26_D": 1, "ADX_25_DI_D": 1,
                 "GOLDEN_DEATH_50_200_4H": -1, "TRIPLE_EMA_10_20_50_4H": -1}
        sigs = [self._sig("LONG"), self._sig("SHORT")]
        self.assertEqual(bot.filter_by_vote_majority(sigs, votes), [])

    def test_one_vs_one_with_neutral_is_a_tie(self):
        votes = {"EMA_12_26_D": 1, "ADX_25_DI_D": -1,
                 "GOLDEN_DEATH_50_200_4H": 0, "TRIPLE_EMA_10_20_50_4H": 0}
        self.assertEqual(bot.filter_by_vote_majority([self._sig("LONG")], votes), [])

    def test_two_sided_keeps_only_majority(self):
        votes = {"EMA_12_26_D": 1, "ADX_25_DI_D": 1,
                 "GOLDEN_DEATH_50_200_4H": 1, "TRIPLE_EMA_10_20_50_4H": -1}
        out = bot.filter_by_vote_majority([self._sig("LONG"), self._sig("SHORT")], votes)
        self.assertEqual([s["direction"] for s in out], ["LONG"])

    def test_single_direction_passes(self):
        votes = {"EMA_12_26_D": -1, "ADX_25_DI_D": 0,
                 "GOLDEN_DEATH_50_200_4H": 0, "TRIPLE_EMA_10_20_50_4H": 0}
        out = bot.filter_by_vote_majority([self._sig("SHORT")], votes, min_agree=1)
        self.assertEqual(len(out), 1)

    def test_default_requires_three_of_four(self):
        votes = {"EMA_12_26_D": -1, "ADX_25_DI_D": -1,
                 "GOLDEN_DEATH_50_200_4H": 0, "TRIPLE_EMA_10_20_50_4H": 0}
        self.assertEqual(bot.MIN_AGREEING_STRATEGIES, 3)
        self.assertEqual(bot.filter_by_vote_majority([self._sig("SHORT")], votes), [])
        votes["GOLDEN_DEATH_50_200_4H"] = -1
        self.assertEqual(len(bot.filter_by_vote_majority([self._sig("SHORT")], votes)), 1)

    def test_min_agree_blocks_weak_majority(self):
        votes = {"EMA_12_26_D": 1, "ADX_25_DI_D": 0,
                 "GOLDEN_DEATH_50_200_4H": 0, "TRIPLE_EMA_10_20_50_4H": 0}
        self.assertEqual(bot.filter_by_vote_majority([self._sig("LONG")], votes, min_agree=3), [])


def _frame(n, volumes):
    index = pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC")
    close = np.full(n, 100.0)
    return pd.DataFrame(
        {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": volumes},
        index=index,
    )


class SetupFilterTests(unittest.TestCase):
    def setUp(self):
        self.h4 = _frame(60, np.r_[np.full(59, 1000.0), 2000.0])
        self.daily = _frame(60, np.full(60, 1000.0))

    def _run(self, direction, highs, lows, h4=None):
        with patch.object(bot, "find_sr_levels", return_value=(highs, lows)):
            return bot.analyze_setup(direction, 100.0, 2.0, h4 if h4 is not None else self.h4, self.daily)

    def test_long_at_support_with_volume_and_room_passes(self):
        a = self._run("LONG", [110.0, 120.0], [99.0, 90.0])
        self.assertTrue(a["ok"], a["reason"])
        self.assertEqual(a["support"], 99.0)
        self.assertEqual(a["resistance"], 110.0)
        self.assertGreaterEqual(a["risk"], 2.0)

    def test_long_far_from_support_is_rejected(self):
        a = self._run("LONG", [110.0], [95.0])
        self.assertFalse(a["ok"])
        self.assertIn("far_from_level", a["reason"])

    def test_low_volume_does_not_reject_signal(self):
        flat = _frame(60, np.full(60, 1000.0))
        a = self._run("LONG", [110.0], [99.0], h4=flat)
        self.assertTrue(a["ok"], a["reason"])

    def test_long_directly_under_resistance_is_rejected(self):
        a = self._run("LONG", [101.0], [99.0])
        self.assertFalse(a["ok"])
        self.assertIn("no_room", a["reason"])

    def test_short_at_resistance_passes(self):
        a = self._run("SHORT", [101.0, 120.0], [90.0, 80.0])
        self.assertTrue(a["ok"], a["reason"])
        self.assertEqual(a["resistance"], 101.0)
        self.assertEqual(a["support"], 90.0)

    def test_analysis_text_is_persian_and_short(self):
        a = self._run("LONG", [110.0], [99.0])
        text = bot.build_analysis_text("LONG", 3, a)
        self.assertIn("3 از ۴ استراتژی لانگ", text)
        self.assertIn("حمایت", text)
        self.assertIn("حجم", text)

    def test_levels_can_use_explicit_risk(self):
        levels = bot.build_trade_levels(100.0, "LONG", 2.0, risk=4.0)
        self.assertEqual(levels["stop_loss"], 96.0)
        self.assertEqual(levels["tp1"], 104.0)

    def test_swing_levels_finds_floor_and_ceiling(self):
        n = 40
        index = pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC")
        base = np.full(n, 100.0)
        high, low = base + 1, base - 1
        high[20], low[10] = 120.0, 80.0
        df = pd.DataFrame({"open": base, "high": high, "low": low, "close": base, "volume": 1.0}, index=index)
        highs, lows = bot.swing_levels(df, 3, 40)
        self.assertIn(120.0, highs)
        self.assertIn(80.0, lows)


class VolumeHelperTests(unittest.TestCase):
    @staticmethod
    def _h4(opens_closes, volumes):
        n = len(volumes)
        index = pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC")
        o = np.full(n, 100.0)
        c = np.full(n, 100.0)
        for i, (open_, close_) in opens_closes.items():
            o[i], c[i] = open_, close_
        return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.5, "low": np.minimum(o, c) - 0.5,
                             "close": c, "volume": volumes}, index=index)

    def test_buying_pressure_gives_long_vote(self):
        vols = np.r_[np.full(30, 1000.0), [1500.0, 1500.0, 1500.0]]
        h4 = self._h4({30: (100, 102), 31: (100, 102), 32: (100, 102)}, vols)
        self.assertEqual(bot.volume_pressure(h4)["vote"], 1)

    def test_selling_pressure_gives_short_vote(self):
        vols = np.r_[np.full(30, 1000.0), [1500.0, 1500.0, 1500.0]]
        h4 = self._h4({30: (100, 98), 31: (100, 98), 32: (100, 98)}, vols)
        self.assertEqual(bot.volume_pressure(h4)["vote"], -1)

    def test_thin_volume_gives_no_vote(self):
        vols = np.r_[np.full(30, 1000.0), [300.0, 300.0, 300.0]]
        h4 = self._h4({30: (100, 102), 31: (100, 102), 32: (100, 102)}, vols)
        self.assertEqual(bot.volume_pressure(h4)["vote"], 0)

    def test_agreeing_volume_lowers_required_votes_to_two(self):
        votes = {"EMA_12_26_D": 1, "ADX_25_DI_D": 1,
                 "GOLDEN_DEATH_50_200_4H": 0, "TRIPLE_EMA_10_20_50_4H": 0}
        sig = [{"direction": "LONG"}]
        self.assertEqual(bot.filter_by_vote_majority(sig, votes, volume_vote=0), [])
        self.assertEqual(bot.filter_by_vote_majority(sig, votes, volume_vote=-1), [])
        self.assertEqual(len(bot.filter_by_vote_majority(sig, votes, volume_vote=1)), 1)

    def test_volume_never_overrides_a_tie_or_opposite_majority(self):
        votes = {"EMA_12_26_D": 1, "ADX_25_DI_D": 1,
                 "GOLDEN_DEATH_50_200_4H": -1, "TRIPLE_EMA_10_20_50_4H": -1}
        self.assertEqual(bot.filter_by_vote_majority([{"direction": "LONG"}], votes, volume_vote=1), [])


class ReversalAndDuplicateTests(unittest.TestCase):
    @staticmethod
    def _downtrend(n, freq):
        index = pd.date_range("2025-01-01" if freq == "D" else "2026-01-01", periods=n, freq=freq, tz="UTC")
        close = np.linspace(100.0, 10.0, n)
        return pd.DataFrame(
            {"open": close * 1.001, "high": close * 1.01, "low": close * 0.99,
             "close": close, "volume": np.full(n, 1000.0)},
            index=index,
        )

    @staticmethod
    def _trade(direction):
        return {
            "signal_id": f"BTC_USDT:{direction}:20261201-001", "number": "20261201-001",
            "symbol": "BTC_USDT", "direction": direction, "entry": 50.0,
            "stop_loss": 40.0 if direction == "LONG" else 60.0,
            "tp1": 60.0 if direction == "LONG" else 40.0,
            "tp2": 70.0 if direction == "LONG" else 30.0,
            "tp3": 80.0 if direction == "LONG" else 20.0,
            "status": "OPEN", "tp1_hit": False, "tp2_hit": False, "tp3_hit": False,
            "opened_at": "2099-01-01T00:00:00+00:00", "last_checked_candle": "2099-01-01T00:00:00+00:00",
        }

    def _run_main(self, state):
        daily, h4 = self._downtrend(320, "D"), self._downtrend(360, "4h")
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "sent_signals.json"
            state_path.write_text(json.dumps(state), encoding="utf-8")
            with (
                patch.object(bot, "STATE_PATH", state_path),
                patch.object(bot, "SYMBOLS", ["BTC_USDT"]),
                patch.object(bot, "USE_SETUP_FILTER", False),
                patch.object(bot, "SEND_SCAN_STATUS", False),
                patch("bot.fetch_klines", side_effect=[daily, h4]),
                patch("bot.send_telegram", return_value=True) as sender,
            ):
                bot.main()
            return sender, json.loads(state_path.read_text(encoding="utf-8"))

    def test_opposite_open_trade_gets_close_suggestion_and_no_new_signal(self):
        trade = self._trade("LONG")
        state = {
            "sent_ids": [], "signal_format_version": 2,
            "last_states": {f"BTC_USDT:{key}": 1 for key in bot.STRATEGIES},
            "active_trades": {trade["signal_id"]: trade}, "trade_history": [],
        }
        sender, saved = self._run_main(state)
        self.assertEqual(sender.call_count, 1)
        self.assertIn("پیشنهاد بستن معامله", sender.call_args[0][0])
        self.assertEqual(saved["active_trades"], {})
        self.assertEqual(saved["trade_history"][-1]["status"], "REVERSED")
        self.assertTrue(all(v == -1 for v in saved["last_states"].values()))

    def test_same_direction_open_trade_is_not_duplicated(self):
        trade = self._trade("SHORT")
        state = {
            "sent_ids": [], "signal_format_version": 2,
            "last_states": {f"BTC_USDT:{key}": 1 for key in bot.STRATEGIES},
            "active_trades": {trade["signal_id"]: trade}, "trade_history": [],
        }
        sender, saved = self._run_main(state)
        self.assertEqual(sender.call_count, 0)
        self.assertEqual(len(saved["active_trades"]), 1)

    def test_scan_status_is_off_by_default_in_new_runs(self):
        state = {"sent_ids": [], "last_states": {}, "active_trades": {}, "trade_history": [], "signal_format_version": 2}
        sender, saved = self._run_main(state)
        self.assertEqual(sender.call_count, 1)  # one signal message, no status message
        self.assertNotIn("وضعیت سیگنال‌های باز", sender.call_args[0][0])
        self.assertEqual(len(saved["active_trades"]), 1)


if __name__ == "__main__":
    unittest.main()
