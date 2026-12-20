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
    bot._saved = (
        bot.USE_SETUP_FILTER, bot.SEND_SCAN_STATUS, bot.REGIME_FRESH_CANDLES_4H,
        bot.REGIME_FRESH_CANDLES_D, bot.DYNAMIC_SYMBOLS_COUNT, bot.BREAKOUT_ENABLED,
    )
    bot.USE_SETUP_FILTER = False
    bot.SEND_SCAN_STATUS = True
    bot.REGIME_FRESH_CANDLES_4H = 0   # straight-line trends never "flip": keep them eligible
    bot.REGIME_FRESH_CANDLES_D = 0
    bot.DYNAMIC_SYMBOLS_COUNT = 0     # never hit the network from tests
    bot.BREAKOUT_ENABLED = False


def tearDownModule():
    (
        bot.USE_SETUP_FILTER, bot.SEND_SCAN_STATUS, bot.REGIME_FRESH_CANDLES_4H,
        bot.REGIME_FRESH_CANDLES_D, bot.DYNAMIC_SYMBOLS_COUNT, bot.BREAKOUT_ENABLED,
    ) = bot._saved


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
                # The only open trade is the golden one, so it is sent in the dedicated golden follow-up.
                self.assertIn("پیگیری ویژه سیگنال طلایی", sender.call_args[0][0])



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


class PullbackTests(unittest.TestCase):
    @staticmethod
    def _uptrend(n, freq, bullish=True):
        index = pd.date_range("2025-01-01" if freq == "D" else "2026-01-01", periods=n, freq=freq, tz="UTC")
        close = np.linspace(10.0, 100.0, n)
        open_ = close * (0.999 if bullish else 1.001)
        return pd.DataFrame(
            {"open": open_, "high": close * 1.01, "low": close * 0.99, "close": close,
             "volume": np.full(n, 1000.0)},
            index=index,
        )

    @staticmethod
    def _ok_analysis(direction="LONG"):
        return {"ok": True, "reason": "", "volume_ratio": 1.5, "volume_vote": 1 if direction == "LONG" else -1,
                "volume_net": 0.5, "support": 99.0, "resistance": 120.0, "risk": 3.0,
                "room_r": 4.0, "zone_atr": 0.4}

    def _evaluate(self, analysis, bullish=True, pullback_last=None, enabled=True):
        daily, h4 = self._uptrend(320, "D"), self._uptrend(360, "4h", bullish)
        first_states = {f"BTC_USDT:{key}": 1 for key in bot.STRATEGIES}  # nothing changed -> no regular signal
        with (
            patch.object(bot, "USE_SETUP_FILTER", True),
            patch.object(bot, "PULLBACK_ENABLED", enabled),
            patch("bot.analyze_setup", return_value=analysis),
            patch("bot.fetch_klines", side_effect=[daily, h4]),
        ):
            return bot.evaluate_symbol("BTC_USDT", first_states, pullback_last=pullback_last)[0]

    def test_active_trend_at_support_gives_one_pullback_signal(self):
        signals = self._evaluate(self._ok_analysis())
        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0]["strategy"], "PULLBACK")
        self.assertEqual(signals[0]["direction"], "LONG")
        self.assertIn("PULLBACK", signals[0]["id"])
        self.assertIn("تحلیل", signals[0]["analysis_text"])
        self.assertGreater(signals[0]["entry"] - signals[0]["stop_loss"], 0)

    def test_cooldown_blocks_repeat(self):
        recent = {"BTC_USDT:LONG": "2026-03-01T16:00:00+00:00"}
        self.assertEqual(self._evaluate(self._ok_analysis(), pullback_last=recent), [])

    def test_old_cooldown_allows_new_pullback(self):
        old = {"BTC_USDT:LONG": "2026-01-01T00:00:00+00:00"}
        self.assertEqual(len(self._evaluate(self._ok_analysis(), pullback_last=old)), 1)

    def test_unconfirmed_candle_gives_no_pullback(self):
        self.assertEqual(self._evaluate(self._ok_analysis(), bullish=False), [])

    def test_failed_support_check_gives_no_pullback(self):
        bad = dict(self._ok_analysis(), ok=False, reason="far_from_level")
        self.assertEqual(self._evaluate(bad), [])

    def test_disabled_flag_gives_no_pullback(self):
        self.assertEqual(self._evaluate(self._ok_analysis(), enabled=False), [])

    def test_main_stores_cooldown_and_does_not_touch_strategy_states(self):
        daily, h4 = self._uptrend(320, "D"), self._uptrend(360, "4h")
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "sent_signals.json"
            state_path.write_text(json.dumps({
                "sent_ids": [], "signal_format_version": 2,
                "last_states": {f"BTC_USDT:{key}": 1 for key in bot.STRATEGIES},
                "active_trades": {}, "trade_history": [],
            }), encoding="utf-8")
            with (
                patch.object(bot, "STATE_PATH", state_path),
                patch.object(bot, "SYMBOLS", ["BTC_USDT"]),
                patch.object(bot, "USE_SETUP_FILTER", True),
                patch.object(bot, "PULLBACK_ENABLED", True),
                patch.object(bot, "SEND_SCAN_STATUS", False),
                patch("bot.analyze_setup", return_value=self._ok_analysis()),
                patch("bot.fetch_klines", side_effect=[daily, h4]),
                patch("bot.send_telegram", return_value=True) as sender,
            ):
                bot.main()
            saved = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(sender.call_count, 1)
        self.assertIn("پولبک به حمایت", sender.call_args[0][0])
        self.assertIn("BTC_USDT:LONG", saved["pullback_last"])
        self.assertEqual(len(saved["active_trades"]), 1)
        self.assertEqual(set(saved["last_states"]), {f"BTC_USDT:{k}" for k in bot.STRATEGIES})


class LevelQualityTests(unittest.TestCase):
    @staticmethod
    def _frames(h4_low=99.5, daily_last_low=98.0, old_daily_low=50.0):
        h4 = _frame(120, np.full(120, 1000.0))
        h4["low"] = h4_low
        daily = _frame(60, np.full(60, 1000.0)).copy()
        daily["low"] = 90.0
        daily.iloc[-10, daily.columns.get_loc("low")] = old_daily_low   # inside the 20-day window
        daily.iloc[-1, daily.columns.get_loc("low")] = daily_last_low
        return h4, daily

    def test_cluster_levels_merges_nearby_and_sums_scores(self):
        out = bot.cluster_levels([(100.0, 1), (100.2, 1), (110.0, 2)], 0.5)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out[0][0], 100.1)
        self.assertEqual(out[0][1], 2)
        self.assertEqual(out[1], (110.0, 2))

    def test_lone_recent_extremes_are_not_levels(self):
        h4, daily = self._frames()
        with patch.object(bot, "swing_levels", return_value=([], [])):
            _, lows = bot.find_sr_levels(h4, daily, atr=1.0)
        self.assertEqual(lows, [50.0])          # only the 20-day floor qualifies

    def test_recent_extremes_count_when_they_confirm_each_other(self):
        h4, daily = self._frames(h4_low=99.5, daily_last_low=99.6)
        with patch.object(bot, "swing_levels", return_value=([], [])):
            _, lows = bot.find_sr_levels(h4, daily, atr=1.0)
        self.assertTrue(any(abs(level - 99.55) < 0.1 for level in lows))

    def test_price_already_below_support_is_not_a_long_setup(self):
        h4 = _frame(60, np.r_[np.full(59, 1000.0), 2000.0])
        daily = _frame(60, np.full(60, 1000.0))
        with patch.object(bot, "find_sr_levels", return_value=([120.0], [100.4])):
            a = bot.analyze_setup("LONG", 100.0, 2.0, h4, daily)   # support 0.4 above close = broken
        self.assertFalse(a["ok"])


class BreakoutTests(unittest.TestCase):
    @staticmethod
    def _h4(prev_close, close):
        h4 = _frame(60, np.full(60, 1000.0)).copy()
        h4.iloc[-2, h4.columns.get_loc("close")] = prev_close
        h4.iloc[-1, h4.columns.get_loc("close")] = close
        return h4

    def _run(self, direction, prev_close, close, highs, lows):
        daily = _frame(60, np.full(60, 1000.0))
        with patch.object(bot, "find_sr_levels", return_value=(highs, lows)):
            return bot.analyze_breakout(direction, 2.0, self._h4(prev_close, close), daily)

    def test_long_breakout_of_real_ceiling_passes(self):
        a = self._run("LONG", 99.0, 101.0, [100.0, 120.0], [90.0])
        self.assertTrue(a["ok"], a["reason"])
        self.assertEqual(a["level"], 100.0)
        self.assertGreaterEqual(a["room_r"], 1.0)

    def test_long_already_above_before_the_candle_is_not_a_breakout(self):
        a = self._run("LONG", 100.5, 101.5, [100.0, 120.0], [90.0])
        self.assertFalse(a["ok"])

    def test_overextended_breakout_is_skipped(self):
        a = self._run("LONG", 99.0, 103.5, [100.0, 120.0], [90.0])
        self.assertFalse(a["ok"])

    def test_breakout_without_room_is_skipped(self):
        a = self._run("LONG", 99.0, 101.0, [100.0, 102.0], [90.0])
        self.assertFalse(a["ok"])
        self.assertIn("no_room", a["reason"])

    def test_short_breakdown_of_real_floor_passes(self):
        a = self._run("SHORT", 101.0, 99.0, [120.0], [100.0, 80.0])
        self.assertTrue(a["ok"], a["reason"])
        self.assertEqual(a["level"], 100.0)

    def test_breakout_text_mentions_broken_level(self):
        a = self._run("LONG", 99.0, 101.0, [100.0, 120.0], [90.0])
        text = bot.build_analysis_text("LONG", 3, a, kind="BREAKOUT")
        self.assertIn("شکست سقف", text)


class StaleRegimeAndExpiryTests(unittest.TestCase):
    @staticmethod
    def _uptrend(n, freq):
        index = pd.date_range("2025-01-01" if freq == "D" else "2026-01-01", periods=n, freq=freq, tz="UTC")
        close = np.linspace(10.0, 100.0, n)
        return pd.DataFrame({"open": close * 0.999, "high": close * 1.01, "low": close * 0.99,
                             "close": close, "volume": np.full(n, 1000.0)}, index=index)

    def _evaluate(self, fresh_4h, fresh_d):
        previous = {f"BTC_USDT:{key}": -1 for key in bot.STRATEGIES}   # looks like a flip to LONG
        with (
            patch.object(bot, "REGIME_FRESH_CANDLES_4H", fresh_4h),
            patch.object(bot, "REGIME_FRESH_CANDLES_D", fresh_d),
            patch("bot.fetch_klines", side_effect=[self._uptrend(320, "D"), self._uptrend(360, "4h")]),
        ):
            return bot.evaluate_symbol("BTC_USDT", previous)[0]

    def test_old_regime_change_does_not_fire_a_regular_signal(self):
        self.assertEqual(self._evaluate(12, 3), [])

    def test_recent_regime_change_still_fires(self):
        self.assertEqual(len(self._evaluate(10_000, 10_000)), 4)

    def test_expired_trade_is_closed_with_result(self):
        trade = ReversalAndDuplicateTests._trade("LONG")
        trade["opened_at"] = "2026-12-01T00:00:00+00:00"
        state = {"active_trades": {trade["signal_id"]: trade}, "trade_history": []}
        market = {"close": 55.0, "candle_time": "2026-12-18T00:00:00+00:00"}
        with patch.dict(bot.LATEST_MARKET, {"BTC_USDT": market}), patch("bot.send_telegram", return_value=True) as sender:
            bot.expire_old_trades(state)
        self.assertEqual(state["active_trades"], {})
        self.assertEqual(state["trade_history"][-1]["status"], "EXPIRED")
        self.assertAlmostEqual(state["trade_history"][-1]["result_pct"], 10.0, places=2)
        self.assertIn("منقضی", sender.call_args[0][0])

    def test_young_trade_is_kept(self):
        trade = ReversalAndDuplicateTests._trade("LONG")
        trade["opened_at"] = "2026-12-17T00:00:00+00:00"
        state = {"active_trades": {trade["signal_id"]: trade}, "trade_history": []}
        market = {"close": 55.0, "candle_time": "2026-12-18T00:00:00+00:00"}
        with patch.dict(bot.LATEST_MARKET, {"BTC_USDT": market}), patch("bot.send_telegram", return_value=True):
            bot.expire_old_trades(state)
        self.assertEqual(len(state["active_trades"]), 1)


class DynamicSymbolTests(unittest.TestCase):
    @staticmethod
    def _response(rows):
        class Resp:
            def raise_for_status(self):
                return None

            def json(self):
                return {"success": True, "data": rows}
        return Resp()

    def test_top_liquid_usdt_perpetuals_only(self):
        rows = [
            {"symbol": "BTC_USDT", "amount24": 5e9}, {"symbol": "ETH_USDT", "amount24": 3e9},
            {"symbol": "THIN_USDT", "amount24": 1000.0}, {"symbol": "ABC_USD", "amount24": 9e9},
        ]
        with patch("bot.requests.get", return_value=self._response(rows)):
            self.assertEqual(bot.fetch_dynamic_symbols(5, 20_000_000), ["BTC_USDT", "ETH_USDT"])

    def test_respects_count(self):
        rows = [{"symbol": f"C{i}_USDT", "amount24": 1e9 - i} for i in range(10)]
        with patch("bot.requests.get", return_value=self._response(rows)):
            self.assertEqual(len(bot.fetch_dynamic_symbols(3, 0)), 3)

    def test_failure_falls_back_to_fixed_list(self):
        with patch("bot.requests.get", side_effect=RuntimeError("down")):
            self.assertEqual(bot.fetch_dynamic_symbols(5, 0), [])

    def test_resolve_symbols_merges_without_duplicates(self):
        with (
            patch.object(bot, "SYMBOLS", ["BTC_USDT", "AAA_USDT"]),
            patch("bot.fetch_dynamic_symbols", return_value=["BTC_USDT", "ETH_USDT"]),
        ):
            self.assertEqual(bot.resolve_symbols(), ["BTC_USDT", "AAA_USDT", "ETH_USDT"])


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
        self.assertAlmostEqual(saved["trade_history"][-1]["closed_price"], 10.0, places=3)
        self.assertAlmostEqual(saved["trade_history"][-1]["result_pct"], -80.0, places=1)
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


    def test_same_direction_trade_with_tp1_hit_does_not_block_a_new_signal(self):
        trade = self._trade("SHORT")
        trade["tp1_hit"] = True
        state = {
            "sent_ids": [], "signal_format_version": 2,
            "last_states": {f"BTC_USDT:{key}": 1 for key in bot.STRATEGIES},
            "active_trades": {trade["signal_id"]: trade}, "trade_history": [],
        }
        sender, saved = self._run_main(state)
        self.assertEqual(sender.call_count, 1)
        self.assertEqual(len(saved["active_trades"]), 2)

    def test_too_new_coin_is_skipped_without_failing_the_run(self):
        daily, h4 = self._downtrend(320, "D"), self._downtrend(360, "4h")
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "sent_signals.json"
            state_path.write_text(json.dumps({"sent_ids": [], "last_states": {}, "active_trades": {},
                                              "trade_history": [], "signal_format_version": 2}), encoding="utf-8")
            with (
                patch.object(bot, "STATE_PATH", state_path),
                patch.object(bot, "SYMBOLS", ["NEW_USDT", "BTC_USDT"]),
                patch.object(bot, "USE_SETUP_FILTER", False),
                patch("bot.fetch_klines", side_effect=[bot.InsufficientHistory("too new"), daily, h4]),
                patch("bot.send_telegram", return_value=True) as sender,
            ):
                bot.main()          # must not raise SystemExit
        self.assertEqual(sender.call_count, 2)  # one signal + the (enabled-in-tests) status message


if __name__ == "__main__":
    unittest.main()
