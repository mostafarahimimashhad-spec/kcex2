import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import bot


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


if __name__ == "__main__":
    unittest.main()
