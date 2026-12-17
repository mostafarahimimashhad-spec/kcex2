import unittest
from unittest.mock import patch

import bot


class SignalLevelTests(unittest.TestCase):
    def test_long_levels_use_1_5_atr_and_r_targets(self):
        levels = bot.build_trade_levels(100.0, "LONG", 2.0)
        self.assertEqual(levels["entry"], 100.0)
        self.assertEqual(levels["risk_distance"], 3.0)
        self.assertEqual(levels["stop_loss"], 97.0)
        self.assertEqual(levels["tp1"], 103.0)
        self.assertEqual(levels["tp2"], 106.0)
        self.assertEqual(levels["tp3"], 109.0)

    def test_short_levels_use_1_5_atr_and_r_targets(self):
        levels = bot.build_trade_levels(100.0, "SHORT", 2.0)
        self.assertEqual(levels["stop_loss"], 103.0)
        self.assertEqual(levels["tp1"], 97.0)
        self.assertEqual(levels["tp2"], 94.0)
        self.assertEqual(levels["tp3"], 91.0)

    def test_invalid_atr_is_rejected(self):
        with self.assertRaises(ValueError):
            bot.build_trade_levels(100.0, "LONG", 0.0)

    def test_vote_percentages_include_neutral_share(self):
        stats = bot.vote_percentages({
            "EMA_12_26_D": 1,
            "ADX_25_DI_D": 1,
            "GOLDEN_DEATH_50_200_4H": -1,
            "TRIPLE_EMA_10_20_50_4H": 0,
        })
        self.assertEqual(stats, {"long_pct": 50.0, "short_pct": 25.0, "neutral_pct": 25.0})

    def test_same_direction_triggers_form_one_trade_packet(self):
        sample = {
            "symbol": "BTC_USDT", "direction": "SHORT", "entry": 100.0,
            "stop_loss": 103.0, "tp1": 97.0, "tp2": 94.0, "tp3": 91.0,
            "risk_distance": 3.0, "long_pct": 0.0, "short_pct": 100.0,
            "neutral_pct": 0.0, "strategy_votes": {},
            "entry_candle_time": "2026-12-17T04:00:00+00:00", "atr_4h": 2.0,
        }
        first = dict(sample, id="a", strategy_label="EMA روزانه")
        second = dict(sample, id="b", strategy_label="ADX روزانه")
        packets, counter = bot.build_trade_packets("BTC_USDT", [first, second], "20261217", 0)
        self.assertEqual(counter, 1)
        self.assertEqual(len(packets), 1)
        self.assertEqual(packets[0]["strategy_labels"], ["EMA روزانه", "ADX روزانه"])
        self.assertEqual(packets[0]["trigger_ids"], ["a", "b"])

    def test_opposite_directions_are_not_silently_merged(self):
        base = {
            "symbol": "BTC_USDT", "entry": 100.0, "stop_loss": 103.0,
            "tp1": 97.0, "tp2": 94.0, "tp3": 91.0, "risk_distance": 3.0,
            "long_pct": 50.0, "short_pct": 50.0, "neutral_pct": 0.0,
            "strategy_votes": {}, "entry_candle_time": "2026-12-17T04:00:00+00:00", "atr_4h": 2.0,
        }
        long_signal = dict(base, id="l", direction="LONG", strategy_label="EMA")
        short_signal = dict(base, id="s", direction="SHORT", strategy_label="ADX")
        packets, _ = bot.build_trade_packets("BTC_USDT", [long_signal, short_signal], "20261217", 0)
        self.assertEqual([p["direction"] for p in packets], ["LONG", "SHORT"])

    def test_message_uses_real_newlines_and_contains_levels(self):
        packet = {
            "number": "20261217-001", "direction": "SHORT", "entry": 100.0,
            "stop_loss": 103.0, "tp1": 97.0, "tp2": 94.0, "tp3": 91.0,
            "long_pct": 0.0, "short_pct": 100.0, "neutral_pct": 0.0,
            "strategy_labels": ["EMA 12/26 روزانه"],
            "entry_candle_time": "2026-12-17T04:00:00+00:00",
        }
        message = bot.format_group("BTC_USDT", [packet])
        self.assertIn("\n", message)
        self.assertNotIn("\\n", message)
        for part in ("نقطه ورود", "حد ضرر", "TP1", "TP2", "TP3"):
            # The entry label contains explanatory timeframe text.
            if part == "نقطه ورود":
                self.assertIn("ورود (بسته‌شدن 4H)", message)
            else:
                self.assertIn(part, message)


class TradeTrackingTests(unittest.TestCase):
    def setUp(self):
        bot.LATEST_MARKET.clear()
        self.state = {"active_trades": {}, "trade_history": []}
        self.trade = {
            "signal_id": "BTC_USDT:LONG:20261217-001",
            "number": "20261217-001",
            "symbol": "BTC_USDT",
            "direction": "LONG",
            "entry": 100.0,
            "stop_loss": 97.0,
            "tp1": 103.0,
            "tp2": 106.0,
            "tp3": 109.0,
            "status": "OPEN",
            "tp1_hit": False,
            "tp2_hit": False,
            "tp3_hit": False,
            "opened_at": "2026-12-17T00:00:00+00:00",
            "last_checked_candle": "2026-12-17T00:00:00+00:00",
        }
        self.state["active_trades"][self.trade["signal_id"]] = self.trade

    def set_market(self, high, low, candle="2026-12-17T04:00:00+00:00"):
        bot.LATEST_MARKET["BTC_USDT"] = {
            "high": high, "low": low, "close": 100.0, "atr": 2.0, "candle_time": candle,
            "candles": [{"high": high, "low": low, "candle_time": candle}],
        }

    def test_tp1_is_reported_and_trade_stays_open(self):
        self.set_market(high=104.0, low=99.0)
        with patch.object(bot, "send_telegram", return_value=True) as sender:
            bot.monitor_trades(self.state)
        sender.assert_called_once()
        self.assertTrue(self.trade["tp1_hit"])
        self.assertEqual(self.trade["status"], "OPEN")
        self.assertEqual(self.trade["last_checked_candle"], "2026-12-17T04:00:00+00:00")

    def test_failed_tp_notification_is_retried_on_same_candle(self):
        self.set_market(high=104.0, low=99.0)
        with patch.object(bot, "send_telegram", return_value=False) as sender:
            bot.monitor_trades(self.state)
        self.assertFalse(self.trade["tp1_hit"])
        self.assertEqual(self.trade["last_checked_candle"], "2026-12-17T00:00:00+00:00")
        with patch.object(bot, "send_telegram", return_value=True) as sender:
            bot.monitor_trades(self.state)
        sender.assert_called_once()
        self.assertTrue(self.trade["tp1_hit"])
        self.assertEqual(self.trade["last_checked_candle"], "2026-12-17T04:00:00+00:00")

    def test_failed_hit_is_recovered_from_history_when_next_candle_arrives(self):
        first = {
            "high": 104.0,
            "low": 99.0,
            "candle_time": "2026-12-17T04:00:00+00:00",
        }
        second = {
            "high": 101.0,
            "low": 99.0,
            "candle_time": "2026-12-17T08:00:00+00:00",
        }
        bot.LATEST_MARKET["BTC_USDT"] = {
            "high": second["high"], "low": second["low"], "close": 100.0, "atr": 2.0,
            "candle_time": second["candle_time"], "candles": [first, second],
        }
        # The previous run saw the TP1 candle but Telegram delivery failed.
        with patch.object(bot, "send_telegram", return_value=False):
            bot.monitor_trades(self.state)
        self.assertFalse(self.trade["tp1_hit"])
        self.assertEqual(self.trade["last_checked_candle"], "2026-12-17T00:00:00+00:00")

        # A later scan still sees candle 04:00 in the returned 4H history.
        with patch.object(bot, "send_telegram", return_value=True) as sender:
            bot.monitor_trades(self.state)
        sender.assert_called_once()
        self.assertTrue(self.trade["tp1_hit"])
        self.assertEqual(self.trade["last_checked_candle"], second["candle_time"])

    def test_stop_loss_has_priority_when_same_candle_also_hits_target(self):
        self.set_market(high=110.0, low=96.0)
        with patch.object(bot, "send_telegram", return_value=True) as sender:
            bot.monitor_trades(self.state)
        sender.assert_called_once()
        self.assertEqual(len(self.state["active_trades"]), 0)
        self.assertEqual(self.state["trade_history"][-1]["status"], "SL_HIT")
        self.assertFalse(self.state["trade_history"][-1]["tp1_hit"])

    def test_tp3_closes_and_archives_trade(self):
        self.set_market(high=110.0, low=99.0)
        with patch.object(bot, "send_telegram", return_value=True) as sender:
            bot.monitor_trades(self.state)
        self.assertEqual(sender.call_count, 3)
        self.assertEqual(len(self.state["active_trades"]), 0)
        self.assertEqual(self.state["trade_history"][-1]["status"], "TP3_HIT")
        self.assertTrue(self.state["trade_history"][-1]["tp1_hit"])
        self.assertTrue(self.state["trade_history"][-1]["tp2_hit"])
        self.assertTrue(self.state["trade_history"][-1]["tp3_hit"])

    def test_entry_candle_is_not_rechecked(self):
        self.set_market(high=110.0, low=90.0, candle="2026-12-17T00:00:00+00:00")
        with patch.object(bot, "send_telegram", return_value=True) as sender:
            bot.monitor_trades(self.state)
        sender.assert_not_called()
        self.assertEqual(len(self.state["active_trades"]), 1)


if __name__ == "__main__":
    unittest.main()
