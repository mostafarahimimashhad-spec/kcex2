import unittest

import bot


class ScanStatusTests(unittest.TestCase):
    def test_direction_lines(self):
        bot.LATEST_MARKET.clear()
        bot.LATEST_MARKET["BTC_USDT"] = {"close": 101.0}
        bot.LATEST_MARKET["ETH_USDT"] = {"close": 101.0}
        state = {"active_trades": {
            "a": {"symbol": "BTC_USDT", "direction": "LONG", "entry": 100.0, "number": "1"},
            "b": {"symbol": "ETH_USDT", "direction": "SHORT", "entry": 100.0, "number": "2", "tp1_hit": True},
        }}
        lines = bot.build_scan_status(state)
        self.assertEqual(len(lines), 2)
        self.assertIn("سمت تارگت", lines[0])
        self.assertIn("سمت حد ضرر", lines[1])
        self.assertEqual(state["active_trades"]["a"]["last_price"], 101.0)

    def test_progress_toward_tp1_and_stop(self):
        long_trade = {"direction": "LONG", "entry": 100.0, "stop_loss": 95.0, "tp1": 105.0, "tp2": 110.0, "tp3": 115.0}
        self.assertIn("40٪ تا TP1", bot.progress_text(long_trade, 102.0))
        self.assertIn("60٪ تا حد ضرر", bot.progress_text(long_trade, 97.0))
        short_trade = {"direction": "SHORT", "entry": 100.0, "stop_loss": 105.0, "tp1": 95.0, "tp2": 90.0, "tp3": 85.0}
        self.assertIn("80٪ تا TP1", bot.progress_text(short_trade, 96.0))
        self.assertIn("20٪ تا حد ضرر", bot.progress_text(short_trade, 101.0))

    def test_progress_moves_to_next_target_after_tp1(self):
        trade = {"direction": "LONG", "entry": 100.0, "stop_loss": 95.0, "tp1": 105.0, "tp2": 110.0,
                 "tp3": 115.0, "tp1_hit": True}
        self.assertIn("60٪ تا TP2", bot.progress_text(trade, 106.0))

    def test_progress_is_capped_and_safe_without_levels(self):
        trade = {"direction": "LONG", "entry": 100.0, "stop_loss": 95.0, "tp1": 105.0}
        self.assertIn("100٪ تا TP1", bot.progress_text(trade, 120.0))
        self.assertEqual(bot.progress_text({"direction": "LONG", "entry": 100.0}, 101.0), "")

    def test_status_line_contains_percent_progress(self):
        bot.LATEST_MARKET.clear()
        bot.LATEST_MARKET["BTC_USDT"] = {"close": 102.0}
        state = {"active_trades": {"a": {"symbol": "BTC_USDT", "direction": "LONG", "entry": 100.0,
                                         "stop_loss": 95.0, "tp1": 105.0, "number": "1"}}}
        self.assertIn("40٪ تا TP1", bot.build_scan_status(state)[0])


if __name__ == "__main__":
    unittest.main()
