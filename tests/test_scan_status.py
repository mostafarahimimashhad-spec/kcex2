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


if __name__ == "__main__":
    unittest.main()
