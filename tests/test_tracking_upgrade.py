import unittest
from unittest import mock

import pandas as pd

import bot


def _h4(n=3, start="2026-12-18T20:00:00+00:00", price=100.0):
    idx = pd.date_range(start, periods=n, freq="4h", tz="UTC")
    return pd.DataFrame({"open": price, "high": price + 1, "low": price - 1,
                         "close": price, "volume": 1.0}, index=idx)


class TrackingUpgradeTests(unittest.TestCase):
    def setUp(self):
        bot.LATEST_MARKET.clear()

    def test_levels_show_percent_from_entry(self):
        packet = {"number": "1", "direction": "SHORT", "entry": 100.0, "stop_loss": 103.0,
                  "tp1": 97.0, "tp2": 94.0, "tp3": 91.0, "long_pct": 0.0, "short_pct": 100.0,
                  "neutral_pct": 0.0, "strategy_labels": ["x"], "entry_candle_time": "t"}
        msg = bot.format_group("BTC_USDT", [packet])
        self.assertIn("-3.00%", msg)   # SL
        self.assertIn("+3.00%", msg)   # TP1
        self.assertIn("+9.00%", msg)   # TP3

    def test_trade_outside_scan_list_is_still_tracked(self):
        trade = {"symbol": "BLESS_USDT", "direction": "SHORT", "entry": 100.0, "stop_loss": 103.0,
                 "tp1": 97.0, "tp2": 94.0, "tp3": 91.0, "number": "3", "status": "OPEN",
                 "opened_at": "2026-12-18T20:00:00+00:00",
                 "last_checked_candle": "2026-12-18T20:00:00+00:00"}
        state = {"active_trades": {"k": trade}, "trade_history": []}
        df = _h4(3)
        df.iloc[2, df.columns.get_loc("high")] = 104.0  # next candle touches SL
        with mock.patch.object(bot, "fetch_klines", return_value=df), \
             mock.patch.object(bot, "send_telegram", return_value=True):
            bot.refresh_open_trade_markets(state)
            self.assertIn("BLESS_USDT", bot.LATEST_MARKET)
            bot.monitor_trades(state)
        self.assertEqual(state["active_trades"], {})
        self.assertEqual(state["trade_history"][-1]["status"], "SL_HIT")

    def test_missing_data_is_visible_and_warns_once_after_three_scans(self):
        trade = {"symbol": "GONE_USDT", "direction": "LONG", "entry": 100.0, "number": "9"}
        state = {"active_trades": {"k": trade}}
        sent = []
        with mock.patch.object(bot, "fetch_klines", side_effect=RuntimeError("delisted")), \
             mock.patch.object(bot, "send_telegram", side_effect=lambda m: sent.append(m) or True):
            for _ in range(4):
                bot.refresh_open_trade_markets(state)
        self.assertEqual(len(sent), 1)
        self.assertIn("داده قیمت", bot.build_scan_status(state)[0])

    def test_detailed_status_block(self):
        bot.LATEST_MARKET["BTC_USDT"] = {"close": 102.0, "candle_time": "2026-12-19T04:00:00+00:00"}
        trade = {"symbol": "BTC_USDT", "direction": "LONG", "entry": 100.0, "stop_loss": 95.0,
                 "tp1": 105.0, "tp2": 110.0, "tp3": 115.0, "number": "1", "best_pct": 3.0,
                 "worst_pct": -1.0, "last_price": 101.0, "opened_at": "2026-12-18T20:00:00+00:00"}
        block = bot.build_scan_status({"active_trades": {"a": trade}})[0]
        for part in ("+2.00%", "0.40R", "تا SL", "TP1", "TP2", "TP3", "بهترین", "بدترین",
                     "40٪ تا TP1", "از اسکن قبل", "8h", "●"):
            self.assertIn(part, block)

    def test_best_worst_updated_by_monitor(self):
        trade = {"symbol": "ETH_USDT", "direction": "LONG", "entry": 100.0, "stop_loss": 90.0,
                 "tp1": 110.0, "tp2": 120.0, "tp3": 130.0, "number": "2", "status": "OPEN",
                 "opened_at": "2026-12-18T20:00:00+00:00",
                 "last_checked_candle": "2026-12-18T20:00:00+00:00"}
        state = {"active_trades": {"k": trade}, "trade_history": []}
        bot.LATEST_MARKET["ETH_USDT"] = {"close": 100.0, "candle_time": "x", "candles": [
            {"high": 105.0, "low": 98.0, "candle_time": "2026-12-19T00:00:00+00:00"}]}
        bot.monitor_trades(state)
        self.assertEqual(trade["best_pct"], 5.0)
        self.assertEqual(trade["worst_pct"], -2.0)


if __name__ == "__main__":
    unittest.main()
