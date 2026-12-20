import unittest
from unittest import mock

import bot


def make_trade(**over):
    trade = {
        "signal_id": "BTC_USDT:LONG:1", "number": "20261220-001", "symbol": "BTC_USDT",
        "direction": "LONG", "entry": 100.0, "stop_loss": 97.0, "tp1": 103.0, "tp2": 106.0, "tp3": 109.0,
        "is_golden": True, "golden_score": 80, "golden_reasons": ["ADX"], "status": "OPEN",
        "tp1_hit": False, "tp2_hit": False, "tp3_hit": False,
        "opened_at": "2026-12-18T00:00:00+00:00", "last_checked_candle": "2026-12-18T00:00:00+00:00",
    }
    trade.update(over)
    return trade


class GoldenTrackingTests(unittest.TestCase):
    def setUp(self):
        bot.LATEST_MARKET.clear()
        bot.LATEST_VOTES.clear()

    def test_stats_split_wins_and_losses(self):
        state = {"active_trades": {}, "trade_history": [], "golden_history": []}
        for status, price_key in (("TP3_HIT", None), ("SL_HIT", None), ("SL_HIT", None), ("TP3_HIT", None), ("TP3_HIT", None)):
            trade = make_trade()
            state["active_trades"]["k"] = trade
            bot._archive_trade(state, "k", trade, status, "2026-12-19T00:00:00+00:00")
        st = bot.golden_stats(state)
        self.assertEqual((st["total"], st["wins"], st["losses"]), (5, 3, 2))
        self.assertAlmostEqual(st["win_rate"], 60.0)
        self.assertAlmostEqual(st["net_pct"], 3 * 9.0 - 2 * 3.0)
        self.assertIn("آمار سیگنال طلایی", bot.golden_stats_text(state))

    def test_non_golden_not_counted(self):
        state = {"active_trades": {}, "trade_history": [], "golden_history": []}
        trade = make_trade(is_golden=False)
        state["active_trades"]["k"] = trade
        bot._archive_trade(state, "k", trade, "SL_HIT", "2026-12-19T00:00:00+00:00")
        self.assertEqual(bot.golden_stats(state)["total"], 0)

    def test_migration_from_trade_history(self):
        old = make_trade(status="SL_HIT")
        state = {"active_trades": {}, "trade_history": [old, make_trade(is_golden=False)], "golden_history": None}
        bot.ensure_golden_history(state)
        self.assertEqual(len(state["golden_history"]), 1)
        self.assertAlmostEqual(state["golden_history"][0]["result_pct"], -3.0)

    def test_reversal_reason(self):
        trade = make_trade()
        flip = {"votes": {"a": -1, "b": -1, "c": -1, "d": 1}, "daily_trend": -1, "h4_trend": -1}
        self.assertIsNotNone(bot.golden_reversal_reason(trade, flip))
        calm = {"votes": {"a": 1, "b": 1, "c": 1, "d": -1}, "daily_trend": 1, "h4_trend": 1}
        self.assertIsNone(bot.golden_reversal_reason(trade, calm))

    def test_exit_only_for_golden_and_after_min_age(self):
        trade = make_trade()
        other = make_trade(signal_id="ETH:LONG:2", symbol="ETH_USDT", is_golden=False)
        state = {"active_trades": {"g": trade, "n": other}, "trade_history": [], "golden_history": []}
        flip = {"votes": {"a": -1, "b": -1, "c": -1, "d": -1}, "daily_trend": -1, "h4_trend": -1}
        for sym in ("BTC_USDT", "ETH_USDT"):
            bot.LATEST_MARKET[sym] = {"close": 102.0, "high": 102.0, "low": 101.0, "candle_time": "2026-12-20T00:00:00+00:00"}
            bot.LATEST_VOTES[sym] = dict(flip)
        with mock.patch.object(bot, "send_telegram", return_value=True) as sender:
            bot.check_golden_exits(state)
        self.assertEqual(sender.call_count, 1)
        self.assertNotIn("g", state["active_trades"])
        self.assertIn("n", state["active_trades"])  # ordinary trades never get the reversal exit
        self.assertEqual(state["golden_history"][0]["status"], "GOLDEN_EXIT")
        self.assertAlmostEqual(state["golden_history"][0]["result_pct"], 2.0)

        young = make_trade(opened_at="2026-12-19T20:00:00+00:00")
        state2 = {"active_trades": {"g": young}, "trade_history": [], "golden_history": []}
        with mock.patch.object(bot, "send_telegram", return_value=True) as sender:
            bot.check_golden_exits(state2)
        self.assertEqual(sender.call_count, 0)

    def test_status_puts_golden_first_and_sends_separately(self):
        golden = make_trade()
        normal = make_trade(signal_id="ETH:LONG:2", symbol="ETH_USDT", is_golden=False, number="20261220-002")
        state = {"active_trades": {"n": normal, "g": golden}, "trade_history": [], "golden_history": []}
        for sym in ("BTC_USDT", "ETH_USDT"):
            bot.LATEST_MARKET[sym] = {"close": 101.0, "high": 101.0, "low": 100.0, "candle_time": "2026-12-20T00:00:00+00:00"}
        lines = bot.build_scan_status(state)
        self.assertIn("BTC_USDT", lines[0])
        self.assertEqual(len(bot.build_scan_status(state, golden=True)), 1)
        self.assertEqual(len(bot.build_scan_status(state, golden=False)), 1)
        message = bot.build_golden_status(state)
        self.assertIn("پیگیری ویژه سیگنال طلایی", message)
        self.assertNotIn("ETH_USDT", message)
        self.assertIn("آمار سیگنال طلایی", message)


if __name__ == "__main__":
    unittest.main()
