import time
import unittest
from unittest.mock import patch

import config
from external_flow import BinanceFuturesMarketData, build_kcex_flow_snapshot


class ExternalFlowTests(unittest.TestCase):
    def test_orderbook_imbalance_and_spread_are_computed_from_notional(self):
        result = BinanceFuturesMarketData._orderbook_features({
            "bids": [[100, 4], [99, 2]],
            "asks": [[101, 2], [102, 1]],
        })
        bid = 100 * 4 + 99 * 2
        ask = 101 * 2 + 102 * 1
        self.assertAlmostEqual(result["depth_imbalance"], (bid - ask) / (bid + ask))
        self.assertGreater(result["spread_pct"], 0)

    def test_aggtrade_cvd_respects_buyer_maker_flag(self):
        now_ms = int(time.time() * 1000)
        trades = [
            {"p": "100", "q": "2", "m": False, "T": now_ms},
            {"p": "100", "q": "1", "m": True, "T": now_ms + 100},
        ]
        with patch.object(config, "MIN_ORDERFLOW_TRADES", 2):
            result = BinanceFuturesMarketData._trade_features(trades)
        self.assertAlmostEqual(result["cvd_ratio"], 1.0 / 3.0)
        self.assertEqual(result["buy_quote_volume"], 200.0)
        self.assertEqual(result["sell_quote_volume"], 100.0)
        self.assertGreater(result["last_trade_time"], 1_700_000_000)

    def test_kcex_mexc_style_T_is_trade_side_and_t_is_timestamp(self):
        now_ms = int(__import__("time").time() * 1000)
        with patch.object(config, "MIN_ORDERFLOW_TRADES", 2):
            snapshot = build_kcex_flow_snapshot(
                {}, None,
                {"success": True, "data": [
                    {"p": 100.0, "v": 2.0, "T": 1, "O": 1, "M": 2, "t": now_ms},
                    {"p": 101.0, "v": 1.0, "T": 2, "O": 2, "M": 2, "t": now_ms},
                    # Self-trades are excluded from directional volume.
                    {"p": 100.0, "v": 9.0, "T": 2, "O": 1, "M": 1, "t": now_ms},
                ]},
            )
        self.assertAlmostEqual(snapshot["native_cvd_ratio"], (200.0 - 101.0) / 301.0)
        self.assertAlmostEqual(snapshot["native_last_trade_time"], now_ms / 1000.0)

    def test_kcex_depth_and_tape_are_normalized_separately(self):
        now = time.time()
        trades = []
        for i in range(10):
            trades.append({
                "price": 100, "qty": 2 if i < 6 else 1,
                "side": "BUY" if i < 6 else "SELL", "time": now + i * 0.001,
            })
        result = build_kcex_flow_snapshot(
            {"funding_rate": 0.0001},
            {"bids": [[100, 3]], "asks": [[101, 1]]},
            {"data": trades},
        )
        self.assertGreater(result["native_cvd_ratio"], 0.0)
        self.assertGreater(result["native_depth_imbalance"], 0)
        self.assertEqual(result["funding_rate"], 0.0001)
        self.assertIn("KCEX_NATIVE", result["sources"])

    def test_stale_native_trade_tape_is_not_used_for_cvd(self):
        stale_time = time.time() - config.EXTERNAL_FLOW_MAX_AGE_SECONDS - 100
        trades = [
            {"p": 100, "v": 1, "T": 1, "M": 2, "t": stale_time}
            for _ in range(config.MIN_ORDERFLOW_TRADES)
        ]
        result = build_kcex_flow_snapshot(
            {}, {"bids": [[100, 4]], "asks": [[101, 2]]}, {"data": trades}
        )
        self.assertNotIn("native_cvd_ratio", result)
        self.assertIn("native_depth_imbalance", result)

    def test_public_taker_buy_sell_volume_is_used_as_cvd_fallback(self):
        now_ms = int(time.time() * 1000)
        client = BinanceFuturesMarketData()
        with patch.object(client, "exchange_symbols", return_value={"BTCUSDT"}), patch.object(
            client,
            "_get",
            side_effect=lambda path, params=None: {
                "/fapi/v1/depth": {"bids": [], "asks": []},
                "/fapi/v1/aggTrades": [],
                "/futures/data/openInterestHist": [],
                "/fapi/v1/premiumIndex": {},
                "/futures/data/globalLongShortAccountRatio": [],
                "/futures/data/takerlongshortRatio": [{
                    "buyVol": "150", "sellVol": "100", "buySellRatio": "1.5",
                    "timestamp": now_ms,
                }],
            }[path],
        ):
            snapshot = client.get_snapshot("BTCUSDT")
        self.assertAlmostEqual(snapshot["taker_cvd_ratio"], 0.2)
        self.assertAlmostEqual(snapshot["taker_buy_sell_ratio"], 1.5)
        self.assertIn("taker_cvd_ratio", snapshot)
        self.assertTrue(snapshot["available"])

    def test_missing_external_data_does_not_return_available_values(self):
        result = BinanceFuturesMarketData._trade_features([])
        self.assertEqual(result, {})


if __name__ == "__main__":
    unittest.main()
