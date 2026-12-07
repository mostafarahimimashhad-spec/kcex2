import unittest

from kcex_client import KCEXClient


class TestTickerNormalization(unittest.TestCase):
    def test_normalizes_contract_ticker(self):
        item = KCEXClient.normalize_ticker({
            "symbol": "BTC-USDT",
            "lastPrice": "65000.5",
            "riseFallRate": "0.025",
            "amount24": "12000000",
        })
        self.assertEqual(item["symbol"], "BTCUSDT")
        self.assertEqual(item["api_symbol"], "BTC-USDT")
        self.assertAlmostEqual(item["last"], 65000.5)
        self.assertAlmostEqual(item["change_pct"], 2.5)
        self.assertAlmostEqual(item["turnover"], 12000000.0)

    def test_handles_missing_ticker_values(self):
        item = KCEXClient.normalize_ticker({})
        self.assertEqual(item["symbol"], "")
        self.assertEqual(item["last"], 0.0)


if __name__ == "__main__":
    unittest.main()
