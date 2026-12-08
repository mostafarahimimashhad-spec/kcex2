import unittest
from unittest.mock import Mock, patch

from kcex_client import KCEXClient


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self.data


class TestBinanceFuturesAdapter(unittest.TestCase):
    def setUp(self):
        self.client = KCEXClient()

    def test_ticker_filters_to_kcex_allowlist_and_active_perpetuals(self):
        exchange_info = {"symbols": [
            {"symbol": "BTCUSDT", "status": "TRADING", "contractType": "PERPETUAL", "quoteAsset": "USDT"},
            {"symbol": "NOTINLISTUSDT", "status": "TRADING", "contractType": "PERPETUAL", "quoteAsset": "USDT"},
            {"symbol": "BTCUSDT_260627", "status": "TRADING", "contractType": "CURRENT_QUARTER", "quoteAsset": "USDT"},
        ]}
        ticker_data = [
            {"symbol": "BTCUSDT", "lastPrice": "65000", "priceChangePercent": "2.5", "quoteVolume": "90000000"},
            {"symbol": "NOTINLISTUSDT", "lastPrice": "1", "priceChangePercent": "5", "quoteVolume": "90000000"},
        ]
        with patch.object(self.client, "_get_json", side_effect=[exchange_info, ticker_data]):
            result = self.client.tickers()
        self.assertEqual([x["symbol"] for x in result], ["BTCUSDT"])
        self.assertEqual(result[0]["price_source"], "BINANCE_USDM")

    def test_kline_interval_and_normalization(self):
        self.client._exchange_symbols = {"BTCUSDT"}
        with patch.object(self.client, "_get_json", return_value=[
            [1700000000000, "10", "12", "9", "11", "123", 1700000299999, "1000"]
        ]) as get_json:
            rows = self.client.klines("BTCUSDT", "Min5", 10)
        get_json.assert_called_once()
        self.assertEqual(get_json.call_args.args[0], "/fapi/v1/klines")
        self.assertEqual(get_json.call_args.kwargs["params"]["interval"], "5m")
        self.assertEqual(rows[0]["time"], 1700000000.0)
        self.assertEqual(rows[0]["close"], 11.0)

    def test_rejects_symbol_not_in_kcex_allowlist(self):
        with self.assertRaises(ValueError):
            self.client.klines("NOTINLISTUSDT", "Min5", 10)


if __name__ == "__main__":
    unittest.main()
