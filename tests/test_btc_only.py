import unittest
from unittest.mock import patch

import config
from bot import restrict_to_target_symbol


class BitcoinOnlyTests(unittest.TestCase):
    def test_keeps_only_btc_contract(self):
        contracts = {
            "BTCUSDT": {"_api_symbol": "BTC_USDT"},
            "ETHUSDT": {"_api_symbol": "ETH_USDT"},
            "SOLUSDT": {"_api_symbol": "SOL_USDT"},
        }
        with patch.object(config, "BTC_ONLY_MODE", True), patch.object(config, "BTC_SYMBOL", "BTCUSDT"):
            result = restrict_to_target_symbol(contracts)
        self.assertEqual(list(result), ["BTCUSDT"])
        self.assertEqual(result["BTCUSDT"]["_api_symbol"], "BTC_USDT")

    def test_missing_btc_does_not_fall_back_to_altcoin(self):
        contracts = {"ETHUSDT": {"_api_symbol": "ETH_USDT"}}
        with patch.object(config, "BTC_ONLY_MODE", True), patch.object(config, "BTC_SYMBOL", "BTCUSDT"):
            result = restrict_to_target_symbol(contracts)
        self.assertEqual(result, {})

    def test_multi_asset_mode_can_be_explicitly_enabled(self):
        contracts = {"BTCUSDT": {}, "ETHUSDT": {}}
        with patch.object(config, "BTC_ONLY_MODE", False):
            result = restrict_to_target_symbol(contracts)
        self.assertEqual(result, contracts)


if __name__ == "__main__":
    unittest.main()
