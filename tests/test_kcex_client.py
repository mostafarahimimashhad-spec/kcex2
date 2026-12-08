import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kcex_client import KCEXClient, aggregate_4h, normalize_symbol, parse_klines


def hour_rows(n, start=1_700_006_400, price=100.0):
    return [{"time": float(start + i * 3600), "open": price, "high": price + 1, "low": price - 1,
             "close": price + 0.5, "volume": 10.0} for i in range(n)]


class ClientTests(unittest.TestCase):
    def test_symbol_normalization(self):
        self.assertEqual(normalize_symbol("BTC_USDT"), "BTCUSDT")
        self.assertEqual(normalize_symbol("eth/usdt"), "ETHUSDT")

    def test_parse_dict_of_arrays_and_ms_time(self):
        payload = {"success": True, "data": {"time": [1700000000000, 1700000300000], "open": [1, 2],
                   "high": [2, 3], "low": [0.5, 1], "close": [1.5, 2.5], "vol": [10, 20]}}
        rows = parse_klines(payload)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["time"], 1700000000.0)
        self.assertEqual(rows[1]["close"], 2.5)

    def test_parse_idx_timestamp_in_dict_rows(self):
        rows = parse_klines([{"idx": 1700000000000, "open": "1", "high": "2",
                              "low": "0.5", "close": "1.5", "vol": "10"}])
        self.assertEqual(rows[0]["time"], 1700000000.0)
        self.assertEqual(rows[0]["volume"], 10.0)

    def test_http_403_tries_second_configured_kcex_host(self):
        from unittest.mock import Mock, call
        import kcex_client
        c = KCEXClient()
        denied = Mock(status_code=403)
        ok = Mock(status_code=200)
        ok.json.return_value = {"success": True, "data": []}
        with patch.object(kcex_client, "API_BASES", ["https://first.example/fapi/v1", "https://second.example/api/v1"]), \
             patch.object(c.session, "get", side_effect=[denied, ok]) as get:
            result = c._get("/contract/ticker")
        self.assertEqual(result, {"success": True, "data": []})
        self.assertEqual(get.call_args_list[0].args[0], "https://first.example/fapi/v1/contract/ticker")
        self.assertEqual(get.call_args_list[1].args[0], "https://second.example/api/v1/contract/ticker")

    def test_optional_proxy_is_applied_from_environment(self):
        with patch.dict(os.environ, {"KCEX_HTTP_PROXY": "http://proxy.example:8080"}):
            c = KCEXClient()
        self.assertEqual(c.session.proxies.get("http"), "http://proxy.example:8080")
        self.assertEqual(c.session.proxies.get("https"), "http://proxy.example:8080")

    def test_403_error_includes_edge_diagnostics(self):
        from unittest.mock import Mock
        import kcex_client
        c = KCEXClient()
        denied = Mock(status_code=403)
        denied.headers = {"server": "cloudflare", "cf-ray": "abc123"}
        denied.text = "Access denied by edge policy"
        with patch.object(kcex_client, "API_BASES", ["https://blocked.example/fapi/v1"]), \
             patch.object(c.session, "get", return_value=denied):
            with self.assertRaisesRegex(Exception, "cf-ray=abc123"):
                c._get("/contract/ticker")

    def test_aggregate_4h(self):
        rows = hour_rows(12, start=14400 * 100)  # three full 4h buckets
        out = aggregate_4h(rows)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0]["high"], 101.0)
        self.assertEqual(out[0]["volume"], 40.0)
        self.assertEqual(out[0]["time"], 14400.0 * 100)

    def test_aggregate_keeps_only_newest_partial_bucket(self):
        rows = hour_rows(9, start=14400 * 100 + 3600)  # first bucket partial (3), last partial (2)
        out = aggregate_4h(rows)
        times = [r["time"] for r in out]
        self.assertNotIn(14400.0 * 100, times)   # old partial bucket dropped
        self.assertEqual(times[-1], 14400.0 * 102)  # newest partial bucket kept

    def test_tickers_use_kcex_fields(self):
        c = KCEXClient()
        detail = {"data": [{"symbol": "BTC_USDT", "state": 0, "quoteCoin": "USDT"},
                           {"symbol": "OLD_USDT", "state": 1, "quoteCoin": "USDT"}]}
        ticker = {"data": [{"symbol": "BTC_USDT", "lastPrice": 65000, "amount24": 90_000_000, "riseFallRate": 0.025},
                           {"symbol": "OLD_USDT", "lastPrice": 1, "amount24": 99_000_000, "riseFallRate": 0.1}]}
        with patch.object(c, "_get", side_effect=[detail, ticker]):
            out = c.tickers()
        self.assertEqual([t["symbol"] for t in out], ["BTCUSDT"])
        self.assertEqual(out[0]["api_symbol"], "BTC_USDT")
        self.assertAlmostEqual(out[0]["change_pct"], 2.5)
        self.assertEqual(out[0]["turnover"], 90_000_000)
        self.assertEqual(out[0]["price_source"], "KCEX")

    def test_hour4_klines_come_from_hourly(self):
        c = KCEXClient()
        with patch.object(c, "_range", return_value=hour_rows(480, start=14400 * 1000)):
            h1, h4 = c.klines_1h_4h("BTC_USDT", 200, 120)
        self.assertEqual(len(h1), 200)
        self.assertEqual(len(h4), 120)


if __name__ == "__main__":
    unittest.main()
