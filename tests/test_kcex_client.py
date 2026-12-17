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
        with patch.object(kcex_client, "API_BASES", ["https://first.example/api/v1", "https://second.example/api/v1"]), \
             patch.object(c.session, "get", side_effect=[denied, ok]) as get:
            result = c._get("/ticker/24hr")
        self.assertEqual(result, {"success": True, "data": []})
        self.assertEqual(get.call_args_list[0].args[0], "https://first.example/api/v1/ticker/24hr")
        self.assertEqual(get.call_args_list[1].args[0], "https://second.example/api/v1/ticker/24hr")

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
        info = {"symbols": [{"symbol": "BTCUSDT", "status": "ENABLED", "quoteAsset": "USDT"},
                            {"symbol": "OLDUSDT", "status": "DISABLED", "quoteAsset": "USDT"}]}
        ticker = [{"symbol": "BTCUSDT", "lastPrice": "110", "openPrice": "100", "quoteVolume": "90000000"},
                  {"symbol": "OLDUSDT", "lastPrice": "1", "openPrice": "1", "quoteVolume": "99000000"}]
        with patch.object(c, "_get", side_effect=[info, ticker]):
            out = c.tickers()
        self.assertEqual([x["symbol"] for x in out], ["BTCUSDT"])
        self.assertEqual(out[0]["api_symbol"], "BTCUSDT")
        self.assertAlmostEqual(out[0]["change_pct"], 10.0)
        self.assertEqual(out[0]["turnover"], 90_000_000)
        self.assertEqual(out[0]["price_source"], "KCEX")

    def test_parse_kcex_array_rows(self):
        rows = parse_klines([[1700000000000, "1", "2", "0.5", "1.5", "10", 1700000060000, "15"]])
        self.assertEqual(rows[0]["time"], 1700000000.0)
        self.assertEqual(rows[0]["volume"], 10.0)

    def test_error_payload_skips_to_next_host(self):
        from unittest.mock import Mock
        import kcex_client
        c = KCEXClient()
        bad = Mock(status_code=200); bad.json.return_value = {"code": 700004, "msg": "bad"}
        ok = Mock(status_code=200); ok.json.return_value = []
        with patch.object(kcex_client, "API_BASES", ["https://a.example/api/v1", "https://b.example/api/v1"]), \
             patch.object(c.session, "get", side_effect=[bad, ok]):
            self.assertEqual(c._get("/ticker/24hr"), [])

    def test_hour4_klines_come_from_hourly(self):
        c = KCEXClient()
        with patch.object(c, "_range", return_value=hour_rows(480, start=14400 * 1000)):
            h1, h4 = c.klines_1h_4h("BTC_USDT", 200, 120)
        self.assertEqual(len(h1), 200)
        self.assertEqual(len(h4), 120)

    def test_mexc_hour4_parameter_error_falls_back_to_hourly_aggregation(self):
        import kcex_client
        from kcex_client import KCEXError
        c = KCEXClient()
        start = 1_700_000_000
        end = start + 8 * 3600
        hourly = hour_rows(8, start=start - (start % 3600))

        def fake_get(path, params=None, bases=None):
            if params["interval"] == "Hour4":
                raise KCEXError("API code=600 Parameter error params={}")
            return {"success": True, "code": 0, "data": {
                "time": [int(r["time"]) for r in hourly],
                "open": [r["open"] for r in hourly],
                "high": [r["high"] for r in hourly],
                "low": [r["low"] for r in hourly],
                "close": [r["close"] for r in hourly],
                "vol": [r["volume"] for r in hourly],
            }}

        with patch.object(kcex_client, "FALLBACK_API_BASES", ["https://fb.example/api/v1"]), \
             patch.object(c, "_get", side_effect=fake_get):
            rows = c._range_fallback("BTCUSDT", "Hour4", start, end)
        self.assertTrue(rows)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["volume"], 40.0)

    def test_fallback_rejects_empty_candle_response(self):
        import kcex_client
        from kcex_client import KCEXError
        c = KCEXClient()
        with patch.object(kcex_client, "FALLBACK_API_BASES", ["https://fb.example/api/v1"]), \
             patch.object(c, "_get", return_value={"success": True, "code": 0, "data": {"time": [], "open": [], "high": [], "low": [], "close": [], "vol": []}}):
            with self.assertRaises(KCEXError):
                c._range_fallback("BTCUSDT", "Hour4", 1_700_000_000, 1_700_100_000)


if __name__ == "__main__":
    unittest.main()


class FallbackTests(unittest.TestCase):
    def test_switches_to_fallback_when_kcex_blocked(self):
        import kcex_client
        from kcex_client import KCEXError
        c = KCEXClient()
        fb_rows = {"data": [{"symbol": "BTC_USDT", "lastPrice": 65000, "amount24": 9e7, "riseFallRate": 0.02}]}

        def fake_get(path, params=None, bases=None):
            if bases:  # fallback host
                return fb_rows
            raise KCEXError("HTTP 403")
        with patch.object(kcex_client, "FALLBACK_API_BASES", ["https://fb.example/api/v1"]), \
             patch.object(c, "_get", side_effect=fake_get):
            out = c.tickers()
        self.assertEqual(out[0]["symbol"], "BTCUSDT")
        self.assertEqual(out[0]["price_source"], "MEXC")
        self.assertTrue(c._primary_down)

    def test_no_fallback_raises(self):
        import kcex_client
        from kcex_client import KCEXError
        c = KCEXClient()
        with patch.object(kcex_client, "FALLBACK_API_BASES", []), \
             patch.object(c, "_get", side_effect=KCEXError("HTTP 403")):
            with self.assertRaises(KCEXError):
                c.tickers()
