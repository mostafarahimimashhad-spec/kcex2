import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from factor_research import (
    evaluate_accuracy,
    make_factor_rows,
    parse_klines,
)


def candles(n=130, start=1_700_000_000_000, trend=0.1):
    rows = []
    for i in range(n):
        close = 100.0 + i * trend
        rows.append({
            "time_ms": float(start + i * 900_000),
            "open": close - 0.05,
            "high": close + 0.3,
            "low": close - 0.3,
            "close": close,
            "volume": 100.0,
            "quote_volume": 10_000.0,
            "trades": 100.0,
            "taker_buy_quote": 5_500.0,
        })
    return rows


class FactorResearchTests(unittest.TestCase):
    def test_parse_binance_kline_retains_taker_buy_quote(self):
        row = [1700000000000, "10", "11", "9", "10.5", "100", 1700000899999,
               "1000", 80, "60", "650", "0"]
        parsed = parse_klines([row])
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["taker_buy_quote"], 650.0)
        self.assertEqual(parsed[0]["quote_volume"], 1000.0)

    def test_cvd_vote_is_based_on_exchange_taker_buy_quote_volume(self):
        rows = candles(5)
        for row in rows:
            row["taker_buy_quote"] = 8_000.0
        votes = make_factor_rows("BTCUSDT", rows, [], [], [], {})
        self.assertEqual(votes[-1]["vote_order_flow_cvd"], "LONG")
        self.assertGreater(votes[-1]["value_order_flow_cvd"], 0.05)

    def test_missing_historical_feeds_stay_blank_not_neutral(self):
        rows = make_factor_rows("BTCUSDT", candles(), [], [], [], {})
        last = rows[-1]
        self.assertEqual(last["vote_orderbook_imbalance"], "")
        self.assertEqual(last["vote_liquidations"], "")
        self.assertEqual(last["vote_news_event_risk"], "")

    def test_market_structure_detects_breakout_of_prior_twenty_bar_range(self):
        rows = candles(30, trend=0.0)
        for row in rows:
            row["open"] = row["close"] = 100.0
            row["high"] = 101.0
            row["low"] = 99.0
        rows[-1]["close"] = 103.0
        rows[-1]["high"] = 103.2
        result = make_factor_rows("BTCUSDT", rows, [], [], [], {})
        self.assertEqual(result[-1]["vote_market_structure"], "LONG")
        self.assertEqual(result[-1]["value_structure_reason"], "BOS_UP")

    def test_long_short_and_funding_are_joined_asof(self):
        rows = candles(130)
        funding = [{"fundingTime": rows[100]["time_ms"], "fundingRate": 0.0005}]
        ratios = [{"timestamp": rows[100]["time_ms"], "longShortRatio": 1.3}]
        result = make_factor_rows("ETHUSDT", rows, funding, [], ratios, {})
        self.assertEqual(result[105]["vote_funding_rate"], "SHORT")
        self.assertEqual(result[105]["vote_long_short_ratio"], "SHORT")
        self.assertEqual(result[98]["vote_funding_rate"], "")

    def test_btc_cross_market_reference_can_be_eth(self):
        rows = candles(40, trend=0.2)
        benchmark = {int(row["time_ms"]): 100.0 for row in rows}
        result = make_factor_rows("BTCUSDT", rows, [], [], [], benchmark)
        self.assertIsNotNone(result[-1]["value_relative_strength_vs_reference_4h_pct"])
        self.assertEqual(result[-1]["vote_cross_market"], "LONG")

    def test_accuracy_uses_future_returns_and_excludes_near_flat_from_accuracy(self):
        rows = [
            {"vote_order_flow_cvd": "LONG", "forward_return_1h_pct": 1.0},
            {"vote_order_flow_cvd": "SHORT", "forward_return_1h_pct": -1.0},
            {"vote_order_flow_cvd": "LONG", "forward_return_1h_pct": 0.01},
            {"vote_order_flow_cvd": "", "forward_return_1h_pct": 1.0},
        ]
        accuracy = evaluate_accuracy(rows, "30d")
        record = next(x for x in accuracy if x["factor"] == "order_flow_cvd" and x["horizon"] == "1h")
        self.assertEqual(record["evaluations"], 4)
        self.assertEqual(record["directional_votes"], 3)
        self.assertEqual(record["unavailable_votes"], 1)
        self.assertEqual(record["usable_outcomes"], 2)
        self.assertEqual(record["accuracy_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
