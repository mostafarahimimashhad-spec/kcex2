import unittest
import config
from entry_planner import trade_cost_ratio


class EntryCostTests(unittest.TestCase):
    def test_limit_entry_costs_one_taker_side_less_than_market_entry(self):
        ticker = {"bid": 100.0, "ask": 100.0}
        risk = {"risk_pct": 1.0}
        _, market_ratio = trade_cost_ratio(ticker, risk, "MARKET")
        _, limit_ratio = trade_cost_ratio(ticker, risk, "LIMIT")
        self.assertAlmostEqual(market_ratio - limit_ratio, config.TAKER_FEE_PCT / risk["risk_pct"])

    def test_missing_entry_type_defaults_to_conservative_market(self):
        ticker = {"bid": 100.0, "ask": 100.0}
        risk = {"risk_pct": 1.0}
        self.assertEqual(trade_cost_ratio(ticker, risk), trade_cost_ratio(ticker, risk, "MARKET"))


if __name__ == "__main__":
    unittest.main()
