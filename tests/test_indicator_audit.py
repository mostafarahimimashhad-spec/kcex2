import unittest
from indicator_audit import build_indicator_audit


class IndicatorAuditTests(unittest.TestCase):
    def test_vote_correctness_uses_realized_trade_direction_and_gross_r(self):
        rows = [
            {"status": "closed", "direction": "LONG", "r_gross": 1.0, "vote_5m_rsi": "LONG"},
            {"status": "closed", "direction": "LONG", "r_gross": -1.0, "vote_5m_rsi": "SHORT"},
            {"status": "closed", "direction": "SHORT", "r_gross": -0.5, "vote_5m_rsi": "LONG"},
            {"status": "closed", "direction": "LONG", "r_gross": 0.3, "vote_5m_rsi": "SHORT"},
            {"status": "closed", "direction": "SHORT", "r_gross": 0.0, "vote_5m_rsi": "SHORT"},
            {"status": "cancelled", "direction": "LONG", "r_gross": 0.0, "vote_5m_rsi": "LONG"},
            {"status": "closed", "direction": "LONG", "r_gross": 0.4, "vote_5m_rsi": "NEUTRAL"},
        ]
        result = build_indicator_audit(rows)
        self.assertEqual(len(result), 1)
        row = result[0]
        self.assertEqual(row["samples"], 4)
        self.assertEqual(row["correct_predictions"], 3)
        self.assertEqual(row["directional_accuracy_pct"], 75.0)
        self.assertEqual(row["aligned_with_bot"], 1)
        self.assertEqual(row["opposed_to_bot"], 3)


if __name__ == "__main__":
    unittest.main()
