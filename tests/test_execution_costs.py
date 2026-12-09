import unittest
from execution_costs import estimated_taker_fee_pct


class ExecutionCostTests(unittest.TestCase):
    def test_limit_entry_and_target_exit_are_maker(self):
        self.assertAlmostEqual(estimated_taker_fee_pct("LIMIT", "TP1", 1, 1, 0.01), 0.0)

    def test_market_entry_and_target_exit_charge_one_taker_side(self):
        self.assertAlmostEqual(estimated_taker_fee_pct("MARKET", "TP1", 1, 1, 0.01), 0.01)

    def test_limit_entry_and_stop_charge_remaining_taker_size(self):
        self.assertAlmostEqual(estimated_taker_fee_pct("LIMIT", "SL", 0, 3, 0.01), 0.01)

    def test_break_even_after_tp1_charges_only_remaining_sixty_percent(self):
        self.assertAlmostEqual(estimated_taker_fee_pct("LIMIT", "BE", 1, 3, 0.01), 0.006)

    def test_market_entry_and_time_exit_after_tp1_charge_both_taker_legs(self):
        self.assertAlmostEqual(estimated_taker_fee_pct("MARKET", "TIME_EXIT", 1, 3, 0.01), 0.016)

    def test_market_entry_and_stop_with_no_tp_charge_two_taker_sides(self):
        self.assertAlmostEqual(estimated_taker_fee_pct("MARKET", "SL", 0, 3, 0.01), 0.02)


if __name__ == "__main__":
    unittest.main()
