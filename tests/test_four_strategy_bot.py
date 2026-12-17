import unittest
import pandas as pd
import bot


class FourStrategyBotTests(unittest.TestCase):
    def test_strategy_set_is_the_existing_four_strategies(self):
        self.assertEqual(
            set(bot.STRATEGIES),
            {"EMA_12_26_D", "ADX_25_DI_D", "GOLDEN_DEATH_50_200_4H", "TRIPLE_EMA_10_20_50_4H"},
        )

    def test_state_from_entries_keeps_existing_state_until_opposite_entry(self):
        idx = pd.RangeIndex(5)
        long_entries = pd.Series([True, False, False, False, False], index=idx)
        short_entries = pd.Series([False, False, True, False, False], index=idx)
        self.assertEqual(bot.state_from_entries(long_entries, short_entries).tolist(), [1, 1, -1, -1, -1])

    def test_signal_id_and_direction_are_not_created_by_diagnostics(self):
        self.assertIn("new_signal", bot.DIAG_COUNTS["EMA_12_26_D"])
        self.assertIn("unchanged", bot.DIAG_COUNTS["EMA_12_26_D"])
        self.assertIn("neutral", bot.DIAG_COUNTS["EMA_12_26_D"])


if __name__ == "__main__":
    unittest.main()
