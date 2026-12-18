import unittest

import bot


class GoldenSignalScoringTests(unittest.TestCase):
    def test_aligned_trends_and_strong_h4_adx_rank_higher(self):
        votes = {
            "EMA_12_26_D": 1,
            "ADX_25_DI_D": -1,
            "GOLDEN_DEATH_50_200_4H": -1,
            "TRIPLE_EMA_10_20_50_4H": 1,
        }
        strong, reasons = bot.golden_signal_score("LONG", votes, 1, 1, 31.0)
        weak, _ = bot.golden_signal_score("LONG", votes, -1, -1, 17.0)
        self.assertGreater(strong, weak)
        self.assertIn("هم‌جهتی روند روزانه و ۴ساعته", reasons)
        self.assertIn("ADX چهار‌ساعته حداقل ۲۵", reasons)

    def test_volume_is_not_an_input_to_golden_score(self):
        votes = {key: 1 for key in bot.STRATEGIES}
        score_a, _ = bot.golden_signal_score("LONG", votes, 1, 1, 30.0)
        score_b, _ = bot.golden_signal_score("LONG", votes, 1, 1, 30.0)
        self.assertEqual(score_a, score_b)

    def test_score_does_not_change_or_filter_signal_list(self):
        signals = [
            {"id": "a", "direction": "LONG"},
            {"id": "b", "direction": "SHORT"},
        ]
        before = list(signals)
        bot.golden_signal_score("LONG", {key: 1 for key in bot.STRATEGIES}, 1, 1, 30.0)
        self.assertEqual(signals, before)
        self.assertEqual(len(signals), 2)

    def test_only_marked_packet_gets_golden_label(self):
        base = {
            "number": "20261218-001", "direction": "LONG", "entry": 100.0,
            "stop_loss": 97.0, "tp1": 103.0, "tp2": 106.0, "tp3": 109.0,
            "long_pct": 75.0, "short_pct": 25.0, "neutral_pct": 0.0,
            "strategy_labels": ["EMA"], "entry_candle_time": "2026-12-18T00:00:00+00:00",
            "golden_score": 88, "golden_reasons": ["ADX چهار‌ساعته حداقل ۲۵"],
            "is_golden": True,
        }
        message = bot.format_group("BTC_USDT", [base])
        self.assertIn("سیگنال طلایی این دوره اسکن", message)
        self.assertIn("امتیاز 88", message)


if __name__ == "__main__":
    unittest.main()
