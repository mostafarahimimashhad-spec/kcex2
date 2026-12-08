import unittest
from vote_engine import summarize_votes
from analysis_engine import LONG, SHORT, NEUTRAL

class ConsensusTests(unittest.TestCase):
    def test_sixty_percent_of_directional_votes_passes(self):
        votes = {f"v{i}": LONG for i in range(6)}
        votes.update({f"n{i}": SHORT for i in range(4)})
        result = summarize_votes(votes, threshold=60)
        self.assertTrue(result["passed"])
        self.assertEqual(result["long_pct"], 60.0)
        self.assertEqual(result["valid_votes"], 10)

    def test_neutral_and_missing_are_excluded_from_denominator(self):
        votes = {"a": LONG, "b": LONG, "c": LONG, "d": SHORT, "e": SHORT,
                 "neutral": NEUTRAL, "missing": None}
        result = summarize_votes(votes, threshold=60)
        self.assertTrue(result["passed"])
        self.assertEqual(result["long_pct"], 60.0)
        self.assertEqual(result["valid_votes"], 5)
        self.assertEqual(result["neutral_votes"], 1)
        self.assertEqual(result["unavailable_votes"], 1)

    def test_no_directional_votes_cannot_pass(self):
        result = summarize_votes({"a": NEUTRAL, "b": None}, threshold=60)
        self.assertFalse(result["passed"])
        self.assertEqual(result["valid_votes"], 0)

if __name__ == "__main__":
    unittest.main()
