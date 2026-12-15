"""Tests for the two-part council (trend voters + supporting components)."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import council as co
from analysis_engine import LONG, SHORT, NEUTRAL
from pipeline import evaluate_symbol


def gen(n, step, start_price, drift, noise, end_time=1_700_000_000, seed=1):
    rnd = random.Random(seed)
    t0 = int(end_time // step * step) - (n - 1) * step
    out, p = [], start_price
    for i in range(n):
        o = p
        p = p * (1 + drift + rnd.gauss(0, noise))
        h = max(o, p) * (1 + abs(rnd.gauss(0, noise / 2)))
        l = min(o, p) * (1 - abs(rnd.gauss(0, noise / 2)))
        out.append({"time": t0 + i * step, "open": o, "high": h, "low": l, "close": p,
                    "volume": 100 + rnd.random() * 50})
    return out


def market(drift, seed=1):
    c1h = gen(220, 3600, 100.0, drift, 0.004, seed=seed)
    c15 = gen(220, 900, c1h[-1]["close"] * (1 - drift * 40), drift / 3, 0.003, seed=seed + 1)
    c5 = gen(220, 300, c15[-1]["close"] * (1 - drift * 8), drift / 9, 0.002, seed=seed + 2)
    return c5, c15, c1h


class TallyTests(unittest.TestCase):
    def test_neutral_votes_stay_in_denominator(self):
        votes = {f"a{i}": LONG for i in range(6)}
        votes.update({f"n{i}": NEUTRAL for i in range(2)})
        votes.update({f"s{i}": SHORT for i in range(2)})
        r = co.summarize_trend(votes, threshold=60, min_voters=5)
        self.assertEqual(r["valid"], 10)
        self.assertEqual(r["direction"], LONG)
        self.assertAlmostEqual(r["long_pct"], 60.0)

    def test_below_threshold_is_neutral(self):
        votes = {f"a{i}": LONG for i in range(5)}
        votes.update({f"s{i}": SHORT for i in range(5)})
        self.assertEqual(co.summarize_trend(votes, 60, 5)["direction"], NEUTRAL)

    def test_missing_feeds_are_not_votes(self):
        votes = {"a": LONG, "b": None, "c": None}
        self.assertEqual(co.summarize_trend(votes, 60, 1)["valid"], 1)

    def test_too_few_voters_cannot_pass(self):
        votes = {f"a{i}": LONG for i in range(10)}
        self.assertFalse(co.summarize_trend(votes, 60, 50)["passed"])

    def test_support_percent_ignores_neutral_and_missing(self):
        r = co.summarize_support({"a": 1, "b": 1, "c": 1, "d": -1, "e": 0, "f": None})
        self.assertEqual(r["active"], 4)
        self.assertAlmostEqual(r["agree_pct"], 75.0)


class VoterTests(unittest.TestCase):
    def test_uptrend_gets_long_majority_with_100_plus_voters(self):
        c5, c15, c1h = market(0.0025)
        votes = co.build_trend_votes(c5, c15, c1h)
        r = co.summarize_trend(votes)
        self.assertGreaterEqual(r["total_slots"], 100)
        self.assertGreaterEqual(r["valid"], 100)
        self.assertEqual(r["direction"], LONG)

    def test_downtrend_gets_short_majority(self):
        c5, c15, c1h = market(-0.0025)
        r = co.summarize_trend(co.build_trend_votes(c5, c15, c1h))
        self.assertEqual(r["direction"], SHORT)

    def test_flow_feeds_only_vote_when_present(self):
        c5, c15, c1h = market(0.002)
        without = co.build_trend_votes(c5, c15, c1h)
        with_flow = co.build_trend_votes(c5, c15, c1h, flow={"cvd_ratio": 0.7})
        self.assertNotIn("flow:cvd", without)
        self.assertEqual(with_flow["flow:cvd"], LONG)

    def test_support_votes_are_direction_aware(self):
        c5, c15, c1h = market(0.0025)
        ctx = {"c5": c5, "c15": c15, "c1h": c1h, "ticker": {"turnover_usdt": 2e8, "change_pct": 4.0},
               "flow": {}, "intel": {"headline_count": 2, "score": 0.5, "critical_bearish": False},
               "market": {"median_change": 0.5, "breadth_pct": 62}, "price": c15[-1]["close"],
               "atr15": c15[-1]["close"] * 0.003, "support": 0.0, "resistance": float("inf"),
               "min_turnover": 5e7}
        up = co.build_support_votes(ctx, LONG)
        dn = co.build_support_votes(ctx, SHORT)
        self.assertEqual(up["news_sentiment"], 1)
        self.assertEqual(dn["news_sentiment"], -1)
        self.assertGreaterEqual(co.summarize_support(up)["total_slots"], 40)


class PipelineTests(unittest.TestCase):
    def _ticker(self, c15, turnover=80_000_000.0):
        return {"symbol": "TESTUSDT", "last_price": c15[-1]["close"],
                "turnover_usdt": turnover, "change_pct": 3.0, "bid": None, "ask": None}

    def test_bitcoin_is_never_evaluated(self):
        c5, c15, c1h = market(0.0025)
        cand, reason, _ = evaluate_symbol("BTCUSDT", self._ticker(c15), c5, c15, c1h, {}, None)
        self.assertIsNone(cand)
        self.assertEqual(reason, "excluded_symbol")

    def test_turnover_below_configured_minimum_is_rejected(self):
        c5, c15, c1h = market(0.0025)
        minimum = float(config.MIN_24H_TURNOVER_USDT)
        cand, reason, _ = evaluate_symbol(
            "TESTUSDT", self._ticker(c15, max(0.0, minimum - 1.0)),
            c5, c15, c1h, {}, None,
        )
        self.assertIsNone(cand)
        self.assertEqual(reason, "below_turnover")

    def test_turnover_at_configured_minimum_passes_the_turnover_gate(self):
        c5, c15, c1h = market(0.0005, seed=1)
        minimum = float(config.MIN_24H_TURNOVER_USDT)
        cand, reason, detail = evaluate_symbol(
            "TESTUSDT", self._ticker(c15, minimum), c5, c15, c1h, {}, None,
        )
        self.assertNotEqual(reason, "below_turnover", detail)

    def test_candidate_carries_both_council_parts(self):
        c5, c15, c1h = market(0.0005, seed=113)
        ticker = self._ticker(c15)
        ticker["last_price"] = c1h[-1]["close"]
        # This synthetic market intentionally has limited opposing-level room;
        # isolate the council/ranking assertions from the independent risk gate.
        def synthetic_risk(direction, entry, atr_value, support, resistance):
            is_long = direction == LONG
            return {
                "entry": entry, "sl": entry * (0.98 if is_long else 1.02),
                "tp1": entry * (1.028 if is_long else 0.972),
                "risk_pct": 2.0, "stop_atr": 2.0, "target_count": 1.0,
            }
        from unittest.mock import patch
        with patch("pipeline.make_risk_levels", side_effect=synthetic_risk), \
             patch("pipeline.make_pullback_limit_entry", return_value=None):
            cand, reason, _ = evaluate_symbol(
                "TESTUSDT", ticker, c5, c15, c1h, {}, None,
                btc_trend={"direction": LONG, "1h": LONG, "4h": LONG},
            )
        self.assertIsNone(reason)
        self.assertEqual(cand["direction"], SHORT)
        self.assertEqual(cand["original_direction"], LONG)
        self.assertEqual(cand["signal_mode"], "CONTRARIAN")
        self.assertGreaterEqual(cand["consensus"]["short_pct"], 60.0)
        self.assertGreaterEqual(cand["consensus"]["valid_votes"], 100)
        self.assertIn("agree_pct", cand["support"])
        self.assertLess(cand["risk"]["entry"], cand["risk"]["sl"])
        self.assertLess(cand["risk"]["tp1"], cand["risk"]["entry"])

    def test_stretched_move_is_no_longer_filtered_as_late(self):
        # Late-entry / stretch filters were removed on request; a stretched move may signal.
        c5, c15, c1h = market(0.0025, seed=3)
        cand, reason, _ = evaluate_symbol("TESTUSDT", self._ticker(c15), c5, c15, c1h, {}, None)
        self.assertNotIn(reason, {"late_entry_rejected", "spike_rejected", "volatility_rejected"})

    def test_telegram_card_is_short_and_has_both_percentages(self):
        import bot
        c5, c15, c1h = market(0.0005, seed=113)
        ticker = self._ticker(c15)
        ticker["last_price"] = c1h[-1]["close"]
        def synthetic_risk(direction, entry, atr_value, support, resistance):
            is_long = direction == LONG
            return {
                "entry": entry, "sl": entry * (0.98 if is_long else 1.02),
                "tp1": entry * (1.028 if is_long else 0.972),
                "risk_pct": 2.0, "stop_atr": 2.0, "target_count": 1.0,
            }
        from unittest.mock import patch
        with patch("pipeline.make_risk_levels", side_effect=synthetic_risk), \
             patch("pipeline.make_pullback_limit_entry", return_value=None):
            cand, _, _ = evaluate_symbol(
                "TESTUSDT", ticker, c5, c15, c1h, {}, None,
                btc_trend={"direction": LONG, "1h": LONG, "4h": LONG},
            )
        text = bot.build_signal_message("TESTUSDT", cand["ticker"], cand["consensus"], cand["metrics"],
                                        cand["risk"], support=cand["support"], entry_type=cand["entry_type"],
                                        signal_reasons=cand["signal_reasons"])
        self.assertIn("امتیاز وزنی اندیکاتورها", text)
        self.assertIn("دلایل سیگنال", text)
        self.assertIn(cand["signal_reasons"][0], text)
        self.assertNotIn("نه احتمال سود", text)
        self.assertIn("تأییدیه‌ها", text)
        self.assertLessEqual(len(text.splitlines()), 12)
        self.assertLess(len(text), 700)

    def test_random_noise_does_not_pass_consensus(self):
        passed = 0
        for seed in range(1, 15):
            c5, c15, c1h = market(0.0, seed=seed)
            cand, _, _ = evaluate_symbol("TESTUSDT", self._ticker(c15), c5, c15, c1h, {}, None)
            passed += 1 if cand else 0
        self.assertLessEqual(passed, 5)


if __name__ == "__main__":
    unittest.main()


class ConfiguredQualityGateTests(unittest.TestCase):
    def test_early_gate_uses_configured_fast_and_htf_thresholds(self):
        from pipeline import _early_gate_reason
        old_fast = config.EARLY_FAST_MIN_PCT
        old_htf = config.EARLY_HTF_MAX_OPPOSE_PCT
        try:
            config.EARLY_FAST_MIN_PCT = 55.0
            config.EARLY_HTF_MAX_OPPOSE_PCT = 50.0
            self.assertEqual(_early_gate_reason(54.9, 20.0), "early_rejected")
            self.assertEqual(_early_gate_reason(70.0, 50.1), "htf_opposed_rejected")
            self.assertIsNone(_early_gate_reason(55.0, 50.0))
        finally:
            config.EARLY_FAST_MIN_PCT = old_fast
            config.EARLY_HTF_MAX_OPPOSE_PCT = old_htf

    def test_minimum_quality_score_is_enforced(self):
        from pipeline import _quality_gate_reason
        old_min = config.MIN_QUALITY_SCORE
        try:
            config.MIN_QUALITY_SCORE = 66.0
            self.assertEqual(_quality_gate_reason(65.99), "quality_score_rejected")
            self.assertIsNone(_quality_gate_reason(66.0))
        finally:
            config.MIN_QUALITY_SCORE = old_min
