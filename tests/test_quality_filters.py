import unittest

from analysis_engine import (
    LONG, SHORT, entry_quality_filters, make_risk_levels, score_signal_quality,
    indicator_vote_gate, professional_confluence_gate, calculate_master_vote_consensus,
    structural_direction_gate,
)


def rising_candles(count, start=100.0, step=0.1, volume=100.0, interval=300):
    rows = []
    for i in range(count):
        close = start + i * step
        open_price = close - step * 0.2
        rows.append({
            "time": float(i * interval),
            "open": open_price,
            "high": close + 0.3,
            "low": open_price - 0.3,
            "close": close,
            "volume": volume,
        })
    return rows


class EntryQualityFilterTests(unittest.TestCase):
    def make_valid_long(self):
        candles_5m = rising_candles(40, interval=300)
        previous = candles_5m[-1]
        candles_5m.append({
            "time": 40 * 300,
            "open": previous["close"],
            "high": previous["close"] + 1.0,
            "low": previous["close"] - 0.1,
            "close": previous["close"] + 0.8,
            "volume": 150.0,
        })
        candles_15m = rising_candles(100, interval=900)
        candles_1h = rising_candles(80, interval=3600)
        return candles_5m, candles_15m, candles_1h

    def test_confirmed_long_passes_quality_filters(self):
        c5, c15, c1h = self.make_valid_long()
        ok, reasons, details = entry_quality_filters(
            LONG, c5, c15, c1h, 1.0, support=108.0, resistance=115.0
        )
        self.assertTrue(ok, reasons)
        self.assertGreaterEqual(details["volume_ratio"], 1.2)
        self.assertLessEqual(details["ema20_extension_atr"], 1.5)
        self.assertEqual(details["trend_1h_match"], 1.0)

    def test_low_volume_rejects_entry(self):
        c5, c15, c1h = self.make_valid_long()
        c5[-1]["volume"] = 100.0
        old_required = __import__("config").REQUIRE_VOLUME_CONFIRMATION
        __import__("config").REQUIRE_VOLUME_CONFIRMATION = True
        try:
            ok, reasons, _ = entry_quality_filters(
                LONG, c5, c15, c1h, 1.0, support=108.0, resistance=115.0
            )
        finally:
            __import__("config").REQUIRE_VOLUME_CONFIRMATION = old_required
        self.assertFalse(ok)
        self.assertIn("5m_volume_not_confirmed", reasons)

    def test_opposite_hourly_trend_rejects_entry(self):
        c5, c15, _ = self.make_valid_long()
        c1h = rising_candles(80, start=120.0, step=-0.1, interval=3600)
        old_required = __import__("config").REQUIRE_1H_TREND
        __import__("config").REQUIRE_1H_TREND = True
        try:
            ok, reasons, _ = entry_quality_filters(
                LONG, c5, c15, c1h, 1.0, support=108.0, resistance=115.0
            )
        finally:
            __import__("config").REQUIRE_1H_TREND = old_required
        self.assertFalse(ok)
        self.assertIn("1h_trend_mismatch", reasons)

    def test_insufficient_5m_data_rejects_entry(self):
        c5 = rising_candles(10)
        c15 = rising_candles(100, interval=900)
        c1h = rising_candles(80, interval=3600)
        ok, reasons, _ = entry_quality_filters(
            LONG, c5, c15, c1h, 1.0, support=108.0, resistance=115.0
        )
        self.assertFalse(ok)
        self.assertIn("insufficient_5m_history", reasons)

    def test_default_profile_is_balanced_not_overly_strict(self):
        import config
        self.assertEqual(config.MIN_CONSENSUS_PCT, 50.0)
        self.assertEqual(config.MIN_VOTE_COVERAGE_PCT, 55.0)
        self.assertEqual(config.MIN_BASE_COVERAGE_FOR_SIGNAL, 55.0)
        self.assertLessEqual(config.MAX_SIGNALS_PER_SCAN, 4)
        self.assertEqual(config.BASE_ENGINE_WEIGHT, 0.55)
        self.assertEqual(config.PROFESSIONAL_ENGINE_WEIGHT, 0.45)
        self.assertFalse(config.REQUIRE_1H_TREND)
        self.assertFalse(config.REQUIRE_VOLUME_CONFIRMATION)
        self.assertFalse(config.REQUIRE_5M_CONFIRMATION)
        self.assertEqual(config.MAX_EMA20_EXTENSION_ATR, 3.8)
        self.assertEqual(config.MIN_STOP_ATR_MULT, 0.75)
        self.assertEqual(config.MAX_STOP_ATR_MULT, 2.2)
        self.assertEqual(config.MIN_TP1_ROOM_R, 1.10)



class EliteSignalScoringTests(unittest.TestCase):
    def test_independent_confluence_scores_above_conflicting_setup(self):
        base = {"long_pct": 82.0, "short_pct": 18.0, "coverage_pct": 90.0}
        decision = {"confidence": 82.0, "disagreement": False}
        entry = {"trend_1h_match": 1.0, "volume_ratio": 1.6}
        risk = {"tp1_room_r": 1.7}
        strong = {
            "direction": LONG, "coverage_pct": 65.0,
            "groups": {
                "structure": {"available": True, "confidence": 0.8, "bias": 0.8},
                "smc": {"available": True, "confidence": 0.8, "bias": 0.6},
                "flow": {"available": True, "confidence": 0.8, "bias": 0.5},
            },
        }
        weak = {
            "direction": SHORT, "coverage_pct": 30.0,
            "groups": {
                "structure": {"available": True, "confidence": 0.8, "bias": -0.6},
                "smc": {"available": True, "confidence": 0.8, "bias": -0.5},
            },
        }
        strong_score, _ = score_signal_quality(LONG, base, strong, decision, entry, risk)
        weak_score, _ = score_signal_quality(LONG, base, weak, {**decision, "disagreement": True}, entry, risk)
        self.assertGreater(strong_score, weak_score)
        self.assertGreaterEqual(strong_score, 70.0)

    def test_missing_professional_groups_are_neutral_not_fabricated(self):
        base = {"long_pct": 75.0, "short_pct": 25.0, "coverage_pct": 80.0}
        decision = {"confidence": 75.0}
        score, details = score_signal_quality(
            LONG, base, {"direction": "NEUTRAL", "coverage_pct": 0.0, "groups": {}},
            decision, {"trend_1h_match": 0.0, "volume_ratio": 1.0}, {"tp1_room_r": 1.0}
        )
        self.assertEqual(details["professional_alignment"], 50.0)
        self.assertEqual(details["group_confluence"], 50.0)
        self.assertTrue(0.0 <= score <= 100.0)


class IndicatorVoteGateTests(unittest.TestCase):
    def test_weak_sample_style_indicator_votes_are_rejected(self):
        import config
        votes = {name: "NEUTRAL" for name in config.VOTE_WEIGHTS}
        for name in ("rsi", "ema", "market_structure", "multi_timeframe", "candlestick", "open_interest"):
            votes[name] = LONG
        votes["vwap"] = SHORT
        votes["momentum"] = SHORT
        ok, reasons, details = indicator_vote_gate(LONG, votes)
        self.assertFalse(ok)
        self.assertIn("indicator_directional_weight_too_low", reasons)
        self.assertLess(details["indicator_support_pct"], config.MIN_DIRECTIONAL_VOTE_WEIGHT_PCT)

    def test_strong_weighted_indicator_agreement_passes(self):
        import config
        votes = {name: None for name in config.VOTE_WEIGHTS}
        for name in ("swing_levels", "support_resistance", "rsi", "macd", "ema", "market_structure", "multi_timeframe", "candlestick", "vwap"):
            votes[name] = LONG
        votes["momentum"] = SHORT
        votes["funding"] = "NEUTRAL"
        votes["volume"] = "NEUTRAL"
        ok, reasons, details = indicator_vote_gate(LONG, votes)
        self.assertTrue(ok, reasons)
        self.assertGreaterEqual(details["indicator_support_pct"], config.MIN_DIRECTIONAL_VOTE_WEIGHT_PCT)
        self.assertGreaterEqual(details["indicator_agreement_pct"], config.MIN_INDICATOR_AGREEMENT_PCT)

    def test_professional_gate_requires_real_aligned_groups_and_coverage(self):
        pro = {
            "coverage_pct": 70.0,
            "groups": {
                "structure": {"available": True, "confidence": 0.8, "bias": 0.7},
                "smc": {"available": True, "confidence": 0.8, "bias": 0.6},
                "flow": {"available": True, "confidence": 0.8, "bias": 0.5},
                "quant": {"available": True, "confidence": 0.8, "bias": -0.5},
            },
        }
        ok, reasons, details = professional_confluence_gate(LONG, pro)
        self.assertTrue(ok, reasons)
        self.assertGreaterEqual(details["professional_group_alignment_pct"], 65.0)
        pro["coverage_pct"] = 40.0
        ok, reasons, _ = professional_confluence_gate(LONG, pro)
        self.assertFalse(ok)
        self.assertIn("professional_coverage_too_low", reasons)


class MasterWeightedVoteTests(unittest.TestCase):
    def make_votes(self):
        return {name: LONG for name in __import__("config").VOTE_WEIGHTS}

    def make_professional(self, flow_bias=0.5):
        groups = {
            "smc": {"available": True, "confidence": 1.0, "bias": 1.0},
            "flow": {"available": True, "confidence": 1.0, "bias": flow_bias},
            "derivatives": {"available": True, "confidence": 1.0, "bias": 0.0},
            "quant": {"available": True, "confidence": 1.0, "bias": 0.0},
            "momentum": {"available": True, "confidence": 1.0, "bias": 0.0},
            "regime": {"available": True, "confidence": 1.0, "bias": 0.0},
        }
        return {
            "coverage_pct": 100.0,
            "groups": groups,
            "features": {
                "structure_15m": {"bias": 1.0, "bos": "BOS_LONG"},
                "structure_1h": {"bias": 1.0},
                "structure_4h": {"bias": 1.0},
            },
        }

    def test_80_weighted_votes_pass(self):
        result = calculate_master_vote_consensus(self.make_votes(), self.make_professional(0.5))
        self.assertTrue(result["passed"])
        self.assertEqual(result["direction"], LONG)
        self.assertAlmostEqual(result["long_pct"], 80.0, places=6)
        self.assertAlmostEqual(result["coverage_pct"], 100.0, places=6)

    def test_79_9_weighted_votes_pass_70_percent_threshold(self):
        result = calculate_master_vote_consensus(self.make_votes(), self.make_professional(0.49))
        self.assertTrue(result["passed"])
        self.assertEqual(result["direction"], LONG)
        self.assertAlmostEqual(result["long_pct"], 79.9, places=6)

    def test_neutral_sections_count_against_support_but_75_still_passes(self):
        result = calculate_master_vote_consensus(self.make_votes(), self.make_professional(0.0))
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["long_pct"], 75.0, places=6)
        self.assertAlmostEqual(result["neutral_pct"], 25.0, places=6)

    def test_conflicting_weighted_votes_below_threshold_are_rejected(self):
        import config
        from unittest.mock import patch
        votes = {name: SHORT for name in config.VOTE_WEIGHTS}
        with patch.object(config, "MIN_CONSENSUS_PCT", 70.0):
            result = calculate_master_vote_consensus(votes, self.make_professional(0.5))
        self.assertFalse(result["passed"])
        self.assertEqual(result["direction"], "NEUTRAL")

    def test_winning_side_must_lead_by_required_margin(self):
        import config
        from unittest.mock import patch
        votes = {name: SHORT for name in config.VOTE_WEIGHTS}
        with patch.object(config, "MIN_VOTE_MARGIN_PCT", 60.0):
            result = calculate_master_vote_consensus(votes, self.make_professional(0.5))
        self.assertFalse(result["passed"])

    def test_missing_feeds_reduce_coverage_without_fake_votes(self):
        professional = self.make_professional(1.0)
        professional["groups"].pop("derivatives")
        professional["groups"].pop("quant")
        professional["groups"].pop("momentum")
        professional["groups"].pop("regime")
        result = calculate_master_vote_consensus(self.make_votes(), professional)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["coverage_pct"], 85.0, places=6)
        self.assertEqual(result["sections"]["derivatives"]["vote"], "UNAVAILABLE")

    def test_all_seven_analysis_sections_are_in_the_final_ballot(self):
        result = calculate_master_vote_consensus(self.make_votes(), self.make_professional(0.5))
        expected = {
            "indicators", "market_structure", "multi_timeframe",
            "smc", "flow", "derivatives", "quant_momentum",
        }
        self.assertEqual(set(result["sections"]), expected)
        self.assertAlmostEqual(sum(x["nominal_weight"] for x in result["sections"].values()), 100.0)


class StructuralStopBoundaryTests(unittest.TestCase):
    def test_stop_is_not_tighter_than_minimum_atr_buffer(self):
        risk = make_risk_levels(LONG, 100.0, 2.0, 99.9, 110.0)
        self.assertIsNotNone(risk)
        self.assertGreaterEqual(risk["stop_atr"], __import__("config").MIN_STOP_ATR_MULT - 1e-9)

    def test_short_stop_distance_is_capped_by_atr(self):
        risk = make_risk_levels(SHORT, 100.0, 2.0, 90.0, 100.1)
        self.assertIsNotNone(risk)
        self.assertLessEqual(risk["stop_atr"], __import__("config").MAX_STOP_ATR_MULT)


if __name__ == "__main__":
    unittest.main()


class StructuralDirectionGateTests(unittest.TestCase):
    def make_professional(self, highs, lows, bias):
        return {"features": {"structure_15m": {
            "pivot_highs": highs, "pivot_lows": lows, "bias": bias,
        }}}

    def test_long_requires_higher_highs_higher_lows_and_support_vote(self):
        professional = self.make_professional([(1, 105.0), (2, 110.0)], [(1, 95.0), (2, 98.0)], 1)
        ok, reasons, details = structural_direction_gate(
            LONG, professional, {"support_resistance": LONG},
            {"entry_reference": 100.0, "recent_support": 98.0, "recent_resistance": 110.0},
        )
        self.assertTrue(ok, reasons)
        self.assertEqual(details["swing_sequence_aligned"], 1.0)
        self.assertEqual(details["support_resistance_aligned"], 1.0)

    def test_short_requires_lower_highs_lower_lows_and_resistance_vote(self):
        professional = self.make_professional([(1, 110.0), (2, 105.0)], [(1, 100.0), (2, 96.0)], -1)
        ok, reasons, _ = structural_direction_gate(
            SHORT, professional, {"support_resistance": SHORT},
            {"entry_reference": 100.0, "recent_support": 96.0, "recent_resistance": 105.0},
        )
        self.assertTrue(ok, reasons)

    def test_bullish_liquidity_sweep_allows_early_long_reversal(self):
        professional = self.make_professional([(1, 110.0), (2, 105.0)], [(1, 100.0), (2, 96.0)], -0.5)
        professional["features"]["structure_15m"]["sweep"] = "BULLISH_SWEEP"
        ok, reasons, details = structural_direction_gate(
            LONG, professional, {"support_resistance": LONG},
            {"entry_reference": 98.0, "recent_support": 96.0, "recent_resistance": 105.0},
        )
        self.assertTrue(ok, reasons)
        self.assertEqual(details["liquidity_sweep_reversal"], 1.0)

    def test_bearish_liquidity_sweep_allows_early_short_reversal(self):
        professional = self.make_professional([(1, 100.0), (2, 106.0)], [(1, 90.0), (2, 95.0)], 0.5)
        professional["features"]["structure_15m"]["sweep"] = "BEARISH_SWEEP"
        ok, reasons, details = structural_direction_gate(
            SHORT, professional, {"support_resistance": SHORT},
            {"entry_reference": 104.0, "recent_support": 95.0, "recent_resistance": 106.0},
        )
        self.assertTrue(ok, reasons)
        self.assertEqual(details["liquidity_sweep_reversal"], 1.0)

    def test_missing_pivots_or_misaligned_support_resistance_reject(self):
        professional = self.make_professional([(1, 105.0)], [(1, 95.0)], 1)
        ok, reasons, _ = structural_direction_gate(
            LONG, professional, {"support_resistance": SHORT},
            {"entry_reference": 100.0, "recent_support": 98.0, "recent_resistance": 105.0},
        )
        self.assertFalse(ok)
        self.assertIn("insufficient_confirmed_swing_pivots", reasons)
        # Relaxed mode: a nearby opposing S/R level is judged by the TP1-room check instead.
        self.assertNotIn("support_resistance_not_aligned", reasons)
        import config
        from unittest.mock import patch
        with patch.object(config, "STRUCTURE_GATE_RELAXED", False):
            _, strict_reasons, _ = structural_direction_gate(
                LONG, professional, {"support_resistance": SHORT},
                {"entry_reference": 100.0, "recent_support": 98.0, "recent_resistance": 105.0},
            )
        self.assertIn("support_resistance_not_aligned", strict_reasons)
