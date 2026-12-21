import unittest
import numpy as np
import pandas as pd

import market_edge_discovery as ed


class SymbolAndApiTests(unittest.TestCase):
    def test_symbol_formats_normalize_consistently(self):
        self.assertEqual(ed.canonical_symbol("BTC_USDT"), "BTCUSDT")
        self.assertEqual(ed.canonical_symbol("BTC/USDT"), "BTCUSDT")
        self.assertEqual(ed.mexc_contract_symbol("BTCUSDT"), "BTC_USDT")

    def test_columnar_mexc_kline_seconds_become_milliseconds(self):
        base = 1_700_000_000
        payload = {"success": True, "code": 0, "data": {
            "time": [base, base + 14_400], "open": [10, 11], "high": [12, 12],
            "low": [9, 10], "close": [11, 11.5], "vol": [100, 120],
            "amount": [1000, 1300],
        }}
        frame = ed.parse_futures_kline(payload, "BTCUSDT")
        self.assertEqual(frame.time.iloc[0], base * 1000)
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.turnover.iloc[1], 1300)



    def test_quality_detects_missing_first_or_last_candle(self):
        start = 1_700_000_000_000 // ed.BAR_MS * ed.BAR_MS
        end = start + 5 * ed.BAR_MS
        full = pd.DataFrame({"time": start + np.arange(5) * ed.BAR_MS})
        partial = full.iloc[1:].copy()
        full_q = ed.build_quality({"BTCUSDT": full}, start, end)
        partial_q = ed.build_quality({"BTCUSDT": partial}, start, end)
        self.assertEqual(full_q.status.iloc[0], "FULL_WINDOW")
        self.assertEqual(partial_q.status.iloc[0], "PARTIAL_OR_GAPS")

    def test_test_window_requires_minimum_absolute_and_percentage_coverage(self):
        coverage = ed.check_test_coverage(2000, 2190, 540, 90.0)
        self.assertAlmostEqual(coverage, 2000 / 2190 * 100)
        with self.assertRaisesRegex(ed.DiscoveryError, "insufficient_coverage"):
            ed.check_test_coverage(1900, 2190, 540, 90.0)
        with self.assertRaisesRegex(ed.DiscoveryError, "insufficient_history"):
            ed.check_test_coverage(500, 2190, 540, 90.0)

    def test_bad_ohlc_rows_are_removed(self):
        frame = pd.DataFrame({
            "time": [1, 2], "open": [10, 10], "high": [11, 9], "low": [9, 10],
            "close": [10, 10], "volume": [1, 1],
        })
        out = ed.validate_ohlcv(frame, "TEST")
        self.assertEqual(len(out), 1)


class FeatureAndLabelTests(unittest.TestCase):
    def make_market(self, n=500, seed=5, drift=0.0001):
        rng = np.random.default_rng(seed)
        t0 = 1_700_000_000_000 // ed.BAR_MS * ed.BAR_MS
        r = rng.normal(drift, 0.006, n)
        close = 100 * np.exp(np.cumsum(r))
        open_ = np.r_[close[0], close[:-1]]
        high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.005, n))
        low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.005, n))
        return pd.DataFrame({
            "time": t0 + np.arange(n) * ed.BAR_MS,
            "open": open_, "high": high, "low": low, "close": close,
            "volume": rng.uniform(100, 500, n), "turnover": rng.uniform(10000, 50000, n),
        })

    def test_features_use_only_current_and_past_candles(self):
        raw = self.make_market()
        base = ed.build_symbol_features(raw, "BTCUSDT")
        changed = raw.copy()
        changed.loc[450:, ["open", "high", "low", "close", "volume"]] *= 1.7
        altered = ed.build_symbol_features(changed, "BTCUSDT")
        cols = ["ret_6_pct", "atr_pct_14", "rsi_14", "ema50_dist_pct", "bb_z20"]
        for col in cols:
            np.testing.assert_allclose(base.loc[:449, col], altered.loc[:449, col], equal_nan=True)

    def test_gap_resets_rolling_feature_history(self):
        raw = self.make_market(500)
        raw = raw.drop(index=250).reset_index(drop=True)
        feature = ed.build_symbol_features(raw, "BTCUSDT")
        # After a gap, 24-bar return is unavailable until 24 contiguous bars form.
        post_gap = feature[feature.time > raw.time.iloc[249] + ed.BAR_MS].reset_index(drop=True)
        self.assertTrue(post_gap.ret_24_pct.iloc[0:23].isna().all())

    def test_forward_label_enters_next_open_and_exits_next_close_for_h1(self):
        t0 = 1_700_000_000_000 // ed.BAR_MS * ed.BAR_MS
        raw = pd.DataFrame({
            "time": [t0, t0 + ed.BAR_MS, t0 + 2 * ed.BAR_MS],
            "open": [100.0, 101.0, 102.0], "high": [101, 103, 103],
            "low": [99, 100, 101], "close": [100.0, 102.0, 102.5],
            "volume": [1, 1, 1], "turnover": [1, 1, 1],
        })
        f = ed.build_symbol_features(raw, "BTCUSDT")
        panel = ed.add_forward_outcomes(f, fee=0.0, slip=0.0)
        self.assertAlmostEqual(panel.loc[0, "long_1_bps"], (102.0 / 101.0 - 1) * 10000)
        self.assertAlmostEqual(panel.loc[0, "short_1_bps"], (101.0 - 102.0) / 101.0 * 10000)

    def test_forward_label_is_invalid_across_gap(self):
        t0 = 1_700_000_000_000 // ed.BAR_MS * ed.BAR_MS
        raw = self.make_market(50)
        raw.loc[1:, "time"] += ed.BAR_MS  # create a gap between row 0 and row 1
        f = ed.build_symbol_features(raw, "BTCUSDT")
        panel = ed.add_forward_outcomes(f, 0.0, 0.0)
        self.assertTrue(np.isnan(panel.loc[0, "long_1_bps"]))

    def test_costs_reduce_long_and_short_results(self):
        entry = np.array([100.0])
        exit_ = np.array([101.0])
        free = ed._net_forward_returns(entry, exit_, 0.0, 0.0)
        costly = ed._net_forward_returns(entry, exit_, 0.00055, 0.00020)
        self.assertGreater(free[0][0], costly[0][0])
        self.assertGreater(free[1][0], costly[1][0])


class RuleAndStatisticsTests(unittest.TestCase):
    def test_rule_pairs_never_repeat_same_feature(self):
        atoms = [
            {"feature": "a", "op": "<=", "threshold": 1, "label": "a low"},
            {"feature": "a", "op": ">=", "threshold": 2, "label": "a high"},
            {"feature": "b", "op": "<=", "threshold": 3, "label": "b low"},
            {"feature": "b", "op": ">=", "threshold": 4, "label": "b high"},
        ]
        specs = ed.build_pattern_specs(atoms)
        self.assertIn((0, 2), specs)
        self.assertNotIn((0, 1), specs)
        self.assertNotIn((2, 3), specs)

    def test_rule_thresholds_are_quantiles_from_training_input_only(self):
        df = pd.DataFrame({"ret_3_pct": np.arange(1000, dtype=float)})
        atoms, thresholds = ed.make_rule_atoms(df)
        self.assertEqual(len(atoms), 2)
        self.assertAlmostEqual(atoms[0]["threshold"], 199.8)
        self.assertAlmostEqual(atoms[1]["threshold"], 799.2)

    def test_bh_q_values_are_monotonic_in_p_value_order(self):
        p = np.array([0.04, 0.001, 0.02, np.nan])
        q = ed.benjamini_hochberg(p)
        finite = np.argsort(p[np.isfinite(p)])
        pv = p[np.isfinite(p)][finite]
        qv = q[np.isfinite(q)][finite]
        self.assertTrue(np.all(np.diff(qv) >= -1e-12))
        self.assertTrue(np.isnan(q[-1]))

    def test_bootstrap_is_reproducible_and_returns_interval(self):
        times = np.repeat(np.arange(12) * ed.WEEK_MS + ed.WEEK_MS // 3, 10)
        r = np.linspace(-1, 2, len(times))
        a = ed.weekly_block_bootstrap(r, times, 0, 12 * ed.WEEK_MS, 200, 2, 101)
        b = ed.weekly_block_bootstrap(r, times, 0, 12 * ed.WEEK_MS, 200, 2, 101)
        self.assertEqual(a, b)
        self.assertTrue(np.isfinite(a["ci_low_bps"]))


    def test_cross_section_features_require_eight_symbols(self):
        n = 80
        start = 1_700_000_000_000 // ed.BAR_MS * ed.BAR_MS
        frames = {}
        for i in range(7):
            close = np.linspace(100 + i, 130 + i, n)
            opens = np.r_[close[0], close[:-1]]
            raw = pd.DataFrame({
                "time": start + np.arange(n) * ed.BAR_MS,
                "open": opens, "high": np.maximum(opens, close) * 1.01,
                "low": np.minimum(opens, close) * 0.99, "close": close,
                "volume": np.ones(n) * (100 + i), "turnover": np.ones(n) * (10000 + i),
            })
            symbol = "BTCUSDT" if i == 0 else f"COIN{i}USDT"
            frames[symbol] = ed.build_symbol_features(raw, symbol)
        panel7 = ed.add_cross_section_features(frames, min_cross_section=8)
        self.assertTrue(panel7.rs_rank_24.isna().all())
        raw = frames["COIN6USDT"].drop(columns=["symbol", "close_time", "signal_time", "_segment"], errors="ignore")
        frames["COIN7USDT"] = ed.build_symbol_features(raw, "COIN7USDT")
        panel8 = ed.add_cross_section_features(frames, min_cross_section=8)
        self.assertTrue(panel8.rs_rank_24.notna().any())


    def test_full_rule_search_does_not_open_test_for_nonfinalists(self):
        rows = []
        for si in range(6):
            for i in range(120):
                signal_time = i * ed.DAY_MS
                row = {
                    "symbol": f"S{si}USDT", "signal_time": signal_time,
                    "feature_a": float((i + si) % 20), "feature_b": float((i * 3 + si) % 17),
                }
                for h in ed.HORIZONS:
                    row[f"exit_time_{h}"] = signal_time + h * ed.BAR_MS
                    row[f"long_{h}_bps"] = float(((i + si + h) % 11) - 5)
                    row[f"short_{h}_bps"] = -row[f"long_{h}_bps"]
                rows.append(row)
        panel = pd.DataFrame(rows)
        atoms = [
            {"feature": "feature_a", "op": "<=", "threshold": 4.0, "label": "a low"},
            {"feature": "feature_b", "op": ">=", "threshold": 12.0, "label": "b high"},
        ]
        specs = ed.build_pattern_specs(atoms)
        start = 0
        train_end = 60 * ed.DAY_MS
        val_end = 90 * ed.DAY_MS
        end = 120 * ed.DAY_MS
        cfg = ed.Config(min_train_samples=10, min_train_symbols=4, min_train_weeks=4,
                        finalists_per_side_horizon=1)
        result, selected = ed.evaluate_all_patterns(panel, atoms, specs, start, train_end, val_end, end, cfg)
        self.assertNotIn("test_n", result.columns)
        self.assertTrue(any(selected.values()))


    def test_candidate_status_requires_positive_validation_and_test(self):
        cfg = ed.Config(min_test_samples=60, min_test_symbols=4)
        metrics = {
            "validation_n": 100, "validation_symbols": 8,
            "validation_mean_bps": 2.0, "validation_profit_factor": 1.2,
            "test_n": 120, "test_symbols": 8, "bootstrap_reps": 2000,
            "test_mean_bps": 3.0, "test_profit_factor": 1.3,
            "test_ci_low_bps": 0.5, "test_q_value": 0.01,
            "test_positive_symbol_pct": 62.5, "test_top5_positive_share_pct": 40.0,
        }
        self.assertEqual(ed.classify_evidence(metrics, cfg), "REPLICATED_CANDIDATE_NOT_A_STRATEGY")
        metrics["validation_mean_bps"] = -0.5
        self.assertEqual(ed.classify_evidence(metrics, cfg), "POSITIVE_BUT_NOT_CONFIRMED")
        metrics["validation_n"] = 20
        self.assertEqual(ed.classify_evidence(metrics, cfg), "INSUFFICIENT_VALIDATION_OR_TEST_SAMPLE")

    def test_metric_pack_counts_symbols_and_weeks(self):
        r = np.array([1.0, -1.0, 2.0, -2.0, 1.5, 0.5, -0.5, 0.2, 1.0, -0.2])
        symbols = np.array(["A"] * 5 + ["B"] * 5)
        times = np.array([1, 2, 3, 4, 5, ed.WEEK_MS + 1, ed.WEEK_MS + 2,
                          ed.WEEK_MS + 3, ed.WEEK_MS + 4, ed.WEEK_MS + 5])
        m = ed.metric_pack(r, symbols, times)
        self.assertEqual(m["n"], 10)
        self.assertEqual(m["symbols"], 2)
        self.assertEqual(m["weeks"], 2)

    def test_split_masks_purge_events_that_exit_after_segment_boundary(self):
        p = pd.DataFrame({
            "signal_time": np.array([0, 10, 20, 40], dtype="int64"),
            "exit_time_2": np.array([20, 30, 40, 60], dtype="int64"),
        })
        masks = ed._split_masks(p, 2, 0, 20, 40, 60)
        self.assertEqual(np.where(masks["TRAIN"])[0].tolist(), [0])
        self.assertEqual(np.where(masks["VALIDATION"])[0].tolist(), [2])
        self.assertEqual(np.where(masks["TEST"])[0].tolist(), [3])


if __name__ == "__main__":
    unittest.main()
