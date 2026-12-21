import unittest
import numpy as np
import pandas as pd

import research_backtest_five as bt


def make_market(n=1600, start=1_700_000_000_000, seed=7, drift=0.00015):
    rng = np.random.default_rng(seed)
    start = (start // bt.BAR_MS) * bt.BAR_MS
    returns = rng.normal(drift, 0.008, n)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.006, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.006, n))
    return pd.DataFrame({
        "time": start + np.arange(n) * bt.BAR_MS,
        "open": open_, "high": high, "low": low, "close": close,
        "volume": rng.uniform(500, 3000, n), "turnover": rng.uniform(1e5, 1e6, n),
    })


class ValidationTests(unittest.TestCase):
    def test_validate_ohlcv_sorts_deduplicates_and_rejects_bad_rows(self):
        df = pd.DataFrame({
            "time": [2, 1, 1, 3], "open": [10, 10, 10, -1],
            "high": [11, 11, 11, 12], "low": [9, 9, 9, 0],
            "close": [10, 10, 10, 10], "volume": [1, 1, 1, 1],
        })
        out = bt.validate_ohlcv(df, "T", "linear")
        self.assertEqual(out["time"].tolist(), [1, 2])

    def test_validate_oi_and_funding_are_sorted_and_unique(self):
        oi = bt.validate_oi(pd.DataFrame({"timestamp": [2, 1, 1], "open_interest": [12, 10, 10]}), "T")
        fund = bt.validate_funding(pd.DataFrame({"timestamp": [2, 1, 1], "funding_rate": [0.2, 0.1, 0.1]}), "T")
        self.assertEqual(oi.timestamp.tolist(), [1, 2])
        self.assertEqual(fund.timestamp.tolist(), [1, 2])

    def test_no_future_oi_or_funding_join(self):
        p = make_market(40)
        oi = pd.DataFrame({
            "timestamp": [int(p.time.iloc[10])],
            "open_interest": [100.0],
        })
        funding = pd.DataFrame({
            "timestamp": [int(p.time.iloc[10] + bt.BAR_MS)],
            "funding_rate": [0.001],
        })
        out = bt.build_features(p, oi, funding, None)
        # OI at candle start is not available until that candle closes.
        self.assertTrue(np.isnan(out.loc[9, "open_interest_oi"]))
        self.assertEqual(out.loc[10, "open_interest_oi"], 100.0)
        # Funding event only becomes visible at/after its settlement timestamp.
        self.assertTrue(np.isnan(out.loc[9, "funding_rate_fund"]))
        self.assertEqual(out.loc[10, "funding_rate_fund"], 0.001)

    def test_daily_ema200_needs_200_completed_daily_closes(self):
        short = make_market(6 * 150)
        ema = bt.build_daily_ema200(short)
        self.assertTrue(ema.isna().all())
        long = make_market(6 * 230)
        ema2 = bt.build_daily_ema200(long)
        self.assertTrue(np.isfinite(ema2.iloc[-1]))

    def test_donchian_levels_exclude_current_bar(self):
        p = make_market(60)
        f = bt.build_features(p, None, None, None)
        i = 35
        expected_high = p.high.iloc[i-20:i].max()
        expected_low = p.low.iloc[i-20:i].min()
        self.assertAlmostEqual(f.loc[i, "donchian20_high"], expected_high)
        self.assertAlmostEqual(f.loc[i, "donchian20_low"], expected_low)


class ExecutionTests(unittest.TestCase):
    def make_frame(self, highs, lows, opens=None, closes=None, times=None):
        n = len(highs)
        t0 = 1_700_000_000_000 // bt.BAR_MS * bt.BAR_MS
        if times is None:
            times = t0 + np.arange(n) * bt.BAR_MS
        if opens is None:
            opens = [100.0] * n
        if closes is None:
            closes = [100.0] * n
        return pd.DataFrame({
            "time": times, "close_time": np.asarray(times) + bt.BAR_MS,
            "open": opens, "high": highs, "low": lows, "close": closes,
            "volume": [1000.0] * n, "atr14": [2.0] * n,
            "donchian10_low": [90.0] * n, "donchian10_high": [110.0] * n,
        })

    def signal(self, strategy, direction="LONG", stop=98.0, target=102.0, max_hold=10):
        return {
            "symbol": "TESTUSDT", "strategy": strategy, "direction": direction,
            "signal_i": 0, "entry_i": 1, "signal_time": "2023-11-14T20:00:00+00:00",
            "entry_time": "2023-11-15T00:00:00+00:00", "signal_close": 100.0,
            "stop_price": stop, "target_price": target, "reason": "unit test", "max_hold": max_hold,
        }

    def test_stop_wins_if_stop_and_target_both_hit_on_entry_bar(self):
        frame = self.make_frame([101, 103, 101], [99, 97, 99])
        result = bt.simulate_directional("TESTUSDT", frame, [self.signal(bt.STRATEGIES[1])], bt.Config(request_delay=0))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["exit_reason"], "STOP_ENTRY_BAR")
        self.assertLess(result[0]["r_multiple"], 0)

    def test_target_is_recorded_when_only_target_is_hit(self):
        frame = self.make_frame([101, 103, 103], [99, 99, 99])
        result = bt.simulate_directional("TESTUSDT", frame, [self.signal(bt.STRATEGIES[1])], bt.Config(request_delay=0))
        self.assertEqual(result[0]["exit_reason"], "TARGET_ENTRY_BAR")
        self.assertGreater(result[0]["net_return_pct"], 0)

    def test_gap_flattens_open_trade_at_next_observed_open(self):
        t0 = 1_700_000_000_000 // bt.BAR_MS * bt.BAR_MS
        times = [t0, t0 + bt.BAR_MS, t0 + 3 * bt.BAR_MS, t0 + 4 * bt.BAR_MS]
        frame = self.make_frame([101, 101, 82, 102], [99, 99, 78, 99], opens=[100, 100, 80, 91], times=times)
        # A distant stop is not hit before the missing interval; the first observed
        # open after the gap must flatten the position instead of assuming no move.
        sig = self.signal(bt.STRATEGIES[0], stop=85.0, target=None, max_hold=20)
        result = bt.simulate_directional("TESTUSDT", frame, [sig], bt.Config(request_delay=0))
        self.assertEqual(result[0]["exit_reason"], "DATA_GAP_FLATTENED")

    def test_short_stop_and_target_direction_are_mirrored(self):
        frame = self.make_frame([101, 103, 103], [99, 97, 99])
        sig = self.signal(bt.STRATEGIES[1], direction="SHORT", stop=102.0, target=98.0)
        result = bt.simulate_directional("TESTUSDT", frame, [sig], bt.Config(request_delay=0))
        self.assertEqual(result[0]["exit_reason"], "STOP_ENTRY_BAR")

    def test_cost_accounting_does_not_double_count_slippage(self):
        frame = self.make_frame([101, 103, 103], [99, 99, 99])
        cfg = bt.Config(fee_rate=0.00055, slippage=0.00020, request_delay=0)
        result = bt.simulate_directional("TESTUSDT", frame, [self.signal(bt.STRATEGIES[1])], cfg)
        trade = result[0]
        self.assertAlmostEqual(trade["cost_pct"], trade["slippage_cost_pct"] + trade["fee_cost_pct"], places=9)
        self.assertAlmostEqual(trade["fee_cost_pct"], 0.11, places=9)
        self.assertGreater(trade["slippage_cost_pct"], 0)
        self.assertLess(trade["cost_pct"], 0.19)  # previous bug charged 2x slippage plus fill slippage

    def test_signal_is_not_carried_across_a_gap_to_next_open(self):
        t0 = 1_700_000_000_000 // bt.BAR_MS * bt.BAR_MS
        times = [t0, t0 + 2 * bt.BAR_MS, t0 + 3 * bt.BAR_MS]
        frame = self.make_frame([101, 103, 103], [99, 99, 99], times=times)
        sig = self.signal(bt.STRATEGIES[1], stop=98.0, target=102.0)
        result = bt.simulate_directional("TESTUSDT", frame, [sig], bt.Config(request_delay=0))
        self.assertEqual(result, [])

    def test_close_condition_exits_at_next_open_not_same_close(self):
        frame = self.make_frame(
            [101, 101, 101, 91], [99, 99, 88, 85],
            opens=[100, 100, 100, 87], closes=[100, 100, 89, 88])
        sig = self.signal(bt.STRATEGIES[3], stop=82.0, target=None, max_hold=20)
        rank_map = {int(frame.close_time.iloc[2]): 0.50}
        result = bt.simulate_directional("TESTUSDT", frame, [sig], bt.Config(request_delay=0), rank_map)
        self.assertEqual(result[0]["exit_reason"], "RANK_EXIT_NEXT_OPEN")
        self.assertAlmostEqual(result[0]["exit_price_raw"], 87.0)
        self.assertEqual(result[0]["exit_time"], pd.Timestamp(int(frame.time.iloc[3]), unit="ms", tz="UTC").isoformat())


class StrategyTests(unittest.TestCase):
    def test_squeeze_requires_oi_funding_and_sweep_confirmation(self):
        p = make_market(300)
        f = bt.build_features(p, None, None, None)
        start = int(f.close_time.iloc[-10]); end = int(f.close_time.iloc[-1])
        # Without OI/funding the squeeze engine must not hallucinate trades.
        self.assertEqual(bt.squeeze_signals("TESTUSDT", f, start, end), [])

    def test_rsi_flat_market_is_neutral_not_100(self):
        values = pd.Series([100.0] * 40)
        result = bt.rsi_wilder(values, 14)
        self.assertEqual(float(result.iloc[-1]), 50.0)

    def test_relative_strength_uses_btc_only_as_benchmark(self):
        btc = make_market(240, seed=3)
        eth = make_market(240, seed=4, drift=0.0004)
        btcf = bt.build_features(btc, None, None, None)
        ethf = bt.build_features(eth, None, None, None)
        ranks = bt._relative_strength_ranks({"BTCUSDT": btcf, "ETHUSDT": ethf})
        self.assertEqual(list(ranks.columns), ["ETHUSDT"])
        self.assertEqual(bt.build_rank_map({"BTCUSDT": btcf, "ETHUSDT": ethf}, "BTCUSDT"), {})

    def test_cash_carry_includes_first_funding_settlement_after_entry(self):
        n = 55
        t0 = (1_700_000_000_000 // (8 * 60 * 60 * 1000)) * (8 * 60 * 60 * 1000)
        times = t0 + np.arange(n) * bt.BAR_MS
        frame = pd.DataFrame({
            "time": times, "close_time": times + bt.BAR_MS,
            "open": np.full(n, 100.1), "high": np.full(n, 100.3),
            "low": np.full(n, 99.9), "close": np.full(n, 100.1),
            "volume": np.full(n, 1000.0), "spot_open_tmp": np.full(n, 100.0),
            "spot_close_tmp": np.full(n, 100.0), "spot_age_hours": np.zeros(n),
            "basis_pct": np.full(n, 0.1), "basis_worst_pct": np.full(n, 0.1),
        })
        fund_times = np.arange(t0 - 20 * bt.BAR_MS, t0 + 80 * bt.BAR_MS, 2 * bt.BAR_MS)
        funding = pd.DataFrame({"timestamp": fund_times, "funding_rate": np.full(len(fund_times), 0.0003)})
        cfg = bt.Config(fee_rate=0.00055, slippage=0.00020, request_delay=0)
        # Distinguish the next-open exit fill from the previous candle close.
        frame.loc[43, "spot_open_tmp"] = 99.0
        frame.loc[43, "open"] = 102.0
        trades = bt.simulate_carry("TESTUSDT", frame, funding, cfg)
        self.assertTrue(trades)
        trade = trades[0]
        self.assertGreater(trade["funding_sum_pct_per_leg"], 0)
        self.assertGreater(trade["bars_held"], 1)
        self.assertEqual(trade["exit_reason"], "MAX_HOLD_7D_NEXT_OPEN")
        self.assertAlmostEqual(trade["exit_price_raw"], 102.0)
        self.assertEqual(trade["exit_time"], pd.Timestamp(int(times[43]), unit="ms", tz="UTC").isoformat())
        self.assertAlmostEqual(trade["cost_pct"], trade["slippage_cost_pct"] + trade["fee_cost_pct"], places=8)
        self.assertAlmostEqual(trade["fee_cost_pct"], 0.11, places=8)

    def test_funding_cashflow_prefers_completed_mark_price(self):
        ev = pd.DataFrame({"timestamp": [int(bt.BAR_MS * 10)], "funding_rate": [0.01]})
        close_times = np.array([int(bt.BAR_MS * 10)], dtype="int64")
        traded_closes = np.array([100.0])
        mark_times = np.array([int(bt.BAR_MS * 10)], dtype="int64")
        mark_closes = np.array([110.0])
        value = bt._funding_cashflow_sum(ev, close_times, traded_closes, 100.0, mark_times, mark_closes)
        self.assertAlmostEqual(value, 0.011, places=10)

    def test_metrics_dont_call_carry_r_ci_when_r_is_missing(self):
        trades = pd.DataFrame([{
            "strategy": bt.STRATEGIES[2], "symbol": "BTCUSDT", "exit_time": "2026-01-02T00:00:00+00:00",
            "entry_time": "2026-01-01T00:00:00+00:00", "net_return_pct": 0.2,
            "r_multiple": np.nan, "bars_held": 6, "cost_pct": 0.15, "exit_reason": "MAX_HOLD_7D",
        }])
        m = bt.strategy_metrics(trades, bt.STRATEGIES[2])
        self.assertTrue(np.isnan(m["ci95_avg_r_low"]))
        self.assertEqual(m["trades"], 1)

    def test_open_at_end_marks_are_not_counted_as_closed_trades(self):
        trades = pd.DataFrame([
            {"strategy": bt.STRATEGIES[0], "symbol": "A", "exit_time": "2026-01-02T00:00:00+00:00",
             "entry_time": "2026-01-01T00:00:00+00:00", "net_return_pct": 1.0, "r_multiple": 0.5,
             "bars_held": 6, "cost_pct": 0.15, "exit_reason": "TARGET"},
            {"strategy": bt.STRATEGIES[0], "symbol": "B", "exit_time": "2026-01-03T00:00:00+00:00",
             "entry_time": "2026-01-02T00:00:00+00:00", "net_return_pct": -2.0, "r_multiple": -0.5,
             "bars_held": 6, "cost_pct": 0.15, "exit_reason": "OPEN_AT_END"},
        ])
        m = bt.strategy_metrics(trades, bt.STRATEGIES[0])
        self.assertEqual(m["trades"], 1)
        self.assertEqual(m["open_at_end"], 1)
        self.assertEqual(m["win_rate_pct"], 100.0)

    def test_block_bootstrap_ci_requires_enough_observations(self):
        lo, hi = bt.block_bootstrap_ci(np.array([1.0, -1.0, 0.5]))
        self.assertTrue(np.isnan(lo) and np.isnan(hi))


class AdditionalAuditTests(unittest.TestCase):
    def test_daily_ema_ignores_incomplete_utc_daily_candle(self):
        price = make_market(6 * 230)
        # Remove one 4h candle from an otherwise complete daily block.
        broken_index = 6 * 220 + 2
        broken_day = int(price.time.iloc[broken_index] // bt.DAY_MS)
        price = price.drop(index=broken_index).reset_index(drop=True)
        ema = bt.build_daily_ema200(price)

        times = price.time.to_numpy(dtype="int64")
        daily_key = times // bt.DAY_MS
        complete = []
        for day in np.unique(daily_key):
            mask = daily_key == day
            day_times = times[mask]
            expected = int(day) * bt.DAY_MS + np.arange(6, dtype="int64") * bt.BAR_MS
            if len(day_times) == 6 and np.array_equal(np.sort(day_times), expected):
                idx = np.flatnonzero(mask)[np.argmax(day_times)]
                complete.append((int(day) * bt.DAY_MS + bt.DAY_MS, float(price.close.iloc[idx])))
        daily = pd.DataFrame(complete, columns=["available_at", "close"])
        expected_ema = daily.close.ewm(span=200, adjust=False, min_periods=200).mean().iloc[-1]
        self.assertTrue(np.isfinite(ema.iloc[-1]))
        self.assertAlmostEqual(float(ema.iloc[-1]), float(expected_ema), places=8)
        self.assertNotIn(broken_day * bt.DAY_MS + bt.DAY_MS, daily.available_at.tolist())

    def test_missing_optional_feeds_do_not_crash_coverage_or_become_eligible(self):
        price = make_market(6 * 230)
        test_start = int(price.time.iloc[6 * 220])
        test_end = int(price.time.iloc[-1] + bt.BAR_MS)
        cfg = bt.Config()
        row = bt.coverage_row("TESTUSDT", price, None, None, None, None, test_start, test_end, cfg)
        self.assertFalse(row["b_oi_eligible"])
        self.assertFalse(row["c_carry_eligible"])

    def test_spot_asof_join_reports_stale_bar_age(self):
        price = make_market(60)
        spot = price.drop(index=[30]).reset_index(drop=True)
        frame = bt.build_features(price, None, None, spot)
        self.assertAlmostEqual(float(frame.loc[29, "spot_age_hours"]), 0.0)
        self.assertAlmostEqual(float(frame.loc[30, "spot_age_hours"]), 4.0)

    def test_funding_uses_previous_completed_mark_not_future_mark(self):
        event = pd.DataFrame({"timestamp": [1500], "funding_rate": [0.01]})
        close_times = np.array([1000, 2000], dtype="int64")
        traded_closes = np.array([100.0, 100.0])
        mark_times = np.array([1000, 2000], dtype="int64")
        mark_closes = np.array([110.0, 120.0])
        value = bt._funding_cashflow_sum(event, close_times, traded_closes, 100.0, mark_times, mark_closes)
        self.assertAlmostEqual(value, 0.011, places=10)

    def test_carry_signals_are_restricted_to_test_window_and_timestamp_is_logged(self):
        n = 75
        t0 = (1_700_000_000_000 // bt.BAR_MS) * bt.BAR_MS
        times = t0 + np.arange(n) * bt.BAR_MS
        frame = pd.DataFrame({
            "time": times, "close_time": times + bt.BAR_MS,
            "open": np.full(n, 100.1), "high": np.full(n, 100.3),
            "low": np.full(n, 99.9), "close": np.full(n, 100.1),
            "volume": np.full(n, 1000.0), "spot_open_tmp": np.full(n, 100.0),
            "spot_close_tmp": np.full(n, 100.0), "spot_age_hours": np.zeros(n),
            "basis_pct": np.full(n, 0.1), "basis_worst_pct": np.full(n, 0.1),
        })
        fund_times = np.arange(t0 - 20 * bt.BAR_MS, t0 + 100 * bt.BAR_MS, 2 * bt.BAR_MS)
        funding = pd.DataFrame({"timestamp": fund_times, "funding_rate": np.full(len(fund_times), 0.0003)})
        start = int(times[40] + bt.BAR_MS)
        end = int(times[-2] + bt.BAR_MS)
        signal_log = []
        bt.simulate_carry("TESTUSDT", frame, funding, bt.Config(request_delay=0),
                          signal_log=signal_log, test_start=start, test_end=end)
        self.assertTrue(signal_log)
        for signal in signal_log:
            signal_ms = int(pd.Timestamp(signal["signal_time"]).timestamp() * 1000)
            self.assertGreaterEqual(signal_ms, start)
            self.assertLessEqual(signal_ms, end)
            self.assertIsNotNone(signal["entry_time"])

class PositionOverlapTests(unittest.TestCase):
    def test_signal_generated_while_directional_position_open_is_not_entered(self):
        helper = ExecutionTests()
        frame = helper.make_frame(
            [101, 101, 101, 101, 101, 101],
            [99, 99, 99, 97, 99, 99],
            opens=[100, 100, 100, 100, 100, 100],
        )
        first = helper.signal(bt.STRATEGIES[1], stop=98.0, target=None, max_hold=20)
        second = helper.signal(bt.STRATEGIES[1], stop=95.0, target=None, max_hold=20)
        second.update({"signal_i": 2, "entry_i": 3, "signal_time": "2023-11-16T04:00:00+00:00",
                       "entry_time": "2023-11-16T04:00:00+00:00"})
        trades = bt.simulate_directional("TESTUSDT", frame, [first, second], bt.Config(request_delay=0))
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["exit_reason"], "STOP")

    def test_carry_does_not_reenter_at_same_open_that_closes_previous_position(self):
        n = 120
        t0 = (1_700_000_000_000 // bt.BAR_MS) * bt.BAR_MS
        times = t0 + np.arange(n) * bt.BAR_MS
        frame = pd.DataFrame({
            "time": times, "close_time": times + bt.BAR_MS,
            "open": np.full(n, 100.1), "high": np.full(n, 100.3),
            "low": np.full(n, 99.9), "close": np.full(n, 100.1),
            "volume": np.full(n, 1000.0), "spot_open_tmp": np.full(n, 100.0),
            "spot_close_tmp": np.full(n, 100.0), "spot_age_hours": np.zeros(n),
            "basis_pct": np.full(n, 0.1), "basis_worst_pct": np.full(n, 0.1),
        })
        fund_times = np.arange(t0 - 20 * bt.BAR_MS, t0 + 150 * bt.BAR_MS, 2 * bt.BAR_MS)
        funding = pd.DataFrame({"timestamp": fund_times, "funding_rate": np.full(len(fund_times), 0.0003)})
        trades = bt.simulate_carry("TESTUSDT", frame, funding, bt.Config(request_delay=0))
        closed = [x for x in trades if not str(x["exit_reason"]).startswith("OPEN_AT_END")]
        entries = [pd.Timestamp(x["entry_time"]) for x in closed]
        exits = [pd.Timestamp(x["exit_time"]) for x in closed]
        self.assertGreaterEqual(len(closed), 2)
        for previous_exit, next_entry in zip(exits, entries[1:]):
            self.assertGreater(next_entry, previous_exit)

class PipelineSmokeTests(unittest.TestCase):
    def test_full_pipeline_writes_all_five_strategy_reports_with_mock_data(self):
        import contextlib
        import io
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT",
                   "BNBUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "AVAXUSDT"]

        class FakePublicClient:
            def __init__(self, _cfg):
                pass

            def _prices(self, symbol, start_ms, end_ms):
                n = int((end_ms - start_ms) // bt.BAR_MS)
                seed = sum(ord(c) for c in symbol)
                drift = 0.00010 + (seed % 7) * 0.000015
                return make_market(n=n, start=start_ms, seed=seed, drift=drift)

            def get_klines(self, category, symbol, start_ms, end_ms):
                return self._prices(symbol, start_ms, end_ms)

            def get_open_interest(self, symbol, start_ms, end_ms):
                raise bt.DataError("MEXC_HISTORICAL_OI_UNAVAILABLE: intentional smoke-test fixture")

            def get_funding(self, symbol, start_ms, end_ms):
                step = 2 * bt.BAR_MS
                times = np.arange(start_ms, end_ms, step, dtype="int64")
                return pd.DataFrame({"timestamp": times, "funding_rate": np.full(len(times), 0.0003)})

            def get_mark_klines(self, symbol, start_ms, end_ms):
                prices = self._prices(symbol, start_ms, end_ms)
                return prices[["time", "open", "high", "low", "close"]].copy()

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            args = bt.argparse.Namespace(
                days=30, warmup_days=220, fee_rate=0.00055, slippage=0.00020,
                min_coverage=0.98, min_oi_coverage=0.90, min_funding_events=50,
                min_cross_section=8, request_delay=0.0, retries=0, timeout=1,
                cache_dir=str(root / "cache"), out_dir=str(root / "results"),
                symbols=",".join(symbols), symbols_file="", max_symbols=0,
                portfolio_initial_equity=10_000.0, portfolio_risk_per_trade=0.005,
                portfolio_max_positions=4, portfolio_max_gross_exposure=1.0,
                portfolio_max_total_risk=0.02,
            )
            with patch.object(bt, "MexcPublicClient", FakePublicClient), contextlib.redirect_stdout(io.StringIO()):
                status = bt.run_research(args)
            self.assertEqual(status, 0)
            results = root / "results"
            summary = pd.read_csv(results / "strategy_summary.csv")
            self.assertEqual(summary.strategy.tolist(), bt.ALL_RESEARCH_STRATEGIES)
            b_row = summary[summary.strategy == "B_LIQUIDITY_SQUEEZE"].iloc[0]
            self.assertEqual(b_row.research_status, "NOT_TESTED_MISSING_HISTORICAL_OI")
            self.assertTrue(pd.isna(b_row.signals_generated))
            required = ["trades.csv", "signals.csv", "signal_summary.csv", "data_coverage.csv",
                        "strategy_summary.csv", "data_errors.csv", "cost_sensitivity.csv", "open_positions_at_end.csv",
                        "exit_reason_summary.csv", "monthly_summary.csv", "symbol_summary.csv",
                        "direction_summary.csv", "run_meta.json", "REPORT_FA.md",
                        "D_VALIDATION_REPORT_FA.md", "d_validation_periods.csv",
                        "d_outlier_sensitivity.csv", "d_monthly_direction_summary.csv",
                        "d_block_bootstrap.csv", "d_portfolio_summary.csv",
                        "d_portfolio_trades.csv", "d_portfolio_equity.csv",
                        "d_top_and_bottom_trades.csv", "d_candidate_diagnostics.csv",
                        "d_portfolio_candidate_diagnostics.csv", "d_portfolio_candidate_summary.csv"]
            for name in required:
                self.assertTrue((results / name).exists(), name)
            validation = pd.read_csv(results / "d_validation_periods.csv")
            self.assertIn("HOLDOUT_FINAL_40PCT_RESET", validation.period.tolist())
            portfolio_diag = pd.read_csv(results / "d_portfolio_candidate_diagnostics.csv")
            self.assertIn("candidate_id", portfolio_diag.columns)
            self.assertIn("path_status", portfolio_diag.columns)
            self.assertIn("portfolio_status", portfolio_diag.columns)
            portfolio_summary = pd.read_csv(results / "d_portfolio_candidate_summary.csv")
            self.assertIn("candidate_count", portfolio_summary.columns)

class StaleDataAndQueuedEntryTests(unittest.TestCase):
    def test_carry_will_not_open_on_stale_funding(self):
        n = 75
        t0 = (1_700_000_000_000 // bt.BAR_MS) * bt.BAR_MS
        times = t0 + np.arange(n) * bt.BAR_MS
        frame = pd.DataFrame({
            "time": times, "close_time": times + bt.BAR_MS,
            "open": np.full(n, 100.1), "high": np.full(n, 100.3),
            "low": np.full(n, 99.9), "close": np.full(n, 100.1),
            "volume": np.full(n, 1000.0), "spot_open_tmp": np.full(n, 100.0),
            "spot_close_tmp": np.full(n, 100.0), "spot_age_hours": np.zeros(n),
            "basis_pct": np.full(n, 0.1), "basis_worst_pct": np.full(n, 0.1),
        })
        funding_times = np.arange(t0 - 20 * bt.BAR_MS, t0 + 21 * bt.BAR_MS, 2 * bt.BAR_MS)
        funding = pd.DataFrame({"timestamp": funding_times, "funding_rate": np.full(len(funding_times), 0.0003)})
        signal_log = []
        bt.simulate_carry("TESTUSDT", frame, funding, bt.Config(request_delay=0), signal_log=signal_log,
                          test_start=int(times[40] + bt.BAR_MS), test_end=int(times[-1] + bt.BAR_MS))
        self.assertEqual(signal_log, [])

    def test_directional_close_exit_does_not_execute_signal_queued_while_position_open(self):
        helper = ExecutionTests()
        frame = helper.make_frame([101, 101, 101, 101, 101], [99, 99, 99, 99, 99])
        first = helper.signal(bt.STRATEGIES[1], stop=90.0, target=None, max_hold=2)
        second = helper.signal(bt.STRATEGIES[1], stop=90.0, target=None, max_hold=10)
        second.update({"signal_i": 2, "entry_i": 3, "signal_time": "2023-11-16T04:00:00+00:00",
                       "entry_time": "2023-11-16T04:00:00+00:00"})
        trades = bt.simulate_directional("TESTUSDT", frame, [first, second], bt.Config(request_delay=0))
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["exit_reason"], "TIME_EXIT_NEXT_OPEN")

class GapAwareIndicatorsTests(unittest.TestCase):
    def test_rolling_indicators_restart_after_missing_four_hour_candle(self):
        price = make_market(600)
        gap_i = 300
        price = price.drop(index=gap_i).reset_index(drop=True)
        features = bt.build_features(price, None, None, None)
        # First candle after the time discontinuity begins a fresh indicator segment.
        self.assertTrue(np.isnan(features.loc[gap_i, "atr14"]))
        self.assertTrue(np.isnan(features.loc[gap_i, "rsi14"]))
        self.assertTrue(np.isnan(features.loc[gap_i, "donchian20_high"]))
        # A 14-bar ATR becomes available only after 14 fresh contiguous bars.
        self.assertTrue(np.isnan(features.loc[gap_i + 12, "atr14"]))
        self.assertTrue(np.isfinite(features.loc[gap_i + 14, "atr14"]))
        # A 20-bar Donchian level requires 20 completed previous bars in this segment.
        self.assertTrue(np.isnan(features.loc[gap_i + 19, "donchian20_high"]))
        self.assertTrue(np.isfinite(features.loc[gap_i + 20, "donchian20_high"]))

class FullPeriodCoverageTests(unittest.TestCase):
    def test_recently_listed_symbol_cannot_pass_full_year_price_coverage(self):
        price = make_market(500)
        test_start = int(price.time.iloc[100])
        test_end = int(price.time.iloc[400] + bt.BAR_MS)
        # Pretend this coin was only listed half-way through the requested test window.
        listed_late = price[price.time >= int(price.time.iloc[250])].reset_index(drop=True)
        row = bt.coverage_row("LATEUSDT", listed_late, None, None, None, None,
                              test_start, test_end, bt.Config())
        self.assertAlmostEqual(row["linear_coverage_since_first_pct"], 100.0)
        self.assertLess(row["linear_coverage_full_test_period_pct"], 98.0)
        self.assertFalse(row["e_price_eligible"])


class PositiveSignalGenerationTests(unittest.TestCase):
    def test_trend_breakout_engine_emits_next_open_signal(self):
        frame = bt.build_features(make_market(400), None, None, None)
        i = len(frame) - 1
        frame.loc[i, ["close", "open", "high", "low", "atr14", "daily_ema200", "adx14",
                      "volume_ratio", "donchian20_high", "donchian20_low"]] = [
            105.0, 102.0, 106.0, 101.0, 2.0, 100.0, 24.0, 1.8, 104.0, 95.0]
        sigs = bt.trend_breakout_signals("TESTUSDT", frame, int(frame.close_time.iloc[i]),
                                         int(frame.close_time.iloc[i]))
        self.assertEqual(len(sigs), 1)
        self.assertEqual(sigs[0]["direction"], "LONG")
        self.assertEqual(sigs[0]["entry_i"], i + 1)

    def test_liquidity_squeeze_engine_emits_reclaim_signal(self):
        frame = bt.build_features(make_market(400), None, None, None)
        i = len(frame) - 1
        frame.loc[i, ["open", "high", "low", "close", "atr14", "donchian20_high",
                      "donchian20_low", "oi_change_4h", "funding_rate_fund",
                      "funding_p15_90d", "funding_p85_90d", "volume_ratio",
                      "oi_age_hours", "funding_age_hours", "signed_volume_proxy_6bar"]] = [
            80.0, 82.0, 79.0, 81.0, 2.0, 120.0, 80.0, -0.02, -0.002,
            -0.001, 0.001, 2.0, 4.0, 4.0, 5000.0]
        sigs = bt.squeeze_signals("TESTUSDT", frame, int(frame.close_time.iloc[i]),
                                  int(frame.close_time.iloc[i]))
        self.assertEqual(len(sigs), 1)
        self.assertEqual(sigs[0]["direction"], "LONG")

    def test_mean_reversion_engine_emits_lower_band_rejection(self):
        frame = bt.build_features(make_market(400), None, None, None)
        i = len(frame) - 1
        frame.loc[i, ["open", "high", "low", "close", "atr14", "bb_mid", "bb_upper",
                      "bb_lower", "rsi14", "adx14"]] = [99.0, 100.0, 97.0, 99.0, 1.0,
                                                            101.0, 104.0, 98.0, 35.0, 12.0]
        sigs = bt.mean_reversion_signals("TESTUSDT", frame, int(frame.close_time.iloc[i]),
                                         int(frame.close_time.iloc[i]))
        self.assertEqual(len(sigs), 1)
        self.assertEqual(sigs[0]["direction"], "LONG")

    def test_relative_strength_engine_emits_top_rank_trend_signal(self):
        n = 6 * 230
        t0 = 1_700_000_000_000 // bt.BAR_MS * bt.BAR_MS
        symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT",
                   "BNBUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT"]
        frames = {}
        for j, symbol in enumerate(symbols):
            times = t0 + np.arange(n) * bt.BAR_MS
            drift = 0.00045 if symbol == "ETHUSDT" else (0.00002 if symbol == "BTCUSDT" else 0.00010)
            close = 100.0 * np.exp(drift * np.arange(n))
            open_ = np.concatenate([[close[0]], close[:-1]])
            market = pd.DataFrame({
                "time": times, "open": open_, "high": np.maximum(open_, close) * 1.002,
                "low": np.minimum(open_, close) * 0.998, "close": close,
                "volume": np.full(n, 1000.0 + j), "turnover": close * 1000.0,
            })
            frames[symbol] = bt.build_features(market, None, None, None)
        test_start = int(frames["BTCUSDT"].close_time.iloc[-1])
        test_end = test_start
        sigs = bt.relative_strength_signals(frames, test_start, test_end, min_cross_section=8)
        self.assertTrue(any(x["symbol"] == "ETHUSDT" and x["direction"] == "LONG" for x in sigs))


if __name__ == "__main__":
    unittest.main()


class MexcAdapterTests(unittest.TestCase):
    class FakeResponse:
        def __init__(self, status_code=200, payload=None, text="blocked"):
            self.status_code = status_code
            self._payload = payload
            self.text = text

        def raise_for_status(self):
            if self.status_code >= 400:
                import requests
                raise requests.HTTPError(f"HTTP {self.status_code}: {self.text}")

        def json(self):
            return self._payload

    def test_contract_and_spot_symbol_normalization(self):
        self.assertEqual(bt.mexc_contract_symbol("BTCUSDT"), "BTC_USDT")
        self.assertEqual(bt.mexc_contract_symbol("BTC_USDT"), "BTC_USDT")
        self.assertEqual(bt.mexc_spot_symbol("BTC_USDT"), "BTCUSDT")
        self.assertEqual(bt.load_symbols(None, "BTC_USDT,ETHUSDT"), ["BTCUSDT", "ETHUSDT"])
        self.assertEqual(len(bt.DEFAULT_SYMBOLS), 16)
        self.assertEqual(bt.DEFAULT_SYMBOLS[0], "BTCUSDT")
        self.assertEqual(bt.DEFAULT_SYMBOLS[-1], "QNTUSDT")

    def test_futures_kline_parser_converts_seconds_to_milliseconds(self):
        ts = 1_700_000_000
        frame = bt.MexcPublicClient._futures_kline_frame({
            "time": [ts, ts + 14_400], "open": [100, 101], "high": [102, 103],
            "low": [99, 100], "close": [101, 102], "vol": [12, 13], "amount": [1200, 1300],
        }, "BTCUSDT", "Futures")
        self.assertEqual(frame.time.tolist(), [ts * 1000, (ts + 14_400) * 1000])
        self.assertEqual(frame.volume.tolist(), [12, 13])
        self.assertEqual(frame.turnover.tolist(), [1200, 1300])

    def test_spot_kline_parser_maps_millisecond_array_fields(self):
        ts = 1_700_000_000_000
        frame = bt.MexcPublicClient._spot_kline_frame([
            [ts, "100", "102", "99", "101", "12", ts + bt.BAR_MS - 1, "1212"]
        ], "BTCUSDT")
        self.assertEqual(int(frame.time.iloc[0]), ts)
        self.assertEqual(float(frame.close.iloc[0]), 101.0)
        self.assertEqual(float(frame.turnover.iloc[0]), 1212.0)

    def test_mexc_historical_oi_is_refused_not_synthesized(self):
        client = bt.MexcPublicClient(bt.Config(request_delay=0, retries=0))
        with self.assertRaises(bt.DataError) as caught:
            client.get_open_interest("BTCUSDT", 1, 2)
        self.assertIn("MEXC_HISTORICAL_OI_UNAVAILABLE", str(caught.exception))

    def test_funding_history_paginates_and_filters_requested_time_window(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        client = bt.MexcPublicClient(bt.Config(request_delay=0, retries=0))
        ts_new = 1_700_000_000_000
        ts_old = ts_new - 8 * 3_600_000
        pages = [
            {"totalPage": 2, "resultList": [
                {"settleTime": ts_new, "fundingRate": 0.0002},
                {"settleTime": ts_old, "fundingRate": -0.0001},
            ]},
            {"totalPage": 2, "resultList": [
                {"settleTime": ts_old - 8 * 3_600_000, "fundingRate": 0.0003},
            ]},
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            client.cfg.cache_dir = Path(temp_dir)
            with patch.object(client, "_futures_data", side_effect=pages) as mocked:
                result = client.get_funding("BTCUSDT", ts_old, ts_new + 1)
        self.assertEqual(result.timestamp.tolist(), [ts_old, ts_new])
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(mocked.call_args.args[0], "/api/v1/contract/funding_rate/history")
        self.assertEqual(mocked.call_args.args[1]["page_num"], 2)

    def test_http_403_fails_fast_with_clear_mexc_access_error(self):
        from unittest.mock import patch
        client = bt.MexcPublicClient(bt.Config(request_delay=0, retries=5))
        with patch.object(client.session, "get", return_value=self.FakeResponse(403)) as mocked:
            with self.assertRaises(bt.DataError) as caught:
                client._get_json("https://contract.mexc.com", "/api/v1/contract/detail")
        self.assertIn("MEXC_ACCESS_BLOCKED", str(caught.exception))
        self.assertEqual(mocked.call_count, 1)

    def test_funding_parser_and_validator_keeps_settlement_timestamp(self):
        # Funding history timestamps are milliseconds and are normalized without shifting.
        ts = 1_700_000_000_000
        frame = bt.validate_funding(pd.DataFrame({
            "timestamp": [ts, ts + 8 * 3_600_000], "funding_rate": [0.0001, -0.0002]
        }), "BTCUSDT")
        self.assertEqual(frame.timestamp.tolist(), [ts, ts + 8 * 3_600_000])
        self.assertEqual(frame.funding_rate.tolist(), [0.0001, -0.0002])

class DValidationAuditTests(unittest.TestCase):
    def test_daily_rebalance_keeps_only_completed_utc_day_closes(self):
        t0 = int(pd.Timestamp("2026-01-01T00:00:00Z").timestamp() * 1000)
        frame = pd.DataFrame({"close_time": [t0, t0 + 4 * bt.BAR_MS, t0 + bt.DAY_MS, t0 + bt.DAY_MS + 4 * bt.BAR_MS]})
        signals = [
            {"symbol": "ALTUSDT", "strategy": bt.STRATEGIES[3], "signal_i": i,
             "signal_time": str(i), "reason": "same rule", "candidate_status": "PENDING_REPLAY"}
            for i in range(4)
        ]
        daily = bt.daily_rebalance_relative_strength_signals(signals, {"ALTUSDT": frame})
        self.assertEqual([x["signal_i"] for x in daily], [0, 2])
        self.assertTrue(all(x["strategy"] == bt.D_DAILY_STRATEGY for x in daily))
        self.assertTrue(all(x["research_variant"] == "UTC_DAILY_REBALANCE" for x in daily))

    def test_directional_replay_explains_blocked_candidate_and_last_bar(self):
        helper = ExecutionTests()
        frame = helper.make_frame([101, 102, 102, 102], [99, 99, 99, 99])
        first = helper.signal(bt.STRATEGIES[3], stop=90.0, target=None, max_hold=10)
        second = dict(first)
        second.update({"signal_i": 1, "entry_i": 2, "signal_time": "2023-11-16T00:00:00+00:00"})
        bt.simulate_directional("TESTUSDT", frame, [first, second], bt.Config(request_delay=0))
        self.assertEqual(first["candidate_status"], "ENTERED")
        self.assertEqual(second["candidate_status"], "BLOCKED_POSITION_ALREADY_OPEN")

        last = helper.signal(bt.STRATEGIES[3], stop=90.0, target=None, max_hold=10)
        last.update({"signal_i": 3, "entry_i": len(frame), "signal_time": "2023-11-16T00:00:00+00:00"})
        bt.simulate_directional("TESTUSDT", frame, [last], bt.Config(request_delay=0))
        self.assertEqual(last["candidate_status"], "BLOCKED_NO_EXECUTABLE_NEXT_BAR")

    def test_independent_candidate_paths_preserve_later_signals_then_portfolio_blocks_same_symbol(self):
        helper = ExecutionTests()
        frame = helper.make_frame(
            [101, 101, 101, 101, 101, 101, 101],
            [99, 99, 99, 99, 99, 99, 99],
        )
        first = helper.signal(bt.STRATEGIES[3], stop=90.0, target=None, max_hold=20)
        second = dict(first)
        second.update({
            "signal_i": 1, "entry_i": 2,
            "signal_time": "2023-11-16T00:00:00+00:00",
            "entry_time": "2023-11-16T00:00:00+00:00",
        })
        signals = pd.DataFrame([first, second])
        paths, statuses = bt._build_independent_d_trade_paths(
            signals, {"TESTUSDT": frame}, {"TESTUSDT": {}}, bt.Config(request_delay=0)
        )
        self.assertEqual(len(paths), 2)
        self.assertEqual(statuses.path_status.tolist(), ["ENTERED", "ENTERED"])
        summary, portfolio_trades, _ = bt._portfolio_replay_d(
            paths, bt.STRATEGIES[3], "ALL", 10_000.0, 0.005, 4, 1.0, 0.02,
            int((pd.Timestamp("2023-11-17T00:00:00Z").timestamp()) * 1000),
        )
        self.assertEqual(summary["accepted_trades"], 1)
        self.assertEqual(summary["rejected_same_symbol_open"], 1)
        self.assertIn("REJECTED_SYMBOL_ALREADY_OPEN", [x["portfolio_status"] for x in portfolio_trades])

    def test_portfolio_blocks_same_open_reentry_after_close_based_exit(self):
        t0 = pd.Timestamp("2026-01-01T00:00:00Z")
        rows = [
            {"candidate_id": "one", "strategy": bt.STRATEGIES[3], "symbol": "AAAUSDT", "direction": "LONG",
             "signal_time": t0.isoformat(), "entry_time": t0.isoformat(),
             "exit_time": (t0 + pd.Timedelta(hours=4)).isoformat(),
             "exit_reason": "RANK_EXIT_NEXT_OPEN", "rank_pct": 0.99,
             "net_return_pct": 1.0, "risk_fraction": 0.05},
            {"candidate_id": "two", "strategy": bt.STRATEGIES[3], "symbol": "AAAUSDT", "direction": "LONG",
             "signal_time": (t0 + pd.Timedelta(hours=4)).isoformat(),
             "entry_time": (t0 + pd.Timedelta(hours=4)).isoformat(),
             "exit_time": (t0 + pd.Timedelta(hours=8)).isoformat(),
             "exit_reason": "TARGET", "rank_pct": 0.98,
             "net_return_pct": 1.0, "risk_fraction": 0.05},
        ]
        _, portfolio_trades, _ = bt._portfolio_replay_d(
            pd.DataFrame(rows), bt.STRATEGIES[3], "ALL", 10_000.0, 0.005, 4, 1.0, 0.02,
            int((t0 + pd.Timedelta(hours=12)).timestamp() * 1000),
        )
        statuses = {x.get("candidate_id"): x["portfolio_status"] for x in portfolio_trades}
        self.assertEqual(statuses["one"], "CLOSED")
        self.assertEqual(statuses["two"], "REJECTED_SAME_OPEN_REENTRY_AFTER_EXIT")

    def test_risk_sized_portfolio_obeys_position_and_risk_caps_and_compounds(self):
        t0 = pd.Timestamp("2026-01-01T00:00:00Z")
        rows = [
            {"strategy": bt.STRATEGIES[3], "symbol": "AAAUSDT", "direction": "LONG",
             "signal_time": t0.isoformat(), "entry_time": t0.isoformat(),
             "exit_time": (t0 + pd.Timedelta(hours=4)).isoformat(),
             "exit_reason": "TARGET", "rank_pct": 0.99,
             "net_return_pct": 5.0, "risk_fraction": 0.05},
            {"strategy": bt.STRATEGIES[3], "symbol": "BBBUSDT", "direction": "SHORT",
             "signal_time": t0.isoformat(), "entry_time": t0.isoformat(),
             "exit_time": (t0 + pd.Timedelta(hours=8)).isoformat(),
             "exit_reason": "STOP", "rank_pct": 0.15,
             "net_return_pct": -5.0, "risk_fraction": 0.05},
            {"strategy": bt.STRATEGIES[3], "symbol": "CCCUSDT", "direction": "LONG",
             "signal_time": (t0 + pd.Timedelta(hours=4)).isoformat(),
             "entry_time": (t0 + pd.Timedelta(hours=4)).isoformat(),
             "exit_time": (t0 + pd.Timedelta(hours=8)).isoformat(),
             "exit_reason": "STOP", "rank_pct": 0.95,
             "net_return_pct": -4.0, "risk_fraction": 0.05},
        ]
        trades = pd.DataFrame(rows)
        summary, portfolio_trades, equity = bt._portfolio_replay_d(
            trades, bt.STRATEGIES[3], "ALL", 10_000.0, 0.005, 1, 1.0, 0.02,
            int((t0 + pd.Timedelta(hours=12)).timestamp() * 1000),
        )
        self.assertEqual(summary["candidate_trades"], 3)
        self.assertEqual(summary["accepted_trades"], 2)
        self.assertEqual(summary["rejected_trades"], 1)
        self.assertEqual(summary["max_concurrent_positions"], 1)
        self.assertLessEqual(summary["max_gross_exposure_pct"], 100.0 + 1e-9)
        self.assertLessEqual(summary["max_open_stop_risk_pct"], 2.0 + 1e-9)
        # The second accepted position uses 0.5% of the compounded 10,050 USD equity.
        self.assertAlmostEqual(summary["realized_equity_end_usd"], 10_009.8, places=6)
        self.assertTrue(any(x.get("portfolio_status") == "REJECTED_MAX_OPEN_POSITIONS" for x in portfolio_trades))
        self.assertTrue(any(x.get("event") == "END_MARK" for x in equity))

    def test_d_audit_produces_holdout_outlier_and_direction_rows(self):
        start = int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp() * 1000)
        end = start + 365 * bt.DAY_MS
        rows = []
        for i in range(30):
            entry = pd.Timestamp(start + i * 10 * bt.DAY_MS, unit="ms", tz="UTC")
            exit_ = entry + pd.Timedelta(days=2)
            rows.append({
                "strategy": bt.STRATEGIES[3], "symbol": f"ALT{i%5}USDT",
                "direction": "LONG" if i % 2 == 0 else "SHORT",
                "entry_time": entry.isoformat(), "exit_time": exit_.isoformat(),
                "exit_reason": "TARGET", "net_return_pct": 2.0 if i == 29 else (-0.5 if i % 3 else 1.0),
                "r_multiple": 0.2 if i == 29 else (-0.1 if i % 3 else 0.1),
                "risk_fraction": 0.05, "rank_pct": 0.9 if i % 2 == 0 else 0.1,
                "bars_held": 12,
            })
        outputs = bt.build_d_validation_outputs(
            pd.DataFrame(rows), pd.DataFrame(), start, end,
            initial_equity=10_000, risk_per_trade=0.005,
            max_positions=4, max_gross_exposure=1, max_total_risk=0.02,
        )
        periods = outputs["d_validation_periods.csv"]
        self.assertIn("HOLDOUT_FINAL_40PCT", periods.period.tolist())
        self.assertIn("LONG_ONLY", periods.direction_scope.tolist())
        self.assertIn("SHORT_ONLY", periods.direction_scope.tolist())
        outliers = outputs["d_outlier_sensitivity.csv"]
        self.assertIn("simple_sum_excluding_best_3_pct", outliers.columns)
        self.assertIn("d_candidate_diagnostics.csv", outputs)

    def test_holdout_reset_replays_signals_after_cutoff_from_flat_positions(self):
        helper = ExecutionTests()
        frame = helper.make_frame([101.0] * 10, [99.0] * 10, opens=[100.0] * 10)
        cfg = bt.Config(request_delay=0)
        earlier = bt.make_signal(
            "TESTUSDT", bt.STRATEGIES[3], "LONG", 0, frame, 90.0, None,
            "development position", max_hold=30, rank_pct=0.99,
        )
        holdout = bt.make_signal(
            "TESTUSDT", bt.STRATEGIES[3], "LONG", 6, frame, 90.0, None,
            "holdout signal", max_hold=1, rank_pct=0.98,
        )
        signals = [earlier, holdout]
        baseline_trades = bt.simulate_directional("TESTUSDT", frame, signals, cfg, {})
        self.assertEqual(holdout["candidate_status"], "BLOCKED_POSITION_ALREADY_OPEN")
        start = int(frame.close_time.iloc[0])
        end = int(frame.close_time.iloc[-1])
        outputs = bt.build_d_validation_outputs(
            pd.DataFrame(baseline_trades), pd.DataFrame(signals), start, end,
            all_frames={"TESTUSDT": frame}, rank_maps={"TESTUSDT": {}}, cfg=cfg,
        )
        periods = outputs["d_validation_periods.csv"]
        reset = periods[(periods.strategy == bt.STRATEGIES[3]) &
                        (periods.direction_scope == "ALL") &
                        (periods.period == "HOLDOUT_FINAL_40PCT_RESET")].iloc[0]
        self.assertEqual(int(reset.trades), 1)
        self.assertTrue(bool(reset.reset_per_symbol_positions_at_cutoff))

    def test_weekly_block_bootstrap_is_deterministic_and_keeps_empty_weeks(self):
        start = int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp() * 1000)
        end = start + 365 * bt.DAY_MS
        frame = pd.DataFrame({
            "entry_dt": pd.to_datetime([
                pd.Timestamp(start, unit="ms", tz="UTC"),
                pd.Timestamp(start + 14 * bt.DAY_MS, unit="ms", tz="UTC"),
            ], utc=True),
            "r_multiple": [1.0, -0.5],
        })
        a = bt._weekly_block_bootstrap_mean_r(frame, start, end, seed=3, reps=200, block_weeks=4)
        b = bt._weekly_block_bootstrap_mean_r(frame, start, end, seed=3, reps=200, block_weeks=4)
        self.assertEqual(a, b)
        self.assertLess(a[0], 1.0)

