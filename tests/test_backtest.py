import unittest

import config
import backtest as bt

T0 = 1_700_000_100          # مضرب ۳۰۰ ثانیه
FAR = T0 + 10 * 86400       # پایان داده‌ی فرضی (دور)


def flat_rows(start, end, price=100.0, overrides=None):
    """کندل‌های ۵دقیقه‌ای ثابت؛ overrides: {time: (high, low, close)}."""
    overrides = overrides or {}
    rows, t = [], start
    while t < end:
        hi, lo, cl = overrides.get(t, (price + 0.05, price - 0.05, price))
        rows.append({"time": float(t), "open": price, "high": hi, "low": lo, "close": cl, "volume": 10.0})
        t += 300
    return rows


def item(direction="LONG", entry_type="MARKET", entry=100.0, sl=98.0, symbol="AAAUSDT", quality=70.0):
    sign = 1 if direction == "LONG" else -1
    risk = abs(entry - sl)
    r = {"entry": entry, "sl": sl, "tp1": entry + sign * risk, "tp2": entry + sign * 1.8 * risk,
         "tp3": entry + sign * 2.6 * risk, "risk_pct": risk / entry * 100.0}
    return {"symbol": symbol, "direction": direction, "entry_type": entry_type, "risk": r,
            "entry_options": [{"entry_type": entry_type, "risk": r, "quality_score": quality, "distance_atr": 0.0}],
            "quality_score": quality, "master_vote": {"consensus_pct": 70.0}, "ticker": {"turnover_usdt": 5e7},
            "support": {}}


def sim(it, rows, t=T0, fee=0.0, slip=0.0):
    data = bt.SymbolData(it["symbol"], rows, 5e7)
    return bt.simulate_trade(it, t, data, max_hours=2.0, limit_hours=2.0,
                             fee_pct=fee, slip_pct=slip, data_end=FAR)


class ViewTests(unittest.TestCase):
    def test_view_never_contains_unfinished_or_future_candles(self):
        rows = flat_rows(T0 - 3 * 86400, T0 + 86400)
        data = bt.SymbolData("AAAUSDT", rows, 1e7)
        for t in (T0, T0 + 300, T0 + 900 + 600, T0 + 3600 + 1500):
            c5, c15, c1h, _ = data.view(t, 220)
            self.assertTrue(all(x["time"] + 300 <= t for x in c5))
            self.assertTrue(all(x["time"] + 900 <= t for x in c15))
            self.assertTrue(all(x["time"] + 3600 <= t for x in c1h))
            self.assertLessEqual(len(c5), 220)

    def test_resample_aggregates_ohlcv(self):
        base = (T0 // 900) * 900
        rows = [
            {"time": base + 0, "open": 1, "high": 3, "low": 0.5, "close": 2, "volume": 1},
            {"time": base + 300, "open": 2, "high": 5, "low": 1, "close": 4, "volume": 2},
            {"time": base + 600, "open": 4, "high": 4.5, "low": 2, "close": 3, "volume": 3},
        ]
        out = bt.resample(rows, 900)
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]["open"], out[0]["high"], out[0]["low"], out[0]["close"], out[0]["volume"]),
                         (1, 5, 0.5, 3, 6))


class TradeSimulationTests(unittest.TestCase):
    def rows(self, overrides):
        return flat_rows(T0 - 3600, T0 + 6 * 3600, overrides=overrides)

    def test_stop_wins_when_stop_and_target_touch_same_candle(self):
        tr = sim(item(), self.rows({T0 + 600: (103.0, 97.0, 100.0)}))
        self.assertEqual(tr["result"], "SL")
        self.assertAlmostEqual(tr["r_gross"], -1.0)

    def test_tp1_then_breakeven(self):
        # TP1 در یک کندل، سپس برگشت به ورود؛ ۴۰٪ در 1R سود و بقیه سربه‌سر
        tr = sim(item(), self.rows({T0 + 600: (102.2, 100.0, 101.0), T0 + 1200: (101.0, 99.5, 100.0)}))
        self.assertEqual(tr["result"], "BE")
        self.assertEqual(tr["tp_hit"], 1)
        self.assertAlmostEqual(tr["r_gross"], 0.40, places=6)

    def test_full_ladder_reaches_tp3(self):
        ov = {T0 + 300: (102.1, 100.0, 101.9), T0 + 600: (103.7, 101.0, 103.5), T0 + 900: (105.3, 103.0, 105.0)}
        tr = sim(item(), self.rows(ov))
        self.assertEqual(tr["result"], "TP3")
        self.assertEqual(tr["tp_hit"], 3)
        self.assertAlmostEqual(tr["r_gross"], 0.4 * 1.0 + 0.3 * 1.8 + 0.3 * 2.6, places=6)

    def test_time_exit_marks_to_market_after_two_hours(self):
        ov = {T0 + 7000: (100.6, 100.2, 100.5)}
        rows = flat_rows(T0 - 3600, T0 + 6 * 3600, overrides=ov)
        rows[-1]["close"] = 100.0
        # آخرین کندل پنجره ۲ ساعته: قیمت 100.5
        last_idx = int((T0 + 2 * 3600 - 300 - rows[0]["time"]) // 300)
        rows[last_idx]["close"] = 100.5
        tr = sim(item(), rows)
        self.assertEqual(tr["result"], "TIME_EXIT")
        self.assertAlmostEqual(tr["r_gross"], 0.25, places=6)

    def test_costs_reduce_net_r(self):
        tr = sim(item(), self.rows({T0 + 600: (103.0, 97.0, 100.0)}), fee=0.05, slip=0.03)
        # ریسک ۲٪ ؛ هزینه = (2*0.05+0.03)/2 = 0.065R
        self.assertAlmostEqual(tr["cost_r"], 0.065, places=6)
        self.assertAlmostEqual(tr["r_net"], -1.065, places=6)

    def test_short_trade_stop(self):
        tr = sim(item("SHORT", entry=100.0, sl=102.0), self.rows({T0 + 600: (102.5, 100.0, 101.0)}))
        self.assertEqual(tr["result"], "SL")
        self.assertAlmostEqual(tr["r_gross"], -1.0)

    def test_limit_cancelled_when_target_runs_first(self):
        it = item(entry_type="LIMIT", entry=99.0, sl=97.0)
        tr = sim(it, self.rows({T0 + 600: (101.5, 100.0, 101.0)}))
        self.assertEqual(tr["status"], "cancelled")
        self.assertEqual(tr["result"], "LIMIT_CANCELLED_TARGET_MISSED")

    def test_limit_timeout_cancel(self):
        it = item(entry_type="LIMIT", entry=99.0, sl=97.0)      # TP1=101؛ قیمت ثابت 100 هیچ‌کدام را لمس نمی‌کند
        tr = sim(it, self.rows({}))
        self.assertEqual(tr["status"], "cancelled")
        self.assertEqual(tr["result"], "LIMIT_CANCELLED_TIMEOUT")

    def test_limit_fill_then_tp1(self):
        it = item(entry_type="LIMIT", entry=99.0, sl=97.0)
        ov = {T0 + 600: (99.5, 98.9, 99.2), T0 + 900: (101.3, 99.0, 101.1)}
        tr = sim(it, self.rows(ov))
        self.assertEqual(tr["status"], "closed")
        self.assertGreaterEqual(tr["tp_hit"], 1)
        self.assertEqual(tr["entry_time"], T0 + 600)

    def test_limit_fill_candle_that_also_hits_stop_counts_as_stop(self):
        it = item(entry_type="LIMIT", entry=99.0, sl=97.0)
        tr = sim(it, self.rows({T0 + 600: (99.5, 96.5, 97.5)}))
        self.assertEqual(tr["result"], "SL")
        self.assertAlmostEqual(tr["r_gross"], -1.0)

    def test_incomplete_when_data_ends_before_window(self):
        rows = flat_rows(T0 - 3600, T0 + 1800)
        data = bt.SymbolData("AAAUSDT", rows, 5e7)
        tr = bt.simulate_trade(item(), T0, data, 2.0, 2.0, 0.0, 0.0, data_end=T0 + 1800)
        self.assertEqual(tr["status"], "incomplete")


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.rows = flat_rows(T0 - 3600, T0 + 12 * 3600)
        self.datas = {s: bt.SymbolData(s, self.rows, 5e7) for s in ("AAAUSDT", "BBBUSDT")}

    def cand(self, symbol, t, **kw):
        c = item(symbol=symbol, **kw)
        c["t"] = float(t)
        return c

    def test_period_mode_pauses_until_batch_resolved(self):
        cands = [self.cand("AAAUSDT", T0), self.cand("BBBUSDT", T0 + 900)]
        trades, notes = bt.replay(cands, self.datas, "period", 2, 0.0, 0.0, FAR)
        self.assertEqual(len(trades), 1)
        self.assertEqual(notes["scans_skipped_period_active"], 1)

    def test_free_mode_allows_overlap(self):
        cands = [self.cand("AAAUSDT", T0), self.cand("BBBUSDT", T0 + 900)]
        trades, _ = bt.replay(cands, self.datas, "free", 2, 0.0, 0.0, FAR)
        self.assertEqual(len(trades), 2)

    def test_cooldown_blocks_same_symbol_direction(self):
        cands = [self.cand("AAAUSDT", T0), self.cand("AAAUSDT", T0 + 900)]
        trades, notes = bt.replay(cands, self.datas, "free", 2, 0.0, 0.0, FAR)
        self.assertEqual(len(trades), 1)
        self.assertGreaterEqual(notes["cooldown_suppressed"], 1)

    def test_sl_locks_symbol_afterwards(self):
        rows = flat_rows(T0 - 3600, T0 + 12 * 3600, overrides={T0 + 300: (100.1, 97.0, 98.0)})
        datas = {"AAAUSDT": bt.SymbolData("AAAUSDT", rows, 5e7)}
        later = T0 + 1800        # جهت مخالف (کول‌داون ندارد) ولی داخل قفل ۱.۵ساعته‌ی بعد از SL
        cands = [self.cand("AAAUSDT", T0), self.cand("AAAUSDT", later, direction="SHORT", sl=102.0)]
        trades, notes = bt.replay(cands, datas, "free", 2, 0.0, 0.0, FAR)
        self.assertEqual(trades[0]["result"], "SL")
        self.assertEqual(len(trades), 1)
        self.assertEqual(notes["sl_locked"], 1)

    def test_summary_numbers(self):
        trades = [
            {"status": "closed", "result": "SL", "tp_hit": 0, "r_gross": -1.0, "r_net": -1.1, "cost_r": 0.1,
             "entry_time": T0, "exit_time": T0 + 3600},
            {"status": "closed", "result": "TP3", "tp_hit": 3, "r_gross": 2.0, "r_net": 1.9, "cost_r": 0.1,
             "entry_time": T0 + 7200, "exit_time": T0 + 9000},
            {"status": "cancelled", "result": "LIMIT_CANCELLED_TIMEOUT", "tp_hit": 0, "r_gross": 0.0,
             "r_net": 0.0, "cost_r": 0.0, "entry_time": "", "exit_time": T0},
        ]
        s = bt.summarize(trades)
        self.assertEqual((s["signals"], s["filled"], s["cancelled_limits"]), (3, 2, 1))
        self.assertAlmostEqual(s["win_rate_pct"], 50.0)
        self.assertAlmostEqual(s["total_r_net"], 0.8)
        self.assertAlmostEqual(s["max_drawdown_r"], 1.1)
        self.assertAlmostEqual(s["profit_factor"], 1.9 / 1.1)


if __name__ == "__main__":
    unittest.main()
