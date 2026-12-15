import math
import os
import random
import tempfile
import time
import unittest
from unittest.mock import patch

import config
import daily_report
import tracker
import weighted_engine as we
from analysis_engine import LONG, SHORT


def series(n, step, drift, amp, seed, start=100.0, t0=1_700_000_000, period=40):
    rnd = random.Random(seed)
    out, price = [], start
    for i in range(n):
        wave = math.sin(i / period * 2 * math.pi) * amp
        o = price
        c = start * (1 + drift * i) + wave * start + rnd.uniform(-0.2, 0.2) * start * 0.01
        h = max(o, c) + abs(rnd.gauss(0, 0.002)) * start
        l = min(o, c) - abs(rnd.gauss(0, 0.002)) * start
        out.append({"time": t0 + i * step, "open": o, "high": h, "low": l, "close": c,
                    "volume": 1000 + rnd.random() * 500})
        price = c
    return out


def ticker_for(c1h, turnover=5e7):
    return {"symbol": "XUSDT", "last_price": c1h[-1]["close"], "turnover_usdt": turnover,
            "change_pct": 2.0, "bid": None, "ask": None}


class PlanTests(unittest.TestCase):
    LEVELS = [{"price": 95.0, "strength": 3.0}, {"price": 110.0, "strength": 3.0},
              {"price": 120.0, "strength": 2.0}]

    def test_long_stop_is_behind_support_and_tp1_before_resistance(self):
        plan, why = we.plan_trade(LONG, 96.0, 1.0, self.LEVELS)
        self.assertIsNotNone(plan, why)
        self.assertLess(plan["sl"], 95.0)
        self.assertGreaterEqual(plan["entry"] - plan["sl"], config.MIN_SL_ATR * 1.0 - 1e-9)
        self.assertGreaterEqual(plan["r1"], config.MIN_TP1_R_ROOM)
        self.assertLess(plan["tp1"], 110.0)
        self.assertLess(plan["tp1"], plan["tp2"])
        self.assertLess(plan["tp2"], plan["tp3"])

    def test_short_mirrors_long(self):
        plan, why = we.plan_trade(SHORT, 109.0, 1.0, self.LEVELS)
        self.assertIsNotNone(plan, why)
        self.assertGreater(plan["sl"], 110.0)
        self.assertLess(plan["tp1"], plan["entry"])
        self.assertGreater(plan["tp1"], 95.0)

    def test_strong_level_too_close_means_no_signal(self):
        levels = [{"price": 99.0, "strength": 3.0}, {"price": 100.0, "strength": 3.0}]
        plan, why = we.plan_trade(LONG, 99.3, 1.0, levels)
        self.assertIsNone(plan)
        self.assertEqual(why, "no_room_tp1")

    def test_far_from_support_is_rejected(self):
        plan, why = we.plan_trade(LONG, 106.0, 1.0, self.LEVELS)
        self.assertIsNone(plan)
        self.assertEqual(why, "far_from_level")

    def test_moderate_distance_uses_limit_at_support(self):
        plan, why = we.plan_trade(LONG, 97.0, 1.0, self.LEVELS)
        self.assertIsNotNone(plan, why)
        self.assertEqual(plan["entry_type"], "LIMIT")
        self.assertLess(plan["entry"], 97.0)


class EvaluateTests(unittest.TestCase):
    def test_weights_sum_to_100_and_follow_spec(self):
        w = we._weights()
        self.assertAlmostEqual(sum(w.values()), 100.0)
        self.assertEqual((w["indicators"], w["levels"], w["btc"], w["trend"]), (20.0, 40.0, 10.0, 30.0))

    def test_candidate_is_consistent(self):
        found = 0
        for seed in range(30):
            rnd = random.Random(seed).uniform(-0.0012, 0.0012)
            c1h = series(300, 3600, rnd, 0.02, seed)
            c4h = series(160, 14400, rnd * 4, 0.04, seed, period=30)
            cand, _why, _ = we.evaluate_weighted("XUSDT", ticker_for(c1h), c1h, c4h, None)
            if not cand:
                continue
            found += 1
            risk, direction = cand["risk"], cand["direction"]
            self.assertEqual(risk["entry"] > risk["sl"], direction == LONG)
            self.assertGreaterEqual(cand["plan"]["r1"], config.MIN_TP1_R_ROOM - 1e-9)
            self.assertGreaterEqual(cand["score"], config.MIN_FINAL_SCORE)
            self.assertAlmostEqual(sum(cand["parts"].values()), cand["score"], delta=0.3)
            tp_ok = risk["tp1"] > risk["entry"] if direction == LONG else risk["tp1"] < risk["entry"]
            self.assertTrue(tp_ok)
        self.assertGreater(found, 0)

    def test_bitcoin_and_low_turnover_are_rejected(self):
        c1h = series(300, 3600, 0.0007, 0.02, 1)
        c4h = series(160, 14400, 0.0025, 0.04, 1, period=30)
        self.assertEqual(we.evaluate_weighted("BTCUSDT", ticker_for(c1h), c1h, c4h)[1], "excluded_symbol")
        low = ticker_for(c1h, turnover=config.MIN_24H_TURNOVER_USDT - 1)
        self.assertEqual(we.evaluate_weighted("XUSDT", low, c1h, c4h)[1], "below_turnover")

    def test_strongly_opposing_bitcoin_blocks_trade(self):
        for seed in range(30):
            rnd = random.Random(seed).uniform(-0.0012, 0.0012)
            c1h = series(300, 3600, rnd, 0.02, seed)
            c4h = series(160, 14400, rnd * 4, 0.04, seed, period=30)
            cand, _w, _ = we.evaluate_weighted("XUSDT", ticker_for(c1h), c1h, c4h, None)
            if not cand:
                continue
            against = -1.0 if cand["direction"] == LONG else 1.0
            btc = {"state": against, "t4": against, "t1": against}
            blocked, why, _ = we.evaluate_weighted("XUSDT", ticker_for(c1h), c1h, c4h, btc)
            self.assertIsNone(blocked)
            self.assertIn(why, {"btc_rejected", "trend_rejected", "structure_rejected",
                                "risk_or_room_rejected", "score_rejected"})
            return
        self.fail("no candidate to test against")


class DailyReportTests(unittest.TestCase):
    def _state(self, now):
        state = {"tracked_signals": {}, "stats": {}}
        risk = {"entry": 100.0, "sl": 98.0, "tp1": 103.0, "tp2": 105.0, "tp3": 107.0}
        with patch("tracker.time.time", return_value=now - 3600):
            win = tracker.add_tracked(state, "AAAUSDT", "AAAUSDT", LONG, risk, batch_id="b1")
            open_ = tracker.add_tracked(state, "BBBUSDT", "BBBUSDT", LONG, risk, batch_id="b1")
            pend = tracker.add_tracked(state, "CCCUSDT", "CCCUSDT", LONG, {**risk, "entry": 99.0}, batch_id="b1",
                                       entry_type="LIMIT")
        state["tracked_signals"][win].update(status=tracker.CLOSED, result="SL", exit_price=98.0, tp_hit=0)
        return state, open_, pend

    def test_day_end_closes_open_cancels_pending_and_reports_once(self):
        # A moment inside the closing window (local 23:55): today's trades are due.
        base = int(1_760_000_000 // 86400) * 86400
        now = float(base + (23 * 60 + 55 - config.DAY_UTC_OFFSET_MINUTES) * 60)
        state, open_key, pend_key = self._state(now)
        sent = []
        tickers = {"BBBUSDT": {"last_price": 101.0}, "CCCUSDT": {"last_price": 99.5}}
        with patch("daily_report.time.sleep"):
            count = daily_report.run_day_end(state, tickers, None, sent.append, now=now)
        sigs = state["tracked_signals"]
        self.assertEqual(sigs[open_key]["status"], tracker.CLOSED)
        self.assertEqual(sigs[open_key]["result"], "TIME_EXIT")
        self.assertEqual(sigs[pend_key]["status"], tracker.CANCELLED)
        self.assertEqual(count, len(sent))
        self.assertIn("گزارش روز", sent[-1])
        self.assertIn("-1.00R", sent[-1])   # the stop-loss trade
        self.assertIn("+0.50R", sent[-1])   # the day-end close (+1 on a 2-point risk)
        self.assertTrue(state["reported_days"])
        again = []
        daily_report.run_day_end(state, tickers, None, again.append, now=now)
        self.assertEqual(again, [])         # one report per day

    def test_no_new_signals_inside_closing_window(self):
        local_2355 = 1_760_000_000.0
        # build a timestamp whose local (UTC+03:30) time is 23:55
        base = int(local_2355 // 86400) * 86400
        ts = base + (23 * 60 + 55 - config.DAY_UTC_OFFSET_MINUTES) * 60
        self.assertTrue(daily_report.in_closing_window(ts))
        self.assertFalse(daily_report.in_closing_window(ts - 3 * 3600))


class FakeClient:
    using_fallback = False

    def __init__(self):
        rnd = random.Random(3)
        self.drifts = {f"C{i}USDT": rnd.uniform(-0.0012, 0.0012) for i in range(25)}
        self.drifts["BTCUSDT"] = 0.0008

    def get_contracts(self):
        return [{"symbol": s, "baseCoin": s[:-4], "quoteCoin": "USDT", "settleCoin": "USDT", "state": 0}
                for s in self.drifts]

    def get_tickers(self):
        out = []
        for s in self.drifts:
            last = series(300, 3600, self.drifts[s], 0.02, hash(s) % 1000)[-1]["close"]
            out.append({"symbol": s, "lastPrice": str(last), "openPrice": str(last * 0.98),
                        "quoteVolume": "90000000", "volume": "1000000"})
        return out

    def get_klines(self, symbol, interval, limit):
        d = self.drifts.get(symbol, 0.0)
        seed = hash(symbol) % 1000
        if interval == "Hour4":
            return series(limit, 14400, d * 4, 0.04, seed, period=30)
        if interval == "Min60":
            return series(limit, 3600, d, 0.02, seed)
        return series(limit, 60, 0.0, 0.0, seed)


class ScanIntegrationTests(unittest.TestCase):
    def test_scan_caps_signals_and_sends_cards(self):
        import bot
        import kcex_compat_client
        messages = []
        with tempfile.TemporaryDirectory() as tmp:
            old_state, old_log = config.STATE_FILE, config.SIGNAL_LOG_FILE
            config.STATE_FILE = os.path.join(tmp, "state.json")
            config.SIGNAL_LOG_FILE = os.path.join(tmp, "log.csv")
            try:
                with patch.object(bot, "send_with_retry", messages.append), \
                        patch("bot.time.sleep"), patch("daily_report.in_closing_window", return_value=False), \
                        patch("evaluation_log.DEFAULT_PATH", os.path.join(tmp, "votes.csv")), \
                        patch.object(config, "MAX_SIGNALS_PER_SCAN", 3), \
                        patch.object(config, "MIN_24H_TURNOVER_USDT", 1_000_000.0):
                    analyzed, sent, errors = bot.run_scan(FakeClient())
            finally:
                config.STATE_FILE, config.SIGNAL_LOG_FILE = old_state, old_log
        self.assertGreater(analyzed, 5)
        self.assertEqual(errors, 0)
        self.assertLessEqual(sent, 3)
        cards = [m for m in messages if "اجماع" in m]
        self.assertEqual(len(cards), sent)
        for card in cards:
            self.assertIn("حد ضرر", card)
            self.assertIn("TP1", card)
            self.assertNotIn("BTCUSDT", card)


if __name__ == "__main__":
    unittest.main()
