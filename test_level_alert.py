import os, random, sys, tempfile, time, unittest
from unittest import mock
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import level_alert as L
import sr_engine as E
import sr_backtest as T

def bar(t, h, l, c, o=None, v=1): return dict(t=t, o=c if o is None else o, h=h, l=l, c=c, v=v)
RES = dict(side=-1, level=100.0, w=0.5, atr=1.0, at=10)

class Outcome(unittest.TestCase):
    def test_held(self): self.assertEqual(L.outcome(RES, [bar(20, 100, 97.5, 98)])[0], "held")
    def test_broke(self): self.assertEqual(L.outcome(RES, [bar(20, 102, 100, 101.5)])[0], "broke")
    def test_open(self): self.assertIsNone(L.outcome(RES, [bar(20, 100.2, 99.5, 100)])[0])
    def test_old_candle_ignored(self): self.assertIsNone(L.outcome(RES, [bar(5, 102, 90, 102)])[0])
    def test_support_held(self):
        self.assertEqual(L.outcome(dict(RES, side=1), [bar(20, 102.5, 100, 102)])[0], "held")

class Follow(unittest.TestCase):
    def test_reports_once_and_counts(self):
        sent = []
        state = {"tracks": {"k": dict(RES, symbol="X_USDT", at=10, t1="صعودی", t4="خنثی")}}
        with mock.patch.object(L, "candles", lambda *a, **k: [bar(20, 100, 97, 98), bar(30, 99, 98, 98)]), \
             mock.patch.object(L, "trend", lambda s, tf: "نزولی"), \
             mock.patch.object(L, "send", lambda m: sent.append(m) or True), \
             mock.patch.object(L.time, "time", lambda: 100):
            L.follow(state); L.follow(state)
        self.assertEqual((len(sent), state["stats"]["held"], state["tracks"]), (1, 1, {}))
        self.assertIn("۴ساعته: خنثی ← نزولی", sent[0])

class Regressions(unittest.TestCase):
    def test_word_near_is_not_the_coin(self):
        now = time.strftime("%a, %d %b %Y %H:%M:%S +0000", time.gmtime())
        self.assertEqual(L.news_for("NEAR_USDT", [("Bitcoin trades near record", "u", now)], []), [])
        self.assertTrue(L.news_for("NEAR_USDT", [("NEAR jumps", "u", now)], []))

    def test_state_saved_after_crash(self):
        path = os.path.join(tempfile.mkdtemp(), "s.json")
        def boom(state):
            state["x"] = 1
            raise RuntimeError("network")
        with mock.patch.object(L, "STATE", path), mock.patch.object(L, "run", boom):
            self.assertRaises(RuntimeError, L.main)
        self.assertIn('"x": 1', open(path).read())

    def test_mexc_error_message(self):
        r = mock.Mock(json=lambda: {"success": False, "code": 510, "message": "too frequent"})
        with mock.patch.object(L, "get", lambda *a, **k: r), mock.patch.object(L.time, "sleep", lambda s: None):
            self.assertRaisesRegex(RuntimeError, "too frequent", L.mexc, "/x")

def zone(lo, hi, ok=True, score=80, families=None):
    return dict(lo=lo, hi=hi, mid=(lo + hi) / 2, ok=ok, score=score, grade="A", sources=["swing_day", "poc"],
                families=families or {"swing": 12, "volume": 12}, bounces=3, breaks=1, rate=0.7, base=0.5)

def support_setup(last):
    h1 = [bar(i * 3600, 103, 102, 102.5) for i in range(40)]
    h1[-3] = bar(37 * 3600, 102.5, 101.2, 101.4)
    h1[-2] = bar(38 * 3600, 101.5, 100.3, 100.6)
    h1[-1] = last
    flat = [bar(i, 103, 101, 102) for i in range(60)]
    return {"Min60": h1, "Hour4": flat, "Day1": flat}

GOOD = bar(39 * 3600, 101.6, 100.4, 101.4, o=100.6, v=2)
ZONES = [zone(100, 101), zone(110, 111)]

class Engine(unittest.TestCase):
    def test_bounce_and_break(self):
        up = [bar(0, 106, 104, 105), bar(1, 104, 100.5, 102), bar(2, 104, 102, 103.5)]
        self.assertEqual(E.tests_of(up, 100, 101, 2), [(2, True)])
        down = [bar(0, 106, 104, 105), bar(1, 104, 98, 98.5)]
        self.assertEqual(E.tests_of(down, 100, 101, 2), [(1, False)])

    def test_cluster_merges_close_levels(self):
        z = E.cluster([(100, "swing_day"), (100.4, "poc"), (105, "round")], 1.0)
        self.assertEqual((len(z), sorted(z[0]["families"])), (2, ["swing", "volume"]))

    def test_confirmed_long(self):
        s = E.signal(support_setup(GOOD), ZONES, "خنثی")
        self.assertEqual(s["side"], 1)
        self.assertTrue(s["stop"] < 100 < s["entry"] < s["target"] < 110)
        self.assertGreaterEqual(s["rr"], 1.5)

    def test_no_signal_without_confirmation(self):
        red = bar(39 * 3600, 101.6, 100.4, 101.2, o=101.5, v=2)
        quiet = dict(GOOD, v=0.5)
        for last in (red, quiet):
            self.assertIsNone(E.signal(support_setup(last), ZONES, "خنثی"))
        self.assertIsNone(E.signal(support_setup(GOOD), ZONES, "نزولی"))  # خلاف بیت‌کوین
        self.assertIsNone(E.signal(support_setup(GOOD), [zone(100, 101, ok=False), ZONES[1]], "خنثی"))
        self.assertIsNone(E.signal(support_setup(GOOD), [ZONES[0], zone(102, 103)], "خنثی"))  # هدف نزدیک

    def test_stop_counts_first(self):
        s = dict(side=1, entry=100, stop=99, target=102, opened=0)
        self.assertEqual(E.signal_result(s, [bar(1, 103, 98, 100)], 10), ("stop", 99))
        self.assertLess(E.r_multiple(s, 99, 0.0012), -1)

class Live(unittest.TestCase):
    def test_full_run_with_fake_exchange(self):
        rng = random.Random(5)
        now = int(time.time())
        def fake_candles(symbol, tf, bars=500, end=None):
            sec, p, out = L.SEC[tf], 100.0, []
            for i in range(bars):
                o, p = p, p * (1 + rng.gauss(0, 0.004))
                out.append(dict(t=now - (bars - i) * sec, o=o, h=max(o, p) * 1.003, l=min(o, p) * 0.997, c=p, v=1.0))
            return out
        def fake_mexc(path, **kw):
            if path.endswith("ticker"):
                return [{"symbol": "AAA_USDT", "amount24": 5e8}, {"symbol": "SILVER_USDT", "amount24": 9e8}]
            if "funding" in path:
                return {"fundingRate": 0}
            return {"bids": [[100 - i * 0.1, 5] for i in range(100)], "asks": [[100 + i * 0.1, 5] for i in range(100)]}
        sent = []
        state = {}
        sig = dict(side=1, entry=None, stop=None, target=None, rr=2.0, zone=zone(99, 100), sweep=True, vol=1.4,
                   at=now - 3700)
        def fake_signal(data, *a, **k):
            c = data["Min60"][-1]["c"]
            fake_candles.price = c
            return dict(sig, entry=c, stop=c * 0.98, target=c * 1.05)
        def candles_flat_price(symbol, tf, bars=500, end=None):
            cs = fake_candles(symbol, tf, bars, end)
            if tf == "Min60":  # کندل باز = قیمت کندل بسته‌ی قبلی
                cs[-1] = dict(cs[-1], t=now - 100, c=cs[-2]["c"])
                cs[-2] = dict(cs[-2], t=now - 3700)
            return cs
        with mock.patch.object(L, "candles", candles_flat_price), mock.patch.object(L, "mexc", fake_mexc), \
             mock.patch.object(L, "fetch_news", lambda: ([], [], True, False)), \
             mock.patch.object(L.E, "signal", fake_signal), \
             mock.patch.object(L, "send", lambda m: sent.append(m) or True), mock.patch.object(L.time, "sleep", lambda s: None):
            L.run(state); L.run(state)
        self.assertEqual(sum("سیگنال خرید" in m for m in sent), 1)
        self.assertEqual([s["symbol"] for s in state["signals"]], ["AAA_USDT"])
        s = state["signals"][0]
        hit = [bar(s["opened"] + 1, s["target"] * 1.01, s["entry"], s["target"])] * 2
        with mock.patch.object(L, "candles", lambda *a, **k: hit), mock.patch.object(L, "send", lambda m: sent.append(m) or True):
            L.follow_signals(state)
        self.assertEqual((state["signals"], state["signal_stats"]["win"]), ([], 1))
        self.assertIn("به هدف رسید", sent[-1])

class Backtest(unittest.TestCase):
    def test_future_does_not_change_past_trades(self):
        def make(hours):
            r, p, h1 = random.Random(2), 100.0, []
            for i in range(hours):
                o, p = p, p * (1 + r.gauss(0, 0.008))
                h1.append(dict(t=1_700_006_400 + i * 3600, o=o, h=max(o, p) * 1.004, l=min(o, p) * 0.996, c=p,
                               v=r.uniform(0.5, 2)))
            def agg(sec):
                out = {}
                for c in h1:
                    k = c["t"] - c["t"] % sec
                    if k in out:
                        x = out[k]
                        x.update(h=max(x["h"], c["h"]), l=min(x["l"], c["l"]), c=c["c"], v=x["v"] + c["v"])
                    else:
                        out[k] = dict(c, t=k)
                return list(out.values())
            return {"Min60": h1, "Hour4": agg(14400), "Day1": agg(86400), "Week1": agg(604800)}
        long, short = make(5000), make(4000)
        days_long, days_short = 150, 150 - 1000 / 24
        a = T.run_symbol(long, long["Hour4"], days_long)[1]
        b = T.run_symbol(short, short["Hour4"], days_short)[1]
        cutoff = short["Min60"][-1]["t"] - 5 * 86400
        self.assertEqual([x for x in a if x[0] < cutoff], [x for x in b if x[0] < cutoff])

if __name__ == "__main__":
    unittest.main()
