import os, sys, tempfile, time, unittest
from unittest import mock
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import level_alert as L

def bar(t, h, l, c): return dict(t=t, h=h, l=l, c=c, v=1)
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
    def test_far_monthly_level_is_not_reached(self):
        # ATR ماهانه بزرگ است؛ سطحی که ۵٪ دورتر است نباید «رسید» اعلام شود
        cs = [bar(i, 130, 70, 100) for i in range(40)]
        cs[20] = bar(20, 135, 70, 100)
        with mock.patch.object(L, "candles", lambda *a: cs), mock.patch.object(L, "levels", lambda *a: [(105.0, 5)]):
            self.assertEqual(L.scan_tf("X", "Month1", 100, (99.8, 100.2), 1.0, 100), [])
            self.assertTrue(L.scan_tf("X", "Month1", 104.8, (104, 105), 1.0, 104)[0]["touched"])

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

if __name__ == "__main__":
    unittest.main()
