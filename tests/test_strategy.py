import math, unittest
import config
from strategy import analyze, trend, zones, pivots, LONG, SHORT


def make(n, step_sec, base, drift, amp, period, last_close=None):
    rows = []
    for i in range(n):
        mid = base + drift * i + amp * math.sin(i / period)
        o = mid - 0.1 * amp * math.cos(i / period)
        c = mid + 0.1 * amp * math.cos(i / period)
        rows.append({"time": i * step_sec, "open": o, "close": c,
                     "high": max(o, c) + 0.3, "low": min(o, c) - 0.3, "volume": 100.0})
    return rows


class T(unittest.TestCase):
    def test_trend(self):
        up = make(80, 3600, 100, 0.5, 0.5, 5)
        dn = make(80, 3600, 100, -0.5, 0.5, 5)
        self.assertEqual(trend(up), 1)
        self.assertEqual(trend(dn), -1)

    def test_zones_have_pivots(self):
        h = make(200, 3600, 100, 0.0, 3, 6)
        self.assertTrue(pivots(h, "high"))
        self.assertTrue(zones(h, make(120, 14400, 100, 0, 3, 6), 0.5))

    def test_analyze_invariants(self):
        found = 0
        for drift in (0.2, 0.4, -0.2, -0.4):
            for amp in (2, 3, 5):
                for off in range(0, 40, 3):
                    c1 = make(200 + off, 3600, 100, drift, amp, 5)
                    c4 = make(120, 14400, 100, drift * 4, amp * 2, 5)
                    c15 = make(120, 900, c1[-1]["close"], 0, 0.3, 4)
                    setup, reason = analyze(c15, c1, c4)
                    self.assertTrue(setup is not None or reason)
                    if setup:
                        found += 1
                        s = 1 if setup["direction"] == LONG else -1
                        self.assertGreater((setup["tp"] - setup["entry"]) * s, 0)
                        self.assertGreater((setup["entry"] - setup["sl"]) * s, 0)
                        self.assertGreaterEqual(setup["rr"], config.MIN_RR)
        print("signals found in synthetic grid:", found)

    def test_short_data(self):
        self.assertEqual(analyze([], [], [])[1], "no_data")


if __name__ == "__main__":
    unittest.main()
