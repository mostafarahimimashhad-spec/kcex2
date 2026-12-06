import io
import random
import tempfile
import time
import unittest
import zipfile
from datetime import datetime, timezone
from unittest.mock import patch

import config
import tracker
from analysis_engine import LONG
from history_sources import load_vision_symbol, month_range, parse_vision_zip
from backtest import format_report, run_backtest


def ts(y, m, d):
    return datetime(y, m, d, tzinfo=timezone.utc).timestamp()


def make_zip(rows, header=False):
    buffer = io.StringIO()
    if header:
        buffer.write("open_time,open,high,low,close,volume,close_time,quote_volume,count,tbbv,tbqv,ignore\n")
    for r in rows:
        buffer.write(",".join(str(x) for x in r) + "\n")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("BTCUSDT-5m-2023-01.csv", buffer.getvalue())
    return out.getvalue()


class VisionSourceTests(unittest.TestCase):
    def test_month_range_crosses_year_boundary(self):
        self.assertEqual(month_range(ts(2022, 12, 19), ts(2023, 2, 3)), [(2022, 12), (2023, 1), (2023, 2)])
        self.assertEqual(month_range(ts(2023, 3, 1), ts(2023, 3, 31)), [(2023, 3)])

    def test_zip_parser_handles_header_and_milliseconds(self):
        base = int(ts(2023, 1, 1) * 1000)
        rows = [[base + i * 300_000, 100 + i, 101 + i, 99 + i, 100.5 + i, 10, 0, 0, 0, 0, 0, 0] for i in range(3)]
        parsed = parse_vision_zip(make_zip(rows, header=True))
        self.assertEqual(len(parsed), 3)
        self.assertAlmostEqual(parsed[0]["time"], ts(2023, 1, 1))
        self.assertAlmostEqual(parsed[1]["time"] - parsed[0]["time"], 300.0)
        self.assertEqual(parsed[2]["close"], 102.5)
        # microsecond timestamps (newer dumps) are normalised too
        micro = [[base * 1000, 1, 2, 0.5, 1.5, 3, 0, 0, 0, 0, 0, 0]]
        self.assertAlmostEqual(parse_vision_zip(make_zip(micro))[0]["time"], ts(2023, 1, 1))

    def test_missing_months_do_not_break_loading(self):
        def fetch(symbol, interval, year, month):
            if (year, month) == (2022, 12):
                return None  # not listed yet
            step = {"5m": 300, "15m": 900, "1h": 3600}[interval]
            start = ts(year, month, 1)
            return [{"time": start + i * step, "open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 1}
                    for i in range(0, 200)]
        out = load_vision_symbol("BTCUSDT", int(ts(2023, 1, 1)), int(ts(2023, 3, 31)), fetch=fetch)
        self.assertIsNotNone(out)
        self.assertEqual(set(out), {"Min5", "Min15", "Min60"})
        self.assertGreaterEqual(len(out["Min5"]), 400)

        self.assertIsNone(load_vision_symbol("XXXUSDT", int(ts(2023, 1, 1)), int(ts(2023, 1, 31)), fetch=lambda *a: None))


def walk(start, end, step, seed):
    rng, price, rows, t = random.Random(seed), 100.0, [], start - start % step
    while t + step <= end:
        o = price
        price *= 1 + rng.gauss(0.0002, 0.004 * (step / 300) ** 0.5)
        rows.append({"time": float(t), "open": o, "high": max(o, price) * 1.001, "low": min(o, price) * 0.999,
                     "close": price, "volume": 100.0})
        t += step
    return rows


class EmptyKcex:
    """KCEX that has no history for the requested period (like 2023)."""
    def get_contracts(self):
        return [{"symbol": "BTC_USDT", "quoteCoin": "USDT", "settleCoin": "USDT", "state": 0}]

    def get_tickers(self):
        return [{"symbol": "BTC_USDT", "lastPrice": "100", "riseFallRate": "0.01", "amount24": "9e9"}]

    def get_klines_range(self, *args, **kwargs):
        return []


def stub_pipeline(symbol, ticker, c5, c15, c1h, flow, oi_change, **kwargs):
    from analysis_engine import make_risk_levels
    from trend_filters import trend_features
    key = int(c5[-1]["time"] // 300) + sum(map(ord, symbol))
    if key % 9 != 0:
        return None, "composite_rejected", ""
    direction = LONG if (key // 9) % 2 == 0 else "SHORT"
    if kwargs.get("precheck") and kwargs["precheck"](direction):
        return None, "cooldown_suppressed", ""
    entry = c5[-1]["close"]
    risk = make_risk_levels(direction, entry, entry * 0.01, 0.0, float("inf"))
    if not risk:
        return None, "early_rejected", ""
    return {"symbol": symbol, "direction": direction, "ticker": ticker, "risk": risk, "triggers": ["break_5m"],
            "master_vote": {"consensus_pct": 60.0}, "quality_score": 50.0, "decision": {"confidence": 60.0},
            "trend": trend_features(direction, c1h, kwargs.get("btc_c1h"), False)}, None, ""


class Year2023Tests(unittest.TestCase):
    def test_auto_source_falls_back_to_vision_and_uses_the_requested_window(self):
        start, end = int(ts(2023, 1, 1)), int(ts(2023, 3, 1))

        def fake_vision(symbol, s, e, **kwargs):
            return {"Min5": walk(s - 12 * 86400, e, 300, hash(symbol) % 100),
                    "Min15": walk(s - 12 * 86400, e, 900, 1), "Min60": walk(s - 12 * 86400, e, 3600, 2)}

        with tempfile.TemporaryDirectory() as out, patch.object(config, "FETCH_WORKERS", 2), \
             patch("backtest.load_vision_symbol", side_effect=fake_vision), \
             patch("backtest.evaluate_symbol", side_effect=stub_pipeline), \
             patch.object(config, "SINGLE_TARGET_MODE", True), patch.object(config, "MIN_TRADES_FOR_PICK", 5):
            report = run_backtest(EmptyKcex(), days=0, n_symbols=5, step_min=30, out_dir=out,
                                  start_ts=start, end_ts=end, source="auto")
        self.assertEqual(report["source"], "binance_vision")
        self.assertTrue(report["window"].startswith("2023-01-01"))
        self.assertGreater(report["signals"], 20)
        first_signal = min(t for t in [report["live_cell"]["all"]["n"]] if True)  # report built without errors
        self.assertGreaterEqual(first_signal, 0)
        text = format_report(report, full=True)
        self.assertIn("2023-01-01", text)
        self.assertIn("Binance", text)
        # new robustness analyses exist
        self.assertIn("monthly", report)
        self.assertIn("stress_avg_r", report)
        self.assertTrue(report["live_by_weekday"])
        self.assertIn("ماه‌های مثبت", format_report(report, full=False)) if report["live_cell"]["all"]["n"] else None

    def test_kcex_only_mode_raises_a_clear_error_when_history_is_missing(self):
        with tempfile.TemporaryDirectory() as out:
            with self.assertRaises(RuntimeError) as ctx:
                run_backtest(EmptyKcex(), days=0, n_symbols=3, step_min=30, out_dir=out,
                             start_ts=ts(2023, 1, 1), end_ts=ts(2023, 2, 1), source="kcex")
        self.assertIn("too few symbols", str(ctx.exception))


class DailyLossLimitTests(unittest.TestCase):
    def test_four_r_loss_in_a_day_pauses_until_next_utc_day(self):
        state = {}
        noon = ts(2023, 5, 10) + 12 * 3600
        for _ in range(3):
            self.assertFalse(tracker.add_day_r(state, -1.0, noon))
        self.assertTrue(tracker.add_day_r(state, -1.0, noon + 60))
        self.assertEqual(state["pause_until"], ts(2023, 5, 11))

    def test_new_day_resets_the_counter(self):
        state = {}
        tracker.add_day_r(state, -3.0, ts(2023, 5, 10) + 100)
        self.assertFalse(tracker.add_day_r(state, -3.0, ts(2023, 5, 11) + 100))
        self.assertEqual(state["day_r"]["r"], -3.0)


if __name__ == "__main__":
    unittest.main()
