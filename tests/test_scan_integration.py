import math
import os
import tempfile
import time
import unittest
from unittest.mock import patch

import config
from analysis_engine import make_risk_levels
from bot import run_scan


def candles(count, interval, base=100.0, slope=0.018):
    rows = []
    previous = base
    for i in range(count):
        close = base + slope * i + math.sin(i / 6.0) * 0.30 + math.sin(i / 15.0) * 0.12
        open_price = previous - math.sin(i / 4.0) * 0.025
        rows.append({
            "time": float(i * interval),
            "open": open_price,
            "high": max(open_price, close) + 0.16,
            "low": min(open_price, close) - 0.16,
            "close": close,
            "volume": 100.0 + (i % 8) * 4.0 + (40.0 if i == count - 1 else 0.0),
        })
        previous = close
    return rows


class FakeKcexClient:
    def __init__(self):
        self.series = {
            "Min5": candles(220, 300),
            "Min15": candles(220, 900),
            "Min60": candles(220, 3600),
        }
        self.requested_symbols = set()

    def get_contracts(self):
        return [
            {"symbol": "BTC_USDT", "quoteCoin": "USDT", "settleCoin": "USDT", "state": 0},
            {"symbol": "ETH_USDT", "quoteCoin": "USDT", "settleCoin": "USDT", "state": 0},
        ]

    def get_tickers(self):
        return [
            {"symbol": "BTC_USDT", "lastPrice": "104.0", "riseFallRate": "0.01",
             "amount24": "5000000", "fundingRate": "0.0001", "holdVol": "1000",
             "bid1": "103.9", "ask1": "104.1", "bid1Vol": "10", "ask1Vol": "8"},
            {"symbol": "ETH_USDT", "lastPrice": "3000", "riseFallRate": "0.02", "amount24": "9000000"},
        ]

    def get_klines(self, symbol, interval, limit):
        self.requested_symbols.add(symbol)
        return self.series[interval]

    def get_orderbook(self, symbol, limit=20):
        return None

    def get_recent_trades(self, symbol):
        return None


def fake_early_entry(direction, c5, c15, atr_value, support, resistance, live_price=None):
    entry = float(c5[-1]["close"])
    stop_distance = max(float(atr_value) * 1.2, entry * 0.01)
    target_distance = stop_distance * config.TARGET_RR
    risk = {"entry": entry, "sl": entry - stop_distance if direction == "LONG" else entry + stop_distance,
            "tp1": entry + target_distance if direction == "LONG" else entry - target_distance,
            "tp2": entry + target_distance if direction == "LONG" else entry - target_distance,
            "tp3": entry + target_distance if direction == "LONG" else entry - target_distance,
            "risk_pct": stop_distance / entry * 100.0, "stop_atr": stop_distance / atr_value,
            "structure_level": support, "opposing_level": resistance, "tp1_room_r": 5.0}
    return {"direction": direction, "entry": entry, "risk": risk,
            "triggers": ["break_5m"], "created_at": time.time()}


class ScanIntegrationTests(unittest.TestCase):
    def test_full_scan_path_is_read_only_and_saves_state_without_runtime_errors(self):
        state = {
            "open_interest": {}, "signals": {},
        }
        sent = []
        log_path = os.path.join(tempfile.mkdtemp(), "signals_log.csv")
        with (
            patch.object(config, "SIGNAL_LOG_FILE", log_path),
            patch.object(config, "MIN_STOP_PCT", 0.1),
            patch.object(config, "MIN_QUALITY_SCORE", 0.0),
            patch.object(config, "MAX_COST_RISK_RATIO", 10.0),
            patch("bot.load_state", return_value=state),
            patch("bot.save_state", side_effect=lambda value: None),
            patch("bot.send_message", side_effect=sent.append),
            patch("bot.get_market_intelligence", return_value={"items": [], "fear_greed": None, "headline_count": 0, "feed_count": 0, "source_errors": []}),
            patch("bot.time.sleep", return_value=None),
            patch.object(config, "NATIVE_FLOW_MAX_SYMBOLS_PER_SCAN", 0),
            patch.object(config, "EXTERNAL_FLOW_ENABLED", False),
            patch.object(config, "MAX_SIGNALS_PER_SCAN", 1),
            patch.object(config, "MIN_24H_TURNOVER_USDT", 1_000_000.0),
            patch.object(config, "MIN_TP1_ROOM_R", 0.85),
            patch("pipeline.make_early_entry", side_effect=fake_early_entry),
            patch("pipeline.indicator_vote_gate", return_value=(True, [], {"indicator_support_pct": 60.0})),
            patch("pipeline.professional_confluence_gate", return_value=(True, [], {"professional_coverage_pct": 70.0})),
            patch("pipeline.structural_direction_gate", return_value=(True, [], {"swing_sequence_aligned": 1.0, "support_resistance_aligned": 1.0})),
        ):
            fake_client = FakeKcexClient()
            analyzed, sent_count, errors = run_scan(fake_client)

        self.assertEqual(fake_client.requested_symbols, {"BTC_USDT"})
        self.assertEqual(analyzed, 1)
        self.assertEqual(errors, 0)
        self.assertEqual(sent_count, len(sent))
        self.assertTrue(all(isinstance(message, str) for message in sent))
        self.assertTrue(all(len(message) <= 4096 for message in sent))
        self.assertTrue(sent, "a signal must be sent")
        self.assertIn("مبنای تحلیل: ۱H", sent[0])
        self.assertIn("هدف سود", sent[0])
        self.assertNotIn("آماده‌باش", sent[0])
        self.assertNotIn("پولبک", sent[0])
        self.assertNotIn("TP2", sent[0])
        self.assertNotIn("TP3", sent[0])
        self.assertLessEqual(len(sent), 4)
        self.assertEqual(len(state["tracked_signals"]), len(sent))
        import signal_log
        rows = signal_log.read_rows(log_path)
        self.assertEqual(len(rows), len(sent))
        self.assertEqual(rows[0]["result"], "")
        self.assertEqual(rows[0]["direction"], "LONG")
        self.assertTrue(all(r["status"] == "open" for r in state["tracked_signals"].values()))
        self.assertIn("رأی نهایی وزنی", sent[0])
        self.assertNotIn("امتیاز فنی ترکیبی", sent[0])
        self.assertNotIn("پوشش موتور حرفه‌ای", sent[0])
        self.assertFalse(any(key in state for key in ("radar_watchlist", "discovery_signals", "pending_setups")))


if __name__ == "__main__":
    unittest.main()
