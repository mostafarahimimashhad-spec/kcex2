import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from state_manager import get_oi_change, load_state, mark_signal_sent, save_state, signal_is_on_cooldown, _merge_state

class StateManagerTests(unittest.TestCase):
    def test_load_state_removes_legacy_radar_and_tracker_data(self):
        legacy = {
            "open_interest": {"BTCUSDT": 123.0},
            "signals": {"BTCUSDT:LONG": 12345.0},
            "tracked_signals": [{"id": "old-1"}],
            "radar_watchlist": {"BTCUSDT:LONG": {}},
            "discovery_signals": {"BTCUSDT:SHORT": 1},
            "custom_legacy_field": {"keep": True},
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.json"
            path.write_text(json.dumps(legacy), encoding="utf-8")
            with patch.object(config, "STATE_FILE", str(path)):
                loaded = load_state()
                self.assertEqual(loaded["tracked_signals"], {})  # legacy list is reset
                self.assertNotIn("radar_watchlist", loaded)
                self.assertNotIn("discovery_signals", loaded)
                self.assertEqual(loaded["custom_legacy_field"], {"keep": True})
                save_state(loaded)
                persisted = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(persisted["tracked_signals"], {})
                self.assertNotIn("radar_watchlist", persisted)
                self.assertNotIn("discovery_signals", persisted)

    def test_oi_history_and_signal_cooldown_work(self):
        now = time.time()
        state = {"open_interest": {"BTC_USDT": 100.0}, "signals": {"BTC_USDT:LONG": now - 60}}
        with patch.object(config, "SIGNAL_COOLDOWN_MINUTES", 120):
            self.assertAlmostEqual(get_oi_change(state, "BTCUSDT", 110.0), 10.0)
            self.assertTrue(signal_is_on_cooldown(state, "BTCUSDT", "LONG"))
            mark_signal_sent(state, "ETHUSDT", "SHORT")
            self.assertTrue(signal_is_on_cooldown(state, "ETHUSDT", "SHORT"))

    def test_cooldown_normalizes_symbol_separators_and_direction_aliases(self):
        now = time.time()
        state = {"signals": {"UNITREE_USDT:SELL": now - 30}}
        with patch.object(config, "SIGNAL_COOLDOWN_MINUTES", 180):
            self.assertTrue(signal_is_on_cooldown(state, "UNITREEUSDT", "SHORT"))
            mark_signal_sent(state, "UNITREE_USDT", "SELL")
            self.assertTrue(signal_is_on_cooldown(state, "UNITREEUSDT", "SHORT"))

    def test_old_schema_is_upgraded_and_pending_setups_dropped(self):
        legacy = {
            "schema_version": 2,
            "open_interest": {"BTCUSDT": 123.0},
            "signals": {"BTCUSDT:LONG": time.time()},
            "pending_setups": {"BTCUSDT": {"direction": "LONG"}},
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.json"
            path.write_text(json.dumps(legacy), encoding="utf-8")
            with patch.object(config, "STATE_FILE", str(path)):
                loaded = load_state()
                self.assertEqual(loaded["open_interest"], {"BTCUSDT": 123.0})
                self.assertNotIn("pending_setups", loaded)
                self.assertEqual(loaded["schema_version"], 3)
                save_state(loaded)
                persisted = json.loads(path.read_text(encoding="utf-8"))
                self.assertNotIn("pending_setups", persisted)

    def test_closed_tracked_signal_is_never_resurrected_by_stale_remote(self):
        remote = {"tracked_signals": {"A": {"status": "open", "rev": 100.0, "tp_hit": 0}}}
        scanned = {"tracked_signals": {"A": {"status": "closed", "rev": 90.0, "result": "SL"},
                                       "B": {"status": "open", "rev": 5.0}}}
        merged = _merge_state(remote, scanned)
        self.assertEqual(merged["tracked_signals"]["A"]["status"], "closed")
        self.assertIn("B", merged["tracked_signals"])

    def test_newer_open_progress_wins_and_stats_take_max(self):
        merged = _merge_state(
            {"tracked_signals": {"A": {"status": "open", "rev": 1.0, "tp_hit": 0}}, "stats": {"tp1": 2}},
            {"tracked_signals": {"A": {"status": "open", "rev": 2.0, "tp_hit": 1}}, "stats": {"tp1": 3, "sl": 1}},
        )
        self.assertEqual(merged["tracked_signals"]["A"]["tp_hit"], 1)
        self.assertEqual(merged["stats"], {"tp1": 3, "sl": 1})

    def test_merge_preserves_oi_and_latest_signal_timestamp_only(self):
        merged = _merge_state(
            {"schema_version": 3, "open_interest": {"BTC": 100}, "signals": {"BTC:LONG": 10}, "tracked_signals": [1]},
            {"schema_version": 2, "open_interest": {"ETH": 200}, "signals": {"BTC:LONG": 20}, "radar_watchlist": {"x": 1}},
        )
        self.assertEqual(merged["open_interest"], {"BTC": 100, "ETH": 200})
        self.assertEqual(merged["signals"]["BTC:LONG"], 20)
        self.assertEqual(merged["tracked_signals"], {})
        self.assertNotIn("radar_watchlist", merged)

if __name__ == "__main__":
    unittest.main()
