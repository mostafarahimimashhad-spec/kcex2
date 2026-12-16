from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bot
import config
import evaluation_log
import signal_log
import state_manager


class ReverseOutputTests(unittest.TestCase):
    def test_long_analysis_becomes_short_output_with_mirrored_levels(self):
        item = {
            "direction": "LONG",
            "entry_type": "MARKET",
            "ticker": {"last_price": 100.0},
            "risk": {"entry": 100.0, "sl": 98.0, "tp1": 103.0, "tp2": 105.0, "risk_pct": 2.0},
            "consensus": {"direction": "LONG", "master_score": 77.0},
            "master_vote": {"direction": "LONG", "consensus_pct": 77.0},
            "support": {"agree_pct": 72.0, "oppose_pct": 28.0, "active": 10},
        }
        original = bot.reverse_final_signal_output(item)
        self.assertEqual(original, "LONG")
        self.assertEqual(item["direction"], "SHORT")
        self.assertEqual(item["consensus"]["direction"], "SHORT")
        self.assertEqual(item["analysis_direction"], "LONG")
        self.assertEqual(item["risk"]["entry"], 100.0)
        self.assertEqual(item["risk"]["sl"], 102.0)
        self.assertEqual(item["risk"]["tp1"], 97.0)
        self.assertEqual(item["risk"]["tp2"], 95.0)
        self.assertEqual(item["support"]["agree_pct"], 28.0)
        self.assertEqual(item["support"]["oppose_pct"], 72.0)

    def test_limit_entry_is_reflected_around_market_price(self):
        item = {
            "direction": "LONG", "entry_type": "LIMIT",
            "ticker": {"last_price": 100.0},
            "risk": {"entry": 99.0, "sl": 97.0, "tp1": 102.0},
            "consensus": {"direction": "LONG"},
        }
        bot.reverse_final_signal_output(item)
        self.assertEqual(item["direction"], "SHORT")
        self.assertEqual(item["risk"]["entry"], 101.0)
        self.assertEqual(item["risk"]["sl"], 103.0)
        self.assertEqual(item["risk"]["tp1"], 98.0)

    def test_short_analysis_becomes_long_output(self):
        item = {
            "direction": "SHORT", "entry_type": "MARKET",
            "ticker": {"last_price": 100.0},
            "risk": {"entry": 100.0, "sl": 102.0, "tp1": 97.0},
            "consensus": {"direction": "SHORT"},
        }
        bot.reverse_final_signal_output(item)
        self.assertEqual(item["direction"], "LONG")
        self.assertEqual(item["risk"]["sl"], 98.0)
        self.assertEqual(item["risk"]["tp1"], 103.0)


class LevelEntryTests(unittest.TestCase):
    def _long_item(self, price=100.0):
        return {
            "direction": "LONG", "entry_type": "MARKET",
            "ticker": {"last_price": price},
            "metrics": {"atr": 1.0, "recent_support": 97.0, "recent_resistance": 104.0},
            "risk": {"entry": price, "sl": price - 2.0, "tp1": price + 2.0,
                     "tp2": price + 3.6, "tp3": price + 5.2, "risk_pct": 2.0,
                     "structure_level": 97.0, "opposing_level": 104.0},
            "consensus": {"direction": "LONG"},
        }

    def test_short_output_enters_limit_on_resistance(self):
        item = self._long_item()
        bot.reverse_final_signal_output(item)
        self.assertEqual(item["direction"], "SHORT")
        self.assertEqual(item["entry_type"], "LIMIT")
        entry = item["risk"]["entry"]
        self.assertAlmostEqual(entry, 104.0 - config.LEVEL_ENTRY_BUFFER_ATR * 1.0, places=6)
        self.assertEqual(item["risk"]["entry_level_kind"], "RESISTANCE")
        self.assertAlmostEqual(item["risk"]["sl"], entry + 2.0, places=6)
        self.assertAlmostEqual(item["risk"]["tp1"], entry - 2.0, places=6)
        self.assertAlmostEqual(item["risk"]["tp2"], entry - 3.6, places=6)
        self.assertAlmostEqual(item["risk"]["tp3"], entry - 5.2, places=6)

    def test_long_output_enters_limit_on_support(self):
        item = self._long_item()
        item["direction"] = "SHORT"
        item["risk"] = {"entry": 100.0, "sl": 102.0, "tp1": 98.0, "tp2": 96.4, "tp3": 94.8,
                        "risk_pct": 2.0, "structure_level": 104.0, "opposing_level": 97.0}
        bot.reverse_final_signal_output(item)
        self.assertEqual(item["direction"], "LONG")
        self.assertEqual(item["entry_type"], "LIMIT")
        self.assertAlmostEqual(item["risk"]["entry"], 97.0 + config.LEVEL_ENTRY_BUFFER_ATR, places=6)
        self.assertEqual(item["risk"]["entry_level_kind"], "SUPPORT")
        self.assertLess(item["risk"]["sl"], item["risk"]["entry"])
        self.assertGreater(item["risk"]["tp3"], item["risk"]["tp2"])

    def test_price_already_on_level_stays_market(self):
        item = self._long_item(price=103.98)
        item["metrics"]["recent_resistance"] = 104.0
        bot.reverse_final_signal_output(item)
        self.assertEqual(item["entry_type"], "MARKET")
        self.assertAlmostEqual(item["risk"]["entry"], 103.98, places=6)

    def test_missing_tp2_tp3_are_filled_from_r_ladder(self):
        item = self._long_item()
        item["risk"].pop("tp2")
        item["risk"].pop("tp3")
        bot.reverse_final_signal_output(item)
        entry = item["risk"]["entry"]
        for index, multiple in enumerate(config.TP_R_MULTIPLIERS, start=1):
            if index == 1:
                continue
            self.assertAlmostEqual(item["risk"][f"tp{index}"], entry - 2.0 * multiple, places=6)

    def test_level_entry_can_be_disabled(self):
        item = self._long_item()
        with patch.object(config, "LEVEL_ENTRY_ENABLED", False):
            bot.reverse_final_signal_output(item)
        self.assertEqual(item["entry_type"], "MARKET")
        self.assertEqual(item["risk"]["entry"], 100.0)

    def test_signal_message_names_the_level(self):
        item = self._long_item()
        bot.reverse_final_signal_output(item)
        text = bot.build_signal_message("TESTUSDT", item["ticker"], item["consensus"], item["metrics"],
                                        item["risk"], entry_type=item["entry_type"])
        self.assertIn("مقاومت", text)
        self.assertIn("TP3", text)


class SignalMemoryResetTests(unittest.TestCase):
    def test_legacy_signal_memory_and_journals_clear_once(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            state_path = root / "state.json"
            signal_path = root / "signals_log.csv"
            votes_path = root / "indicator_votes.csv"
            state_path.write_text(json.dumps({
                "signals": {"ABCUSDT:LONG": 123.0},
                "tracked_signals": {"old": {"symbol": "ABCUSDT", "status": "open"}},
                "open_interest": {"ABCUSDT": 999},
                "sl_lock": {"ABCUSDT": 9999999999},
                "pause_until": 9999999999,
                "last_scan_at": 9999999999,
            }), encoding="utf-8")
            signal_path.write_text("id,symbol,direction\nold,ABCUSDT,LONG\n", encoding="utf-8")
            votes_path.write_text("evaluation_id,symbol,direction\nold,ABCUSDT,LONG\n", encoding="utf-8")

            with patch.object(config, "STATE_FILE", str(state_path)), \
                 patch.object(config, "SIGNAL_LOG_FILE", str(signal_path)), \
                 patch.object(evaluation_log, "DEFAULT_PATH", str(votes_path)):
                state = state_manager.load_state()
                self.assertEqual(state["signals"], {})
                self.assertEqual(state["tracked_signals"], {})
                self.assertEqual(state["open_interest"], {})
                self.assertEqual(state["sl_lock"], {})
                self.assertEqual(state["pause_until"], 0.0)
                self.assertEqual(state["last_scan_at"], 0.0)
                self.assertEqual(state["signal_memory_reset_version"], state_manager.SIGNAL_MEMORY_RESET_VERSION)
                self.assertEqual(len(signal_log.read_rows(str(signal_path))), 0)
                with votes_path.open(encoding="utf-8-sig", newline="") as handle:
                    self.assertEqual(list(csv.DictReader(handle)), [])

                # New data written after migration must survive later loads.
                signal_log.add_open({"id": "new", "symbol": "XYZUSDT", "direction": "SHORT"})
                state_again = state_manager.load_state()
                self.assertEqual(len(signal_log.read_rows(str(signal_path))), 1)
                self.assertEqual(state_again["signal_memory_reset_version"], state_manager.SIGNAL_MEMORY_RESET_VERSION)


if __name__ == "__main__":
    unittest.main()
