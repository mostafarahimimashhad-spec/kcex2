"""Smoke/regression tests for the current KCEX support/resistance bot."""
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bot
import config


class BotSmokeTests(unittest.TestCase):
    def test_load_state_creates_expected_default_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "state.json")
            with patch.object(bot, "STATE_FILE", target):
                state = bot.load_state()
        self.assertEqual(state, {"signals": {}, "last_sent": {}})

    def test_load_state_repairs_missing_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "state.json")
            with open(target, "w", encoding="utf-8") as f:
                f.write('{"signals": {"BTCUSDT": {"status": "ACTIVE"}}}')
            with patch.object(bot, "STATE_FILE", target):
                state = bot.load_state()
        self.assertIn("BTCUSDT", state["signals"])
        self.assertEqual(state["last_sent"], {})

    def test_build_message_contains_entry_stop_and_single_target(self):
        setup = {
            "direction": "LONG", "kind": "EARLY", "entry": 100.0,
            "sl": 98.0, "tp": 104.0, "rr": 2.0, "risk_pct": 2.0,
            "level": 99.0, "level_score": 4, "target_level": 105.0,
            "trend_1h": 1, "trend_4h": 1, "price": 100.0,
        }
        message = bot.build_message("BTCUSDT", setup)
        self.assertIn("BTCUSDT", message)
        self.assertIn("100", message)
        self.assertIn("98", message)
        self.assertIn("104", message)
        self.assertIn("💰 هدف", message)

    def test_config_has_kcex_hosts_and_positive_scan_limits(self):
        self.assertTrue(config.API_BASES)
        self.assertTrue(all(host.startswith("https://") for host in config.API_BASES))
        self.assertGreater(config.MAX_SYMBOLS, 0)
        self.assertGreater(config.WORKERS, 0)
        self.assertGreater(config.SCAN_DEADLINE_SECONDS, 0)


if __name__ == "__main__":
    unittest.main()
