from pathlib import Path
import py_compile
import unittest

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = ("bot.py", "config.py", "kcex_client.py", "analysis_engine.py", "telegram_sender.py", "state_manager.py", "professional_engine.py", "external_flow.py", "scripts/persist_github_state.py", "pipeline.py", "tracker.py", "signal_log.py", "backtest.py")

class ProjectSmokeTests(unittest.TestCase):
    def test_required_project_files_exist_and_compile(self):
        for name in REQUIRED_FILES:
            path = ROOT / name
            self.assertTrue(path.is_file(), f"Missing required file: {name}")
            py_compile.compile(str(path), doraise=True)

    def test_single_scanner_workflow_runs_every_ten_minutes(self):
        workflow = (ROOT / ".github/workflows/main.yml").read_text(encoding="utf-8")
        self.assertIn('cron: "*/10 * * * *"', workflow)
        self.assertIn('python -u bot.py', workflow)
        # The old 70% override must not shadow config.py defaults any more.
        self.assertNotIn('MIN_CONSENSUS_PCT: "70"', workflow)
        self.assertIn('continue-on-error: true', workflow)
        self.assertFalse((ROOT / ".github/workflows/tracker.yml").exists())
        self.assertFalse((ROOT / "trade_tracker.py").exists())
        self.assertFalse((ROOT / "discovery_engine.py").exists())
        self.assertFalse((ROOT / "worker.py").exists())

if __name__ == "__main__":
    unittest.main()
