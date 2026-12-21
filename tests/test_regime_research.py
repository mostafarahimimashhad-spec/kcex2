import sys
import unittest
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import research_regime_discovery as r


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = ""

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, payload):
        self.payload = payload
        self.last_url = None
        self.last_params = None
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        self.last_url = url
        self.last_params = params
        return FakeResponse(self.payload)


class RegimeResearchTests(unittest.TestCase):
    def _raw(self, n=720, symbol_index=0):
        t = np.arange(n, dtype=np.int64) * r.BAR_SECONDS
        x = np.arange(n, dtype=float)
        close = 100.0 + symbol_index * 3 + x * (0.03 + symbol_index * 0.0001) + np.sin(x / (8 + symbol_index))
        open_ = close * (1.0 - 0.0005)
        high = np.maximum(open_, close) * 1.003
        low = np.minimum(open_, close) * 0.997
        volume = 1000 + (x % 37) * 11 + symbol_index
        return pd.DataFrame({"time": t, "open": open_, "high": high, "low": low, "close": close, "volume": volume})

    def test_api_uses_new_mexc_futures_domain_and_contract_symbol(self):
        times = [0, r.BAR_SECONDS]
        payload = {"success": True, "code": 0, "data": {
            "time": times, "open": [10, 11], "high": [12, 12], "low": [9, 10],
            "close": [11, 11.5], "vol": [100, 120],
        }}
        session = FakeSession(payload)
        client = r.MexcClient(session=session, request_delay=0)
        df = client.fetch_klines("BTCUSDT", 0, 2 * r.BAR_SECONDS)
        self.assertEqual(len(df), 2)
        self.assertEqual(session.last_url, "https://api.mexc.com/api/v1/contract/kline/BTC_USDT")
        self.assertEqual(session.last_params["interval"], "Hour4")

    def test_pagination_never_exceeds_documented_safe_chunk(self):
        class CountingClient(r.MexcClient):
            def __init__(self):
                super().__init__(request_delay=0)
                self.params_seen = []
            def _get_json(self, path, params=None):
                self.params_seen.append(params)
                ts = list(range(params["start"], params["end"] + 1, r.BAR_SECONDS))
                return {"data": {
                    "time": ts, "open": [10] * len(ts), "high": [11] * len(ts),
                    "low": [9] * len(ts), "close": [10] * len(ts), "vol": [100] * len(ts),
                }}
        c = CountingClient()
        c.fetch_klines("BTCUSDT", 0, 1901 * r.BAR_SECONDS)
        self.assertEqual(len(c.params_seen), 2)
        self.assertLessEqual((c.params_seen[0]["end"] - c.params_seen[0]["start"] + 1) // r.BAR_SECONDS + 1, 1801)

    def test_forward_label_uses_next_open_and_hth_close(self):
        n = 720
        idx = pd.Index(np.arange(n, dtype=np.int64) * r.BAR_SECONDS, name="time")
        symbols = r.DEFAULT_SYMBOLS.copy()
        raw = {s: self._raw(n, i) for i, s in enumerate(symbols)}
        panel = r.build_market_panel(raw, symbols, idx)
        t = 500
        expected_one = np.mean([
            np.log(raw[s].iloc[t + 6]["close"] / raw[s].iloc[t + 1]["open"])
            for s in symbols
        ])
        self.assertAlmostEqual(panel.iloc[t]["forward_market_logret_6"], expected_one, places=10)

    def test_missing_candle_invalidates_future_path_for_that_symbol(self):
        n = 720
        idx = pd.Index(np.arange(n, dtype=np.int64) * r.BAR_SECONDS, name="time")
        symbols = r.DEFAULT_SYMBOLS.copy()
        raw = {s: self._raw(n, i) for i, s in enumerate(symbols)}
        # Seven symbols now have a gap inside the forward window: only nine remain.
        for s in symbols[:7]:
            raw[s] = raw[s].copy()
            raw[s].loc[503, "close"] = np.nan
        panel = r.build_market_panel(raw, symbols, idx)
        # Data-quality validation later reindexes and keeps actual missing candles as NaN.
        # A missing future close cannot be used to calculate those symbols' horizon return.
        # Since 9 symbols remain, the cross-section remains eligible.
        self.assertTrue(np.isfinite(panel.iloc[500]["forward_market_logret_6"]))

    def test_features_do_not_change_when_only_future_candle_changes(self):
        raw = self._raw(720)
        idx = pd.Index(raw["time"].to_numpy(), name="time")
        base = r.build_symbol_features(raw, idx)
        altered = raw.copy()
        altered.loc[600, ["open", "high", "low", "close", "volume"]] *= 3
        changed = r.build_symbol_features(altered, idx)
        cols = [c for c in base.columns if not c.startswith("raw_")]
        pd.testing.assert_series_equal(base.loc[idx[400], cols], changed.loc[idx[400], cols], check_names=False)

    def test_purged_splits_do_not_cross_forward_horizon(self):
        h = 24
        split = r.chronological_indices(2000, h)
        train_end = int(2000 * 0.60)
        val_end = int(2000 * 0.80)
        self.assertLess(split["train"].max() + h, train_end)
        self.assertLess(split["validation"].max() + h, val_end)
        self.assertGreaterEqual(split["validation"].min(), train_end)
        self.assertGreaterEqual(split["test"].min(), val_end)

    def test_threshold_classification_is_three_state(self):
        x = pd.Series(np.linspace(-0.1, 0.1, 1000))
        threshold = r.class_threshold(x.iloc[:600], 0.60)
        states = r.classify_regime(x, threshold)
        self.assertIn("BEAR", set(states.dropna()))
        self.assertIn("RANGE", set(states.dropna()))
        self.assertIn("BULL", set(states.dropna()))

    def test_softmax_model_learns_simple_relationship(self):
        rng = np.random.default_rng(7)
        x = pd.DataFrame({"x1": rng.normal(size=1200), "x2": rng.normal(size=1200)})
        z = x["x1"].to_numpy()
        y = np.where(z > 0.45, 2, np.where(z < -0.45, 0, 1))
        model = r.SoftmaxModel(["x1", "x2"], epochs=1000).fit(x.iloc[:900], y[:900])
        p = model.predict_proba(x.iloc[900:])
        pred = p.argmax(axis=1)
        self.assertEqual(p.shape, (300, 3))
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertTrue(np.allclose(p.sum(axis=1), 1.0))
        self.assertGreater(np.mean(pred == y[900:]), 0.72)

    def test_block_bootstrap_is_reproducible(self):
        x = np.linspace(-1, 1, 500)
        a = r.block_bootstrap_mean_ci(x, block=20, reps=200, seed=5)
        b = r.block_bootstrap_mean_ci(x, block=20, reps=200, seed=5)
        self.assertEqual(a, b)
        self.assertLess(a[1], a[0])
        self.assertGreater(a[2], a[0])

    def test_end_to_end_pipeline_with_offline_synthetic_market(self):
        class SyntheticClient:
            def __init__(self, base_url=None, timeout=25, request_delay=0.12):
                pass
            def fetch_klines(self, symbol, start_s, end_exclusive_s, interval="Hour4", chunk_bars=1800):
                times = np.arange(start_s, end_exclusive_s, r.BAR_SECONDS, dtype=np.int64)
                x = np.arange(len(times), dtype=float)
                j = r.DEFAULT_SYMBOLS.index(symbol)
                regime = (x // 95) % 3
                drift = np.where(regime == 0, 0.0008, np.where(regime == 1, -0.00075, 0.00002))
                noise = 0.0023 * np.sin(x / (6.0 + j * 0.1)) + 0.0011 * np.cos(x / (15.0 + j * 0.2))
                logret = drift + noise + 0.00015 * np.sin(x / (23.0 + j))
                close = (100.0 + 2.0 * j) * np.exp(np.cumsum(logret))
                open_ = close / np.exp(logret)
                return pd.DataFrame({
                    "time": times, "open": open_, "high": np.maximum(open_, close) * 1.003,
                    "low": np.minimum(open_, close) * 0.997, "close": close,
                    "volume": 1000 + (x % 31) * 17 + j,
                })

        with tempfile.TemporaryDirectory() as tmp:
            args = types.SimpleNamespace(
                days=180, warmup_days=100, symbols_file=None, min_coverage=0.90,
                directional_quantile=0.60, l2=0.03, learning_rate=0.025,
                epochs=60, bootstrap_block=20, bootstrap_reps=100,
                request_delay=0.0, timeout=10, cache_dir=str(Path(tmp) / "cache"),
                out_dir=str(Path(tmp) / "out"), refresh=True,
            )
            with patch.object(r, "MexcClient", SyntheticClient):
                code = r.run_research(args)
            self.assertEqual(code, 0)
            out = Path(args.out_dir)
            for name in [
                "REPORT_FA.md", "data_quality.csv", "regime_validation_metrics.csv",
                "regime_model_metrics.csv", "regime_test_predictions.csv.gz",
                "regime_transition_matrices.csv", "latest_regime_snapshot.csv",
                "predicted_regime_return_summary.csv", "run_meta.json",
            ]:
                self.assertTrue((out / name).exists(), name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
