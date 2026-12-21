#!/usr/bin/env python3
"""MEXC 4h market-regime discovery and forward-state prediction research.

This is a research-only program. It does not create live trading signals or place orders.
All predictors use information available at the close of timestamp t. Forward labels
enter at the next candle open and exit at the close of the h-th future candle.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

VERSION = "1.0.0"
BAR_SECONDS = 4 * 60 * 60
BAR_INTERVAL = "Hour4"
DEFAULT_BASE_URL = "https://api.mexc.com"
DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "ZECUSDT", "SOLUSDT", "XRPUSDT", "PEPEUSDT",
    "HYPEUSDT", "SUIUSDT", "DOGEUSDT", "TAOUSDT", "NEARUSDT", "WLDUSDT",
    "LINKUSDT", "LTCUSDT", "ENAUSDT", "QNTUSDT",
]
CLASS_ORDER = ["BEAR", "RANGE", "BULL"]
CLASS_TO_INT = {name: i for i, name in enumerate(CLASS_ORDER)}

FEATURES = [
    "btc_ret_6_pct", "btc_ret_24_pct", "btc_ret_42_pct",
    "btc_ema50_gap_pct", "btc_ema200_gap_pct", "btc_ema50_slope6_pct",
    "btc_rv6_pct", "btc_rv24_pct", "btc_rv_ratio_6_24", "btc_atr14_pct",
    "btc_adx14", "breadth_ema50_pct", "breadth_ema200_pct",
    "breadth_ret6_pct", "breadth_ret24_pct", "median_ret6_pct",
    "median_ret24_pct", "median_ret42_pct", "dispersion_ret24_pct",
    "median_rv24_pct", "median_adx14", "median_volume_z24",
    "alt_vs_btc_ret24_pct", "avg_alt_corr_btc42", "breadth_ema50_change6_pct",
]
BTC_ONLY_FEATURES = [
    "btc_ret_6_pct", "btc_ret_24_pct", "btc_ret_42_pct",
    "btc_ema50_gap_pct", "btc_ema200_gap_pct", "btc_ema50_slope6_pct",
    "btc_rv6_pct", "btc_rv24_pct", "btc_rv_ratio_6_24", "btc_atr14_pct", "btc_adx14",
]


class ResearchError(RuntimeError):
    pass


def utc_now_floor_bar() -> int:
    now = int(time.time())
    return (now // BAR_SECONDS) * BAR_SECONDS


def parse_symbols(path: Optional[str]) -> List[str]:
    if not path:
        return DEFAULT_SYMBOLS.copy()
    p = Path(path)
    if not p.exists():
        raise ResearchError(f"Symbols file not found: {p}")
    values = [line.strip().upper() for line in p.read_text(encoding="utf-8").splitlines()]
    symbols = [x for x in values if x and not x.startswith("#")]
    if len(symbols) != len(set(symbols)):
        raise ResearchError("Duplicate symbols in symbols file")
    if "BTCUSDT" not in symbols:
        raise ResearchError("BTCUSDT is required as the benchmark symbol")
    if len(symbols) < 8:
        raise ResearchError("At least 8 symbols are required for cross-sectional research")
    return symbols


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        status=5,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": f"MEXC-Regime-Research/{VERSION}"})
    return session


@dataclass
class MexcClient:
    base_url: str = DEFAULT_BASE_URL
    timeout: int = 25
    request_delay: float = 0.12
    session: requests.Session = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self.session = self.session or make_session()
        self._last_request = 0.0

    def _get_json(self, path: str, params: Optional[dict] = None) -> dict:
        wait = self.request_delay - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        url = f"{self.base_url}{path}"
        response = self.session.get(url, params=params or {}, timeout=self.timeout)
        self._last_request = time.monotonic()
        if response.status_code >= 400:
            snippet = response.text[:400].replace("\n", " ")
            raise ResearchError(f"MEXC HTTP {response.status_code} {url}: {snippet}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise ResearchError(f"MEXC returned non-JSON response for {url}") from exc
        if not isinstance(payload, dict) or payload.get("success") is False:
            raise ResearchError(f"MEXC API rejected {url}: {str(payload)[:500]}")
        code = payload.get("code")
        if code not in (None, 0, 200, "0", "200"):
            raise ResearchError(f"MEXC API code={code} for {url}: {str(payload)[:400]}")
        if not isinstance(payload.get("data"), dict):
            raise ResearchError(f"Unexpected MEXC response shape for {url}")
        return payload

    @staticmethod
    def _symbol_contract(symbol: str) -> str:
        if symbol.endswith("USDT"):
            return f"{symbol[:-4]}_USDT"
        raise ResearchError(f"Unsupported symbol format: {symbol}")

    def fetch_klines(
        self, symbol: str, start_s: int, end_exclusive_s: int,
        interval: str = BAR_INTERVAL, chunk_bars: int = 1800,
    ) -> pd.DataFrame:
        """Fetch [start, end) using <=1800 bars per request (API cap is 2000)."""
        contract = self._symbol_contract(symbol)
        path = f"/api/v1/contract/kline/{contract}"
        step = BAR_SECONDS if interval == "Hour4" else None
        if step is None:
            raise ResearchError(f"Unsupported interval for this research: {interval}")
        rows: List[pd.DataFrame] = []
        cursor = (start_s // step) * step
        last_start = ((end_exclusive_s - 1) // step) * step
        while cursor <= last_start:
            chunk_end_exclusive = min(last_start + step, cursor + chunk_bars * step)
            # API start/end are Unix seconds; end is inclusive in the documented contract.
            params = {"interval": interval, "start": cursor, "end": chunk_end_exclusive - 1}
            payload = self._get_json(path, params)
            data = payload["data"]
            arrays = {k: data.get(k) for k in ("time", "open", "high", "low", "close", "vol")}
            if any(not isinstance(v, list) for v in arrays.values()):
                raise ResearchError(f"Missing kline arrays for {symbol}: {list(data.keys())}")
            lengths = {len(v) for v in arrays.values()}
            if len(lengths) != 1:
                raise ResearchError(f"MEXC kline array length mismatch for {symbol}: {lengths}")
            if arrays["time"]:
                frame = pd.DataFrame({
                    "time": pd.to_numeric(arrays["time"], errors="coerce"),
                    "open": pd.to_numeric(arrays["open"], errors="coerce"),
                    "high": pd.to_numeric(arrays["high"], errors="coerce"),
                    "low": pd.to_numeric(arrays["low"], errors="coerce"),
                    "close": pd.to_numeric(arrays["close"], errors="coerce"),
                    "volume": pd.to_numeric(arrays["vol"], errors="coerce"),
                })
                rows.append(frame)
            cursor = chunk_end_exclusive
        if not rows:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
        result = pd.concat(rows, ignore_index=True)
        result = result.dropna().drop_duplicates(subset=["time"], keep="last")
        result["time"] = result["time"].astype("int64")
        result = result.sort_values("time").reset_index(drop=True)
        result = result[(result["time"] >= start_s) & (result["time"] < end_exclusive_s)]
        # Invalid OHLC is rejected instead of silently repaired.
        valid = (
            (result["open"] > 0) & (result["high"] > 0) & (result["low"] > 0) &
            (result["close"] > 0) & (result["volume"] >= 0) &
            (result["high"] >= result[["open", "close", "low"]].max(axis=1)) &
            (result["low"] <= result[["open", "close", "high"]].min(axis=1))
        )
        result = result.loc[valid].copy()
        return result


def load_symbol_data(
    client: MexcClient, symbol: str, start_s: int, end_exclusive_s: int,
    cache_dir: Path, refresh: bool = False,
) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{symbol}_{start_s}_{end_exclusive_s}_4h.csv.gz"
    if path.exists() and not refresh:
        try:
            return pd.read_csv(path, compression="gzip")
        except Exception:
            path.unlink(missing_ok=True)
    df = client.fetch_klines(symbol, start_s, end_exclusive_s)
    if not df.empty:
        df.to_csv(path, index=False, compression="gzip")
    return df


def safe_pct(numer: pd.Series, denom: pd.Series) -> pd.Series:
    return (numer / denom.replace(0, np.nan) - 1.0) * 100.0


def calc_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr.replace(0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def build_symbol_features(raw: pd.DataFrame, full_index: pd.Index) -> pd.DataFrame:
    d = raw.set_index("time").reindex(full_index).copy()
    for c in ["open", "high", "low", "close", "volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # No forward fill: a missing candle stays missing and breaks dependent observations.
    close = d["close"]
    logret = np.log(close / close.shift(1))
    out = pd.DataFrame(index=full_index)
    for n in (1, 3, 6, 12, 24, 42, 120):
        out[f"ret_{n}_pct"] = (close / close.shift(n) - 1.0) * 100.0
    for span in (20, 50, 200):
        ema = close.ewm(span=span, adjust=False, min_periods=span).mean()
        out[f"ema{span}_gap_pct"] = safe_pct(close, ema)
        if span == 50:
            out["ema50_slope6_pct"] = safe_pct(ema, ema.shift(6))
    for n in (6, 24, 42):
        out[f"rv{n}_pct"] = logret.rolling(n, min_periods=n).std(ddof=0) * math.sqrt(n) * 100.0
    out["rv_ratio_6_24"] = out["rv6_pct"] / out["rv24_pct"].replace(0, np.nan)
    prev_close = close.shift(1)
    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - prev_close).abs(),
        (d["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    out["atr14_pct"] = atr / close * 100.0
    out["adx14"] = calc_adx(d["high"], d["low"], close, 14)
    vmean = d["volume"].rolling(24, min_periods=24).mean()
    vstd = d["volume"].rolling(24, min_periods=24).std(ddof=0)
    out["volume_z24"] = (d["volume"] - vmean) / vstd.replace(0, np.nan)
    out["volume_ratio_6_24"] = d["volume"].rolling(6, min_periods=6).mean() / vmean.replace(0, np.nan)
    candle_range = (d["high"] - d["low"]).replace(0, np.nan)
    out["upper_wick_ratio"] = (d["high"] - d[["open", "close"]].max(axis=1)) / candle_range
    out["lower_wick_ratio"] = (d[["open", "close"]].min(axis=1) - d["low"]) / candle_range
    out["close_location"] = (close - d["low"]) / candle_range
    prev_high = d["high"].shift(1).rolling(20, min_periods=20).max()
    prev_low = d["low"].shift(1).rolling(20, min_periods=20).min()
    out["dist_prev20_high_pct"] = safe_pct(close, prev_high)
    out["dist_prev20_low_pct"] = safe_pct(close, prev_low)
    out["positive_bar_share12"] = (logret > 0).astype(float).rolling(12, min_periods=12).mean()
    out["positive_bar_share24"] = (logret > 0).astype(float).rolling(24, min_periods=24).mean()
    # Raw fields are preserved for precise next-open/forward-close labels.
    for c in ["open", "high", "low", "close", "volume"]:
        out[f"raw_{c}"] = d[c]
    out["logret_1"] = logret
    return out


def build_market_panel(raw_by_symbol: Dict[str, pd.DataFrame], symbols: Sequence[str], full_index: pd.Index) -> pd.DataFrame:
    feats = {s: build_symbol_features(raw_by_symbol[s], full_index) for s in symbols}
    # One row per timestamp, not one row per coin: this avoids pretending 16 highly
    # correlated coins are 16 independent observations of the market regime.
    panel = pd.DataFrame(index=full_index)
    matrices: Dict[str, pd.DataFrame] = {}
    for field in ["ret_6_pct", "ret_24_pct", "ret_42_pct", "ema50_gap_pct", "ema200_gap_pct",
                  "rv24_pct", "adx14", "volume_z24", "ema50_slope6_pct", "rv6_pct", "rv_ratio_6_24", "atr14_pct"]:
        matrices[field] = pd.DataFrame({s: feats[s][field] for s in symbols}, index=full_index)
    close_mat = pd.DataFrame({s: feats[s]["raw_close"] for s in symbols}, index=full_index)
    logret_mat = pd.DataFrame({s: feats[s]["logret_1"] for s in symbols}, index=full_index)
    ema50_gap = matrices["ema50_gap_pct"]
    ema200_gap = matrices["ema200_gap_pct"]
    ret6 = matrices["ret_6_pct"]
    ret24 = matrices["ret_24_pct"]
    ret42 = matrices["ret_42_pct"]

    btc = feats["BTCUSDT"]
    btc_map = {
        "btc_ret_6_pct": "ret_6_pct", "btc_ret_24_pct": "ret_24_pct", "btc_ret_42_pct": "ret_42_pct",
        "btc_ema50_gap_pct": "ema50_gap_pct", "btc_ema200_gap_pct": "ema200_gap_pct",
        "btc_ema50_slope6_pct": "ema50_slope6_pct", "btc_rv6_pct": "rv6_pct",
        "btc_rv24_pct": "rv24_pct", "btc_rv_ratio_6_24": "rv_ratio_6_24",
        "btc_atr14_pct": "atr14_pct", "btc_adx14": "adx14",
    }
    for target, source in btc_map.items():
        panel[target] = btc[source]

    def row_mean(mat: pd.DataFrame) -> pd.Series:
        return mat.mean(axis=1, skipna=True).where(mat.notna().sum(axis=1) >= 8)

    def row_median(mat: pd.DataFrame) -> pd.Series:
        return mat.median(axis=1, skipna=True).where(mat.notna().sum(axis=1) >= 8)

    panel["breadth_ema50_pct"] = (ema50_gap > 0).where(ema50_gap.notna()).mean(axis=1) * 100.0
    panel.loc[ema50_gap.notna().sum(axis=1) < 8, "breadth_ema50_pct"] = np.nan
    panel["breadth_ema200_pct"] = (ema200_gap > 0).where(ema200_gap.notna()).mean(axis=1) * 100.0
    panel.loc[ema200_gap.notna().sum(axis=1) < 8, "breadth_ema200_pct"] = np.nan
    panel["breadth_ret6_pct"] = (ret6 > 0).where(ret6.notna()).mean(axis=1) * 100.0
    panel.loc[ret6.notna().sum(axis=1) < 8, "breadth_ret6_pct"] = np.nan
    panel["breadth_ret24_pct"] = (ret24 > 0).where(ret24.notna()).mean(axis=1) * 100.0
    panel.loc[ret24.notna().sum(axis=1) < 8, "breadth_ret24_pct"] = np.nan
    panel["median_ret6_pct"] = row_median(ret6)
    panel["median_ret24_pct"] = row_median(ret24)
    panel["median_ret42_pct"] = row_median(ret42)
    panel["dispersion_ret24_pct"] = ret24.std(axis=1, ddof=0).where(ret24.notna().sum(axis=1) >= 8)
    panel["median_rv24_pct"] = row_median(matrices["rv24_pct"])
    panel["median_adx14"] = row_median(matrices["adx14"])
    panel["median_volume_z24"] = row_median(matrices["volume_z24"])
    alt_symbols = [s for s in symbols if s != "BTCUSDT"]
    panel["alt_vs_btc_ret24_pct"] = row_median(ret24[alt_symbols]) - panel["btc_ret_24_pct"]
    panel["breadth_ema50_change6_pct"] = panel["breadth_ema50_pct"] - panel["breadth_ema50_pct"].shift(6)

    btc_lr = logret_mat["BTCUSDT"]
    corrs = []
    for s in alt_symbols:
        corrs.append(logret_mat[s].rolling(42, min_periods=34).corr(btc_lr))
    corr_mat = pd.concat(corrs, axis=1)
    panel["avg_alt_corr_btc42"] = corr_mat.mean(axis=1).where(corr_mat.notna().sum(axis=1) >= 5)

    # Equal-weight synthetic market return uses only contemporaneous observed returns.
    panel["market_logret_1"] = logret_mat.mean(axis=1).where(logret_mat.notna().sum(axis=1) >= 8)
    for h in (6, 12, 24):
        panel[f"market_past_logret_{h}"] = panel["market_logret_1"].rolling(h, min_periods=h).sum()

    # Forward target: enter at the next 4h candle open, exit at close of the h-th
    # future candle. No target is computed across missing or non-contiguous bars.
    forward_returns: Dict[int, pd.Series] = {}
    for h in (6, 12, 24):
        per_symbol = {}
        for s in symbols:
            future_close = feats[s]["raw_close"].shift(-h)
            next_open = feats[s]["raw_open"].shift(-1)
            # Check every bar in the holding path exists; a price gap invalidates the target.
            valid_path = feats[s]["raw_close"].notna().astype(int).rolling(h, min_periods=h).sum().shift(-h) == h
            # Index t needs t+1 ... t+h inclusive to be present.
            forward_log = np.log(future_close / next_open)
            forward_log = forward_log.where(valid_path)
            per_symbol[s] = forward_log
        fmat = pd.DataFrame(per_symbol, index=full_index)
        forward_returns[h] = fmat.mean(axis=1).where(fmat.notna().sum(axis=1) >= 8)
        panel[f"forward_market_logret_{h}"] = forward_returns[h]
        panel[f"forward_market_ret_bps_{h}"] = np.expm1(forward_returns[h]) * 10000.0
    panel["market_symbols_now"] = logret_mat.notna().sum(axis=1)
    panel["market_symbols_forward_24"] = pd.DataFrame({s: feats[s]["raw_close"].shift(-24) for s in symbols}, index=full_index).notna().sum(axis=1)
    panel.index.name = "time"
    return panel


def chronological_indices(n: int, horizon: int) -> Dict[str, np.ndarray]:
    train_end = int(math.floor(n * 0.60))
    val_end = int(math.floor(n * 0.80))
    # Purge the last h samples of each segment because their outcome window crosses
    # into the next chronological segment.
    train = np.arange(0, max(0, train_end - horizon), dtype=int)
    validation = np.arange(train_end, max(train_end, val_end - horizon), dtype=int)
    test = np.arange(val_end, max(val_end, n - horizon), dtype=int)
    return {"train": train, "validation": validation, "test": test,
            "train_boundary": np.array([train_end]), "validation_boundary": np.array([val_end])}


def class_threshold(values: pd.Series, q: float = 0.60) -> float:
    clean = values.dropna().abs().to_numpy(dtype=float)
    if len(clean) < 100:
        raise ResearchError(f"Too few training outcomes to set regime threshold: {len(clean)}")
    threshold = float(np.quantile(clean, q))
    return max(threshold, 1e-6)


def classify_regime(values: pd.Series, threshold: float) -> pd.Series:
    result = pd.Series("RANGE", index=values.index, dtype="object")
    result.loc[values > threshold] = "BULL"
    result.loc[values < -threshold] = "BEAR"
    result.loc[values.isna()] = np.nan
    return result


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -40, 40))
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


@dataclass
class SoftmaxModel:
    feature_names: Sequence[str]
    l2: float = 0.03
    learning_rate: float = 0.025
    epochs: int = 1400
    medians: Optional[np.ndarray] = None
    means: Optional[np.ndarray] = None
    scales: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None
    train_prior: Optional[np.ndarray] = None

    def _prepare_fit(self, x: pd.DataFrame) -> np.ndarray:
        arr = x.loc[:, self.feature_names].to_numpy(dtype=float)
        medians = np.zeros(arr.shape[1], dtype=float)
        for j in range(arr.shape[1]):
            finite = arr[np.isfinite(arr[:, j]), j]
            medians[j] = float(np.median(finite)) if len(finite) else 0.0
        arr = np.where(np.isfinite(arr), arr, medians)
        means = arr.mean(axis=0)
        scales = arr.std(axis=0)
        scales = np.where(scales < 1e-8, 1.0, scales)
        self.medians, self.means, self.scales = medians, means, scales
        return np.clip((arr - means) / scales, -8.0, 8.0)

    def _prepare_predict(self, x: pd.DataFrame) -> np.ndarray:
        if self.medians is None or self.means is None or self.scales is None:
            raise ResearchError("Model is not fitted")
        arr = x.loc[:, self.feature_names].to_numpy(dtype=float)
        arr = np.where(np.isfinite(arr), arr, self.medians)
        return np.clip((arr - self.means) / self.scales, -8.0, 8.0)

    def fit(self, x: pd.DataFrame, y: Sequence[int]) -> "SoftmaxModel":
        y_arr = np.asarray(y, dtype=int)
        if len(y_arr) < 100 or set(np.unique(y_arr)) != {0, 1, 2}:
            raise ResearchError(f"Insufficient/class-incomplete training labels: n={len(y_arr)}, classes={np.unique(y_arr)}")
        xs = self._prepare_fit(x)
        design = np.column_stack([np.ones(len(xs)), xs])
        y_onehot = np.eye(3)[y_arr]
        counts = np.bincount(y_arr, minlength=3)
        self.train_prior = counts / counts.sum()
        w = np.zeros((design.shape[1], 3), dtype=float)
        m = np.zeros_like(w)
        v = np.zeros_like(w)
        beta1, beta2 = 0.9, 0.999
        n = len(y_arr)
        for epoch in range(1, self.epochs + 1):
            probs = _softmax(design @ w)
            grad = design.T @ (probs - y_onehot) / n
            grad[1:] += self.l2 * w[1:]
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * (grad * grad)
            mhat = m / (1 - beta1 ** epoch)
            vhat = v / (1 - beta2 ** epoch)
            w -= self.learning_rate * mhat / (np.sqrt(vhat) + 1e-8)
            if epoch % 200 == 0:
                if not np.all(np.isfinite(w)):
                    raise ResearchError("Model training diverged")
        self.weights = w
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        if self.weights is None:
            raise ResearchError("Model is not fitted")
        xs = self._prepare_predict(x)
        design = np.column_stack([np.ones(len(xs)), xs])
        return _softmax(design @ self.weights)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scores = []
    for c in range(3):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(scores))


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n = len(y_true)
    recalls = []
    per_class = {}
    for i, name in enumerate(CLASS_ORDER):
        tp = int(np.sum((y_true == i) & (y_pred == i)))
        fp = int(np.sum((y_true != i) & (y_pred == i)))
        fn = int(np.sum((y_true == i) & (y_pred != i)))
        support = int(np.sum(y_true == i))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else 0.0
        recalls.append(recall if support else np.nan)
        per_class[name] = {"support": support, "precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
    clipped = np.clip(probs, 1e-9, 1 - 1e-9)
    logloss = -np.log(clipped[np.arange(n), y_true]).mean() if n else np.nan
    onehot = np.eye(3)[y_true]
    brier = np.mean(np.sum((probs - onehot) ** 2, axis=1)) if n else np.nan
    valid_recalls = [r for r in recalls if np.isfinite(r)]
    return {
        "n": n,
        "accuracy": float(np.mean(y_true == y_pred)) if n else np.nan,
        "balanced_accuracy": float(np.mean(valid_recalls)) if valid_recalls else np.nan,
        "macro_f1": macro_f1(y_true, y_pred) if n else np.nan,
        "log_loss": float(logloss),
        "brier": float(brier),
        "per_class": per_class,
    }


def transition_metrics(current: np.ndarray, actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual_changed = actual != current
    predicted_changed = predicted != current
    tp = int(np.sum(actual_changed & predicted_changed))
    fp = int(np.sum(~actual_changed & predicted_changed))
    fn = int(np.sum(actual_changed & ~predicted_changed))
    tn = int(np.sum(~actual_changed & ~predicted_changed))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "actual_transition_rate_pct": float(actual_changed.mean() * 100),
        "predicted_transition_rate_pct": float(predicted_changed.mean() * 100),
        "transition_precision": precision,
        "transition_recall": recall,
        "transition_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "transition_accuracy": float(np.mean(actual_changed == predicted_changed)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def block_bootstrap_mean_ci(values: np.ndarray, block: int = 42, reps: int = 2000, seed: int = 20261221) -> Tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < block * 2:
        return float(np.mean(values)) if len(values) else np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    n = len(values)
    n_blocks = int(math.ceil(n / block))
    means = np.empty(reps, dtype=float)
    for r in range(reps):
        starts = rng.integers(0, n, size=n_blocks)
        sample = np.concatenate([values[(s + np.arange(block)) % n] for s in starts])[:n]
        means[r] = sample.mean()
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _decode_label(arr: np.ndarray) -> List[str]:
    return [CLASS_ORDER[int(x)] for x in arr]


def make_report(meta: dict, data_quality: pd.DataFrame, summary: pd.DataFrame, report_path: Path) -> None:
    lines = [
        "# گزارش موتور کشف رژیم بازار و پیش‌بینی تغییر جهت MEXC",
        "",
        f"- نسخه: `{VERSION}`",
        f"- بازه آزمون: `{meta['test_start_utc']}` تا `{meta['as_of_utc']}`",
        f"- تایم‌فریم: `4h`؛ افق پیش‌بینی: `24h, 48h, 96h`",
        f"- منبع: `{meta['base_url']}`",
        f"- نمادهای ثابت تحقیق: {len(meta['symbols_requested'])}؛ نمادهای قابل استفاده: {len(meta['symbols_used'])}",
        "- واحد نمونه: یک ردیف برای هر زمان ۴ساعته؛ نه یک ردیف مستقل برای هر ارز.",
        "- ورود برچسب آینده: Open کندل بعدی؛ خروج: Close کندل افق مشخص.",
        "- مدل: رگرسیون لجستیک چندکلاسه با استانداردسازی/جایگزینی داده فقط از Train.",
        "- این پروژه تحقیقاتی است و سیگنال زنده یا سفارش معاملاتی تولید نمی‌کند.",
        "",
        "## کنترل داده",
        "",
        data_quality.to_markdown(index=False) if not data_quality.empty else "داده‌ای دریافت نشد.",
        "",
        "## عملکرد آزمون دست‌نخورده",
        "",
    ]
    if summary.empty:
        lines.append("مدل قابل ارزیابی ساخته نشد؛ جزئیات در data_errors.csv و run_meta.json است.")
    else:
        cols = ["horizon_hours", "model", "n_test", "accuracy", "balanced_accuracy", "macro_f1", "log_loss", "brier", "transition_f1", "accuracy_delta_vs_persistence", "delta_accuracy_ci_low", "delta_accuracy_ci_high", "status"]
        present = [c for c in cols if c in summary.columns]
        display = summary[present].copy()
        for c in ["accuracy", "balanced_accuracy", "macro_f1", "transition_f1", "accuracy_delta_vs_persistence"]:
            if c in display:
                display[c] = (display[c] * 100).round(2)
        lines.append(display.to_markdown(index=False))
        lines.extend([
            "",
            "## تفسیر",
            "",
            "- `FULL_MODEL` باید از هر دو خط پایه Persistence و BTC_ONLY بهتر باشد؛ فقط بهترشدن Accuracy کافی نیست.",
            "- بازه اطمینان اختلاف Accuracy با Persistence با Bootstrap بلوکی ۴۲ کندلی (۷ روز) محاسبه می‌شود.",
            "- وضعیت `RESEARCH_ONLY` به معنی اثبات مزیت یا آمادگی معامله نیست.",
            "- برچسب‌های BULL/BEAR/RANGE با آستانه‌ای تعریف شده‌اند که فقط از خروجی‌های Train محاسبه می‌شود.",
            "- اگر اختلاف Test مثبت ولی فاصله اطمینان شامل صفر باشد، شواهد قطعی محسوب نمی‌شود.",
        ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def run_research(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("regime")
    symbols = parse_symbols(args.symbols_file)
    if args.days < 180 or args.warmup_days < 80:
        raise ResearchError("days must be >=180 and warmup-days >=80 for 4h regime analysis")
    if args.min_coverage < 0.5 or args.min_coverage > 1:
        raise ResearchError("min-coverage must be between 0.5 and 1.0")
    as_of = utc_now_floor_bar()
    test_start = as_of - args.days * 86400
    fetch_start = test_start - args.warmup_days * 86400
    fetch_start = (fetch_start // BAR_SECONDS) * BAR_SECONDS
    base_url = os.getenv("MEXC_FUTURES_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    client = MexcClient(base_url=base_url, timeout=args.timeout, request_delay=args.request_delay)
    logger.info("source=MEXC Futures; base_url=%s; symbols=%d; days=%d; interval=%s", base_url, len(symbols), args.days, BAR_INTERVAL)
    logger.info("test_start=%s fetch_start=%s as_of=%s", pd.to_datetime(test_start, unit="s", utc=True), pd.to_datetime(fetch_start, unit="s", utc=True), pd.to_datetime(as_of, unit="s", utc=True))

    raw_by_symbol: Dict[str, pd.DataFrame] = {}
    errors: List[dict] = []
    quality_rows: List[dict] = []
    expected_test_bars = int(args.days * 86400 / BAR_SECONDS)
    full_index = pd.Index(np.arange(fetch_start, as_of, BAR_SECONDS), name="time")
    for i, symbol in enumerate(symbols, 1):
        logger.info("[DATA %d/%d] %s", i, len(symbols), symbol)
        try:
            raw = load_symbol_data(client, symbol, fetch_start, as_of, cache_dir, refresh=args.refresh)
            if raw.empty:
                raise ResearchError("No candles returned")
            raw_by_symbol[symbol] = raw
            test = raw[(raw["time"] >= test_start) & (raw["time"] < as_of)]
            expected_times = set(np.arange((test_start // BAR_SECONDS) * BAR_SECONDS, as_of, BAR_SECONDS).tolist())
            actual_times = set(test["time"].astype(int).tolist())
            missing = len(expected_times - actual_times)
            coverage = len(expected_times & actual_times) / max(1, len(expected_times))
            gaps = np.diff(np.sort(test["time"].to_numpy(dtype=np.int64)))
            max_gap_bars = int(gaps.max() // BAR_SECONDS) if len(gaps) else 0
            quality_rows.append({
                "symbol": symbol, "test_bars": len(test), "expected_bars": expected_test_bars,
                "coverage_pct": round(coverage * 100, 3), "missing_bars": missing,
                "max_gap_bars": max(0, max_gap_bars - 1),
                "first_bar_utc": pd.to_datetime(raw["time"].min(), unit="s", utc=True).isoformat(),
                "last_bar_utc": pd.to_datetime(raw["time"].max(), unit="s", utc=True).isoformat(),
                "status": "ELIGIBLE" if coverage >= args.min_coverage else "LOW_COVERAGE",
            })
            logger.info("[DATA OK] %s bars=%d coverage=%.2f%% missing=%d", symbol, len(test), coverage * 100, missing)
        except Exception as exc:
            logger.exception("[DATA ERROR] %s", symbol)
            errors.append({"symbol": symbol, "error": str(exc)})
            quality_rows.append({"symbol": symbol, "test_bars": 0, "expected_bars": expected_test_bars,
                                 "coverage_pct": 0.0, "missing_bars": expected_test_bars,
                                 "max_gap_bars": None, "first_bar_utc": None, "last_bar_utc": None,
                                 "status": "DOWNLOAD_FAILED"})

    quality = pd.DataFrame(quality_rows)
    quality.to_csv(out_dir / "data_quality.csv", index=False)
    pd.DataFrame(errors, columns=["symbol", "error"]).to_csv(out_dir / "data_errors.csv", index=False)
    eligible = [r["symbol"] for r in quality_rows if r["status"] == "ELIGIBLE" and r["symbol"] in raw_by_symbol]
    if "BTCUSDT" not in eligible:
        raise ResearchError("BTCUSDT is unavailable or below minimum coverage; see data_quality.csv/data_errors.csv")
    if len(eligible) < 8:
        raise ResearchError(f"Only {len(eligible)} eligible symbols; at least 8 are required")

    logger.info("[FEATURES] building equal-weight market panel from %d eligible symbols", len(eligible))
    panel = build_market_panel(raw_by_symbol, eligible, full_index)
    # Only use the selected study period after warm-up; initial warm-up is feature-only.
    panel = panel.loc[panel.index >= test_start].copy()
    panel.index = panel.index.astype("int64")
    panel.to_csv(out_dir / "market_regime_panel.csv.gz", compression="gzip")

    summary_rows: List[dict] = []
    validation_rows: List[dict] = []
    prediction_frames: List[pd.DataFrame] = []
    transition_frames: List[pd.DataFrame] = []
    coefficient_rows: List[dict] = []
    threshold_rows: List[dict] = []
    feature_importance_rows: List[dict] = []
    snapshot_rows: List[dict] = []

    for h in (6, 12, 24):
        fwd_col = f"forward_market_logret_{h}"
        past_col = f"market_past_logret_{h}"
        split = chronological_indices(len(panel), h)
        train_idx = split["train"]
        val_idx = split["validation"]
        test_idx = split["test"]
        # Remove samples with unavailable outcome/features before fitting. Boundaries remain chronological.
        # Predictors may contain isolated gaps: they are imputed using Train medians.
        # Only missing forward outcomes/current-state labels remove a sample.
        target_valid = np.isfinite(panel[[fwd_col, past_col]].to_numpy(dtype=float)).all(axis=1)
        feature_coverage = np.isfinite(panel[FEATURES].to_numpy(dtype=float)).mean(axis=1)
        valid = target_valid & (feature_coverage >= 0.70)
        train_idx = train_idx[valid[train_idx]]
        val_idx = val_idx[valid[val_idx]]
        test_idx = test_idx[valid[test_idx]]
        if len(train_idx) < 300 or len(val_idx) < 100 or len(test_idx) < 100:
            logger.warning("[SKIP] horizon=%dh insufficient samples train=%d val=%d test=%d", h * 4, len(train_idx), len(val_idx), len(test_idx))
            continue
        y_threshold = class_threshold(panel.iloc[train_idx][fwd_col], args.directional_quantile)
        current_threshold = class_threshold(panel.iloc[train_idx][past_col], args.directional_quantile)
        y_series = classify_regime(panel[fwd_col], y_threshold)
        current_series = classify_regime(panel[past_col], current_threshold)
        y_all = y_series.map(CLASS_TO_INT)
        current_all = current_series.map(CLASS_TO_INT)
        # Current state and forward state must be available; purge/feature filtering applies.
        label_valid = y_all.notna().to_numpy() & current_all.notna().to_numpy()
        train_idx = train_idx[label_valid[train_idx]]
        val_idx = val_idx[label_valid[val_idx]]
        test_idx = test_idx[label_valid[test_idx]]
        if len(train_idx) < 300 or len(val_idx) < 100 or len(test_idx) < 100 or len(set(y_all.iloc[train_idx].astype(int))) < 3:
            logger.warning("[SKIP] horizon=%dh incomplete classes/samples after labels", h * 4)
            continue
        train_end_position = int(math.floor(len(panel) * 0.60))
        validation_end_position = int(math.floor(len(panel) * 0.80))
        threshold_rows.append({"horizon_bars": h, "horizon_hours": h * 4,
                               "future_abs_return_threshold_pct": y_threshold * 100,
                               "current_abs_return_threshold_pct": current_threshold * 100,
                               "directional_quantile_from_train": args.directional_quantile,
                               "train_n": len(train_idx), "validation_n": len(val_idx), "test_n": len(test_idx),
                               "train_boundary_utc": pd.to_datetime(int(panel.index[train_end_position]), unit="s", utc=True).isoformat(),
                               "validation_boundary_utc": pd.to_datetime(int(panel.index[validation_end_position]), unit="s", utc=True).isoformat(),
                               "test_first_sample_utc": pd.to_datetime(int(panel.index[test_idx[0]]), unit="s", utc=True).isoformat(),
                               "test_last_sample_utc": pd.to_datetime(int(panel.index[test_idx[-1]]), unit="s", utc=True).isoformat()})
        X = panel[FEATURES]
        y_train = y_all.iloc[train_idx].astype(int).to_numpy()
        y_val = y_all.iloc[val_idx].astype(int).to_numpy()
        y_test = y_all.iloc[test_idx].astype(int).to_numpy()
        current_test = current_all.iloc[test_idx].astype(int).to_numpy()
        test_time = panel.index.to_numpy(dtype=np.int64)[test_idx]
        model_specs = [("FULL_MODEL", FEATURES), ("BTC_ONLY", BTC_ONLY_FEATURES)]
        model_test_predictions: Dict[str, np.ndarray] = {}
        model_test_probs: Dict[str, np.ndarray] = {}
        for model_name, feature_set in model_specs:
            model = SoftmaxModel(feature_names=feature_set, l2=args.l2, learning_rate=args.learning_rate, epochs=args.epochs)
            model.fit(panel.iloc[train_idx], y_train)
            val_probs = model.predict_proba(panel.iloc[val_idx])
            val_pred = val_probs.argmax(axis=1)
            val_metrics = classification_metrics(y_val, val_pred, val_probs)
            val_current = current_all.iloc[val_idx].astype(int).to_numpy()
            val_transition = transition_metrics(val_current, y_val, val_pred)
            validation_rows.append({
                "horizon_bars": h, "horizon_hours": h * 4, "model": model_name,
                "n_validation": len(val_idx), "accuracy": val_metrics["accuracy"],
                "balanced_accuracy": val_metrics["balanced_accuracy"], "macro_f1": val_metrics["macro_f1"],
                "log_loss": val_metrics["log_loss"], "brier": val_metrics["brier"],
                "transition_f1": val_transition["transition_f1"],
                "actual_transition_rate_pct": val_transition["actual_transition_rate_pct"],
            })
            test_probs = model.predict_proba(panel.iloc[test_idx])
            test_pred = test_probs.argmax(axis=1)
            model_test_predictions[model_name] = test_pred
            model_test_probs[model_name] = test_probs
            metrics = classification_metrics(y_test, test_pred, test_probs)
            trans = transition_metrics(current_test, y_test, test_pred)
            out = {
                "horizon_bars": h, "horizon_hours": h * 4, "model": model_name,
                "n_train": len(train_idx), "n_validation": len(val_idx), "n_test": len(test_idx),
                "future_abs_return_threshold_pct": y_threshold * 100,
                "current_abs_return_threshold_pct": current_threshold * 100,
                "accuracy": metrics["accuracy"], "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"], "log_loss": metrics["log_loss"], "brier": metrics["brier"],
                "transition_f1": trans["transition_f1"], "transition_precision": trans["transition_precision"],
                "transition_recall": trans["transition_recall"], "actual_transition_rate_pct": trans["actual_transition_rate_pct"],
                "predicted_transition_rate_pct": trans["predicted_transition_rate_pct"],
                "class_bear_n": metrics["per_class"]["BEAR"]["support"],
                "class_range_n": metrics["per_class"]["RANGE"]["support"],
                "class_bull_n": metrics["per_class"]["BULL"]["support"],
                "bear_precision": metrics["per_class"]["BEAR"]["precision"],
                "bear_recall": metrics["per_class"]["BEAR"]["recall"],
                "range_precision": metrics["per_class"]["RANGE"]["precision"],
                "range_recall": metrics["per_class"]["RANGE"]["recall"],
                "bull_precision": metrics["per_class"]["BULL"]["precision"],
                "bull_recall": metrics["per_class"]["BULL"]["recall"],
            }
            summary_rows.append(out)
            pred_df = pd.DataFrame({
                "time": test_time,
                "time_utc": pd.to_datetime(test_time, unit="s", utc=True).astype(str),
                "horizon_hours": h * 4, "model": model_name,
                "current_regime": _decode_label(current_test),
                "actual_future_regime": _decode_label(y_test),
                "predicted_future_regime": _decode_label(test_pred),
                "p_bear": test_probs[:, 0], "p_range": test_probs[:, 1], "p_bull": test_probs[:, 2],
                "future_market_return_bps": panel.iloc[test_idx][f"forward_market_ret_bps_{h}"].to_numpy(),
                "regime_changed_actual": (y_test != current_test),
                "regime_changed_predicted": (test_pred != current_test),
            })
            prediction_frames.append(pred_df)
            trans_df = pd.crosstab(
                pd.Series(_decode_label(y_test), name="actual_future_regime"),
                pd.Series(_decode_label(test_pred), name="predicted_future_regime"),
                dropna=False,
            ).reindex(index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0).reset_index()
            trans_df.insert(0, "model", model_name)
            trans_df.insert(0, "horizon_hours", h * 4)
            transition_frames.append(trans_df)
            # Coefficients and rank are descriptive only, not causal importance.
            assert model.weights is not None
            for fi, fname in enumerate(feature_set):
                vals = model.weights[fi + 1]
                coefficient_rows.append({"horizon_hours": h * 4, "model": model_name, "feature": fname,
                                         "coef_bear": vals[0], "coef_range": vals[1], "coef_bull": vals[2]})
                feature_importance_rows.append({"horizon_hours": h * 4, "model": model_name, "feature": fname,
                                                "mean_abs_class_coefficient": float(np.mean(np.abs(vals)))})

        # Persistence baseline: predict that the current state remains in place.
        persist_pred = current_test.copy()
        persist_probs = np.full((len(test_idx), 3), 0.03, dtype=float)
        persist_probs[np.arange(len(test_idx)), persist_pred] = 0.94
        persist_probs /= persist_probs.sum(axis=1, keepdims=True)
        persist_metrics = classification_metrics(y_test, persist_pred, persist_probs)
        persist_trans = transition_metrics(current_test, y_test, persist_pred)
        summary_rows.append({
            "horizon_bars": h, "horizon_hours": h * 4, "model": "PERSISTENCE",
            "n_train": len(train_idx), "n_validation": len(val_idx), "n_test": len(test_idx),
            "future_abs_return_threshold_pct": y_threshold * 100,
            "current_abs_return_threshold_pct": current_threshold * 100,
            "accuracy": persist_metrics["accuracy"], "balanced_accuracy": persist_metrics["balanced_accuracy"],
            "macro_f1": persist_metrics["macro_f1"], "log_loss": persist_metrics["log_loss"], "brier": persist_metrics["brier"],
            "transition_f1": persist_trans["transition_f1"], "transition_precision": persist_trans["transition_precision"],
            "transition_recall": persist_trans["transition_recall"], "actual_transition_rate_pct": persist_trans["actual_transition_rate_pct"],
            "predicted_transition_rate_pct": 0.0,
            "class_bear_n": persist_metrics["per_class"]["BEAR"]["support"],
            "class_range_n": persist_metrics["per_class"]["RANGE"]["support"],
            "class_bull_n": persist_metrics["per_class"]["BULL"]["support"],
            "bear_precision": persist_metrics["per_class"]["BEAR"]["precision"],
            "bear_recall": persist_metrics["per_class"]["BEAR"]["recall"],
            "range_precision": persist_metrics["per_class"]["RANGE"]["precision"],
            "range_recall": persist_metrics["per_class"]["RANGE"]["recall"],
            "bull_precision": persist_metrics["per_class"]["BULL"]["precision"],
            "bull_recall": persist_metrics["per_class"]["BULL"]["recall"],
        })
        # Validation persistence baseline is measured on its own forward window.
        val_persist_pred = val_current.copy()
        val_persist_probs = np.full((len(val_idx), 3), 0.03, dtype=float)
        val_persist_probs[np.arange(len(val_idx)), val_persist_pred] = 0.94
        val_persist_probs /= val_persist_probs.sum(axis=1, keepdims=True)
        val_persist_metrics = classification_metrics(y_val, val_persist_pred, val_persist_probs)
        val_persist_trans = transition_metrics(val_current, y_val, val_persist_pred)
        validation_rows.append({
            "horizon_bars": h, "horizon_hours": h * 4, "model": "PERSISTENCE",
            "n_validation": len(val_idx), "accuracy": val_persist_metrics["accuracy"],
            "balanced_accuracy": val_persist_metrics["balanced_accuracy"], "macro_f1": val_persist_metrics["macro_f1"],
            "log_loss": val_persist_metrics["log_loss"], "brier": val_persist_metrics["brier"],
            "transition_f1": val_persist_trans["transition_f1"],
            "actual_transition_rate_pct": val_persist_trans["actual_transition_rate_pct"],
        })

        # Majority-class baseline: class prior is estimated from TRAIN only.
        train_prior = np.bincount(y_train, minlength=3).astype(float)
        train_prior /= train_prior.sum()
        majority_pred = np.full(len(test_idx), int(np.argmax(train_prior)), dtype=int)
        majority_probs = np.tile(train_prior, (len(test_idx), 1))
        majority_metrics = classification_metrics(y_test, majority_pred, majority_probs)
        majority_trans = transition_metrics(current_test, y_test, majority_pred)
        summary_rows.append({
            "horizon_bars": h, "horizon_hours": h * 4, "model": "TRAIN_MAJORITY",
            "n_train": len(train_idx), "n_validation": len(val_idx), "n_test": len(test_idx),
            "future_abs_return_threshold_pct": y_threshold * 100,
            "current_abs_return_threshold_pct": current_threshold * 100,
            "accuracy": majority_metrics["accuracy"], "balanced_accuracy": majority_metrics["balanced_accuracy"],
            "macro_f1": majority_metrics["macro_f1"], "log_loss": majority_metrics["log_loss"], "brier": majority_metrics["brier"],
            "transition_f1": majority_trans["transition_f1"], "transition_precision": majority_trans["transition_precision"],
            "transition_recall": majority_trans["transition_recall"], "actual_transition_rate_pct": majority_trans["actual_transition_rate_pct"],
            "predicted_transition_rate_pct": float(np.mean(majority_pred != current_test) * 100),
            "class_bear_n": majority_metrics["per_class"]["BEAR"]["support"],
            "class_range_n": majority_metrics["per_class"]["RANGE"]["support"],
            "class_bull_n": majority_metrics["per_class"]["BULL"]["support"],
            "bear_precision": majority_metrics["per_class"]["BEAR"]["precision"],
            "bear_recall": majority_metrics["per_class"]["BEAR"]["recall"],
            "range_precision": majority_metrics["per_class"]["RANGE"]["precision"],
            "range_recall": majority_metrics["per_class"]["RANGE"]["recall"],
            "bull_precision": majority_metrics["per_class"]["BULL"]["precision"],
            "bull_recall": majority_metrics["per_class"]["BULL"]["recall"],
        })

        full_pred = model_test_predictions["FULL_MODEL"]
        full_probs = model_test_probs["FULL_MODEL"]
        diff = (full_pred == y_test).astype(float) - (persist_pred == y_test).astype(float)
        delta_mean, delta_low, delta_high = block_bootstrap_mean_ci(diff, block=args.bootstrap_block, reps=args.bootstrap_reps, seed=20261221 + h)
        # A model is not validated merely by positive accuracy: compare against persistence,
        # macro-F1 and block CI; threshold is deliberately conservative.
        full_row = next(r for r in reversed(summary_rows) if r["horizon_hours"] == h * 4 and r["model"] == "PERSISTENCE")
        full_model_row = next(r for r in reversed(summary_rows) if r["horizon_hours"] == h * 4 and r["model"] == "FULL_MODEL")
        full_model_row["accuracy_delta_vs_persistence"] = delta_mean
        full_model_row["delta_accuracy_ci_low"] = delta_low
        full_model_row["delta_accuracy_ci_high"] = delta_high
        full_model_row["macro_f1_delta_vs_persistence"] = full_model_row["macro_f1"] - full_row["macro_f1"]
        full_model_row["status"] = (
            "POTENTIAL_PREDICTIVE_EVIDENCE" if delta_low > 0 and full_model_row["macro_f1_delta_vs_persistence"] > 0.02
            else "NO_CONFIRMED_IMPROVEMENT"
        )
        # Also compare BTC-only vs persistence; report same bootstrap style.
        btc_pred = model_test_predictions["BTC_ONLY"]
        btc_diff = (btc_pred == y_test).astype(float) - (persist_pred == y_test).astype(float)
        b_mean, b_low, b_high = block_bootstrap_mean_ci(btc_diff, block=args.bootstrap_block, reps=args.bootstrap_reps, seed=212121 + h)
        btc_row = next(r for r in reversed(summary_rows) if r["horizon_hours"] == h * 4 and r["model"] == "BTC_ONLY")
        btc_row["accuracy_delta_vs_persistence"] = b_mean
        btc_row["delta_accuracy_ci_low"] = b_low
        btc_row["delta_accuracy_ci_high"] = b_high
        btc_row["macro_f1_delta_vs_persistence"] = btc_row["macro_f1"] - full_row["macro_f1"]
        btc_row["status"] = "POTENTIAL_PREDICTIVE_EVIDENCE" if b_low > 0 and btc_row["macro_f1"] > full_row["macro_f1"] + 0.02 else "NO_CONFIRMED_IMPROVEMENT"
        majority_row = next(r for r in reversed(summary_rows) if r["horizon_hours"] == h * 4 and r["model"] == "TRAIN_MAJORITY")
        full_model_row["status"] = (
            "POTENTIAL_PREDICTIVE_EVIDENCE"
            if delta_low > 0
            and full_model_row["macro_f1"] > full_row["macro_f1"] + 0.02
            and full_model_row["accuracy"] > majority_row["accuracy"]
            and full_model_row["macro_f1"] > btc_row["macro_f1"]
            else "NO_CONFIRMED_IMPROVEMENT"
        )

        # Final snapshot is fitted on all past samples with a purge of h bars; it is not OOS.
        all_valid_idx = np.flatnonzero(valid & label_valid)
        fit_end = max(0, len(panel) - h)
        snap_idx = np.array([len(panel) - 1], dtype=int)
        fit_idx = all_valid_idx[all_valid_idx < fit_end]
        latest_feature_count = int(np.isfinite(panel.iloc[-1][FEATURES].to_numpy(dtype=float)).sum())
        latest_features_ok = latest_feature_count >= int(len(FEATURES) * 0.70) and int(panel.iloc[-1]["market_symbols_now"]) >= 8
        latest_state_ok = pd.notna(current_all.iloc[-1])
        if len(fit_idx) >= 300 and len(set(y_all.iloc[fit_idx].astype(int))) == 3 and len(snap_idx) and snap_idx[0] >= 0 and latest_features_ok and latest_state_ok:
            snapshot_model = SoftmaxModel(feature_names=FEATURES, l2=args.l2, learning_rate=args.learning_rate, epochs=args.epochs)
            snapshot_model.fit(panel.iloc[fit_idx], y_all.iloc[fit_idx].astype(int).to_numpy())
            snap_probs = snapshot_model.predict_proba(panel.iloc[snap_idx])[0]
            snap_t = int(panel.index[snap_idx[0]])
            snap_current = current_all.iloc[snap_idx[0]]
            snapshot_rows.append({"as_of_utc": pd.to_datetime(snap_t, unit="s", utc=True).isoformat(),
                                  "horizon_hours": h * 4, "current_regime": str(snap_current),
                                  "predicted_future_regime": CLASS_ORDER[int(np.argmax(snap_probs))],
                                  "p_bear": snap_probs[0], "p_range": snap_probs[1], "p_bull": snap_probs[2],
                                  "note": "FIT_ON_HISTORY_FOR_SNAPSHOT_ONLY_NOT_OUT_OF_SAMPLE"})

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary.to_csv(out_dir / "regime_model_metrics.csv", index=False)
    if validation_rows:
        pd.DataFrame(validation_rows).to_csv(out_dir / "regime_validation_metrics.csv", index=False)
    if prediction_frames:
        predictions = pd.concat(prediction_frames, ignore_index=True)
        predictions.to_csv(out_dir / "regime_test_predictions.csv.gz", index=False, compression="gzip")
        predicted_return_summary = predictions.groupby(["horizon_hours", "model", "predicted_future_regime"], dropna=False).agg(
            n=("future_market_return_bps", "count"),
            mean_return_bps=("future_market_return_bps", "mean"),
            median_return_bps=("future_market_return_bps", "median"),
            win_rate_pct=("future_market_return_bps", lambda x: float((x > 0).mean() * 100)),
            p10_return_bps=("future_market_return_bps", lambda x: float(x.quantile(0.10))),
            p90_return_bps=("future_market_return_bps", lambda x: float(x.quantile(0.90))),
        ).reset_index()
        predicted_return_summary.to_csv(out_dir / "predicted_regime_return_summary.csv", index=False)
    if transition_frames:
        pd.concat(transition_frames, ignore_index=True).to_csv(out_dir / "regime_transition_matrices.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(out_dir / "regime_thresholds_train_only.csv", index=False)
    pd.DataFrame(coefficient_rows).to_csv(out_dir / "model_coefficients.csv", index=False)
    fi = pd.DataFrame(feature_importance_rows)
    if not fi.empty:
        fi = fi.sort_values(["horizon_hours", "model", "mean_abs_class_coefficient"], ascending=[True, True, False])
    fi.to_csv(out_dir / "feature_coefficient_ranks.csv", index=False)
    pd.DataFrame(snapshot_rows).to_csv(out_dir / "latest_regime_snapshot.csv", index=False)

    meta = {
        "version": VERSION, "source": "MEXC Futures public Kline API", "base_url": base_url,
        "interval": BAR_INTERVAL, "bar_seconds": BAR_SECONDS,
        "as_of_utc": pd.to_datetime(as_of, unit="s", utc=True).isoformat(),
        "test_start_utc": pd.to_datetime(test_start, unit="s", utc=True).isoformat(),
        "fetch_start_utc": pd.to_datetime(fetch_start, unit="s", utc=True).isoformat(),
        "days": args.days, "warmup_days": args.warmup_days,
        "symbols_requested": symbols, "symbols_used": eligible,
        "min_coverage": args.min_coverage, "directional_quantile": args.directional_quantile,
        "horizons_bars": [6, 12, 24], "features": FEATURES,
        "sample_unit": "single equal-weight market row per 4h timestamp",
        "entry_rule": "next candle open after feature timestamp",
        "exit_rule": "close of h-th forward candle",
        "model": "from-scratch multinomial logistic regression; train-only imputation/scaling",
        "split": "chronological 60/20/20 with horizon purge at boundaries",
        "split_boundaries_utc": {
            "train_end": pd.to_datetime(int(panel.index[int(math.floor(len(panel) * 0.60))]), unit="s", utc=True).isoformat(),
            "validation_end": pd.to_datetime(int(panel.index[int(math.floor(len(panel) * 0.80))]), unit="s", utc=True).isoformat(),
        },
        "bootstrap_block_bars": args.bootstrap_block, "bootstrap_reps": args.bootstrap_reps,
        "errors": errors,
        "important_limitations": [
            "No funding, open interest, order book, liquidation, fee or slippage model is used because this is a regime prediction study, not a trade simulation.",
            "Future class thresholds are estimated only from train outcomes; validation/test never determine labels or model settings.",
            "The latest snapshot model is refit on historical data and is not an out-of-sample performance result.",
            "The equal-weight panel can still be affected by the fixed preselected universe and survivorship/listing bias.",
        ],
    }
    save_json(out_dir / "run_meta.json", meta)
    make_report(meta, quality, summary, out_dir / "REPORT_FA.md")
    logger.info("[DONE] outputs=%s", out_dir.resolve())
    if summary.empty:
        logger.error("No horizon had sufficient data for modeling")
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MEXC market regime discovery and prediction (research only)")
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--warmup-days", type=int, default=220)
    p.add_argument("--symbols-file", default="regime_discovery_symbols.txt")
    p.add_argument("--min-coverage", type=float, default=0.90)
    p.add_argument("--directional-quantile", type=float, default=0.60)
    p.add_argument("--l2", type=float, default=0.03)
    p.add_argument("--learning-rate", type=float, default=0.025)
    p.add_argument("--epochs", type=int, default=1400)
    p.add_argument("--bootstrap-block", type=int, default=42)
    p.add_argument("--bootstrap-reps", type=int, default=2000)
    p.add_argument("--request-delay", type=float, default=0.12)
    p.add_argument("--timeout", type=int, default=25)
    p.add_argument("--cache-dir", default="regime_data_cache")
    p.add_argument("--out-dir", default="regime_discovery_results")
    p.add_argument("--refresh", action="store_true", help="Ignore cached historical candles")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_research(args)
    except KeyboardInterrupt:
        logging.error("Interrupted by user")
        return 130
    except Exception as exc:
        logging.exception("RESEARCH_FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
