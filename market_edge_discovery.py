#!/usr/bin/env python3
"""MEXC Market Edge Discovery Engine.

This is an event-study / pattern-discovery tool, not a live trading bot and not a
portfolio backtester. It evaluates pre-registered price/volume conditions against
future fixed-horizon returns, with chronological train/validation/holdout splits,
purging, transaction-cost assumptions, and weekly block-bootstrap uncertainty.

No future data is used in features or rule thresholds. MEXC Futures is the only
market-data source; no private endpoints, orders, or API keys are used.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

VERSION = "2.0.0"
BAR_MS = 4 * 60 * 60 * 1000
DAY_MS = 24 * 60 * 60 * 1000
WEEK_MS = 7 * DAY_MS
INTERVAL = "Hour4"
DEFAULT_SYMBOLS = [
    "BTC_USDT", "ETH_USDT", "ZEC_USDT", "SOL_USDT", "XRP_USDT", "PEPE_USDT",
    "HYPE_USDT", "SUI_USDT", "DOGE_USDT", "TAO_USDT", "NEAR_USDT", "WLD_USDT",
    "LINK_USDT", "LTC_USDT", "ENA_USDT", "QNT_USDT",
]
FEATURES = [
    "ret_1_pct", "ret_3_pct", "ret_6_pct", "ret_24_pct", "atr_pct_14",
    "atr_compression_50", "realized_vol_24_pct", "volume_ratio_20", "volume_zscore_20",
    "volume_change_3_pct", "turnover_ratio_20", "range_pct", "body_to_range", "close_location",
    "upper_wick_ratio", "lower_wick_ratio", "rsi_14", "adx_14",
    "ema20_dist_pct", "ema50_dist_pct", "ema200_dist_pct", "bb_z20", "bb_width_pct",
    "donchian20_position", "distance_prev20_high_pct", "distance_prev20_low_pct",
    "rs_rank_24", "btc_ret_24_pct",
    "btc_ema50_dist_pct", "breadth_above_ema50_pct",
]
HORIZONS = (1, 2, 3, 6, 12, 24)


class DiscoveryError(RuntimeError):
    """Fatal market-data or research-pipeline error."""


@dataclass
class Config:
    days: int = 365
    warmup_days: int = 220
    fee_rate: float = 0.00055
    slippage: float = 0.00020
    request_delay: float = 0.12
    retries: int = 5
    timeout: int = 25
    min_test_bars: int = 540
    min_coverage_pct: float = 90.0
    min_train_samples: int = 150
    min_train_symbols: int = 6
    min_train_weeks: int = 12
    min_test_samples: int = 60
    min_test_symbols: int = 4
    finalists_per_side_horizon: int = 15
    bootstrap_reps: int = 2000
    bootstrap_block_weeks: int = 2
    cache_dir: Path = Path("market_edge_cache")
    out_dir: Path = Path("market_edge_results")
    base_url: str = "https://contract.mexc.com"


def canonical_symbol(value: str) -> str:
    s = str(value).strip().upper().replace("/", "_").replace("-", "_")
    s = s.replace("_", "")
    if not s.endswith("USDT") or len(s) <= 4:
        raise ValueError(f"Only USDT perpetual symbols are supported: {value!r}")
    return s


def mexc_contract_symbol(value: str) -> str:
    s = canonical_symbol(value)
    return f"{s[:-4]}_USDT"


def load_symbols(path: Path | None, inline: str | None) -> list[str]:
    if inline:
        raw = [x.strip() for x in inline.split(",") if x.strip()]
    elif path and path.exists():
        raw = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
               if line.strip() and not line.lstrip().startswith("#")]
    else:
        raw = DEFAULT_SYMBOLS[:]
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        s = canonical_symbol(item)
        if s not in seen:
            out.append(s)
            seen.add(s)
    if not out:
        raise DiscoveryError("No valid symbols provided.")
    return out


def parse_futures_kline(payload: Any, symbol: str) -> pd.DataFrame:
    """Accept MEXC's columnar response and defensive row-oriented responses."""
    data = payload.get("data") if isinstance(payload, dict) else payload
    if isinstance(data, dict):
        required = ("time", "open", "high", "low", "close", "vol")
        missing = [k for k in required if k not in data]
        if missing:
            raise DiscoveryError(f"{symbol}: Futures kline response missing {missing}")
        lengths = [len(data[k]) for k in required]
        if len(set(lengths)) != 1:
            raise DiscoveryError(f"{symbol}: inconsistent column lengths in Futures kline response")
        frame = pd.DataFrame({
            "time": data["time"], "open": data["open"], "high": data["high"],
            "low": data["low"], "close": data["close"], "volume": data["vol"],
        })
        amount = data.get("amount")
        frame["turnover"] = amount if amount is not None and len(amount) == len(frame) else np.nan
    elif isinstance(data, list):
        rows = []
        for r in data:
            if isinstance(r, (list, tuple)) and len(r) >= 6:
                rows.append({
                    "time": r[0], "open": r[1], "high": r[2], "low": r[3],
                    "close": r[4], "volume": r[5], "turnover": r[6] if len(r) > 6 else np.nan,
                })
        if not rows:
            raise DiscoveryError(f"{symbol}: empty/unrecognized row-oriented kline response")
        frame = pd.DataFrame(rows)
    else:
        raise DiscoveryError(f"{symbol}: unexpected Futures kline payload type {type(data).__name__}")
    frame["time"] = pd.to_numeric(frame["time"], errors="coerce")
    if frame["time"].notna().any() and float(frame["time"].dropna().max()) < 100_000_000_000:
        frame["time"] *= 1000
    return validate_ohlcv(frame, symbol)


def validate_ohlcv(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    required = ["time", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise DiscoveryError(f"{symbol}: OHLCV missing columns {missing}")
    out = frame.copy()
    for c in required:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if "turnover" not in out:
        out["turnover"] = np.nan
    out["turnover"] = pd.to_numeric(out["turnover"], errors="coerce")
    out = out.dropna(subset=required)
    out = out[(out["time"] >= 0) & (out["open"] > 0) & (out["high"] > 0) &
              (out["low"] > 0) & (out["close"] > 0) & (out["volume"] >= 0)]
    out = out[(out["high"] >= out[["open", "close", "low"]].max(axis=1)) &
              (out["low"] <= out[["open", "close", "high"]].min(axis=1))]
    out["time"] = out["time"].astype("int64")
    out = out.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
    return out[required + ["turnover"]]


class MexcFuturesClient:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": f"Mozilla/5.0 (compatible; market-edge-discovery/{VERSION})",
            "Accept": "application/json",
        })
        self.base_url = cfg.base_url.rstrip("/")

    def _get_json(self, path: str, params: dict[str, Any]) -> Any:
        last: Exception | None = None
        for attempt in range(self.cfg.retries + 1):
            if self.cfg.request_delay:
                time.sleep(self.cfg.request_delay)
            try:
                response = self.session.get(self.base_url + path, params=params, timeout=self.cfg.timeout)
                if response.status_code == 403:
                    raise DiscoveryError(
                        "MEXC_ACCESS_BLOCKED: MEXC returned HTTP 403. This is an access/WAF issue, "
                        "not a strategy result. Do not silently substitute another exchange."
                    )
                if response.status_code in (418, 429):
                    retry_after = response.headers.get("Retry-After")
                    try:
                        wait = max(1.0, float(retry_after)) if retry_after else min(2 ** attempt, 30)
                    except (TypeError, ValueError):
                        wait = min(2 ** attempt, 30)
                    if attempt >= self.cfg.retries:
                        raise DiscoveryError(
                            f"MEXC_RATE_LIMIT: HTTP {response.status_code}; retry limit reached."
                        )
                    print(f"[RATE LIMIT] HTTP {response.status_code}; waiting {wait:.1f}s", flush=True)
                    time.sleep(wait)
                    continue
                if response.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {response.status_code}: {response.text[:200]}")
                response.raise_for_status()
                return response.json()
            except DiscoveryError:
                raise
            except (requests.RequestException, ValueError) as exc:
                last = exc
                if attempt >= self.cfg.retries:
                    break
                wait = min(2 ** attempt, 20)
                print(f"[RETRY] {path} attempt {attempt + 1}/{self.cfg.retries}: {exc}; wait={wait}s", flush=True)
                time.sleep(wait)
        raise DiscoveryError(f"MEXC request failed after retries: {path} params={params}: {last}")

    def get_klines(self, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        safe = canonical_symbol(symbol)
        cache_dir = self.cfg.cache_dir / f"v{VERSION}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / f"futures_4h_{safe}_{start_ms}_{end_ms}.csv.gz"
        if cache.exists():
            print(f"[CACHE] {safe} {cache.name}", flush=True)
            cached = validate_ohlcv(pd.read_csv(cache), safe)
            cached = cached[(cached.time >= start_ms) & (cached.time + BAR_MS <= end_ms)].reset_index(drop=True)
            if not cached.empty:
                return cached
            print(f"[CACHE INVALID] {safe}: no usable rows in requested interval; refetching", flush=True)

        parts: list[pd.DataFrame] = []
        # Futures kline requests are kept below the documented 2,000-bar maximum.
        page_bars = 1800
        cursor = start_ms
        page = 0
        while cursor < end_ms:
            chunk_end = min(end_ms, cursor + page_bars * BAR_MS)
            path = f"/api/v1/contract/kline/{mexc_contract_symbol(safe)}"
            params = {
                "interval": INTERVAL,
                "start": int(cursor // 1000),
                "end": int((chunk_end - 1) // 1000),
            }
            payload = self._get_json(path, params)
            if not isinstance(payload, dict):
                raise DiscoveryError(f"{safe}: unexpected MEXC response type")
            if payload.get("success") is False:
                raise DiscoveryError(
                    f"{safe}: MEXC error code={payload.get('code')} message={payload.get('message') or payload.get('msg')}"
                )
            code = payload.get("code", 0)
            if code not in (0, "0", None):
                raise DiscoveryError(f"{safe}: MEXC API error {code}: {payload.get('message') or payload.get('msg')}")
            part = parse_futures_kline(payload, safe)
            part = part[(part.time >= cursor) & (part.time < chunk_end)]
            if not part.empty:
                parts.append(part)
            cursor = chunk_end
            page += 1
            if page > 100:
                raise DiscoveryError(f"{safe}: pagination safety stop after 100 requests")
        if not parts:
            raise DiscoveryError(f"{safe}: no historical 4h Futures candles returned")
        frame = validate_ohlcv(pd.concat(parts, ignore_index=True), safe)
        # Exclude an unfinished candle; end_ms is the open time of the current 4h slot.
        frame = frame[(frame.time >= start_ms) & (frame.time + BAR_MS <= end_ms)].reset_index(drop=True)
        if frame.empty:
            raise DiscoveryError(f"{safe}: no fully closed candles in requested interval")
        frame.to_csv(cache, index=False, compression="gzip")
        return frame


def _safe_div(n: pd.Series, d: pd.Series) -> pd.Series:
    return n / d.replace(0, np.nan)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    value = 100 - 100 / (1 + rs)
    value = value.mask((loss == 0) & (gain > 0), 100.0)
    value = value.mask((loss == 0) & (gain == 0), 50.0)
    return value


def _adx(part: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = part.high, part.low, part.close
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def build_symbol_features(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Causal features; rolling indicators restart after every missing 4h candle."""
    df = raw.copy().sort_values("time").drop_duplicates("time").reset_index(drop=True)
    df["symbol"] = canonical_symbol(symbol)
    df["close_time"] = df.time.astype("int64") + BAR_MS
    df["signal_time"] = df["close_time"]  # all features become known only at close
    gap_start = df.time.diff().fillna(BAR_MS).ne(BAR_MS)
    df["_segment"] = gap_start.cumsum().astype(int)
    feature_cols = [
        "ret_1_pct", "ret_3_pct", "ret_6_pct", "ret_24_pct", "atr_pct_14", "atr_compression_50",
        "realized_vol_24_pct", "volume_ratio_20", "volume_zscore_20", "volume_change_3_pct",
        "turnover_ratio_20", "range_pct",
        "body_to_range", "close_location", "upper_wick_ratio", "lower_wick_ratio",
        "rsi_14", "adx_14", "ema20_dist_pct", "ema50_dist_pct", "ema200_dist_pct",
        "bb_z20", "bb_width_pct", "donchian20_position",
        "distance_prev20_high_pct", "distance_prev20_low_pct",
    ]
    for col in feature_cols:
        df[col] = np.nan
    for _, part in df.groupby("_segment", sort=False):
        ix = part.index
        c, o, h, l = part.close, part.open, part.high, part.low
        ret1 = c.pct_change()
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14, min_periods=14).mean()
        candle_range = (h - l).replace(0, np.nan)
        rolling_high = h.rolling(20, min_periods=20).max()
        rolling_low = l.rolling(20, min_periods=20).min()
        previous_high20 = h.shift(1).rolling(20, min_periods=20).max()
        previous_low20 = l.shift(1).rolling(20, min_periods=20).min()
        bb_mid = c.rolling(20, min_periods=20).mean()
        bb_std = c.rolling(20, min_periods=20).std(ddof=0)
        atr_pct = _safe_div(atr, c) * 100
        atr_pct_mean50 = atr_pct.rolling(50, min_periods=50).mean()
        volume_mean = part.volume.rolling(20, min_periods=20).mean()
        volume_std = part.volume.rolling(20, min_periods=20).std(ddof=0)
        turnover_mean = part.turnover.rolling(20, min_periods=20).mean()
        values = {
            "ret_1_pct": c.pct_change(1) * 100,
            "ret_3_pct": c.pct_change(3) * 100,
            "ret_6_pct": c.pct_change(6) * 100,
            "ret_24_pct": c.pct_change(24) * 100,
            "atr_pct_14": atr_pct,
            "atr_compression_50": _safe_div(atr_pct, atr_pct_mean50),
            "realized_vol_24_pct": ret1.rolling(24, min_periods=24).std(ddof=0) * math.sqrt(24) * 100,
            "volume_ratio_20": _safe_div(part.volume, volume_mean),
            "volume_zscore_20": _safe_div(part.volume - volume_mean, volume_std),
            "volume_change_3_pct": part.volume.pct_change(3) * 100,
            "turnover_ratio_20": _safe_div(part.turnover, turnover_mean),
            "range_pct": _safe_div(h - l, c) * 100,
            "body_to_range": _safe_div(c - o, candle_range),
            "close_location": _safe_div(c - l, candle_range),
            "upper_wick_ratio": _safe_div(h - pd.concat([o, c], axis=1).max(axis=1), candle_range),
            "lower_wick_ratio": _safe_div(pd.concat([o, c], axis=1).min(axis=1) - l, candle_range),
            "rsi_14": _rsi(c, 14),
            "adx_14": _adx(part, 14),
            "ema20_dist_pct": _safe_div(c - c.ewm(span=20, adjust=False, min_periods=20).mean(), c) * 100,
            "ema50_dist_pct": _safe_div(c - c.ewm(span=50, adjust=False, min_periods=50).mean(), c) * 100,
            "ema200_dist_pct": _safe_div(c - c.ewm(span=200, adjust=False, min_periods=200).mean(), c) * 100,
            "bb_z20": _safe_div(c - bb_mid, bb_std),
            "bb_width_pct": _safe_div(4 * bb_std, bb_mid) * 100,
            "donchian20_position": _safe_div(c - rolling_low, rolling_high - rolling_low),
            "distance_prev20_high_pct": _safe_div(c - previous_high20, previous_high20) * 100,
            "distance_prev20_low_pct": _safe_div(c - previous_low20, previous_low20) * 100,
        }
        for col, values_series in values.items():
            df.loc[ix, col] = values_series.to_numpy(dtype=float)
    ema50 = df["ema50_dist_pct"].to_numpy(dtype=float)
    df["above_ema50"] = np.where(np.isfinite(ema50), ema50 > 0, np.nan)
    return df.drop(columns=["_segment"])


def add_cross_section_features(frames: dict[str, pd.DataFrame], min_cross_section: int = 8) -> pd.DataFrame:
    panel = pd.concat(frames.values(), ignore_index=True).sort_values(["signal_time", "symbol"]).reset_index(drop=True)
    cs = panel.groupby("signal_time")
    rank = cs["ret_24_pct"].rank(pct=True, method="average")
    rank_count = cs["ret_24_pct"].transform("count")
    panel["rs_rank_24"] = rank.where(rank_count >= min_cross_section)

    breadth = cs["above_ema50"].transform("mean") * 100
    breadth_count = cs["above_ema50"].transform("count")
    panel["breadth_above_ema50_pct"] = breadth.where(breadth_count >= min_cross_section)

    btc = panel.loc[panel.symbol == "BTCUSDT", ["signal_time", "ret_24_pct", "ema50_dist_pct"]].drop_duplicates("signal_time")
    btc = btc.rename(columns={"ret_24_pct": "btc_ret_24_pct", "ema50_dist_pct": "btc_ema50_dist_pct"})
    panel = panel.merge(btc, on="signal_time", how="left", validate="many_to_one")
    return panel.sort_values(["signal_time", "symbol"]).reset_index(drop=True)


def _net_forward_returns(entry_raw: np.ndarray, exit_raw: np.ndarray,
                         fee: float, slip: float) -> tuple[np.ndarray, np.ndarray]:
    """Return long/short PnL per entry notional, with adverse fills and both-side fees."""
    long_entry = entry_raw * (1.0 + slip)
    long_exit = exit_raw * (1.0 - slip)
    long_fee = fee * (long_entry + long_exit)
    long_net = (long_exit - long_entry - long_fee) / entry_raw

    short_entry = entry_raw * (1.0 - slip)
    short_exit = exit_raw * (1.0 + slip)
    short_fee = fee * (short_entry + short_exit)
    short_net = (short_entry - short_exit - short_fee) / entry_raw
    return long_net * 10_000.0, short_net * 10_000.0


def add_forward_outcomes(panel: pd.DataFrame, fee: float, slip: float) -> pd.DataFrame:
    """Entry is next 4h open; exit is close after h complete contiguous bars."""
    pieces = []
    for symbol, part in panel.groupby("symbol", sort=False):
        p = part.sort_values("time").reset_index(drop=True).copy()
        n = len(p)
        times = p.time.to_numpy(dtype="int64")
        opens = p.open.to_numpy(dtype=float)
        closes = p.close.to_numpy(dtype=float)
        for h in HORIZONS:
            long_out = np.full(n, np.nan)
            short_out = np.full(n, np.nan)
            if n > h:
                idx = np.arange(0, n - h)
                contiguous = times[idx + h] - times[idx] == h * BAR_MS
                entry = opens[idx + 1]
                exit_ = closes[idx + h]
                valid = contiguous & np.isfinite(entry) & np.isfinite(exit_) & (entry > 0) & (exit_ > 0)
                if valid.any():
                    lret, sret = _net_forward_returns(entry[valid], exit_[valid], fee, slip)
                    long_out[idx[valid]] = lret
                    short_out[idx[valid]] = sret
            p[f"long_{h}_bps"] = long_out
            p[f"short_{h}_bps"] = short_out
            p[f"exit_time_{h}"] = p.signal_time.to_numpy(dtype="int64") + h * BAR_MS
        pieces.append(p)
    return pd.concat(pieces, ignore_index=True).sort_values(["signal_time", "symbol"]).reset_index(drop=True)


def split_boundaries(start_ms: int, end_ms: int) -> tuple[int, int]:
    span = end_ms - start_ms
    train_end = start_ms + int(span * 0.60)
    val_end = start_ms + int(span * 0.80)
    train_end = (train_end // BAR_MS) * BAR_MS
    val_end = (val_end // BAR_MS) * BAR_MS
    return train_end, val_end


def make_rule_atoms(train_values: pd.DataFrame) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    atoms: list[dict[str, Any]] = []
    rows = []
    for feature in FEATURES:
        if feature not in train_values:
            continue
        values = pd.to_numeric(train_values[feature], errors="coerce").to_numpy(float)
        values = values[np.isfinite(values)]
        if len(values) < 100:
            rows.append({"feature": feature, "valid_train_values": int(len(values)),
                         "q20": np.nan, "q80": np.nan, "status": "INSUFFICIENT_VALID_VALUES"})
            continue
        q20, q80 = np.quantile(values, [0.20, 0.80])
        if not (np.isfinite(q20) and np.isfinite(q80)) or q80 - q20 <= 1e-12:
            rows.append({"feature": feature, "valid_train_values": int(len(values)),
                         "q20": q20, "q80": q80, "status": "NO_VARIATION"})
            continue
        low = {"feature": feature, "op": "<=", "threshold": float(q20), "label": f"{feature} <= {q20:.6g}"}
        high = {"feature": feature, "op": ">=", "threshold": float(q80), "label": f"{feature} >= {q80:.6g}"}
        atoms.extend([low, high])
        rows.append({"feature": feature, "valid_train_values": int(len(values)),
                     "q20": float(q20), "q80": float(q80), "status": "OK"})
    return atoms, pd.DataFrame(rows)


def build_pattern_specs(atoms: list[dict[str, Any]]) -> list[tuple[int, ...]]:
    """All single-feature tails and two-feature AND rules; no same-feature pairs."""
    specs: list[tuple[int, ...]] = [(i,) for i in range(len(atoms))]
    for i, j in itertools.combinations(range(len(atoms)), 2):
        if atoms[i]["feature"] != atoms[j]["feature"]:
            specs.append((i, j))
    return specs


def rule_mask(panel: pd.DataFrame, atoms: list[dict[str, Any]], spec: tuple[int, ...]) -> np.ndarray:
    mask = np.ones(len(panel), dtype=bool)
    for atom_idx in spec:
        atom = atoms[atom_idx]
        x = panel[atom["feature"]].to_numpy(dtype=float)
        if atom["op"] == "<=":
            mask &= np.isfinite(x) & (x <= atom["threshold"])
        else:
            mask &= np.isfinite(x) & (x >= atom["threshold"])
    return mask


def metric_pack(returns_bps: np.ndarray, symbols: np.ndarray, signal_times: np.ndarray) -> dict[str, Any]:
    """Fast event metrics; symbol equal-weighting requires >=5 events per symbol."""
    r0 = np.asarray(returns_bps, dtype=float)
    sym0 = np.asarray(symbols)
    t0 = np.asarray(signal_times, dtype=np.int64)
    valid = np.isfinite(r0)
    r = r0[valid]
    syms = sym0[valid]
    times = t0[valid]
    n = len(r)
    if n == 0:
        return {
            "n": 0, "symbols": 0, "symbols_any": 0, "weeks": 0,
            "win_rate_pct": np.nan, "mean_bps": np.nan, "median_bps": np.nan,
            "winsor_mean_bps": np.nan, "symbol_equal_mean_bps": np.nan,
            "positive_symbol_pct": np.nan, "profit_factor": np.nan,
            "top5_positive_share_pct": np.nan,
        }
    pos = r[r > 0]
    neg = r[r < 0]
    gross_win = float(pos.sum())
    gross_loss = float(-neg.sum())
    pf = gross_win / gross_loss if gross_loss > 0 else (float("inf") if gross_win > 0 else np.nan)
    lo, hi = np.quantile(r, [0.05, 0.95]) if n >= 20 else (float(np.min(r)), float(np.max(r)))

    # Fast group aggregation without repeated pandas DataFrame/groupby construction.
    _, inverse = np.unique(syms.astype(str), return_inverse=True)
    n_groups = int(inverse.max()) + 1 if len(inverse) else 0
    group_counts = np.bincount(inverse, minlength=n_groups)
    group_sums = np.bincount(inverse, weights=r, minlength=n_groups)
    valid_groups = group_counts >= 5
    group_means = group_sums[valid_groups] / group_counts[valid_groups]
    top5 = float(np.partition(pos, max(0, len(pos) - min(5, len(pos))))[-min(5, len(pos)):].sum()) if len(pos) else 0.0
    top5_share = 100.0 * top5 / gross_win if gross_win > 0 else np.nan
    return {
        "n": int(n),
        "symbols": int(valid_groups.sum()),
        "symbols_any": int(n_groups),
        "weeks": int(np.unique(times // WEEK_MS).size),
        "win_rate_pct": float(np.mean(r > 0) * 100),
        "mean_bps": float(np.mean(r)),
        "median_bps": float(np.median(r)),
        "winsor_mean_bps": float(np.mean(np.clip(r, lo, hi))),
        "symbol_equal_mean_bps": float(np.mean(group_means)) if len(group_means) else np.nan,
        "positive_symbol_pct": float(np.mean(group_means > 0) * 100) if len(group_means) else np.nan,
        "profit_factor": float(pf),
        "top5_positive_share_pct": float(top5_share),
    }


def selection_score(m: dict[str, Any]) -> float:
    vals = [m.get("winsor_mean_bps"), m.get("symbol_equal_mean_bps"), m.get("median_bps")]
    if not all(np.isfinite(v) for v in vals):
        return float("-inf")
    mean_bps = float(m.get("mean_bps", 0.0))
    concentration = float(m.get("top5_positive_share_pct", 0.0))
    penalty = max(0.0, concentration - 35.0) / 100.0 * abs(mean_bps)
    return 0.50 * vals[0] + 0.30 * vals[1] + 0.20 * vals[2] - penalty


def _split_masks(panel: pd.DataFrame, h: int, test_start: int, train_end: int,
                 val_end: int, end_ms: int) -> dict[str, np.ndarray]:
    signal = panel.signal_time.to_numpy(dtype="int64")
    exit_time = panel[f"exit_time_{h}"].to_numpy(dtype="int64")
    return {
        "TRAIN": (signal >= test_start) & (signal < train_end) & (exit_time <= train_end),
        "VALIDATION": (signal >= train_end) & (signal < val_end) & (exit_time <= val_end),
        "TEST": (signal >= val_end) & (exit_time <= end_ms),
    }


def evaluate_all_patterns(panel: pd.DataFrame, atoms: list[dict[str, Any]], specs: list[tuple[int, ...]],
                          test_start: int, train_end: int, val_end: int, end_ms: int,
                          cfg: Config) -> tuple[pd.DataFrame, dict[tuple[int, str], list[int]]]:
    symbols = panel.symbol.to_numpy(dtype=str)
    signal_times = panel.signal_time.to_numpy(dtype="int64")
    masks = [rule_mask(panel, atoms, spec) for spec in specs]
    rows: list[dict[str, Any]] = []
    finalists: dict[tuple[int, str], list[int]] = {}
    for h in HORIZONS:
        split_masks = _split_masks(panel, h, test_start, train_end, val_end, end_ms)
        train_mask = split_masks["TRAIN"]
        for direction in ("LONG", "SHORT"):
            y = panel[f"{direction.lower()}_{h}_bps"].to_numpy(dtype=float)
            valid_y = np.isfinite(y)
            candidates_for_side = []
            train_valid = train_mask & valid_y
            for pat_id, spec in enumerate(specs):
                combined = masks[pat_id] & train_valid
                row: dict[str, Any] = {
                    "pattern_id": pat_id,
                    "rule": " AND ".join(atoms[k]["label"] for k in spec),
                    "complexity": len(spec),
                    "features": "|".join(atoms[k]["feature"] for k in spec),
                    "horizon_bars": h,
                    "horizon_hours": h * 4,
                    "direction": direction,
                    "atom_1": atoms[spec[0]]["label"],
                    "atom_2": atoms[spec[1]]["label"] if len(spec) == 2 else "",
                }
                train_m = metric_pack(y[combined], symbols[combined], signal_times[combined])
                for key, value in train_m.items():
                    row[f"train_{key}"] = value
                row["train_selection_score"] = selection_score(train_m)
                eligible = (
                    train_m["n"] >= cfg.min_train_samples
                    and train_m["symbols"] >= cfg.min_train_symbols
                    and train_m["weeks"] >= cfg.min_train_weeks
                )
                row["train_eligible"] = bool(eligible)
                if eligible:
                    candidates_for_side.append((row["train_selection_score"], row["train_mean_bps"], row))
                rows.append(row)
            candidates_for_side.sort(key=lambda x: (x[0], x[1]), reverse=True)
            finalists[(h, direction)] = [int(x[2]["pattern_id"]) for x in candidates_for_side[:cfg.finalists_per_side_horizon]]
    result = pd.DataFrame(rows)
    return result, finalists


def weekly_block_bootstrap(returns_bps: np.ndarray, signal_times: np.ndarray,
                           split_start: int, split_end: int, reps: int, block_weeks: int,
                           seed: int) -> dict[str, Any]:
    """Moving-block bootstrap over synchronized calendar weeks.

    Weekly sums/counts aggregate all symbols before resampling, preserving
    cross-sectional co-movement within each sampled week. CI estimates mean return
    per qualifying event, not portfolio return.
    """
    first_week = int(split_start // WEEK_MS)
    last_week = int((split_end - 1) // WEEK_MS)
    week_ids = np.arange(first_week, last_week + 1, dtype=np.int64)
    if len(week_ids) < max(6, block_weeks * 2):
        return {"ci_low_bps": np.nan, "ci_high_bps": np.nan, "p_one_sided": np.nan,
                "bootstrap_weeks": len(week_ids), "bootstrap_reps": 0}
    sums = np.zeros(len(week_ids), dtype=float)
    counts = np.zeros(len(week_ids), dtype=float)
    valid = np.isfinite(returns_bps)
    if valid.any():
        w = (signal_times[valid] // WEEK_MS - first_week).astype(int)
        in_range = (w >= 0) & (w < len(week_ids))
        np.add.at(sums, w[in_range], returns_bps[valid][in_range])
        np.add.at(counts, w[in_range], 1.0)
    total_n = counts.sum()
    if total_n <= 0:
        return {"ci_low_bps": np.nan, "ci_high_bps": np.nan, "p_one_sided": np.nan,
                "bootstrap_weeks": len(week_ids), "bootstrap_reps": 0}
    observed = sums.sum() / total_n
    centered = sums - observed * counts
    rng = np.random.default_rng(seed)
    n_weeks = len(week_ids)
    block = min(max(1, block_weeks), n_weeks)
    boot = np.full(reps, np.nan)
    null_boot = np.full(reps, np.nan)
    blocks_needed = math.ceil(n_weeks / block)
    max_start = n_weeks - block
    for b in range(reps):
        starts = rng.integers(0, max_start + 1, size=blocks_needed)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n_weeks]
        denominator = counts[idx].sum()
        if denominator > 0:
            boot[b] = sums[idx].sum() / denominator
            null_boot[b] = centered[idx].sum() / denominator
    finite_boot = boot[np.isfinite(boot)]
    finite_null = null_boot[np.isfinite(null_boot)]
    if len(finite_boot) < max(100, reps // 4):
        low = high = p = np.nan
    else:
        low, high = np.quantile(finite_boot, [0.025, 0.975])
        p = (1 + np.sum(finite_null >= observed)) / (1 + len(finite_null))
    return {
        "ci_low_bps": float(low), "ci_high_bps": float(high),
        "p_one_sided": float(p), "bootstrap_weeks": n_weeks,
        "bootstrap_reps": int(len(finite_boot)),
    }


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=float)
    q = np.full(len(p), np.nan)
    finite = np.isfinite(p)
    pv = p[finite]
    if not len(pv):
        return q
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(adj, 0, 1)
    q[finite] = out
    return q


def classify_evidence(metrics: dict[str, Any], cfg: Config) -> str:
    """Strictly label patterns; a positive Test mean alone is never confirmation."""
    if (metrics.get("test_n", 0) < cfg.min_test_samples
            or metrics.get("test_symbols", 0) < cfg.min_test_symbols
            or metrics.get("validation_n", 0) < cfg.min_test_samples
            or metrics.get("validation_symbols", 0) < cfg.min_test_symbols
            or metrics.get("bootstrap_reps", 0) < 100):
        return "INSUFFICIENT_VALIDATION_OR_TEST_SAMPLE"

    validation_mean = metrics.get("validation_mean_bps", np.nan)
    validation_pf = metrics.get("validation_profit_factor", np.nan)
    test_mean = metrics.get("test_mean_bps", np.nan)
    test_pf = metrics.get("test_profit_factor", np.nan)
    test_ci_low = metrics.get("test_ci_low_bps", np.nan)
    test_q = metrics.get("test_q_value", np.nan)
    breadth = metrics.get("test_positive_symbol_pct", np.nan)
    concentration = metrics.get("test_top5_positive_share_pct", np.nan)

    if (np.isfinite(validation_mean) and validation_mean > 0
            and not pd.isna(validation_pf) and validation_pf > 1
            and np.isfinite(test_mean) and test_mean > 0
            and not pd.isna(test_pf) and test_pf > 1
            and np.isfinite(test_ci_low) and test_ci_low > 0
            and np.isfinite(test_q) and test_q < 0.05
            and np.isfinite(breadth) and breadth >= 50
            and np.isfinite(concentration) and concentration <= 60):
        return "REPLICATED_CANDIDATE_NOT_A_STRATEGY"
    if np.isfinite(test_mean) and test_mean > 0:
        return "POSITIVE_BUT_NOT_CONFIRMED"
    return "FAILED_TO_REPLICATE"


def build_baselines(panel: pd.DataFrame, test_start: int, train_end: int,
                    val_end: int, end_ms: int) -> pd.DataFrame:
    rows = []
    syms = panel.symbol.to_numpy(dtype=str)
    times = panel.signal_time.to_numpy(dtype="int64")
    for h in HORIZONS:
        splits = _split_masks(panel, h, test_start, train_end, val_end, end_ms)
        for direction in ("LONG", "SHORT"):
            y = panel[f"{direction.lower()}_{h}_bps"].to_numpy(float)
            valid = np.isfinite(y)
            for name, sm in splits.items():
                use = sm & valid
                m = metric_pack(y[use], syms[use], times[use])
                rows.append({"split": name, "horizon_bars": h, "horizon_hours": h * 4,
                             "direction": direction, **m})
    return pd.DataFrame(rows)


def check_test_coverage(test_bars: int, expected_bars: int, min_bars: int, min_coverage_pct: float) -> float:
    expected = max(1, int(expected_bars))
    coverage_pct = float(test_bars) / expected * 100.0
    if test_bars < min_bars:
        raise DiscoveryError(f"insufficient_history: {test_bars} test bars < minimum {min_bars}")
    if coverage_pct + 1e-9 < min_coverage_pct:
        raise DiscoveryError(
            f"insufficient_coverage: {coverage_pct:.2f}% < required {min_coverage_pct:.2f}% "
            f"({test_bars}/{expected} bars)"
        )
    return coverage_pct


def build_quality(frames: dict[str, pd.DataFrame], test_start: int, end_ms: int) -> pd.DataFrame:
    expected = max(1, int((end_ms - test_start) // BAR_MS))
    rows = []
    for symbol, df in frames.items():
        test = df[(df.time >= test_start) & (df.time + BAR_MS <= end_ms)].copy()
        if test.empty:
            rows.append({"symbol": symbol, "test_bars": 0, "expected_bars": expected,
                          "coverage_pct": 0.0, "gap_count": np.nan, "max_gap_bars": np.nan,
                          "first_candle_utc": "", "last_candle_utc": "", "status": "NO_CANDLES"})
            continue
        diffs = test.time.diff().dropna().to_numpy(dtype="int64")
        gap_bars = np.maximum(0, diffs // BAR_MS - 1) if len(diffs) else np.array([], dtype=int)
        rows.append({
            "symbol": symbol, "test_bars": int(len(test)), "expected_bars": expected,
            "coverage_pct": float(len(test) / expected * 100),
            "gap_count": int((gap_bars > 0).sum()),
            "max_gap_bars": int(gap_bars.max()) if len(gap_bars) else 0,
            "first_candle_utc": pd.to_datetime(test.time.min(), unit="ms", utc=True).isoformat(),
            "last_candle_utc": pd.to_datetime(test.time.max(), unit="ms", utc=True).isoformat(),
            "status": "FULL_WINDOW" if (len(test) == expected and test.time.min() == test_start
                                           and test.time.max() == end_ms - BAR_MS
                                           and not (gap_bars > 0).any()) else "PARTIAL_OR_GAPS",
        })
    return pd.DataFrame(rows)


def fmt(value: Any, digits: int = 2) -> str:
    try:
        if pd.isna(value):
            return "—"
        if math.isinf(float(value)):
            return "∞"
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def create_report(meta: dict[str, Any], quality: pd.DataFrame, baselines: pd.DataFrame,
                  finalists: pd.DataFrame) -> str:
    lines = [
        "# گزارش موتور کشف مزیت بازار MEXC",
        "",
        f"- نسخه: `{VERSION}`",
        f"- بازه مشاهده: {meta['test_start_utc']} تا {meta['data_end_utc']}",
        f"- نمادهای اولیه: {meta['requested_symbols']}؛ نمادهای قابل استفاده: {meta['usable_symbols']}",
        f"- تایم‌فریم: ۴ ساعت؛ افق‌ها: {', '.join(str(h * 4) + 'h' for h in HORIZONS)}",
        f"- کارمزد: {meta['fee_rate_per_side'] * 100:.3f}% هر سمت؛ اسلیپیج: {meta['slippage_per_fill'] * 100:.3f}% هر اجرا",
        f"- حداقل پوشش هر نماد: {meta['minimum_test_coverage_pct']:.1f}% از بازه انتخابی",
        f"- حداقل اعضای لازم برای ویژگی‌های مقطعی: {meta['min_cross_section_symbols']} نماد هم‌زمان",
        "",
        "## روش تحقیق",
        "ویژگی‌ها فقط با اطلاعات کندل بسته‌شده ساخته می‌شوند. ورود فرضی در Open کندل بعدی و خروج در Close پس از افق ثابت انجام می‌شود. هیچ حدضرر، هدف قیمتی یا ترکیب پارامتری روی داده Holdout تنظیم نشده است.",
        "",
        "تقسیم زمانی ۶۰/۲۰/۲۰ است. برای هر افق، سیگنال‌هایی که خروج آن‌ها از انتهای بخش عبور کند از همان بخش حذف می‌شوند (purging). آستانه‌های صدک ۲۰ و ۸۰ فقط از بخش Train محاسبه می‌شوند. Test برای تمام قواعد جست‌وجو باز نمی‌شود؛ فقط قواعد منتخب بر اساس Train به مرحله Test می‌رسند.",
        "",
        "قواعد شامل یک شرط یا AND دو شرط از دو ویژگی متفاوت هستند. همه قواعد از قبل مشخص‌اند؛ هیچ جست‌وجوی سه‌شرطی یا بهینه‌سازی نامحدود انجام نمی‌شود.",
        "",
        "## پوشش داده",
        "",
        "| نماد | کندل در دوره | پوشش | شکاف | بیشترین فاصله (کندل) | وضعیت |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for _, r in quality.iterrows():
        lines.append(f"| {r.symbol} | {int(r.test_bars)} | {fmt(r.coverage_pct, 1)}% | {fmt(r.gap_count, 0)} | {fmt(r.max_gap_bars, 0)} | {r.status} |")
    lines += ["", "## بازده پایه بدون شرط", "", "این جدول نشان می‌دهد اگر در هر کندلِ قابل ارزیابی، یک موقعیت فرضی لانگ یا شورت برای افق مشخص بررسی شود، وضعیت کلی بازده چگونه است. این معاملات هم‌پوشان هستند و جمع آن‌ها سود قابل تحقق حساب نیست. میانگین برابرنماد فقط نمادهایی را شامل می‌شود که حداقل پنج رخداد دارند.", "",
              "| بخش | افق | جهت | تعداد | میانگین تجمیعی bps | میانگین برابرنماد bps | میانه bps | برد٪ | PF | نمادهای ۵ رخداد+ |", "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in baselines.iterrows():
        lines.append(f"| {r.split} | {int(r.horizon_hours)}h | {r.direction} | {int(r.n)} | {fmt(r.mean_bps)} | {fmt(r.symbol_equal_mean_bps)} | {fmt(r.median_bps)} | {fmt(r.win_rate_pct)} | {fmt(r.profit_factor)} | {int(r.symbols)} |")
    lines += ["", "## قواعد منتخب بر اساس Train و ارزیابی دست‌نخورده Test", "",
              "انتخاب قواعد فقط با امتیاز بخش Train انجام شده است. ستون Test برای ارزیابی نهایی است و نباید مبنای تغییر آستانه‌ها یا انتخاب مجدد قواعد قرار بگیرد.", "",
              "| افق | جهت | قاعده | Train n | Train میانگین bps | Validation میانگین bps | Test n | Test میانگین bps | Test CI 95% | q-value | وضعیت |",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    if finalists.empty:
        lines.append("| — | — | قاعده واجد شرایطی پیدا نشد | — | — | — | — | — | — | — | مزیت اثبات نشد |")
    else:
        for _, r in finalists.head(60).iterrows():
            lines.append(
                f"| {int(r.horizon_hours)}h | {r.direction} | `{r.rule}` | {int(r.train_n)} | {fmt(r.train_mean_bps)} | "
                f"{fmt(r.validation_mean_bps)} | {int(r.test_n)} | {fmt(r.test_mean_bps)} | "
                f"{fmt(r.test_ci_low_bps)} تا {fmt(r.test_ci_high_bps)} | {fmt(r.test_q_value, 3)} | {r.evidence_status} |"
            )
    lines += [
        "",
        "## محدودیت‌ها و تفسیر صحیح",
        "- این آزمایش Event Study است؛ خروجی‌ها معاملات هم‌پوشان دارند و نباید بازده‌ها را با هم جمع یا مرکب کرد.",
        "- Funding پوزیشن‌های جهت‌دار، spread لحظه‌ای، عمق دفتر سفارش، اثر بازار، liquidation و اختلاف قیمت اجرای واقعی لحاظ نشده‌اند. کارمزد/اسلیپیج تنها فرض هزینه‌ای این نسخه است.",
        "- نمادها از فهرست ثابت فعلی ربات گرفته شده‌اند و هر نماد باید حداقل درصد پوشش تعیین‌شده را داشته باشد؛ با این حال سوگیری بقا و تغییر ترکیب نمادها در گذشته به‌طور کامل حذف نشده است.",
        "- تعداد زیادی قاعده بررسی شده‌اند. q-value با Benjamini–Hochberg فقط بین Finalistهای از پیش انتخاب‌شده محاسبه می‌شود؛ این تصحیح تمام ریسک انتخاب و وابستگی قواعد را حذف نمی‌کند.",
        "- وضعیت نامزد تکرارشونده علاوه بر معیارهای Test، به نمونه کافی و میانگین/PF مثبت در Validation نیز نیاز دارد. اگر هیچ قاعده‌ای باقی نماند، نتیجه درست «مزیت قابل اثبات پیدا نشد» است.",
        "- این گزارش سیگنال معاملاتی یا توصیه سرمایه‌گذاری نیست و به ربات زنده متصل نمی‌شود.",
        "",
        "## فایل‌های مهم",
        "- `rule_results_all.csv`: تمام قواعد تک‌شرطی و دوتایی با متریک‌های Train؛ Validation و Test فقط برای Finalistهای منتخب محاسبه و ثبت می‌شوند.",
        "- `finalist_rules.csv`: قواعد منتخب بر اساس Train و اعتبارسنجی/آزمون بدون تغییر.",
        "- `feature_univariate.csv`: نتایج قواعد تک‌ویژگی.",
        "- `unconditional_baselines.csv`: بازده پایه در افق‌ها و بخش‌های مختلف.",
        "- `feature_thresholds.csv`: صدک‌های محاسبه‌شده فقط از Train.",
        "- `feature_panel.csv.gz`: پنل داده شامل ویژگی‌ها و بازده‌های آینده با زمان‌های UTC.",
        "- `market_data_quality.csv`: کیفیت و پوشش کندل‌های هر نماد.",
        "- `run_meta.json`: تنظیمات و تاریخ دقیق اجرا.",
    ]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    cfg = Config(
        days=args.days, warmup_days=args.warmup_days, fee_rate=args.fee_rate,
        slippage=args.slippage, request_delay=args.request_delay, retries=args.retries,
        timeout=args.timeout, min_test_bars=args.min_test_bars, min_coverage_pct=args.min_coverage_pct,
        min_train_samples=args.min_train_samples, min_train_symbols=args.min_train_symbols,
        min_train_weeks=args.min_train_weeks, min_test_samples=args.min_test_samples,
        min_test_symbols=args.min_test_symbols,
        finalists_per_side_horizon=args.finalists_per_side_horizon,
        bootstrap_reps=args.bootstrap_reps, bootstrap_block_weeks=args.bootstrap_block_weeks,
        cache_dir=Path(args.cache_dir), out_dir=Path(args.out_dir),
        base_url=os.getenv("MEXC_BASE_URL", args.base_url).rstrip("/"),
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    if cfg.days < 90 or cfg.warmup_days < 35:
        raise DiscoveryError("Use at least 90 research days and 35 warmup days; defaults are 365 and 220.")
    if not (0 <= cfg.fee_rate <= 0.02 and 0 <= cfg.slippage <= 0.02):
        raise DiscoveryError("Fee and slippage must be between 0 and 0.02 as decimal fractions.")
    if cfg.finalists_per_side_horizon < 1 or cfg.bootstrap_reps < 100:
        raise DiscoveryError("Finalists must be >=1 and bootstrap repetitions >=100.")

    symbols = load_symbols(Path(args.symbols_file) if args.symbols_file else None, args.symbols)
    now_ms = int(time.time() * 1000)
    end_ms = (now_ms // BAR_MS) * BAR_MS
    test_start_ms = end_ms - cfg.days * DAY_MS
    test_start_ms = (test_start_ms // BAR_MS) * BAR_MS
    fetch_start_ms = test_start_ms - cfg.warmup_days * DAY_MS
    fetch_start_ms = (fetch_start_ms // BAR_MS) * BAR_MS
    train_end_ms, val_end_ms = split_boundaries(test_start_ms, end_ms)

    print(f"[INFO] version={VERSION} source=MEXC Futures endpoint={cfg.base_url}", flush=True)
    print(f"[INFO] symbols={len(symbols)} days={cfg.days} warmup={cfg.warmup_days} min_coverage={cfg.min_coverage_pct:.1f}%", flush=True)
    print(f"[INFO] test={pd.to_datetime(test_start_ms, unit='ms', utc=True)}..{pd.to_datetime(end_ms, unit='ms', utc=True)}", flush=True)
    print(f"[INFO] train_end={pd.to_datetime(train_end_ms, unit='ms', utc=True)} validation_end={pd.to_datetime(val_end_ms, unit='ms', utc=True)}", flush=True)

    client = MexcFuturesClient(cfg)
    raw_frames: dict[str, pd.DataFrame] = {}
    fetch_errors: list[dict[str, str]] = []
    for i, symbol in enumerate(symbols, 1):
        print(f"[DATA {i}/{len(symbols)}] {symbol}", flush=True)
        try:
            raw = client.get_klines(symbol, fetch_start_ms, end_ms)
            test_count = int(((raw.time >= test_start_ms) & (raw.time + BAR_MS <= end_ms)).sum())
            expected_test_bars = int((end_ms - test_start_ms) // BAR_MS)
            coverage_pct = check_test_coverage(
                test_count, expected_test_bars, cfg.min_test_bars, cfg.min_coverage_pct
            )
            raw_frames[symbol] = raw
            print(f"[OK] {symbol}: total={len(raw)} test_bars={test_count} coverage={coverage_pct:.2f}%", flush=True)
        except DiscoveryError as exc:
            if "MEXC_ACCESS_BLOCKED" in str(exc) or "MEXC_RATE_LIMIT" in str(exc):
                raise
            fetch_errors.append({"symbol": symbol, "error": str(exc)})
            print(f"[SKIP] {symbol}: {exc}", flush=True)
    if len(raw_frames) < 4:
        raise DiscoveryError(f"Only {len(raw_frames)} usable symbols; need at least 4 for cross-sectional research.")

    feature_frames = {s: build_symbol_features(df, s) for s, df in raw_frames.items()}
    panel = add_cross_section_features(feature_frames)
    panel = add_forward_outcomes(panel, cfg.fee_rate, cfg.slippage)
    panel = panel[(panel.signal_time >= test_start_ms) & (panel.signal_time <= end_ms)].copy()
    panel = panel.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)

    quality = build_quality(raw_frames, test_start_ms, end_ms)
    missing_symbols = [s for s in symbols if s not in raw_frames]
    if missing_symbols:
        missing_rows = []
        errors_by_symbol = {e["symbol"]: e["error"] for e in fetch_errors}
        expected = max(1, int((end_ms - test_start_ms) // BAR_MS))
        for missing_symbol in missing_symbols:
            missing_rows.append({
                "symbol": missing_symbol, "test_bars": 0, "expected_bars": expected,
                "coverage_pct": 0.0, "gap_count": np.nan, "max_gap_bars": np.nan,
                "first_candle_utc": "", "last_candle_utc": "",
                "status": "FETCH_FAILED_OR_INSUFFICIENT", "error": errors_by_symbol.get(missing_symbol, "unknown"),
            })
        quality["error"] = ""
        quality = pd.concat([quality, pd.DataFrame(missing_rows)], ignore_index=True)
    if "error" not in quality:
        quality["error"] = ""
    quality.to_csv(cfg.out_dir / "market_data_quality.csv", index=False)
    pd.DataFrame(fetch_errors, columns=["symbol", "error"]).to_csv(cfg.out_dir / "data_errors.csv", index=False)

    train_mask = (panel.signal_time >= test_start_ms) & (panel.signal_time < train_end_ms)
    atoms, thresholds = make_rule_atoms(panel.loc[train_mask])
    if len(atoms) < 8:
        raise DiscoveryError(f"Too few usable feature thresholds ({len(atoms)} atoms); check data coverage and warmup.")
    specs = build_pattern_specs(atoms)
    print(f"[FEATURES] rows={len(panel)} features={len(FEATURES)} atoms={len(atoms)} rules={len(specs)}", flush=True)

    results, finalist_ids = evaluate_all_patterns(
        panel, atoms, specs, test_start_ms, train_end_ms, val_end_ms, end_ms, cfg
    )
    results = results.sort_values(["horizon_bars", "direction", "train_selection_score"],
                                  ascending=[True, True, False], na_position="last")
    results.to_csv(cfg.out_dir / "rule_results_all.csv", index=False)
    results[results.complexity == 1].to_csv(cfg.out_dir / "feature_univariate.csv", index=False)
    thresholds.to_csv(cfg.out_dir / "feature_thresholds.csv", index=False)

    # Build unique finalist list from Train-only ranking and bootstrap validation/test.
    selected_rows = []
    selected_keys: set[tuple[int, str, str]] = set()
    for (h, direction), ids in finalist_ids.items():
        group = results[(results.horizon_bars == h) & (results.direction == direction)]
        for pid in ids:
            match = group[group.pattern_id == pid]
            if match.empty:
                continue
            row = match.iloc[0]
            key = (h, direction, str(row.rule))
            if key in selected_keys:
                continue
            selected_keys.add(key)
            selected_rows.append(row.to_dict())
    finals = pd.DataFrame(selected_rows)

    bootstrap_rows = []
    if not finals.empty:
        sym_arr = panel.symbol.to_numpy(dtype=str)
        time_arr = panel.signal_time.to_numpy(dtype="int64")
        for j, r in finals.reset_index(drop=True).iterrows():
            h = int(r.horizon_bars)
            direction = str(r.direction)
            y = panel[f"{direction.lower()}_{h}_bps"].to_numpy(dtype=float)
            spec = specs[int(r.pattern_id)]
            mask = rule_mask(panel, atoms, spec)
            test_exit = panel[f"exit_time_{h}"].to_numpy(dtype="int64")
            test_mask = (time_arr >= val_end_ms) & (test_exit <= end_ms) & mask & np.isfinite(y)
            boot = weekly_block_bootstrap(
                y[test_mask], time_arr[test_mask], val_end_ms, end_ms,
                cfg.bootstrap_reps, cfg.bootstrap_block_weeks, seed=7301 + j,
            )
            validation_exit = panel[f"exit_time_{h}"].to_numpy(dtype="int64")
            val_mask = (time_arr >= train_end_ms) & (time_arr < val_end_ms) & (validation_exit <= val_end_ms) & mask & np.isfinite(y)
            val_boot = weekly_block_bootstrap(
                y[val_mask], time_arr[val_mask], train_end_ms, val_end_ms,
                max(500, cfg.bootstrap_reps // 2), cfg.bootstrap_block_weeks, seed=9101 + j,
            )
            test_m = metric_pack(y[test_mask], sym_arr[test_mask], time_arr[test_mask])
            val_m = metric_pack(y[val_mask], sym_arr[val_mask], time_arr[val_mask])
            bootstrap_rows.append({
                "pattern_id": int(r.pattern_id), "rule": r.rule, "horizon_bars": h,
                "horizon_hours": h * 4, "direction": direction,
                "train_n": int(r.train_n), "train_mean_bps": float(r.train_mean_bps),
                "train_median_bps": float(r.train_median_bps),
                "train_profit_factor": float(r.train_profit_factor),
                "train_selection_score": float(r.train_selection_score),
                "validation_mean_bps": float(val_m["mean_bps"]),
                **{f"validation_{k}": v for k, v in val_m.items()},
                **{f"test_{k}": v for k, v in test_m.items()},
                "validation_ci_low_bps": val_boot["ci_low_bps"],
                "validation_ci_high_bps": val_boot["ci_high_bps"],
                "test_ci_low_bps": boot["ci_low_bps"],
                "test_ci_high_bps": boot["ci_high_bps"],
                "test_p_one_sided": boot["p_one_sided"],
                "bootstrap_weeks": boot["bootstrap_weeks"],
                "bootstrap_reps": boot["bootstrap_reps"],
            })
    boot_df = pd.DataFrame(bootstrap_rows)
    if not boot_df.empty:
        boot_df["test_q_value"] = benjamini_hochberg(boot_df.test_p_one_sided)
        boot_df["evidence_status"] = [
            classify_evidence(row, cfg) for row in boot_df.to_dict(orient="records")
        ]
        boot_df = boot_df.sort_values(["test_q_value", "test_mean_bps"],
                                      ascending=[True, False], na_position="last")
    boot_df.to_csv(cfg.out_dir / "finalist_rules.csv", index=False)
    # Open Test metrics only for rules selected on Train; non-finalists stay blind.
    if not boot_df.empty:
        test_cols = ["pattern_id", "horizon_bars", "direction", "test_n", "test_mean_bps",
                     "test_median_bps", "test_profit_factor", "test_ci_low_bps", "test_ci_high_bps", "test_q_value"]
        selected_test = boot_df[test_cols].copy()
        selected_test = selected_test.rename(columns={c: f"finalist_{c}" for c in test_cols if c not in ("pattern_id", "horizon_bars", "direction")})
        results = results.merge(selected_test, on=["pattern_id", "horizon_bars", "direction"], how="left", validate="one_to_one")
        results.to_csv(cfg.out_dir / "rule_results_all.csv", index=False)
        results[results.complexity == 1].to_csv(cfg.out_dir / "feature_univariate.csv", index=False)

    baselines = build_baselines(panel, test_start_ms, train_end_ms, val_end_ms, end_ms)
    baselines.to_csv(cfg.out_dir / "unconditional_baselines.csv", index=False)
    # Full panel includes warm-up-derived features but only the declared research window.
    panel_export = panel.copy()
    panel_export["candle_time_utc"] = pd.to_datetime(panel_export.time, unit="ms", utc=True).astype(str)
    panel_export["signal_time_utc"] = pd.to_datetime(panel_export.signal_time, unit="ms", utc=True).astype(str)
    panel_export.to_csv(cfg.out_dir / "feature_panel.csv.gz", index=False, compression="gzip")

    meta = {
        "version": VERSION,
        "data_source": "MEXC Futures public REST only",
        "endpoint": cfg.base_url + "/api/v1/contract/kline/{symbol}",
        "interval": INTERVAL,
        "requested_symbols": symbols,
        "usable_symbols": list(raw_frames),
        "btc_benchmark_available": "BTCUSDT" in raw_frames,
        "test_start_utc": pd.to_datetime(test_start_ms, unit="ms", utc=True).isoformat(),
        "train_end_utc": pd.to_datetime(train_end_ms, unit="ms", utc=True).isoformat(),
        "validation_end_utc": pd.to_datetime(val_end_ms, unit="ms", utc=True).isoformat(),
        "data_end_utc": pd.to_datetime(end_ms, unit="ms", utc=True).isoformat(),
        "days": cfg.days,
        "warmup_days": cfg.warmup_days,
        "fee_rate_per_side": cfg.fee_rate,
        "slippage_per_fill": cfg.slippage,
        "horizons_bars": list(HORIZONS),
        "horizons_hours": [h * 4 for h in HORIZONS],
        "features": FEATURES,
        "min_cross_section_symbols": 8,
        "quantile_cutoffs": [0.20, 0.80],
        "rule_complexity": "one condition or AND of two different feature conditions",
        "number_of_atoms": len(atoms),
        "number_of_rules": len(specs),
        "number_of_finalists": len(finals),
        "minimum_test_bars": cfg.min_test_bars,
        "minimum_test_coverage_pct": cfg.min_coverage_pct,
        "minimum_train_samples": cfg.min_train_samples,
        "minimum_train_symbols": cfg.min_train_symbols,
        "minimum_train_weeks": cfg.min_train_weeks,
        "bootstrap_reps": cfg.bootstrap_reps,
        "bootstrap_block_weeks": cfg.bootstrap_block_weeks,
        "historical_funding_included": False,
        "historical_oi_included": False,
        "funding_and_oi_note": "This version intentionally studies price/volume behaviour only; no historical OI, funding or order-book proxy is fabricated.",
        "execution_model": "Signal at 4h candle close; entry at next candle open; exit at close after fixed horizon; no stop/target; overlapping events are not portfolio trades.",
        "return_unit": "basis points of entry notional after assumed fees and slippage",
        "survivorship_bias_note": "Universe is the current fixed 16-symbol bot list; delisted/historically unavailable constituents are not reconstructed.",
        "fetch_errors": fetch_errors,
    }
    (cfg.out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    report = create_report(meta, quality, baselines, boot_df)
    (cfg.out_dir / "REPORT_FA.md").write_text(report, encoding="utf-8")
    print(f"[DONE] report={cfg.out_dir / 'REPORT_FA.md'} finalists={len(finals)} rules={len(results)}", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MEXC price/volume market-edge discovery research")
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--warmup-days", type=int, default=220)
    p.add_argument("--symbols", default="", help="Comma-separated MEXC futures symbols")
    p.add_argument("--symbols-file", default="discovery_symbols.txt")
    p.add_argument("--fee-rate", type=float, default=0.00055, help="Fee per side; default 0.055%%")
    p.add_argument("--slippage", type=float, default=0.00020, help="Slippage per fill; default 0.02%%")
    p.add_argument("--request-delay", type=float, default=0.12)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--timeout", type=int, default=25)
    p.add_argument("--min-test-bars", type=int, default=540, help="Absolute minimum 4h candles in test period per symbol")
    p.add_argument("--min-coverage-pct", type=float, default=90.0, help="Minimum percentage of the requested test window covered by each symbol")
    p.add_argument("--min-train-samples", type=int, default=150)
    p.add_argument("--min-train-symbols", type=int, default=6)
    p.add_argument("--min-train-weeks", type=int, default=12)
    p.add_argument("--min-test-samples", type=int, default=60)
    p.add_argument("--min-test-symbols", type=int, default=4)
    p.add_argument("--finalists-per-side-horizon", type=int, default=15)
    p.add_argument("--bootstrap-reps", type=int, default=2000)
    p.add_argument("--bootstrap-block-weeks", type=int, default=2)
    p.add_argument("--cache-dir", default="market_edge_cache")
    p.add_argument("--out-dir", default="market_edge_results")
    p.add_argument("--base-url", default="https://contract.mexc.com")
    args = p.parse_args(argv)
    if args.days < 90 or args.warmup_days < 35:
        p.error("--days must be >=90 and --warmup-days >=35")
    if not (0 <= args.fee_rate <= 0.02 and 0 <= args.slippage <= 0.02):
        p.error("--fee-rate and --slippage must be between 0 and 0.02")
    if args.min_test_bars < 100 or args.min_train_samples < 20:
        p.error("sample thresholds are too small for a meaningful study")
    if not (50.0 <= args.min_coverage_pct <= 100.0):
        p.error("--min-coverage-pct must be between 50 and 100")
    if not (1 <= args.finalists_per_side_horizon <= 100):
        p.error("--finalists-per-side-horizon must be 1..100")
    if not (100 <= args.bootstrap_reps <= 20000):
        p.error("--bootstrap-reps must be 100..20000")
    if not (1 <= args.bootstrap_block_weeks <= 8):
        p.error("--bootstrap-block-weeks must be 1..8")
    return args


if __name__ == "__main__":
    try:
        raise SystemExit(run(parse_args()))
    except DiscoveryError as exc:
        print(f"[FATAL] {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
