#!/usr/bin/env python3
"""Liquidity-sweep (stop-hunt) backtest with honest controls.

Idea: price pokes through a recent 1h swing high/low, then CLOSES back inside
(sweep + reclaim).  We trade the reversal.  To avoid fooling ourselves every
signal is compared against two controls that use the SAME stop distance, the
SAME fees and the SAME exit rules:

  * mirror  - the same moment, but trading the breakout direction instead
  * random  - random time, random direction, same risk in %

If "sweep" does not clearly beat both controls (and the result holds in the
out-of-sample part of the data) there is no edge, whatever the win-rate says.

Data: MEXC futures 5m candles through backtest_365d.fetch_mexc_5m (cached).
Rules are fixed up-front; nothing is tuned on the results.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

RRS = (1.0, 1.5, 2.0, 3.0)
H1, M15 = 3600, 900


# ----------------------------------------------------------------- data ----
class Bars:
    """Plain numpy OHLCV container."""

    def __init__(self, t, o, h, l, c, qv):
        self.t, self.o, self.h, self.l, self.c, self.qv = (
            np.asarray(x, dtype=float) for x in (t, o, h, l, c, qv))

    def __len__(self):
        return len(self.t)


def from_series(series) -> Bars:
    return Bars(series.times, series.opens, series.highs, series.lows,
                series.closes, series.quote_volumes)


def aggregate(b5: Bars, seconds: int) -> Bars:
    """Complete, UTC-aligned candles only."""
    bucket = (b5.t // seconds).astype(np.int64)
    per = seconds // 300
    out = [[], [], [], [], [], []]
    i, n = 0, len(b5)
    while i < n:
        bk = bucket[i]
        j = i
        while j < n and bucket[j] == bk:
            j += 1
        if j - i == per and int(b5.t[i]) == bk * seconds:
            out[0].append(bk * seconds)
            out[1].append(b5.o[i])
            out[2].append(b5.h[i:j].max())
            out[3].append(b5.l[i:j].min())
            out[4].append(b5.c[j - 1])
            out[5].append(b5.qv[i:j].sum())
        i = j
    return Bars(*out)


def atr(b: Bars, n: int = 14) -> np.ndarray:
    pc = np.concatenate(([b.c[0]], b.c[:-1]))
    tr = np.maximum(b.h - b.l, np.maximum(abs(b.h - pc), abs(b.l - pc)))
    out = np.full(len(b), np.nan)
    if len(b) >= n:
        cs = np.cumsum(np.insert(tr, 0, 0.0))
        out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


# --------------------------------------------------------------- levels ----
def swing_levels(h1: Bars, k: int = 3, eq_tol: float = 0.0015):
    """Fractal swing highs/lows on 1h.  Known only after bar i+k has CLOSED."""
    ev = []  # (confirm_ts, price, +1 high / -1 low, equal_flag)
    n = len(h1)
    highs, lows = [], []
    for i in range(k, n - k):
        win_h = h1.h[i - k:i + k + 1]
        win_l = h1.l[i - k:i + k + 1]
        confirm = h1.t[i] + (k + 1) * H1
        if h1.h[i] == win_h.max() and (win_h == h1.h[i]).sum() == 1:
            eq = any(abs(p - h1.h[i]) / h1.h[i] <= eq_tol for p in highs[-40:])
            ev.append((confirm, float(h1.h[i]), 1, eq))
            highs.append(float(h1.h[i]))
        if h1.l[i] == win_l.min() and (win_l == h1.l[i]).sum() == 1:
            eq = any(abs(p - h1.l[i]) / h1.l[i] <= eq_tol for p in lows[-40:])
            ev.append((confirm, float(h1.l[i]), -1, eq))
            lows.append(float(h1.l[i]))
    ev.sort(key=lambda x: x[0])
    return ev


# ----------------------------------------------------------- simulation ----
def simulate(b5: Bars, s: int, direction: int, entry: float, risk: float,
             cost_r: float, max_hold: int):
    """Walk 5m bars from index s.  Returns {rr: net_R}.  SL wins ties."""
    sl = entry - direction * risk
    tps = {rr: entry + direction * rr * risk for rr in RRS}
    res: dict[float, float] = {}
    end = min(len(b5), s + max_hold)
    for b in range(s, end):
        hi, lo = b5.h[b], b5.l[b]
        sl_hit = lo <= sl if direction == 1 else hi >= sl
        if sl_hit:
            for rr in RRS:
                if rr not in res:
                    res[rr] = -1.0 - cost_r
            break
        for rr in RRS:
            if rr in res:
                continue
            tp = tps[rr]
            if (direction == 1 and hi >= tp) or (direction == -1 and lo <= tp):
                res[rr] = rr - cost_r
        if len(res) == len(RRS):
            break
    if len(res) < len(RRS):  # time exit at last close
        last = b5.c[end - 1]
        r = direction * (last - entry) / risk - cost_r
        for rr in RRS:
            res.setdefault(rr, r)
    return res


# ------------------------------------------------------------ the signal ---
def find_signals(b5: Bars, h1: Bars, m15: Bars, p: dict):
    levels = swing_levels(h1, p["swing_k"])
    a15 = atr(m15)
    qv_ma = np.full(len(m15), np.nan)
    if len(m15) > 20:
        cs = np.cumsum(np.insert(m15.qv, 0, 0.0))
        qv_ma[20:] = (cs[20:len(m15)] - cs[:len(m15) - 20]) / 20  # mean of the 20 PREVIOUS bars
    t5 = b5.t
    sigs = []
    active_hi, active_lo = [], []  # (price, expiry_ts, eq)
    li = 0
    last_sig_bar = -10 ** 9
    for j in range(len(m15) - 1):
        tj = m15.t[j]
        while li < len(levels) and levels[li][0] <= tj:
            c_ts, price, kind, eq = levels[li]
            (active_hi if kind == 1 else active_lo).append(
                (price, c_ts + p["level_ttl_h"] * H1, eq))
            li += 1
        active_hi = [x for x in active_hi if x[1] > tj]
        active_lo = [x for x in active_lo if x[1] > tj]
        a = a15[j]
        if not (a == a) or a <= 0:
            continue
        hit = None
        # high sweep -> SHORT
        broken = [x for x in active_hi if m15.h[j] > x[0]]
        if broken:
            lvl = max(broken, key=lambda x: x[0])
            active_hi = [x for x in active_hi if x not in broken]
            pen = m15.h[j] - lvl[0]
            if (m15.c[j] < lvl[0] and pen >= p["min_pen_atr"] * a
                    and pen >= p["min_wick_atr"] * a):
                hit = (-1, lvl, m15.h[j] + p["sl_buf_atr"] * a, pen)
        broken = [x for x in active_lo if m15.l[j] < x[0]]
        if broken:
            lvl = min(broken, key=lambda x: x[0])
            active_lo = [x for x in active_lo if x not in broken]
            pen = lvl[0] - m15.l[j]
            if (hit is None and m15.c[j] > lvl[0] and pen >= p["min_pen_atr"] * a
                    and pen >= p["min_wick_atr"] * a):
                hit = (1, lvl, m15.l[j] - p["sl_buf_atr"] * a, pen)
        if hit is None or j - last_sig_bar < p["cooldown_bars"]:
            continue
        direction, lvl, sl, pen = hit
        entry_ts = m15.t[j + 1]                      # next candle open: no look-ahead
        s = bisect.bisect_left(t5, entry_ts)
        if s >= len(t5) or int(t5[s]) != int(entry_ts):
            continue
        entry = float(b5.o[s])
        risk = (sl - entry) if direction == -1 else (entry - sl)
        rp = risk / entry * 100
        if risk <= 0 or not (p["min_risk_pct"] <= rp <= p["max_risk_pct"]):
            continue
        last_sig_bar = j
        vs = m15.qv[j] / qv_ma[j] if qv_ma[j] == qv_ma[j] and qv_ma[j] > 0 else float("nan")
        sigs.append(dict(ts=int(entry_ts), s=s, direction=direction, entry=entry,
                         risk=risk, risk_pct=rp, level=lvl[0], eq=int(lvl[2]),
                         wick_atr=pen / a, vol_spike=vs, atr_pct=a / entry * 100))
    return sigs


def evaluate_symbol(symbol: str, b5: Bars, p: dict, rng: random.Random, t_from: int):
    h1, m15 = aggregate(b5, H1), aggregate(b5, M15)
    if len(h1) < 100 or len(m15) < 400:
        return []
    rows = []
    for sg in find_signals(b5, h1, m15, p):
        if sg["ts"] < t_from:
            continue
        cost_r = p["fee_pct"] / sg["risk_pct"]
        d, s, e, r = sg["direction"], sg["s"], sg["entry"], sg["risk"]
        sweep = simulate(b5, s, d, e, r, cost_r, p["max_hold_bars"])
        mirror = simulate(b5, s, -d, e, r, cost_r, p["max_hold_bars"])
        rs = rng.randint(1, max(1, len(b5) - p["max_hold_bars"] - 2))
        rd = rng.choice((1, -1))
        rnd = simulate(b5, rs, rd, float(b5.o[rs]), float(b5.o[rs]) * sg["risk_pct"] / 100,
                       cost_r, p["max_hold_bars"])
        row = dict(symbol=symbol,
                   time_utc=datetime.fromtimestamp(sg["ts"], timezone.utc).strftime("%Y-%m-%d %H:%M"),
                   ts=sg["ts"], side="LONG" if d == 1 else "SHORT",
                   entry=e, level=sg["level"], risk_pct=round(sg["risk_pct"], 3),
                   eq_level=sg["eq"], wick_atr=round(sg["wick_atr"], 2),
                   vol_spike=round(sg["vol_spike"], 2) if sg["vol_spike"] == sg["vol_spike"] else "",
                   atr_pct=round(sg["atr_pct"], 3))
        for rr in RRS:
            row[f"sweep_R_{rr}"] = round(sweep[rr], 4)
            row[f"mirror_R_{rr}"] = round(mirror[rr], 4)
            row[f"random_R_{rr}"] = round(rnd[rr], 4)
        rows.append(row)
    return rows


# --------------------------------------------------------------- report ----
def stat(vals, rr):
    n = len(vals)
    if n == 0:
        return dict(n=0, win=0.0, avg=0.0, ci=0.0, pf=0.0)
    v = np.asarray(vals, dtype=float)
    wins = (v > 0).sum()
    gp, gl = v[v > 0].sum(), -v[v < 0].sum()
    sd = v.std(ddof=1) if n > 1 else 0.0
    return dict(n=n, win=100.0 * wins / n, avg=float(v.mean()),
                ci=float(1.96 * sd / math.sqrt(n)) if n > 1 else 0.0,
                pf=float(gp / gl) if gl > 0 else float("inf"))


def table(rows, title):
    out = [f"\n== {title}  (n={len(rows)}) =="]
    out.append(f"{'RR':>4} | {'strategy':<8} {'win%':>6} {'avgR':>7} {'±95%':>6} {'PF':>5}")
    for rr in RRS:
        for name in ("sweep", "mirror", "random"):
            st = stat([float(r[f"{name}_R_{rr}"]) for r in rows], rr)
            out.append(f"{rr:>4} | {name:<8} {st['win']:6.1f} {st['avg']:+7.3f} {st['ci']:6.3f} {st['pf']:5.2f}")
    return "\n".join(out)


def bucket_report(rows, key, edges, rr=2.0):
    out = [f"\n-- sweep avgR @RR{rr} by {key} --"]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = [r for r in rows if r[key] != "" and lo <= float(r[key]) < hi]
        st = stat([float(r[f"sweep_R_{rr}"]) for r in sub], rr)
        out.append(f"  [{lo:g},{hi:g}): n={st['n']:>5} win={st['win']:5.1f}% avgR={st['avg']:+.3f} ±{st['ci']:.3f}")
    return "\n".join(out)


def report(rows):
    if not rows:
        return "No signals."
    rows = sorted(rows, key=lambda r: r["ts"])
    cut = rows[int(len(rows) * 0.6)]["ts"]
    ins, oos = [r for r in rows if r["ts"] < cut], [r for r in rows if r["ts"] >= cut]
    parts = [table(rows, "ALL"), table(ins, "IN-SAMPLE (first 60% of time)"),
             table(oos, "OUT-OF-SAMPLE (last 40% of time)")]
    for side in ("LONG", "SHORT"):
        parts.append(table([r for r in rows if r["side"] == side], f"side={side}"))
    parts.append(table([r for r in rows if r["eq_level"] == 1], "equal highs/lows only"))
    parts.append(bucket_report(rows, "wick_atr", [0, 0.3, 0.6, 1.0, 2.0, 99]))
    parts.append(bucket_report(rows, "vol_spike", [0, 1, 1.5, 2.5, 99]))
    by_sym: dict[str, list] = {}
    for r in rows:
        by_sym.setdefault(r["symbol"], []).append(float(r["sweep_R_2.0"]))
    pos = sum(1 for v in by_sym.values() if np.mean(v) > 0)
    parts.append(f"\nsymbols with positive sweep avgR @RR2: {pos}/{len(by_sym)}")
    parts.append("\nHOW TO READ: sweep must beat BOTH mirror and random, in-sample AND "
                 "out-of-sample, with avgR - 95% CI > 0. Otherwise: no edge.")
    return "\n".join(parts)


# ----------------------------------------------------------------- main ----
DEFAULTS = dict(swing_k=3, level_ttl_h=72, min_pen_atr=0.05, min_wick_atr=0.15,
                sl_buf_atr=0.10, cooldown_bars=4, min_risk_pct=0.25, max_risk_pct=5.0,
                fee_pct=0.12, max_hold_bars=576)  # 48h of 5m bars


def _build(ret, t0, rng_w, rng_v):
    c = 100 * np.exp(np.cumsum(ret))
    o = np.concatenate(([100.0], c[:-1]))
    h = np.maximum(o, c) * (1 + rng_w)
    l = np.minimum(o, c) * (1 - rng_w)
    t = t0 + np.arange(len(ret)) * 300
    return Bars(t, o, h, l, c, 1e6 * (1 + rng_v))


def synthetic(n_days=120, seed=1, reversal=0.0, max_inject=25):
    """Random-walk 5m data.  reversal>0 plants a real edge: after each sweep+reclaim
    signal the next 36 bars get a drift of `reversal` (fraction) in the REVERSAL
    direction.  Only the future of each signal is touched, so the plant is causal."""
    rng = np.random.default_rng(seed)
    n = n_days * 288
    t0 = 1_700_006_400 // 300 * 300
    ret = rng.normal(0, 0.0012, n)
    w, v = np.abs(rng.normal(0, 0.0008, n)), rng.random(n)
    bars = _build(ret, t0, w, v)
    if reversal <= 0:
        return bars
    done = 0
    while done < max_inject:
        h1, m15 = aggregate(bars, H1), aggregate(bars, M15)
        sigs = find_signals(bars, h1, m15, DEFAULTS)
        if len(sigs) <= done:
            break
        sg = sigs[done]
        s0 = sg["s"]
        if s0 + 40 < n:
            ret[s0:s0 + 36] += sg["direction"] * reversal / 36
        bars = _build(ret, t0, w, v)
        done += 1
    return bars


def main() -> int:
    ap = argparse.ArgumentParser(description="Liquidity sweep backtest with controls")
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--symbols-file", type=Path, default=Path(__file__).with_name("kcex_symbols.txt"))
    ap.add_argument("--max-symbols", type=int, default=30)
    ap.add_argument("--cache-dir", type=Path, default=Path("backtest_cache"))
    ap.add_argument("--output-dir", type=Path, default=Path("sweep_results"))
    ap.add_argument("--fee-pct", type=float, default=DEFAULTS["fee_pct"],
                    help="round-trip fee+slippage in %% of price (default 0.12)")
    ap.add_argument("--selftest", action="store_true", help="run on synthetic data, no network")
    args = ap.parse_args()
    p = dict(DEFAULTS, fee_pct=args.fee_pct)
    rng = random.Random(7)
    rows: list[dict] = []

    if args.selftest:
        for name, rev in (("random_walk (must show NO edge)", 0.0),
                          ("planted_reversal_edge (must show an edge)", 0.012)):
            rr = []
            for sd in range(1, 7):
                rr += evaluate_symbol(f"s{sd}", synthetic(120, sd, rev), p, rng, 0)
            print(f"\n######## SELFTEST: {name} ########")
            print(report(rr))
        return 0

    import requests
    import backtest_365d as bt
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=args.days)
    start_ts, end_ts = int(start_dt.timestamp()), int(end_dt.timestamp())
    if args.symbols:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    else:
        symbols = [x.strip().upper() for x in args.symbols_file.read_text(encoding="utf-8").splitlines()
                   if x.strip() and not x.startswith("#")]
    if args.max_symbols:
        symbols = symbols[:args.max_symbols]
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0 sweep-backtest/1.0"})
    for i, sym in enumerate(symbols, 1):
        try:
            series, _ = bt.fetch_mexc_5m(sym, start_ts - 7 * 86400, end_ts, args.cache_dir, sess)
            got = evaluate_symbol(sym, from_series(series), p, rng, start_ts)
            rows += got
            print(f"[{i}/{len(symbols)}] {sym}: {len(got)} sweep signals")
        except Exception as exc:  # keep going on one bad symbol
            print(f"[{i}/{len(symbols)}] SKIP {sym}: {exc}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        with (args.output_dir / "sweep_signals.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    text = report(rows)
    (args.output_dir / "sweep_report.txt").write_text(text, encoding="utf-8")
    (args.output_dir / "params.json").write_text(json.dumps(p, indent=2))
    print(text)
    return 0 if rows else 2


if __name__ == "__main__":
    sys.exit(main())
