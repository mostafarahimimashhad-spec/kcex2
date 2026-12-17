"""Two-sided daily-trend / 4h-breakout research backtest.

Runs a frozen baseline and four pre-declared quality-filter variants. The live
bot remains unchanged: this file is research only until out-of-sample results
support promotion of a variant.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import statistics
import time
from datetime import datetime, timezone

from kcex_client import KCEXClient
from market_data import fetch_universe, fetch_4h_history
from strategy import (aggregate_daily, signal_at, atr, daily_bias_series,
                      daily_adx_di_series, volume_breakout_quality,
                      adx_direction_quality, stop_fill_price)
from config import (FEE_RATE, SLIPPAGE_RATE, MAX_SYMBOLS,
                    MIN_24H_TURNOVER_USDT, RISK_PER_TRADE)

VARIANTS = {
    "baseline": {"adx": False, "volume": False, "short_only": False,
                 "description": "Original rules; corrected conservative fills"},
    "adx_filter": {"adx": True, "adx_min": 18.0, "volume": False, "short_only": False,
                   "description": "Daily ADX>=18 and DI direction agrees, both sides"},
    "volume_filter": {"adx": False, "volume": True, "volume_multiple": 1.2,
                       "short_only": False,
                       "description": "4h volume >=1.2x prior-20 median and close near candle extreme"},
    "combined_filter": {"adx": True, "adx_min": 18.0, "volume": True,
                         "volume_multiple": 1.2, "short_only": False,
                         "description": "ADX/DI plus relative-volume/candle-close filters, both sides"},
    "short_quality": {"adx": True, "adx_min": 20.0, "volume": True,
                      "volume_multiple": 1.2, "short_only": True,
                      "description": "Keep LONG baseline; apply stricter ADX/DI and volume confirmation only to SHORT"},
}


def is_tokenized_noncrypto(symbol):
    """Exclude obvious equity/commodity wrappers from the crypto-only test universe."""
    base = str(symbol).upper().removesuffix("USDT")
    return ("STOCK" in base or base in {"SILVER", "XAUT", "USOIL", "UKOIL"}
            or base.endswith("OIL"))


def _net_r(entry, exit_price, side, fee, risk_pct):
    gross = ((exit_price - entry) / entry if side == "LONG"
             else (entry - exit_price) / entry)
    net = gross - 2.0 * fee
    return net, (net / risk_pct if risk_pct > 0 else 0.0)


def _filter_pass(variant, sig, rows, i, daily_quality):
    spec = VARIANTS[variant]
    if spec["short_only"] and sig["side"] == "LONG":
        return True
    if spec["adx"]:
        adx_value, plus_di, minus_di = daily_quality[i]
        if not adx_direction_quality(adx_value, plus_di, minus_di,
                                     sig["side"], spec["adx_min"]):
            return False
    if spec["volume"]:
        if not volume_breakout_quality(rows, i, sig["side"], lookback=20,
                                       volume_multiple=spec["volume_multiple"]):
            return False
    return True


def run_symbol(symbol, rows, variant="baseline", fee=FEE_RATE,
               slip=SLIPPAGE_RATE):
    daily = aggregate_daily(rows)
    atr_values = atr(rows, 20)
    biases = daily_bias_series(daily, rows)
    daily_quality = daily_adx_di_series(daily, rows, 14)
    trades = []
    pos = None

    for i in range(220, len(rows) - 1):
        row, next_row = rows[i], rows[i + 1]
        current_atr = atr_values[i]
        if current_atr is None:
            continue

        if pos:
            if pos["side"] == "LONG":
                hit = row["low"] <= pos["stop"]
            else:
                hit = row["high"] >= pos["stop"]
            if hit:
                raw_exit = stop_fill_price(pos["side"], pos["stop"], row["open"])
                exit_price = raw_exit * (1 - slip if pos["side"] == "LONG" else 1 + slip)
                net_return, r_multiple = _net_r(pos["entry"], exit_price, pos["side"],
                                                fee, pos["risk_pct"])
                trades.append({"variant": variant, "symbol": symbol, "side": pos["side"],
                               "entry_time": pos["time"], "exit_time": row["time"] + 14400,
                               "entry": pos["entry"], "exit": exit_price,
                               "risk_pct": pos["risk_pct"], "net_return": net_return,
                               "r_multiple": r_multiple, "exit_reason": "STOP"})
                pos = None
                # Do not stop out and re-enter from the same completed candle.
                continue
            if pos["side"] == "LONG":
                pos["peak"] = max(pos["peak"], row["close"])
                pos["stop"] = max(pos["stop"], pos["peak"] - 3.0 * current_atr)
            else:
                pos["trough"] = min(pos["trough"], row["close"])
                pos["stop"] = min(pos["stop"], pos["trough"] + 3.0 * current_atr)

        if pos is None:
            sig = signal_at(rows, daily, i, atr_value=current_atr, bias=biases[i])
            if not sig or not _filter_pass(variant, sig, rows, i, daily_quality):
                continue
            side = sig["side"]
            entry = next_row["open"] * (1 + slip if side == "LONG" else 1 - slip)
            stop = sig["stop"]
            # Reject gap-through entries: an initial stop must be on the loss side.
            if (side == "LONG" and stop >= entry) or (side == "SHORT" and stop <= entry):
                continue
            risk_pct = abs(entry - stop) / entry
            if not 0.001 < risk_pct < 0.08:
                continue
            pos = {"side": side, "entry": entry, "stop": stop,
                   "time": next_row["time"], "peak": entry, "trough": entry,
                   "risk_pct": risk_pct}

    if pos:
        # Preserve the final open trade as open; never pretend it was closed.
        trades.append({"variant": variant, "symbol": symbol, "side": pos["side"],
                       "entry_time": pos["time"], "exit_time": None,
                       "entry": pos["entry"], "exit": None,
                       "risk_pct": pos["risk_pct"], "net_return": None,
                       "r_multiple": None, "exit_reason": "OPEN_AT_END",
                       "open_at_end": True})
    return trades


def _max_drawdown_r(rs):
    equity = peak = 0.0
    worst = 0.0
    for value in rs:
        equity += value
        peak = max(peak, equity)
        worst = min(worst, equity - peak)
    return round(worst, 3)


def metric_set(trades):
    closed = [t for t in trades if not t.get("open_at_end") and t.get("r_multiple") is not None]
    if not closed:
        return {"trades": 0, "win_rate_pct": None, "profit_factor": None,
                "total_R": 0.0, "average_R": None, "max_drawdown_R": 0.0,
                "open_at_end": sum(bool(t.get("open_at_end")) for t in trades)}
    closed.sort(key=lambda t: (t["exit_time"] or t["entry_time"], t["symbol"]))
    rs = [float(t["r_multiple"]) for t in closed]
    gross_wins = sum(x for x in rs if x > 0)
    gross_losses = -sum(x for x in rs if x < 0)
    return {"trades": len(rs),
            "win_rate_pct": round(sum(x > 0 for x in rs) / len(rs) * 100, 2),
            "profit_factor": round(gross_wins / gross_losses, 3) if gross_losses else None,
            "total_R": round(sum(rs), 3),
            "average_R": round(statistics.mean(rs), 4),
            "max_drawdown_R": _max_drawdown_r(rs),
            "open_at_end": sum(bool(t.get("open_at_end")) for t in trades)}


def by_side_metrics(trades):
    return {side: metric_set([t for t in trades if t["side"] == side])
            for side in ("LONG", "SHORT")}


def portfolio_simulation(trades, risk_per_trade=RISK_PER_TRADE, max_positions=5):
    """Realized-only illustrative portfolio with a strict concurrent-position cap."""
    closed = [t for t in trades if not t.get("open_at_end") and t.get("r_multiple") is not None]
    events = []
    for index, trade in enumerate(closed):
        events.append((int(trade["exit_time"]), 0, index, trade))  # exits before entries
        events.append((int(trade["entry_time"]), 1, index, trade))
    events.sort(key=lambda x: (x[0], x[1], x[2]))
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    active = {}
    accepted = set()
    skipped = 0
    max_active = 0
    for _, event_type, index, trade in events:
        key = (trade["symbol"], index)
        if event_type == 1:
            same_symbol_open = any(v["symbol"] == trade["symbol"] for v in active.values())
            if len(active) >= max_positions or same_symbol_open:
                skipped += 1
                continue
            active[index] = {"symbol": trade["symbol"],
                             "risk_cash": equity * risk_per_trade}
            accepted.add(index)
            max_active = max(max_active, len(active))
        elif index in accepted and index in active:
            risk_cash = active.pop(index)["risk_cash"]
            equity += risk_cash * float(trade["r_multiple"])
            peak = max(peak, equity)
            if peak > 0:
                max_dd = min(max_dd, (equity / peak) - 1.0)
    return {"assumed_risk_per_trade_pct": round(risk_per_trade * 100, 3),
            "max_concurrent_positions": max_positions,
            "trades_taken": len(accepted), "trades_skipped_capacity": skipped,
            "max_observed_concurrent_positions": max_active,
            "ending_equity_multiple": round(equity, 5),
            "realized_return_pct": round((equity - 1.0) * 100, 2),
            "realized_only_drawdown_pct": round(max_dd * 100, 2),
            "limitation": "Realized-only equity; excludes open PnL, funding, liquidation, and intrabar portfolio mark-to-market."}


def symbol_metrics(trades):
    out = {}
    for symbol in sorted({t["symbol"] for t in trades}):
        subset = [t for t in trades if t["symbol"] == symbol]
        out[symbol] = {"all": metric_set(subset), "by_side": by_side_metrics(subset)}
    return out


def write_csv(path, rows):
    fields = ["variant", "symbol", "side", "entry_time", "exit_time", "entry", "exit",
              "risk_pct", "net_return", "r_multiple", "exit_reason", "open_at_end"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--symbols", type=int, default=MAX_SYMBOLS)
    parser.add_argument("--min-turnover", type=float, default=MIN_24H_TURNOVER_USDT)
    parser.add_argument("--max-positions", type=int, default=5)
    parser.add_argument("--include-tokenized-markets", action="store_true",
                        help="include stock/commodity wrapper contracts in the research universe")
    parser.add_argument("--output", default="reports")
    args = parser.parse_args()
    if args.days < 30:
        parser.error("--days must be at least 30")
    if args.max_positions < 1:
        parser.error("--max-positions must be >= 1")

    os.makedirs(args.output, exist_ok=True)
    client = KCEXClient()
    returned_universe = fetch_universe(client, args.symbols, args.min_turnover)
    excluded_tokenized = []
    if args.include_tokenized_markets:
        universe = returned_universe
    else:
        universe = []
        for item in returned_universe:
            if is_tokenized_noncrypto(item.get("api_symbol", item.get("symbol", ""))):
                excluded_tokenized.append(item.get("api_symbol", item.get("symbol", "")))
            else:
                universe.append(item)
    end_ts = int(time.time())
    test_start = end_ts - args.days * 86400
    warmup_start = test_start - 240 * 86400
    split_ts = test_start + int(args.days * 0.70) * 86400
    all_trades = []
    data_audit = {}

    for number, item in enumerate(universe, 1):
        symbol = item["api_symbol"]
        try:
            rows = fetch_4h_history(client, symbol, args.days + 240)
            rows = [r for r in rows if warmup_start <= int(r["time"]) < end_ts]
            rows.sort(key=lambda r: int(r["time"]))
            unique = {}
            for row in rows:
                unique[int(row["time"])] = row
            rows = [unique[t] for t in sorted(unique)]
            if len(rows) < 6 * 210:
                data_audit[symbol] = {"status": "excluded", "reason": "insufficient_history",
                                      "four_hour_rows": len(rows)}
                print(f"[{number}/{len(universe)}] {symbol}: insufficient history ({len(rows)} bars)")
                continue
            core_rows = sum(test_start <= int(r["time"]) < end_ts for r in rows)
            expected_core = args.days * 6
            coverage = core_rows / max(1, expected_core) * 100.0
            data_audit[symbol] = {"status": "included", "four_hour_rows": len(rows),
                                  "test_window_4h_rows": core_rows,
                                  "expected_test_window_4h_rows": expected_core,
                                  "test_window_coverage_pct": round(coverage, 2),
                                  "four_hour_gaps": sum(1 for j in range(1, len(rows))
                                      if int(rows[j]["time"]) - int(rows[j-1]["time"]) != 14400)}
            if coverage < 95.0:
                data_audit[symbol]["status"] = "excluded"
                data_audit[symbol]["reason"] = "test_window_coverage_below_95pct"
                print(f"[{number}/{len(universe)}] {symbol}: excluded, coverage={coverage:.1f}%")
                continue

            symbol_count = 0
            for variant in VARIANTS:
                trades = run_symbol(symbol, rows, variant=variant)
                # Only entries in the advertised test window count in its results.
                trades = [t for t in trades if t["entry_time"] >= test_start]
                all_trades.extend(trades)
                symbol_count += sum(not t.get("open_at_end") for t in trades)
            print(f"[{number}/{len(universe)}] {symbol}: data={len(rows)} bars | closed trades across variants={symbol_count}")
        except Exception as exc:
            data_audit[symbol] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            print(f"[{number}/{len(universe)}] {symbol}: ERROR {exc}")

    included_count = sum(x.get("status") == "included" for x in data_audit.values())
    if included_count == 0:
        raise SystemExit(
            "BACKTEST ABORTED: no symbol supplied sufficient valid 4h history. "
            "No performance report was written; check the market-data diagnostic artifact."
        )

    variants_report = {}
    comparison_rows = []
    for variant, spec in VARIANTS.items():
        trades = [t for t in all_trades if t["variant"] == variant]
        closed = [t for t in trades if not t.get("open_at_end")]
        is_trades = [t for t in closed if t["entry_time"] < split_ts]
        oos_trades = [t for t in closed if t["entry_time"] >= split_ts]
        variants_report[variant] = {
            "description": spec["description"],
            "all_period": metric_set(trades),
            "in_sample_first_70pct": metric_set(is_trades),
            "out_of_sample_last_30pct": metric_set(oos_trades),
            "by_side": by_side_metrics(trades),
            "portfolio_1pct_risk_max_positions": portfolio_simulation(
                trades, RISK_PER_TRADE, args.max_positions),
            "by_symbol": symbol_metrics(trades),
        }
        m = variants_report[variant]
        comparison_rows.append({"variant": variant,
            "all_trades": m["all_period"]["trades"],
            "all_win_rate_pct": m["all_period"]["win_rate_pct"],
            "all_profit_factor": m["all_period"]["profit_factor"],
            "all_total_R": m["all_period"]["total_R"],
            "is_profit_factor": m["in_sample_first_70pct"]["profit_factor"],
            "is_total_R": m["in_sample_first_70pct"]["total_R"],
            "oos_trades": m["out_of_sample_last_30pct"]["trades"],
            "oos_win_rate_pct": m["out_of_sample_last_30pct"]["win_rate_pct"],
            "oos_profit_factor": m["out_of_sample_last_30pct"]["profit_factor"],
            "oos_total_R": m["out_of_sample_last_30pct"]["total_R"],
            "long_total_R": m["by_side"]["LONG"]["total_R"],
            "short_total_R": m["by_side"]["SHORT"]["total_R"],
            "portfolio_return_pct": m["portfolio_1pct_risk_max_positions"]["realized_return_pct"]})

    report = {
        "period_days": args.days,
        "test_start_utc": datetime.fromtimestamp(test_start, timezone.utc).isoformat(),
        "test_end_utc": datetime.fromtimestamp(end_ts, timezone.utc).isoformat(),
        "in_sample_end_utc": datetime.fromtimestamp(split_ts, timezone.utc).isoformat(),
        "out_of_sample_period": "last 30% chronologically; no parameter selection on this segment",
        "symbols_requested": args.symbols,
        "symbols_returned_by_exchange": len(returned_universe),
        "symbols_scanned": len(universe),
        "symbols_excluded_as_stock_or_commodity_wrappers": excluded_tokenized,
        "include_tokenized_markets": bool(args.include_tokenized_markets),
        "symbols_included": sum(x.get("status") == "included" for x in data_audit.values()),
        "fees_per_side": FEE_RATE,
        "slippage_per_side": SLIPPAGE_RATE,
        "risk_per_trade": RISK_PER_TRADE,
        "portfolio_max_positions": args.max_positions,
        "variants": variants_report,
        "data_audit": data_audit,
        "method_notes": [
            "Both LONG and SHORT remain enabled in every variant.",
            "Baseline signal remains daily EMA50/EMA200 + 4h Donchian20 + 3xATR stop.",
            "Quality filters are research-only and do not alter bot.py live signals.",
            "ADX uses Wilder smoothing on completed daily candles; +DI/-DI must agree with trade side.",
            "Volume filter uses current closed 4h volume versus median of prior 20 bars; current bar is excluded from baseline median.",
            "Entry is next 4h open; adverse gap-through entries are rejected; stop gaps fill at the worse open.",
            "Open trades at the end are listed but excluded from closed-trade performance statistics.",
            "First 70% is in-sample descriptive; final 30% is chronological holdout and must not be used to tune parameters. A 30-day run is exploratory only and has a very small holdout.",
            "Portfolio simulation assumes 1% equity risk per accepted trade and a maximum concurrent-position cap; drawdown is realized-only.",
            "No funding or historical spread data is available; actual execution may be worse.",
        ],
    }

    report_path = os.path.join(args.output, f"report_{args.days}d.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    trades_path = os.path.join(args.output, f"trades_{args.days}d.csv")
    write_csv(trades_path, all_trades)
    comparison_path = os.path.join(args.output, f"comparison_{args.days}d.csv")
    with open(comparison_path, "w", newline="", encoding="utf-8") as handle:
        fields = list(comparison_rows[0]) if comparison_rows else ["variant"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparison_rows)
    print("\nVARIANT COMPARISON")
    for row in comparison_rows:
        print(json.dumps(row, ensure_ascii=False))
    print(f"\nSaved: {report_path}, {trades_path}, {comparison_path}")


if __name__ == "__main__":
    main()
