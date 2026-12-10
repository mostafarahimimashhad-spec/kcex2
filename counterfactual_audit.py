"""All-eligible-evaluation journal and two-sided ATR counterfactual replay.

Each evaluation receives independent LONG and SHORT paths. The path uses a
fixed 1.5 ATR initial stop and 1/2/3 ATR targets. Target allocation and the
move-to-break-even rule mirror the bot's configured 40/30/30 management.
All prices are gross of fees and slippage; missing 5m candles are never filled.
"""
from __future__ import annotations

import csv
import gzip
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
import evaluation_log
from analysis_engine import LONG, NEUTRAL, SHORT

HORIZONS = ((1, 12), (4, 48), (24, 288))  # hours, 5m bars
VOTE_TO_CODE = {LONG: 1, NEUTRAL: 0, SHORT: -1}

EVALUATION_FIELDS = [
    "evaluation_id", "evaluation_time_utc", "symbol", "turnover_usdt", "price",
    "accepted", "selected", "direction", "rejection_reason", "detail",
    "weighted_long_pct", "weighted_short_pct", "trend_pct", "quality_score",
    "valid_indicator_votes", "long_vote_count", "short_vote_count",
    "neutral_vote_count", "missing_vote_count", "total_vote_slots",
    "atr_15m", "atr_pct", "support_level", "resistance_level",
    "support_distance_atr", "resistance_distance_atr", "last_15m_volume",
    "avg_15m_volume_20", "volume_ratio_20", "symbol_change_pct",
    "market_median_change", "market_breadth_pct", "utc_hour", "utc_weekday",
    "fwd_return_pct_1h", "fwd_return_pct_4h", "fwd_return_pct_24h",
]
EVALUATION_FIELDS += evaluation_log.VOTE_FIELDS

COUNTERFACTUAL_BASE_FIELDS = [
    "evaluation_id", "evaluation_time_utc", "symbol", "turnover_usdt", "entry",
    "atr_15m", "direction", "accepted", "selected", "rejection_reason",
]
COUNTERFACTUAL_FIELDS = list(COUNTERFACTUAL_BASE_FIELDS)
for _hours, _bars in HORIZONS:
    _prefix = f"h{_hours}"
    COUNTERFACTUAL_FIELDS.extend([
        f"{_prefix}_data_status", f"{_prefix}_result", f"{_prefix}_tp_hit",
        f"{_prefix}_gross_r", f"{_prefix}_remaining_size",
        f"{_prefix}_forward_return_pct", f"{_prefix}_horizon_close",
        f"{_prefix}_max_favorable_r", f"{_prefix}_max_adverse_r",
        f"{_prefix}_exit_time_utc", f"{_prefix}_exit_price",
    ])


def _number(value: Any) -> float | None:
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _new_r_stats() -> dict[str, float]:
    return {"n": 0, "wins": 0, "sum_r": 0.0, "gross_profit": 0.0, "gross_loss": 0.0,
            "tp1": 0, "tp2": 0, "tp3": 0, "sl": 0, "be": 0}


def _has_valid_counterfactual_r(result: dict[str, Any]) -> bool:
    status = str(result.get("data_status") or "")
    return status == "OK" or status.startswith("EXITED_BEFORE_")


def _add_r(stats: dict[str, float], result: dict[str, Any]) -> None:
    if not _has_valid_counterfactual_r(result):
        return
    r = _number(result.get("gross_r"))
    if r is None:
        return
    stats["n"] += 1
    stats["wins"] += int(r > 0)
    stats["sum_r"] += r
    stats["gross_profit"] += max(0.0, r)
    stats["gross_loss"] += max(0.0, -r)
    tp_hit = int(result.get("tp_hit") or 0)
    stats["tp1"] += int(tp_hit >= 1)
    stats["tp2"] += int(tp_hit >= 2)
    stats["tp3"] += int(tp_hit >= 3)
    stats["sl"] += int(result.get("result") == "SL")
    stats["be"] += int(result.get("result") == "BE")


def _stats_row(stats: dict[str, float]) -> dict[str, Any]:
    n = int(stats["n"])
    gp, gl = float(stats["gross_profit"]), float(stats["gross_loss"])
    return {
        "samples": n,
        "positive_R_pct": round(float(stats["wins"]) / n * 100.0, 4) if n else "",
        "avg_gross_r": round(float(stats["sum_r"]) / n, 6) if n else "",
        "profit_factor": round(gp / gl, 6) if gl else ("inf" if gp else ""),
        "tp1_or_better": int(stats["tp1"]), "tp2_or_better": int(stats["tp2"]),
        "tp3": int(stats["tp3"]), "sl": int(stats["sl"]), "be": int(stats["be"]),
    }


def _bucket(value: Any, edges: tuple[float, ...], labels: tuple[str, ...]) -> str:
    x = _number(value)
    if x is None:
        return "NA"
    for edge, label in zip(edges, labels):
        if x < edge:
            return label
    return labels[-1] if labels else "NA"


def _vote_bucket(votes: dict[str, Any], timeframe: str, direction: str) -> str:
    vals = [v for k, v in votes.items() if k.startswith(timeframe + ":") and v in (LONG, SHORT, NEUTRAL)]
    if not vals:
        return "NA"
    share = vals.count(direction) / len(vals) * 100.0
    return _bucket(share, (40, 50, 60, 70, 80, 90),
                   ("<40", "40-50", "50-60", "60-70", "70-80", "80-90", "90-100"))


class CounterfactualAudit:
    """Stream compressed all-evaluation and counterfactual rows to disk."""

    def __init__(self, output_dir: str | Path, datasets: dict[str, Any], start_ts: int, end_ts: int,
                 sl_atr: float = 1.5, tp_atr: tuple[float, float, float] = (1.0, 2.0, 3.0)):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.datasets = datasets
        self.start_ts = int(start_ts)
        self.end_ts = int(end_ts)
        self.split_ts = self.start_ts + (self.end_ts - self.start_ts) // 2
        self.sl_atr = float(sl_atr)
        self.tp_atr = tuple(float(x) for x in tp_atr)
        if self.sl_atr <= 0 or len(self.tp_atr) != 3 or any(x <= 0 for x in self.tp_atr):
            raise ValueError("Counterfactual ATR multiples must be positive; exactly 3 targets required")
        allocations = tuple(float(x) for x in config.TP_ALLOCATION)
        if len(allocations) != 3 or any(x < 0 for x in allocations) or sum(allocations) <= 0:
            allocations = (0.40, 0.30, 0.30)
        total = sum(allocations)
        self.allocations = tuple(x / total for x in allocations)
        self.move_to_be = bool(config.TRACK_MOVE_SL_TO_BE_AFTER_TP1)

        self._eval_path = self.output_dir / "all_evaluations.csv.gz"
        self._cf_path = self.output_dir / "counterfactual_results.csv.gz"
        self._eval_fh = gzip.open(self._eval_path, "wt", encoding="utf-8", newline="", compresslevel=6)
        self._cf_fh = gzip.open(self._cf_path, "wt", encoding="utf-8", newline="", compresslevel=6)
        self._eval_writer = csv.DictWriter(self._eval_fh, fieldnames=EVALUATION_FIELDS, extrasaction="ignore")
        self._cf_writer = csv.DictWriter(self._cf_fh, fieldnames=COUNTERFACTUAL_FIELDS, extrasaction="ignore")
        self._eval_writer.writeheader()
        self._cf_writer.writeheader()

        self.evaluation_count = 0
        self.counterfactual_count = 0
        self.baselines: dict[tuple[int, str, str], dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0})
        self.indicator_stats: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        self.symbol_indicator_stats: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}
        self.symbol_baselines: dict[tuple[str, int, str, str], dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0})
        self.filter_stats: dict[tuple[str, str, int, str], dict[str, float]] = defaultdict(_new_r_stats)
        self.context_stats: dict[tuple[str, str, int, str], dict[str, float]] = defaultdict(_new_r_stats)
        self.vote_totals: dict[str, dict[str, int]] = defaultdict(lambda: {"long": 0, "short": 0, "neutral": 0, "missing": 0})

    @staticmethod
    def _parse_time(row: dict[str, Any]) -> int:
        raw = str(row.get("evaluation_time_utc") or "")
        try:
            return int(datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp())
        except (ValueError, TypeError):
            return 0

    def _simulate_direction(self, series: Any, bar_index: int, entry: float, atr_value: float,
                            direction: str) -> dict[int, dict[str, Any]]:
        """One forward pass produces 1h/4h/24h snapshots for one side."""
        horizon_bars = dict(HORIZONS)
        max_bars = max(horizon_bars.values())
        risk_distance = self.sl_atr * atr_value
        sign = 1.0 if direction == LONG else -1.0
        initial_stop = entry - sign * risk_distance
        targets = [entry + sign * atr_value * multiple for multiple in self.tp_atr]
        stop_price = initial_stop
        tp_hit = 0
        realized_r = 0.0
        remaining = 1.0
        closed = False
        close_result = ""
        exit_price: float | None = None
        exit_time: int | None = None
        moved_stop_at: int | None = None
        max_favorable = 0.0
        max_adverse = 0.0
        snapshots: dict[int, dict[str, Any]] = {}
        base_time = int(series.times[bar_index])

        for k in range(1, max_bars + 1):
            idx = bar_index + k
            expected_time = base_time + k * 300
            if idx >= len(series) or int(series.times[idx]) != expected_time or expected_time + 300 > self.end_ts:
                missing_status = (
                    "DATA_GAP" if idx < len(series) and int(series.times[idx]) != expected_time
                    else "HORIZON_NOT_AVAILABLE"
                )
                for hours, bars in HORIZONS:
                    if bars >= k and hours not in snapshots:
                        if closed:
                            snapshots[hours] = {
                                "data_status": "EXITED_BEFORE_DATA_GAP" if missing_status == "DATA_GAP"
                                else "EXITED_BEFORE_HORIZON_END",
                                "result": close_result, "tp_hit": tp_hit,
                                "gross_r": realized_r, "remaining_size": 0.0,
                                "max_favorable_r": max_favorable, "max_adverse_r": max_adverse,
                                "exit_time_utc": datetime.fromtimestamp(exit_time, timezone.utc).isoformat(timespec="seconds") if exit_time else "",
                                "exit_price": exit_price if exit_price is not None else "",
                            }
                        else:
                            snapshots[hours] = {"data_status": missing_status}
                break

            high = float(series.highs[idx])
            low = float(series.lows[idx])
            close = float(series.closes[idx])
            if not closed:
                if direction == LONG:
                    favorable = (high - entry) / risk_distance
                    adverse = (entry - low) / risk_distance
                else:
                    favorable = (entry - low) / risk_distance
                    adverse = (high - entry) / risk_distance
                max_favorable = max(max_favorable, favorable)
                max_adverse = max(max_adverse, adverse)

            if not closed:
                # Match tracker.evaluate(): stop wins an ambiguous stop/target bar.
                while True:
                    stop_testable = moved_stop_at is None or k > moved_stop_at
                    stop_hit = stop_testable and ((low <= stop_price) if direction == LONG else (high >= stop_price))
                    next_target = targets[tp_hit] if tp_hit < len(targets) else None
                    target_hit = next_target is not None and ((high >= next_target) if direction == LONG else (low <= next_target))
                    if stop_hit:
                        stop_r = (stop_price - entry) * sign / risk_distance
                        realized_r += remaining * stop_r
                        remaining = 0.0
                        closed = True
                        close_result = "BE" if tp_hit >= 1 and abs(stop_price - entry) <= 1e-12 else "SL"
                        exit_price = stop_price
                        exit_time = expected_time + 300
                        break
                    if target_hit:
                        allocation = min(remaining, self.allocations[tp_hit])
                        target_r = (next_target - entry) * sign / risk_distance
                        realized_r += allocation * target_r
                        remaining = max(0.0, remaining - allocation)
                        tp_hit += 1
                        if tp_hit == 1 and self.move_to_be:
                            stop_price = entry
                            moved_stop_at = k  # BE stop becomes testable on the next candle.
                        if tp_hit >= 3 or remaining <= 1e-12:
                            remaining = 0.0
                            closed = True
                            close_result = "TP3" if tp_hit >= 3 else f"TP{tp_hit}"
                            exit_price = next_target
                            exit_time = expected_time + 300
                            break
                        # OHLC does not reveal the order of multiple target
                        # touches; match tracker.evaluate() and take at most
                        # one partial target per candle.
                        break
                    break

            if k in horizon_bars.values():
                hours = next(h for h, n in HORIZONS if n == k)
                unrealized_r = (close - entry) * sign / risk_distance
                gross_r = realized_r if closed else realized_r + remaining * unrealized_r
                if closed:
                    result = close_result
                elif tp_hit > 0:
                    result = f"OPEN_TP{tp_hit}"
                else:
                    result = "OPEN"
                snapshots[hours] = {
                    "data_status": "OK", "result": result, "tp_hit": tp_hit,
                    "gross_r": gross_r, "remaining_size": remaining,
                    "forward_return_pct": (close / entry - 1.0) * 100.0 * sign,
                    "price_return_pct": (close / entry - 1.0) * 100.0,
                    "horizon_close": close,
                    "max_favorable_r": max_favorable, "max_adverse_r": max_adverse,
                    "exit_time_utc": datetime.fromtimestamp(exit_time, timezone.utc).isoformat(timespec="seconds") if exit_time else "",
                    "exit_price": exit_price if exit_price is not None else "",
                }
        return snapshots

    def _indicator_stat(self, key: tuple[str, str, int, str]) -> dict[str, Any]:
        if key not in self.indicator_stats:
            self.indicator_stats[key] = {
                "n": 0, "correct": 0, "n_long": 0, "correct_long": 0,
                "n_short": 0, "correct_short": 0, "r_n": 0, "r_sum": 0.0,
                "r_wins": 0, "r_profit": 0.0, "r_loss": 0.0,
            }
        return self.indicator_stats[key]

    def _symbol_indicator_stat(self, key: tuple[str, str, str, int, str]) -> dict[str, Any]:
        if key not in self.symbol_indicator_stats:
            self.symbol_indicator_stats[key] = {
                "n": 0, "correct": 0, "n_long": 0, "correct_long": 0,
                "n_short": 0, "correct_short": 0, "r_n": 0, "r_sum": 0.0,
                "r_wins": 0, "r_profit": 0.0, "r_loss": 0.0,
            }
        return self.symbol_indicator_stats[key]

    def record(self, row: dict[str, Any], series: Any, bar_index: int) -> None:
        """Record one pipeline evaluation plus both counterfactual directions."""
        self.evaluation_count += 1
        votes = row.get("indicator_votes") or {}
        stamp = self._parse_time(row)
        split = "first" if stamp < self.split_ts else "second"
        entry = _number(row.get("price"))
        atr_value = _number(row.get("atr_15m"))
        raw_votes: dict[str, int | str] = {}
        counts = {"long": 0, "short": 0, "neutral": 0, "missing": 0}
        for key in evaluation_log.VOTE_KEYS:
            value = votes.get(key)
            code = VOTE_TO_CODE.get(value)
            raw_votes[f"vote_{key.replace(':', '_')}"] = "" if code is None else code
            if value == LONG:
                counts["long"] += 1
                self.vote_totals[key]["long"] += 1
            elif value == SHORT:
                counts["short"] += 1
                self.vote_totals[key]["short"] += 1
            elif value == NEUTRAL:
                counts["neutral"] += 1
                self.vote_totals[key]["neutral"] += 1
            else:
                counts["missing"] += 1
                self.vote_totals[key]["missing"] += 1

        forward: dict[int, float | None] = {h: None for h, _ in HORIZONS}
        side_results: dict[str, dict[int, dict[str, Any]]] = {LONG: {}, SHORT: {}}
        if entry is not None and atr_value is not None and atr_value > 0 and 0 <= bar_index < len(series):
            side_results[LONG] = self._simulate_direction(series, bar_index, entry, atr_value, LONG)
            side_results[SHORT] = self._simulate_direction(series, bar_index, entry, atr_value, SHORT)
            for hours, _ in HORIZONS:
                long_result = side_results[LONG].get(hours, {})
                if long_result.get("data_status") == "OK":
                    forward[hours] = _number(long_result.get("price_return_pct"))

        eval_out = {key: row.get(key, "") for key in EVALUATION_FIELDS if not key.startswith("vote_")}
        eval_out.update({
            "valid_indicator_votes": counts["long"] + counts["short"] + counts["neutral"],
            "long_vote_count": counts["long"], "short_vote_count": counts["short"],
            "neutral_vote_count": counts["neutral"], "missing_vote_count": counts["missing"],
            "total_vote_slots": len(evaluation_log.VOTE_KEYS),
            "fwd_return_pct_1h": forward[1] if forward[1] is not None else "",
            "fwd_return_pct_4h": forward[4] if forward[4] is not None else "",
            "fwd_return_pct_24h": forward[24] if forward[24] is not None else "",
        })
        eval_out.update(raw_votes)
        self._eval_writer.writerow(eval_out)

        symbol = str(row.get("symbol") or "")
        cf_base = {
            "evaluation_id": row.get("evaluation_id", ""),
            "evaluation_time_utc": row.get("evaluation_time_utc", ""),
            "symbol": symbol, "turnover_usdt": row.get("turnover_usdt", ""),
            "entry": entry if entry is not None else "", "atr_15m": atr_value if atr_value is not None else "",
            "accepted": bool(row.get("accepted")), "selected": bool(row.get("selected")),
            "rejection_reason": row.get("rejection_reason", ""),
        }
        feature_values = self._context_features(row, votes, stamp)
        # Base rates are counted once per evaluation, not once per simulated side.
        for hours, _ in HORIZONS:
            fwd = forward[hours]
            if fwd is not None and abs(fwd) > 1e-12:
                for base_direction, correct in ((LONG, fwd > 0), (SHORT, fwd < 0)):
                    base = self.baselines[(hours, split, base_direction)]
                    base["n"] += 1
                    base["correct"] += int(correct)
                    symbol_base = self.symbol_baselines[(symbol, hours, split, base_direction)]
                    symbol_base["n"] += 1
                    symbol_base["correct"] += int(correct)

        for direction in (LONG, SHORT):
            out = {**cf_base, "direction": direction}
            results = side_results.get(direction, {})
            for hours, _ in HORIZONS:
                result = results.get(hours, {"data_status": "NO_ATR_OR_PRICE"})
                prefix = f"h{hours}"
                for field in ("data_status", "result", "tp_hit", "gross_r", "remaining_size",
                              "forward_return_pct", "horizon_close", "max_favorable_r", "max_adverse_r",
                              "exit_time_utc", "exit_price"):
                    out[f"{prefix}_{field}"] = result.get(field, "")
            self._cf_writer.writerow(out)
            self.counterfactual_count += 1

            for hours, _ in HORIZONS:
                result = results.get(hours, {"data_status": "NO_ATR_OR_PRICE"})
                group = "ACCEPTED" if row.get("accepted") else str(row.get("rejection_reason") or "REJECTED")
                _add_r(self.filter_stats[(group, direction, hours, split)], result)
                for feature, value in feature_values.items():
                    _add_r(self.context_stats[(feature, value, hours, direction)], result)

        # Attribute forward-price direction and ATR-management R only to the
        # indicator's own direction; no conditioning on bot trade selection.
        for vote_key, vote in votes.items():
            if vote not in (LONG, SHORT):
                continue
            timeframe, name = vote_key.split(":", 1) if ":" in vote_key else ("other", vote_key)
            for hours, _ in HORIZONS:
                fwd = forward[hours]
                if fwd is None or abs(fwd) <= 1e-12:
                    continue
                correct = fwd > 0 if vote == LONG else fwd < 0
                cf_result = side_results.get(vote, {}).get(hours, {})
                stat = self._indicator_stat((timeframe, name, hours, split))
                stat["n"] += 1
                stat["correct"] += int(correct)
                if vote == LONG:
                    stat["n_long"] += 1
                    stat["correct_long"] += int(correct)
                else:
                    stat["n_short"] += 1
                    stat["correct_short"] += int(correct)
                if _has_valid_counterfactual_r(cf_result):
                    r_value = _number(cf_result.get("gross_r"))
                    if r_value is not None:
                        stat["r_n"] += 1
                        stat["r_sum"] += r_value
                        stat["r_wins"] += int(r_value > 0)
                        stat["r_profit"] += max(0.0, r_value)
                        stat["r_loss"] += max(0.0, -r_value)

                # Coin-level sample summaries use the same all-evaluation
                # population and the same side-specific base rate.
                symbol_stat = self._symbol_indicator_stat((symbol, timeframe, name, hours, split))
                symbol_stat["n"] += 1
                symbol_stat["correct"] += int(correct)
                if vote == LONG:
                    symbol_stat["n_long"] += 1
                    symbol_stat["correct_long"] += int(correct)
                else:
                    symbol_stat["n_short"] += 1
                    symbol_stat["correct_short"] += int(correct)
                if _has_valid_counterfactual_r(cf_result):
                    r_value = _number(cf_result.get("gross_r"))
                    if r_value is not None:
                        symbol_stat["r_n"] += 1
                        symbol_stat["r_sum"] += r_value
                        symbol_stat["r_wins"] += int(r_value > 0)
                        symbol_stat["r_profit"] += max(0.0, r_value)
                        symbol_stat["r_loss"] += max(0.0, -r_value)

    @staticmethod
    def _context_features(row: dict[str, Any], votes: dict[str, Any], stamp: int) -> dict[str, str]:
        turnover = row.get("turnover_usdt")
        atr_pct = row.get("atr_pct")
        volume_ratio = row.get("volume_ratio_20")
        support_dist = row.get("support_distance_atr")
        resistance_dist = row.get("resistance_distance_atr")
        hour = datetime.fromtimestamp(stamp, timezone.utc).hour if stamp else -1
        features = {
            "turnover_usdt": _bucket(turnover, (20e6, 50e6, 100e6), ("10-20M", "20-50M", "50-100M", "100M+")),
            "volume_ratio_20": _bucket(volume_ratio, (0.5, 1.0, 1.5, 2.0), ("<0.5", "0.5-1", "1-1.5", "1.5-2", "2+")),
            "atr_pct": _bucket(atr_pct, (0.5, 1.0, 2.0, 3.0), ("<0.5", "0.5-1", "1-2", "2-3", "3+")),
            "support_distance_atr": _bucket(support_dist, (0.5, 1.0, 2.0, 3.0), ("<0.5", "0.5-1", "1-2", "2-3", "3+")),
            "resistance_distance_atr": _bucket(resistance_dist, (0.5, 1.0, 2.0, 3.0), ("<0.5", "0.5-1", "1-2", "2-3", "3+")),
            "utc_hour": f"{hour:02d}" if hour >= 0 else "NA",
        }
        for tf in ("5m", "15m", "1h", "4h"):
            features[f"consensus_{tf}_long"] = _vote_bucket(votes, tf, LONG)
            features[f"consensus_{tf}_short"] = _vote_bucket(votes, tf, SHORT)
        return features

    def _baseline_counts(self, hours: int, split: str, direction: str) -> dict[str, int]:
        if split == "full":
            first = self.baselines[(hours, "first", direction)]
            second = self.baselines[(hours, "second", direction)]
            return {"n": first["n"] + second["n"],
                    "correct": first["correct"] + second["correct"]}
        return self.baselines[(hours, split, direction)]

    def _baseline_rate(self, hours: int, split: str, direction: str) -> float:
        item = self._baseline_counts(hours, split, direction)
        return item["correct"] / item["n"] if item["n"] else 0.0

    @staticmethod
    def _combine_indicator_stats(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
        keys = ("n", "correct", "n_long", "correct_long", "n_short", "correct_short",
                "r_n", "r_sum", "r_wins", "r_profit", "r_loss")
        return {key: first.get(key, 0) + second.get(key, 0) for key in keys}

    def _indicator_outputs(self) -> None:
        full_rows: list[dict[str, Any]] = []
        stability_rows: list[dict[str, Any]] = []
        feature_keys = sorted({(tf, name, hours) for tf, name, hours, _split in self.indicator_stats})

        for tf, name, hours in feature_keys:
            first = self.indicator_stats.get((tf, name, hours, "first"), {})
            second = self.indicator_stats.get((tf, name, hours, "second"), {})
            full = self._combine_indicator_stats(first, second)
            n = int(full["n"])
            n_long, n_short = int(full["n_long"]), int(full["n_short"])
            p_long = self._baseline_rate(hours, "full", LONG)
            p_short = self._baseline_rate(hours, "full", SHORT)
            expected = n_long * p_long + n_short * p_short
            variance = n_long * p_long * (1 - p_long) + n_short * p_short * (1 - p_short)
            z = (float(full["correct"]) - expected) / math.sqrt(variance) if variance > 0 else 0.0
            p_value = 0.5 * math.erfc(z / math.sqrt(2.0)) if z > 0 else 1.0
            accuracy = float(full["correct"]) / n if n else 0.0
            baseline = expected / n if n else 0.0
            full_rows.append({
                "timeframe": tf, "indicator": name, "horizon_hours": hours,
                "samples": n, "correct": int(full["correct"]),
                "accuracy_pct": round(accuracy * 100.0, 4),
                "baseline_pct": round(baseline * 100.0, 4),
                "edge_percentage_points": round((accuracy - baseline) * 100.0, 4),
                "long_samples": n_long,
                "long_accuracy_pct": round(int(full["correct_long"]) / n_long * 100.0, 4) if n_long else "",
                "short_samples": n_short,
                "short_accuracy_pct": round(int(full["correct_short"]) / n_short * 100.0, 4) if n_short else "",
                "counterfactual_r_samples": int(full["r_n"]),
                "avg_counterfactual_gross_r": round(float(full["r_sum"]) / int(full["r_n"]), 6) if full["r_n"] else "",
                "counterfactual_positive_R_pct": round(int(full["r_wins"]) / int(full["r_n"]) * 100.0, 4) if full["r_n"] else "",
                "counterfactual_profit_factor": round(float(full["r_profit"]) / float(full["r_loss"]), 6) if full["r_loss"] else ("inf" if full["r_profit"] else ""),
                "naive_one_sided_p_value": p_value,
                "test_note": "Normal approximation; overlapping symbol/time observations are dependent.",
            })

            half_values = []
            for period, stat in (("first_half", first), ("second_half", second)):
                count = int(stat.get("n", 0))
                side_l, side_s = int(stat.get("n_long", 0)), int(stat.get("n_short", 0))
                p_l = self._baseline_rate(hours, "first" if period == "first_half" else "second", LONG)
                p_s = self._baseline_rate(hours, "first" if period == "first_half" else "second", SHORT)
                expected_half = side_l * p_l + side_s * p_s
                base_half = expected_half / count if count else 0.0
                accuracy_half = int(stat.get("correct", 0)) / count if count else 0.0
                r_count = int(stat.get("r_n", 0))
                avg_r = float(stat.get("r_sum", 0.0)) / r_count if r_count else ""
                half_values.append({
                    "timeframe": tf, "indicator": name, "horizon_hours": hours,
                    "period": period, "samples": count,
                    "accuracy_pct": round(accuracy_half * 100.0, 4) if count else "",
                    "baseline_pct": round(base_half * 100.0, 4) if count else "",
                    "edge_percentage_points": round((accuracy_half - base_half) * 100.0, 4) if count else "",
                    "avg_counterfactual_gross_r": round(avg_r, 6) if avg_r != "" else "",
                })
                stability_rows.append(half_values[-1])

        # FDR/BH correction across the full-period indicator tests within each horizon.
        for hours in (h for h, _ in HORIZONS):
            group = [r for r in full_rows if r["horizon_hours"] == hours]
            ordered = sorted(group, key=lambda x: float(x["naive_one_sided_p_value"]))
            m = len(ordered)
            running = 1.0
            for rank in range(m, 0, -1):
                item = ordered[rank - 1]
                q = min(running, float(item["naive_one_sided_p_value"]) * m / rank)
                item["fdr_q_value"] = q
                running = q
        _write_dict_csv(self.output_dir / "indicator_edge_analysis.csv", full_rows)

        lookup = {(r["timeframe"], r["indicator"], r["horizon_hours"], r["period"]): r for r in stability_rows}
        merged = []
        for key in sorted({(r["timeframe"], r["indicator"], r["horizon_hours"]) for r in stability_rows}):
            first = lookup.get((*key, "first_half"), {})
            second = lookup.get((*key, "second_half"), {})
            e1 = _number(first.get("edge_percentage_points"))
            e2 = _number(second.get("edge_percentage_points"))
            merged.append({
                "timeframe": key[0], "indicator": key[1], "horizon_hours": key[2],
                "first_samples": first.get("samples", 0), "first_accuracy_pct": first.get("accuracy_pct", ""),
                "first_baseline_pct": first.get("baseline_pct", ""), "first_edge_pp": first.get("edge_percentage_points", ""),
                "first_avg_gross_r": first.get("avg_counterfactual_gross_r", ""),
                "second_samples": second.get("samples", 0), "second_accuracy_pct": second.get("accuracy_pct", ""),
                "second_baseline_pct": second.get("baseline_pct", ""), "second_edge_pp": second.get("edge_percentage_points", ""),
                "second_avg_gross_r": second.get("avg_counterfactual_gross_r", ""),
                "positive_edge_both_halves": bool(e1 is not None and e2 is not None and e1 > 0 and e2 > 0),
            })
        _write_dict_csv(self.output_dir / "indicator_stability.csv", merged)
        self._symbol_indicator_outputs()

    def _symbol_indicator_outputs(self) -> None:
        rows = []
        feature_keys = sorted({(symbol, tf, name, hours)
                               for symbol, tf, name, hours, _split in self.symbol_indicator_stats})
        for symbol, tf, name, hours in feature_keys:
            first = self.symbol_indicator_stats.get((symbol, tf, name, hours, "first"), {})
            second = self.symbol_indicator_stats.get((symbol, tf, name, hours, "second"), {})
            full = self._combine_indicator_stats(first, second)
            n = int(full["n"])
            n_long, n_short = int(full["n_long"]), int(full["n_short"])
            def base_rate(side: str) -> float:
                a = self.symbol_baselines[(symbol, hours, "first", side)]
                b = self.symbol_baselines[(symbol, hours, "second", side)]
                count = a["n"] + b["n"]
                return (a["correct"] + b["correct"]) / count if count else 0.0
            p_long, p_short = base_rate(LONG), base_rate(SHORT)
            expected = n_long * p_long + n_short * p_short
            baseline = expected / n if n else 0.0
            r_n = int(full["r_n"])
            rows.append({
                "symbol": symbol, "timeframe": tf, "indicator": name, "horizon_hours": hours,
                "samples": n, "accuracy_pct": round(int(full["correct"]) / n * 100.0, 4) if n else "",
                "baseline_pct": round(baseline * 100.0, 4) if n else "",
                "edge_percentage_points": round((int(full["correct"]) / n - baseline) * 100.0, 4) if n else "",
                "long_samples": n_long,
                "long_accuracy_pct": round(int(full["correct_long"]) / n_long * 100.0, 4) if n_long else "",
                "short_samples": n_short,
                "short_accuracy_pct": round(int(full["correct_short"]) / n_short * 100.0, 4) if n_short else "",
                "counterfactual_r_samples": r_n,
                "avg_counterfactual_gross_r": round(float(full["r_sum"]) / r_n, 6) if r_n else "",
                "counterfactual_positive_R_pct": round(int(full["r_wins"]) / r_n * 100.0, 4) if r_n else "",
                "counterfactual_profit_factor": round(float(full["r_profit"]) / float(full["r_loss"]), 6) if full["r_loss"] else ("inf" if full["r_profit"] else ""),
            })
        _write_dict_csv(self.output_dir / "indicator_symbol_analysis.csv", rows)

    def _group_outputs(self) -> None:
        filter_rows = []
        filter_keys = sorted({(group, direction, hours) for group, direction, hours, _split in self.filter_stats})
        for group, direction, hours in filter_keys:
            first = self.filter_stats.get((group, direction, hours, "first"), _new_r_stats())
            second = self.filter_stats.get((group, direction, hours, "second"), _new_r_stats())
            full = {key: first.get(key, 0) + second.get(key, 0) for key in _new_r_stats()}
            filter_rows.append({"group": group, "direction": direction, "horizon_hours": hours,
                                "period": "full", **_stats_row(full)})
            for split, stats in (("first", first), ("second", second)):
                filter_rows.append({"group": group, "direction": direction, "horizon_hours": hours,
                                    "period": split, **_stats_row(stats)})
        _write_dict_csv(self.output_dir / "filter_effectiveness.csv", filter_rows)

        context_rows = []
        for (feature, bucket, hours, direction), stats in sorted(self.context_stats.items()):
            context_rows.append({"feature": feature, "bucket": bucket, "horizon_hours": hours,
                                 "direction": direction, **_stats_row(stats)})
        _write_dict_csv(self.output_dir / "context_feature_analysis.csv", context_rows)

    def finalize(self) -> dict[str, Any]:
        if self._eval_fh.closed is False:
            self._eval_fh.close()
        if self._cf_fh.closed is False:
            self._cf_fh.close()
        self._indicator_outputs()
        self._group_outputs()
        vote_rows = []
        for key in sorted(self.vote_totals):
            counts = self.vote_totals[key]
            vote_rows.append({"timeframe": key.split(":", 1)[0], "indicator": key.split(":", 1)[1],
                              "long_votes": counts["long"], "short_votes": counts["short"],
                              "neutral_votes": counts["neutral"], "missing": counts["missing"],
                              "total_evaluations": self.evaluation_count})
        _write_dict_csv(self.output_dir / "indicator_vote_counts.csv", vote_rows)
        assumptions = {
            "evaluation_population": "Every symbol with a valid candle window and >= configured MIN_24H_TURNOVER_USDT; excluded symbols and below-turnover symbols are outside the evaluation population.",
            "entry": "Close of the latest completed 5m candle; first simulated candle is the next 5m candle.",
            "stop_atr_multiple": self.sl_atr,
            "target_atr_multiples": list(self.tp_atr),
            "target_allocations": list(self.allocations),
            "move_stop_to_break_even_after_tp1": self.move_to_be,
            "horizons_hours": [h for h, _ in HORIZONS],
            "ambiguous_candle_rule": "Stop wins if stop and next target are touched in the same OHLC candle; after TP1, BE stop is testable from the next candle.",
            "fees_and_slippage": "Counterfactual R is gross, excluding fees, spread and slippage.",
            "horizon_marking": "If neither SL nor TP3 has closed the position by a horizon, the remaining exposure is marked to market at that horizon close; gross_r equals realized target portions plus the unrealized remaining portion.",
            "missing_data": "No missing 5m candles are synthesized. Open positions at a gap/end are marked DATA_GAP or HORIZON_NOT_AVAILABLE; a position already fully closed before that point keeps its realized R as EXITED_BEFORE_DATA_GAP or EXITED_BEFORE_HORIZON_END, while horizon price return remains blank.",
            "indicator_accuracy": "Direction is judged by close-to-close forward price change; flat outcomes are excluded.",
            "baseline": "Always-long and always-short rates over the same eligible evaluation population, separated by half-year.",
            "significance": "Normal approximation with Benjamini-Hochberg q-values; repeated overlapping symbol/time samples are dependent, so p/q values are diagnostic only.",
        }
        with (self.output_dir / "counterfactual_config.json").open("w", encoding="utf-8") as handle:
            import json
            json.dump(assumptions, handle, ensure_ascii=False, indent=2)
        return {"all_evaluations": self.evaluation_count,
                "counterfactual_direction_rows": self.counterfactual_count,
                "evaluation_file": self._eval_path.name,
                "counterfactual_file": self._cf_path.name,
                "counterfactual_sl_atr": self.sl_atr,
                "counterfactual_tp_atr": list(self.tp_atr),
                "counterfactual_horizons_hours": [h for h, _ in HORIZONS]}


def _write_dict_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Field order is first-seen order; empty analysis sets still get a useful file.
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if not fields:
        fields = ["no_data"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
