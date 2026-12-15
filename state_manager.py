"""Atomic JSON state store for open-interest history and signal cooldowns."""

from __future__ import annotations

import json
import os
import time
import threading
from typing import Any

import config

_STATE_LOCK = threading.RLock()
STATE_SCHEMA_VERSION = 5
SIGNAL_MEMORY_RESET_VERSION = 1


def _normalize_symbol_key(value: str) -> str:
    return "".join(character for character in str(value).upper() if character.isalnum())


def _find_legacy_mapping_value(mapping: dict[str, Any], key: str) -> Any:
    normalized = _normalize_symbol_key(key)
    for old_key, value in mapping.items():
        if _normalize_symbol_key(old_key) == normalized:
            return value
    return None


def _clear_signal_journals_once() -> None:
    """Erase previous signal/outcome and indicator-vote history on migration."""
    try:
        import signal_log
        import evaluation_log

        signal_log.write_rows([])
        evaluation_log.write_rows([], evaluation_log.DEFAULT_PATH)
        print("SIGNAL MEMORY RESET | old signal history and vote journal cleared")
    except Exception as exc:
        # Do not silently retain stale files: surface the reset problem in logs.
        print(f"SIGNAL MEMORY RESET WARNING | {type(exc).__name__}: {exc}")


def _empty_state() -> dict[str, Any]:
    return {
        "open_interest": {}, "signals": {}, "tracked_signals": {}, "stats": {},
        "daily_signal_sequences": {},
        "active_batch_id": None, "completed_batches": [], "daily_reported_dates": [],
        "sl_lock": {}, "pause_until": 0.0, "last_scan_at": 0.0,
        "last_signal_or_heartbeat_at": 0.0,
        "schema_version": STATE_SCHEMA_VERSION,
        "signal_memory_reset_version": SIGNAL_MEMORY_RESET_VERSION,
    }


def load_state() -> dict[str, Any]:
    try:
        with open(config.STATE_FILE, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        state = loaded if isinstance(loaded, dict) else {}
    except (OSError, json.JSONDecodeError):
        state = {}

    try:
        reset_version = int(state.get("signal_memory_reset_version", 0) or 0)
    except (TypeError, ValueError):
        reset_version = 0

    if reset_version < SIGNAL_MEMORY_RESET_VERSION:
        # This is deliberately one-time: old positions/cooldowns cannot affect
        # the new reversed-output run, and the journals are reset only once.
        fresh = _empty_state()
        _clear_signal_journals_once()
        save_state(fresh)
        return fresh

    state.setdefault("open_interest", {})
    state.setdefault("signals", {})
    if not isinstance(state.get("daily_signal_sequences"), dict):
        state["daily_signal_sequences"] = {}
    if not isinstance(state.get("tracked_signals"), dict):
        state["tracked_signals"] = {}  # legacy list format
    if not isinstance(state.get("stats"), dict):
        state["stats"] = {}
    state.setdefault("active_batch_id", None)
    state.setdefault("completed_batches", [])
    if not isinstance(state.get("daily_reported_dates"), list):
        state["daily_reported_dates"] = []
    # The pullback "stand-by" stage was removed; drop any leftovers.
    state.pop("pending_setups", None)
    state["schema_version"] = STATE_SCHEMA_VERSION
    state.pop("discovery_signals", None)
    state.pop("radar_watchlist", None)
    state.pop("radar_watchlist_tombstones", None)
    return state


def _merge_tracked(current: Any, incoming: Any) -> dict[str, Any]:
    """Union of tracked signals; per id the record with the newest `rev` wins.

    Closed records are kept (until pruned) so a stale remote copy can never
    resurrect a trade that this run already closed.
    """
    merged: dict[str, Any] = {}
    for source in (current, incoming):
        if not isinstance(source, dict):
            continue
        for key, record in source.items():
            if not isinstance(record, dict):
                continue
            old = merged.get(key)
            if old is None:
                merged[key] = record
                continue
            try:
                new_rev, old_rev = float(record.get("rev", 0)), float(old.get("rev", 0))
            except (TypeError, ValueError):
                new_rev, old_rev = 0.0, 0.0
            closed_new = record.get("status") in {"closed", "cancelled"}
            closed_old = old.get("status") in {"closed", "cancelled"}
            if closed_new and not closed_old:
                merged[key] = record
            elif closed_old and not closed_new:
                continue
            elif new_rev >= old_rev:
                merged[key] = record
    return merged


def _merge_stats(current: Any, incoming: Any) -> dict[str, int]:
    result: dict[str, int] = {}
    for source in (current, incoming):
        if not isinstance(source, dict):
            continue
        for key, value in source.items():
            try:
                result[key] = max(result.get(key, 0), int(value))
            except (TypeError, ValueError):
                continue
    return result


def _merge_state(current: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge scanner state: OI history, cooldown timestamps, tracked signals, stats."""
    try:
        current_reset = int(current.get("signal_memory_reset_version", 0) or 0)
        incoming_reset = int(incoming.get("signal_memory_reset_version", 0) or 0)
    except (TypeError, ValueError):
        current_reset, incoming_reset = 0, 0
    if incoming_reset > current_reset:
        current = {}  # A newer explicit reset must beat every legacy state field.
    merged = dict(current)
    merged.update(incoming)
    values: dict[str, float] = {}
    for source in (current.get("signals", {}), incoming.get("signals", {})):
        if not isinstance(source, dict):
            continue
        for key, value in source.items():
            try:
                timestamp = float(value)
            except (TypeError, ValueError):
                continue
            values[key] = max(values.get(key, timestamp), timestamp)
    merged["signals"] = values
    oi = dict(current.get("open_interest", {})) if isinstance(current.get("open_interest"), dict) else {}
    if isinstance(incoming.get("open_interest"), dict):
        oi.update(incoming["open_interest"])
    merged["open_interest"] = oi
    merged["tracked_signals"] = _merge_tracked(current.get("tracked_signals"), incoming.get("tracked_signals"))
    daily_sequences: dict[str, int] = {}
    for source in (current.get("daily_signal_sequences", {}), incoming.get("daily_signal_sequences", {})):
        if isinstance(source, dict):
            for day, number in source.items():
                try:
                    daily_sequences[str(day)] = max(daily_sequences.get(str(day), 0), int(number))
                except (TypeError, ValueError):
                    continue
    merged["daily_signal_sequences"] = daily_sequences
    completed_batches = []
    for source in (current.get("completed_batches", []), incoming.get("completed_batches", [])):
        if isinstance(source, list):
            for batch_id in source:
                value = str(batch_id)
                if value and value not in completed_batches:
                    completed_batches.append(value)
    merged["completed_batches"] = completed_batches[-2000:]
    reported_dates: list[str] = []
    for source in (current.get("daily_reported_dates", []), incoming.get("daily_reported_dates", [])):
        if isinstance(source, list):
            for day in source:
                value = str(day)
                if value and value not in reported_dates:
                    reported_dates.append(value)
    merged["daily_reported_dates"] = sorted(reported_dates)[-400:]
    merged["stats"] = _merge_stats(current.get("stats"), incoming.get("stats"))
    locks: dict[str, float] = {}
    for source in (current.get("sl_lock"), incoming.get("sl_lock")):
        if isinstance(source, dict):
            for key, value in source.items():
                try:
                    locks[key] = max(locks.get(key, 0.0), float(value))
                except (TypeError, ValueError):
                    continue
    merged["sl_lock"] = locks
    try:
        merged["pause_until"] = max(float(current.get("pause_until") or 0), float(incoming.get("pause_until") or 0))
    except (TypeError, ValueError):
        merged["pause_until"] = 0.0
    merged["schema_version"] = STATE_SCHEMA_VERSION
    merged.pop("pending_setups", None)
    merged.pop("radar_watchlist", None)
    merged.pop("radar_watchlist_tombstones", None)
    merged.pop("discovery_signals", None)
    merged["updated_at"] = max(int(current.get("updated_at") or 0), int(incoming.get("updated_at") or 0))
    return merged


def save_state(state: dict[str, Any]) -> None:
    """Atomically persist scanner state while preserving cooldown timestamps."""
    target = config.STATE_FILE
    directory = os.path.dirname(os.path.abspath(target))
    os.makedirs(directory, exist_ok=True)
    temp = target + ".tmp"

    with _STATE_LOCK:
        current: dict[str, Any] = {}
        try:
            with open(target, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict):
                current = loaded
        except (OSError, json.JSONDecodeError):
            pass

        state["updated_at"] = int(time.time())
        persisted = _merge_state(current, state)
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(persisted, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, target)

        # Keep the caller's in-memory object coherent with the committed merge.
        state.clear()
        state.update(persisted)


def get_oi_change(state: dict[str, Any], symbol: str, current: float | None) -> float | None:
    if current is None or current <= 0:
        return None
    oi_state = state.setdefault("open_interest", {})
    old = oi_state.get(symbol)
    if old is None:
        old = _find_legacy_mapping_value(oi_state, symbol)
    oi_state[symbol] = current
    if old is None:
        return None
    try:
        old_value = float(old)
    except (TypeError, ValueError):
        return None
    if old_value <= 0:
        return None
    return (current / old_value - 1.0) * 100.0


def _canonical_direction(direction: str) -> str:
    value = str(direction).strip().upper()
    if value in {"LONG", "BUY"}:
        return "LONG"
    if value in {"SHORT", "SELL"}:
        return "SHORT"
    return value


def _canonical_symbol(symbol: str) -> str:
    return _normalize_symbol_key(symbol)


def signal_is_on_cooldown(state: dict[str, Any], symbol: str, direction: str) -> bool:
    """Suppress repeat alerts despite symbol separators or BUY/SELL aliases."""
    signal_state = state.get("signals", {})
    if not isinstance(signal_state, dict):
        return False

    wanted_symbol = _canonical_symbol(symbol)
    wanted_direction = _canonical_direction(direction)
    now = time.time()
    cooldown = max(0, int(config.SIGNAL_COOLDOWN_MINUTES))

    for key, value in signal_state.items():
        old_symbol, separator, old_direction = str(key).rpartition(":")
        if not separator:
            continue
        if (
            _canonical_symbol(old_symbol) == wanted_symbol
            and _canonical_direction(old_direction) == wanted_direction
        ):
            try:
                age_minutes = (now - float(value)) / 60.0
            except (TypeError, ValueError):
                continue
            if 0 <= age_minutes < cooldown:
                return True
    return False

def mark_signal_sent(state: dict[str, Any], symbol: str, direction: str) -> None:
    state.setdefault("signals", {})[f"{_canonical_symbol(symbol)}:{_canonical_direction(direction)}"] = time.time()




def symbol_sl_locked(state: dict[str, Any], symbol: str) -> bool:
    locks = state.get("sl_lock", {})
    if not isinstance(locks, dict):
        return False
    try:
        until = float(locks.get(_canonical_symbol(symbol), 0.0))
    except (TypeError, ValueError):
        return False
    return time.time() < until


def lock_symbol_after_sl(state: dict[str, Any], symbol: str) -> None:
    state.setdefault("sl_lock", {})[_canonical_symbol(symbol)] = time.time() + config.SYMBOL_SL_LOCK_HOURS * 3600


def trading_paused(state: dict[str, Any]) -> bool:
    try:
        return time.time() < float(state.get("pause_until") or 0)
    except (TypeError, ValueError):
        return False
