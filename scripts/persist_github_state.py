"""Safely merge a GitHub Actions run's state.json into the latest main branch.

The scan snapshot is saved outside the checkout first. Each retry fetches and
resets to the newest origin/main, merges JSON records with state_manager's
field-aware merger, then commits and pushes a fast-forward update. No rebase is
performed on state.json, so simultaneous remote edits do not create conflict
markers or maintain retired TP/SL tracking records.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run(args: list[str], *, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd or ROOT, text=True, capture_output=True, check=check)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def merge_state_documents(remote: dict[str, Any], scanned: dict[str, Any]) -> dict[str, Any]:
    """Expose the application's field-aware state merge for tests and reuse."""
    from state_manager import _merge_state
    return _merge_state(remote, scanned)


def _merge_signal_log(latest: Path, scanned: Path) -> None:
    """Union the remote and scanned signal journals (rows with results win)."""
    if not scanned.is_file():
        return
    import signal_log
    remote_rows = signal_log.read_rows(str(latest)) if latest.is_file() else []
    scanned_rows = signal_log.read_rows(str(scanned))
    signal_log.write_rows(signal_log.merge_rows(remote_rows, scanned_rows), str(latest))


def persist_state(remote: str = "origin", branch: str = "main", attempts: int = 5) -> bool:
    state_path = ROOT / "state.json"
    if not state_path.is_file():
        print("STATE SAVE SKIPPED | state.json was not created by this run")
        return False

    # Keep the state produced by this scan safe while the working tree is reset.
    with tempfile.TemporaryDirectory(prefix="kcex-state-") as temp_dir:
        snapshot = Path(temp_dir) / "scanned-state.json"
        shutil.copy2(state_path, snapshot)
        scanned_state = _read_json(snapshot)
        log_snapshot = Path(temp_dir) / "scanned-signals-log.csv"
        log_path_name = "signals_log.csv"
        if (ROOT / log_path_name).is_file():
            shutil.copy2(ROOT / log_path_name, log_snapshot)

        _run(["git", "config", "user.name", "github-actions[bot]"])
        _run(["git", "config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com"])

        for attempt in range(1, max(1, attempts) + 1):
            try:
                fetch = _run(["git", "fetch", remote, branch], check=False)
                if fetch.returncode:
                    raise RuntimeError(fetch.stderr.strip() or fetch.stdout.strip() or "git fetch failed")

                reset = _run(["git", "reset", "--hard", f"{remote}/{branch}"], check=False)
                if reset.returncode:
                    raise RuntimeError(reset.stderr.strip() or reset.stdout.strip() or "git reset failed")

                latest_path = ROOT / "state.json"
                if latest_path.is_file():
                    remote_state = _read_json(latest_path)
                else:
                    remote_state = {}

                merged = merge_state_documents(remote_state, scanned_state)
                merged["updated_at"] = int(time.time())
                temp_state = latest_path.with_suffix(".json.tmp")
                with temp_state.open("w", encoding="utf-8") as handle:
                    json.dump(merged, handle, ensure_ascii=False, indent=2, allow_nan=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_state, latest_path)

                _merge_signal_log(ROOT / log_path_name, log_snapshot)
                to_add = ["state.json"] + ([log_path_name] if (ROOT / log_path_name).is_file() else [])
                _run(["git", "add", "--", *to_add])
                diff = _run(["git", "diff", "--cached", "--quiet", "--", *to_add], check=False)
                if diff.returncode == 0:
                    print("STATE SAVE | merged state is already current; no commit needed")
                    return True
                if diff.returncode != 1:
                    raise RuntimeError(diff.stderr.strip() or "git diff check failed")

                _run(["git", "commit", "-m", "Update KCEX scanner state"])
                push = _run(["git", "push", remote, f"HEAD:{branch}"], check=False)
                if push.returncode == 0:
                    print(f"STATE SAVE SUCCESS | attempt={attempt}")
                    return True
                print(f"STATE PUSH RETRY | attempt={attempt}/{attempts} | {push.stderr.strip()}")
            except Exception as exc:
                print(f"STATE SAVE RETRY | attempt={attempt}/{attempts} | {type(exc).__name__}: {exc}")

            if attempt < attempts:
                time.sleep(min(2 * attempt, 8))

    raise RuntimeError(f"Could not persist state.json after {attempts} attempts")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--attempts", type=int, default=5)
    args = parser.parse_args()
    try:
        persist_state(args.remote, args.branch, args.attempts)
        return 0
    except Exception as exc:
        print(f"STATE SAVE FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
