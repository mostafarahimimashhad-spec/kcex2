"""Save the bot's state files (state.json, signals_log.csv, ...) back to the repo.

Standalone version: it needs no other project module. Runs are serialized by the
workflow's `concurrency` group, so the newest scan snapshot simply wins.
Each attempt fetches and resets to the newest origin/main, restores the snapshot
of the files, commits and pushes (retrying if somebody pushed in between).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILES = ["state.json", "signals_log.csv", "indicator_votes.csv"]


def run(args: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=check)


def persist(files: list[str], remote: str, branch: str, attempts: int) -> bool:
    present = [name for name in files if (ROOT / name).is_file()]
    if not present:
        print("STATE SAVE SKIPPED | no state files were created by this run")
        return False
    with tempfile.TemporaryDirectory(prefix="bot-state-") as temp:
        snapshot = Path(temp)
        for name in present:
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        run(["git", "config", "user.name", "github-actions[bot]"])
        run(["git", "config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com"])
        for attempt in range(1, max(1, attempts) + 1):
            fetch = run(["git", "fetch", remote, branch])
            if fetch.returncode == 0:
                reset = run(["git", "reset", "--hard", f"{remote}/{branch}"])
            if fetch.returncode != 0 or reset.returncode != 0:
                print(f"STATE SAVE RETRY | attempt={attempt}/{attempts} | git fetch/reset failed")
            else:
                for name in present:
                    destination = ROOT / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(snapshot / name, destination)
                run(["git", "add", "--", *present])
                diff = run(["git", "diff", "--cached", "--quiet", "--", *present])
                if diff.returncode == 0:
                    print("STATE SAVE | nothing changed; no commit needed")
                    return True
                commit = run(["git", "commit", "-m", "Update bot state"])
                if commit.returncode != 0:
                    print(f"STATE SAVE RETRY | attempt={attempt}/{attempts} | {commit.stderr.strip()}")
                else:
                    push = run(["git", "push", remote, f"HEAD:{branch}"])
                    if push.returncode == 0:
                        print(f"STATE SAVE SUCCESS | attempt={attempt} | files={','.join(present)}")
                        return True
                    print(f"STATE PUSH RETRY | attempt={attempt}/{attempts} | {push.stderr.strip()[:200]}")
            if attempt < attempts:
                time.sleep(min(2 * attempt, 8))
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--files", nargs="*", default=DEFAULT_FILES)
    args = parser.parse_args()
    ok = persist(args.files, args.remote, args.branch, args.attempts)
    if not ok and any((ROOT / name).is_file() for name in args.files):
        print("STATE SAVE FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
