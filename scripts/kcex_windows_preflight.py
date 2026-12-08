"""Read-only preflight for KCEX public futures endpoints.

This test does not send orders or Telegram messages. It only checks whether
this GitHub-hosted Windows runner can retrieve public contracts and tickers.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

BASES = (
    "https://www.kcex.com/fapi/v1",
    "https://api.kcex.com/api/v1",
)
PATHS = ("/contract/detail", "/contract/ticker")


def probe(url: str) -> tuple[bool, str]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            body = response.read(500_000).decode("utf-8", "replace")
            try:
                payload = json.loads(body)
            except json.JSONDecodeError:
                return False, f"HTTP {response.status}, response was not JSON"
            if isinstance(payload, dict) and payload.get("success") is False:
                return False, f"HTTP {response.status}, API rejected request: {payload.get('message') or payload.get('msg') or payload.get('code')}"
            return True, f"HTTP {response.status}, JSON response received"
    except urllib.error.HTTPError as exc:
        body = exc.read(400).decode("utf-8", "replace").replace("\n", " ")
        return False, f"HTTP {exc.code}: {body[:250]}"
    except Exception as exc:  # noqa: BLE001 - report the exact network failure
        return False, f"{type(exc).__name__}: {exc}"


def main() -> int:
    successes = 0
    for base in BASES:
        for path in PATHS:
            url = base + path
            ok, detail = probe(url)
            print(("PASS" if ok else "FAIL") + " " + url + " -> " + detail)
            successes += int(ok)
    if successes == 0:
        print(
            "\nKCEX denied both public endpoints from this Windows GitHub runner. "
            "The bot was NOT started; no stale or substitute market data was used."
        )
        return 1
    print(
        f"\nKCEX preflight passed for {successes}/4 endpoint checks. "
        "The existing bot will now run using its own KCEX client and validation."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
