"""Rate-limit-aware, text-only Telegram delivery for KCEX alerts."""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

import config


class TelegramRateLimitError(RuntimeError):
    """Telegram returned 429; caller should retain the queued notification."""
    def __init__(self, retry_after: int = 0):
        self.retry_after = max(0, int(retry_after or 0))
        super().__init__(f"Telegram rate limited; retry after {self.retry_after}s")


def send_message(text: str) -> None:
    if not config.TELEGRAM_TOKEN or not config.TELEGRAM_CHAT_ID:
        raise RuntimeError("TELEGRAM_TOKEN and TELEGRAM_CHAT_ID secrets are required")
    url = f"https://api.telegram.org/bot{config.TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": config.TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": "true",
    }
    request = urllib.request.Request(
        url, data=urllib.parse.urlencode(payload).encode("utf-8"), method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        if exc.code == 429:
            retry_after = 0
            try:
                data = json.loads(body)
                retry_after = data.get("parameters", {}).get("retry_after", 0)
            except (ValueError, AttributeError):
                pass
            raise TelegramRateLimitError(retry_after) from exc
        raise RuntimeError(f"Telegram HTTP {exc.code}: {body[:500]}") from exc
    if not result.get("ok"):
        parameters = result.get("parameters", {}) or {}
        if result.get("error_code") == 429:
            raise TelegramRateLimitError(parameters.get("retry_after", 0))
        raise RuntimeError(f"Telegram API error: {result}")
