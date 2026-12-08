"""Minimal configuration required by kcex_client.py.
Copy the relevant settings into your main bot's config.py; do not overwrite
other bot settings.
"""
import os

API_BASES = [
    item.strip().rstrip("/")
    for item in os.getenv(
        "KCEX_API_BASES",
        "https://www.kcex.com/fapi/v1,https://api.kcex.com/api/v1",
    ).split(",")
    if item.strip()
]
HTTP_TIMEOUT_SECONDS = int(os.getenv("HTTP_TIMEOUT_SECONDS", "18"))
HTTP_RETRIES = max(1, int(os.getenv("HTTP_RETRIES", "4")))
MAX_REQUESTS_PER_SECOND = float(os.getenv("MAX_REQUESTS_PER_SECOND", "6"))
