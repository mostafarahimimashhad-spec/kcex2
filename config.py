"""Configuration for the daily-regime / 4-hour trend-following bot."""
import os

API_BASES = [x.strip().rstrip("/") for x in os.getenv("KCEX_API_BASES", "https://api.kcex.com/api/v1").split(",") if x.strip()]
_fallback = os.getenv("FALLBACK_API_BASES", "https://contract.mexc.com/api/v1")
FALLBACK_API_BASES = [] if _fallback.lower() == "none" else [x.strip().rstrip("/") for x in _fallback.split(",") if x.strip()]
HTTP_RETRIES = int(os.getenv("HTTP_RETRIES", "2"))
HTTP_TIMEOUT = int(os.getenv("HTTP_TIMEOUT_SECONDS", "20"))
MAX_REQUESTS_PER_SECOND = float(os.getenv("MAX_REQUESTS_PER_SECOND", "2"))
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
MIN_24H_TURNOVER_USDT = float(os.getenv("MIN_24H_TURNOVER_USDT", "5000000"))
MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "30"))
RISK_PER_TRADE = float(os.getenv("RISK_PER_TRADE", "0.01"))
FEE_RATE = float(os.getenv("FEE_RATE", "0.0006"))
SLIPPAGE_RATE = float(os.getenv("SLIPPAGE_RATE", "0.0003"))
INITIAL_EQUITY = float(os.getenv("INITIAL_EQUITY", "1000"))
