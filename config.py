import os

# Market prices and candles are sourced from Binance USD-M Futures.
# KCEX is used only as a conservative contract-symbol allowlist.
DATA_SOURCE = "BINANCE_USDM"
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
MIN_TURNOVER_USDT = float(os.getenv("MIN_TURNOVER_USDT", "5000000"))
MIN_QUALITY_SCORE = float(os.getenv("MIN_QUALITY_SCORE", "75"))
MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "80"))
MAX_SIGNALS_PER_SCAN = int(os.getenv("MAX_SIGNALS_PER_SCAN", "4"))
COOLDOWN_MINUTES = int(os.getenv("COOLDOWN_MINUTES", "90"))
SCAN_INTERVAL_MINUTES = int(os.getenv("SCAN_INTERVAL_MINUTES", "5"))
TRACKING_ENABLED = os.getenv("TRACKING_ENABLED", "true").lower() == "true"
TRACK_MAX_HOURS = int(os.getenv("TRACK_MAX_HOURS", "12"))
STATE_FILE = "state.json"
HTTP_TIMEOUT = 15
