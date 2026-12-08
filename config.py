import os

# Candles, prices and turnover come from the official public KCEX REST API (free, no key).
# Override with KCEX_API_BASES (comma-separated), e.g. a free Cloudflare Worker relay.
_DEFAULT_API_BASES = "https://api.kcex.com/api/v1,https://api.kcex.com/api/v3"
API_BASES = list(dict.fromkeys(
    x.strip().rstrip("/")
    for x in (os.getenv("KCEX_API_BASES") or _DEFAULT_API_BASES).split(",")
    if x.strip()
))
# Automatic fallback when KCEX itself is unreachable (KCEX blocks US IPs, GitHub runners are in the US).
# Same data format as the KCEX futures API. Set FALLBACK_API_BASES=none to disable.
_fb = (os.getenv("FALLBACK_API_BASES") or "https://contract.mexc.com/api/v1").strip()
FALLBACK_API_BASES = [] if _fb.lower() == "none" else [x.strip().rstrip("/") for x in _fb.split(",") if x.strip()]
HTTP_RETRIES = int(os.getenv("HTTP_RETRIES", "3"))
MAX_REQUESTS_PER_SECOND = float(os.getenv("MAX_REQUESTS_PER_SECOND", "6"))
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

MIN_TURNOVER_USDT = float(os.getenv("MIN_TURNOVER_USDT", "10000000"))   # 24h volume > 10M
MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "300"))
MAX_SIGNALS_PER_SCAN = int(os.getenv("MAX_SIGNALS_PER_SCAN", "4"))
COOLDOWN_MINUTES = int(os.getenv("COOLDOWN_MINUTES", "180"))

# Support / resistance logic
MIN_LEVEL_SCORE = float(os.getenv("MIN_LEVEL_SCORE", "3"))   # 1h pivot=1, 4h pivot=2
NEAR_ATR = float(os.getenv("NEAR_ATR", "0.5"))               # price this close to level => early (market) signal
LIMIT_MAX_ATR = float(os.getenv("LIMIT_MAX_ATR", "2.0"))     # farther than this => no signal
SL_BUFFER_ATR = float(os.getenv("SL_BUFFER_ATR", "0.3"))
LIMIT_OFFSET_ATR = float(os.getenv("LIMIT_OFFSET_ATR", "0.15"))
MIN_RR = float(os.getenv("MIN_RR", "1.5"))
MIN_RISK_PCT = float(os.getenv("MIN_RISK_PCT", "0.3"))
MAX_RISK_PCT = float(os.getenv("MAX_RISK_PCT", "5.0"))

# Tracking
TRACKING_ENABLED = os.getenv("TRACKING_ENABLED", "true").lower() == "true"
PENDING_HOURS = int(os.getenv("PENDING_HOURS", "8"))
TRACK_MAX_HOURS = int(os.getenv("TRACK_MAX_HOURS", "24"))

WORKERS = int(os.getenv("WORKERS", "6"))
SCAN_DEADLINE_SECONDS = int(os.getenv("SCAN_DEADLINE_SECONDS", "420"))
STATE_FILE = "state.json"
HTTP_TIMEOUT = 15
