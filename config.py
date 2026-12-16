"""Configuration for the read-only, trend-aligned KCEX futures signal scanner."""

from __future__ import annotations

import os


def env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
        return value if value == value and abs(value) != float("inf") else default
    except (TypeError, ValueError):
        return default


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


# Official public KCEX REST API (free, no key). Override with KCEX_API_BASES
# (comma-separated), e.g. a free Cloudflare Worker relay if the firewall blocks GitHub.
API_BASES = [
    item.strip().rstrip("/")
    for item in (
        os.getenv("KCEX_API_BASES")
        or "https://api.kcex.com/api/v1,https://api.kcex.com/api/v3"
    ).split(",")
    if item.strip()
]
# Automatic fallback when KCEX is unreachable (KCEX blocks US IPs; GitHub runners are in the US).
# Same futures data format as KCEX. Set FALLBACK_API_BASES=none to disable.
_fb = (os.getenv("FALLBACK_API_BASES") or "https://contract.mexc.com/api/v1").strip()
FALLBACK_API_BASES = [] if _fb.lower() == "none" else [x.strip().rstrip("/") for x in _fb.split(",") if x.strip()]
FALLBACK_NAME = "MEXC"
# Default to MEXC public futures data because KCEX can return HTTP 403 to cloud runners.
# Values: MEXC (default), KCEX (try KCEX first then fallback), or AUTO (same behavior as KCEX).
MARKET_DATA_PROVIDER = os.getenv("MARKET_DATA_PROVIDER", "MEXC").strip().upper() or "MEXC"
if MARKET_DATA_PROVIDER not in {"MEXC", "KCEX", "AUTO"}:
    MARKET_DATA_PROVIDER = "MEXC"
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

# Bitcoin is never scanned or used as a filter. Extra bases can be excluded via env.
EXCLUDED_BASES = {
    x.strip().upper()
    for x in (os.getenv("EXCLUDED_BASES") or "BTC,WBTC,BTCDOM").split(",")
    if x.strip()
}


def is_excluded_symbol(symbol: str) -> bool:
    s = str(symbol or "").upper().replace("_", "").replace("/", "")
    base = s[:-4] if s.endswith("USDT") else s
    return base in EXCLUDED_BASES


# Universe and scheduling.
MIN_24H_TURNOVER_USDT = env_float("MIN_24H_TURNOVER_USDT", 5_000_000.0)
LONG_EXTREME_CHANGE_PCT = env_float("LONG_EXTREME_CHANGE_PCT", 100.0)
SHORT_EXTREME_CHANGE_PCT = env_float("SHORT_EXTREME_CHANGE_PCT", -50.0)
KLINE_LIMIT = env_int("KLINE_LIMIT", 220)
HTTP_TIMEOUT_SECONDS = env_int("HTTP_TIMEOUT_SECONDS", 18)
# Backward-compatible names used by the public client and Telegram sender.
HTTP_TIMEOUT = HTTP_TIMEOUT_SECONDS
REQUEST_DELAY_SECONDS = env_float("REQUEST_DELAY_SECONDS", 0.15)
TELEGRAM_SEND_DELAY_SECONDS = env_float("TELEGRAM_SEND_DELAY_SECONDS", 0.35)
# Status report to Telegram when no signal was sent for this many hours (0 = off).
HEARTBEAT_HOURS = env_float("HEARTBEAT_HOURS", 3.0)
SIGNAL_COOLDOWN_MINUTES = env_int("SIGNAL_COOLDOWN_MINUTES", 90)
# The workflow wakes every 5m; new market discovery (1h/4h analysis) runs every 10 minutes.
SCAN_INTERVAL_SECONDS = max(240, env_int("SCAN_INTERVAL_SECONDS", 600))
TRACK_CHECK_INTERVAL_SECONDS = max(300, env_int("TRACK_CHECK_INTERVAL_SECONDS", 300))

# ---- Council (two-part decision system) ----
# Trend voters decide LONG/SHORT; a direction needs this share of ALL valid voters
# (neutral votes stay in the denominator).
MIN_TREND_VOTERS = env_int("MIN_TREND_VOTERS", 50)
# Early-signal gates: the fast charts (5m+15m) must already lean the same way,
# the slow charts (1h+4h) must not be mostly against it, and price must not be stretched.
EARLY_FAST_MIN_PCT = env_float("EARLY_FAST_MIN_PCT", 55.0)
EARLY_HTF_MAX_OPPOSE_PCT = env_float("EARLY_HTF_MAX_OPPOSE_PCT", 50.0)
COUNCIL_MAX_EXT_ATR = env_float("COUNCIL_MAX_EXT_ATR", 2.0)
COUNCIL_MAX_RSI_15M = env_float("COUNCIL_MAX_RSI_15M", 80.0)
# Supporting components are shown on the card; they only veto on critical news.
MIN_SUPPORT_ACTIVE = env_int("MIN_SUPPORT_ACTIVE", 8)
# Directional share required from the weighted core indicators.
MIN_WEIGHTED_DIRECTION_PCT = min(75.0, max(50.0, env_float("MIN_WEIGHTED_DIRECTION_PCT", 55.0)))

# Legacy analysis thresholds remain for backward compatibility. The active
# trend-first signal pipeline does not use indicator ballots as entry gates.
MIN_CONSENSUS_PCT = min(100.0, max(0.0, env_float("MIN_CONSENSUS_PCT", 60.0)))
MIN_VOTE_COVERAGE_PCT = env_float("MIN_VOTE_COVERAGE_PCT", 55.0)
MIN_BASE_COVERAGE_FOR_SIGNAL = env_float("MIN_BASE_COVERAGE_FOR_SIGNAL", 55.0)
MIN_COMPOSITE_COVERAGE_PCT = env_float("MIN_COMPOSITE_COVERAGE_PCT", 62.0)

# One master ballot (weights sum to 100). The 15 legacy indicators share 30;
# remaining vote weight is split across independent professional evidence families.
COMPOSITE_SECTION_WEIGHTS = {
    "indicators": 30.0,
    "market_structure": 15.0,
    "multi_timeframe": 15.0,
    "smc": 15.0,
    "flow": 10.0,
    "derivatives": 5.0,
    "quant_momentum": 10.0,
}
COMPOSITE_BIAS_THRESHOLD = env_float("COMPOSITE_BIAS_THRESHOLD", 0.20)
# Explicit indicator-vote gate: directional support is measured against all valid
# configured vote weight, while agreement excludes neutral votes.
# Winning side must lead the opposite side by at least this many ballot points.
MIN_VOTE_MARGIN_PCT = env_float("MIN_VOTE_MARGIN_PCT", 10.0)
MIN_DIRECTIONAL_VOTE_WEIGHT_PCT = env_float("MIN_DIRECTIONAL_VOTE_WEIGHT_PCT", 55.0)
MIN_INDICATOR_AGREEMENT_PCT = env_float("MIN_INDICATOR_AGREEMENT_PCT", 60.0)
MIN_SUPPORTING_INDICATOR_VOTES = env_int("MIN_SUPPORTING_INDICATOR_VOTES", 6)
BASE_ENGINE_WEIGHT = env_float("BASE_ENGINE_WEIGHT", 0.55)
PROFESSIONAL_ENGINE_WEIGHT = env_float("PROFESSIONAL_ENGINE_WEIGHT", 0.45)

# Independent factor families. These weights are normalized over available
# families, so unavailable endpoints never become fabricated neutral votes.
PRO_GROUP_WEIGHTS = {
    "regime": env_float("PRO_WEIGHT_REGIME", 10.0),
    "structure": env_float("PRO_WEIGHT_STRUCTURE", 18.0),
    "smc": env_float("PRO_WEIGHT_SMC", 16.0),
    "quant": env_float("PRO_WEIGHT_QUANT", 16.0),
    "flow": env_float("PRO_WEIGHT_FLOW", 18.0),
    "derivatives": env_float("PRO_WEIGHT_DERIVATIVES", 10.0),
    "momentum": env_float("PRO_WEIGHT_MOMENTUM", 12.0),
}
PRO_MIN_COVERAGE_PCT = env_float("PRO_MIN_COVERAGE_PCT", 50.0)
MIN_PRO_GROUP_ALIGNMENT_PCT = env_float("MIN_PRO_GROUP_ALIGNMENT_PCT", 68.0)
MIN_PRO_SUPPORTING_GROUPS = env_int("MIN_PRO_SUPPORTING_GROUPS", 3)
PRO_ANALYSIS_ENABLED = env_bool("PRO_ANALYSIS_ENABLED", True)

# Entry timing filters are intentionally soft. The professional engine handles
# confluence; only severe extension / invalid data are hard rejects.
MAX_ATR_PCT = env_float("MAX_ATR_PCT", 14.0)
MAX_STOP_RISK_PCT = env_float("MAX_STOP_RISK_PCT", 6.0)
MIN_STOP_ATR_MULT = env_float("MIN_STOP_ATR_MULT", 1.5)   # stop is never closer than 1.5 ATR
MAX_STOP_ATR_MULT = env_float("MAX_STOP_ATR_MULT", 3.00)
STOP_STRUCTURE_BUFFER_ATR = env_float("STOP_STRUCTURE_BUFFER_ATR", 0.25)
MIN_TP1_ROOM_R = env_float("MIN_TP1_ROOM_R", 1.10)
MIN_5M_VOLUME_RATIO = env_float("MIN_5M_VOLUME_RATIO", 1.05)
MIN_15M_VOLUME_RATIO = env_float("MIN_15M_VOLUME_RATIO", 1.15)
LIMIT_MIN_DISTANCE_ATR = env_float("LIMIT_MIN_DISTANCE_ATR", 0.15)
LIMIT_MAX_DISTANCE_ATR = env_float("LIMIT_MAX_DISTANCE_ATR", 1.20)
LIMIT_ENTRY_BUFFER_ATR = env_float("LIMIT_ENTRY_BUFFER_ATR", 0.10)

# Compatibility settings for strategy.py and scripts retained in this checkout.
# Keep these aliases in one place so older modules use the current thresholds.
MIN_LEVEL_SCORE = env_float("MIN_LEVEL_SCORE", 2.0)
NEAR_ATR = env_float("NEAR_ATR", 0.35)
LIMIT_MAX_ATR = env_float("LIMIT_MAX_ATR", LIMIT_MAX_DISTANCE_ATR)
LIMIT_OFFSET_ATR = env_float("LIMIT_OFFSET_ATR", LIMIT_ENTRY_BUFFER_ATR)
SL_BUFFER_ATR = env_float("SL_BUFFER_ATR", STOP_STRUCTURE_BUFFER_ATR)
MIN_RISK_PCT = env_float("MIN_RISK_PCT", 0.5)
MAX_RISK_PCT = env_float("MAX_RISK_PCT", MAX_STOP_RISK_PCT)
MIN_RR = env_float("MIN_RR", MIN_TP1_ROOM_R)
MIN_TURNOVER_USDT = env_float("MIN_TURNOVER_USDT", MIN_24H_TURNOVER_USDT)
MAX_EMA20_EXTENSION_ATR = env_float("MAX_EMA20_EXTENSION_ATR", 3.80)
REQUIRE_1H_TREND = env_bool("REQUIRE_1H_TREND", False)
REQUIRE_5M_CONFIRMATION = env_bool("REQUIRE_5M_CONFIRMATION", False)
REQUIRE_VOLUME_CONFIRMATION = env_bool("REQUIRE_VOLUME_CONFIRMATION", False)


# Both data sources are used: KCEX-native public market data first, plus a
# clearly labelled external Binance USD-M futures reference when available.
NATIVE_FLOW_MAX_SYMBOLS_PER_SCAN = env_int("NATIVE_FLOW_MAX_SYMBOLS_PER_SCAN", 40)
EXTERNAL_FLOW_ENABLED = env_bool("EXTERNAL_FLOW_ENABLED", True)
EXTERNAL_FLOW_MAX_SYMBOLS_PER_SCAN = env_int("EXTERNAL_FLOW_MAX_SYMBOLS_PER_SCAN", 25)
EXTERNAL_FLOW_BASE = os.getenv("EXTERNAL_FLOW_BASE", "https://fapi.binance.com").strip().rstrip("/")
EXTERNAL_FLOW_TIMEOUT_SECONDS = env_int("EXTERNAL_FLOW_TIMEOUT_SECONDS", 7)
EXTERNAL_FLOW_MAX_AGE_SECONDS = env_int("EXTERNAL_FLOW_MAX_AGE_SECONDS", 600)
# 15m candles in public OI and account-ratio feeds are timestamped at period start.
EXTERNAL_DERIVATIVES_MAX_AGE_SECONDS = env_int("EXTERNAL_DERIVATIVES_MAX_AGE_SECONDS", 1200)
EXTERNAL_AGG_TRADES_LIMIT = env_int("EXTERNAL_AGG_TRADES_LIMIT", 500)
MIN_ORDERFLOW_TRADES = env_int("MIN_ORDERFLOW_TRADES", 10)

# Informational leverage only; no leverage or orders are ever sent to KCEX.
LEVERAGE_EXTREME = env_int("LEVERAGE_EXTREME", 2)
LEVERAGE_HIGH_VOL = env_int("LEVERAGE_HIGH_VOL", 2)
LEVERAGE_MEDIUM_VOL = env_int("LEVERAGE_MEDIUM_VOL", 3)
LEVERAGE_LOW_VOL = env_int("LEVERAGE_LOW_VOL", 5)
ATR_HIGH_VOL_PCT = env_float("ATR_HIGH_VOL_PCT", 3.0)
ATR_MEDIUM_VOL_PCT = env_float("ATR_MEDIUM_VOL_PCT", 1.5)

# ---- Legacy trigger settings (retained for compatibility/tests) ----
# The active pipeline uses a closed 15m breakout candle with volume confirmation.
EARLY_MAX_EXTENSION_ATR = env_float("EARLY_MAX_EXTENSION_ATR", 2.0)
EARLY_MIN_TRIGGERS = env_int("EARLY_MIN_TRIGGERS", 2)
EARLY_BREAK_LOOKBACK = env_int("EARLY_BREAK_LOOKBACK", 8)  # 15m candles
EARLY_MIN_VOLUME_RATIO = env_float("EARLY_MIN_VOLUME_RATIO", 1.3)
# If the structural stop is too far, use an ATR stop instead of rejecting.
ATR_STOP_MULT = env_float("ATR_STOP_MULT", 1.8)
STRUCTURE_GATE_RELAXED = env_bool("STRUCTURE_GATE_RELAXED", True)

# ---- Open-signal tracking (SL / TP notifications) ----
TRACKING_ENABLED = env_bool("TRACKING_ENABLED", True)
TRACK_MOVE_SL_TO_BE_AFTER_TP1 = True  # protect the remaining 60% after TP1
TRACK_CLOSED_KEEP_HOURS = env_float("TRACK_CLOSED_KEEP_HOURS", 72.0)
MAX_TRACKED_SIGNALS = env_int("MAX_TRACKED_SIGNALS", 600)

# ---- Scan speed / reliability ----
FETCH_WORKERS = max(1, env_int("FETCH_WORKERS", 3))
HTTP_RETRIES = max(1, env_int("HTTP_RETRIES", 4))
MAX_REQUESTS_PER_SECOND = env_float("MAX_REQUESTS_PER_SECOND", 6.0)
SCAN_TIME_BUDGET_SECONDS = env_int("SCAN_TIME_BUDGET_SECONDS", 1200)

# ---- BTC contextual filter: affects ranking, not directional eligibility ----
BTC_FILTER_ENABLED = env_bool("BTC_FILTER_ENABLED", True)
BTC_FILTER_MOVE_PCT = env_float("BTC_FILTER_MOVE_PCT", 1.2)

# ---- Profitability controls (v4) ----
SIGNAL_LOG_FILE = os.getenv("SIGNAL_LOG_FILE", "signals_log.csv")
# Telegram follow-up messages: by default ONLY take-profit / stop-loss events are sent.
NOTIFY_REVERSAL = env_bool("NOTIFY_REVERSAL", False)
NOTIFY_EXPIRY = env_bool("NOTIFY_EXPIRY", False)
NOTIFY_PAUSE = env_bool("NOTIFY_PAUSE", False)
# Per-scan batch summaries are replaced by the end-of-day report.
NOTIFY_BATCH_SUMMARY = env_bool("NOTIFY_BATCH_SUMMARY", False)
# Minimum stop distance (percent of price): micro-stops are eaten by spread/slippage.
MIN_STOP_PCT = env_float("MIN_STOP_PCT", 0.5)
# Reject when estimated round-trip cost is above this share of the risk (1R).
TAKER_FEE_PCT = env_float("TAKER_FEE_PCT", 0.01)
ASSUMED_SLIPPAGE_PCT = env_float("ASSUMED_SLIPPAGE_PCT", 0.03)
# Cost never rejects a signal by default (set a small value such as 0.15 to re-enable).
MAX_COST_RISK_RATIO = env_float("MAX_COST_RISK_RATIO", 1000.0)
# Correlation cap: open trades in one direction behave like one big BTC bet.
# Loss protection.
SYMBOL_SL_LOCK_HOURS = env_float("SYMBOL_SL_LOCK_HOURS", 1.5)
LOSS_STREAK_PAUSE_COUNT = env_int("LOSS_STREAK_PAUSE_COUNT", 4)
LOSS_STREAK_PAUSE_MINUTES = env_int("LOSS_STREAK_PAUSE_MINUTES", 60)

# ---- v7: three staged targets + aligned multi-timeframe trend ----
# Partial exits are 40% / 30% / 30%; targets are expressed in initial-risk units.
SINGLE_TARGET_MODE = False
TP_R_MULTIPLIERS = (1.0, 1.8, 2.6)
TP_ALLOCATION = (0.40, 0.30, 0.30)
# 0 = TP1, TP2 and TP3 are always issued; limited room never removes a target.
MULTI_TARGET_ROOM_FACTOR = env_float("MULTI_TARGET_ROOM_FACTOR", 0.0)
TARGET_RR = env_float("TARGET_RR", 2.0)  # retained for legacy reports/backtests
SINGLE_TARGET_ROOM_FACTOR = env_float("SINGLE_TARGET_ROOM_FACTOR", 0.9)
BTC_FILTER_SOFT_PENALTY = env_float("BTC_FILTER_SOFT_PENALTY", 8.0)

# Legacy trend-gate settings are retained for backward compatibility only.
# The active v7 pipeline does not consult these indicator/Donchian gates.
TREND_GATES_ENABLED = env_bool("TREND_GATES_ENABLED", True)
TREND_GATE_SET = os.getenv("TREND_GATE_SET", "4h,donchian")
TSMOM_MIN_AGREE = env_int("TSMOM_MIN_AGREE", 2)
DONCHIAN_LEN = env_int("DONCHIAN_LEN", 55)
DONCHIAN_MIN_POSITION = env_float("DONCHIAN_MIN_POSITION", 0.6)

# ---- Backtest research settings ----
GRID_RRS = os.getenv("GRID_RRS", "1.0,1.5,2.0,2.5,3.0")
OOS_FRACTION = env_float("OOS_FRACTION", 0.34)  # last third of the window is the untouched test period
MIN_TRADES_FOR_PICK = env_int("MIN_TRADES_FOR_PICK", 30)

# ---- Weighted 1h/4h engine (weighted_engine.py) ----
# Final score (0-100) = indicators 20% + highs/lows & support/resistance 40%
#                       + Bitcoin trend filter 10% + signal-with-trend 30%.
W_INDICATORS = env_float("W_INDICATORS", 20.0)
W_LEVELS = env_float("W_LEVELS", 40.0)
W_BTC = env_float("W_BTC", 10.0)
W_TREND = env_float("W_TREND", 30.0)
MIN_FINAL_SCORE = env_float("MIN_FINAL_SCORE", 75.0)
# The coin's own 1h/4h trend must lean the signal's way (0-100 scale, 50 = neutral).
MIN_TREND_SCORE = env_float("MIN_TREND_SCORE", 58.0)
# Bitcoin strongly against the trade (score at or below this) blocks it outright.
BTC_HARD_BLOCK_SCORE = env_float("BTC_HARD_BLOCK_SCORE", 15.0)
SIGNALS_PER_SCAN_LIMIT = env_int("SIGNALS_PER_SCAN_LIMIT", 20)
# Legacy scanner name used by bot.py; this is the hard per-run send cap.
MAX_SIGNALS_PER_SCAN = max(0, env_int("MAX_SIGNALS_PER_SCAN", SIGNALS_PER_SCAN_LIMIT))
KLINE_LIMIT_1H = env_int("KLINE_LIMIT_1H", 300)
KLINE_LIMIT_4H = env_int("KLINE_LIMIT_4H", 160)
MAX_ATR_1H_PCT = env_float("MAX_ATR_1H_PCT", 7.0)

# ---- Delivered entry placed on the peak / resistance (SHORT) or trough / support (LONG) ----
# The entry of the signal that reaches Telegram sits on the nearest 1h/4h level on the
# entry side of price (resistance or high for SHORT, support or low for LONG). If price is
# already at that level the entry stays MARKET, otherwise it is a LIMIT at the level.
# LEVEL_ENTRY_MAX_ATR = 0 means no distance cap (nothing is rejected for being far/late).
LEVEL_ENTRY_ENABLED = env_bool("LEVEL_ENTRY_ENABLED", True)
LEVEL_ENTRY_BUFFER_ATR = env_float("LEVEL_ENTRY_BUFFER_ATR", 0.05)
LEVEL_ENTRY_MAX_ATR = env_float("LEVEL_ENTRY_MAX_ATR", 10.0)

# Entry: market when price is close to the supporting level, otherwise a limit order at it.
ENTRY_MARKET_MAX_ATR = env_float("ENTRY_MARKET_MAX_ATR", 1.0)
ENTRY_LIMIT_MAX_ATR = env_float("ENTRY_LIMIT_MAX_ATR", 2.5)
ENTRY_LIMIT_BUFFER_ATR = env_float("ENTRY_LIMIT_BUFFER_ATR", 0.10)
# Stop: beyond the level, never closer than MIN_SL_ATR x ATR(1h), never farther than MAX_SL_ATR.
SL_LEVEL_BUFFER_ATR = env_float("SL_LEVEL_BUFFER_ATR", 0.30)
MIN_SL_ATR = env_float("MIN_SL_ATR", 1.0)
MAX_SL_ATR = env_float("MAX_SL_ATR", 2.6)
# Targets: TP1 sits just before the first meaningful opposing level and needs real room.
MIN_TP1_R_ROOM = env_float("MIN_TP1_R_ROOM", 1.2)
MAX_TP1_R = env_float("MAX_TP1_R", 2.5)
TP1_FALLBACK_R = env_float("TP1_FALLBACK_R", 1.5)
TP_BUFFER_ATR = env_float("TP_BUFFER_ATR", 0.10)
STRONG_LEVEL_STRENGTH = env_float("STRONG_LEVEL_STRENGTH", 2.0)

# ---- Compatibility aliases required by the active weighted pipeline ----
INDICATOR_VOTE_WEIGHT = W_INDICATORS
SR_VOTE_WEIGHT = W_LEVELS
BTC_VOTE_WEIGHT = W_BTC
TREND_VOTE_WEIGHT = W_TREND
MIN_MASTER_SCORE = env_float("MIN_MASTER_SCORE", 75.0)
MIN_HTF_INDICATOR_VOTES = env_int("MIN_HTF_INDICATOR_VOTES", 3)
COUNCIL_MAX_RSI_1H = env_float("COUNCIL_MAX_RSI_1H", 72.0)
MARKET_ENTRY_MIN_15M_CONFIRMATION = env_float("MARKET_ENTRY_MIN_15M_CONFIRMATION", 55.0)
REVERSAL_MIN_15M_CONFIRMATION = env_float("REVERSAL_MIN_15M_CONFIRMATION", 65.0)
MIN_SR_QUALITY = env_float("MIN_SR_QUALITY", 55.0)
REVERSAL_MAX_LEVEL_DISTANCE_ATR = env_float("REVERSAL_MAX_LEVEL_DISTANCE_ATR", 0.75)

# ---- Daily close and report ----
# "Day" follows this UTC offset (default Tehran, UTC+03:30). At DAY_END_LOCAL the bot
# closes every open trade at market, cancels unfilled limits and sends the day's report.
DAY_UTC_OFFSET_MINUTES = env_int("DAY_UTC_OFFSET_MINUTES", 210)
DAY_END_LOCAL = os.getenv("DAY_END_LOCAL", "23:50").strip()
# Daily flattening/reporting are disabled by default: live alerts remain tracked
# until TP/SL. These options only affect local simulated tracking, never exchange orders.
DAILY_FLATTEN_ENABLED = env_bool("DAILY_FLATTEN_ENABLED", False)
DAILY_REPORTS_ENABLED = env_bool("DAILY_REPORTS_ENABLED", False)
REPORT_TIMEZONE = os.getenv("REPORT_TIMEZONE", "Europe/Helsinki").strip() or "Europe/Helsinki"
DAILY_FLAT_HOUR = min(23, max(0, env_int("DAILY_FLAT_HOUR", 23)))
DAILY_FLAT_MINUTE = min(59, max(0, env_int("DAILY_FLAT_MINUTE", 55)))
TRACK_KLINE_LOOKBACK = max(100, env_int("TRACK_KLINE_LOOKBACK", 500))

STATE_FILE = os.getenv("STATE_FILE", "state.json")

VOTE_WEIGHTS = {
    "swing_levels": 10,
    "support_resistance": 12,
    "rsi": 5,
    "macd": 6,
    "ema": 7,
    "bollinger": 4,
    "volume": 5,
    "market_structure": 10,
    "multi_timeframe": 10,
    "divergence": 5,
    "candlestick": 5,
    "funding": 5,
    "open_interest": 5,
    "vwap": 7,
    "momentum": 4,
}

assert abs(sum(VOTE_WEIGHTS.values()) - 100.0) < 1e-9
assert abs(sum(PRO_GROUP_WEIGHTS.values()) - 100.0) < 1e-9
assert abs(sum(COMPOSITE_SECTION_WEIGHTS.values()) - 100.0) < 1e-9

# ---- Free market/news intelligence ----
MIN_QUALITY_SCORE = env_float("MIN_QUALITY_SCORE", 66.0)
NEWS_INTELLIGENCE_ENABLED = env_bool("NEWS_INTELLIGENCE_ENABLED", True)
NEWS_REFRESH_SECONDS = max(300, env_int("NEWS_REFRESH_SECONDS", 900))
PUBLIC_TELEGRAM_CHANNELS = os.getenv("PUBLIC_TELEGRAM_CHANNELS", "").strip()
ANALYST_RSS_FEEDS = os.getenv("ANALYST_RSS_FEEDS", "").strip()
