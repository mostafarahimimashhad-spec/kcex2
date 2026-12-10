from datetime import datetime, timezone

from backtest_365d import (
    CandleSeries,
    Replay,
    build_vote_accuracy,
    select_indicator_only_limits,
)


def test_indicator_only_uses_the_same_selected_entry_option_as_the_bot():
    ranked = [
        {"symbol": "AAA_USDT", "entry_type": "MARKET", "quality_score": 95},
        {"symbol": "AAA_USDT", "entry_type": "LIMIT", "quality_score": 90},
        {"symbol": "BBB_USDT", "entry_type": "LIMIT", "quality_score": 85},
        {"symbol": "BBB_USDT", "entry_type": "MARKET", "quality_score": 80},
    ]
    selected_limits = select_indicator_only_limits(ranked)
    assert [(row["symbol"], row["entry_type"]) for row in selected_limits] == [
        ("BBB_USDT", "LIMIT")
    ]


def test_accuracy_uses_last_fully_closed_candle_at_exact_horizon_and_keeps_cancelled_limit():
    ts = 1_700_000_000
    ts -= ts % 300
    rows = []
    for i in range(300):
        close = 100.0
        # At the 1h target, candle #11 closes UP. Candle #12 closes DOWN,
        # but its close is 5 minutes AFTER the target and must not be used.
        if i == 11:
            close = 110.0
        elif i == 12:
            close = 90.0
        rows.append({
            "time": ts + i * 300,
            "open": 100.0,
            "high": max(100.1, close),
            "low": min(99.9, close),
            "close": close,
            "volume": 1,
            "quote_volume": 100,
        })
    series = CandleSeries.from_rows(rows)
    replay = Replay({"AAA_USDT": series}, ts, ts + 100000)
    replay.evaluations = [{
        "evaluation_id": "e1",
        "evaluation_time_utc": datetime.fromtimestamp(ts, timezone.utc).isoformat(),
        "symbol": "AAA_USDT",
        "price": 100,
        "direction": "LONG",
        "selected": True,
        "selected_entry_type": "LIMIT",
        "indicator_votes": {
            "1h:ema_20_50": "LONG",
            "1h:rsi_trend": "SHORT",
            "1h:adx_dmi": "NEUTRAL",
            "1h:obv_trend": None,
        },
    }]
    replay.all_signals = [{"evaluation_id": "e1", "status": "cancelled"}]

    report, snapshots = build_vote_accuracy(replay)
    one_hour = {row["indicator_vote"]: row for row in report if row["horizon"] == "1h"}

    assert one_hour["1h_ema_20_50"]["directional_accuracy_pct"] == 100.0
    assert one_hour["1h_rsi_trend"]["directional_accuracy_pct"] == 0.0
    assert one_hour["1h_adx_dmi"]["neutral_votes"] == 1
    assert one_hour["1h_obv_trend"]["missing_votes"] == 1
    assert snapshots[0]["order_status"] == "cancelled"
    assert snapshots[0]["vote_1h_ema_20_50"] == 1
    assert snapshots[0]["vote_1h_rsi_trend"] == -1
    assert snapshots[0]["vote_1h_adx_dmi"] == 0
    assert snapshots[0]["vote_1h_obv_trend"] == ""
    assert "gross_r" not in snapshots[0]
    assert "net_r" not in snapshots[0]
