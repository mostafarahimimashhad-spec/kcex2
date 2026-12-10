from array import array
from datetime import datetime, timezone

from backtest_365d import CandleSeries, Replay, build_vote_accuracy


def test_accuracy_scores_votes_against_future_close_and_keeps_cancelled_limit():
    ts = 1_700_000_000
    rows = []
    for i in range(300):
        price = 100.0 + (i // 12) * 0.1
        rows.append({"time": ts + i * 300, "open": price, "high": price + .1,
                     "low": price - .1, "close": price, "volume": 1, "quote_volume": 100})
    series = CandleSeries.from_rows(rows)
    replay = Replay({"AAA_USDT": series}, ts, ts + 100000)
    replay.evaluations = [{
        "evaluation_id": "e1", "evaluation_time_utc": datetime.fromtimestamp(ts, timezone.utc).isoformat(),
        "symbol": "AAA_USDT", "price": 100, "direction": "LONG", "selected": True,
        "selected_entry_type": "LIMIT", "indicator_votes": {"1h:ema_20_50": "LONG", "1h:rsi_trend": "SHORT"}
    }]
    replay.all_signals = [{"evaluation_id": "e1", "status": "cancelled"}]
    report, snapshots = build_vote_accuracy(replay)
    one_hour = {r["indicator_vote"]: r for r in report if r["horizon"] == "1h"}
    assert one_hour["1h_ema_20_50"]["directional_accuracy_pct"] == 100.0
    assert one_hour["1h_rsi_trend"]["directional_accuracy_pct"] == 0.0
    assert snapshots[0]["order_status"] == "cancelled"
    assert snapshots[0]["vote_1h_ema_20_50"] == 1
    assert "gross_r" not in snapshots[0]
