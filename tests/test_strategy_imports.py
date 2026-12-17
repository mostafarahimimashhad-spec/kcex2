from strategy import (
    aggregate_daily, signal_at, atr, daily_bias_series,
    daily_adx_di_series, volume_breakout_quality,
    adx_direction_quality, stop_fill_price,
)

def test_backtest_required_strategy_imports():
    assert all(callable(fn) for fn in (
        aggregate_daily, signal_at, atr, daily_bias_series,
        daily_adx_di_series, volume_breakout_quality,
        adx_direction_quality, stop_fill_price,
    ))
