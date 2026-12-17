import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bot import state_from_entries


def test_state_holds_when_no_new_entry():
    idx = pd.date_range('2026-01-01', periods=5, freq='4h', tz='UTC')
    long = pd.Series([True, False, False, False, False], index=idx)
    short = pd.Series([False, False, False, False, True], index=idx)
    state = state_from_entries(long, short)
    assert state.tolist() == [1, 1, 1, 1, -1]


def test_state_can_start_short():
    idx = pd.date_range('2026-01-01', periods=3, freq='D', tz='UTC')
    long = pd.Series([False, False, False], index=idx)
    short = pd.Series([True, False, False], index=idx)
    state = state_from_entries(long, short)
    assert state.tolist() == [-1, -1, -1]
