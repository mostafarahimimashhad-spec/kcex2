import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import numpy as np
from backtest import build_panel, make_signals, run_one_strategy

def sample():
    times=pd.date_range("2025-01-01",periods=100,freq="4h",tz="UTC")
    rows=[]
    for j,s in enumerate(["A_USDT","B_USDT","C_USDT","D_USDT","E_USDT","F_USDT","G_USDT","H_USDT"]):
        for i,t in enumerate(times):
            px=100+j*2+i*(0.1+j*0.005)
            rows.append({"time":t,"symbol":s,"f_open":px,"f_high":px*1.01,"f_low":px*.99,
                         "f_close":px*1.001,"s_open":px*.999,"s_high":px*1.01,"s_low":px*.99,
                         "s_close":px*.999,"funding_rate":(j-3.5)*0.0001,
                         "basis_bps":(j-3.5)*3 + np.sin(i/4)*2})
    return pd.DataFrame(rows)

def test_feature_panel_and_signals():
    p=build_panel(sample())
    assert "basis_z" in p and "funding_z" in p and "rs_rank" in p
    s=make_signals(p,min_cross=8,frac=.25)
    assert set(s.strategy.unique())=={"basis_mean_reversion","funding_contrarian",
       "relative_strength_plus_basis","basis_funding_relative_strength"}
    assert s.signal.isin([-1,0,1]).all()

def test_trade_entry_next_bar():
    p=build_panel(sample())
    s=make_signals(p,min_cross=8,frac=.25)
    g=s[s.strategy=="basis_mean_reversion"]
    tr=run_one_strategy(g,p,holding_bars=6)
    if not tr.empty:
        assert (pd.to_datetime(tr.entry_time)>pd.to_datetime(tr.signal_time)).all()
        assert (tr.holding_bars==6).all()
