import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import research

class NewFactorTests(unittest.TestCase):
    def make_rows(self,n=40):
        rows=[]; base=1_700_000_000
        for i in range(n):
            p=100+i*0.1
            rows.append({'time':base+i*3600,'close_time':base+(i+1)*3600-1,'open':p,'high':p+0.3,'low':p-0.2,'close':p+0.1,'volume':100,'quote_volume':10000,'taker_buy_base':60,'taker_buy_quote':6000})
        return rows
    def test_funding_timestamp_lookup(self):
        rows=[{'fundingTime':1700000000000,'fundingRate':'0.0007'}]
        self.assertAlmostEqual(research._lookup(rows,1700000001,'fundingRate'),0.0007)
    def test_vote_sign(self):
        self.assertEqual(research.sign_vote(.2,.05),1)
        self.assertEqual(research.sign_vote(-.2,.05),-1)
        self.assertEqual(research.sign_vote(.01,.05),0)
        self.assertIsNone(research.sign_vote(None,.05))
    def test_factor_votes_and_horizons(self):
        rows=self.make_rows(40)
        out=research.build_features({'BTCUSDT':rows,'ETHUSDT':rows}, {}, {}, {})
        self.assertTrue(out)
        row=next(x for x in out if x['symbol']=='BTCUSDT' and x['signal_time']==rows[25]['close_time'])
        self.assertEqual(row['vote_orderflow_cvd_1h'],1)
        self.assertEqual(row['vote_orderflow_cvd_4h'],1)
        self.assertIsNotNone(row['outcome_1h'])
        self.assertIsNone(row['vote_orderbook_imbalance'])
        self.assertIsNone(row['vote_liquidation_pressure'])
    def test_no_future_candle_is_used(self):
        rows=self.make_rows(30)
        # A gap at the 1h future point must make that outcome unavailable.
        del rows[25]
        out=research.build_features({'BTCUSDT':rows}, {}, {}, {})
        signal=rows[24]
        row=next(x for x in out if x['symbol']=='BTCUSDT' and x['signal_time']==signal['close_time'])
        self.assertIsNone(row['outcome_1h'])
    def test_accuracy_counts_only_directional_votes(self):
        rows=[{'vote_orderflow_cvd_1h':1,'outcome_1h':1,'outcome_4h':1,'outcome_24h':-1},
              {'vote_orderflow_cvd_1h':-1,'outcome_1h':1,'outcome_4h':-1,'outcome_24h':1},
              {'vote_orderflow_cvd_1h':0,'outcome_1h':1,'outcome_4h':1,'outcome_24h':1}]
        acc=research.accuracy_rows(rows)
        x=next(a for a in acc if a['factor']=='orderflow_cvd_1h' and a['horizon_hours']==1)
        self.assertEqual(x['correct'],1); self.assertEqual(x['wrong'],1); self.assertEqual(x['neutral_votes'],1); self.assertEqual(x['accuracy_pct'],50.0)

if __name__=='__main__': unittest.main()
