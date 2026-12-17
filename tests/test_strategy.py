import unittest
from strategy import ema, aggregate_daily, signal_at, daily_bias, daily_bias_series

class StrategyTests(unittest.TestCase):
    def test_ema_warmup(self):
        self.assertIsNone(ema([1,2,3],4)[-1])
        self.assertAlmostEqual(ema([1,2,3,4],4)[-1],2.5)
    def test_daily_requires_six_bars(self):
        rows=[{"time":i*14400,"open":1,"high":2,"low":0.5,"close":1.5,"volume":1} for i in range(5)]
        self.assertEqual(aggregate_daily(rows),[])
    def test_daily_complete(self):
        rows=[{"time":i*14400,"open":1,"high":2,"low":0.5,"close":1.5,"volume":1} for i in range(6)]
        self.assertEqual(len(aggregate_daily(rows)),1)
    def test_bias_series_warmup(self):
        daily=[{"time":i*86400,"close":100+i,"open":100+i,"high":101+i,"low":99+i,"volume":1} for i in range(210)]
        rows4h=[{"time":i*14400,"close":100+i/6,"open":100,"high":102,"low":99,"volume":1} for i in range(6*210)]
        b=daily_bias_series(daily,rows4h)
        self.assertEqual(len(b),len(rows4h))
        self.assertEqual(b[0],0)

if __name__=="__main__": unittest.main()
