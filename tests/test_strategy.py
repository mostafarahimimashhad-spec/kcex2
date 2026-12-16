import unittest
from strategy import ema, atr, breakout_level
class StrategyTests(unittest.TestCase):
    def test_ema(self): self.assertIsNotNone(ema(list(range(1,60)),20))
    def test_atr_positive(self):
        c=[{'high':x+2,'low':x-2,'close':x} for x in range(1,30)]
        self.assertGreater(atr(c),0)
    def test_breakout_excludes_current(self):
        c=[{'low':10+i,'high':20+i,'close':15+i,'open':15+i,'volume':1} for i in range(25)]
        self.assertEqual(breakout_level(c,20),14)
if __name__=='__main__': unittest.main()
