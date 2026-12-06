import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.language_workshop_gradient_audit import gradient_relation,shared_keys


class GradientAuditTests(unittest.TestCase):
    def test_opposition_zero_and_nonfinite(self):
        a={'embedding':np.array([1.,2.])};b={'embedding':np.array([-1.,-2.])}
        r=gradient_relation(a,b,shared_keys(a))
        self.assertAlmostEqual(r['cosine'],-1.)
        self.assertLess(r['dot'],0)
        self.assertIsNone(gradient_relation(a,{'embedding':np.zeros(2)},('embedding',))['cosine'])
        with self.assertRaises(ValueError):gradient_relation(a,{'embedding':np.array([float('nan'),1])},('embedding',))
        with self.assertRaises(ValueError):gradient_relation(a,b,())

if __name__=='__main__':unittest.main()
