import unittest
import numpy as np
from simulation import Config,simulate
class SolverTests(unittest.TestCase):
    def test_equilibrium(self):
        for v in [-.8,0,.8]:
            z,M,*_=simulate(v,Config(amplitude=0))
            np.testing.assert_allclose(M,np.tile([0,0,1],(len(z),1)))
    def test_cfl(self):
        with self.assertRaises(ValueError): simulate(.8,Config(dt=.001))
    def test_inflow(self):
        for v,i in [(.8,0),(-.8,-1)]:
            _,M,*_=simulate(v)
            np.testing.assert_allclose(M[i],[0,0,1])
            self.assertTrue(np.isfinite(M).all())
    def test_refinement(self):
        _,a,*_=simulate(0,Config(dt=1e-6))
        _,b,*_=simulate(0,Config(dt=5e-7))
        self.assertLess(np.max(np.abs(a-b)),.01)
if __name__=='__main__': unittest.main()
