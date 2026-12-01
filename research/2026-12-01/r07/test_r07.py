import unittest
import numpy as np
from run_r07 import bootstrap, expand, folded_score, grad_abs, pairs, ref_module

class FoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=ref_module(None)

    def test_fold_explicit_expansion_and_kink(self):
        rng=np.random.default_rng(707)
        x=np.concatenate([rng.normal(size=(30,4)), np.zeros((1,4))])
        p=self.r.initialize(rng,4,8,3)
        p[1][3]=-1
        np.testing.assert_allclose(folded_score(x,p),self.r.score(x,expand(p))[0],atol=1e-13,rtol=1e-13)

    def test_gradient(self):
        rng=np.random.default_rng(177)
        p=self.r.initialize(rng,4,5,3)
        x=rng.normal(size=(7,4))
        y=np.arange(len(x))%3
        analytical=grad_abs(x,y,p,self.r.ce_grad)
        def loss():
            z=folded_score(x,p)
            return (np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean()
        h=1e-6
        for a,g in zip(p,analytical,strict=True):
            for ix in np.ndindex(a.shape):
                previous=a[ix]
                a[ix]=previous+h
                upper=loss()
                a[ix]=previous-h
                lower=loss()
                a[ix]=previous
                self.assertAlmostEqual(g[ix],(upper-lower)/(2*h),places=7)

    def test_correctness_pairs(self):
        self.assertEqual(pairs(np.array([0,1,2,3,1]),np.array([0,2,3,2,1]),np.array([0,1,3,0,2])),
                         {"both_right":1,"fixed_only_right":1,"candidate_only_right":1,"both_wrong":2,"different_predictions":3})

    def test_resampling_deterministic_and_constant_case(self):
        np.testing.assert_array_equal(bootstrap(np.ones(31)*.125),[12.5,12.5])
        np.testing.assert_array_equal(bootstrap(np.arange(17)),bootstrap(np.arange(17)))

if __name__=="__main__":
    unittest.main()
