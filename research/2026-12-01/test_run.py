import unittest
import numpy as np

from run import (certificate, initialize, score, optional_grad, P, predict_opt,
                 predict_fullopt, parts, corruption, load_digits, load_breast_cancer)


class Tests(unittest.TestCase):
    def test_strict_tie_and_uncertainty(self):
        x = np.array([[2., .5, -1.], [2., .5-1e-15, -1.], [2.,.5-.001, -1.], [1.,1.,1.]])
        winner, done = certificate(x)
        self.assertEqual(winner.tolist(), [0,0,0,0])
        self.assertEqual(done.tolist(),[False,False,True,False])

    def test_random_box_corners_cannot_flip_certified_winner(self):
        import itertools
        pre = np.random.default_rng(16).normal(size=(2048,4))*2
        w, done = certificate(pre)
        self.assertGreater(done.sum(),100)
        for corner in itertools.product([-.75,.75],repeat=4):
            np.testing.assert_array_equal(np.argmax(pre[done]+corner,axis=1),w[done])

    def test_optional_routes_mixed_and_bounds(self):
        rng = np.random.default_rng(4)
        pre, tail = initialize(rng,6,8,3), initialize(rng,6,6,3)
        x = rng.normal(size=(256,6))
        full = predict_fullopt(x,pre+tail)
        for strategy in ('compact','batch'):
            pred, done = predict_opt(x,pre+tail,strategy,True)
            self.assertGreater(done.sum(),0)
            self.assertLess(done.sum(),len(x))
            np.testing.assert_array_equal(pred,full)

    def test_optional_analytic_grad(self):
        rng = np.random.default_rng(12)
        x, y = rng.normal(size=(7,3)), rng.integers(0,3,7)
        w = initialize(rng,3,4,3)+initialize(rng,3,5,3)
        def loss():
            pre, _ = score(x, w[:4])
            tail, _ = score(x, w[4:])
            def ce(s):
                f = s - np.max(s,axis=1,keepdims=True)
                return np.mean(np.log(np.exp(f).sum(axis=1))-f[np.arange(len(y)),y])
            rivals = pre.copy()
            rivals[np.arange(len(y)),y]=-np.inf
            return (ce(pre + P['radius']*np.tanh(tail)) + .25*ce(pre)
                    +.15*np.maximum(0,2*P['radius']+.25 - pre[np.arange(len(y)),y] + rivals.max(axis=1)).mean())
        for a,g in zip(w,optional_grad(x,y,w),strict=True):
            for ix in np.ndindex(a.shape):
                a[ix] += 1e-5; plus = loss()
                a[ix] -= 2e-5; minus = loss()
                a[ix] += 1e-5
                self.assertAlmostEqual(g[ix], (plus-minus)/2e-5, places=7)

    def test_holdout_and_shift(self):
        for name, data in [('sklearn_digits',load_digits()),('sklearn_breast_cancer',load_breast_cancer())]:
            tr, te, m, s = parts(data)
            self.assertFalse(set(tr)&set(te))
            np.testing.assert_array_equal(data.data[tr].mean(0),m)
            altered = corruption(name,data.data[te],m,s)
            self.assertTrue(all(a.shape==data.data[te].shape for a in altered))
            self.assertTrue(all(np.isfinite(a).all() for a in altered))

if __name__=='__main__':
    unittest.main()
