import itertools
import unittest
import warnings

from run_r06 import build, locate_reference
from fused import FusedGate, full, selective
import numpy as np


class TestGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()
        cls.gate=FusedGate()

    def test_first_winner_exact_tie_and_guard(self):
        for dtype in (np.float32,np.float64):
            almost=np.nextafter(dtype(.5),dtype(-1),dtype=dtype)
            x=np.array([[2.,2.,-1],[0.,-0.,-1],[2.,.5,-1],[2.,almost,-1.],[2.,.49,-1.]],dtype=dtype)
            w,d=self.gate(x)
            self.assertEqual(w.tolist(),[0]*5)
            self.assertEqual(d.tolist(),[False]*4+[True])

    def test_nan_and_inf_force_full_even_in_last_nonwinning_class(self):
        for dtype in (np.float32,np.float64):
            p=np.array([[3,0,-np.inf],[np.inf,0,1],[3,0,np.nan],[-np.inf,-np.inf,-np.inf],
                        [np.nan,np.inf,np.nan],[np.inf,np.nan,0],[3,0,1]],dtype=dtype)
            z,done=self.gate(p)
            np.testing.assert_array_equal(z,p.argmax(axis=1))
            self.assertEqual(done.tolist(),[False]*6+[True])

    def test_empty_noncontiguous_misaligned_and_rejections(self):
        for dtype in (np.float32,np.float64):
            a=np.random.default_rng(5).standard_normal((13,10)).astype(dtype)
            for x in (a[:,::-2],np.asfortranarray(a),np.ndarray((13,10),dtype=dtype,buffer=bytearray(a.nbytes+1),offset=1)):
                p,d=self.gate(x); w,done=self.gate(np.array(x,order='C',copy=True))
                np.testing.assert_array_equal(p,w); np.testing.assert_array_equal(d,done)
            self.assertEqual(tuple(map(len,self.gate(a[:0]))),(0,0))
        with self.assertRaises(TypeError): self.gate(np.ones((2,2),np.int64))
        with self.assertRaises(ValueError): self.gate(np.ones((2,1),np.float32))
        with self.assertRaises(ValueError): FusedGate(radius=np.nan)

    def test_all_box_corners_through_dtype_rounding(self):
        rng=np.random.default_rng(57)
        for dtype in (np.float32,np.float64):
            x=(rng.normal(size=(6000,4))*3).astype(dtype)
            w,d=self.gate(x)
            self.assertGreater(d.sum(),600)
            for corner in itertools.product([-.75,.75],repeat=4):
                np.testing.assert_array_equal((x[d]+np.array(corner,dtype=dtype)).argmax(1),w[d])

    def test_tiny_and_extreme_magnitudes(self):
        for dtype in (np.float32,np.float64):
            e=np.finfo(dtype)
            tiny=np.nextafter(dtype(0),dtype(1),dtype=dtype)
            x=np.array([[tiny,0], [e.max,e.max], [e.max,-e.max],[e.max/4,-e.max/4],
                        [e.max,np.nextafter(dtype(e.max),dtype(0),dtype=dtype)]],dtype=dtype)
            w,d=self.gate(x)
            self.assertFalse(d[0]); self.assertFalse(d[1]); self.assertTrue(d[3]); self.assertFalse(d[4])
            np.testing.assert_array_equal(x.argmax(1),w)
            np.testing.assert_array_equal((x[d]+np.array([-.75,.75],dtype=dtype)).argmax(1),w[d])

    def test_exact_unified_entry_for_mixed_routes(self):
        r=locate_reference()
        rng=np.random.default_rng(444)
        for radius in (.125,.75):
            gate=FusedGate(radius=radius)
            for dtype in (np.float32,np.float64):
                model=[q.astype(dtype) for q in r.initialize(rng,7,4,3)+r.initialize(rng,7,6,3)]
                x=rng.normal(size=(500,7)).astype(dtype)
                x[-3:,1]=[np.nan,np.inf,-np.inf]
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    y,done=selective(x,model,gate,return_gate=True)
                    f=full(x,model,radius=radius)
                self.assertTrue(done.any()); self.assertFalse(done[-3:].any())
                np.testing.assert_array_equal(y,f)

    def test_gate_reference_selection_agreement_on_regular_inputs(self):
        r=locate_reference()
        rng=np.random.default_rng(66)
        for dtype in (np.float64,np.float32):
            x=rng.normal(size=(25000,11)).astype(dtype)*10
            p,d=self.gate(x)
            w,z=r.certificate(x)
            np.testing.assert_array_equal(p,w); np.testing.assert_array_equal(d,z)

if __name__=='__main__':
    unittest.main()
