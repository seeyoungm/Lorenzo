"""Native strict top-two certificate, with a checked NumPy array boundary."""
import ctypes
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


class FusedGate:
    def __init__(self, library=HERE/'build'/'fused_top2.so', radius=.75):
        if not math.isfinite(radius) or not 0 < radius <= 1:
            raise ValueError('radius must be in (0,1]')
        self.radius = radius
        self.lib = ctypes.CDLL(str(Path(library).absolute()))
        self.ops = {}
        for d,symbol in [(np.float32,'lorenzo_f32'),(np.float64,'lorenzo_f64')]:
            f = getattr(self.lib,symbol)
            f.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double,
                          ctypes.c_void_p, ctypes.c_void_p]
            f.restype = None
            self.ops[np.dtype(d)] = f

    def __call__(self, prefix):
        if not isinstance(prefix,np.ndarray) or prefix.ndim != 2 or prefix.shape[1] < 2:
            raise ValueError('expected a 2D ndarray with at least two classes')
        op = self.ops.get(prefix.dtype)
        if op is None:
            raise TypeError('expected native float32 or float64 ndarray')
        x = np.require(prefix, requirements=('C','A')) if not (prefix.flags.c_contiguous and prefix.flags.aligned) else prefix
        w = np.empty(len(x),dtype=np.intp)
        done = np.empty(len(x),dtype=np.uint8)
        op(x.ctypes.data,*x.shape,self.radius,w.ctypes.data,done.ctypes.data)
        return w,done.view(np.bool_)


def run_scores(x, model):
    w,b,v,a=model
    return np.maximum(x@w+b,0)@v+a


def full(x, model, radius=.75):
    prefix = run_scores(x,model[:4])
    tail = run_scores(x,model[4:])
    return (prefix + radius*np.tanh(tail)).argmax(axis=1)


def selective(x, model, gate, return_gate=False):
    radius = gate.radius  # Lock the proof and residual to the same radius.
    prefix = run_scores(x,model[:4])
    pred,done = gate(prefix)
    if not done.all():
        if not done.any():
            pred = (prefix + radius*np.tanh(run_scores(x,model[4:]))).argmax(axis=1)
        else:
            ids = np.flatnonzero(~done)
            pred[ids] = (prefix[ids] + radius*np.tanh(run_scores(x[ids],model[4:]))).argmax(axis=1)
    return (pred,done) if return_gate else pred
