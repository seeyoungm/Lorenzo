from ctypes.util import find_library
from itertools import product
from math import factorial
import os
from pathlib import Path
import random
import unittest

from lorenzo_circuit.compiler import compile_aag, parse_model, predict
from lorenzo_circuit.pinned import load_mdai

from .optimizer import miter
from .readout_cut_pilot import (
    AI_MODES, DEF_MODES, compile_arm, cut_graph, expected_cut, verify_cut,
)
from .test_balanced import scalar_replay


@unittest.skipUnless(os.environ.get("MDAI_AIG"), "set MDAI_AIG to the pinned MathDiscoveryAI parser")
class ReadoutCutPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mdai = load_mdai(Path(os.environ["MDAI_AIG"]))

    def test_cut_candidates_match_signed_arithmetic(self):
        rng = random.Random(19401)
        for w in (6, 11):
            for k in (3, 4):
                for i in range(48):
                    coef = [rng.choice([x for x in range(-8,8) if x]) for _ in range(k)]
                    b = rng.randint(-4,4)
                    want = expected_cut(b, coef)
                    self.assertGreaterEqual(min(want), -2**(w-1))
                    self.assertLess(max(want), 2**(w-1))
                    for mode in (tuple(reversed(range(k))), *AI_MODES):
                        out, _ = cut_graph(mode, coef, b, w)
                        self.assertTrue(verify_cut(self.mdai, out, want, k, w), (w,k,coef,b,mode))

    def test_cut_oracle_rejects_mutated_circuit(self):
        coef=[-8, 7, -3, 2]
        text,_=cut_graph("offset_carry_save",coef,-4,11)
        lines=text.splitlines()
        lines[5]=str(int(lines[5])^1)
        self.assertFalse(verify_cut(self.mdai, "\n".join(lines)+"\n",expected_cut(-4,coef),4,11))

    @staticmethod
    def fixture():
        return parse_model({
            "schema":"lorenzo-aig/v0","input_count":5,
            "units":[{"kind":"lut","inputs":[j],"table":[0,1]} for j in range(5)] +
                    [{"kind":"threshold","inputs":[4,1],"weights":[1,-1],"threshold":1},
                     {"kind":"lut","inputs":[3,2],"table":[0,1,1,0]},
                     {"kind":"lut","inputs":[0,4],"table":[1,0,0,1]}],
            "readout":{"accumulator_bits":7,
                       "weights":[[-1,2,-3,4,0,0,0,0],[1,2,1,4,1,-4,-3,1],[-1,2,-3,4,0,0,0,0],
                                  [1,-2,1,-4,7,-7,-2,1],[1,-2,1,-4,7,-7,-2,1]],
                       "biases":[-5,1,-5,2,2]}})

    def test_small_serialized_exact_tied_fixture(self):
        m=self.fixture()
        rows=list(product((0,1),repeat=m.input_count))
        wanted=[predict(m,row) for row in rows]
        self.assertIn(0,wanted)
        self.assertIn(3,wanted)
        self.assertNotIn(2,wanted)
        self.assertNotIn(4,wanted)
        for arm in DEF_MODES[1:]:
            a,_,cuts=compile_arm(m,self.mdai,arm)
            self.assertEqual(list(scalar_replay(a,rows)),wanted)
            self.assertEqual([len(c["attempts"]) for c in cuts],
                             [factorial(len(c["inputs"])) if arm=="rule_all" else 4 for c in cuts])
            if arm in {"rule_four","ai_four"}:
                self.assertTrue(any(len(c["inputs"])==4 for c in cuts))

    @unittest.skipUnless(find_library("z3"), "Z3 shared library not installed")
    def test_small_whole_aag_miter_and_mutation(self):
        m=self.fixture()
        orig,_=compile_aag(m)
        for arm in DEF_MODES[1:]:
            a,_,_=compile_arm(m,self.mdai,arm)
            self.assertEqual(miter(orig,a,5000),"unsat")
            out=a.splitlines()
            i=1+m.input_count
            out[i]=str(int(out[i])^1)
            self.assertEqual(miter(orig,"\n".join(out)+"\n",5000),"sat")


if __name__ == "__main__":
    unittest.main()
