from itertools import product
from pathlib import Path
from ctypes.util import find_library
import unittest

from lorenzo_circuit.compiler import parse_model, compile_aag, predict, read_model
from .balanced import MODES, compile_balanced, primitive_proof, reduce_adjacent
from .optimizer import miter


def scalar_replay(text,rows):
    head,*lines=text.splitlines()
    _,_,n,l,o,k=head.split()
    n,l,o,k=map(int,(n,l,o,k))
    assert l==0
    inputs=[int(v) for v in lines[:n]]
    outs=[int(v) for v in lines[n:n+o]]
    gates=[tuple(map(int,row.split())) for row in lines[n+o:n+o+k]]
    for x in rows:
        values={0:0,**dict(zip(inputs,x,strict=True))}
        def val(v): return values[v&~1]^(v&1)
        for v,a,b in gates:
            values[v]=val(a)&val(b)
        yield sum(val(o)<<j for j,o in enumerate(outs))


class BalancedTests(unittest.TestCase):
    def test_unpaired_tree_leaf_preserves_order(self):
        self.assertEqual(reduce_adjacent([(i,) for i in range(29)], lambda a,b:a+b),
                         tuple(range(29)))
        with self.assertRaises(ValueError):
            reduce_adjacent([],lambda a,b:a+b)

    @unittest.skipUnless(find_library("z3"), "Z3 shared library not installed")
    def test_exact_primitives_at_accumulator_sizes(self):
        for w in (10,11):
            f=primitive_proof(w,4)
            self.assertEqual(f['emitted_adder_vs_modular_bvadd'],'unsat')
            self.assertEqual(f['emitted_merge_vs_signed_gt_mux_including_equal_scores'],'unsat')

    @staticmethod
    def signed_tie_model():
        # Scores 0 and 4 tie always; scores 1 and 2 tie always. Depending on
        # the input, ties must be resolved in either half of the tournament.
        return parse_model({'schema':'lorenzo-aig/v0','input_count':5,
                       'units':[{'kind':'lut','inputs':[j],'table':[0,1]} for j in range(5)],
                       'readout':{'accumulator_bits':6,
                                  'weights':[[1,-3,0,2,0],[-2,2,1,0,-1],[-2,2,1,0,-1],
                                             [1,0,-2,3,0],[1,-3,0,2,0]],
                                  'biases':[-2,1,1,-1,-2]}})

    @unittest.skipUnless(find_library("z3"), "Z3 shared library not installed")
    def test_whole_serialized_miters_and_output_mutation(self):
        example=Path(__file__).resolve().parents[2]/'examples'/'threshold-lut.json'
        for name,m in (('signed-ties', self.signed_tie_model()), ('mixed-units', read_model(example))):
            reference,_=compile_aag(m)
            for mode in MODES:
                with self.subTest(fixture=name,mode=mode):
                    candidate,_,_=compile_balanced(m,mode)
                    self.assertEqual(miter(reference,candidate,5000),'unsat')
                    lines=candidate.splitlines()
                    output_row=1+m.input_count
                    lines[output_row]=str(int(lines[output_row])^1)
                    self.assertEqual(miter(reference,'\n'.join(lines)+'\n',5000),'sat')

    def test_exhaustive_odd_number_of_terms_signed_and_ties(self):
        m=self.signed_tie_model()
        X=list(product((0,1),repeat=m.input_count))
        expected=[predict(m,x) for x in X]
        self.assertTrue(set(expected)>={0,1,3})
        self.assertFalse(set(expected)&{2,4})
        a,_=compile_aag(m)
        self.assertEqual(list(scalar_replay(a,X)),expected)
        for f in MODES:
            s,met,_=compile_balanced(m,f)
            self.assertEqual(list(scalar_replay(s,X)),expected)

    def test_all_zero_head_with_negative_bias_tie(self):
        m=parse_model({'schema':'lorenzo-aig/v0','input_count':3,
                       'units':[{'kind':'lut','inputs':[0],'table':[0,1]}],
                       'readout':{'accumulator_bits':6,'weights':[[0]]*5,
                                  'biases':[-6,-7,-8,-6,-6]}})
        X=list(product((0,1),repeat=m.input_count))
        for f in MODES:
            s,met,_=compile_balanced(m,f)
            self.assertEqual(list(scalar_replay(s,X)),[0]*len(X))
            self.assertEqual(met,{'and_count':0,'depth':0})


if __name__=='__main__':
    unittest.main()
