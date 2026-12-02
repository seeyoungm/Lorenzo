from itertools import product
import os
from pathlib import Path
import unittest

from lorenzo_circuit.compiler import compile_aag, predict, read_model
from lorenzo_circuit.pinned import load_mdai
from research.circuit_opt.replay import calculate


@unittest.skipUnless(os.environ.get('MDAI_AIG'),'MDAI_AIG required')
class ReplayTest(unittest.TestCase):
    def test_serialized_output_fault(self):
        model=read_model(Path('examples/threshold-lut.json'))
        mdai=load_mdai(os.environ['MDAI_AIG'])
        rows=list(product((0,1),repeat=4))
        expected=[predict(model,row) for row in rows]
        aag,_=compile_aag(model)
        self.assertEqual(calculate(model,mdai.AIG.from_aag(aag),rows,expected)['mismatches'],0)
        lines=aag.splitlines()
        lines[5]=str(int(lines[5])^1)
        self.assertEqual(calculate(model,mdai.AIG.from_aag('\n'.join(lines)+'\n'),rows,expected)['mismatches'],16)
