from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest

from lorenzo_circuit.compiler import Graph, predict, read_model
from research.circuit_opt.optimizer import emit, load_mdai, miter, read_binary, write_binary, evaluate


class OptimizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mdai=load_mdai(Path(os.environ['MDAI_AIG']))
        cls.file=Path('examples/threshold-lut.json')

    def test_positive_and_negative_z3(self):
        g=Graph(3)
        a,b,c=g.inputs
        x=g.and_(a,g.or_(b,c))
        y=g.or_(g.and_(a,b),g.and_(a,c))
        self.assertEqual(miter(g.export((x,))[0],g.export((y,))[0]),'unsat')
        self.assertEqual(miter(g.export((x,))[0],g.export((y^1,))[0]),'sat')

    def test_binary_roundtrip(self):
        model=read_model(self.file)
        (src,_),_=emit(model,self.mdai,'reference')
        with TemporaryDirectory() as d:
            p=Path(d)/'c.aig'
            write_binary(src,p)
            rt=self.mdai.AIG.from_aag(read_binary(p))
            for r in product((0,1),repeat=4):
                self.assertEqual(sum(v<<i for i,v in enumerate(rt.evaluate(r))),predict(model,r))

    def test_local_chain_and_proof(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            result=evaluate(self.file,self.mdai,p)
            self.assertEqual(result['mdai']['proof'],'z3_unsat_all_cuts_same_readout')
            self.assertEqual(miter((p/'reference.aag').read_text(),(p/'mdai.aag').read_text()),'unsat')

if __name__=='__main__':
    unittest.main()
