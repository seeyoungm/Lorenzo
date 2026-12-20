import copy
from itertools import product
import json
from pathlib import Path
import random
import unittest

from lorenzo_circuit.compiler import compile_aag, parse_model, predict

EX = Path(__file__).resolve().parents[1]/'examples'/'threshold-lut.json'


def eval_aag(text, row):
    """Tiny test oracle for canonical combinational emitted AAG, with no Graph imports."""
    hdr,*rest=text.splitlines()
    kind,m,n,l,o,g=hdr.split()
    m,n,l,o,g=map(int,(m,n,l,o,g))
    assert kind=='aag' and l==0 and n==len(row) and m==n+g
    stream=iter(rest)
    values={0:0}
    for i,b in enumerate(row,1):
        assert int(next(stream))==2*i
        values[i]=b
    outs=[int(next(stream)) for _ in range(o)]
    read=lambda x: values[x//2]^(x%2)
    for j in range(n+1,m+1):
        v,a,b=map(int,next(stream).split())
        assert v==2*j and v>a>=b
        values[j]=read(a)&read(b)
    return sum(read(x)<<i for i,x in enumerate(outs))


class CircuitTest(unittest.TestCase):
    def test_hand_computed_reference(self):
        model=parse_model(json.loads(EX.read_text()))
        circuit,_=compile_aag(model)
        for a,b,c,d in product((0,1),repeat=4):
            h=int(d-b+a>=1)
            j=int(c and not a)
            k=b^c
            scores=(-1-3*h+2*j,-3+3*h-2*j-k,4*h+2*j-4*k)
            label=scores.index(max(scores))
            self.assertEqual(predict(model,(a,b,c,d)),label)
            self.assertEqual(eval_aag(circuit,(a,b,c,d)),label)
        self.assertEqual(compile_aag(model),compile_aag(model))

    def test_ties_and_negative_readout(self):
        d=json.loads(EX.read_text())
        d['readout'].update(weights=[[-4,0,0]]*3,biases=[-2,-2,-2])
        m=parse_model(d)
        for row in product((0,1),repeat=4):
            self.assertEqual(eval_aag(compile_aag(m)[0],row),0)

    def test_all_32_synthetic_models_and_8bit_rows(self):
        rng=random.Random(701)
        for i in range(32):
            n = 8
            units=[]
            for j in range(5):
                k=rng.randrange(1,5)
                units.append(dict(kind='lut',inputs=rng.sample(range(n),k),
                                  table=rng.choices((0,1),k=1<<k)))
            classes=rng.randrange(2,11)
            m=parse_model(dict(schema='lorenzo-aig/v0',input_count=n,units=units,
                    readout=dict(weights=[rng.choices(range(-8,8),k=5) for _ in range(classes)],
                           biases=rng.choices(range(-128,128),k=classes),accumulator_bits=10)))
            aag,_=compile_aag(m)
            for row in product((0,1),repeat=n):
                self.assertEqual(eval_aag(aag,row),predict(m,row),(i,row))

    def test_reject_overflow_order_and_bool(self):
        d=json.loads(EX.read_text())
        for edit in (lambda x:x['readout'].update(accumulator_bits=2),
                     lambda x:x['units'][0].update(inputs=[0,0,1]),
                     lambda x:x['units'][1].update(table=[True,1,0,0]),
                     lambda x:x.update(typo=1)):
            a=copy.deepcopy(d)
            edit(a)
            with self.assertRaises(ValueError):
                parse_model(a)

    def test_negative_control_find_counterexample(self):
        m=parse_model(json.loads(EX.read_text()))
        aag,_=compile_aag(m)
        lines=aag.splitlines()
        lines[5]=str(int(lines[5])^1)
        bad='\n'.join(lines)+'\n'
        rows=list(product((0,1),repeat=4))
        self.assertTrue(all(eval_aag(aag,r)==predict(m,r) for r in rows))
        self.assertEqual([r for r in rows if eval_aag(bad,r)!=predict(m,r)],rows)


if __name__=='__main__':
    unittest.main()
