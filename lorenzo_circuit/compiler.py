"""Strict v0 model reader, integer reference, and ASCII AIGER exporter."""
from dataclasses import dataclass
from itertools import product
import json

SCHEMA = 'lorenzo-aig/v0'


@dataclass(frozen=True)
class Unit:
    inputs: tuple
    table: tuple


@dataclass(frozen=True)
class Model:
    input_count: int
    units: tuple
    weights: tuple
    biases: tuple
    width: int

    @property
    def output_count(self):
        return (len(self.biases)-1).bit_length()


def keys(value, names, label):
    if not isinstance(value, dict) or set(value) != set(names.split()):
        raise ValueError(f'{label}: expected fields {names}')


def integer(value, lo, hi, label):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f'{label}: expected integer in [{lo}, {hi}]')
    return value


def array(value, lo, hi, label):
    if not isinstance(value, list) or not lo <= len(value) <= hi:
        raise ValueError(f'{label}: expected array of length [{lo}, {hi}]')
    return value


def parse_model(data):
    keys(data, 'schema input_count units readout', 'model')
    if data['schema'] != SCHEMA:
        raise ValueError(f'schema must be {SCHEMA}')
    n = integer(data['input_count'], 1, 64, 'input_count')
    units = []
    for i, u in enumerate(array(data['units'], 1, 64, 'units')):
        if not isinstance(u, dict):
            raise ValueError(f'unit {i}: expected object')
        kind = u.get('kind')
        if kind == 'threshold':
            keys(u, 'kind inputs weights threshold', f'unit {i}')
        elif kind == 'lut':
            keys(u, 'kind inputs table', f'unit {i}')
        else:
            raise ValueError(f'unit {i}: expected threshold or lut')
        ix = tuple(integer(j, 0, n-1, 'input index') for j in array(u['inputs'], 1, 4, 'fanin'))
        if len(set(ix)) != len(ix):
            raise ValueError('duplicate unit input index')
        k = len(ix)
        if kind == 'lut':
            table = tuple(integer(b, 0, 1, 'table bit') for b in array(u['table'], 1<<k, 1<<k, 'table'))
        else:
            ws = tuple(integer(w, -1, 1, 'binary weight') for w in array(u['weights'], k, k, 'weights'))
            if not all(ws):
                raise ValueError('threshold weights must be -1 or +1')
            t = integer(u['threshold'], -k, k+1, 'threshold')
            table = tuple(int(sum(w*((addr>>j)&1) for j,w in enumerate(ws)) >= t)
                          for addr in range(1<<k))
        units.append(Unit(ix, table))
    r = data['readout']
    keys(r, 'weights biases accumulator_bits', 'readout')
    biases = tuple(integer(b, -128, 127, 'bias') for b in array(r['biases'], 2, 10, 'biases'))
    weights = tuple(tuple(integer(w, -8, 7, 'readout weight')
                          for w in array(row, len(units), len(units), 'readout row'))
                    for row in array(r['weights'], len(biases), len(biases), 'readout weights'))
    width = integer(r['accumulator_bits'], 2, 16, 'accumulator_bits')
    bound = 1 << (width-1)
    for b, ws in zip(biases, weights, strict=True):
        if b+sum(min(w,0) for w in ws) < -bound or b+sum(max(w,0) for w in ws) >= bound:
            raise ValueError('accumulator width cannot rule out overflow')
    return Model(n, tuple(units), weights, biases, width)


def predict(model, inputs):
    if len(inputs) != model.input_count or any(type(b) is not int or b not in (0,1) for b in inputs):
        raise ValueError('invalid input bits')
    hidden = [u.table[sum(inputs[i] << j for j,i in enumerate(u.inputs))] for u in model.units]
    scores = [b+sum(w*h for w,h in zip(ws,hidden,strict=True))
              for b,ws in zip(model.biases,model.weights,strict=True)]
    return max(range(len(scores)), key=scores.__getitem__)


class Graph:
    def __init__(self, n):
        self.inputs = tuple(i*2 for i in range(1,n+1))
        self.gates = {}
        self.unique = {}

    def and_(self, a, b):
        if a == b or b == 1:
            return a
        if a == 1:
            return b
        if a == 0 or b == 0 or a == (b^1):
            return 0
        pair = tuple(sorted((a,b), reverse=True))
        if pair not in self.unique:
            node = 2*(len(self.inputs)+len(self.gates)+1)
            self.unique[pair] = node
            self.gates[node] = pair
        return self.unique[pair]

    def or_(self, a, b):
        return self.and_(a^1,b^1)^1

    def xor(self, a, b):
        return self.or_(self.and_(a,b^1), self.and_(a^1,b))

    def mux(self, s, hi, lo):
        if hi == lo:
            return hi
        return self.or_(self.and_(s,hi),self.and_(s^1,lo))

    def add(self, x, y):
        carry = 0
        out = []
        for a,b in zip(x,y,strict=True):
            p = self.xor(a,b)
            out.append(self.xor(p,carry))
            carry = self.or_(self.and_(a,b),self.and_(p,carry))
        return tuple(out)

    def unsigned_gt(self, a, b):
        gt = 0
        for x,y in zip(a,b,strict=True):
            gt = self.mux(self.xor(x,y),x,gt)
        return gt

    def table(self, controls, values):
        if not controls:
            return values[0]
        return self.mux(controls[0],self.table(controls[1:],values[1::2]),
                        self.table(controls[1:],values[::2]))

    def export(self, outputs):
        pending, keep = list(outputs), set()
        while pending:
            v = pending.pop() & ~1
            if v in self.gates and v not in keep:
                keep.add(v)
                pending.extend(self.gates[v])
        n = len(self.inputs)
        ren = {0:0, **{x:x for x in self.inputs}}
        ren.update({v:2*(n+i) for i,v in enumerate(sorted(keep),1)})
        lit = lambda v: ren[v & ~1] | (v & 1)
        depths = dict.fromkeys((0,*self.inputs),0)
        lines = [f'aag {n+len(keep)} {n} 0 {len(outputs)} {len(keep)}',
                 *map(str,self.inputs), *map(lambda v:str(lit(v)),outputs)]
        for v in sorted(keep):
            a,b = self.gates[v]
            depths[v] = 1+max(depths[a & ~1],depths[b & ~1])
            lines.append(f'{lit(v)} {lit(a)} {lit(b)}')
        lines.extend(f'i{i} x{i}' for i in range(n))
        lines.extend(f'o{i} class_bit_{i}' for i in range(len(outputs)))
        return '\n'.join(lines)+'\n', {'and_count':len(keep),'depth':max(depths[v & ~1] for v in outputs)}


def bits(value, width):
    return tuple((value>>j)&1 for j in range(width))


def compile_aag(model):
    g = Graph(model.input_count)
    units = tuple(g.table(tuple(g.inputs[i] for i in u.inputs),u.table) for u in model.units)
    scores = []
    for b,ws in zip(model.biases,model.weights,strict=True):
        total = bits(b,model.width)
        for h,w in zip(units,ws,strict=True):
            if w:
                total = g.add(total,tuple(h if bit else 0 for bit in bits(w,model.width)))
        # Flipping the sign bit maps signed order to unsigned order.
        scores.append((*total[:-1],total[-1]^1))
    best, label = scores[0], bits(0, model.output_count)
    for i, s in enumerate(scores[1:],1):
        replace = g.unsigned_gt(s,best)
        best = tuple(g.mux(replace,a,b) for a,b in zip(s,best,strict=True))
        label = tuple(g.mux(replace,a,b) for a,b in zip(bits(i,model.output_count),label,strict=True))
    return g.export(label)


def model_from_json_bytes(source):
    def object_pairs(items):
        d = {}
        for k,v in items:
            if k in d:
                raise ValueError(f'duplicate JSON key: {k}')
            d[k] = v
        return d
    return parse_model(json.loads(source, object_pairs_hook=object_pairs))


def read_model(path):
    return model_from_json_bytes(path.read_bytes())


def exhaustive_inputs(n):
    if n > 8:
        raise ValueError('exhaustive v0 validation is restricted to 8 inputs')
    return product((0,1),repeat=n)
