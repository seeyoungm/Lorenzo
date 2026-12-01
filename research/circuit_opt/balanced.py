"""Depth-oriented AIG readout: balanced modular sums and a stable argmax tree.

Usage: python -m research.circuit_opt.balanced --output /tmp/lorenzo-balanced
"""
from __future__ import annotations
import argparse
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import random
import time

from lorenzo_circuit.compiler import Graph, bits, compile_aag, read_model, predict
from .optimizer import definitions, load_mdai, metrics, miter, z3_status

ROOT=Path(__file__).resolve().parents[2]
MODES=('sum_tree','balanced')


def reduce_adjacent(nodes, join):
    layer = list(nodes)
    if not layer:
        raise ValueError('empty reduction')
    while len(layer)>1:
        it=iter(layer)
        layer=[a if b is None else join(a,b) for a,b in zip_longest(it,it)]
    return layer[0]


def select(g,right_gt_left,left,right):
    return tuple(g.mux(right_gt_left,b,a) for a,b in zip(left,right,strict=True))


def max_pair(g,left,right):
    lscore,lidx=left
    rscore,ridx=right
    use_right=g.unsigned_gt(rscore,lscore)
    return select(g,use_right,lscore,rscore), select(g,use_right,lidx,ridx)


def compile_balanced(model, mode):
    if mode not in MODES:
        raise ValueError('unknown mode')
    g=Graph(model.input_count)
    H=tuple(g.table(tuple(g.inputs[j] for j in u.inputs),u.table) for u in model.units)
    scores=[]
    sum_schedules=[]
    for b,ws in zip(model.biases, model.weights,strict=True):
        terms=[(bits(b,model.width),())]+[
               (tuple(h if c else 0 for c in bits(w,model.width)),(i,))
               for i,(h,w) in enumerate(zip(H,ws,strict=True)) if w]
        count=len(terms)
        def add(left,right):
            x,idx=left; y,idy=right
            return g.add(x,y),idx+idy
        total,actual_order=reduce_adjacent(terms,add)
        assert actual_order==tuple(i for i,w in enumerate(ws) if w)
        sum_schedules.append(count)
        scores.append(((*total[:-1],total[-1]^1), bits(len(scores),model.output_count)))
    if mode=='balanced':
        groups=[]
        nodes=[(x,(i,)) for i,x in enumerate(scores)]
        def join(left,right):
            l, il=left; r, ir=right
            # Strict comparator retains left on equality; left always has lower labels.
            assert max(il)<min(ir)
            groups.append([list(il),list(ir)])
            return max_pair(g,l,r), il+ir
        (_,label),order=reduce_adjacent(nodes,join)
        assert order==tuple(range(len(scores)))
    else:
        groups=None
        best=scores[0]
        for right in scores[1:]:
            best=max_pair(g,best,right)
        _,label=best
    text,met=g.export(label)
    return text,met,{'per_class_terms_including_bias':sum_schedules,'ordered_tournament_joins':groups}


def bv(lsb):
    x=[f'(ite {a} #b1 #b0)' for a in reversed(lsb)]
    acc=x[-1]
    for a in reversed(x[:-1]):
        acc=f'(concat {a} {acc})'
    return acc


def primitive_proof(width,index_width,timeout=5000):
    """SMT formula proves the emitted generic addition and complete stable merge cells."""
    g=Graph(2*width)
    x,y=g.inputs[:width],g.inputs[width:]
    ad,_=g.export(g.add(x,y))
    variables=[f'v{i}' for i in range(2*width)]
    defs,got=definitions(ad,'g',variables)
    decl=[f'(declare-const {v} Bool)' for v in variables]
    vx,vy=bv(variables[:width]),bv(variables[width:])
    p=[f'(set-option :timeout {timeout})',*decl,*defs,
       f'(assert (distinct {bv(got)} (bvadd {vx} {vy})))','(check-sat)']
    add_status=z3_status('\n'.join(p))
    g=Graph(2*(width+index_width))
    x,y=g.inputs[:width],g.inputs[width:2*width]
    ia,ib=g.inputs[2*width:2*width+index_width],g.inputs[2*width+index_width:]
    # Use the actual sign-wire flip and merge path emitted in the readout.
    s,o=max_pair(g,((*x[:-1],x[-1]^1),ia),((*y[:-1],y[-1]^1),ib))
    m,_=g.export((*s[:-1],s[-1]^1,*o))
    variables=[f'v{i}' for i in range(len(g.inputs))]
    decl=[f'(declare-const {v} Bool)' for v in variables]
    vx,vy=bv(variables[:width]),bv(variables[width:2*width])
    va,vb=bv(variables[2*width:2*width+index_width]),bv(variables[2*width+index_width:])
    defs,got=definitions(m,'g',variables)
    p=[f'(set-option :timeout {timeout})',*decl,*defs,
       f'(define-fun right () Bool (bvsgt {vy} {vx}))',
       f'(assert (or (distinct {bv(got[:width])} (ite right {vy} {vx})) '
       f'(distinct {bv(got[width:])} (ite right {vb} {va}))))','(check-sat)']
    merge_status=z3_status('\n'.join(p))
    return {'accumulator_bits':width,'class_index_bits':index_width,
            'emitted_adder_vs_modular_bvadd':add_status,
            'emitted_merge_vs_signed_gt_mux_including_equal_scores':merge_status}


def eval_many(graph,rows):
    """Whole-file AAG replay, with independent parsed gate representation."""
    N=len(rows)
    mask=(1<<N)-1
    V=[0,*[sum(x<<i for i,x in enumerate(col)) for col in zip(*rows,strict=True)]]
    def value(v): return V[v//2]^(mask if v&1 else 0)
    for a,b in graph._gates:
        V.append(value(a)&value(b))
    score=[value(q) for q in graph.outputs]
    out=[sum(((v>>i)&1)<<j for j,v in enumerate(score)) for i in range(N)]
    for i in range(min(N,16)):
        assert out[i]==sum(b<<j for j,b in enumerate(graph.evaluate(rows[i])))
    return out


def test_inputs(n,N=1024):
    rng=random.Random(687103)
    return [(0,)*n,(1,)*n]+[tuple(rng.getrandbits(1) for _ in range(n)) for _ in range(N-2)]


def hash_text(s): return sha256(s.encode('ascii')).hexdigest()


def run(model_path, expected, mdai, output, whole_timeout):
    model=read_model(model_path)
    assert sha256(model_path.read_bytes()).hexdigest()==expected['checkpoint_sha256']
    output.mkdir(parents=True,exist_ok=True)
    ref,baseline=compile_aag(model)
    assert hash_text(ref)==expected['aag_sha256']
    (output/'reference.aag').write_text(ref,encoding='ascii')
    rows=test_inputs(model.input_count)
    integer_ref=[predict(model,row) for row in rows]
    assert eval_many(mdai.AIG.from_aag(ref),rows)==integer_ref
    proof=primitive_proof(model.width,model.output_count)
    proof_ok=all(v=='unsat' for k,v in proof.items() if not k.endswith('bits'))
    root={'model_checkpoint_sha256':expected['checkpoint_sha256'],
          'source':{'metrics':baseline,'aag_sha256':hash_text(ref),'synthetic_predictions_compared':len(rows)},
          'generic_primitive_smt':proof,
          'proof_scope': 'Compositional over all bitlevel inputs when primitive checks pass; not a global SMT miter result. Unchanged hidden table gates serve as leaves. Tree addition is associative modulo 2^W and the model bounds exclude signed overflow. The same ordered adjacent intervals are reduced by strict signed greater-than, with ties kept to the lower-index interval.',
          'modes':{}}
    for mode in MODES:
        start=time.perf_counter()
        body,met,schedule=compile_balanced(model,mode)
        seconds=time.perf_counter()-start
        (output/(mode+'.aag')).write_text(body,encoding='ascii')
        assert metrics(mdai,body)==met
        mismatches=sum(a!=b for a,b in zip(eval_many(mdai.AIG.from_aag(body),rows),integer_ref,strict=True))
        if mismatches:
            raise AssertionError(f'{mode}: {mismatches} synthetic prediction mismatches')
        status=miter(ref,body,whole_timeout) if whole_timeout else 'not_run'
        if status=='sat':
            raise AssertionError(f'{mode}: full miter found disagreement')
        root['modes'][mode]={
             'metrics':met,'aag_sha256':hash_text(body),'compile_seconds':round(seconds,6),
             'synthetic_predictions_compared':len(rows),'synthetic_disagreements':mismatches,
             'full_z3_miter':status,
             'compositional_status':'proved_by_primitive_unsat_and_stated_composition' if proof_ok else 'not_proven',
             'schedule':schedule}
    return root


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mdai-aig',type=Path,default=ROOT.parent/'December-Math'/'repo_aig.py')
    p.add_argument('--output',type=Path,default=Path('/tmp/lorenzo-balanced'))
    p.add_argument('--receipt',type=Path,default=Path(__file__).with_name('balanced-results.json'))
    p.add_argument('--whole-timeout',type=int,default=0,help='Optional Z3 full-miter timeout in milliseconds; unknown is not proof.')
    args=p.parse_args()
    mdai=load_mdai(args.mdai_aig)
    source=ROOT/'research'/'digits'
    finalists=json.loads((source/'finalists.json').read_text())
    receipt={'finalists_sha256':sha256((source/'finalists.json').read_bytes()).hexdigest(),
             'mdai_parser_sha256':sha256(args.mdai_aig.read_bytes()).hexdigest(),
             'runner_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
             'final_test_evaluated':False,'trained_again':False,'results':{}}
    for family,item in finalists['selected'].items():
        d=run(source/item['checkpoint'],item,mdai,args.output/family,args.whole_timeout)
        receipt['results'][family]=d
        print(family,d['source']['metrics'],d['generic_primitive_smt'],[(k,v['metrics']) for k,v in d['modes'].items()],flush=True)
    args.receipt.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    main()
