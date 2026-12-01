"""Lorenzo Week 2: train and freeze validation candidates; never evaluate final holdout."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from lorenzo_circuit.compiler import compile_aag, parse_model

PROTOCOL=json.loads((HERE/'protocol.json').read_text())
POWERS=2**np.arange(4)
SEEDS=PROTOCOL['seeds']
WIDTHS=PROTOCOL['widths']
EPOCHS=PROTOCOL['epoch_count']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def put(path, obj):
    path.write_text(json.dumps(obj,separators=(',',':'))+'\n', encoding='utf-8')


def split():
    data=load_digits()
    tv, te=train_test_split(np.arange(len(data.target)),test_size=.2,
        stratify=data.target,random_state=PROTOCOL['split_seeds'][0])
    tr, va=train_test_split(tv,test_size=.25,stratify=data.target[tv],
        random_state=PROTOCOL['split_seeds'][1])
    split_ids={'train':tr.tolist(),'validation':va.tolist(),'final_test_unscored':te.tolist()}
    assert len(set(tr)&set(va))==len(set(tr)&set(te))==len(set(va)&set(te))==0
    # No final rows or labels returned to the experiment path.
    return (data.data[tr]>=8).astype(np.float64),data.target[tr],(data.data[va]>=8).astype(np.float64),data.target[va],split_ids


def wiring(x,width,seed):
    rng=np.random.default_rng(seed+56113)
    p=x.mean(axis=0); v=np.sqrt(p*(1-p))
    return np.stack([rng.choice(64,4,replace=False,p=v/v.sum()) for _ in range(width)])


def initial(kind, x, width, seed, wires):
    rng=np.random.default_rng(seed+331)
    head=rng.normal(0,1,(width,10)); bias=np.zeros(10)
    if kind=='lut':
        return [rng.normal(0,.4,(width,16)),head,bias]
    if kind=='threshold':
        w=rng.normal(0,.39,(width,4))
        t=np.rint((x[:,wires]*(2*(w>=0)-1)).sum(2).mean(0))+rng.normal(0,.22,width)
        return [w,t,head,bias]
    if kind=='control':
        return [rng.normal(0, np.sqrt(2/64),(64,width)),np.zeros(width), head/2,bias]
    raise ValueError('unknown model')


def quant_head(W,b):
    return np.round(W).clip(-8,7),np.round(b).clip(-128,127)


def forward(kind, p, x, local=None):
    W,b=p[-2:]
    if kind=='lut':
        a=local
        H=(p[0][np.arange(p[0].shape[0])[None,:],a]>=0).astype(float)
        extra=a
    elif kind=='threshold':
        s=local
        w=2*(p[0]>=0)-1
        t=p[1].round().clip(-4,5)
        margin=(s*w).sum(axis=2)-t
        H=(margin>=0).astype(float)
        extra=margin
    elif kind=='control':
        margin=x@p[0]+p[1]
        H=np.maximum(margin,0)
        return H@W+b,H,(H>0)
    else:
        raise ValueError('unknown model')
    W,b=quant_head(W,b)
    return H@W+b,H,extra


def ce_grad(z,y):
    g=np.exp(z-z.max(1,keepdims=True))
    g/=g.sum(1,keepdims=True)
    g[np.arange(len(y)),y]-=1
    return g/len(y)


def train(kind,x,y,width,seed,wires):
    p=initial(kind,x,width,seed,wires)
    m=[np.zeros_like(q) for q in p]; second=[np.zeros_like(q) for q in p]
    rng=np.random.default_rng(seed+87167)
    local=None
    if kind=='threshold':
        local=x[:,wires]
    if kind=='lut':
        local=(x[:,wires]@POWERS).astype(np.intp)
    step=0
    lr=PROTOCOL['float_control_learning_rate'] if kind=='control' else PROTOCOL['learning_rate']
    for epoch in range(EPOCHS):
        order=rng.permutation(len(x))
        for batch in np.array_split(order,int(np.ceil(len(order)/64))):
            step+=1
            xx, yy=x[batch],y[batch]
            xl=None if local is None else local[batch]
            z,h,extra=forward(kind,p,xx,xl)
            if kind=='control':
                g=ce_grad(z,yy)
                ph=(g@p[-2].T)*extra
                grads=[xx.T@ph,ph.sum(0),h.T@g,g.sum(0)]
            else:
                g=ce_grad(z/PROTOCOL['quant_logit_divisor'],yy)/PROTOCOL['quant_logit_divisor']
                ph=g@quant_head(*p[-2:])[0].T
                gh=[h.T@g,g.sum(0)]
                if kind=='lut':
                    # Numpy bincount sends a sample's derivative directly to the LUT cell it visited.
                    flat=extra + (np.arange(width)*16)[None,:]
                    delta=np.bincount(flat.ravel(),weights=ph.ravel(),minlength=16*width).reshape(width,16)
                    grads=[delta,*gh]
                else:
                    # Soft STE: credit decreases away from the switch but never vanishes.
                    delta=ph * (1/(1+np.abs(extra-.5)))
                    grads=[(delta[:,:,None]*(xl-.5)).sum(0),-delta.sum(0),*gh]
            for a,f,s,d in zip(p,m,second,grads,strict=True):
                f*=.9; f+=.1*d
                s*=.999; s+=.001*d*d
                a-=lr*(f/(1-.9**step))/(np.sqrt(s/(1-.999**step))+1e-8)
            if kind=='lut':
                np.clip(p[0],-1.2,1.2,out=p[0])
            elif kind=='threshold':
                np.clip(p[0],-1.2,1.2,out=p[0])
                np.clip(p[1],-4.4,5.4,out=p[1])
            if kind!='control':
                np.clip(p[-2],-8.,7.,out=p[-2])
                np.clip(p[-1],-128.,127.,out=p[-1])
    return p


def save_model(kind,p,wires,width):
    weights,biases=quant_head(*p[-2:])
    unit_base=[{'kind':kind,'inputs':ix.tolist()} for ix in wires]
    if kind=='threshold':
        for i,s in enumerate(unit_base):
            s.update(weights=(2*(p[0][i]>=0)-1).tolist(),
                     threshold=int(p[1][i].round().clip(-4,5)))
    else:
        for i,s in enumerate(unit_base):
            s.update(table=(p[0][i]>=0).astype(int).tolist())
    return {'schema':'lorenzo-aig/v0','input_count':64,'units':unit_base,
            'readout':{'weights':weights.astype(int).T.tolist(),'biases':biases.astype(int).tolist(),
                       'accumulator_bits':PROTOCOL['accumulator_bits'][str(width)]}}


def logits(kind,p,x,wires):
    local=x[:,wires] if kind=='threshold' else ((x[:,wires]@POWERS).astype(np.intp) if kind=='lut' else None)
    return forward(kind,p,x,local)[0]


def load_mdai(path):
    spec=importlib.util.spec_from_file_location('_week2_independent_math_aig',path)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m.AIG


def evaluate_aag(graph,x):
    """Independent parsed AIG, bit-parallel across all observed validation rows.

    Cross-check its ordinary scalar evaluate() on the first 16 rows.
    """
    n=len(x)
    rows=np.packbits(x.astype(np.uint8),axis=0,bitorder='little').T
    values=[0,*[int.from_bytes(col.tobytes(),'little') for col in rows]]
    mask=(1<<n)-1
    def lit(l):
        return values[l//2] ^ (mask if l&1 else 0)
    for a,b in graph._gates:
        values.append(lit(a)&lit(b))
    buffers=np.stack([np.unpackbits(np.frombuffer(lit(o).to_bytes((n+7)//8,'little'),dtype=np.uint8),bitorder='little')[:n]
                    for o in graph.outputs],axis=1)
    for i in range(min(n,16)):
        assert tuple(buffers[i])==graph.evaluate(x[i].astype(int).tolist())
    return buffers @ (2**np.arange(len(graph.outputs)))


def collision(x,y):
    d={}
    for k,l in zip(np.packbits(x.astype(np.uint8),axis=1,bitorder='little'),y,strict=True):
        hist=d.setdefault(k.tobytes(),np.zeros(10,np.intp))
        hist[l]+=1
    return {'n':len(y),'unique_inputs':len(d),'conflicting_patterns':sum(int((h>0).sum()>1) for h in d.values()),
            'minimum_empirical_errors':sum(int(h.sum()-h.max()) for h in d.values())}


def freeze(out, rows, mdai_sha, split_sha):
    selected={}
    for kind in ('threshold','lut'):
        groups={w:[r for r in rows if r['family']==kind and r['width']==w] for w in WIDTHS}
        eligible={w:rr for w,rr in groups.items() if len(rr)==len(SEEDS) and all(r['validation_aag_disagreements']==0 for r in rr)}
        if not eligible: raise RuntimeError(f'No eligible {kind} family family')
        winning=max(eligible,key=lambda w:(sum(r['validation_correct'] for r in eligible[w]),-w))
        med=sorted(eligible[winning],key=lambda r:(r['validation_correct'],r['seed']))[len(SEEDS)//2]
        selected[kind]={**med,'sum_validation_correct_by_width':{w:sum(r['validation_correct'] for r in rr) for w,rr in eligible.items()}}
    result={'status':'finalists_frozen_from_validation_only','selected':selected,
            'aig_parser_sha256':mdai_sha,'split_sha256':split_sha,
            'protocol_sha256':sha((HERE/'protocol.json').read_bytes()),'final_test_evaluated':False}
    put(out/'finalists.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mdai-aig',type=Path,default=ROOT.parent/'December-Math'/'repo_aig.py')
    parser.add_argument('--output',type=Path,default=HERE)
    args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    (out/'models').mkdir(exist_ok=True)
    x,y,u,v,indices=split()
    put(out/'split-receipt.json',indices)
    parser_sha=sha(args.mdai_aig.read_bytes())
    split_sha=sha((out/'split-receipt.json').read_bytes())
    AIG=load_mdai(args.mdai_aig)
    results={'protocol_sha256':sha((HERE/'protocol.json').read_bytes()),'runner_sha256':sha(Path(__file__).read_bytes()),
             'aig_parser_sha256':parser_sha,'split_sha256':split_sha,
             'python':platform.python_version(),'numpy':np.__version__,'scikit_learn':sklearn.__version__,
             'train_collision':collision(x,y),'validation_collision':collision(u,v),
             'train_n':len(y),'validation_n':len(v),'final_test_n':len(indices['final_test_unscored']),
             'final_test_evaluated':False,'rows':[]}
    with threadpool_limits(limits=1):
        for width in WIDTHS:
            for seed in SEEDS:
                wires=wiring(x,width,seed)
                for kind in ('threshold','lut','control'):
                    t=time.perf_counter()
                    p=train(kind,x,y,width,seed,wires)
                    secs=time.perf_counter()-t
                    pred=logits(kind,p,u,wires).argmax(axis=1)
                    row={'family':kind,'width':width,'seed':seed,
                         'validation_correct':int((pred==v).sum()),'validation_n':len(v),'training_wall_seconds':round(secs,6)}
                    if kind!='control':
                        fn=Path('models')/f'{kind}-{width}-s{seed}.json'
                        model=save_model(kind,p,wires,width); put(out/fn,model)
                        ref,metrics=compile_aag(parse_model(model))
                        graph=AIG.from_aag(ref)
                        assert len(graph.input_names)==64 and len(graph.outputs)==4
                        num=evaluate_aag(graph,u)
                        A=graph.metrics()
                        row.update(checkpoint=str(fn),checkpoint_sha256=sha((out/fn).read_bytes()),
                                   aag_sha256=sha(ref.encode('ascii')),reachable_ands=A.and_count,depth=A.depth,
                                   accumulator_bits=model['readout']['accumulator_bits'],
                                   head_nonzeros=int(np.count_nonzero(model['readout']['weights'])),
                                   validation_aag_disagreements=int((num!=pred).sum()),validation_integer_agreement_rows=len(num))
                    results['rows'].append(row)
                    put(out/'results.json',results)
                    print(json.dumps(row),flush=True)
        freeze(out,results['rows'],parser_sha,split_sha)

if __name__=='__main__':
    main()
