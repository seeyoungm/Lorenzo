"""Compare final serialized AAGs with the exact integer model on pinned validation + generated inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

from sklearn.datasets import load_digits

from lorenzo_circuit.compiler import model_from_json_bytes, predict
from lorenzo_circuit.pinned import MDAI_SHA256, load_mdai
from research.circuit_opt.optimizer import miter


def digest(data):
    return sha256(data).hexdigest()


def calculate(model, graph, rows, expected):
    if len(graph.input_names) != model.input_count or len(graph.outputs) != model.output_count:
        raise ValueError('AAG width mismatch')
    mask=(1<<len(rows))-1
    nodes=[0,*(sum(row[i]<<j for j,row in enumerate(rows)) for i in range(model.input_count))]
    def lit(v):
        return nodes[v>>1]^(mask if v&1 else 0)
    for a,b in graph._gates:
        nodes.append(lit(a)&lit(b))
    bits=[lit(x) for x in graph.outputs]
    observed=[sum(((x>>j)&1)<<k for k,x in enumerate(bits)) for j in range(len(rows))]
    bad=[i for i,(a,b) in enumerate(zip(observed,expected,strict=True)) if a!=b]
    for i in range(min(4,len(rows))):
        if observed[i] != sum(b<<k for k,b in enumerate(graph.evaluate(rows[i]))):
            raise AssertionError('packed and scalar AAG evaluation disagree')
    return {'rows':len(rows),'mismatches':len(bad),'first':None if not bad else
            {'index':bad[0],'input':list(rows[bad[0]]),'expected':expected[bad[0]],'observed':observed[bad[0]]}}


def data_sets(split_path, expected_sha, n):
    split_bytes=split_path.read_bytes()
    if digest(split_bytes)!=expected_sha:
        raise ValueError('split receipt digest mismatch')
    s=json.loads(split_bytes)
    tr, va, te=(s[k] for k in ('train','validation','final_test_unscored'))
    flat=tr+va+te
    if (len(tr),len(va),len(te))!=(1077,360,360) or set(flat)!=set(range(1797)):
        raise ValueError('unexpected or overlapping split')
    v=(load_digits().data[va]>=8).astype(int).tolist()
    rng=random.Random(71103)
    random_rows=[]
    for kind in ('sparse','uniform','dense'):
        for _ in range(1024):
            r=[rng.randrange(8) for _ in range(n)]
            random_rows.append(tuple(int(k<(1 if kind=='sparse' else 4 if kind=='uniform' else 7)) for k in r))
    return {'validation':v,'generated':[(0,)*n,(1,)*n,*random_rows]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family',choices=('lut','threshold'),required=True)
    p.add_argument('--mdai-aig',type=Path,required=True)
    p.add_argument('--circuits',type=Path,required=True,help='directory containing reference.aag and candidate AAGs')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    mdai=load_mdai(a.mdai_aig)
    digits=Path(__file__).resolve().parents[1]/'digits'
    f=json.loads((digits/'finalists.json').read_bytes())
    model_entry=f['selected'][a.family]
    model_bytes=(digits/model_entry['checkpoint']).read_bytes()
    if digest(model_bytes)!=model_entry['checkpoint_sha256']:
        raise ValueError('checkpoint digest mismatch')
    model=model_from_json_bytes(model_bytes)
    datasets=data_sets(digits/'split-receipt.json',f['split_sha256'],model.input_count)
    expected={kind:[predict(model,r) for r in rows] for kind,rows in datasets.items()}
    report={'family':a.family,'model_sha256':digest(model_bytes),'parser_sha256':MDAI_SHA256,
            'split_sha256':f['split_sha256'],'generated_seed':71103,'final_test_evaluated':False,
            'scope':'observed replay, not an equivalence proof','files':{}}
    names=['reference','mdai','balanced','abc']
    originals=(a.circuits/'reference.aag').read_bytes()
    if digest(originals)!=model_entry['aag_sha256']:
        raise ValueError('reference AAG digest mismatch')
    for name in names:
        path=a.circuits/(name+'.aag')
        if name=='abc' and not path.exists():
            report['files'][name]={'status':'unavailable'}
            continue
        source=path.read_bytes()
        graph=mdai.AIG.from_aag(source.decode('ascii'))
        checks={kind:calculate(model,graph,rows,expected[kind]) for kind,rows in datasets.items()}
        report['files'][name]={'aag_sha256':digest(source),'checks':checks}
        if name=='mdai':
            report['files'][name]['direct_z3_miter_2500ms']=miter(originals.decode('ascii'),source.decode('ascii'),2500)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    return int(any(m['mismatches'] for v in report['files'].values() for m in v.get('checks',{}).values()))


if __name__=='__main__':
    raise SystemExit(main())
