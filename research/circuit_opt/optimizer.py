"""Compare the initial Lorenzo AAG, MathDiscoveryAI local search and ABC."""
import argparse
import ctypes
import ctypes.util
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
import sys
import time

from lorenzo_circuit.compiler import Graph, bits, compile_aag, read_model

PIN = '7e869748a1b04d2f45a681286263d9cdf2a9c20d66ba7a403797fb1836fa65a1'


def load_mdai(path):
    if sha256(path.read_bytes()).hexdigest() != PIN:
        raise ValueError('MathDiscoveryAI source does not match the pinned AAG implementation')
    spec = spec_from_file_location('_lorenzo_w3_mdai',path)
    m = module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def table_choice(unit, mdai):
    """Score all orders in MathDiscoveryAI, with row order converted explicitly."""
    k = len(unit.inputs)
    best = None
    for order in permutations(range(k)):
        rows = []
        for row in product((0,1),repeat=k):
            addr = sum(bit<<i for bit,i in zip(row,order,strict=True))
            rows.append(unit.table[addr])
        a = mdai.compile_truth_table(rows,tuple(f'x{j}' for j in order))
        met = a.metrics()
        key = (met.and_count,met.depth,order)
        if best is None or key < best[0]:
            best = key,a
    return best


def readout(model, g, units):
    """Identical deterministic readout in original and local candidate."""
    scores = []
    for b, ws in zip(model.biases,model.weights,strict=True):
        total = bits(b,model.width)
        for h,w in zip(units,ws,strict=True):
            if w:
                total = g.add(total,tuple(h if bit else 0 for bit in bits(w,model.width)))
        scores.append((*total[:-1],total[-1]^1))
    best, label = scores[0], bits(0,model.output_count)
    for i,s in enumerate(scores[1:],1):
        use = g.unsigned_gt(s,best)
        best = tuple(g.mux(use,a,b) for a,b in zip(s,best,strict=True))
        label = tuple(g.mux(use,a,b) for a,b in zip(bits(i,model.output_count),label,strict=True))
    return g.export(label)


def emit(model, mdai, mode):
    g = Graph(model.input_count)
    units, cuts = [], []
    for u in model.units:
        inputs = tuple(g.inputs[j] for j in u.inputs)
        if mode=='reference':
            value = g.table(inputs,u.table)
        else:
            (_,_,order),a = table_choice(u,mdai)
            remap = {0:0, **dict(zip(a.input_literals,(inputs[j] for j in order),strict=True))}
            def conv(v):
                return remap[v&~1]^(v&1)
            for j,(v,w) in enumerate(a._gates,len(inputs)+1):
                remap[2*j] = g.and_(conv(v),conv(w))
            value = conv(a.outputs[0])
        units.append(value)
        # Preserve the exact local cut emitted into the composed graph.
        cut = restrict(g,inputs,value)
        cuts.append(cut)
    return readout(model,g,units), cuts


def restrict(g, leaves, out):
    h = Graph(len(leaves))
    remap = {0:0,**dict(zip(leaves,h.inputs,strict=True))}
    def go(lit):
        v = lit&~1
        if v not in remap:
            a,b = g.gates[v]
            remap[v]=h.and_(go(a),go(b))
        return remap[v]^(lit&1)
    return h.export((go(out),))[0]


def z3_status(text):
    soname=ctypes.util.find_library('z3')
    if not soname:
        raise OSError('no system libz3 found')
    z=ctypes.CDLL(soname)
    def bind(name,ret,args):
        f=getattr(z,name)
        f.restype=ret
        f.argtypes=args
        return f
    ptr=ctypes.c_void_p
    config=bind('Z3_mk_config',ptr,[])()
    ctx=bind('Z3_mk_context',ptr,[ptr])(config)
    bind('Z3_del_config',None,[ptr])(config)
    try:
        evaluate=bind('Z3_eval_smtlib2_string',ctypes.c_char_p,[ptr,ctypes.c_char_p])
        return evaluate(ctx,text.encode()).decode().strip().splitlines()[0]
    finally:
        bind('Z3_del_context',None,[ptr])(ctx)


def definitions(text, prefix, common_inputs):
    hdr,*lines=text.splitlines()
    kind,m,n,l,o,g=hdr.split()
    m,n,l,o,g=map(int,(m,n,l,o,g))
    if kind!='aag' or l or n != len(common_inputs):
        raise ValueError('unexpected AAG header')
    graph={0:'false'}
    graph.update(dict(zip(map(int,lines[:n]),common_inputs,strict=True)))
    defs=[]
    def val(v):
        name=graph[v&~1]
        return f'(not {name})' if v&1 else name
    for line in lines[n+o:n+o+g]:
        v,a,b=map(int,line.split())
        name=f'{prefix}{v}'
        defs.append(f'(define-fun {name} () Bool (and {val(a)} {val(b)}))')
        graph[v]=name
    return defs,[val(int(v)) for v in lines[n:n+o]]


def miter(a,b,timeout=2500):
    n=int(a.split()[2])
    inp=[f'x{i}' for i in range(n)]
    da,oa=definitions(a,'a',inp)
    db,ob=definitions(b,'b',inp)
    mismatch=' '.join(f'(xor {x} {y})' for x,y in zip(oa,ob,strict=True))
    return z3_status('\n'.join([f'(set-option :timeout {timeout})',*(f'(declare-const {x} Bool)' for x in inp),
                                  *da,*db,f'(assert (or {mismatch}))','(check-sat)']))


def write_binary(aag,path):
    hdr,*lines=aag.splitlines()
    m,n,l,o,k=map(int,hdr.split()[1:])
    if l or m != n+k or list(map(int,lines[:n]))!=list(range(2,2*n+1,2)):
        raise ValueError('expected dense combinational AAG')
    out=bytearray((f'aig {m} {n} 0 {o} {k}\n'+'\n'.join(lines[n:n+o])+'\n').encode())
    def delta(x):
        while x>127:
            out.append((x&127)|128)
            x>>=7
        out.append(x)
    for line in lines[n+o:n+o+k]:
        v,a,b=map(int,line.split())
        delta(v-a)
        delta(a-b)
    path.write_bytes(out)


def read_binary(path):
    with path.open('rb') as f:
        tag,*nums=f.readline().split()
        m,n,l,o,g=map(int,nums[:5])
        if tag!=b'aig' or l or m!=n+g or any(map(int,nums[5:])):
            raise ValueError('unexpected binary AIGER header')
        outs=[int(f.readline()) for _ in range(o)]
        def delta():
            result=0
            for i in range(0,70,7):
                b=f.read(1)
                if not b:
                    raise ValueError('truncated binary AIG')
                result|=(b[0]&127)<<i
                if b[0]<128:
                    return result
            raise ValueError('invalid delta')
        lines=[f'aag {m} {n} 0 {o} {g}',*map(str,range(2,2*n+1,2)),*map(str,outs)]
        for v in range(2*(n+1),2*(m+1),2):
            a=v-delta()
            b=a-delta()
            if not 0<=b<=a<v:
                raise ValueError('invalid binary AIG gate')
            lines.append(f'{v} {a} {b}')
        return '\n'.join(lines)+'\n'


def run_abc(exe, source, root, budget):
    a,b=root/'input.aig',root/'abc.aig'
    write_binary(source,a)
    if b.exists():
        b.unlink()
    p=subprocess.run([str(exe.resolve()),'-c','read_aiger input.aig; strash; balance; rewrite; refactor; rewrite -z; balance; write_aiger abc.aig'],
                     cwd=root,text=True,capture_output=True,check=True,timeout=budget)
    v=subprocess.run([str(exe.resolve()),'-c','cec input.aig abc.aig'],
                     cwd=root,text=True,capture_output=True,check=True,timeout=budget)
    return read_binary(b),p.stdout+v.stdout


def metrics(mdai,text):
    m=mdai.AIG.from_aag(text).metrics()
    return {'and_count':m.and_count,'depth':m.depth}


def evaluate(model_file, mdai, output, abc=None, timeout=2500):
    output.mkdir(parents=True,exist_ok=True)
    model=read_model(model_file)
    source, sm=compile_aag(model)
    s, before = emit(model,mdai,'reference')
    if s != (source,sm):
        raise AssertionError('reference reconstruction differs')
    start=time.monotonic()
    (candidate, cm), after=emit(model,mdai,'local')
    elapsed=time.monotonic()-start
    statuses=[miter(a,b,timeout) for a,b in zip(before,after,strict=True)]
    # The original is reproduced byte-for-byte above. Both outputs are built
    # by the identical deterministic head on the same ordered list of cut
    # signals. Each miter substitutes its cut's same distinct input wires.
    # Thus a passed set of cuts proves the composed outputs equivalent.
    report={'model_sha256':sha256(model_file.read_bytes()).hexdigest(),
            'scope':'unrestricted Boolean inputs, output class bits',
            'reference':sm,'reference_sha256':sha256(source.encode()).hexdigest(),
            'mdai_source_sha256':PIN,
            'mdai':{'metrics':cm,'search_seconds':elapsed,'cut_statuses':statuses,
                    'proof':'z3_unsat_all_cuts_same_readout' if all(x=='unsat' for x in statuses) else 'not_proven',
                    'aag_sha256':sha256(candidate.encode()).hexdigest()},
            'abc':{'status':'not_run'}}
    (output/'reference.aag').write_text(source)
    (output/'mdai.aag').write_text(candidate)
    if abc is not None:
        try:
            start=time.monotonic()
            text,log=run_abc(abc,source,output,60)
            elapsed=time.monotonic()-start
            (output/'abc.aag').write_text(text)
            (output/'abc.log').write_text(log)
            status=miter(source,text,timeout)
            report['abc']={'status':'ran','metrics':metrics(mdai,text),'optimization_and_cec_seconds':elapsed,
                           'z3_whole_miter':status,'abc_cec_equivalent':'Networks are equivalent' in log,
                           'aag_sha256':sha256(text.encode()).hexdigest()}
        except (OSError,ValueError,subprocess.SubprocessError) as e:
            report['abc']={'status':'blocked','reason':str(e)}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('--mdai-aig',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--abc',type=Path)
    p.add_argument('--z3-timeout-ms',type=int,default=2500)
    args=p.parse_args()
    print(json.dumps(evaluate(args.model,load_mdai(args.mdai_aig),args.output,args.abc,args.z3_timeout_ms),indent=2))


if __name__=='__main__':
    main()
