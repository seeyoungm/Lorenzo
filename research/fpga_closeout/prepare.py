from pathlib import Path
import argparse, json, hashlib, random, sys
P=Path
parser=argparse.ArgumentParser()
parser.add_argument('source',type=P,help='Directory with repo/, and decompressed balanced AAG inputs')
a=parser.parse_args()
root=a.source.resolve()
sys.path.insert(0,str(root/'repo'))
from lorenzo_circuit.compiler import read_model,predict
D=P('designs')
receipt=json.loads((root/'repo/research/circuit_opt/abc-balanced-results.json').read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def lit(n,w):
    return f"-{w}'sd{-n}" if n<0 else f"{w}'sd{n}"
def rtl(m):
    w=m.width
    ls=[]
    for j,u in enumerate(m.units):
        bits=sum(v<<i for i,v in enumerate(u.table))
        k=len(u.inputs)
        addr=', '.join(f'x[{i}]' for i in reversed(u.inputs))
        ls += [f"localparam [{(1<<k)-1}:0] T{j} = {1<<k}'h{bits:x};",
               f"wire h{j} = T{j}[{{{addr}}}];"]
    def tree(nodes,join):
        while len(nodes)>1:
            nodes=[join(nodes[i],nodes[i+1]) if i+1<len(nodes) else nodes[i] for i in range(0,len(nodes),2)]
        return nodes[0]
    def s(x):return f'wire signed [{w-1}:0] {x};'
    ss=[]
    for c,(b,row) in enumerate(zip(m.biases,m.weights)):
        coeffs=[lit(b,w)]
        for j,v in enumerate(row):
            if not v:continue
            n=f't{c}_{j}'; ls.extend([s(n),f"assign {n} = h{j} ? {lit(v,w)} : {lit(0,w)};"]); coeffs.append(n)
        def add(x,y):
            n=f'a{len(ls)}';ls.extend([s(n),f'assign {n} = {x} + {y};']); return n
        ss.append((tree(coeffs,add),f"4'd{c}"))
    def cmp(x,y):
        n=f'c{len(ls)}';lx,li=x;rx,ri=y
        ls.extend([s(n),f'wire {n}l = {lx} >= {rx};',f'assign {n} = {n}l ? {lx} : {rx};',
                   f'wire [3:0] {n}i = {n}l ? {li} : {ri};'])
        return n,f'{n}i'
    _,idx=tree(ss,cmp)
    return '\n'.join(ls+[f'assign q = {idx};'])
def from_aag(p):
    ls=p.read_text().splitlines()
    typ,m,i,l,o,n=ls[0].split()
    assert (typ,i,l,o)==('aag','64','0','4')
    i,o,n=map(int,(i,o,n))
    def v(b):
        a,inv=divmod(int(b),2); return ('~' if inv else '') + (f'n{a}' if a else "1'b0")
    wires=[f'wire {v(b)} = x[{j}];' for j,b in enumerate(ls[1:1+i])]
    for ln in ls[1+i+o:1+i+o+n]:
        z,a,b=ln.split();wires.append(f'wire {v(z)} = {v(a)} & {v(b)};')
    wires += [f'assign q[{j}] = {v(b)};' for j,b in enumerate(ls[1+i:1+i+o])]
    return '\n'.join(wires)
def emit(name,kind,body):
    out=D/name
    out.mkdir(exist_ok=True,parents=True)
    (out/f'{kind}.v').write_text('module classify(input wire [63:0] x, output wire [3:0] q);\n'+body+'''
endmodule
module top(input wire clk, input wire [63:0] xin, output reg [3:0] y);
reg [63:0] x;
wire [3:0] q;
classify DUT(x,q);
always @(posedge clk) begin x <= xin; y <= q; end
endmodule
''')
def accepted_hashes(obj):
    if isinstance(obj,dict):
        for k,v in obj.items():
            if k in ('aag_sha256','model_sha256'):yield v
            else:yield from accepted_hashes(v)
    elif isinstance(obj,list):
        for v in obj:yield from accepted_hashes(v)
hashes=set(accepted_hashes(receipt))
proof={}
for name,key in [('threshold','threshold-64-s37'),('lut','lut-64-s23')]:
    p=root/f'repo/research/digits/models/{key}.json'
    assert sha(p) in hashes,p
    m=read_model(p)
    emit(name,'rtl',rtl(m))
    rng=random.Random(11023)
    vec=[0,(1<<64)-1,0xAAAAAAAAAAAAAAAA,0x5555555555555555]+[x for i in range(64) for x in (1<<i, ((1<<64)-1)^(1<<i))]
    vec += [rng.getrandbits(64) for i in range(4096)]
    vec += [sum((rng.random()<q)<<i for i in range(64)) for q in (0.05,0.25,0.75,0.95) for _ in range(512)]
    (D/name/'vectors.txt').write_text(''.join(f'{x:016x} {predict(m,[(x>>i)&1 for i in range(64)]):x}\n' for x in vec))
    proof[name]={'model_sha256':sha(p),'vectors_count':len(vec)}
    for kind in ['balanced']:
        q=root/f'{name}-run/{name}/{kind}/abc.aag'
        assert sha(q) in hashes,q
        emit(name,kind,from_aag(q))
        proof[name][kind+'_aag_sha256']=sha(q)
P('results/input-receipt.json').write_text(json.dumps(proof,indent=2)+'\n')
