"""Independent bit-parallel functional replay of the synthesis JSON."""
from pathlib import Path
import sys,json
from collections import Counter
p,vs=map(Path,sys.argv[1:3])
pairs=[tuple(int(x,16) for x in line.split()) for line in vs.read_text().splitlines()]
mask=(1<<len(pairs))-1
d=json.loads(p.read_bytes())['modules']['top']
ports={k:v['bits'] for k,v in d['ports'].items()}
v={'0':0,'1':mask}
for i,b in enumerate(ports['xin']):
    v[b]=sum(1<<j for j,(x,_) in enumerate(pairs) if (x>>i)&1)
pending=[]
out={}
types=Counter()
for c in d['cells'].values():
    t=c['type'];types[t]+=1
    if t=='$scopeinfo': continue
    n={k:b[0] for k,b in c['connections'].items()}
    p=c['parameters']
    assert all(len(b)==1 for b in c['connections'].values()),c
    if t=='TRELLIS_FF':
        assert n['CLK']==ports['clk'][0] and p['CEMUX'].strip()=='1',c
        assert p['CLKMUX']=='CLK' and p['LSRMUX']=='LSR',c
        if n['Q'] in ports['y']:
            assert p.get('SRMODE','LSR_OVER_CE')=='LSR_OVER_CE',c
            out[n['Q']]=(n['DI'],n['LSR'],p['REGSET'])
        else:
            assert n['DI'] in ports['xin'] and n['LSR']=='0',c
            v[n['Q']]=v[n['DI']]
    else:
        pending.append((t,n,p,[n[k] for k,x in c['port_directions'].items() if x=='input']))
assert len(out)==4
# Ports must only enter logic via the explicit input registers.
for b in ports['xin']: del v[b]
def mux(s,hi,lo):
    return (s&hi)|((mask^s)&lo)
def lut(a,init):
    t=[mask if (init>>i)&1 else 0 for i in range(1<<len(a))]
    for b in a:
        t=[mux(b,t[i+1],t[i]) for i in range(0,len(t),2)]
    return t[0]
while pending:
    nxt=[]
    for kind,n,p,ins in pending:
        if any(k not in v for k in ins): nxt.append((kind,n,p,ins));continue
        def get(k):return v[n[k]]
        if kind=='LUT4':
            v[n['Z']]=lut([get(k) for k in 'ABCD'],int(p['INIT'],2))
        elif kind=='PFUMX':
            v[n['Z']]=mux(get('C0'),get('ALUT'),get('BLUT'))
        elif kind=='L6MUX21':
            v[n['Z']]=mux(get('SD'),get('D1'),get('D0'))
        elif kind=='CCU2C':
            cin=get('CIN')
            for half in '01':
                inp=[get(k+half) for k in 'ABCD']
                init=int(p['INIT'+half],2)
                leaf=lut(inp,init)
                inject=p['INJECT1_'+half].strip()=='YES'
                v[n['S'+half]]=leaf^(0 if inject else cin)
                cin=((mask^leaf)&(0 if inject else lut(inp[:2],init)))|(leaf&cin)
            v[n['COUT']]=cin
        else:raise AssertionError(kind)
    assert len(nxt)<len(pending),nxt[:5]
    pending=nxt
wrong=0
for i,k in enumerate(ports['y']):
    expected=sum(1<<j for j,(_,y) in enumerate(pairs) if (y>>i)&1)
    di,lsr,rs=out[k]
    assert rs in ('SET','RESET')
    wrong|=expected^mux(v[lsr],mask if rs=='SET' else 0,v[di])
assert not wrong, f"{wrong.bit_count()} outputs differ"
print(f'PASS {len(pairs)} vectors; {dict(types)}')
