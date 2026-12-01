"""R06 frozen-weight gate benchmarking and agreement replay."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'

import numpy as np
from threadpoolctl import threadpool_limits
from fused import FusedGate, full, selective, run_scores, HERE

P = json.loads((HERE/'protocol.json').read_text())


def locate_reference(requested=None):
    dirs = (Path(requested),) if requested else (HERE.parent,HERE.parent/'December-Lorenzo')
    for path in dirs:
        p=path/'protocol.json'
        if p.is_file() and (path/'run.py').is_file():
            if hashlib.sha256(p.read_bytes()).hexdigest() == P['reference_protocol_sha256']:
                spec=importlib.util.spec_from_file_location('lorenzo_reference_r04',path/'run.py')
                r=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(r)
                return r
    raise SystemExit('Exact R04 reference protocol not found (use --reference path/to/R03-R05)')


def artifact(r, gate, x, y, optional, fixed64):
    f = full(x, optional)
    native,dn = selective(x,optional,gate,return_gate=True)
    npred,dnp = r.predict_opt(x,optional,return_certificate=True)
    pred64 = r.predict_fixed(x,fixed64)
    return {'n':len(y), 'native_correct':int((native==y).sum()), 'fixed64_correct':int((pred64==y).sum()),
            'native_certified':int(dn.sum()), 'numpy_certified':int(dnp.sum()),
            'different_native_numpy_cert_flag':int((dn!=dnp).sum()),
            'different_native_full':int((native!=f).sum()),
            'different_numpy_full':int((npred!=f).sum()),
            'different_native_numpy_prediction':int((native!=npred).sum())}


def time_modes(r, gate, x, opt, fixed64, rng):
    modes={
        'fixed64':lambda a:r.predict_fixed(a,fixed64),
        'numpy_selective':lambda a:r.predict_opt(a,opt),
        'native_selective':lambda a:selective(a,opt,gate),
        'same_model_full':lambda a:full(a,opt),
    }
    answer={}
    for b in P['batches']:
        samples = r.get_batches(x,b,rng)
        scores = [(run_scores(a,opt[:4]),) for (a,) in samples]
        agreement=np.zeros(3,np.int64)
        for (a,) in samples:
            a_full = modes['same_model_full'](a)
            an = modes['native_selective'](a); ap=modes['numpy_selective'](a)
            agreement += [(an!=a_full).sum(),(ap!=a_full).sum(),len(a)]
        answer[b]={'end_to_end':r.bench(modes,samples,rng),
                   'isolated':r.bench({'numpy_gate':r.certificate,'native_gate':gate},scores,rng),
                   'timing_native_mismatches':int(agreement[0]),
                   'timing_numpy_mismatches':int(agreement[1]),
                   'timing_decisions_per_mode':int(agreement[2])}
    return answer


def build():
    subprocess.run([str(HERE/'build.sh')],check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference')
    p.add_argument('--output', default=str(HERE/'results.json'))
    args=p.parse_args()
    r=locate_reference(args.reference)
    build()
    gate=FusedGate()
    core=None
    if hasattr(os,'sched_getaffinity'):
        core=min(os.sched_getaffinity(0))
        os.sched_setaffinity(0,{core})
    compiler=subprocess.check_output([os.environ.get('CC','cc'),'--version'],text=True).splitlines()[0]
    out={'protocol_sha256':hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest(),
         'reference_source_sha256':hashlib.sha256(Path(r.__file__).read_bytes()).hexdigest(),
         'source_sha256':{f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                          for f in ('fused_top2.c','fused.py','build.sh','run_r06.py')},
         'compile':compiler,'cpu_affinity':core,'numpy':np.__version__,'python':platform.python_version(),
         'machine':platform.machine(),'results':{}}
    with threadpool_limits(limits=1):
        for dataset,loader in r.DATASETS.items():
            d=loader()
            tr,te,m,s=r.parts(d)
            x,y=(d.data[tr]-m)/s,d.target[tr]
            clean,yy=(d.data[te]-m)/s,d.target[te]
            shift=r.corruption(dataset,d.data[te],m,s)[r.P['shift_timing_level_index']]
            nclasses=len(np.unique(y))
            out['results'][dataset]={'test_n':len(te),'rows':[]}
            for seed in P['reference_seeds']:
                print(dataset,seed,flush=True)
                f64=r.training(x,y,nclasses,seed,r.P['epochs'][dataset],64)
                opt=r.training(x,y,nclasses,seed,r.P['epochs'][dataset])
                for dtype in (np.float64,np.float32):
                    W=[q.astype(dtype) for q in opt]
                    fixed=[q.astype(dtype) for q in f64]
                    a,b=clean.astype(dtype),shift.astype(dtype)
                    item={
                        'seed':seed,'dtype':np.dtype(dtype).name,
                        'clean':artifact(r,gate,a,yy,W,fixed),
                        'shift':artifact(r,gate,b,yy,W,fixed),
                        'batch':time_modes(r,gate,a,W,fixed,np.random.default_rng(20261201+seed))}
                    out['results'][dataset]['rows'].append(item)
                    Path(args.output).write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()
