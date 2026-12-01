"""R07: exact algebraic folding of opposite ReLU pairs and supervised pilot."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits, threadpool_info

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"protocol.json").read_text())

def ref_module(requested):
    dirs=(Path(requested),) if requested else (HERE.parent, HERE.parent/"December-Lorenzo")
    for path in dirs:
        fn=path/"protocol.json"
        if fn.is_file() and hashlib.sha256(fn.read_bytes()).hexdigest()==P["reference_protocol_sha256"]:
            spec=importlib.util.spec_from_file_location("reference_r04",path/"run.py")
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise SystemExit("Pinned R04 reference not found; use --reference")

def folded_score(x, params):
    w,b,v,a=params
    return np.abs(x@w+b)@v+a

def expand(params):
    w,b,v,a=params
    return [np.concatenate((w,-w),axis=1),np.concatenate((b,-b)),
            np.concatenate((v,v),axis=0),a]

def grad_abs(x,y,p,ce_grad):
    w,b,v,a=p
    z=x@w+b
    h=np.abs(z)
    g=ce_grad(h@v+a,y)
    dz=(g@v.T)*np.sign(z)
    return [x.T@dz,dz.sum(axis=0),h.T@g,g.sum(axis=0)]

def fit_abs(r,x,y,c,seed,epochs,width):
    rng=np.random.default_rng(seed)
    w=r.initialize(rng,x.shape[1],width,c)
    m=[np.zeros_like(a) for a in w]
    v=[np.zeros_like(a) for a in w]
    step=0
    for _ in range(epochs):
        order=rng.permutation(len(y))
        for rows in np.array_split(order,int(np.ceil(len(y)/r.P["training_batch"]))):
            step+=1
            for a,mm,vv,g in zip(w,m,v,grad_abs(x[rows],y[rows],w,r.ce_grad),strict=True):
                mm*=.9; mm+=.1*g
                vv*=.999; vv+=.001*g*g
                a-=(r.P["lr"]/(1-.9**step))*mm/(np.sqrt(vv/(1-.999**step))+1e-8)
    return w

def pairs(reference,candidate,labels):
    a=reference==labels
    b=candidate==labels
    return {"both_right":int((a&b).sum()),"fixed_only_right":int((a&~b).sum()),
            "candidate_only_right":int((~a&b).sum()),"both_wrong":int((~a&~b).sum()),
            "different_predictions":int((reference!=candidate).sum())}

def bootstrap(correct_delta):
    rng=np.random.default_rng(7107)
    n=len(correct_delta)
    blocks=[correct_delta[rng.integers(0,n,size=(250,n))].mean(axis=1) for _ in range(40)]
    return (100*np.quantile(np.concatenate(blocks),[.025,.975])).tolist()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference")
    parser.add_argument("--output",type=Path,default=HERE/"results.json")
    args=parser.parse_args()
    r=ref_module(args.reference)
    core=None
    if hasattr(os,"sched_getaffinity"):
        core=min(os.sched_getaffinity(0))
        os.sched_setaffinity(0,{core})
    digest=lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    result={"protocol_sha256":digest(HERE/"protocol.json"),"script_sha256":digest(__file__),
            "reference_source_sha256":digest(r.__file__),"python":platform.python_version(),
            "numpy":np.__version__,"sklearn":sklearn.__version__,"machine":platform.machine(),
            "core":core,"datasets":{}}
    for name,load in r.DATASETS.items():
        with threadpool_limits(limits=1):
            result["threadpools"]=[{k:p[k] for k in ("internal_api","version","num_threads")} for p in threadpool_info()]
            raw=load()
            train,test,mean,std=r.parts(raw)
            x=(raw.data[train]-mean)/std
            xt=(raw.data[test]-mean)/std
            yt=raw.target[test]
            ys=raw.target[train]
            classes=len(raw.target_names)
            epochs=r.P["epochs"][name]
            d={"examples":len(test),"test_ids":test.tolist(),"labels":yt.tolist(),"seed_runs":[]}
            result["datasets"][name]=d
            changes=[]
            for seed in P["seed_list"]:
                print(name,seed,flush=True)
                w64=r.training(x,ys,classes,seed,epochs,64)
                w48=r.training(x,ys,classes,seed,epochs,48)
                wa=fit_abs(r,x,ys,classes,seed,epochs,48)
                we=expand(wa)
                methods={"relu64":lambda a:r.predict_fixed(a,w64),"relu48":lambda a:r.predict_fixed(a,w48),
                         "fold48":lambda a:folded_score(a,wa).argmax(axis=1),"expanded96":lambda a:r.predict_fixed(a,we)}
                predictions={k:m(xt) for k,m in methods.items()}
                eq=float(np.max(np.abs(folded_score(xt,wa)-r.score(xt,we)[0])))
                z={"seed":seed,"expanded_minus_folded_max_abs":eq,"correct":{k:int((p==yt).sum()) for k,p in predictions.items()},
                   "paired_vs64":{k:pairs(predictions["relu64"],predictions[k],yt) for k in ("relu48","fold48")},
                   "predictions":{k:p.tolist() for k,p in predictions.items()},
                   "expanded_disagreements":int((predictions["fold48"]!=predictions["expanded96"]).sum()),"timing":{}}
                d["seed_runs"].append(z)
                changes.append((predictions["fold48"]==yt).astype(float)-(predictions["relu64"]==yt).astype(float))
                rng=np.random.default_rng(8071+seed)
                for b in P["batches"]:
                    batches=r.get_batches(xt,b,rng)
                    z["timing"][b]=r.bench(methods,batches,rng)
            d["paired_bootstrap_ci_pp"]=bootstrap(np.mean(changes,axis=0))
            d["paired_accuracy_delta_by_seed_pp"]=(100*np.mean(changes,axis=1)).tolist()
            d["paired_accuracy_delta_mean_pp"]=float(100*np.mean(changes))
            d["by_batch_median_us"]={b:{k:{metric:float(np.median([s["timing"][b][k][metric] for s in d["seed_runs"]]))
                     for metric in ("p50_us","p95_us")} for k in methods} for b in P["batches"]}
            ok=d["paired_bootstrap_ci_pp"][0]>=-.5 and min(d["paired_accuracy_delta_by_seed_pp"])>=-.5 and not any(z["expanded_disagreements"] for z in d["seed_runs"])
            d["passes_quality_gate"]=bool(ok)
            d["passing_batches"]=[b for b,tm in d["by_batch_median_us"].items() if ok and all(tm["fold48"][m]<tm["relu64"][m] for m in ("p50_us","p95_us"))]
            args.output.write_text(json.dumps(result,separators=(",",":"))+"\n")

if __name__=="__main__":
    main()
