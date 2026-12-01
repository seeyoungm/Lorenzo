"""Lorenzo R03-R05 reproducible CPU experiments (scientific, no external I/O)."""
import argparse, hashlib, json, os, platform
from pathlib import Path
import time

for _n in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_n] = "1"

import numpy as np
import sklearn
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / 'protocol.json').read_text())
DATASETS = {'sklearn_digits': load_digits, 'sklearn_breast_cancer': load_breast_cancer}


def initialize(rng, d, width, c):
    return [rng.standard_normal((d, width)) * np.sqrt(2/d),
            np.zeros(width), rng.standard_normal((width, c)) / np.sqrt(width), np.zeros(c)]


def score(x, p):
    w, b, v, a = p
    hidden = np.maximum(x @ w + b, 0)
    return hidden @ v + a, hidden


def ce_grad(s, y):
    p = np.exp(s - np.max(s, axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    p[np.arange(len(y)), y] -= 1
    return p / len(y)


def params_grad(x, p, h, g):
    gb = (g @ p[2].T) * (h > 0)
    return [x.T @ gb, gb.sum(axis=0), h.T @ g, g.sum(axis=0)]


def optional_grad(x, y, weights):
    pre, hp = score(x, weights[:4])
    raw, ht = score(x, weights[4:])
    tanh_raw = np.tanh(raw)
    g = ce_grad(pre + P['radius']*tanh_raw, y)
    gpre = g + 0.25*ce_grad(pre, y)
    ii = np.arange(len(y))
    rivals = pre.copy()
    rivals[ii, y] = -np.inf
    rival = np.argmax(rivals, axis=1)
    violating = pre[ii, y] - pre[ii, rival] < 2*P['radius']+.25
    rows = ii[violating]
    gpre[rows, y[rows]] -= 0.15/len(y)
    gpre[rows, rival[rows]] += 0.15/len(y)
    return (params_grad(x, weights[:4], hp, gpre)
            + params_grad(x, weights[4:], ht, g*P['radius']*(1-tanh_raw**2)))


def training(x, y, c, seed, epochs, width=None):
    rng = np.random.default_rng(seed)
    w = initialize(rng, x.shape[1], width or P['prefix_width'], c)
    if width is None:
        w += initialize(rng, x.shape[1], P['full_width']-P['prefix_width'], c)
    moments = [np.zeros_like(a) for a in w]
    squares = [np.zeros_like(a) for a in w]
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for indices in np.array_split(order, int(np.ceil(len(y)/P['training_batch']))):
            step += 1
            xx, yy = x[indices], y[indices]
            if width is None:
                grads = optional_grad(xx, yy, w)
            else:
                s, h = score(xx, w)
                grads = params_grad(xx, w, h, ce_grad(s, yy))
            for a, m, v, grad in zip(w, moments, squares, grads, strict=True):
                m *= .9
                m += .1*grad
                v *= .999
                v += .001*grad**2
                a -= (P['lr']/(1-.9**step))*m / (np.sqrt(v/(1-.999**step))+1e-8)
    return w


def predict_fixed(x, model):
    return score(x, model)[0].argmax(axis=1)


def certificate(pre):
    # Sorted top-2 is sufficient under a uniform independent per-class residual box.
    winner = np.argmax(pre, axis=1)
    pair = np.partition(pre, pre.shape[1]-2, axis=1)[:, -2:]
    margin = np.max(pair, axis=1)-np.min(pair, axis=1)
    guard = P['safety_epsilon_factor']*np.finfo(pre.dtype).eps * (np.abs(pair).sum(axis=1)+2*P['radius']+1)
    return winner, np.isfinite(margin) & (margin > 2*P['radius'] + guard)


def predict_fullopt(x, opt):
    pre, _ = score(x, opt[:4])
    tail, _ = score(x, opt[4:])
    return (pre + P['radius']*np.tanh(tail)).argmax(axis=1)


def predict_opt(x, opt, strategy='compact', return_certificate=False):
    pre, _ = score(x, opt[:4])
    winner, done = certificate(pre)
    if not done.all():
        if strategy == 'batch' or (not done.any()):
            tails, _ = score(x, opt[4:])
            winner = (pre + P['radius']*np.tanh(tails)).argmax(axis=1)
        else:
            ix = np.flatnonzero(~done)
            tails, _ = score(x[ix], opt[4:])
            winner[ix] = (pre[ix]+P['radius']*np.tanh(tails)).argmax(axis=1)
    return (winner, done) if return_certificate else winner


def parts(data, split_seed=P['split_seed']):
    ids = np.arange(len(data.target))
    train, test = train_test_split(ids, test_size=P['test_fraction'], random_state=split_seed,
                                  stratify=data.target)
    mean, std = data.data[train].mean(axis=0), data.data[train].std(axis=0)
    std[std < 1e-12] = 1
    return train, test, mean, std


def bench(methods, batches, rng, count=P['timing_blocks']):
    """Each block uses identical workload for every mode; order randomized each block."""
    measures = {k: [] for k in methods}
    for arg in batches[:12]:
        for f in methods.values():
            f(*arg)
    for arg in batches[:count]:
        for key in rng.permutation(list(methods)):
            start = time.perf_counter_ns()
            for _ in range(P['timing_repetitions_each']):
                methods[key](*arg)
            mid = time.perf_counter_ns()
            measures[key].append((mid-start)/(1000*P['timing_repetitions_each']))
    return {k: {"p50_us": float(np.median(v)), "p95_us": float(np.quantile(v,.95)),
                "n_block_means": len(v)} for k,v in measures.items()}


def get_batches(x, size, rng):
    # Sample independent batches without replacement within each; a given point may
    # appear across batches, which are timing workloads, not IID statistics.
    return [(x[rng.choice(len(x), size, replace=False)],) for _ in range(P['timing_blocks'])]


def cost_floor(d, c):
    rng = np.random.default_rng(100*d+c)
    pre, tail = initialize(rng,d,P['prefix_width'],c), initialize(rng,d,P['full_width']-P['prefix_width'],c)
    large = initialize(rng,d,P['full_width'],c)
    def check_floor(x, mask):
        # Unrealistically optimistic: includes the certificate but no residual execution.
        return certificate(score(x,pre)[0])[0]
    def oracle_compact(x, mask):
        p, _ = score(x,pre)
        z, _ = certificate(p)
        ids = np.flatnonzero(mask)
        if len(ids):
            if len(ids) == len(x):
                return (p+P['radius']*np.tanh(score(x,tail)[0])).argmax(1)
            z[ids] = (p[ids]+P['radius']*np.tanh(score(x[ids],tail)[0])).argmax(1)
        return z
    def oracle_batch(x, mask):
        p, _ = score(x,pre)
        z, _ = certificate(p)
        return (p+P['radius']*np.tanh(score(x,tail)[0])).argmax(1) if mask.any() else z
    out = {}
    for size in P['timing_batch']:
        source = [rng.standard_normal((size,d)) for _ in range(P['timing_blocks'])]
        for rate in [0., .0625, .25, 1.]:
            # Binomial masks keep batch 1 meaningful and let count vary at fixed p.
            xs = [(x,rng.random(size)<rate) for x in source]
            if rate == 0:
                assert all(np.array_equal(check_floor(x,m), predict_fixed(x,pre)) for x,m in xs)
            stats = bench({'fixed32': lambda x,m: predict_fixed(x,pre),
                           'dense128': lambda x,m: predict_fixed(x,large),
                           'check_never_tail': check_floor,
                           'forced_mask_compact': oracle_compact,
                           'forced_mask_whole_batch': oracle_batch}, xs, rng)
            actual = np.stack([m for _,m in xs])
            out[f'{size}/{rate}'] = {'timing':stats,'realized_rate':float(actual.mean()),
                                   'fraction_batches_any_tail':float(actual.any(1).mean())}
    return out


def results(x, y, models, opt):
    full = predict_fullopt(x,opt)
    comp, cert = predict_opt(x,opt,return_certificate=True)
    whole = predict_opt(x,opt,'batch')
    fixed = {str(w): predict_fixed(x,model) for w,model in models.items()}
    return {'n':len(y),
            'accuracy': {'full_optional':float(np.mean(full == y)),
                         **{f'fixed{w}':float(np.mean(f==y)) for w,f in fixed.items()}},
            'certified':int(cert.sum()),
            'different_compact':int(np.count_nonzero(comp!=full)),
            'different_batch':int(np.count_nonzero(whole!=full)),
            'optional_head_plus_hidden_MAC_saved':float(cert.mean()*(1-P['prefix_width']/P['full_width'])),
            'fallback_count':int((~cert).sum()),
            'fallback_correct_vs_fixed32':{
               'optional':int(np.sum((full==y)&~cert)), 'fixed32':int(np.sum((fixed['32']==y)&~cert)),
               'fixed64':int(np.sum((fixed['64']==y)&~cert)),
            }}


def timing(x, models, opt, rng):
    def coeffs(batch):
        pred, done = predict_opt(batch,opt,return_certificate=True)
        assert np.array_equal(pred, predict_fullopt(batch,opt))
        assert np.array_equal(pred, predict_opt(batch,opt,'batch'))
        return int((~done).sum())
    output = {}
    methods = {f'fixed{w}':(lambda x,m=m: predict_fixed(x,m)) for w,m in models.items()}
    methods |= {'full_optional':lambda x: predict_fullopt(x,opt),
                'optional_compact':lambda x: predict_opt(x,opt),
                'optional_whole_batch':lambda x: predict_opt(x,opt,'batch')}
    for size in P['timing_batch']:
        batches = get_batches(x,size,rng)
        counts = np.array([coeffs(a) for (a,) in batches])
        output[size] = {'timing':bench(methods,batches,rng),'batch_fraction_any_tail':float((counts>0).mean()),
                        'tail_count_median':float(np.median(counts)),
                        'tail_count_p95':float(np.quantile(counts,.95))}
    return output


def corruption(dataset, x_raw, mean, std):
    rng = np.random.default_rng(85713 if dataset=='sklearn_digits' else 85717)
    if dataset == 'sklearn_digits':
        noise = rng.standard_normal(x_raw.shape)
        return [(np.clip(x_raw+16*s*noise,0,16)-mean)/std for s in P['shift_image_normal_sd']]
    draw = rng.random(x_raw.shape)
    scaled = (x_raw-mean)/std
    return [np.where(draw<s,0.,scaled) for s in P['shift_tabular_missing_probability']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results.json')
    args = parser.parse_args()
    out = {
        'protocol_sha256': hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest(),
        'environment': {'python':platform.python_version(),'architecture':platform.machine(),
                        'numpy':np.__version__,'sklearn':sklearn.__version__,
                        'threadpools':[{k:v for k,v in p.items() if k!='filepath'} for p in threadpool_info()]},
        'datasets':{}}
    with threadpool_limits(limits=1):
        for key, loader in DATASETS.items():
            data = loader()
            tr, te, mean, std = parts(data)
            x, y = (data.data[tr]-mean)/std, data.target[tr]
            x_te,y_te = (data.data[te]-mean)/std, data.target[te]
            c = len(np.unique(y))
            shifted = corruption(key,data.data[te],mean,std)
            o = out['datasets'][key] = {'train_n':len(tr),'test_n':len(te),
                                       'test_ids':te.tolist(),
                                       'R03':cost_floor(x.shape[1],c), 'R04':[], 'R05':[]}
            for seed in P['seeds']:
                print(key, seed, 'training', flush=True)
                rng = np.random.default_rng(213+seed)
                fixed = {w: training(x,y,c,seed,P['epochs'][key],w) for w in P['fixed_widths']}
                opt = training(x,y,c,seed,P['epochs'][key])
                o['R04'].append({'seed':seed, **results(x_te,y_te,fixed,opt),
                                 'batch':timing(x_te,fixed,opt,rng)})
                o['R05'].append({'seed':seed,'levels':[results(a,y_te,fixed,opt) for a in shifted],
                                 'batch_middle_level':timing(shifted[P['shift_timing_level_index']],fixed,opt,rng)})
                Path(args.output).write_text(json.dumps(out,indent=2)+'\n')

if __name__ == '__main__':
    main()
