"""Post-freeze exploration and receipt checks. Deliberately excludes final holdout data."""
from itertools import product
from pathlib import Path
import json
import numpy as np
from train import (HERE,SEEDS,WIDTHS,POWERS,split,sha,wiring,initial,put)

def main():
    x,y,u,v,ids=split()
    results=json.loads((HERE/'results.json').read_text())
    finalists=json.loads((HERE/'finalists.json').read_text())
    bit_rows=np.array(list(range(16)))[:,None]//POWERS%2
    threshold_templates=np.unique(np.stack(
        [(bit_rows@np.array(w)>=t) for w in product((-1,1),repeat=4) for t in range(-4,6)]),axis=0)
    out={'note':'post-freeze audit; these statistics did not influence finalist choice',
         'split_protocol_reproduced':ids==json.loads((HERE/'split-receipt.json').read_text()),
         'n_signed_unit_weight_threshold_templates':len(threshold_templates),
         'final_test_evaluated':False,'lut_rows':[]}
    train,valid=np.packbits(x.astype(np.uint8),axis=1),np.packbits(u.astype(np.uint8),axis=1)
    lookup={}
    for p,l in zip(train,y,strict=True):
        lookup.setdefault(p.tobytes(),set()).add(int(l))
    overlap=conflict=0
    for p,l in zip(valid,v,strict=True):
        truths=lookup.get(p.tobytes(),set())
        overlap+=bool(truths)
        conflict+=bool(truths) and l not in truths
    out['validation_rows_whose_binary_inputs_duplicate_train']=int(overlap)
    out['cross_split_overlap_rows_without_matching_training_label']=int(conflict)
    for row in results['rows']:
        if row['family']=='control': continue
        model_path=HERE/row['checkpoint']
        assert sha(model_path.read_bytes())==row['checkpoint_sha256']
        assert row['validation_aag_disagreements']==0
        if row['family']!='lut': continue
        w,seed=row['width'],row['seed']
        model=json.loads(model_path.read_text())
        units=model['units']
        ix=wiring(x,w,seed)
        assert ix.tolist()==[u['inputs'] for u in units]
        before=initial('lut',x,w,seed,ix)[0]>=0
        after=np.array([u['table'] for u in units],dtype=bool)
        addresses=(x[:,ix]@POWERS).astype(int)
        non_thr_all=non_thr_observed=0
        for j in range(w):
            seen=np.unique(addresses[:,j])
            non_thr_all+=not (threshold_templates==after[j]).all(axis=1).any()
            non_thr_observed+=not (threshold_templates[:,seen]==after[j,seen]).all(axis=1).any()
        out['lut_rows'].append({'checkpoint':row['checkpoint'],'n_units':w,
             'learned_bits_that_changed_from_random_init':int((before!=after).sum()),
             'lut_units_not_representable_as_signed_unit_weight_threshold_full_domain':int(non_thr_all),
             'lut_units_not_representable_as_signed_unit_weight_threshold_even_on_seen_train_addresses':int(non_thr_observed)})
    for k,g in finalists['selected'].items():
        print(k,g['checkpoint'],g['validation_correct'],g['reachable_ands'],g['depth'])
    put(HERE/'post-freeze-audit.json',out)

if __name__=='__main__':
    main()
