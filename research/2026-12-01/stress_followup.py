"""Post-initial-readout R05 diagnostic: rare pixels, clipping, and certified errors.

These sensitivity checks are not a second holdout nor a tuned production remedy.
"""
import hashlib, json
from pathlib import Path
import numpy as np
from run import P, load_digits, parts, corruption, training, predict_fixed, predict_opt, predict_fullopt

HERE = Path(__file__).resolve().parent
ADDENDUM = {
    'scope': 'Exploratory R05 follow-up, defined after observing original shift accuracy',
    'intervention_1': 'Same noise and clean-trained models, but apply noise only to raw pixels with training SD >=0.5 on scale 0..16',
    'intervention_2': 'Full-frame noisy standardized features clipped to [-5,5]; compare clip effect on clean heldout as well',
    'no_retraining_under_shift': True,
}

def main():
    d = load_digits()
    tr, te, m, s = parts(d)
    X, y = (d.data[tr]-m)/s,d.target[tr]
    raw, yt = d.data[te],d.target[te]
    clean = (raw-m)/s
    full_noise = corruption('sklearn_digits',raw,m,s)
    rare = d.data[tr].std(0)<.5
    methods = {'clean':clean,'clean_clip':np.clip(clean,-5,5)}
    for i, noisy in enumerate(full_noise):
        methods |= {f'full_noise_{i}':noisy,
                    f'variable_pixel_noise_{i}':np.where(rare,clean,noisy),
                    f'full_noise_clip_{i}':np.clip(noisy,-5,5)}
    prior=json.loads((HERE/'results.json').read_text())
    outputs={'addendum':ADDENDUM,
             'prior_sha256':hashlib.sha256((HERE/'results.json').read_bytes()).hexdigest(),
             'rare_pixel_indices':np.flatnonzero(rare).tolist(),'seeds':[]}
    for i, seed in enumerate(P['seeds']):
        opt=training(X,y,10,seed,P['epochs']['sklearn_digits'])
        fixed=training(X,y,10,seed,P['epochs']['sklearn_digits'],32)
        item={'seed':seed,'conditions':{}}
        for key, v in methods.items():
            pred, done=predict_opt(v,opt,return_certificate=True)
            full=predict_fullopt(v,opt)
            baseline=predict_fixed(v,fixed)
            assert np.array_equal(pred,full)
            item['conditions'][key]={'n':len(yt),'certified':int(done.sum()),
                'errors_on_certified':int(((pred!=yt)&done).sum()),
                'errors_on_fallback':int(((pred!=yt)&~done).sum()),
                'correct_total':int((pred==yt).sum()),'correct_total_fixed32':int((baseline==yt).sum())}
        ck=item['conditions']['clean']
        org=prior['datasets']['sklearn_digits']['R04'][i]
        assert ck['certified']==org['certified'] and ck['correct_total']/ck['n']==org['accuracy']['full_optional']
        outputs['seeds'].append(item)
    (HERE/'stress-followup.json').write_text(json.dumps(outputs,indent=2)+'\n')

if __name__=='__main__':
    main()
