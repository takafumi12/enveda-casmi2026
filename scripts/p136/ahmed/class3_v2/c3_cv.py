"""Pooled structure-level 5-fold CV (np + nplib) of the conditional-logit prior combination on generated sets
(complements c3_eval.py's nplib->np transfer, which has only 17-44 training groups)."""
import os, sys
R = 'C:/Users/omen/Desktop/envedaCasmi'; os.chdir(R); sys.path.insert(0, f'{R}/work/analysis/class3_v2')
import numpy as np, pandas as pd
import c3_eval as ev

SUFFIX = os.environ.get('C3_SUFFIX', '')
ev.SUFFIX = SUFFIX
D = ev.load()
rng = np.random.default_rng(0)
out = []
for p in ('moderate', 'heavy'):
    gs = []
    for d in D:
        G = ev.prep_gen(d[p]['gen'])
        if len(G) > 1 and G.is_truth.any():
            gs.append((d['fold'], d['sid'], G))
    fold_id = {s: i % 5 for i, s in enumerate(rng.permutation([s for _, s, _ in gs]))}
    for name, feats in (('fz+priors', ev.FEATS), ('fz+site', ['fz100', 'gen_site_logfr', 'prior_missing']),
                        ('fz+site+sib', ['fz100', 'gen_site_logfr', 'log_sib', 'prior_missing'])):
        for f, s, G in gs:
            pass
        rr = {}
        for k in range(5):
            tr = [G for f, s, G in gs if fold_id[s] != k]
            w = ev.fit_clogit(tr, feats)
            for f, s, G in gs:
                if fold_id[s] == k:
                    ti = int(np.where(G.is_truth.values)[0][0])
                    rr[s] = (f, ev.rr_at(G[feats].values @ w, ti), ev.rr_at(G.fz100.values, ti))
        R_ = pd.DataFrame([(s,) + v for s, v in rr.items()], columns=['sid', 'fold', 'rr_cl', 'rr_fz'])
        for f in ('np', 'nplib', 'all'):
            x = R_ if f == 'all' else R_[R_.fold == f]
            dlt = (x.rr_cl - x.rr_fz).values
            bs = dlt[rng.integers(0, len(dlt), (2000, len(dlt)))].mean(1)
            out.append(dict(preset=p, model=name, fold=f, n=len(x), cMRR_fz=x.rr_fz.mean(), cMRR_cl=x.rr_cl.mean(),
                            d=dlt.mean(), lo90=np.percentile(bs, 5), hi90=np.percentile(bs, 95)))
O = pd.DataFrame(out)
print(O.round(3).to_string(index=False))
O.to_csv(f'work/analysis/class3_v2/c3_cv{SUFFIX}.csv', index=False)
