"""PROP-127 段 1 (g) / B5: β′ (PROP-125 の bp_allow) と β″_abs + 守り θ = 1 の最終の 25 本の重なり (記述)。
入力 = PROP-125 の smoke の 7 lane の C の表 (data/processed/p125/smoke/<lane>/kroot/kaggle/working/p125/: ctab・lists・capped・submission_alpha_d・mk_nb)。
β′ の list = p125 の NB の lists.json['bp_allow'] そのもの、β″_abs + 守り = 同じ C の表に casmi26-p127-c の 8 本と c127 (p127 の NB の C127 のセルと同じ式) を掛けた list。
key は NB の key (mk_nb.json = cell 32 の canonicalize_smiles_to_ik14 = casmi.metric の key)。
出力 experiments/evidence/p127-smoke/overlap_bp.json (集計だけ)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p127_overlap.py
"""
import json, os, sys
from pathlib import Path
import lightgbm as lgb, pandas as pd

WT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(WT / 'scripts'), str(WT / 'src')]
from c125 import feat as CF  # noqa: E402
import c127  # noqa: E402

MAIN = (WT / 'data').resolve() / 'processed'
LANES = ['visible', 'e180_400', 'mb32', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']
TREE = MAIN / 'kaggle_assets/casmi26-p127-c/casmi26-p127-c'


def lists_p127(F, B, alp, fb, mk, theta):
    X = F[CF.F_ALLOW]
    import numpy as np
    pr = np.array([b.predict(X) for b in B]); rw = np.array([b.predict(X, raw_score=True) for b in B])
    D = pd.DataFrame(dict(m=F.molecule_id.values, s=pr.mean(0), r=rw.mean(0), a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key.astype(str)).values,
                          e1top=(F.e1_rank == 1).values, smiles=F.smiles.values))
    G, info = c127.guard(c127.ranked_table(D), theta)
    G = c127.cut(G)
    L = {m: list(g.smiles.values) for m, g in G.groupby('m', sort=False)}
    out = {}
    for m in alp:
        out[m] = list(alp[m]) if (m in fb or not L.get(m)) else CF.fill_short(L[m], alp[m], mk)[0]
    return out


def main():
    B = [lgb.Booster(model_file=str(TREE / f'models/b2_abs_s{s}.txt')) for s in CF.SEEDS]
    res = {}
    for ln in LANES:
        wk = MAIN / f'p125/smoke/{ln}/kroot/kaggle/working/p125'
        F = pd.read_parquet(wk / 'ctab.parquet')
        mkd = json.load(open(wk / 'mk_nb.json'))
        mk = lambda s: mkd.get(s)
        fsa = pd.read_csv(wk / 'submission_alpha_d.csv')
        alp = {str(m): [x for x in str(s).split(';') if x] for m, s in zip(fsa.molecule_id, fsa.smiles.fillna(''))}
        cap = json.load(open(wk / 'capped.json')); fb = set(cap['gl']) | set(cap['ice']) | set(cap['frag'])
        bp = json.load(open(wk / 'lists.json'))['bp_allow']
        used = sorted({str(m) for m in F.molecule_id.unique()} & set(alp) - fb)
        r = {}
        for nm, th in (('guard', 1.0), ('noguard', 0.0)):
            L = lists_p127(F, B, alp, fb, mk, th)
            kb = {m: [mk(s) or '#' + s for s in bp[m]] for m in used}
            kp = {m: [mk(s) or '#' + s for s in L[m]] for m in used}
            r[nm] = dict(list_diff=sum(kb[m] != kp[m] for m in used) / max(len(used), 1), set_diff=sum(set(kb[m]) != set(kp[m]) for m in used) / max(len(used), 1),
                         top1_diff=sum(kb[m][:1] != kp[m][:1] for m in used) / max(len(used), 1),
                         top5_jacc=sum(len(set(kb[m][:5]) & set(kp[m][:5])) / max(len(set(kb[m][:5]) | set(kp[m][:5])), 1) for m in used) / max(len(used), 1))
        res[ln] = dict(n_used=len(used), **r)
        print(ln, json.dumps(res[ln]), flush=True)
    keys = ['list_diff', 'set_diff', 'top1_diff', 'top5_jacc']
    lanes6 = [ln for ln in LANES if ln != 'visible']
    n = sum(res[ln]['n_used'] for ln in lanes6)
    res['pooled_6lane'] = {nm: {k: sum(res[ln][nm][k] * res[ln]['n_used'] for ln in lanes6) / n for k in keys} for nm in ('guard', 'noguard')} | dict(n_used=n)
    ev = WT / 'experiments/evidence/p127-smoke'; ev.mkdir(parents=True, exist_ok=True)
    json.dump(dict(what='β′ (p125 smoke の NB の bp_allow の list) vs β″_abs + 守り θ=1 (guard) / 守りなし (noguard)、C を使う分子の割合 (key の列で比べる)',
                   lanes=res), open(ev / 'overlap_bp.json', 'w'), indent=1, ensure_ascii=False)
    print('pooled', json.dumps(res['pooled_6lane']))


if __name__ == '__main__':
    main()
