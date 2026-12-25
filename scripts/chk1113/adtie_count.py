"""c1112-ADTIE の同点の数え (11-13 の安い検査 #5、ledger c1112-adtie-count)。読みの線は experiments/evidence/c1112-adtie-count/rule.json に値の前に固定。

engine 1 (R_m の V1FE) の model_logits は極性ごとに spectra[:16] の付加イオンの list から ad = max(set(adducts), key=adducts.count) を選ぶ。
数が同点だと set の順 (= PYTHONHASHSEED) で選びが替わる。ここでは
  --stage count : 問いの spectrum (data/processed/p136/hfeat_m/jobs/<set>.pkl) から極性の群ごとに同点を数え、PYTHONHASHSEED 0〜9 の子 process で
                  選びを数え、直し方 ADORDER ([M+H]+ → [M-H]- を先に、無ければ list の最初) の選びと比べる → evidence count.json
                  と data/processed/chk1113/adtie/groups.pkl (EV1 の同点の問いの一覧、fz の段が使う)
  --stage choose (子 process の中だけ): 標準入力の pickle の群の list に対して max(set(a), key=a.count) を返す
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/chk1113/adtie_count.py --stage count
"""
import argparse, importlib.util, json, os, pickle, subprocess, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
JOBS = os.path.join(PR, 'p136/hfeat_m/jobs')
CHEM = os.path.join(PR, 'p136/tab_m/work/analysis/v1fe/code/casmi/chem.py')
ENGINE = os.path.join(PR, 'p136/tab_m/work/analysis/v1fe/code/casmi/engine.py')
EV = os.path.join(ROOT, 'experiments/evidence/c1112-adtie-count')
OUTD = os.path.join(PR, 'chk1113/adtie')
PANELS = {'EV1': ['ev1'], 'MM2-A': ['mm2a_0', 'mm2a_1', 'mm2a_2'], 'E180': ['e180_400', 'e180_rest1172']}
HSEEDS = list(range(10))
MAXQ = 16
PRIO = ['[M+H]+', '[M-H]-']


def adorder(a):
    c = Counter(a); top = max(c.values())
    tied = [x for x in dict.fromkeys(a) if c[x] == top]     # list の最初に出た順
    for p in PRIO:
        if p in tied:
            return p
    return tied[0]


def stage_choose():
    groups = pickle.load(sys.stdin.buffer)
    out = [max(set(a), key=a.count) for a in groups]
    pickle.dump(out, sys.stdout.buffer)


def choose_with_seed(groups, seed):
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    r = subprocess.run([sys.executable, os.path.abspath(__file__), '--stage', 'choose'], input=pickle.dumps(groups),
                       capture_output=True, env=env, check=True)
    return pickle.loads(r.stdout)


def stage_count():
    import numpy as np, pandas as pd
    pj = os.path.join(EV, 'count.json')
    assert not os.path.exists(pj), f'{pj} は書き済み'
    # engine の行がまだ同じ式かを確かめる (コードを読んだ版と走る版の一致)
    src = open(ENGINE).read()
    assert src.count('ad = max(set(adducts), key=adducts.count)') == 1 and 'spectra = spectra[:cfg.max_query_spectra]' in src and 'max_query_spectra: int = 16' in src
    sp = importlib.util.spec_from_file_location('rm_chem', CHEM); CH = importlib.util.module_from_spec(sp); sp.loader.exec_module(CH)
    lay = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet'))
    lay = dict(zip(lay.molecule_id.astype(str), lay.layer)) if 'layer' in lay.columns else {}
    rows = []
    for pn, sets in PANELS.items():
        for s in sets:
            J = pickle.load(open(os.path.join(JOBS, f'{s}.pkl'), 'rb'))
            assert J['meta']['n'] == len(J['jobs']) > 0
            for jb in J['jobs']:
                g = jb['g'].reset_index(drop=True).iloc[:MAXQ]
                mode = np.where(g.ionization_mode.values == 'positive', 1, -1)
                for md in (1, -1):
                    a = [str(x) for x in g.adduct.values[mode == md]]
                    if not a:
                        continue
                    c = Counter(a); top = max(c.values()); tied = sorted(x for x in c if c[x] == top)
                    rows.append(dict(panel=pn, set=s, q=jb['q'], mode=md, n_spec=len(a), n_adducts=len(c), adducts=a, tied=tied,
                                     tie=len(tied) >= 2, tie_eff=len({CH.adduct_index(x) for x in tied}) >= 2, adorder=adorder(a)))
    D = pd.DataFrame(rows)
    assert len(D) and D.tie.any() is not None
    groups = list(D.adducts)
    CH_ = {sd: choose_with_seed(groups, sd) for sd in HSEEDS}
    for sd in HSEEDS:
        D[f'h{sd}'] = CH_[sd]
        assert all(x in t for x, t in zip(D[f'h{sd}'], D.tied))
    # 同点でない群は seed に依らない (器の確かめ)
    assert all((D.loc[~D.tie, f'h{sd}'] == D.loc[~D.tie, 'h0']).all() for sd in HSEEDS)
    hs = np.array([np.asarray(D[f"h{sd}"], object) for sd in HSEEDS], object)
    D['split'] = [len(set(hs[:, i])) > 1 for i in range(len(D))]
    D['ado_ne_h0'] = D.adorder != D.h0
    D['ado_ne_mean'] = (hs != np.asarray(D.adorder, object)[None]).mean(0)
    D['h_ne_h0_mean'] = (hs != np.asarray(D.h0, object)[None]).mean(0)
    D['ix_ado_ne_h0'] = [CH.adduct_index(a) != CH.adduct_index(b) for a, b in zip(D.adorder, D.h0)]
    res = dict(id='c1112-adtie-count', rule='experiments/evidence/c1112-adtie-count/rule.json', engine=os.path.relpath(ENGINE, PR),
               hash_seeds=HSEEDS, max_query_spectra=MAXQ, adorder_priority=PRIO, panels={})

    def summ(d):
        mol = d.groupby('q').agg(tie=('tie', 'any'), tie_eff=('tie_eff', 'any'), ado=('ado_ne_h0', 'any'),
                                 ado_eff=('ix_ado_ne_h0', 'any'), split=('split', 'any'))
        mol_ado_mean = d.assign(x=d.ado_ne_mean * d.tie_eff).groupby('q').x.max()
        return dict(n_groups=int(len(d)), n_mol=int(len(mol)),
                    groups=dict(tie=float(d.tie.mean()), tie_eff=float(d.tie_eff.mean()), split_seeds=float(d.split.mean())),
                    mol=dict(tie=float(mol.tie.mean()), tie_eff=float(mol.tie_eff.mean()), split_seeds=float(mol.split.mean()),
                             adorder_ne_h0=float(mol.ado.mean()), adorder_ne_h0_eff=float(mol.ado_eff.mean()),
                             adorder_ne_seed_mean=float(mol_ado_mean.mean())),
                    n_mol_tie_eff=int(mol.tie_eff.sum()),
                    within_tie_eff=dict(adorder_ne_h0=float(d.ado_ne_h0[d.tie_eff].mean()) if d.tie_eff.any() else None,
                                        h_ne_h0_mean=float(d.h_ne_h0_mean[d.tie_eff].mean()) if d.tie_eff.any() else None,
                                        has_MH_in_tied=float(d.tied[d.tie_eff].map(lambda t: bool(set(PRIO) & set(t))).mean()) if d.tie_eff.any() else None))
    for pn in PANELS:
        d = D[D.panel == pn]
        r = summ(d)
        r['by_mode'] = {('pos' if md == 1 else 'neg'): summ(d[d['mode'] == md]) for md in (1, -1) if (d['mode'] == md).any()}
        r['top_tied_pairs'] = Counter('|'.join(t) for t in d.tied[d.tie_eff]).most_common(8)
        r['n_spec_in_tie_eff'] = Counter(d.n_spec[d.tie_eff]).most_common(6)
        if pn == 'EV1' and lay:
            dl = d.assign(layer=d.q.map(lambda q: lay.get(str(q))))
            r['by_layer'] = {ly: summ(dl[dl.layer == ly])['mol'] for ly in sorted(dl.layer.dropna().unique())}
        res['panels'][pn] = r
        print(pn, json.dumps(dict(groups=r['groups'], mol=r['mol'], n_mol_tie_eff=r['n_mol_tie_eff']), ensure_ascii=False), flush=True)
    os.makedirs(OUTD, exist_ok=True)
    D.drop(columns=['adducts']).to_pickle(os.path.join(OUTD, 'groups.pkl'))
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=str)
    print('書いた', pj)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['count', 'choose'])
    a = ap.parse_args()
    stage_choose() if a.stage == 'choose' else stage_count()
