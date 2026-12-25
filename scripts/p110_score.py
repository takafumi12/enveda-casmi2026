"""PROP-110 段 1 の採点 (.venv、rdkit 2026.3.3、CPU)。
--stage identity: 段 1-0 (a)(b)(c)。idt_mb30 (mb116 の 30 分子を p110_panel の書き出し関数で書き直した comp、library = 全 train) で
   P の BASE = p100/lists/base/mb116.json (P の capture と全一致、p100 I1) / repro = p100/lists/repro/mb116.json /
   δ の BASE = p102/psmoke_s4r/mb116 の capture (提出版 v2 ba1de4ee)。加えて各走りで order_list(点) == BASE (並べ直しの器)
--stage main: MM2-A ほかで e1 を採点。e1 = BASE (60 本、知名度 μ 0.15 の後、engine 2 の前)。repro = P の走りの repro の点を order_list
   (cell 10 と同じ並べ方) で並べた 60 本。RR@60 = metric key で重複除去した 60 本の中の正解の順位の逆数 (無ければ 0)、
   RR@25 = その先頭 25 本 (`p102-b12` の e1_* と同じ定義)。paired bootstrap は兄弟の塊単位 (10,000、seed 20261028) と分子単位
出力: experiments/evidence/p110-e1/{identity,e1}.json (集計だけ)・data/processed/p110/e1_per_molecule.parquet (git 外)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p110_score.py --stage identity|main
"""
import argparse, json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
from p100_score import order_list, pop_arr  # noqa: E402

P110 = os.path.join(MAIN, 'processed/p110')
EV = os.path.join(ROOT, 'experiments/evidence/p110-e1'); os.makedirs(EV, exist_ok=True)
SEED = 20261028


def feats(eng, panel):
    p = os.path.join(P110, 'e1', eng, panel, 'kroot/kaggle/working/p110_feats.pkl')
    assert os.path.exists(p), p
    d = pickle.load(open(p, 'rb'))
    assert len(d['BASE']) == d['n_mol'] and len(d['mol']) > 0, (eng, panel)
    return d


def relist(d, col, pop):
    """記録した点を order_list で 60 本に (BASE と同じ形)"""
    out = {}
    for m, r in d['mol'].items():
        idx, scs, forms = order_list(np.asarray(r[col]), r, pop)
        out[m] = dict(smis=[r['smiles'][i] for i in idx], keys=[r['key'][i] for i in idx], scs=scs, forms=forms)
    return out


def cmp(a, b, ids):
    mis = [m for m in ids if list(a[m]['smis']) != list(b[m]['smis'])]
    top1 = [m for m in ids if list(a[m]['smis'][:1]) != list(b[m]['smis'][:1])]
    return dict(n=len(ids), list60_mismatch=len(mis), top1_mismatch=len(top1), examples=mis[:3])


def identity():
    pop = pop_arr()
    ids = sorted(pd.read_parquet(os.path.join(P110, 'panels/idt_mb30/truth.parquet')).molecule_id.astype(str))
    L = lambda p: json.load(open(os.path.join(MAIN, p)))  # noqa: E731
    dP, dD = feats('P', 'idt_mb30'), feats('delta', 'idt_mb30')
    for m in ids:  # BASE に無い分子 (候補 0) は無い
        assert m in dP['BASE'] and m in dD['BASE'], m
    out = dict(
        P_base_vs_p100_base=cmp(dP['BASE'], L('processed/p100/lists/base/mb116.json'), ids),
        P_relist_vs_BASE=cmp(relist(dP, 'score', pop), dP['BASE'], [m for m in ids if m in dP['mol']]),
        repro_vs_p100_repro=cmp(relist(dP, 'repro', pop), L('processed/p100/lists/repro/mb116.json'), [m for m in ids if m in dP['mol']]),
        delta_base_vs_v2_capture=cmp(dD['BASE'], L('processed/p110/ref/delta_mb116.json'), ids),
        delta_relist_vs_BASE=cmp(relist(dD, 'score', pop), dD['BASE'], [m for m in ids if m in dD['mol']]),
        sha=dict(P={k: v[1][:12] for k, v in dP['sha'].items()}, delta={k: v[1][:12] for k, v in dD['sha'].items()},
                 repro=dP.get('repro_sha', '')[:12]),
        instr=dict(P=dP['instr'], delta=dD['instr']), n_err=dict(P=dP['n_err'], delta=dD['n_err']))
    ok = all(v['list60_mismatch'] == 0 for k, v in out.items() if isinstance(v, dict) and 'list60_mismatch' in v)
    out['pass'] = bool(ok)
    json.dump(out, open(os.path.join(EV, 'identity.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    sys.exit(0 if ok else 1)


def rr(smis, tkey, mk, n):
    seen, k = set(), 0
    for s in smis:
        x = mk(s)
        if x is None or x in seen:
            continue
        seen.add(x); k += 1
        if k > n:
            break
        if x == tkey:
            return 1.0 / k
    return 0.0


def boot(d, cl, n=10000, seed=SEED):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    if cl is None:
        b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    else:
        u, inv = np.unique(np.asarray(cl), return_inverse=True)
        s = np.bincount(inv, weights=d); c = np.bincount(inv).astype(float)
        idx = rng.integers(0, len(u), (n, len(u)))
        b = s[idx].sum(1) / c[idx].sum(1)
    return [round(float(np.quantile(b, .025)), 4), round(float(np.quantile(b, .975)), 4)]


def main_stage():
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    kc = {}

    def mk(s):
        if s not in kc:
            try:
                kc[s] = metric_key(s)
            except Exception:
                kc[s] = None
        return kc[s]
    pop = pop_arr()
    res, per = {}, []
    lay = pd.read_parquet(os.path.join(P110, 'mm2a_layers.parquet'))
    spec = pd.read_parquet(os.path.join(P110, 'mm2_spec.parquet'), columns=['ri', 'max_cos'])
    spec['spectrum_id'] = (90_000_000 + spec.ri.astype('int64')).astype(str)
    # train の library 数 (構造ごと)
    tm = pd.read_parquet(os.path.join(MAIN, 'processed/train_meta.parquet'), columns=['normalized_smiles', 'ingest_lib'])
    lk = pd.read_parquet(os.path.join(MAIN, 'processed/label_keys.parquet'), columns=['normalized_smiles', 'metric_key'])
    nlib = tm.merge(lk, on='normalized_smiles').groupby('metric_key').ingest_lib.nunique()

    def score_panel(panel, lists, truth):
        tk = dict(zip(truth.molecule_id.astype(str), truth.key))
        rows = []
        for m, t in tk.items():
            r = dict(panel=panel, molecule_id=m)
            for arm, L in lists.items():
                s = L.get(m, {}).get('smis', [])
                r[f'len_{arm}'] = len(s)
                r[f'rr60_{arm}'] = rr(s, t, mk, 60); r[f'rr25_{arm}'] = rr(s, t, mk, 25)
            rows.append(r)
        return pd.DataFrame(rows)

    def summ(df, arms, a, b, cl=None):
        o = dict(n=len(df))
        for arm in arms:
            o[arm] = dict(rr60=round(float(df[f'rr60_{arm}'].mean()), 4), rr25=round(float(df[f'rr25_{arm}'].mean()), 4),
                          top1=round(float((df[f'rr60_{arm}'] == 1).mean()), 4), cov60=round(float((df[f'rr60_{arm}'] > 0).mean()), 4),
                          short60=int((df[f'len_{arm}'] < 60).sum()), empty=int((df[f'len_{arm}'] == 0).sum()))
        for x in ('rr60', 'rr25'):
            d = (df[f'{x}_{b}'] - df[f'{x}_{a}']).values
            o[f'd_{x}_{b}_minus_{a}'] = dict(mean=round(float(d.mean()), 4), sd=round(float(d.std(ddof=1)), 4) if len(d) > 1 else None,
                                             ci_cluster=boot(d, cl) if cl is not None else None, ci_mol=boot(d, None),
                                             frac_moved=round(float((np.abs(d) > 1e-12).mean()), 3))
        return o

    # --- MM2-A ---
    dP, dD = feats('P', 'mm2a'), feats('delta', 'mm2a')
    truth = pd.read_parquet(os.path.join(P110, 'panels/mm2a/truth.parquet'))
    lists = dict(P=dP['BASE'], delta=dD['BASE'], repro=relist(dP, 'repro', pop))
    A = score_panel('mm2a', lists, truth).merge(lay, on='molecule_id', how='left')
    te = pd.read_parquet(os.path.join(P110, 'panels/mm2a/test.parquet'), columns=['molecule_id', 'spectrum_id', 'ionization_mode'])
    te = te.merge(spec[['spectrum_id', 'max_cos']], on='spectrum_id', how='left')
    assert te.max_cos.notna().all()
    g = te.groupby('molecule_id').agg(max_cos=('max_cos', 'max'), only_pos=('ionization_mode', lambda x: bool((x == 'positive').all())))
    A = A.merge(g, left_on='molecule_id', right_index=True, how='left')
    A['cos_layer'] = pd.cut(A.max_cos, [-1, 0.8, 0.95, 2], right=False, labels=['lt080', '080_095', 'ge095']).astype(str)
    A['nlib'] = A.key.map(nlib).fillna(0).astype(int)
    A['pop_t'] = pd.qcut(A['pop'].rank(method='first'), 3, labels=['low', 'mid', 'high']).astype(str)
    A.loc[A['pop'].isna(), 'pop_t'] = 'nan'
    # 健全性 (§3.3)
    for arm in ('P', 'delta', 'repro'):
        cov = float((A[f'rr60_{arm}'] > 0).mean())
        assert cov >= 0.5, (arm, 'e1 の上位 60 の被覆が 0.5 未満', cov)
        assert (A[f'len_{arm}'] > 0).all(), (arm, 'e1 が空の分子がある')
        assert A[f'rr60_{arm}'].sum() > 0
    arms = ['P', 'delta', 'repro']
    lay_defs = {'all': A, 'testtype_CHNO': A[A.elem == 'CHNO'], 'testtype_CHNO_np0': A[(A.elem == 'CHNO') & (A.np_score >= 0)],
                'halo_S_P': A[A.elem != 'CHNO'], 'only_pos': A[A.only_pos], 'nspec_le8': A[A.n_spec_used <= 8]}
    for c in ('lt080', '080_095', 'ge095'):
        lay_defs[f'cos_{c}'] = A[A.cos_layer == c]
    lay_defs['nlib1'] = A[A.nlib <= 1]; lay_defs['nlib2p'] = A[A.nlib >= 2]
    for t in ('low', 'mid', 'high', 'nan'):
        lay_defs[f'pop_{t}'] = A[A.pop_t == t]
    res['mm2a'] = {k: summ(v, arms, 'P', 'delta', v.cluster.values) for k, v in lay_defs.items() if len(v) >= 10}
    for k, v in lay_defs.items():
        if len(v) >= 10:
            res['mm2a'][k].update({'d_rr60_repro_minus_P': summ(v, arms, 'P', 'repro', v.cluster.values)['d_rr60_repro_minus_P'],
                                   'd_rr60_delta_minus_repro': summ(v, arms, 'repro', 'delta', v.cluster.values)['d_rr60_delta_minus_repro']})
    dall = res['mm2a']['all']['d_rr60_delta_minus_P']['mean']
    res['s_row'] = round(res['mm2a']['all']['d_rr60_repro_minus_P']['mean'] / dall, 3) if abs(dall) > 1e-9 else None
    res['instr'] = dict(P=dP['instr'], delta=dD['instr']); res['n_err'] = dict(P=dP['n_err'], delta=dD['n_err'])
    res['sha'] = dict(P={k: v[1][:12] for k, v in dP['sha'].items()}, delta={k: v[1][:12] for k, v in dD['sha'].items()})
    per.append(A)
    # --- 装置の腕: δ の timsTOF (300) と同じ 300 分子の δ の QTOF ---
    if os.path.exists(os.path.join(P110, 'e1/delta/mm2a_tims300/kroot/kaggle/working/p110_feats.pkl')):
        dT = feats('delta', 'mm2a_tims300')
        t3 = pd.read_parquet(os.path.join(P110, 'panels/mm2a_tims300/truth.parquet'))
        T = score_panel('tims300', dict(delta=dD['BASE'], delta_tims=dT['BASE'], P=dP['BASE']), t3)
        T = T.merge(lay[['molecule_id', 'cluster']], on='molecule_id', how='left')
        res['tims300'] = summ(T, ['delta', 'delta_tims', 'P'], 'delta', 'delta_tims', T.cluster.values)
        res['tims300']['instr'] = dT['instr']
        res['tims300']['d_rr60_delta_tims_minus_P'] = summ(T, ['delta', 'delta_tims', 'P'], 'P', 'delta_tims', T.cluster.values)['d_rr60_delta_tims_minus_P']
        per.append(T)
    # --- MM2-jnp と jnp_c1 の同じ構造 (提出版どうし) ---
    if os.path.exists(os.path.join(P110, 'e1/delta/jnpc1_68/kroot/kaggle/working/p110_feats.pkl')):
        tj = pd.read_parquet(os.path.join(P110, 'panels/mm2jnp/truth.parquet'))
        tc = pd.read_parquet(os.path.join(P110, 'panels/jnpc1_68/truth.parquet'))
        J1 = score_panel('mm2jnp', dict(P=feats('P', 'mm2jnp')['BASE'], delta=feats('delta', 'mm2jnp')['BASE']), tj)
        Pc = json.load(open(os.path.join(P110, 'ref/P_jnpc1.json')))
        J2 = score_panel('jnpc1_68', dict(P=Pc, delta=feats('delta', 'jnpc1_68')['BASE']), tc)
        res['mm2jnp'] = summ(J1, ['P', 'delta'], 'P', 'delta'); res['jnpc1_68'] = summ(J2, ['P', 'delta'], 'P', 'delta')
        J1['key'] = J1.molecule_id.map(dict(zip(tj.molecule_id, tj.key))); J2['key'] = J2.molecule_id.map(dict(zip(tc.molecule_id, tc.key)))
        jj = J1.merge(J2, on='key', suffixes=('_m', '_c'))
        dd = (jj.rr60_P_c - jj.rr60_delta_c) - (jj.rr60_P_m - jj.rr60_delta_m)
        res['jnp_contrast'] = dict(n=len(jj), desc='(P−δ)_jnp_c1 − (P−δ)_MM2-jnp、同じ構造・提出版どうし、RR@60',
                                   mean=round(float(dd.mean()), 4), ci_mol=boot(dd.values, None))
        per += [J1, J2]
    json.dump(res, open(os.path.join(EV, 'e1.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    pd.concat(per, ignore_index=True).to_parquet(os.path.join(P110, 'e1_per_molecule.parquet'), index=False)
    a = res['mm2a']
    print(json.dumps({k: (v['n'], v['d_rr60_delta_minus_P']) for k, v in a.items()}, ensure_ascii=False))
    print('s_row', res['s_row'], 'tims', res.get('tims300', {}).get('d_rr60_delta_tims_minus_delta'), 'jnp', res.get('jnp_contrast'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['identity', 'main'])
    a = ap.parse_args()
    identity() if a.stage == 'identity' else main_stage()
