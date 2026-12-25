"""PROP-106 engine 1 の list の計算と段 0・G1 の採点 (.venv = 公式 rdkit 2026.3.3、key = p085_score.Ranker = casmi.metric)。

stage g0 (`p106-g0-rule`): 保存の測る版 p2s11・p2s12 の ranker の生の点で上位 60 を再現 (保存の list と identity) → avg2 (z の平均) の止めるだけの線 S0
stage g1 (`p106-s1-rule`): e1 の器 (p2/rows_fn_s11 の eval の D7 だけを dcol(D 提出版 s) の D7 に差し替え) × ranker nodv_s →
    単独 s11 が δ′4 の live の e1 と一致するか (identity) → 単独 4 本・A4・k = 2 → G1 (r′・ΔRR_e1)
出力: experiments/evidence/p106-g0/g0.json・experiments/evidence/p106-s1/g1.json (集計と L4 の分子ごとの順位だけ。分子 id は出さない)
usage: CASMI_MAX_WORKERS=8 CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p106_e1.py --stage g0
"""
import argparse, glob, json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p103_s2_p2rk as P2K  # noqa: E402
import p085_score as S85  # noqa: E402
import info_dprime_gap as IG  # noqa: E402

F, MAIN, P2, POP = P2K.F, P2K.MAIN, P2K.P2, P2K.POP
PR = os.path.join(MAIN, 'processed')
O106 = os.path.join(PR, 'p106')
D7 = ['model_views__fzD_gap', 'model_views__fzD_rank', 'model_views__fzD_z', 'model_views__rank_spread', 'model_views__rank_worst',
      'model_views__fzABD_gap', 'model_views__fzABD_rank']
PANELS = ('mb116', 'e180_400', 'jnp_c1')
MU = 0.15
NTH = int(os.environ.get('CASMI_MAX_WORKERS', '4'))


def pop1():
    p = np.load(os.path.join(POP, 'pool_lsid.npy')).astype(np.float64) + np.load(os.path.join(POP, 'pool_lpmid.npy')).astype(np.float64)
    n1 = len(pd.read_parquet(os.path.join(PR, 'p103/s2/tables_v1/pool/pool_meta.parquet'), columns=['pid']))
    assert len(p) == n1
    return p


def load_eval(d):
    rec, cols = F._eval(d)
    return rec, {c: i for i, c in enumerate(F._cols_own(cols))}


def raw_scores(rec, pos, rk):
    import lightgbm as lgb
    B = [lgb.Booster(model_str=s) for s in rk['boosters']]
    ci = [pos[f] for f in rk['features']]
    out = {}
    for m, r in rec.items():
        X = np.ascontiguousarray(r['M'][:, ci], dtype=np.float32)
        out[m] = np.mean([b.predict(X, num_threads=NTH) for b in B], 0)
    return out


def top60(sc, r):
    """order_list の前半 (key で重複除去、上位 60) → idx と pop の前の z"""
    o = np.argsort(-sc, kind='stable')
    seen, idx = set(), []
    for i in o:
        k = r['key'][i]
        if k in seen:
            continue
        seen.add(k); idx.append(int(i))
        if len(idx) >= 60:
            break
    s_ = sc[idx].astype(np.float64)
    return idx, (s_ - s_.mean()) / (s_.std() + 1e-9)


def order(sc, r, P):
    import p100_score as PS
    idx, scs, forms = PS.order_list(sc, r, P)
    return dict(keys=[r['key'][i] for i in idx], smis=[r['smiles'][i] for i in idx], scs=scs, forms=forms)


def zavg(rec_m, arms_sc, P):
    """§3.1 の avg2: 各 arm の上位 60 の z を key ごとに平均 (無い key はその list の最小 z − 1e-6) → z を取り直し + MU·pop"""
    r = rec_m
    Z, info = [], {}
    for sc in arms_sc:
        idx, z = top60(sc, r)
        Z.append({r['key'][i]: float(zz) for i, zz in zip(idx, z)})
        for i in idx:
            info.setdefault(r['key'][i], i)
    keys = list(info)
    filled = 0
    M = []
    for d in Z:
        mn = min(d.values()) - 1e-6
        filled += sum(k not in d for k in keys)
        M.append([d.get(k, mn) for k in keys])
    za = np.mean(M, 0)
    za = (za - za.mean()) / (za.std() + 1e-9)
    pid = np.asarray([r['pid'][info[k]] for k in keys])
    f = za + MU * np.where(pid < 0, 0.0, P[np.maximum(pid, 0)])
    o = np.argsort(-f, kind='stable')[:60]
    return dict(keys=[keys[i] for i in o], smis=[r['smiles'][info[keys[i]]] for i in o], scs=[float(f[i]) for i in o]), filled, bool((pid < 0).any())


def rr(x):
    return 0.0 if x is None else 1.0 / x


def l4_g2():
    import p105_score as SC
    pep = SC.pepfree()
    X = pd.read_parquet(os.path.join(PR, 'info_dprime_gap/per_molecule.parquet'))
    mb = X[(X.table == 'mb116') & X.molecule_id.astype(str).isin(pep)]
    assert len(mb) == 32, len(mb)
    L4, G2 = [], []
    for _, r in mb.iterrows():
        first, typ = IG.classify(r, 'P', 'Dp')
        if typ != 'e1_swap_iso_shared':
            continue
        d = IG.rrv(r['Dp_post']) - IG.rrv(r['P_post'])
        (L4 if d < 0 else G2).append(str(r['molecule_id']))
    e = X[X.table == 'e180_400']
    mbt_e180 = sorted(str(m) for m in e[e['P_e1'].notna() | e['Dp_e1'].notna()].molecule_id)
    dp = {str(m): (None if pd.isna(v) else int(v)) for m, v in zip(X.molecule_id, X['Dp_e1'])}
    return sorted(L4), sorted(G2), sorted(pep), mbt_e180, dp


def ranker_lists(T, lists):
    return S85.Ranker([(m, l['smis']) for m, l in lists], T)


def stage_g0():
    from casmi.metric import rdkit_version_ok
    import p105_score as SC
    assert rdkit_version_ok()
    T = SC.truth()
    L4, G2, MB32, E3, dpe1 = l4_g2()
    doc = open(glob.glob(os.path.join(ROOT, 'docs/proposals/PROP-103-*.md'))[0]).read()
    n_seen = sum(m in doc for m in L4)
    print(f'[p106 g0] L4 {len(L4)} G2 {len(G2)} n_seen {n_seen} MB型 E180 {len(E3)}', flush=True)
    P = pop1()
    RK = {a: pickle.load(open(os.path.join(P2, 'rankers', f'{a}.pkl'), 'rb')) for a in ('p2s11', 'p2s12')}
    out = dict(rule='p106-g0-rule', n_L4=len(L4), n_G2=len(G2), n_seen=n_seen, n_mbtype_e180=len(E3), identity={}, panels={})
    for panel in PANELS:
        ev, sc = {}, {}
        for a in RK:
            rec, pos = load_eval(os.path.join(P2K.rows_dir(a), 'eval', panel))
            ev[a] = rec
            sc[a] = raw_scores(rec, pos, RK[a])
            L0 = json.load(open(os.path.join(P2, f'lists_{a}', f'{panel}.json')))
            Lr = {m: order(sc[a][m], rec[m], P) for m in rec}
            mis = sum(L0[m]['keys'] != Lr[m]['keys'] for m in L0)
            out['identity'][f'{a}/{panel}'] = mis
            assert mis == 0 and set(L0) == set(Lr), f'{a} {panel}: 生の点の経路が保存の list を再現しない {mis}'
        r11, r12 = ev['p2s11'], ev['p2s12']
        mids = sorted(r11)
        for m in mids:
            assert list(r11[m]['key']) == list(r12[m]['key']), f'{panel} {m}: 2 本の候補の並びが違う'
        lists = {'s11': {}, 's12': {}, 'avg2': {}, 'raw2': {}}
        nfill, ngen = 0, 0
        for m in mids:
            lists['s11'][m] = order(sc['p2s11'][m], r11[m], P)
            lists['s12'][m] = order(sc['p2s12'][m], r11[m], P)
            a2, fl, g = zavg(r11[m], [sc['p2s11'][m], sc['p2s12'][m]], P)
            lists['avg2'][m] = a2; nfill += int(fl > 0); ngen += int(g)
            lists['raw2'][m] = order((sc['p2s11'][m] + sc['p2s12'][m]) / 2, r11[m], P)
        sel = [m for m in mids if m in T]
        Rk = ranker_lists(T, [(m, lists[a][m]) for a in lists for m in sel])
        rk = {a: {m: Rk.rank(m, lists[a][m]['smis'], n=60)[0] for m in sel} for a in lists}
        top1 = {a: {m: (Rk.rank(m, lists[a][m]['smis'][:1], n=1)[1] or [None])[0] for m in sel} for a in lists}
        if panel == 'mb116':
            grp = {'mb32': [m for m in MB32 if m in rk['s11']]}
        elif panel == 'e180_400':
            grp = {'e180_mbtype': [m for m in E3 if m in rk['s11']]}
        else:
            grp = {'jnp_c1_all': sel}
        res = dict(n=len(mids), n_filled_mol=nfill, n_gen_mol=ngen)
        for gname, ms in grp.items():
            d = dict(n=len(ms))
            for a in lists:
                d[f'rr_{a}'] = float(np.mean([rr(rk[a][m]) for m in ms])) if ms else None
            d['flip_top1_s11_vs_s12'] = sum(top1['s11'][m] != top1['s12'][m] for m in ms)
            if ms:
                d['dRR_avg2_minus_mean1'] = d['rr_avg2'] - (d['rr_s11'] + d['rr_s12']) / 2
                d['dRR_raw2_minus_mean1'] = d['rr_raw2'] - (d['rr_s11'] + d['rr_s12']) / 2
            res[gname] = d
            res[gname + '_ids'] = ms
        if panel == 'mb116':
            L4p = [m for m in L4 if rk['s11'][m] != 1]
            r_ = sum(rk['avg2'][m] == 1 for m in L4p)
            g = sum((rk['avg2'][m] or 999) > (dpe1.get(m) or 999) for m in G2)
            per = []
            for m in L4:
                row = dict(rank={a: rk[a][m] for a in lists}, dprime_e1=dpe1.get(m))
                row['top1_same_iso_s11_s12'] = top1['s11'][m] == top1['s12'][m]
                for a in ('s11', 's12', 'avg2'):
                    L = lists[a][m]; t = rk[a][m]
                    if t is not None and t > 1:
                        ti = L['smis'].index(next(s for s in L['smis'] if Rk.rank(m, [s], n=1)[0] == 1))
                        row[f'{a}_f_gap_top1_minus_truth'] = round(L['scs'][0] - L['scs'][ti], 4)
                        kp = {}
                        for k_, p_ in zip(r11[m]['key'], r11[m]['pid']):
                            kp.setdefault(k_, int(p_))
                        pp = [0.0 if kp[k_] < 0 else float(P[kp[k_]]) for k_ in (L['keys'][0], L['keys'][ti])]
                        row[f'{a}_popterm_gap_top1_minus_truth'] = round(MU * (pp[0] - pp[1]), 4)
                        row[f'{a}_z_gap_top1_minus_truth'] = round(row[f'{a}_f_gap_top1_minus_truth'] - MU * (pp[0] - pp[1]), 4)
                per.append(row)
            out['S0'] = dict(n_L4p=len(L4p), r=int(r_), g=int(g), close=bool(len(L4p) >= 1 and r_ == 0), L4=per)
            print('[p106 g0] S0', json.dumps(out['S0'], ensure_ascii=False, default=str)[:900], flush=True)
        for k in list(res):
            if k.endswith('_ids'):
                res.pop(k)
        out['panels'][panel] = res
        print(f'[p106 g0] {panel}', json.dumps(res, default=float)[:700], flush=True)
    mb35 = None
    a, b = out['panels']['mb116']['mb32'], out['panels']['e180_400']['e180_mbtype']
    if a['n'] and b['n']:
        n = a['n'] + b['n']
        mb35 = {k: (a[k] * a['n'] + b[k] * b['n']) / n for k in ('dRR_avg2_minus_mean1', 'dRR_raw2_minus_mean1')}
        mb35.update(n=n, flip=a['flip_top1_s11_vs_s12'] + b['flip_top1_s11_vs_s12'])
    out['mb35'] = mb35
    os.makedirs(os.path.join(ROOT, 'experiments/evidence/p106-g0'), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p106-g0/g0.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print('[p106 g0] mb35', mb35, 'S0 close', out['S0']['close'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['g0', 'g1'])
    a = ap.parse_args()
    {'g0': stage_g0}[a.stage]()
