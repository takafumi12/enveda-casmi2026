"""PROP-096 段 0 の採点 (.venv = rdkit 2026.3.3、casmi.metric の key)。入力 = scripts/p096_rmeter.py の data/processed/p096/r0/<panel>.json。

規則 (PROP-096 §3.1、`p096-prereg0` に固定、結果の前):
  - 正解の key = metric_key(正解)。枠 25 本の正解の順位 = metric_key(候補) が一致する最初の位置 (rr = 1/順位、無ければ 0)、rec = 25 本に入るか
  - 届く分子 = 窓に正解と骨格が同じで key も一致する行があり、かつ正解の key がその panel の pool (v2-pool − drop_keys) に無い分子
    (E180・MB116 は本線の pool のまま = p095-g0 と同じ定義。J・H は B5 の pool)
  - iso = 1 / iso 順位 (p096_rmeter の正解の f·z と、同じ式で骨格が違う窓の行の比較)
  - **段 0 の線 (OR)**: E180 MH 届く分子 (e180_400 + e180_rest1172 の has_mh) で
      経路 Q: mean(iso_Q − iso_AB) ≥ −0.015 / 経路 B: mean(iso_ABQ − iso_AB) ≥ +0.005
      共通の害の条件 (R11): Q − AB と ABQ − AB のどちらでも、rr と rec の paired 95% CI 上端 < 0 が無い
      通過 = (経路 Q or 経路 B) and 害なし
  - 経路 B だけで通ったとき (B6): E180 MH の ABQ − AB の点は選択後の値として記述だけ (LB の中心・枠に入れるかには使わない)
  - τ' (label を見ない): E180 400・1,172・MB116 の門の外 (p086-u7 の gate ≠ untouched) で発火数を AB と同じにする中点 (p095-prereg の規則)。
    腕 Q・ABQ・F3 ごとに。正しい昇格 = 枠の 1 位が正解かつ rel > τ'_150 (記述、段 1 の M の条件の床)
  - 記述: 層 × 腕の平均と paired 差 (Q−AB・ABQ−AB・F3−AB・Q_s7−Q_s17・A−B・AB−単独)、MDE、相補性 (AB の iso 順位の層ごとの ABQ − AB)、
    改善・悪化した分子の特徴、bit AUC・Tc、窓の式の数、害の記述 (AB + Q 対 AB、触った ≥ 10 かつ CI 上端 < 0)
  - identity: (1) E180・MB116 の AB・F3・F1 の iso 順位・rr が p095-g0 の分子ごとの値と一致 (6) J・H の届く分子 ≥ 20 の層で AB の rec > 0
出力: experiments/evidence/p096-r0/r0.json (集計)、data/processed/p096/r0_per_mol.parquet (git 外)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p096_rmeter_score.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric  # noqa: E402

assert metric.rdkit_version_ok()
R0 = os.environ.get('P096_R0_DIR', os.path.join(ROOT, 'data/processed/p096/r0'))
EV = os.environ.get('P096_EV_DIR', os.path.join(ROOT, 'experiments/evidence/p096-r0'))
PANELS = tuple(os.environ.get('P096_PANELS', 'e180_400,e180_rest1172,mb116,j_np,j_e180,j_alt,h').split(','))
PER_MOL = os.environ.get('P096_PER_MOL', os.path.join(ROOT, 'data/processed/p096/r0_per_mol.parquet'))
ARMS = ('A', 'B', 'AB', 'F1', 'F3', 'Q_s7', 'Q_s17', 'Q', 'ABQ')
S_TAU, POP_TAU, TAUS = 6.0, 5.0, (150.0, 600.0)
LINE_Q, LINE_B = -0.015, 0.005
TDIR = {'e180_400': 'data/processed/p033/panels/e180_all1572', 'e180_rest1172': 'data/processed/p033/panels/e180_all1572',
        'mb116': 'data/processed/p033/panels/mb116'}
V2META = 'data/processed/kaggle_assets/casmi26-p071-assets/casmi26-v2-pool/pool_meta.parquet'


def pc_rank(lst, tk):
    for i, s in enumerate(lst[:25], 1):
        if metric.metric_key(s) == tk:
            return i
    return None


def dci(x, y):
    mu, ci = metric.paired_delta_ci(np.asarray(x, float), np.asarray(y, float))
    return [round(float(mu), 5), [round(float(ci[0]), 5), round(float(ci[1]), 5)]]


def main():
    u7 = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p086-u7/per_molecule.parquet'))
    u7 = u7.set_index(u7.molecule_id.astype(str))
    lk = pd.read_parquet(os.path.join(ROOT, 'data/processed/p095/leak_per_mol.parquet'))
    tcmap = dict(zip(lk.molecule_id.astype(str), lk.max_tc_other))
    v2keys = set(pd.read_parquet(os.path.join(ROOT, V2META), columns=['key']).key)
    dk = pd.read_parquet(os.path.join(ROOT, 'data/processed/p096/panels/drop_keys.parquet'))
    pan = pd.read_parquet(os.path.join(ROOT, 'data/processed/splits/split_v2/panels.parquet'), columns=['molecule_id', 'np_score'])
    npmap = dict(zip(pan.molecule_id.astype(str), pan.np_score))
    rows, meta = [], {}
    for p in PANELS:
        d = json.load(open(os.path.join(R0, f'{p}.json')))
        meta[p] = d['meta']
        assert d['meta']['list_mismatch_AB'] == 0 and d['meta']['rel_mismatch_AB'] == 0, (p, d['meta'])
        tdir = TDIR.get(p, f'data/processed/p096/panels/{p}')
        tt = pd.read_parquet(os.path.join(ROOT, tdir, 'truth.parquet'))
        T = dict(zip(tt.molecule_id.astype(str), tt.smiles))
        te = pd.read_parquet(os.path.join(ROOT, tdir.replace('e180_all1572', p), 'test.parquet'), columns=['molecule_id'])
        nspec = te.molecule_id.astype(str).value_counts().to_dict()
        pool = v2keys - set(dk.key[dk.panel == p]) if p not in TDIR else v2keys
        for mid, r in d['mol'].items():
            tk = metric.metric_key(T[mid])
            assert tk is not None, mid
            reach_rows = {i for i, s in r.get('skel_smiles', {}).items() if metric.metric_key(s) == tk}
            in_pool = tk in pool
            g = u7.loc[mid] if (p in TDIR and mid in u7.index) else None
            if p in TDIR:
                assert g is not None, mid
            row = dict(panel=p, molecule_id=mid, e180=p.startswith('e180'), has_mh=bool(r['has_mh']),
                       gate=g['gate'] if g is not None else 'NA', pep=bool(g['pep']) if g is not None else False,
                       sib=bool(g['sib']) if g is not None else None, tc=tcmap.get(mid, np.nan), np_score=npmap.get(mid, np.nan),
                       in_pool=in_pool, reach_window=bool(reach_rows) and not in_pool, n_iso=r.get('n_iso', 0),
                       n_formulas=r.get('n_formulas'), n_window=r.get('n_window'), target=r.get('target'), n_spec=nspec.get(mid, 0))
            for a in ARMS:
                v = r['arms'].get(a, {})
                lst = v.get('pc', [])
                rk = pc_rank(lst, tk)
                fz_top = v.get('fz_top')
                bp = v.get('best_pool_fz', np.nan)
                rel = np.nan
                if lst:
                    rel = 1e9 if not np.isfinite(bp) else ((fz_top if fz_top is not None else np.nan) - bp)
                row.update({f'rr_{a}': 0.0 if rk is None else 1.0 / rk, f'rec_{a}': float(rk is not None),
                            f'iso_{a}': 1.0 / v['iso_rank'] if v.get('iso_rank') else 0.0,
                            f'isor_{a}': v.get('iso_rank'), f'auc_{a}': v.get('auc'), f'tc_{a}': v.get('tc_sp'), f'zsd_{a}': v.get('z_sd'),
                            f'top1_{a}': metric.metric_key(lst[0]) if lst else None, f'haspc_{a}': bool(lst),
                            f'rel_{a}': rel, f'S_{a}': v.get('S'), f'pop_{a}': v.get('top_pop'),
                            f'r5000_{a}': any((v.get('skel') or {}).get(i, {}).get('in5000') for i in reach_rows)})
            rows.append(row)
    R = pd.DataFrame(rows)
    # identity (1): p095-g0 の分子ごとの値
    P95 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p095/g0_per_mol.parquet')).set_index(['panel', 'molecule_id'])
    idm = {}
    X = R[R.panel.isin(list(TDIR))].set_index(['panel', 'molecule_id'])
    common = X.index.intersection(P95.index)
    for a in ('AB', 'F3', 'F1'):
        for q in ('isor', 'rr'):
            x, y = X.loc[common, f'{q}_{a}'].astype(float), P95.loc[common, f'{q}_{a}'].astype(float)
            idm[f'{q}_{a}'] = int((~np.isclose(x.fillna(-1), y.fillna(-1), atol=1e-9)).sum())
    idm['n_common'] = int(len(common)); idm['n_e180_mb'] = int(len(X))
    print('identity (1) p095-g0 との不一致:', idm, flush=True)
    assert len(common) == len(X) and all(v == 0 for k, v in idm.items() if k.startswith(('isor', 'rr'))), idm
    # τ' (label なし)
    three = R.panel.isin(list(TDIR))
    elig = {a: three & (R.gate != 'untouched') & R[f'haspc_{a}'] for a in ARMS}
    relAB = R.loc[elig['AB'], 'rel_AB'].fillna(-np.inf).values
    n_k = {t: int((relAB > t).sum()) for t in TAUS}
    tau = {'AB': {str(t): t for t in TAUS}}
    for a in ARMS:
        if a == 'AB':
            continue
        rv = np.sort(R.loc[elig[a], f'rel_{a}'].fillna(-np.inf).values)[::-1]
        tau[a] = {}
        for t in TAUS:
            n = n_k[t]
            tau[a][str(t)] = float('inf') if n == 0 else (float('-inf') if n >= len(rv) else float(0.5 * (rv[n - 1] + rv[n])))
    for a in ARMS:
        S = R[f'S_{a}'].fillna(-np.inf); pop = R[f'pop_{a}'].fillna(0); rel = R[f'rel_{a}'].fillna(-np.inf)
        hp = R[f'haspc_{a}'] & ((R.gate != 'untouched') | ~three)
        R[f'flag_{a}'] = hp & (((S > S_TAU) & (pop >= POP_TAU)) | (rel > tau[a]['150.0']))
        R[f'okpromo_{a}'] = R[f'flag_{a}'] & (R[f'rr_{a}'] == 1.0)
    os.makedirs(os.path.dirname(PER_MOL), exist_ok=True)
    R.to_parquet(PER_MOL)

    L = {'E180_MH': R.e180 & R.has_mh, 'E180_noMH': R.e180 & ~R.has_mh, 'E180_sibless': R.e180 & (R.sib == False),  # noqa: E712
         'E180_tc085less': R.e180 & (R.tc < 0.85), 'MB116': R.panel == 'mb116', 'MB116_nonpep': (R.panel == 'mb116') & ~R.pep,
         'MB116_nonpep_tc085less': (R.panel == 'mb116') & ~R.pep & (R.tc < 0.85),
         'J_np': R.panel == 'j_np', 'J_e180': R.panel == 'j_e180', 'J_alt': R.panel == 'j_alt', 'H': R.panel == 'h'}
    PAIRS = {'Q-AB': ('AB', 'Q'), 'ABQ-AB': ('AB', 'ABQ'), 'F3-AB': ('AB', 'F3'), 'Qs17-Qs7': ('Q_s7', 'Q_s17'),
             'B-A': ('A', 'B'), 'Q-Qs7': ('Q_s7', 'Q')}

    def summ(m, reach):
        X = R[m & R.reach_window] if reach else R[m]
        o = dict(n=int(len(X)))
        if len(X) < 2:
            return o
        for q in ('iso', 'rr', 'rec', 'auc', 'tc'):
            o[q] = {a: round(float(X[f'{q}_{a}'].astype(float).mean()), 5) for a in ARMS}
            single = (X[f'{q}_A'].astype(float) + X[f'{q}_B'].astype(float)) / 2
            dd = {k: dci(X[f'{q}_{b0}'].astype(float), X[f'{q}_{b1}'].astype(float)) for k, (b0, b1) in PAIRS.items()}
            dd['AB-single'] = dci(single, X[f'{q}_AB'].astype(float))
            o[f'd_{q}'] = dd
        for k, (b0, b1) in PAIRS.items():
            d = (X[f'iso_{b1}'] - X[f'iso_{b0}']).astype(float)
            o.setdefault('iso_touched', {})[k] = int((X[f'isor_{b1}'] != X[f'isor_{b0}']).sum())
            o.setdefault('rr_touched', {})[k] = int(((X[f'rr_{b1}'] - X[f'rr_{b0}']) != 0).sum())
            o.setdefault('sd_iso', {})[k] = round(float(d.std()), 4)
            o.setdefault('mde_iso', {})[k] = round(float(2.8 * d.std() / np.sqrt(len(d))), 5)
        for b in ('Q', 'ABQ', 'F3', 'B'):
            hp = X.haspc_AB & X[f'haspc_{b}']
            o.setdefault('top1_diff_rate', {})[b] = round(float((X.loc[hp, f'top1_{b}'] != X.loc[hp, 'top1_AB']).mean()), 4) if hp.any() else None
        o['reach5000'] = {a: int(X[f'r5000_{a}'].sum()) for a in ARMS}
        o['flag'] = {a: int(X[f'flag_{a}'].sum()) for a in ARMS}
        o['flag_in_ABQ'] = int((X.flag_ABQ & ~X.flag_AB).sum()); o['flag_out_ABQ'] = int((~X.flag_ABQ & X.flag_AB).sum())
        o['okpromo'] = {a: int(X[f'okpromo_{a}'].sum()) for a in ARMS}
        o['n_formulas_median'] = float(X.n_formulas.median()) if X.n_formulas.notna().any() else None
        o['n_formulas_p90'] = float(X.n_formulas.quantile(0.9)) if X.n_formulas.notna().any() else None
        return o
    layers = {k: dict(all=summ(m, False), reach=summ(m, True)) for k, m in L.items()}
    # 段 0 の線
    G = R[L['E180_MH'] & R.reach_window]
    if set(('e180_400', 'e180_rest1172')) <= set(PANELS):
        assert len(G) == 394, f'E180 MH 届く分子が p095-g0 (394) と違う: {len(G)}'
    d = {k: {q: dci(G[f'{q}_AB'], G[f'{q}_{b}']) for q in ('iso', 'rr', 'rec')} for k, b in (('Q', 'Q'), ('ABQ', 'ABQ'))}
    path_q = d['Q']['iso'][0] >= LINE_Q
    path_b = d['ABQ']['iso'][0] >= LINE_B
    hurt = {f'{k}_{q}': bool(d[k][q][1][1] < 0) for k in d for q in ('rr', 'rec')}
    gate = dict(n=int(len(G)), d=d, line_q=LINE_Q, line_b=LINE_B, path_q=bool(path_q), path_b=bool(path_b), hurt=hurt,
                pass_=bool((path_q or path_b) and not any(hurt.values())),
                b_only=bool(path_b and not path_q), ref_F3=dci(G['iso_AB'], G['iso_F3']))
    print('段 0 の線:', json.dumps(gate, ensure_ascii=False), flush=True)
    # identity (6): J・H の届く ≥ 20 の層で AB の rec > 0
    id6 = {}
    for k in ('J_np', 'J_e180', 'J_alt', 'H'):
        s = layers[k]['reach']
        id6[k] = dict(n_reach=s['n'], rec_AB=(s.get('rec') or {}).get('AB'))
        if s['n'] >= 20:
            assert s['rec']['AB'] > 0, (k, s)
    # 害の記述 (ABQ 対 AB)
    harm = {}
    for k in ('E180_MH', 'E180_sibless', 'MB116_nonpep', 'MB116_nonpep_tc085less', 'J_np'):
        s = layers[k]['reach' if k.startswith('E180') else 'all']
        if s['n'] < 2:
            harm[k] = None; continue
        out = {}
        for q in ('iso', 'rr'):
            mu, (lo, hi) = s[f'd_{q}']['ABQ-AB']
            t = s['iso_touched']['ABQ-AB'] if q == 'iso' else s['rr_touched']['ABQ-AB']
            out[q] = dict(delta=mu, ci=[lo, hi], touched=t, fire=bool(t >= 10 and hi < 0))
        harm[k] = out
    # 相補性 (E180 MH 届く、AB の iso 順位の層)
    comp = {}
    bins = [(1, 1), (2, 5), (6, 25), (26, 10 ** 9)]
    for name, M in (('E180_MH', L['E180_MH'] & R.reach_window), ('J_e180', L['J_e180'] & R.reach_window), ('J_alt', L['J_alt'] & R.reach_window)):
        X = R[M]; comp[name] = {}
        for lo, hi in bins:
            Y = X[(X.isor_AB >= lo) & (X.isor_AB <= hi)]
            comp[name][f'{lo}-{hi if hi < 10 ** 9 else "+"}'] = dict(n=int(len(Y)), d_iso_ABQ=dci(Y.iso_AB, Y.iso_ABQ)[0] if len(Y) > 1 else None,
                                                                      d_iso_Q=dci(Y.iso_AB, Y.iso_Q)[0] if len(Y) > 1 else None)
    # 改善・悪化した分子の特徴 (E180 届く、ABQ 対 AB の iso)
    X = R[R.e180 & R.reach_window].copy()
    X['dd'] = X.iso_ABQ - X.iso_AB
    feat = {}
    for name, Y in (('better', X[X.dd > 0]), ('worse', X[X.dd < 0]), ('same', X[X.dd == 0])):
        feat[name] = dict(n=int(len(Y)), has_mh=round(float(Y.has_mh.mean()), 3) if len(Y) else None,
                          target=round(float(Y.target.median()), 1) if len(Y) else None,
                          n_iso_median=float(Y.n_iso.median()) if len(Y) else None,
                          pop_AB_median=float(Y.pop_AB.median()) if len(Y) else None,
                          sib=round(float(Y.sib.astype(float).mean()), 3) if len(Y) else None,
                          n_spec_median=float(Y.n_spec.median()) if len(Y) else None,
                          isor_AB_median=float(Y.isor_AB.median()) if len(Y) else None)
    # c と z の SD
    E = R[R.e180]
    zsd = {a: round(float(E[f'zsd_{a}'].median()), 4) for a in ARMS}
    out = dict(meta={p: {k: v for k, v in m.items() if k not in ('no_task',)} for p, m in meta.items()},
               c=meta[PANELS[0]]['c'], zsd_median_E180=zsd, identity1=idm, identity6=id6, gate=gate, n_k_AB=n_k, tau=tau,
               layers=layers, harm=harm, harm_fired=any(v and any(x['fire'] for x in v.values()) for v in harm.values()),
               complementarity=comp, features=feat)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'r0.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    for k in ('E180_MH', 'E180_sibless', 'MB116_nonpep', 'J_np', 'J_e180', 'J_alt', 'H'):
        s = layers[k]['reach' if k != 'MB116_nonpep' else 'all']
        if s['n'] < 2:
            print(k, 'n', s['n']); continue
        print(k, json.dumps({q: s.get(q) for q in ('n', 'iso', 'rec')}, default=float))
        print('   d_iso', json.dumps(s['d_iso'], default=float))
    print('harm', json.dumps(harm, default=float))
    print('DONE')


if __name__ == '__main__':
    main()
