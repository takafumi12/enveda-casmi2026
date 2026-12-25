"""PROP-145 の smoke の最後 (smk_final)。参照 = PROP-143 の smoke (data/processed/p143/smoke/<区画>、NB 803b9f03 = この NB の土台)。

(1) 各区画の p145_health.json・p128_health.json の θ (= θ_off)
(2) identity (assert): この NB の C の表 (working/p128/ctab.parquet) と 143 の smoke の C の表を (molecule_id, key, smiles) で突き合わせ、
    seed ごとに raw_145 − raw_143 = 0.15·pop0 (pop0 は 145 の ctab の列、143 の smoke の A の表の pop と一致も見る)。線: |差| > 1e-3 の行が 0.1% 以下
    (上流は同じ NB・同じ入力で、GPU の forward の揺れだけ)。s = 8 本の sigmoid(raw) の平均・r = raw の平均 も ctab の中で確かめる
(3) 規則 p145-rule の nb_assert (記述、chain は止めない。LB に出すかは司令・ユーザー): panel の区画 (mm2a_0・mm2a_1) の C の表の pop を手元の
    feat_r (data/processed/p136/feat_r/<区画>) と (molecule_id, mkey) で突き合わせる。一致の率 (≥ 0.99)・欠けの率の差 (≤ 1 pt、共有の行と全行の両方)・
    分子ごとに pop の在る候補 ≥ 1 (NB と feat_r の数を並べる)。食い違いの内訳 (欠け↔値・値の違い) と、上流の A の表の fz の一致 (手元の a_out と NB の A)
(4) 動く分子: 143 の smoke と submission の 1 位が違う分子の数・list が違う分子の数 (LB の SE の材料)
(5) 時間: cell 51 (code cell の序数 44) の秒を 143 の smoke と並べる
→ experiments/evidence/p145-smoke/smoke_final.json
使い方: smoke_final.py <smoke の dir>
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p145-smoke')
REF = os.path.join(PR, 'p143/smoke')
W = 0.15
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]
TOL, FRAC = 1e-3, 0.001
TH = float(json.load(open(os.path.join(EV, 'nb_theta.json')))['choice']['theta'])


def wk(d, l):
    return os.path.join(d, l, 'kroot/kaggle/working')


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def identity(sm, l):
    N = pd.read_parquet(os.path.join(wk(sm, l), 'p128/ctab.parquet'))
    O = pd.read_parquet(os.path.join(wk(REF, l), 'p128/ctab.parquet'))
    rw = [f'raw_{s}' for s in SEEDS]
    out = dict(rows_145=int(len(N)), rows_143=int(len(O)))
    # ctab の中: s = 平均 sigmoid(raw)・r = 平均 raw
    out['s_err'] = float(np.max(np.abs(sig(N[rw].values).mean(1) - N.s.values)))
    out['r_err'] = float(np.max(np.abs(N[rw].values.mean(1) - N.r.values)))
    for D in (N, O):
        D['molecule_id'] = D.molecule_id.astype(str)
    A = pd.read_parquet(os.path.join(wk(REF, l), 'p121/A.parquet'), columns=['molecule_id', 'key', 'A_a_inB', 'pop'])
    A = A[A.A_a_inB.astype(bool)]; A['molecule_id'] = A.molecule_id.astype(str)
    O = O.merge(A[['molecule_id', 'key', 'pop']], on=['molecule_id', 'key'], how='left', validate='many_to_one')
    k = ['molecule_id', 'key', 'smiles']
    M = N[k + rw + ['pop0']].merge(O[k + rw + ['pop']], on=k, suffixes=('_n', '_o'))
    out['matched'] = int(len(M))
    d = np.stack([M[f'{c}_n'].values - M[f'{c}_o'].values - W * M.pop0.values for c in rw], 1)
    out['max_abs'] = float(np.abs(d).max()) if len(d) else None
    out['frac_gt_tol'] = float((np.abs(d).max(1) > TOL).mean()) if len(d) else None
    p143 = np.nan_to_num(M['pop'].values.astype(float), nan=0.0)
    out['pop0_eq_143A'] = float(np.mean(np.abs(p143 - M.pop0.values) < 1e-6)) if len(M) else None
    out['pass_'] = bool(len(M) >= 0.95 * len(N) and out['frac_gt_tol'] is not None and out['frac_gt_tol'] <= FRAC
                        and out['s_err'] < 1e-9 and out['r_err'] < 1e-9 and out['pop0_eq_143A'] >= 0.999)
    return out


def rule_check(sm, l):
    """p145-rule の nb_assert (記述)"""
    N = pd.read_parquet(os.path.join(wk(sm, l), 'p128/ctab.parquet'), columns=['molecule_id', 'key', 'mkey', 'e1_rank'])
    N['molecule_id'] = N.molecule_id.astype(str)
    A = pd.read_parquet(os.path.join(wk(sm, l), 'p121/A.parquet'), columns=['molecule_id', 'key', 'A_a_inB', 'pop', 'fz'])
    A = A[A.A_a_inB.astype(bool)]; A['molecule_id'] = A.molecule_id.astype(str)
    N = N.merge(A[['molecule_id', 'key', 'pop']], on=['molecule_id', 'key'], how='left', validate='many_to_one')
    F = pd.read_parquet(os.path.join(PR, 'p136/feat_r', f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'pop'])
    F['molecule_id'] = F.molecule_id.astype(str)
    a_ = N.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'])
    f_ = F.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'])
    M = a_.merge(f_, on=['molecule_id', 'mkey'], suffixes=('_nb', '_f'))
    a, b = M.pop_nb.values.astype(float), M.pop_f.values.astype(float)
    na_a, na_b = np.isnan(a), np.isnan(b)
    eq = (na_a & na_b) | (~na_a & ~na_b & (np.abs(np.nan_to_num(a) - np.nan_to_num(b)) < 1e-3))
    win = M.e1_rank.notna().values
    gn = N.groupby('molecule_id')['pop'].apply(lambda x: int(x.notna().sum()))
    gf = F.groupby('molecule_id')['pop'].apply(lambda x: int(x.notna().sum()))
    # 上流の A の表の差 (手元の a_out と NB の A、同じ key の fz)
    L = pd.read_parquet(os.path.join(PR, 'p134/a_out', f'{l}.parquet'), columns=['molecule_id', 'key', 'fz'])
    L['molecule_id'] = L.molecule_id.astype(str)
    U = A[['molecule_id', 'key', 'fz']].merge(L, on=['molecule_id', 'key'], suffixes=('_nb', '_l'))
    out = dict(rows_nb=int(len(N)), rows_feat_r=int(len(F)), shared_rows=int(len(M)), shared_frac_nb=float(len(M) / max(len(N), 1)),
               match=float(eq.mean()), match_win_nb=float(eq[win].mean()) if win.any() else None,
               mismatch=dict(nb_na_f_val=int((na_a & ~na_b).sum()), nb_val_f_na=int((~na_a & na_b).sum()), both_val_differ=int((~na_a & ~na_b & ~eq).sum())),
               na_shared=dict(nb=float(na_a.mean()), feat_r=float(na_b.mean()), diff_pt=float(100 * (na_a.mean() - na_b.mean()))),
               na_all=dict(nb=float(N['pop'].isna().mean()), feat_r=float(F['pop'].isna().mean()), diff_pt=float(100 * (N['pop'].isna().mean() - F['pop'].isna().mean()))),
               mols_nopop=dict(nb=int((gn == 0).sum()), feat_r=int((gf == 0).sum()), mols_nb=int(len(gn)), mols_feat_r=int(len(gf))),
               upstream_A=dict(shared_key_rows=int(len(U)), fz_eq_1e4=float((np.abs(U.fz_nb - U.fz_l) < 1e-4).mean()) if len(U) else None))
    out['rule'] = dict(match_ge_099=out['match'] >= 0.99, na_diff_le_1pt_shared=abs(out['na_shared']['diff_pt']) <= 1.0,
                       na_diff_le_1pt_all=abs(out['na_all']['diff_pt']) <= 1.0, every_mol_has_pop=out['mols_nopop']['nb'] == 0)
    return out


def moved(sm, l):
    def lists(d):
        S = pd.read_csv(os.path.join(wk(d, l), 'submission.csv'))
        return {str(m): str(s).split(';') for m, s in zip(S.molecule_id, S.smiles.fillna(''))}
    a, b = lists(sm), lists(REF)
    ms = sorted(set(a) & set(b))
    return dict(mols=len(ms), top1_diff=sum(1 for m in ms if a[m][:1] != b[m][:1]), list_diff=sum(1 for m in ms if a[m] != b[m]),
                same_mol_set=set(a) == set(b))


def cell_secs(run_json):
    r = json.load(open(run_json))
    return {c['i']: c.get('secs') for c in r.get('cells', [])}


def main():
    sm = sys.argv[1]
    lanes = sorted(x for x in os.listdir(sm) if os.path.isfile(os.path.join(sm, x, 'run.json')) and x != 'fault')
    res = dict(prop='PROP-145', id='p145-smoke', stage='提出 NB の smoke の最後 (off の健全性・143 の smoke との identity・規則の nb_assert・動く分子)',
               smoke=sm, ref=REF, theta_off=TH, lanes={})
    for l in lanes:
        rec = {}
        try:
            rec['p145_health'] = json.load(open(os.path.join(wk(sm, l), 'p145_health.json')))
            rec['theta_on'] = json.load(open(os.path.join(wk(sm, l), 'p128_health.json'))).get('theta_on')
        except Exception as e:
            rec['p145_health'] = f'読めない {e!r}'[:200]
        rec['identity_vs_143'] = identity(sm, l)
        rec['moved_vs_143'] = moved(sm, l)
        if l.startswith('mm2a_'):
            rec['rule_nb_assert'] = rule_check(sm, l)
        s1, s0 = cell_secs(os.path.join(sm, l, 'run.json')), cell_secs(os.path.join(REF, l, 'run.json'))
        rec['secs_total'] = dict(p145=sum(v or 0 for v in s1.values()), p143=sum(v or 0 for v in s0.values()))
        res['lanes'][l] = rec
        print('[p145 smoke_final]', l, json.dumps({k: v for k, v in rec.items() if k != 'p145_health'}, default=str)[:1500], flush=True)
    rn = [r['rule_nb_assert']['rule'] for r in res['lanes'].values() if 'rule_nb_assert' in r]
    res['rule_nb_assert_all'] = {k: all(x[k] for x in rn) for k in rn[0]} if rn else None
    res['pass_'] = dict(identity_vs_143=all(r['identity_vs_143']['pass_'] for r in res['lanes'].values()),
                        health=all(isinstance(r['p145_health'], dict) and r['p145_health'].get('changed_rows', 0) > 0 for r in res['lanes'].values()),
                        theta=all(r.get('theta_on') == TH for r in res['lanes'].values()))
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'smoke_final.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p145 smoke_final]', json.dumps(res['pass_']), 'rule', json.dumps(res['rule_nb_assert_all']), flush=True)
    assert all(res['pass_'].values()), res['pass_']


if __name__ == '__main__':
    main()
