"""PROP-140 考察 (考察レビュー 1 巡目 m12・m14〜m16、記述、.venv、CPU 数秒)。判定 (p140-s1 = tie) は替えない。

  m12: 実測の val の hardneg_top1 (Q_ps − Q_up1) を view ごと (single / merged) × seed × 40k・80k で並べる (ckpt の json の hist)
  m14: 守りなしの C の C2a・C2b の遠い / 近い帯 (ev1_s1.parquet の F_off − base_off、帯は farband の tc_up < CUT)
  m15: merged の網が壊れていないか = merged の val の hardneg_top1 を Q_up1 の merged と比べる (m12 と同じ表、z の view ごとの窓は GPU が要るので出さない)
  m16: FP 単独 (g02_80k の d_out) と C (守りつき・なし) の差を、問いの付加イオン ([M+H]+ だけ / 他を含む) と装置 (timsTOF だけ / 他を含む) で分ける
→ experiments/evidence/p140-s1/minor_m12_16.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p140/minor_m12_16.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi import farband as FB  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EVP = os.path.join(ROOT, 'experiments/evidence/p140-s1/minor_m12_16.json')


def cl_se(v, cl, nb=2000, seed=0):
    v = np.asarray(v, float); u, inv = np.unique(np.asarray(cl), return_inverse=True)
    s_ = np.bincount(inv, weights=v, minlength=len(u)); n_ = np.bincount(inv, minlength=len(u)).astype(float)
    b = np.random.default_rng(seed).integers(0, len(u), size=(nb, len(u)))
    return float((s_[b].sum(1) / n_[b].sum(1)).std(ddof=1))


def main():
    rep = dict(prop='PROP-140', id='p140-b5 (考察レビュー m12・m14〜m16 の記述)')
    # ---- m12・m15
    V = {}
    for view in ('single', 'merged'):
        for s in (7, 17):
            a = {h['step']: h['val_hardneg_top1'] for h in json.load(open(os.path.join(PR, f'p140/q_ps_up1/fp_{view}_all_q_ps_up1_s{s}.json')))['hist']}
            b = {h['step']: h['val_hardneg_top1'] for h in json.load(open(os.path.join(PR, f'p134/q_up1/fp_{view}_all_q_up1_s{s}.json')))['hist']}
            assert 40000 in a and 80000 in a and 40000 in b and 80000 in b, (view, s)
            V[f'{view}_s{s}'] = {st: dict(q_ps=round(a[st], 4), q_up1=round(b[st], 4), d=round(a[st] - b[st], 4)) for st in (40000, 80000)}
    for view in ('single', 'merged'):
        for st in (40000, 80000):
            V[f'{view}_mean_{st}'] = round(float(np.mean([V[f'{view}_s{s}'][st]['d'] for s in (7, 17)])), 4)
    V['all4_mean'] = {st: round(float(np.mean([V[f'{v}_s{s}'][st]['d'] for v in ('single', 'merged') for s in (7, 17)])), 4) for st in (40000, 80000)}
    rep['m12_val_hardneg_top1'] = V
    # ---- m14
    E = pd.read_parquet(os.path.join(PR, 'p140/s1/ev1_s1.parquet'))
    tc = FB.load_tc()
    E = E.set_index('molecule_id').join(tc[['tc_up', 'cl']], how='left')
    assert E.tc_up.notna().all() and len(E) == 1571
    E['far'] = E.tc_up < FB.CUT
    m14 = {}
    for L in ('C1', 'C2a', 'C2b'):
        for band, f in (('far', True), ('near', False)):
            q = E[(E.layer == L) & (E.far == f)]
            m14[f'{L}_{band}'] = dict(n=int(len(q)), off=round(float((q.F_off - q.base_off).mean()), 5), off_se=round(cl_se(q.F_off - q.base_off, q.cl), 5),
                                      on=round(float((q.F - q.base).mean()), 5))
    rep['m14_c_by_band'] = m14
    # ---- m16
    te = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet'), columns=['molecule_id', 'adduct', 'instrument_type'])
    te['molecule_id'] = te.molecule_id.astype(str)
    g = te.groupby('molecule_id').agg(mh_only=('adduct', lambda s: bool((s == '[M+H]+').all())),
                                      tims_only=('instrument_type', lambda s: bool(s.astype(str).str.contains('tims', case=False).all())))
    G2 = pd.read_parquet(os.path.join(PR, 'p140/g02/g02_arms_per_mol_s1_80k.parquet')).set_index('molecule_id')
    X = E.join(g, how='left').join(G2[['d_out']], how='left')
    assert X.mh_only.notna().all() and X.d_out.notna().all(), (int(X.mh_only.isna().sum()), int(X.d_out.isna().sum()))
    m16 = {}
    for key in ('mh_only', 'tims_only'):
        for L in ('C1', 'C2a', 'C2b'):
            for val in (True, False):
                q = X[(X.layer == L) & (X[key] == val)]
                if len(q) < 5:
                    m16[f'{key}={val}|{L}'] = dict(n=int(len(q))); continue
                m16[f'{key}={val}|{L}'] = dict(n=int(len(q)), fp_alone=round(float(q.d_out.mean()), 4), fp_se=round(cl_se(q.d_out, q.cl), 4),
                                               c_on=round(float((q.F - q.base).mean()), 5), c_off=round(float((q.F_off - q.base_off).mean()), 5),
                                               c_off_se=round(cl_se(q.F_off - q.base_off, q.cl), 5))
    rep['m16_by_adduct_instrument'] = m16
    rep['m16_note'] = 'mh_only = 問いの spectrum が全部 [M+H]+、tims_only = instrument_type が全部 timsTOF を含む。fp_alone = FP 単独 80k の PS の外の窓の d'
    json.dump(rep, open(EVP, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
