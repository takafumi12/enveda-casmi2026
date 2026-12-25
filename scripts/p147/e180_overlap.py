"""PROP-147 段 2 の前の確かめ (引き継ぎの要確認 2): B1e − B1 の E180 の守りの組 +0.009 は、学習の問いの正解の構造が
E180 の評価の組 (p048 tasks_meta の panel E180、1,572 分子) と重なるリークか。

一致は casmi.metric.metric_key (stereo 除去 → tautomer canonical → IK14) で、両側の SMILES から付け直す (保存の key 列を使わない)。
数えるもの:
  (1) hx の panel の kind ごと・B1 / B1e / B1all の学習の問い (fit_b.arm_def) の正解の構造と E180 の重なり (構造・E180 の分子・学習の問い)
  (2) E180 の兄弟なし 1,025 / 兄弟あり 547 に分けた重なり
  (3) 基準の H (A の学習) と段 3 の rm の panel (kind・e_side ごと) の重なり (段 3 の e の側に響くか)
出力: experiments/evidence/p147-s2/e180_overlap.json
usage: PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/e180_overlap.py
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import pandas as pd  # noqa: E402
import fit_b as FB  # noqa: E402
from casmi import metric  # noqa: E402

MAIN = FB.MAIN
PRD = os.path.join(MAIN, 'processed')
OUT = os.path.join(ROOT, 'experiments/evidence/p147-s2/e180_overlap.json')
T0 = time.time()


def log(*a):
    print(f'[p147 e180_overlap {time.time()-T0:.0f}s]', *a, flush=True)


_KC = {}


def mk(s):
    if s not in _KC:
        _KC[s] = metric.metric_key(str(s))
    return _KC[s]


def main():
    assert metric.rdkit_version_ok()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tm = pd.read_parquet(os.path.join(PRD, 'p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(PRD, 'p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k')
    assert len(tm) == 1572 and tm.molecule_id.nunique() == 1572
    tm['mk'] = tm.tsmi.map(mk)
    assert tm.mk.notna().all(), 'E180 の正解の key が付かない'
    tm['sib'] = tm.tc_max >= 0.7
    assert (~tm.sib).sum() == 1025
    E = set(tm.mk); En = set(tm.mk[~tm.sib]); Es = set(tm.mk[tm.sib])
    log('E180', len(tm), '構造', len(E))

    # hx の panel の正解 (molecule_id ごとに 1 つ以上の key)
    tr = pd.read_parquet(os.path.join(FB.HXP, 'truth.parquet')); tr['molecule_id'] = tr.molecule_id.astype(str)
    tr['mk'] = tr.smiles.map(mk)
    assert tr.mk.notna().all()
    meta = pd.read_parquet(os.path.join(FB.HXP, 'meta.parquet'), columns=['molecule_id', 'kind', 'library', 'source'])
    meta['molecule_id'] = meta.molecule_id.astype(str)
    hx = tr.merge(meta, on='molecule_id', how='left')
    assert hx.kind.notna().all()
    agree = float((tr.mk == tr.key).mean())

    def ov(keys_by_mol):
        """keys_by_mol: DataFrame (molecule_id, mk)。学習側の分子と構造で E180 と当たる数"""
        hit = keys_by_mol[keys_by_mol.mk.isin(E)]
        return dict(n_mol=int(keys_by_mol.molecule_id.nunique()), n_struct=int(keys_by_mol.mk.nunique()),
                    mol_hit=int(hit.molecule_id.nunique()), struct_hit=int(hit.mk.nunique()),
                    e180_mol_hit=int(tm.mk.isin(set(hit.mk)).sum()),
                    e180_nosib_mol_hit=int((tm.mk.isin(set(hit.mk)) & ~tm.sib).sum()),
                    e180_sib_mol_hit=int((tm.mk.isin(set(hit.mk)) & tm.sib).sum()))

    rep = dict(prop='PROP-147', id='p147-s2 (前の確かめ、要確認 2)', key='casmi.metric.metric_key (両側の SMILES から付け直し)',
               e180=dict(n_mol=1572, n_struct=len(E), nosib=1025, sib=547),
               hx_key_col_agree=agree, hx_by_kind={}, arms={}, H=None, rm=None)
    for k, g in hx.groupby('kind'):
        rep['hx_by_kind'][k] = ov(g[['molecule_id', 'mk']])
    # 腕の学習の問い (fit_b.arm_def の qid → molecule_id)
    U = pd.read_parquet(FB.P133T, columns=['qid', 'molecule_id', 'kind']).drop_duplicates('qid')
    U['molecule_id'] = U.molecule_id.astype(str)
    for st in ('B1', 'B1e', 'B1all'):
        q, _, _ = FB.arm_def(st)
        mids = set(U[U.qid.isin(q)].molecule_id)
        g = hx[hx.molecule_id.isin(mids)]
        assert g.molecule_id.nunique() == len(mids), (st, g.molecule_id.nunique(), len(mids))
        r = ov(g[['molecule_id', 'mk']])
        r['by_kind_mol_hit'] = g[g.mk.isin(E)].drop_duplicates('molecule_id').kind.value_counts().to_dict()
        r['n_q'] = len(q)
        r['q_hit'] = int(U[U.qid.isin(q) & U.molecule_id.isin(set(g.molecule_id[g.mk.isin(E)]))].qid.nunique())
        rep['arms'][st] = r
    e_only = set(hx[hx.molecule_id.isin(set(U[U.qid.isin(FB.arm_def('B1e')[0] - FB.arm_def('B1')[0])].molecule_id))].mk)
    rep['arms']['B1e_minus_B1_struct_hit'] = len(e_only & E)
    rep['arms']['B1e_minus_B1_e180_mol_hit'] = int(tm.mk.isin(e_only).sum())
    rep['arms']['B1e_minus_B1_e180_nosib_mol_hit'] = int((tm.mk.isin(e_only) & ~tm.sib).sum())
    # 基準の H
    th = pd.read_parquet(os.path.join(PRD, 'p096/panels/h/truth.parquet'), columns=['molecule_id', 'smiles'])
    th['molecule_id'] = th.molecule_id.astype(str); th['mk'] = th.smiles.map(mk)
    assert th.mk.notna().all()
    rep['H'] = ov(th[['molecule_id', 'mk']])
    # 段 3 の rm
    rp = os.path.join(PRD, 'p147/rm/panel')
    rt = pd.read_parquet(os.path.join(rp, 'truth.parquet')); rt['molecule_id'] = rt.molecule_id.astype(str)
    rt['mk'] = rt.smiles.map(mk); assert rt.mk.notna().all()
    rmeta = pd.read_parquet(os.path.join(rp, 'meta.parquet'), columns=['molecule_id', 'kind', 'e_side'])
    rmeta['molecule_id'] = rmeta.molecule_id.astype(str)
    rr = rt.merge(rmeta, on='molecule_id', how='left'); assert rr.kind.notna().all()
    rep['rm'] = dict(all=ov(rr[['molecule_id', 'mk']]),
                     by_kind={k: ov(g[['molecule_id', 'mk']]) for k, g in rr.groupby('kind')},
                     e_side={str(k): ov(g[['molecule_id', 'mk']]) for k, g in rr.groupby('e_side')})
    json.dump(rep, open(OUT, 'w'), indent=1, ensure_ascii=False)
    log('hx', {k: (v['mol_hit'], v['struct_hit'], v['e180_mol_hit']) for k, v in rep['hx_by_kind'].items()})
    log('arms', {k: (v['mol_hit'], v['e180_mol_hit'], v['e180_nosib_mol_hit']) if isinstance(v, dict) else v for k, v in rep['arms'].items()})
    log('H', rep['H']); log('rm', rep['rm']['all'], {k: v['e180_mol_hit'] for k, v in rep['rm']['by_kind'].items()})
    log('書いた', OUT)


def tc_near():
    """近い構造の重なり (記述): E180 の各分子の正解と、B1・B1e で足した hx の問いの正解の ECFP4 Tc の最大。≥ 0.85 (roles.TC_SIB) と ≥ 0.7 の数"""
    import numpy as np
    from rdkit import DataStructs
    from casmi import roles
    rep = json.load(open(OUT))
    tm = pd.read_parquet(os.path.join(PRD, 'p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(PRD, 'p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k'); assert len(tm) == 1572
    nos = (tm.tc_max < 0.7).values
    tr = pd.read_parquet(os.path.join(FB.HXP, 'truth.parquet')); tr['molecule_id'] = tr.molecule_id.astype(str)
    U = pd.read_parquet(FB.P133T, columns=['qid', 'molecule_id']).drop_duplicates('qid'); U['molecule_id'] = U.molecule_id.astype(str)
    qb1, qb1e = FB.arm_def('B1')[0], FB.arm_def('B1e')[0]
    fe = roles._fps(tm.tsmi.astype(str).tolist())
    out = {}
    for nm, q in (('B1', qb1), ('B1e_minus_B1', qb1e - qb1)):
        sm = tr[tr.molecule_id.isin(set(U[U.qid.isin(q)].molecule_id))].drop_duplicates('key').smiles.astype(str).tolist()
        fr = roles._fps(sm)
        mx = np.array([max(DataStructs.BulkTanimotoSimilarity(f, fr), default=0.0) for f in fe])
        out[nm] = dict(n_struct=len(sm), e180_ge085=int((mx >= roles.TC_SIB).sum()), e180_ge07=int((mx >= 0.7).sum()),
                       e180_nosib_ge085=int(((mx >= roles.TC_SIB) & nos).sum()), e180_nosib_ge07=int(((mx >= 0.7) & nos).sum()),
                       tc_max_q50_90_99=[float(x) for x in np.quantile(mx, [.5, .9, .99])])
        log('tc', nm, out[nm])
    rep['tc_near'] = out
    json.dump(rep, open(OUT, 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    tc_near() if '--tc' in sys.argv else main()
