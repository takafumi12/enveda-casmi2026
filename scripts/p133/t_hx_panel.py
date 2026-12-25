"""PROP-133 段 0 (a): HOLDX の試す問いの panel (test・truth・meta) を計画から作る (CPU、数分。ev1_panel.py の型)。

入力: data/processed/p133/hx/plan_r.parquet (r_plan_reach.py、正解が候補源に居ない C2b を外した計画)・c1_readd.parquet (s_c1_readd.py)
規則 (値の前に固定): C1 (c1q・c1s・e180c1) は戻す参照が 0 本の問いを外す (C1 の模擬にならない)。他は計画のまま。
  molecule_id = qid、spectrum_id = train の行 (計画の rows、行の順)。正解の SMILES = roles_v2 の structs.smiles_orig、
  正解の key は casmi.metric の key で付け直して structs.key と一致を assert (正典 §2.4)。
  meta = qid・group_id・key・kind・side・layer・hide (h / h_c1)・library・ctx・source・readd_rows・copy_rows・struct_rows (構造の全行)。
assert: 問いの行の spectrum の peak 数 > 0 / 構造ごとの側の問いの行は excl == 'struct'・問いだけの側は query か copy (K-prov (a) の再掲) /
  C1 の戻す行は問いの行・写しと交わらない
出力: data/processed/p133/hx/panel/{test,truth,meta}.parquet (git 外)・experiments/evidence/p133-s0/panel.json (数と sha)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/t_hx_panel.py
"""
import hashlib, json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
import casmi.roles as CR  # noqa: E402
from casmi import metric  # noqa: E402
import ev1_panel as EP  # noqa: E402  (read_rows・COLS は EV1 と同じ)

PR = EP.PR
RESEL = os.environ.get('P133_RESEL') == '1'   # q_hx_plan.py の RESEL と同じ (p133/hx2・p133-s0/resel)
HX = os.path.join(PR, 'p133/hx2' if RESEL else 'p133/hx'); OUT = os.path.join(HX, 'panel'); RV = str(CR.RV)
EV = os.path.join(ROOT, 'experiments/evidence/p133-s0' + ('/resel' if RESEL else ''))


def main():
    assert metric.rdkit_version_ok() and CR.ROLES_VERSION == 'roles_v2'
    P = pd.read_parquet(os.path.join(HX, 'plan_r.parquet'))
    assert RESEL or len(P) == 10495, len(P)
    C = pd.read_parquet(os.path.join(HX, 'c1_readd.parquet'))[['qid', 'readd_rows', 'copy_rows', 'n_readd']]
    P = P.merge(C, on='qid', how='left')
    c1 = P.hide == 'h_c1'
    assert P.n_readd[c1].notna().all() and P.n_readd[~c1].isna().all()
    drop = c1 & (P.n_readd == 0)
    n_drop = P.kind[drop].value_counts().to_dict()
    P = P[~drop].reset_index(drop=True)
    P['readd_rows'] = [list(map(int, r)) if isinstance(r, (list, np.ndarray)) else [] for r in P.readd_rows]
    P['copy_rows'] = [list(map(int, r)) if isinstance(r, (list, np.ndarray)) else [] for r in P.copy_rows]
    sp = pd.read_parquet(os.path.join(RV, 'spectra.parquet'), columns=['row', 'group_id', 'excl'])
    assert (sp.row.values == np.arange(len(sp))).all()
    ex = sp.excl.values; srow = sp.groupby('group_id').indices
    S = pd.read_parquet(os.path.join(RV, 'structs.parquet'), columns=['group_id', 'key', 'smiles_orig'])
    S = S.drop_duplicates('group_id').set_index('group_id')
    for x in P.itertuples():
        r = np.asarray(x.rows, np.int64)
        if x.side == 'struct':
            assert (ex[r] == 'struct').all(), x.qid
        else:
            assert np.isin(ex[r], ['query', 'copy']).all(), x.qid
        if x.hide == 'h_c1':
            assert not (set(x.readd_rows) & (set(x.copy_rows) | set(r.tolist()))), x.qid
    P['struct_rows'] = [[int(v) for v in srow[g]] for g in P.group_id]
    pk = pd.DataFrame([(q, int(v)) for q, rr in zip(P.qid, P.rows) for v in rr], columns=['molecule_id', 'row'])
    df = EP.read_rows(pk.row.values)
    t = pk.merge(df[EP.COLS], left_on='row', right_index=True, how='left').rename(columns={'row': 'spectrum_id'})
    assert t.ms2_mzs.notna().all() and (t.ms2_mzs.map(len) > 0).all()
    t['spectrum_id'] = t.spectrum_id.astype('uint32')
    smi = S.smiles_orig.reindex(P.group_id).values
    k2 = [metric.metric_key(s) for s in smi]
    bad = [(q, a, b) for q, a, b in zip(P.qid, k2, P.key) if a != b]
    assert not bad, bad[:5]
    truth = pd.DataFrame(dict(molecule_id=P.qid.astype(str), smiles=smi, key=P.key.astype(str)))
    meta = P[['qid', 'group_id', 'key', 'kind', 'side', 'layer', 'hide', 'library', 'ctx', 'source', 'readd_rows', 'copy_rows', 'struct_rows']]
    os.makedirs(OUT, exist_ok=True)
    t.to_parquet(os.path.join(OUT, 'test.parquet'), index=False)
    truth.to_parquet(os.path.join(OUT, 'truth.parquet'), index=False)
    meta.rename(columns={'qid': 'molecule_id'}).to_parquet(os.path.join(OUT, 'meta.parquet'), index=False)
    sha = {f: hashlib.sha256(open(os.path.join(OUT, f), 'rb').read()).hexdigest()[:16] for f in ('test.parquet', 'truth.parquet', 'meta.parquet')}
    nq = t.groupby('molecule_id').size()
    rep = dict(n_q=int(len(P)), n_spec=int(len(t)), dropped_c1_zero_readd=n_drop, by_kind=P.kind.value_counts().to_dict(),
               spec_per_q=dict(q50=float(nq.median()), max=int(nq.max())), frac_mh=float((t.adduct == '[M+H]+').mean()),
               e180_pair_both=int(len(set(P.group_id[P.kind == 'e180c1']) & set(P.group_id[P.kind == 'e180c2b']))), sha=sha)
    json.dump(rep, open(os.path.join(EV, 'panel.json'), 'w'), ensure_ascii=False, indent=1)
    print('[p133 panel]', json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
