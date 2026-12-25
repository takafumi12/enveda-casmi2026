"""PROP-134 段 0 (.venv_fwd、CPU): tasks.parquet の問いの spectrum が MassSpecGym 1.5 の train ∪ val (GL/ICE の学習) に写しで入っているか。
判定は scripts/p134/audit_b_msg.py の one() のまま (同じ構造 ∪ |Δ前駆体| <= 0.01 の MSG の spectrum に R95 = copy_pk ∪ score >= 0.95)。
出力 (git 外): data/processed/p134/roles_work/msg.parquet (pool・group_id ごと: n_q・hit_tv (問いのどれかが写し)・hit_any)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p134/roles_msg.py
"""
import os, sys
os.environ['NUMBA_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import audit_b_msg as M
from audit_b_r95 import read_train_rows
WK = os.path.join(M.PR, 'p134/roles_work')


def main():
    M.W['c'] = M.SearchCfg()
    M.load_msg()
    T = pd.read_parquet(os.path.join(WK, 'tasks.parquet'))
    N = pd.read_parquet(os.path.join(WK, 'nodes.parquet'), columns=['group_id', 'key']).drop_duplicates('group_id')
    k = dict(zip(N.group_id, N.key))
    E = T.explode('qrows'); E['row'] = E.qrows.astype(np.int64)
    rows = np.unique(E.row.values)
    sp = read_train_rows(rows)
    meta = pd.read_parquet(os.path.join(M.PR, 'train_meta.parquet'), columns=['row', 'precursor_mz', 'ionization_mode']).set_index('row')
    tasks = [(int(r), k[g], sp.at[r, 'ms2_mzs'], sp.at[r, 'ms2_normalized_intensities'], float(meta.precursor_mz.at[r]),
              1 if meta.ionization_mode.at[r] == 'positive' else -1) for r, g in zip(E.row, E.group_id)]
    # 同じ行は 1 回だけ (構造が同じなので結果も同じ)
    seen = {}
    for t in tasks:
        seen.setdefault(t[0], t)
    M.log('query rows', len(seen))
    with mp.get_context('fork').Pool(M.NW) as P:
        res = P.map(M.one, list(seen.values()), chunksize=64)
    R = pd.DataFrame(res, columns=['row', 'n_cand', 'max_sc', 'hit_any', 'hit_tv', 'hit99_any', 'hit99_tv', 'cpk_any'])
    E = E.merge(R[['row', 'hit_any', 'hit_tv']], on='row', how='left', validate='m:1')
    assert E.hit_tv.notna().all()
    D = E.groupby(['pool', 'group_id']).agg(n_q=('row', 'size'), hit_tv=('hit_tv', 'any'), hit_any=('hit_any', 'any')).reset_index()
    D.to_parquet(os.path.join(WK, 'msg.parquet'), index=False)
    M.log('done', D.groupby('pool').hit_tv.sum().astype(int).to_dict())


if __name__ == '__main__':
    main()
