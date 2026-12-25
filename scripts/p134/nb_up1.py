"""PROP-134 段 2 (d) の後 (.venv・CPU 2): 守りの lane の n_B を up1 の PubChem の上位 50 で数え直し、a_out の n_B・A_a_inB を書き直す (司令の既定 11-08)。

n_U の式は p116_r0_score.derive と同じ: |e1 ∪ PubChem の上位 50 ∪ e2| (metric key)。e1・e2 は v5 の run の物のまま (p116/r0_per_mol)、
PubChem の上位 50 だけを up1 の表 (p134/feat117/<lane>.jsonl の pc_keys) に替える。sk → mk は v5 の pc_keys・pc_mk の対で引き、
対の無い sk はそのまま mk とする (pc_sk_mismatch は v5 で稀)。v5 の値は式で作り直して n_U と全分子一致を assert (配線の確かめ)。
書き直す前の a_out は p134/a_out_nU_v5/<lane>.parquet に残す。
出力: data/processed/p134/a_out/<lane>.parquet (書き直し)・p134/a_out_nU_up1.parquet (分子ごと)、experiments/evidence/p134-feat/nB_recount.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p134/nb_up1.py
"""
import json, os, shutil

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
P = os.path.join(PR, 'p134')
EVD = os.path.join(ROOT, 'experiments/evidence/p134-feat')
GUARD = ['mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172']


def lst(v):
    return [] if v is None or (isinstance(v, float) and np.isnan(v)) else list(v)


def ranks(a, br):
    rk = np.empty(len(a), np.int32)
    for s0, e0 in zip(br[:-1], br[1:]):
        o = np.argsort(-a[s0:e0], kind='stable'); rr = np.empty(e0 - s0, np.int32); rr[o] = np.arange(1, e0 - s0 + 1); rk[s0:e0] = rr
    return rk


def main():
    r = pd.read_parquet(os.path.join(PR, 'p116/r0_per_mol.parquet'))
    out, rows = {}, []
    bk = os.path.join(P, 'a_out_nU_v5'); os.makedirs(bk, exist_ok=True)
    for lane in GUARD:
        src = ['rest_0', 'rest_1', 'rest_2'] if lane == 'e180_rest1172' else [lane]
        s = r[r.lane.isin(src)].set_index('molecule_id')
        M = pd.read_json(os.path.join(P, 'feat117', f'{lane}.jsonl'), lines=True).set_index('molecule_id')
        assert set(M.index) <= set(s.index), (lane, '台帳に無い分子')
        nu = {}
        d = []
        for m, q in M.iterrows():
            o = s.loc[m]
            mp = {a: b for a, b in zip(lst(o.pc_keys), lst(o.pc_mk)) if b is not None}
            e1 = set(lst(o.e1_mk)) - {None}; e2 = set(lst(o.e2_mk)) - {None}
            assert len(e1 | (set(lst(o.pc_mk)) - {None}) | e2) == o.n_U, (lane, m, 'v5 の n_U を式で作り直せない')
            new = e1 | set(mp.get(k, k) for k in lst(q.pc_keys)) | e2
            assert len(lst(q.pc_keys)) <= 50
            nu[m] = len(new); d.append(len(new) - int(o.n_U))
            rows.append(dict(lane=lane, molecule_id=m, n_U_v5=int(o.n_U), n_U_up1=len(new)))
        d = np.array(d)
        fa = os.path.join(P, 'a_out', f'{lane}.parquet')
        A = pd.read_parquet(fa)
        if not os.path.exists(os.path.join(bk, f'{lane}.parquet')):
            shutil.copy(fa, os.path.join(bk, f'{lane}.parquet'))
        A0 = pd.read_parquet(os.path.join(bk, f'{lane}.parquet'))
        assert (A0.key.values == A.key.values).all()
        nb = A0.molecule_id.map(nu)
        assert nb.notna().all(), (lane, 'n_U_up1 の無い分子')
        br = np.r_[0, np.flatnonzero(A0.molecule_id.values[1:] != A0.molecule_id.values[:-1]) + 1, len(A0)]
        rk = ranks(A0.A_a.values, br)
        assert (rk == A0.A_a_rank.values).all(), (lane, '順位を作り直せない (分子の行が連続でない?)')
        A1 = A0.copy(); A1['n_B'] = nb.values.astype(A0.n_B.dtype); A1['A_a_inB'] = A1.A_a_rank.values <= A1.n_B.values
        A1.to_parquet(fa, index=False)

        def cov(X):
            mp_ = X.groupby('molecule_id').y.any(); pin = X[X.y.astype(bool) & X.A_a_inB].molecule_id.nunique()
            return float(pin / max(1, mp_.sum()))
        out[lane] = dict(n=len(nu), dnU_mean=float(d.mean()), dnU_absmean=float(np.abs(d).mean()), dnU_min=int(d.min()), dnU_max=int(d.max()),
                         frac_changed=float((d != 0).mean()), n_B_med_v5=float(A0.groupby('molecule_id').n_B.first().median()),
                         n_B_med_up1=float(A1.groupby('molecule_id').n_B.first().median()), cover_v5nU=cov(A0), cover_up1nU=cov(A1),
                         inB_rows_changed=int((A0.A_a_inB.values != A1.A_a_inB.values).sum()))
        print(lane, out[lane], flush=True)
    pd.DataFrame(rows).to_parquet(os.path.join(P, 'a_out_nU_up1.parquet'), index=False)
    json.dump(out, open(os.path.join(EVD, 'nB_recount.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
