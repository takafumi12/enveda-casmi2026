"""PROP-134 段 0 (.venv_fwd、CPU): roles.py --stage struct の tasks.parquet の問いの単位ごとに、写しの行と写しでない参照の数を出す。
写し (p134-rule query_holdout_unit) = 自分の構造の行のうち問いでない行で
  (a) 窓の内・同じ極性で R95 (p122_k1.peak_frac の両向き >= 0.90 ∧ |Δ前駆体| <= 0.01、または spectra.search kind 0 の score >= 0.95)
  (b) 問いの library の中で問いのどれかの行と同じ測定 (adduct・極性・装置・前駆体 m/z 小数 2 桁、CE を含めない)
  (c) 同じ極性で |Δ前駆体| が 1.007 ± 0.01 Da かつ peak の一致 (両向き) >= 0.90 (印の行の表記ずれの対、R10)
写しでない参照 = 窓の内・同じ極性の候補 (audit_b_r95.r95_one と同じ集め方) のうち (a)(b) でない行 (他の library ∪ 同じ library の別の測定)
関数・閾値・Library は scripts/p134/audit_b_r95.py と同じ (setup を読み込む)。
出力 (git 外): data/processed/p134/roles_work/r95.parquet (pool・group_id ごと: n_q・n_nc_other・n_nc_same・copy_rows・n_pair1007)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p134/roles_r95.py
"""
import os, sys, json, time
os.environ['NUMBA_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import audit_b_r95 as A
from audit_b_r95 import W, K1, spmod, chem
PR = A.PR; WK = os.path.join(PR, 'p134/roles_work')


def one(task):
    pool, gid, qrows = task
    L, c = W['L'], W['c']; libc = L.lib; modes = L.mode; tm = W['tm']
    qrows = np.asarray(sorted(set(int(x) for x in qrows)), np.int64)
    own = set(W['lib_key'][W['grows'][gid].values].tolist())
    rows = np.unique(np.concatenate([W['rows_of'][k] for k in own if k in W['rows_of']] or [np.zeros(0, np.int64)]))
    rows = rows[~np.isin(rows, qrows)]
    qlibs = set(libc[qrows].tolist()); qmodes = set(modes[qrows].tolist()); qms = set(W['meas_strict'][qrows].tolist())
    same_meas = np.isin(libc[rows], list(qlibs)) & np.isin(W['meas_strict'][rows], list(qms))
    o = dict(pool=pool, group_id=int(gid), n_q=len(qrows), n_own_rows=len(rows))
    prec = tm.precursor_mz.values
    # (c) 1.007 Da の対 (窓に関係なく、同じ極性)
    pair = np.zeros(len(rows), bool)
    for q in qrows:
        d = np.abs(np.abs(prec[rows].astype(float) - float(prec[q])) - 1.007) <= 0.01
        d &= modes[rows] == modes[q]
        if d.any():
            qraw = np.sort(np.asarray(L.mz[L.off[q]:L.off[q + 1]], np.float64))
            for j in np.where(d & ~pair)[0]:
                rw = rows[j]; rm = np.sort(np.asarray(L.mz[L.off[rw]:L.off[rw + 1]], np.float64))
                if min(K1.peak_frac(qraw, rm), K1.peak_frac(rm, qraw)) >= 0.90:
                    pair[j] = True
    keep = np.isin(modes[rows], list(qmodes))
    cand = rows[keep]
    nms_ = chem.neutral_mass(prec[qrows].astype(np.float64), tm.adduct.values[qrows]); nms_ = nms_[np.isfinite(nms_)]
    r95_rows = np.zeros(0, np.int64); nc_other = nc_same = 0; libs_nc = 0
    if len(nms_):
        tgt = float(np.median(nms_)); tol = tgt * c.ppm_win * 1e-6
        cand = cand[np.abs(L.smass[cand] - tgt) <= tol]
        sc = np.zeros(len(cand), np.float32); cpk = np.zeros(len(cand), bool)
        for q in qrows:
            mz, it = W['qsp'][int(q)]
            mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
            mm = modes[cand] == modes[q]
            if not mm.any():
                continue
            cc = cand[mm]; qm, qp = L.prep(mz, it, c)
            if len(qm):
                s_ = spmod.search(qm, qp, cc, L.off, L.mz, L.it, c.tol, c.ppm_tol, c.floor, c.topk, c.power, c.ent_weight, 0)
                sc[mm] = np.maximum(sc[mm], s_)
            qraw = np.sort(mz); qprec = float(prec[q])
            for j, rw in zip(np.where(mm)[0], cc):
                if cpk[j]:
                    continue
                rm = np.sort(np.asarray(L.mz[L.off[rw]:L.off[rw + 1]], np.float64))
                if min(K1.peak_frac(qraw, rm), K1.peak_frac(rm, qraw)) >= 0.90 and abs(qprec - float(L.prec[rw])) <= 0.01:
                    cpk[j] = True
        r95 = cpk | (sc >= 0.95)
        r95_rows = cand[r95]
        sm_c = np.isin(libc[cand], list(qlibs))
        smeas_c = sm_c & np.isin(W['meas_strict'][cand], list(qms))
        nc = ~r95 & ~smeas_c
        nc_other = int((nc & ~sm_c).sum()); nc_same = int((nc & sm_c).sum())
        libs_nc = int(len(set(libc[cand[nc]].tolist())))
    copy = np.unique(np.concatenate([r95_rows, rows[same_meas], rows[pair]]))
    o.update(no_nm=not len(nms_), n_nc_other=nc_other, n_nc_same=nc_same, nc_libs=libs_nc, n_r95=int(len(r95_rows)),
             n_same_meas=int(same_meas.sum()), n_pair1007=int(pair.sum()), n_pair1007_only=int((pair & ~same_meas & ~np.isin(rows, r95_rows)).sum()),
             copy_rows=[int(x) for x in copy], qrows=[int(x) for x in qrows])
    return o


def main():
    A.setup()
    T = pd.read_parquet(os.path.join(WK, 'tasks.parquet'))
    allq = np.unique(np.concatenate([np.asarray(q, np.int64) for q in T.qrows]))
    sp = A.read_train_rows(allq)
    W['qsp'] = {int(r): (a, b) for r, a, b in zip(sp.index, sp.ms2_mzs, sp.ms2_normalized_intensities)}
    A.log('tasks', len(T), 'query rows', len(allq))
    tasks = list(zip(T.pool, T.group_id.astype(int), T.qrows))
    with mp.get_context('fork').Pool(A.NW) as P:
        res = P.map(one, tasks, chunksize=8)
    D = pd.DataFrame(res)
    D.to_parquet(os.path.join(WK, 'r95.parquet'), index=False)
    s = D.groupby('pool').agg(n=('group_id', 'size'), kept=('n_nc_other', lambda x: 0), pair=('n_pair1007_only', 'sum'))
    s['kept'] = D.assign(k=(D.n_nc_other + D.n_nc_same) > 0).groupby('pool').k.sum()
    A.log('done', json.dumps(s.astype(int).to_dict()))


if __name__ == '__main__':
    main()
