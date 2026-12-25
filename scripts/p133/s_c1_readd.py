"""PROP-133 段 0: C1 の試す問い (c1q・c1s・e180c1) の写しと戻す参照 (h_c1 の器) を決める (.venv_fwd、CPU 8、数分)。

規則 (論点 3・h_c1 の器、値の前に固定):
  写し = roles_r95.one と同じ関数・閾値 (R95 ∪ 問いの library の同じ測定 ∪ 1.007 Da の対)。
    c1q・c1s は roles_work/r95.parquet (pool holdx) の copy_rows (roles の問いの単位の全 qrows で決めた物 = K6・選別 s_lib と同じ)。
    e180c1 は r95 に無いので、計画の問いの行 (enveda-180 の単位) で roles_r95.one を呼ぶ。
  戻す参照 (readd) = 構造の key の library の行のうち、問いの library の外・問いと同じ極性・library の窓 (問いの中性質量の中央値 ± ppm_win)・
    写しでも問いの行でもない行。cap なし (論点 3)。h_c1 の器はこの行だけを library に戻し、問いの library は丸ごと隠す。
  戻す参照が 0 本の C1 の問いは C1 の模擬にならない → 計画から外す (司令の判断 (1) と同じ考え方: 特徴の段で必ず落ちる問いに GPU を使わない)。
  assert: c1q の戻す行は spectra.excl == '' (問いだけの側は構造の行を前段が学んでよい)、c1s・e180c1 の戻す行は excl == 'struct'。
    c1q・c1s の戻す本数 > 0 (選別で n_nc_other > 0 を確かめた構造)。
出力: data/processed/p133/hx/c1_readd.parquet (qid・copy_rows・readd_rows・n_nc_other)・experiments/evidence/p133-s0/c1_readd.json
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p133/s_c1_readd.py
"""
import json, os, sys

os.environ['NUMBA_NUM_THREADS'] = '1'
import multiprocessing as mp

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
import audit_b_r95 as A  # noqa: E402  (sys.path に v3 の casmi が入る: chem.neutral_mass は v3 の物)
import roles_r95 as R95  # noqa: E402
from audit_b_r95 import W, chem  # noqa: E402

PR = A.PR
RESEL = os.environ.get('P133_RESEL') == '1'   # q_hx_plan.py の RESEL と同じ (p133/hx2・p133-s0/resel)
HX = os.path.join(PR, 'p133/hx2' if RESEL else 'p133/hx'); RV = os.path.join(PR, 'splits/roles_v2')
EV = os.path.join(ROOT, 'experiments/evidence/p133-s0' + ('/resel' if RESEL else ''))
C1K = ('c1q', 'c1s', 'e180c1')


def readd(task):
    qid, kind, gid, rows, copy = task
    L, c = W['L'], W['c']; libc = L.lib; modes = L.mode; tm = W['tm']
    rows = np.asarray(rows, np.int64)
    out = dict(qid=qid)
    if kind == 'e180c1':
        o = R95.one(('e180', gid, rows))
        copy = o['copy_rows']; out['n_nc_other'] = int(o['n_nc_other']); out['n_nc_same'] = int(o['n_nc_same'])
    own = set(W['lib_key'][W['grows'][gid].values].tolist())
    allr = np.unique(np.concatenate([W['rows_of'][k] for k in own if k in W['rows_of']] or [np.zeros(0, np.int64)]))
    qlibs = set(libc[rows].tolist()); qmodes = set(modes[rows].tolist())
    nms = chem.neutral_mass(tm.precursor_mz.values[rows].astype(np.float64), tm.adduct.values[rows]); nms = nms[np.isfinite(nms)]
    if not len(nms):
        out.update(copy_rows=[int(x) for x in copy], readd_rows=[], no_nm=True); return out
    tgt = float(np.median(nms)); tol = tgt * c.ppm_win * 1e-6
    m = (~np.isin(libc[allr], list(qlibs))) & np.isin(modes[allr], list(qmodes)) & (np.abs(L.smass[allr] - tgt) <= tol)
    m &= ~np.isin(allr, np.asarray(list(copy), np.int64)) & ~np.isin(allr, rows)
    out.update(copy_rows=[int(x) for x in copy], readd_rows=[int(x) for x in allr[m]], no_nm=False, n_own_keys=len(own))
    return out


def main():
    A.setup()
    P = pd.read_parquet(os.path.join(HX, 'plan_r.parquet'))
    C = P[P.kind.isin(C1K)].copy()
    r95 = pd.read_parquet(os.path.join(PR, 'p134/roles_work/r95.parquet'))
    rh = r95[r95.pool == 'holdx'].drop_duplicates('group_id').set_index('group_id')
    allq = np.unique(np.concatenate([np.asarray(r, np.int64) for r in C.rows[C.kind == 'e180c1']]))
    sp = A.read_train_rows(allq)
    W['qsp'] = {int(r): (a, b) for r, a, b in zip(sp.index, sp.ms2_mzs, sp.ms2_normalized_intensities)}
    tasks = []
    for x in C.itertuples():
        cp = list(rh.copy_rows[x.group_id]) if x.kind in ('c1q', 'c1s') else []
        tasks.append((x.qid, x.kind, int(x.group_id), list(x.rows), cp))
    with mp.get_context('fork').Pool(A.NW) as Pp:
        res = Pp.map(readd, tasks, chunksize=16)
    D = pd.DataFrame(res).merge(C[['qid', 'kind', 'group_id']], on='qid')
    D['n_readd'] = D.readd_rows.map(len)
    ex = pd.read_parquet(os.path.join(RV, 'spectra.parquet'), columns=['row', 'excl']).excl.values
    for kd, want in (('c1q', {''}), ('c1s', {'struct'}), ('e180c1', {'struct'})):
        rr = np.concatenate([np.asarray(r, np.int64) for r in D.readd_rows[D.kind == kd]] or [np.zeros(0, np.int64)])
        got = set(ex[rr].tolist())
        assert got <= want, (kd, '戻す行の excl が想定外', got)
    for kd in ('c1q', 'c1s'):
        z = D[(D.kind == kd) & (D.n_readd == 0)]
        assert not len(z), (kd, '選別で n_nc_other > 0 の構造に戻す参照が 0 本', len(z), z.qid.head().tolist())
    D.to_parquet(os.path.join(HX, 'c1_readd.parquet'), index=False)
    rep = dict(rule='写しは roles_r95.one (c1q・c1s は r95.parquet の copy_rows)、戻す参照 = 問いの library の外・同じ極性・窓の内・写しでない構造の行 (cap なし)',
               by_kind={kd: dict(n=int((D.kind == kd).sum()), zero_readd=int(((D.kind == kd) & (D.n_readd == 0)).sum()),
                                 readd_q50=float(D.n_readd[D.kind == kd].median()), readd_q90=float(D.n_readd[D.kind == kd].quantile(0.9)),
                                 readd_gt10=int(((D.kind == kd) & (D.n_readd > 10)).sum()),
                                 copy_q50=float(D.copy_rows[D.kind == kd].map(len).median()))
                        for kd in C1K})
    e = D[D.kind == 'e180c1']
    rep['e180c1_nc_other_zero'] = int((e.n_nc_other == 0).sum())
    rep['e180c1_zero_readd_but_nc_other'] = int(((e.n_readd == 0) & (e.n_nc_other > 0)).sum())
    json.dump(rep, open(os.path.join(EV, 'c1_readd.json'), 'w'), ensure_ascii=False, indent=1)
    A.log(json.dumps(rep, ensure_ascii=False))


if __name__ == '__main__':
    main()
