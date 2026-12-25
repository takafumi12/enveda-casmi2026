"""HOLDX の数え直し 段 B (.venv_fwd、CPU 2): S の各構造で、h_c1 の戻す参照の候補 (p117_feat.lane_tasks の h_c1 分岐) を作り、
p122_k1 と同じ関数・閾値で写し (R95 = copy_pk ∪ score >= 0.99 ∪ score >= 0.95) を決め、写しでない候補が 1 本以上ある構造を数える。
  候補 = 自分の構造 (group の行の lib_key ∪) の library の行のうち、問いの library と別・問いと同じ極性・library の窓 (問いの中性質量の中央値 ± ppm_win)
  score = 問いの spectrum (先頭 16 本) と spectra.search kind 0 の最大 / copy_pk = 両向きの peak の一致 >= 0.90 かつ |前駆体の差| <= 0.01
  (R95x の「正解でない候補の写しも除く」は問いの有無に効かないので数えない)
--identity: p096/panels/h の実物の問いで同じ計算をして K1 (p122-s0/k1.json の r95 n_kept 262 / n_task 354) と比べる
出力: scratchpad の b_<tag>.parquet (構造ごと)
"""
import os, sys, json, time
os.environ.setdefault('NUMBA_NUM_THREADS', '2')
import numpy as np, pandas as pd
ROOT = sys.argv[1]; OUT = sys.argv[2]; MODE = sys.argv[3]   # holdx | identity
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import p116_r0 as R
import p122_k1 as K1
sys.path.insert(0, R.V3CODE)
from casmi.library import Library, SearchCfg
from casmi import spectra as spmod, chem
PR = os.path.join(ROOT, 'data/processed')


def read_train_rows(rows):
    """p048_np.read_train_rows の写し (casmi の版の衝突を避けて inline)"""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(os.path.join(ROOT, 'data/raw/train.parquet'))
    want = np.sort(np.unique(rows)); out = []; start = 0
    for i in range(f.metadata.num_row_groups):
        n = f.metadata.row_group(i).num_rows
        sel = want[(want >= start) & (want < start + n)]
        if len(sel):
            t = f.read_row_group(i, columns=['ms2_mzs', 'ms2_normalized_intensities']).take(sel - start).to_pandas()
            t['row'] = sel; out.append(t)
        start += n
    df = pd.concat(out, ignore_index=True).set_index('row')
    assert len(df) == len(want), (len(df), len(want))
    return df
# R.WORK の spec_*.npy は消えている → 同じ spec_meta (cmp 一致) の p042 の spec と R.WORK の train_structs を束ねた workdir
WD = os.path.join(OUT, 'work'); os.makedirs(WD, exist_ok=True)
SP = os.path.join(PR, 'p042/local/mb116/kroot/kaggle/working/work')
for f in ('spec_off.npy', 'spec_mz.npy', 'spec_it.npy', 'spec_meta.parquet'):
    if not os.path.exists(os.path.join(WD, f)):
        os.symlink(os.path.join(SP, f), os.path.join(WD, f))
if not os.path.exists(os.path.join(WD, 'train_structs.parquet')):
    os.symlink(os.path.realpath(os.path.join(R.WORK, 'train_structs.parquet')), os.path.join(WD, 'train_structs.parquet'))
T0 = time.time()
L = Library(WD, verbose=True); c = SearchCfg()
lib_key = L.struct_key[L.sid]; lk = pd.Series(lib_key)
rows_of = {k: np.asarray(ix) for k, ix in lk.groupby(lk.values).indices.items()}
libc = L.lib; modes = L.mode
if MODE == 'identity':
    te = pd.read_parquet(os.path.join(PR, 'p096/panels/h/test.parquet'))
    trh = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet'))
    tkey = {str(m): k for m, k in zip(trh.molecule_id, trh.key)}
    tsmi = {str(m): s for m, s in zip(trh.molecule_id, trh.smiles)}
    items = []
    for mid, sub in te.groupby('molecule_id', sort=False):
        mid = str(mid)
        own = {tkey[mid]} | set(k for k in [chem.score_key(tsmi[mid])] if k)
        items.append((mid, own, sub))
else:
    S = pd.read_parquet(os.path.join(OUT, 'S.parquet')); Q = pd.read_parquet(os.path.join(OUT, 'queries.parquet'))
    sp = read_train_rows(Q.row.values)
    meta = pd.read_parquet(os.path.join(PR, 'train_meta.parquet'), columns=['row', 'ionization_mode', 'precursor_mz', 'adduct'])
    meta = meta[meta.row.isin(sp.index)].set_index('row')
    Q = Q.join(sp[['ms2_mzs', 'ms2_normalized_intensities']], on='row').join(meta, on='row').rename(columns={'row': 'spectrum_id'})
    rr = pd.read_parquet(os.path.join(PR, 'splits/split_v2/rows.parquet'), columns=['row', 'group_id'])
    rr = rr[rr.group_id.isin(S.group_id)]
    grows = {k: d.row.values for k, d in rr.groupby('group_id')}
    items = []
    for gid, sub in Q.groupby('group_id', sort=False):
        own = set(lib_key[grows[gid]].tolist())
        items.append((str(gid), own, sub))
print('items', len(items), f'{time.time()-T0:.0f}s', flush=True)
out = []
for i, (mid, own, sub) in enumerate(items):
    qrows = sub.spectrum_id.values.astype(np.int64)
    qlibs = set(libc[qrows].tolist())
    qmodes = set(1 if x == 'positive' else -1 for x in sub.ionization_mode)
    rows = np.unique(np.concatenate([rows_of[k] for k in own if k in rows_of] or [np.zeros(0, np.int64)]))
    o = dict(mid=mid, n_own_rows=len(rows), n_other_lib=int((~np.isin(libc[rows], list(qlibs))).sum()))
    cand = rows[(~np.isin(libc[rows], list(qlibs))) & np.isin(modes[rows], list(qmodes))]
    o['n_other_lib_mode'] = len(cand)
    nms_ = chem.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.values); nms_ = nms_[np.isfinite(nms_)]
    if not len(nms_):
        o.update(n_cand=0, n_noncopy=0, no_nm=True); out.append(o); continue
    tgt = float(np.median(nms_)); tol = tgt * c.ppm_win * 1e-6
    cand = cand[np.abs(L.smass[cand] - tgt) <= tol]
    o['n_cand'] = len(cand)
    sc = np.zeros(len(cand), np.float32); cpk = np.zeros(len(cand), bool)
    if len(cand):
        for r_ in list(sub.itertuples())[:16]:
            mz = np.asarray(r_.ms2_mzs, np.float64); it = np.asarray(r_.ms2_normalized_intensities, np.float64)
            mode = 1 if r_.ionization_mode == 'positive' else -1
            mm = modes[cand] == mode
            if not mm.any():
                continue
            cc = cand[mm]; qm, qp = L.prep(mz, it, c)
            if len(qm):
                s_ = spmod.search(qm, qp, cc, L.off, L.mz, L.it, c.tol, c.ppm_tol, c.floor, c.topk, c.power, c.ent_weight, 0)
                sc[mm] = np.maximum(sc[mm], s_)
            qraw = np.sort(mz)
            for j, rw in zip(np.where(mm)[0], cc):
                rm = np.sort(np.asarray(L.mz[L.off[rw]:L.off[rw + 1]], np.float64))
                f = min(K1.peak_frac(qraw, rm), K1.peak_frac(rm, qraw))
                if f >= 0.90 and abs(float(r_.precursor_mz) - float(L.prec[rw])) <= 0.01:
                    cpk[j] = True
    r95 = cpk | (sc >= 0.95)
    o['n_noncopy'] = int((~r95).sum()); o['n_copy'] = int(r95.sum())
    o['nc_libs'] = int(len(set(libc[cand[~r95]].tolist())))
    o['truth_lib_max_nc'] = float(sc[~r95].max()) if (~r95).any() else np.nan
    out.append(o)
    if i % 500 == 0:
        print(i, f'{time.time()-T0:.0f}s', flush=True)
D = pd.DataFrame(out); D.to_parquet(os.path.join(OUT, f'b_{MODE}.parquet'))
print(json.dumps(dict(n=len(D), task=int((D.n_cand > 0).sum()), kept=int((D.n_noncopy > 0).sum()), sec=round(time.time()-T0)), ensure_ascii=False))
