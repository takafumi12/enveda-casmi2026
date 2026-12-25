"""PROP-134 ① (c) 写し (R95) を除いた独立な参照の数 (.venv_fwd、CPU 8、読むだけ)。p133/b_r95.py と同じ関数・閾値で写しを決める:
  候補 = 自分の構造 (group の行の lib の key ∪) の library の行のうち、問いの行でない・問いと同じ極性・library の窓 (問いの中性質量の中央値 ± ppm_win)
  score = 問いの spectrum と spectra.search kind 0 の最大 / copy_pk = 両向きの peak の一致 >= 0.90 かつ |前駆体の差| <= 0.01 (p122_k1.peak_frac)
  R95 = copy_pk ∪ score >= 0.95。写しでない候補 = 独立な参照。問いの行は全部使う (b_r95 は先頭 16 本だが、H の規則の問いは k <= 16 なので同じ)
b_r95 との違い: 同じ library の候補も数える。ただし「測定」(adduct・極性・instrument_type・collision_energy_orig・前駆体 m/z の小数 2 桁) が
  問いのどれかの行と同じ候補は同じ測定として数えない (n_nc_same)。strict = 測定の key から collision_energy_orig を外しても違う候補だけ (n_nc_same_strict)
問いの規則 (--set):
  identity : p133-g0 の実物の問い (scratchpad holdx_count/queries.parquet) で他の library の数 (n_nc_other) が b_holdx.parquet の n_noncopy と一致するか
  ht_all   : (c)(2) 代理の timsTOF の印 (gnps かつ instrument_type == ToF) の行を全部問いに (universe の ht の group = fold 0-4・NP >= 0.48)
  ht_meas  : (c)(3) 印の行の測定から 1 つを種 crc32(group_id#p134) で選んで問いに
  meas     : (c)(3)・(f) 1 library の構造で、測定から 1 つを同じ種で選んで問いに (HOLDX の材料の 1 library ∪ 使っていない 1 library)
  hrule    : (f) 2 library 以上・印なし・使っていない構造を H の規則 (行の最も多い library、k を J-alt の k_target から種 crc32 で) で
  npex     : (c)(4) enveda-np-examples の行を全部問いに (J-np 250、参照は他の library)
入力: data/processed/p134/audit/universe.parquet (audit_b.py --stage usage)・split_v2・train_meta・train.parquet・v5 の Library (p133/b_r95 と同じ workdir)
出力 (git 外): data/processed/p134/audit/r95_<set>.parquet (group ごと)
usage: scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p134/audit_b_r95.py --set ht_all,ht_meas,meas,hrule,npex,identity
"""
import os, sys, json, time, zlib, argparse
os.environ['NUMBA_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import p116_r0 as R
import p122_k1 as K1
sys.path.insert(0, R.V3CODE)
from casmi.library import Library, SearchCfg
from casmi import spectra as spmod, chem
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed'); SPLIT = os.path.join(PR, 'splits/split_v2')
OUT = os.path.join(PR, 'p134/audit')
P133_SCR = os.path.join(OUT, 'p133_in')  # p133-g0 の中間物 (S・queries・b_holdx) を scratchpad holdx_count から写した物
NW = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
T0 = time.time()
W = {}


def log(*a):
    print(f'[audit_b_r95 {time.time()-T0:.0f}s]', *a, flush=True)


def read_train_rows(rows):
    """p133/b_r95.read_train_rows と同じ (train.parquet から必要な行の peak だけ)"""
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


def setup():
    WD = os.path.join(OUT, 'work'); os.makedirs(WD, exist_ok=True)
    SP = os.path.join(PR, 'p042/local/mb116/kroot/kaggle/working/work')
    for f in ('spec_off.npy', 'spec_mz.npy', 'spec_it.npy', 'spec_meta.parquet'):
        if not os.path.exists(os.path.join(WD, f)):
            os.symlink(os.path.join(SP, f), os.path.join(WD, f))
    if not os.path.exists(os.path.join(WD, 'train_structs.parquet')):
        os.symlink(os.path.realpath(os.path.join(R.WORK, 'train_structs.parquet')), os.path.join(WD, 'train_structs.parquet'))
    L = Library(WD, verbose=True)
    lk = pd.Series(L.struct_key[L.sid])
    W['L'] = L; W['c'] = SearchCfg(); W['lib_key'] = lk.values
    W['rows_of'] = {k: np.asarray(ix) for k, ix in lk.groupby(lk.values).indices.items()}
    tm = pd.read_parquet(os.path.join(PR, 'train_meta.parquet'),
                         columns=['row', 'adduct', 'ionization_mode', 'instrument_type', 'collision_energy_orig', 'precursor_mz', 'ingest_lib'])
    assert len(tm) == len(L.sid) and (tm.row.values == np.arange(len(tm))).all()
    p2 = np.round(tm.precursor_mz.values.astype(float), 2)
    base = pd.DataFrame({'a': tm.adduct.astype(str).values, 'm': tm.ionization_mode.astype(str).values, 'i': tm.instrument_type.astype(str).values, 'p': p2})
    W['meas'] = pd.factorize(pd.MultiIndex.from_frame(base.assign(ce=tm.collision_energy_orig.astype(str).values)))[0]
    W['meas_strict'] = pd.factorize(pd.MultiIndex.from_frame(base))[0]
    W['tm'] = tm
    r = pd.read_parquet(os.path.join(SPLIT, 'rows.parquet'), columns=['row', 'group_id'])
    W['grows'] = {k: d for k, d in r.groupby('group_id').row}
    log('setup done', len(L.sid))


def r95_one(task):
    """task = (gid, qrows) -> 数え。問いの spectrum は W['qsp'] (row -> (mz, it))"""
    gid, qrows = task
    L, c = W['L'], W['c']; libc = L.lib; modes = L.mode; tm = W['tm']
    qrows = np.asarray(sorted(set(int(x) for x in qrows)), np.int64)
    own = set(W['lib_key'][W['grows'][gid].values].tolist())
    rows = np.unique(np.concatenate([W['rows_of'][k] for k in own if k in W['rows_of']] or [np.zeros(0, np.int64)]))
    rows = rows[~np.isin(rows, qrows)]
    qlibs = set(libc[qrows].tolist()); qmodes = set(modes[qrows].tolist())
    qmeas = set(W['meas'][qrows].tolist()); qms = set(W['meas_strict'][qrows].tolist())
    o = dict(group_id=int(gid), n_q=len(qrows), n_own_rows=len(rows))
    same = np.isin(libc[rows], list(qlibs))
    keep = np.isin(modes[rows], list(qmodes)) & (~same | ~np.isin(W['meas'][rows], list(qmeas)))
    cand = rows[keep]
    nms_ = chem.neutral_mass(tm.precursor_mz.values[qrows].astype(np.float64), tm.adduct.values[qrows]); nms_ = nms_[np.isfinite(nms_)]
    if not len(nms_):
        o.update(no_nm=True, n_cand_other=0, n_nc_other=0, n_cand_same=0, n_nc_same=0, n_nc_same_strict=0, nc_libs_other=0)
        return o
    tgt = float(np.median(nms_)); tol = tgt * c.ppm_win * 1e-6
    cand = cand[np.abs(L.smass[cand] - tgt) <= tol]
    sc = np.zeros(len(cand), np.float32); cpk = np.zeros(len(cand), bool)
    if len(cand):
        for q in qrows:
            mz, it = W['qsp'][int(q)]
            mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
            mode = modes[q]
            mm = modes[cand] == mode
            if not mm.any():
                continue
            cc = cand[mm]; qm, qp = L.prep(mz, it, c)
            if len(qm):
                s_ = spmod.search(qm, qp, cc, L.off, L.mz, L.it, c.tol, c.ppm_tol, c.floor, c.topk, c.power, c.ent_weight, 0)
                sc[mm] = np.maximum(sc[mm], s_)
            qraw = np.sort(mz); qprec = float(tm.precursor_mz.values[q])
            for j, rw in zip(np.where(mm)[0], cc):
                if cpk[j]:
                    continue
                rm = np.sort(np.asarray(L.mz[L.off[rw]:L.off[rw + 1]], np.float64))
                f = min(K1.peak_frac(qraw, rm), K1.peak_frac(rm, qraw))
                if f >= 0.90 and abs(qprec - float(L.prec[rw])) <= 0.01:
                    cpk[j] = True
    r95 = cpk | (sc >= 0.95)
    sm = np.isin(libc[cand], list(qlibs))
    nc = ~r95
    o.update(no_nm=False, n_cand_other=int((~sm).sum()), n_nc_other=int((nc & ~sm).sum()), n_cand_same=int(sm.sum()), n_nc_same=int((nc & sm).sum()),
             n_nc_same_strict=int((nc & sm & ~np.isin(W['meas_strict'][cand], list(qms))).sum()),
             nc_libs_other=int(len(set(libc[cand[nc & ~sm]].tolist()))), n_copy=int(r95.sum()))
    return o


def run(tasks, name):
    allq = np.unique(np.concatenate([np.asarray(q, np.int64) for _, q in tasks]))
    sp = read_train_rows(allq)
    W['qsp'] = {int(r): (a, b) for r, a, b in zip(sp.index, sp.ms2_mzs, sp.ms2_normalized_intensities)}
    log(name, 'tasks', len(tasks), 'query rows', len(allq))
    with mp.get_context('fork').Pool(NW) as P:
        res = P.map(r95_one, tasks, chunksize=8)
    D = pd.DataFrame(res)
    D.to_parquet(os.path.join(OUT, f'r95_{name}.parquet'), index=False)
    log(name, 'done', json.dumps(dict(n=len(D), nc_other_ge1=int((D.n_nc_other > 0).sum()), nc_same_ge1=int((D.n_nc_same > 0).sum()))))
    return D


def seed(gid):
    return np.random.default_rng(zlib.crc32(f'{gid}#p134'.encode()) & 0xffffffff)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--set', required=True)
    sets = ap.parse_args().set.split(',')
    setup()
    V = pd.read_parquet(os.path.join(OUT, 'universe.parquet'))
    r = pd.read_parquet(os.path.join(SPLIT, 'rows.parquet'), columns=['row', 'group_id', 'ingest_lib', 'label_conflict'])
    ex = set(pd.read_parquet(os.path.join(SPLIT, 'excluded_rows.parquet'))['row'])
    tm = W['tm']
    nump = pd.read_parquet(os.path.join(PR, 'train_meta.parquet'), columns=['row', 'num_peaks']).num_peaks.values
    rc = r[~r.label_conflict.fillna(False).astype(bool) & ~r.row.isin(ex)]
    rc = rc[nump[rc.row.values] > 0].copy()
    rc['ht'] = (rc.ingest_lib == 'gnps') & (tm.instrument_type.values[rc.row.values] == 'ToF')
    rc['meas'] = W['meas'][rc.row.values]
    byg = {k: d for k, d in rc.groupby('group_id')}
    if 'identity' in sets:
        Q = pd.read_parquet(os.path.join(P133_SCR, 'queries.parquet'))
        tasks = [(int(g), d.row.values) for g, d in Q.groupby('group_id')]
        D = run(tasks, 'identity')
        B = pd.read_parquet(os.path.join(P133_SCR, 'b_holdx.parquet')); B['group_id'] = B.mid.astype(int)
        m = D.merge(B[['group_id', 'n_noncopy', 'n_cand']], on='group_id')
        agree = float((m.n_nc_other == m.n_noncopy).mean()); agree_c = float((m.n_cand_other == m.n_cand).mean())
        log('identity agree n_noncopy', agree, 'n_cand', agree_c, 'kept', int((m.n_nc_other > 0).sum()), 'vs', int((m.n_noncopy > 0).sum()))
        json.dump(dict(n=len(m), agree_noncopy=agree, agree_cand=agree_c, kept_new=int((m.n_nc_other > 0).sum()), kept_b=int((m.n_noncopy > 0).sum())),
                  open(os.path.join(OUT, 'r95_identity.json'), 'w'))
    def meas_task(gid, only_ht=False):
        d = byg.get(gid)
        if d is None:
            return None
        if only_ht:
            d = d[d.ht]
        ms = np.sort(d.meas.unique())
        if not len(ms):
            return None
        pick = ms[seed(gid).integers(len(ms))]
        return (int(gid), byg[gid].row.values[byg[gid].meas.values == pick] if not only_ht else d.row.values[d.meas.values == pick])
    if 'ht_all' in sets:
        gs = V.group_id[V.ht].tolist()
        run([(int(g), byg[g].row.values[byg[g].ht.values]) for g in gs], 'ht_all')
    if 'ht_meas' in sets:
        gs = V.group_id[V.ht].tolist()
        run([t for t in (meas_task(g, True) for g in gs) if t is not None], 'ht_meas')
    if 'meas' in sets:
        gs = V.group_id[(V.nlib == 1) & ~V.in_H & (V.holdx_np | ~V.used_key)].tolist()
        run([t for t in (meas_task(g) for g in gs) if t is not None], 'meas')
    if 'hrule' in sets:
        pan = pd.read_parquet(os.path.join(SPLIT, 'panels.parquet'))
        ks = pan[pan.panel == 'J-alt'].k_target.dropna().astype(int).clip(1, 16).values
        gs = V.group_id[(V.nlib >= 2) & ~V.in_H & ~V.used_key].tolist()
        tasks = []
        for g in gs:
            d = byg[g]; lib = d.ingest_lib.value_counts().index[0]; d2 = d[d.ingest_lib == lib]
            rng = seed(g); kk = int(min(len(d2), rng.choice(ks)))
            tasks.append((int(g), d2.row.values[np.sort(rng.choice(len(d2), kk, replace=False))]))
        run(tasks, 'hrule')
    if 'npex' in sets:
        pan = pd.read_parquet(os.path.join(SPLIT, 'panels.parquet'))
        gs = pan.group_id[pan.panel == 'J-np'].astype(int).tolist()
        assert len(gs) == 250
        tasks = [(g, byg[g].row.values[byg[g].ingest_lib.values == 'enveda-np-examples']) for g in gs]
        assert all(len(q) for _, q in tasks), sum(1 for _, q in tasks if not len(q))
        run(tasks, 'npex')


if __name__ == '__main__':
    main()
