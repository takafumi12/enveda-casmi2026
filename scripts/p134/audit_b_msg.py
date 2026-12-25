"""PROP-134 ① (g) MassSpecGym (MSG = GLACIER・ICEBERG の学習データ) と問いの spectrum の重なり (.venv_fwd、CPU 8、読むだけ)。
MSG の spectrum の実体 = data/external/massspecgym/MassSpecGym1.5.tsv (mzs・intensities・precursor_mz・fold)。v5 の Library と同じ掃除
(casmi.build.clean_block: 前駆体 + 2 Da 超を除く・基準 peak の 0.1%・上位 512) で CSR にし、R95 と同じ関数で「写し」を判定する:
  候補 = 同じ構造 (casmi.metric の key、msg_keys の smiles -> key) の MSG の spectrum ∪ |前駆体の差| <= 0.01 の MSG の spectrum (MSG は正イオンだけ)
  score = spectra.search kind 0 (問いは L.prep と同じ prep_query) / copy_pk = 両向きの peak の一致 >= 0.90 かつ |前駆体の差| <= 0.01
  重なり (R95) = copy_pk ∪ score >= 0.95。train ∪ val (GL/ICE の学習) の候補だけの版 (hit_tv) と全 fold の版 (hit_any)、score >= 0.99 の版も
p003_spec_overlap.py (spec_msg_any.parquet = J-np・J-alt の問い、同じ adduct・|Δ前駆体| <= 0.01・0.01 Da 丸めの √強度 cos >= 0.99) とは判定の関数が違う。
  J-np・J-alt では両方を並べて確かめる
入力: data/processed/p134/audit/msg_mol.parquet・msg_trainq.parquet (audit_b.py --stage msgprep)・評価の組の test.parquet・train.parquet
出力 (git 外): data/processed/p134/audit/msg_spec.parquet (問いの spectrum ごと)
usage: scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p134/audit_b_msg.py
"""
import os, sys, time
os.environ['NUMBA_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, HERE)
import p116_r0 as R
import p122_k1 as K1
sys.path.insert(0, R.V3CODE)
from casmi.library import SearchCfg
from casmi import spectra as spmod
from casmi.build import clean_block
from audit_b_r95 import read_train_rows
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
OUT = os.path.join(PR, 'p134/audit')
NW = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
T0 = time.time(); W = {}


def log(*a):
    print(f'[audit_b_msg {time.time()-T0:.0f}s]', *a, flush=True)


def load_msg():
    m = pd.read_csv(os.path.join(ROOT, 'data/external/massspecgym/MassSpecGym1.5.tsv'), sep='\t',
                    usecols=['identifier', 'mzs', 'intensities', 'smiles', 'precursor_mz', 'adduct', 'fold'])
    mk = pd.read_parquet(os.path.join(PR, 'p003/msg_keys.parquet')); s2k = dict(zip(mk.smiles, mk.key))
    m['key'] = m.smiles.map(s2k); assert m.key.notna().mean() > 0.99
    mz = [np.array(s.split(','), np.float64) for s in m.mzs]; it = [np.array(s.split(','), np.float64) for s in m.intensities]
    off = np.zeros(len(m) + 1, np.int64); off[1:] = np.cumsum([len(x) for x in mz])
    o2, m2, i2 = clean_block(off, np.concatenate(mz), np.concatenate(it), m.precursor_mz.values.astype(np.float64), 0.001, 512, 2.0)
    W['off'], W['mz'], W['it'] = o2, m2, i2
    W['prec'] = m.precursor_mz.values.astype(np.float64); W['tv'] = m.fold.isin(['train', 'val']).values
    o = np.argsort(W['prec'], kind='mergesort'); W['po'] = o; W['ps'] = W['prec'][o]
    W['by_key'] = {k: np.asarray(ix) for k, ix in m.groupby('key').indices.items()}
    log('MSG', len(m), 'adducts', m.adduct.value_counts().to_dict())


def one(t):
    """t = (i, key, mz, it, prec, mode) -> (i, n_cand, max_sc, hit_any, hit_tv, hit99_any, hit99_tv, cpk_any)"""
    i, key, mz, it, prec, mode = t
    if mode != 1:
        return (i, 0, 0.0, False, False, False, False, False)
    lo, hi = np.searchsorted(W['ps'], prec - 0.01, 'left'), np.searchsorted(W['ps'], prec + 0.01, 'right')
    cand = np.unique(np.concatenate([W['po'][lo:hi], W['by_key'].get(key, np.zeros(0, np.int64))])).astype(np.int64)
    if not len(cand):
        return (i, 0, 0.0, False, False, False, False, False)
    c = W['c']
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    qm, qp = spmod.prep_query(mz, it, c.floor, c.topk, c.power, c.ent_weight)
    sc = spmod.search(qm, qp, cand, W['off'], W['mz'], W['it'], c.tol, c.ppm_tol, c.floor, c.topk, c.power, c.ent_weight, 0) if len(qm) else np.zeros(len(cand), np.float32)
    qraw = np.sort(mz); cpk = np.zeros(len(cand), bool)
    for j, rw in enumerate(cand):
        if abs(prec - W['prec'][rw]) > 0.01:
            continue
        rm = np.sort(np.asarray(W['mz'][W['off'][rw]:W['off'][rw + 1]], np.float64))
        if min(K1.peak_frac(qraw, rm), K1.peak_frac(rm, qraw)) >= 0.90:
            cpk[j] = True
    h = cpk | (sc >= 0.95); h99 = cpk | (sc >= 0.99); tv = W['tv'][cand]
    return (i, len(cand), float(sc.max()), bool(h.any()), bool((h & tv).any()), bool(h99.any()), bool((h99 & tv).any()), bool(cpk.any()))


def main():
    W['c'] = SearchCfg()
    load_msg()
    M = pd.read_parquet(os.path.join(OUT, 'msg_mol.parquet')); TQ = pd.read_parquet(os.path.join(OUT, 'msg_trainq.parquet'))
    rows = []
    for (nm, src), d in M[M.src != 'train'].groupby(['set', 'src']):
        kk = dict(zip(d.molecule_id, d.key))
        for s in src.split('|'):
            te = pd.read_parquet(os.path.join(PR, s, 'test.parquet'),
                                 columns=['molecule_id', 'spectrum_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'ionization_mode'])
            te['molecule_id'] = te.molecule_id.astype(str); te = te[te.molecule_id.isin(kk)]
            for r in te.itertuples():
                rows.append((nm, r.molecule_id, str(r.spectrum_id), kk[r.molecule_id], r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz),
                             1 if r.ionization_mode == 'positive' else -1))
    sp = read_train_rows(TQ.row.values)
    meta = pd.read_parquet(os.path.join(PR, 'train_meta.parquet'), columns=['row', 'precursor_mz', 'ionization_mode']).set_index('row')
    kk = dict(zip(zip(M.set, M.molecule_id), M.key))
    for r in TQ.drop_duplicates(['set', 'row']).itertuples():
        a = sp.loc[r.row]
        rows.append((r.set, r.molecule_id, str(r.row), kk[(r.set, r.molecule_id)], a.ms2_mzs, a.ms2_normalized_intensities,
                     float(meta.precursor_mz.at[r.row]), 1 if meta.ionization_mode.at[r.row] == 'positive' else -1))
    Q = pd.DataFrame(rows, columns=['set', 'molecule_id', 'spectrum', 'key', 'mz', 'it', 'prec', 'mode'])
    assert len(Q) > 30000, len(Q)
    log('queries', len(Q), Q.set.value_counts().to_dict())
    tasks = [(i, k, a, b, p, m) for i, (k, a, b, p, m) in enumerate(zip(Q.key, Q.mz, Q.it, Q.prec, Q['mode']))]
    with mp.get_context('fork').Pool(NW) as P:
        res = P.map(one, tasks, chunksize=64)
    Rz = pd.DataFrame(res, columns=['i', 'n_cand', 'max_sc', 'hit_any', 'hit_tv', 'hit99_any', 'hit99_tv', 'cpk_any']).set_index('i').sort_index()
    D = pd.concat([Q[['set', 'molecule_id', 'spectrum', 'key', 'mode']].reset_index(drop=True), Rz.reset_index(drop=True)], axis=1)
    D.to_parquet(os.path.join(OUT, 'msg_spec.parquet'), index=False)
    log('done', D.groupby('set').hit_tv.mean().round(3).to_dict())


if __name__ == '__main__':
    main()
