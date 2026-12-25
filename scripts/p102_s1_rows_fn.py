"""PROP-102 段 1 (余力): PROP-100 の own の行・eval の fragnet の 14 列を自前の表で作り直す (.venv_fwd、CPU、GPU 不要)。

fragnet.compute が読むのは query の spectrum (cell 17 と同じ dict → ctxlib Resources.prepare)・候補の pid / smiles / formula・base の fz だけで、
どれも行の pickle (M の 'fz' 列・pid・smiles・formula) と panel の test.parquet から戻せる。手順:
  (1) 同一性の対照: Ahmed の表で計算し直した 14 列が保存済みの M と一致することを assert (|差| ≤ 1e-4 が 99.9% 以上の候補)
  (2) 自前の表 (--tables jh / full) で 14 列を差し替えた pickle を書く (他の 156 列は保存済みのまま = derivation は Ahmed の表のまま)
derivation の表に依る列 (dp_site_logfr・dg_site_logfr・dg_tf_logfr・dg_sib_rank・dg_n_sib・dg_rank_site・dj_rank_site_der) は engine の生成の
記録 (derlog) が要り、行の pickle に無いので作り直せない (engine 1 の再走 = GPU、段 3 で D と一緒に)。
出力: data/processed/p102/rows_fn/<tables>[_<腕>]/... (git 外、入力と同じ形・同じ相対 path) と rows_fn_log[_<腕>].json
--src dcol:<腕> で段 2 の D 列を作り直した行 (data/processed/p102/dcol/<腕>) に同じ差し替えをする (fragnet の列は D に依らない)
usage: scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p102_s1_rows_fn.py --tables jh,full
"""
import argparse, glob, json, os, pickle, sys, time
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
CODE = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
# PROP-103 段 2 (P1): P103_CODE = 資産の木の v4b の code (fe_v4/res/fragnet の rec_* が pool の行順)。fragnet の PoolRecords は
# 既定の path を import 時の fams の位置で束縛するので、rec_* は CODE で替える (set_tables の RES では替わらない)
CODE = os.environ.get('P103_CODE', CODE)
sys.path[:0] = [CODE, os.path.join(CODE, 'fe_v4')]
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(MAIN, 'processed/p102/s1/numba_cache'))
from fams import fragnet as fn  # noqa: E402
from casmi import chem  # noqa: E402  (Ahmed)
import ctxlib  # noqa: E402

P100 = os.path.join(MAIN, 'processed/p100')
TAB = os.path.join(MAIN, 'processed/p102/tables')
OUT = os.path.join(MAIN, 'processed/p102/rows_fn')
V2 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v2-pool')
# PROP-103 段 2: pool・表・出力を env で替えられる (既定は不変)。P103_POOL = pool_meta の dir、P103_TAB = 表の根、P103_ROWS_OUT = 出力の根
V2 = os.environ.get('P103_POOL', V2)
TAB = os.environ.get('P103_TAB', TAB)
OUT = os.environ.get('P103_ROWS_OUT', OUT)
DCOL_ROOT = os.environ.get('P103_DCOL_ROOT', os.path.join(MAIN, 'processed/p102/dcol'))   # --src dcol:<腕> の根
MIN_JOBS = int(os.environ.get('P103_MIN_JOBS', '30'))                                      # P1 は eval だけ (10 本)
if os.environ.get('P103_CODE'):
    _rok = os.path.realpath(os.path.join(fn.PoolRecords.__init__.__defaults__[1], 'rec_ok.npy'))   # PoolRecords の既定の path (文字列の dirname)
    _want = os.path.realpath(os.path.join(V2, '..', 'res', 'fragnet', 'rec_ok.npy'))
    assert _rok == _want, ('fragnet の rec が pool と揃っていない', _rok, _want)

QPANELS = {'h': os.path.join(MAIN, 'processed/p096/panels/h'), 'j_e180': os.path.join(MAIN, 'processed/p096/panels/j_e180'),
           'j_np': os.path.join(MAIN, 'processed/p096/panels/j_np'),   # PROP-122 の J-c1np
           'j_alt': os.path.join(MAIN, 'processed/p096/panels/j_alt')}  # PROP-123 の J-c1x (mid は他の panel と重ならない、確認済み)
COMPS = {'e180_400': os.path.join(MAIN, 'processed/p033/panels/e180_400'), 'mb116': os.path.join(MAIN, 'processed/p033/panels/mb116'),
         'jnp_c1': os.path.join(MAIN, 'processed/p093/diag/jnp_c1/comp')}
G = {}


def spectra_of(sub):
    """p100_rows.spectra_of と同じ (cell 17 の spectrum の dict、行の順)"""
    out = []
    for r in sub.itertuples():
        ce = r.collision_energy_ev
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        out.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                        mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                        prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                        ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
    return out


def prep(spectra):
    """ctxlib.Resources.prepare と同じ (先頭 16 本、library の cache と同じ clean)"""
    from casmi.spectra import clean_peaks
    out = []
    for s in spectra[:16]:
        m, v = clean_peaks(np.asarray(s['mz'], np.float64), np.asarray(s['it'], np.float64), float(s['prec']),
                           ctxlib.CLEAN_FLOOR, ctxlib.CLEAN_TOPK, ctxlib.CLEAN_OVER)
        d = dict(s); d['mz'] = m; d['it'] = v
        out.append(d)
    return out


def set_tables(res_dir):
    fn._R.clear(); fn._GEN.clear(); fn.RES = res_dir
    fn.prepare(SimpleNamespace(P=SimpleNamespace(smiles=G['smiles'])))


def feats(rec, sp, fz_i):
    n = len(rec['pid'])
    X = np.zeros((n, max(ctxlib.COL.values()) + 1), np.float32); X[:, ctxlib.COL['fz']] = rec['M'][:, fz_i]
    v = SimpleNamespace(n=n, spectra=sp, pid=np.asarray(rec['pid'], np.int64), smiles=list(rec['smiles']), formula=list(rec['formula']),
                        X=X, res=SimpleNamespace(P=SimpleNamespace(smiles=G['smiles'])))
    return fn.compute(v)


def _job(args):
    path, panel_of, tables = args
    d = pickle.load(open(path, 'rb'))
    cols = d['meta']['cols']; fz_i = cols.index('fz')
    fcols = [(i, c.split('__')[1]) for i, c in enumerate(cols) if c.startswith('fragnet__')]
    assert len(fcols) == 14, len(fcols)
    out = {t: {} for t in tables}
    st = dict(groups=0, cands=0, close=0, maxdiff=0.0)
    for t in ['ahmed'] + list(tables):
        set_tables(fn_dir(t))
        for key, rec in d['rec'].items():
            mid = key[0] if isinstance(key, tuple) else key
            mid = str(mid)
            pn = panel_of if panel_of != 'rows' else ('h' if mid in G['groups']['h'] else ('j_e180' if mid in G['groups']['j_e180'] else
                                                       ('j_alt' if mid not in G['groups']['j_np'] and mid in G['groups']['j_alt'] else 'j_np')))
            sp = prep(spectra_of(G['groups'][pn][mid]))
            f = feats(rec, sp, fz_i)
            if t == 'ahmed':
                old = rec['M'][:, [i for i, _ in fcols]]
                new = np.stack([f[nm] for _, nm in fcols], 1)
                df = np.abs(old - new).max(1)
                st['groups'] += 1; st['cands'] += len(df); st['close'] += int((df <= 1e-4).sum()); st['maxdiff'] = max(st['maxdiff'], float(df.max()))
            else:
                M = rec['M'].copy()
                for i, nm in fcols:
                    M[:, i] = f[nm]
                out[t][key] = dict(rec, M=M)
    return path, out, d['meta'], st


def fn_dir(t):
    return os.path.join(CODE, 'fe_v4/res/fragnet') if t == 'ahmed' else os.path.join(TAB, t, 'res/fragnet')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tables', default='jh,full')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--src', default='p100', help='p100 (PROP-100 の own の行) / dcol:<腕> (段 2 の D 列を作り直した data/processed/p102/dcol/<腕>)')
    a = ap.parse_args()
    tables = a.tables.split(',')
    t0 = time.time()
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    G['smiles'] = pd.read_parquet(os.path.join(V2, 'pool_meta.parquet'), columns=['smiles']).smiles.astype(str).values
    groups = {}
    for p, dd in list(QPANELS.items()) + list(COMPS.items()):
        te = pd.read_parquet(os.path.join(dd, 'test.parquet')); te['molecule_id'] = te.molecule_id.astype(str)
        groups[p] = {m: g.reset_index(drop=True) for m, g in te.groupby('molecule_id', sort=False)}
    G['groups'] = groups
    jobs = []
    if a.src == 'p100':
        base, rows_g, eval_g, tag = P100, 'rows/own/rows', 'eval/own/{p}', ''
    else:
        arm = a.src.split(':', 1)[1]
        base, rows_g, eval_g, tag = os.path.join(DCOL_ROOT, arm), 'rows/rows', 'eval/{p}', '_' + arm
    for f in sorted(glob.glob(os.path.join(base, rows_g, 'c*of*.pkl'))):
        jobs.append((f, 'rows', tables))
    for p in COMPS:
        for f in sorted(glob.glob(os.path.join(base, eval_g.format(p=p), 'c*of*.pkl'))):
            jobs.append((f, p, tables))
    assert len(jobs) >= MIN_JOBS, (a.src, len(jobs))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f'{len(jobs)} 本', flush=True)
    log = dict(files={}, tables=tables)
    with Pool(min(nw, len(jobs))) as pool:
        for path, out, meta, st in pool.imap_unordered(_job, jobs):
            rel = os.path.relpath(path, base)
            assert st['close'] >= 0.999 * st['cands'], (rel, st)      # 同一性の対照 (Ahmed の表で保存済みの M に戻る)
            for t, rec in out.items():
                od = os.path.join(OUT, t + tag, os.path.dirname(rel)); os.makedirs(od, exist_ok=True)
                pickle.dump(dict(rec=rec, meta=dict(meta, p102_fragnet_tables=t)), open(os.path.join(od, os.path.basename(path)), 'wb'))
            log['files'][rel] = st
            print(rel, st, f'{time.time() - t0:.0f}s', flush=True)
    tot = {k: sum(v[k] for v in log['files'].values()) for k in ('groups', 'cands', 'close')}
    tot['maxdiff'] = max(v['maxdiff'] for v in log['files'].values())
    log['identity_total'] = tot; log['secs'] = round(time.time() - t0)
    json.dump(log, open(os.path.join(OUT, f'rows_fn_log{tag}.json'), 'w'), indent=1)
    print('DONE', json.dumps(tot))


if __name__ == '__main__':
    main()
