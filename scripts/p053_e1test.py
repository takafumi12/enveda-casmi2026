"""PROP-053: engine 1 のパッチ (p053_patches.E1_CELL) の手元の単体検査。CPU のみ。

b421 の NB の code 0・1・4・5 (engine 1 の準備) を p033_local.patched の置き換えのまま exec し (scripts/p047_e1feat.py と同じ)、
E180 400 の分子で V.run → ranker の点を「パッチ前」と「E1_CELL を exec した後」で比べる:
  露出なし (MH が無い / posnon が無い) の分子 = 点と候補が完全一致、露出ありの分子 = FPNet 系の特徴が変わり、他の特徴 (library 等) は一致。
  パッチ後の P053_E1 の数 (mv_filtered・wmean_weighted) が露出分子の数と一致
出力: experiments/evidence/p053-nb/e1_test.json
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p053_e1test.py
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p033_local as L  # noqa: E402
import p053_patches as PT  # noqa: E402

COMP = os.path.join(ROOT, 'data/processed/p033/panels/e180_400')
WORK = os.path.join(ROOT, 'data/processed/p053/e1test/work')
EV = os.path.join(ROOT, 'experiments/evidence/p053-nb')
FP_COLS = ('fz', 'fp_', 'el_', 'xs_', 'fz')


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == '', 'CPU のみ (CUDA_VISIBLE_DEVICES= を付ける)'
    os.makedirs(EV, exist_ok=True)
    kroot, wk = L.setup(WORK, COMP)
    os.chdir(wk)
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    cells = L.patched(kroot, L.NBS['b421'])
    ns = {'__name__': '__main__'}
    t0 = time.time()
    for i in (0, 1, 4, 5):
        exec(compile(cells[i], f'b421_code{i}', 'exec'), ns)
        print(f'[p053 e1] code {i} done {time.time() - t0:.0f}s', flush=True)
    import numpy as np
    import pandas as pd
    chem, V, rank_score, FEATURES = ns['chem'], ns['V'], ns['rank_score'], ns['FEATURES']
    te = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    ex = te.groupby('molecule_id').adduct.agg(lambda a: ('[M+H]+' in set(a)) and any(x.endswith('+') and x != '[M+H]+' for x in a))
    negonly = te.groupby('molecule_id').adduct.agg(lambda a: ('[M+H]+' in set(a)) and any(x.endswith('-') for x in a))
    mids = list(ex[ex].index) + list(negonly[negonly & ~ex].index[:2]) + list(ex[~ex & ~negonly].index[:3])

    def spectra_of(sub):
        out = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            out.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                            mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                            ce=float(ce_arr.mean()) if len(ce_arr) else np.nan, ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
        return out

    def run_all():
        res = {}
        for mid in mids:
            sub = te[te.molecule_id == mid]
            target = float(np.median(sub.nm.values[np.isfinite(sub.nm.values)]))
            C, X, F, names, info = V.run(spectra_of(sub), target)
            fn = list(FEATURES) + list(names)
            XF = np.concatenate([X, F], 1)
            res[mid] = dict(key=list(C.key), score=rank_score(XF, fn), XF=XF, names=fn)
        return res

    before = run_all()
    print(f'[p053 e1] before {time.time() - t0:.0f}s', flush=True)
    exec(PT.E1_CELL, ns)
    after = run_all()
    rep = dict(n=len(mids), exposed=int(ex[mids].sum()), P053_E1=dict(ns['P053_E1']), mol={})
    bad = []
    for mid in mids:
        b, a = before[mid], after[mid]
        same_c = b['key'] == a['key']
        same_s = same_c and bool(np.array_equal(b['score'], a['score']))
        diff_cols = sorted({n for j, n in enumerate(b['names']) if same_c and not np.array_equal(b['XF'][:, j], a['XF'][:, j])}) if same_c else ['cands']
        rep['mol'][mid] = dict(exposed=bool(ex[mid]), same_cands=same_c, same_score=same_s, n_diff_cols=len(diff_cols), diff_cols=diff_cols[:40])
        if not ex[mid] and not same_s:
            bad.append(('unexposed_changed', mid))
        if ex[mid] and same_s:
            bad.append(('exposed_unchanged', mid))
    rep['bad'] = bad
    rep['e1_counts_ok'] = rep['P053_E1']['mv_filtered'] == rep['exposed'] and rep['P053_E1']['wmean_weighted'] == rep['exposed']
    json.dump(rep, open(os.path.join(EV, 'e1_test.json'), 'w'), indent=1, default=str)
    print('[p053 e1] DONE', json.dumps({k: v for k, v in rep.items() if k != 'mol'}, default=str), flush=True)
    assert not bad and rep['e1_counts_ok'], rep


if __name__ == '__main__':
    main()
