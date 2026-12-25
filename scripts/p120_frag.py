"""PROP-120 段 1b の fraggap (CPU、.venv_fwd): GL も有限の ICE も無い分子だけ、A の集合の全候補に MetFrag-lite の点を付ける
(v5 の NB cell 29 と同じ規則・同じ frag_rescore (NB の FRAG_SRC を data/processed/p120/frag_rescore.py に書き出したもの)・spectrum は先頭 16 本)。
  9 lane: GL・ICE の有無は v5 の保存 (NB の範囲、p120_glice.lane_saved) で決める
  h・h_c1: p120_glice の出力 (chunk) で GL も ICE も付かなかった分子
出力: data/processed/p120/frag/<lane>.json ({mid: {smiles: score}})
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p120_frag.py --lanes ...
"""
import argparse, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import p114_spec as SP  # noqa: E402

OUT = os.path.join(SP.PR, 'p120/frag')
_G = {}


def _work(task):
    mid, spec, cands = task
    if 'fr' not in _G:
        sys.path.insert(0, os.path.join(SP.PR, 'p120'))
        import frag_rescore
        frag_rescore.warmup()
        _G['fr'] = frag_rescore; _G['cache'] = {}
    try:
        sc = _G['fr'].score_molecule(spec, cands, cache=_G['cache'])
    except Exception as e:
        return mid, None, repr(e)
    return mid, {s: float(v) for s, v in zip(cands, sc) if v is not None}, None


def main():
    import multiprocessing as mp
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', required=True)
    a = ap.parse_args()
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for lane in a.lanes.split(','):
        A = pd.read_parquet(SP.rp(f'p120/smi/{lane}.parquet'))
        A = A[A.smiles.notna()]
        from p120_glice import H_TE
        if lane in H_TE:
            cov = set()
            dirs = sorted(glob.glob(os.path.join(SP.rp(f'p120/glice/{lane}'), 'c*')))
            assert dirs and all(os.path.exists(os.path.join(d, 'control.json')) for d in dirs), f'{lane}: glice が済んでいない'
            for d in dirs:
                for nm in ('gl_out.json', 'ice_out.json'):
                    cov |= {m for m, dd in json.load(open(os.path.join(d, nm))).items() if dd}
            te = pd.read_parquet(os.path.join(SP.PR, H_TE[lane]))
        else:
            from p120_glice import lane_saved  # noqa: F811
            sp, _, _, app_gl, app_ice = lane_saved(lane)
            cov = app_gl | app_ice
            te = pd.read_parquet(os.path.join(sp['comp'], 'test.parquet'))
        te['molecule_id'] = te.molecule_id.astype(str)
        by = {m: g for m, g in te.groupby('molecule_id', sort=False)}
        tasks = []
        for m, g in A.groupby('molecule_id', sort=False):
            m = str(m)
            if m in cov or m not in by:
                continue
            c = [s for s in dict.fromkeys(g.smiles.tolist()) if s and s != 'CCO']
            if len(c) < 2:
                continue
            spec = [dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                         adduct=r.adduct, prec=float(r.precursor_mz), mode=1 if r.ionization_mode == 'positive' else -1)
                    for r in by[m].itertuples()][:16]
            tasks.append((m, spec, c))
        out, fail = {}, []
        with mp.get_context('fork').Pool(nw) as P:
            for m, d, err in P.imap_unordered(_work, tasks, chunksize=1):
                if d is None:
                    fail.append((m, err))
                else:
                    out[m] = d
        n_mol = A.molecule_id.nunique()
        print(f'[p120 frag] {lane}: 分子 {n_mol}・GL/ICE の付く分子 {len(cov & set(A.molecule_id.astype(str)))}・frag の対象 {len(tasks)}・点あり {sum(1 for d in out.values() if d)}・失敗 {len(fail)}', flush=True)
        assert len(fail) <= 0.05 * max(len(tasks), 1), (lane, fail[:3])
        fo = SP.rp(f'p120/frag/{lane}.json'); os.makedirs(os.path.dirname(fo), exist_ok=True)
        json.dump(out, open(fo, 'w'))


if __name__ == '__main__':
    main()
