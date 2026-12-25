"""PROP-145 の smoke (p145-smoke) の答えの不一致 (mm2a_0) と identity_vs_143 の不通過の原因の切り分け。

問い: 不一致は 145 の差分 (cell 1 の markdown・cell 21・51・55) 由来か、上流の run ごとの揺れか。
読むもの (どれも smoke の出力、書き換えない):
  data/processed/{p136/smoke_d,p143/smoke,p145/smoke}/<区画>/kroot/kaggle/working/ の
  p121/lists_c12.pkl (cell 19 の入口の BASE・PC・ENG)・p096_qz.npz・eng_lists_v5.json・pc_lists_v5.json・p121/A.parquet・p128/ctab.parquet
  と各 run.json の NB (cell ごとの source の sha)
→ experiments/evidence/p145-smoke/mismatch_cause.json (分子の id と数だけ、SMILES・値の表は書かない)
使い方: smoke_cause.py
"""
import collections, hashlib, json, os, pickle, subprocess, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p145-smoke')
RUNS = {'p136d': 'p136/smoke_d', 'p143': 'p143/smoke', 'p145': 'p145/smoke'}
LANES = ['visible', 'mm2a_0', 'mm2a_1']
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]
EL = ['e1__el_c', 'e1__el_n', 'e1__el_o', 'e1__el_sum']


def wk(r, l):
    return os.path.join(PR, RUNS[r], l, 'kroot/kaggle/working')


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()[:10] if os.path.isfile(p) else None


def nb_cells(r, l):
    nb = json.load(open(json.load(open(os.path.join(PR, RUNS[r], l, 'run.json')))['nb']))
    return [(c['cell_type'], hashlib.sha256(''.join(c['source']).encode()).hexdigest()[:12]) for c in nb['cells']]


def adduct_ties(l):
    te = pd.read_parquet(os.path.join(PR, RUNS['p145'], l, 'kroot/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'),
                         columns=['molecule_id', 'ionization_mode', 'adduct'])
    out = {}
    for m, g in te.groupby('molecule_id', sort=False):
        for _, h in g.groupby('ionization_mode'):
            v = collections.Counter(h.adduct).most_common()
            if len(v) > 1 and v[0][1] == v[1][1]:
                out[str(m)] = sorted(a for a, n in v if n == v[0][1])
    return out


def hashseed_demo(pairs):
    """engine 1 (casmi/engine.py:356 `ad = max(set(adducts), key=adducts.count)`) の同点の選びが PYTHONHASHSEED で変わるか"""
    code = ('import json,sys\nP=json.loads(sys.argv[1])\n'
            'print(json.dumps([max(set(p*2), key=(p*2).count) for p in P]))')
    res = {}
    for s in range(6):
        o = subprocess.run([sys.executable, '-c', code, json.dumps(pairs)], env=dict(os.environ, PYTHONHASHSEED=str(s)),
                           capture_output=True, text=True, check=True)
        res[s] = json.loads(o.stdout)
    return {' / '.join(p): sorted(set(res[s][i] for s in res)) for i, p in enumerate(pairs)}


def main():
    out = dict(prop='PROP-145', id='p145-smoke', what='答えの一致 (mm2a_0 の mismatch) と smoke_final の identity_vs_143 の不通過の原因')
    # (1) NB の差分の位置: cell 2〜20 (A・engine 1・2・PubChem・cell 19 の A の子) は 136d・143・145 で同じ source
    c = {r: nb_cells(r, 'mm2a_0') for r in RUNS}
    diff_145_143 = [i for i, (a, b) in enumerate(zip(c['p145'], c['p143'])) if a != b]
    out['nb_cells'] = dict(n=len(c['p145']), diff_145_vs_143=diff_145_143, cell1_type=c['p145'][1][0],
                           cells_2_20_same_136d_143_145=c['p136d'][2:21] == c['p143'][2:21] == c['p145'][2:21])
    # (2) 上流の入力と cell 19 の入口
    up = {}
    for l in LANES:
        u = {f: {r: md5(os.path.join(wk(r, l), f)) for r in ('p143', 'p145')} for f in ('p096_qz.npz', 'eng_lists_v5.json')}
        A = pickle.load(open(os.path.join(wk('p143', l), 'p121/lists_c12.pkl'), 'rb'))
        B = pickle.load(open(os.path.join(wk('p145', l), 'p121/lists_c12.pkl'), 'rb'))
        lc = {k: sorted(m for m in A[k] if repr(A[k][m]) != repr(B[k].get(m))) for k in ('BASE', 'PC', 'ENG')}
        pa = json.load(open(os.path.join(wk('p143', l), 'pc_lists_v5.json'))); pb = json.load(open(os.path.join(wk('p145', l), 'pc_lists_v5.json')))
        up[l] = dict(md5=u, pc_lists_v5_same_content=pa == pb, lists_c12_diff_mols=lc)
    out['upstream'] = up
    # (3) 揺れの源 1: engine 1 の merged の adduct の同点 (set の順 = PYTHONHASHSEED)
    ties = {l: adduct_ties(l) for l in LANES}
    pairs = sorted({tuple(v) for t in ties.values() for v in t.values()})
    out['adduct_tie'] = dict(code='casmi26-v3-models/code/casmi/engine.py:356 `ad = max(set(adducts), key=adducts.count)` (v4b も同じ。pc_runner の molecule_logits は first occurrence で決定的)',
                             ties=ties, hashseed_choice=hashseed_demo([list(p) for p in pairs]))
    # (4) ctab: el の差のある分子と identity の残差 (上流が同じ分子だけで)
    idn = {}
    for l in LANES:
        N = pd.read_parquet(os.path.join(wk('p145', l), 'p128/ctab.parquet')); O = pd.read_parquet(os.path.join(wk('p143', l), 'p128/ctab.parquet'))
        k = ['molecule_id', 'key', 'smiles']
        M = N.merge(O, on=k, suffixes=('_n', '_o'))
        d = np.stack([M[f'raw_{s}_n'] - M[f'raw_{s}_o'] - 0.15 * M.pop0 for s in SEEDS], 1)
        ad = np.abs(d).max(1)
        el = np.zeros(len(M), bool)
        for cc in EL:
            el |= ~np.isclose(M[cc + '_n'], M[cc + '_o'], rtol=0, atol=1e-9)
        elm = sorted(set(M.loc[el, 'molecule_id'].astype(str)))
        moved = set(elm) | set(up[l]['lists_c12_diff_mols']['BASE']) | set(up[l]['lists_c12_diff_mols']['ENG']) | set(up[l]['lists_c12_diff_mols']['PC'])
        # A の表が違う分子 (A_a・n_B)
        Aa = pd.read_parquet(os.path.join(wk('p143', l), 'p121/A.parquet'), columns=['molecule_id', 'A_a', 'n_B', 'lib'])
        Ab = pd.read_parquet(os.path.join(wk('p145', l), 'p121/A.parquet'), columns=['molecule_id', 'A_a', 'n_B', 'lib'])
        assert len(Aa) == len(Ab)
        adiff = (~np.isclose(Aa.A_a.values, Ab.A_a.values, rtol=0, atol=4e-15)) | (Aa.n_B.values != Ab.n_B.values)
        amol = sorted(set(Aa.loc[adiff, 'molecule_id'].astype(str)))
        moved |= set(amol)
        clean = ~M.molecule_id.astype(str).isin(moved).values
        bad = ad > 1e-3
        idn[l] = dict(rows_matched=int(len(M)), bad_rows=int(bad.sum()), bad_mols=sorted(set(M.loc[bad, 'molecule_id'].astype(str))),
                      el_diff_mols=elm, el_diff_mols_with_adduct_tie=[m for m in elm if m in ties[l]],
                      A_diff_mols=amol, A_diff_mols_with_adduct_tie=[m for m in amol if m in ties[l]],
                      clean_rows=int(clean.sum()), clean_max_abs=float(ad[clean].max()) if clean.any() else None,
                      clean_bad_rows=int((bad & clean).sum()))
    out['identity_by_upstream'] = idn
    out['reading'] = [
        '145 の差分は cell 21・51・55 (と cell 1 の markdown) だけで、答えの一致で比べる 3 file を書く cell 8・10・17・19 は 136d・143・145 で同じ source、入力 (p096_qz・pc_lists_v5・eng_lists_v5) も同じ',
        '揺れの源 1: engine 1 (cell 17) が merged の adduct を max(set(adducts), key=count) で選ぶ。同点の分子では set の順 = PYTHONHASHSEED (run ごとの乱数) で選びが替わり、el 特徴と engine 1 の点が動く (mm2a_0 の M2A_00027・00195、visible の m_068354、mm2a_1 の 2 分子)',
        '揺れの源 2: |lib| < 1e-9 の行の順の入れ替わり (W′ の揺れ) が A の頭の lib_rank を通して A_a を ~1e-4 動かし、B の切りの境の行が入れ替わる (mm2a_0 の 222・318・498・951)',
        '上流が同じ分子だけで見ると raw_145 − raw_143 − 0.15·pop0 の残差は線 1e-3 の内 (clean_max_abs) = off の 1 項の配線は合っている',
    ]
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'mismatch_cause.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(dict(nb=out['nb_cells'], up={l: up[l]['lists_c12_diff_mols'] for l in LANES},
                          idn={l: {k: v for k, v in idn[l].items() if k in ('bad_rows', 'el_diff_mols', 'el_diff_mols_with_adduct_tie', 'A_diff_mols', 'clean_max_abs', 'clean_bad_rows')} for l in LANES},
                          hs=out['adduct_tie']['hashseed_choice']), ensure_ascii=False))


if __name__ == '__main__':
    main()
