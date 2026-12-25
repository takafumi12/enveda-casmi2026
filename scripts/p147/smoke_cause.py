"""PROP-147 段 4 の smoke (p147-smoke) の答えの一致の不一致 (A の表・engine 1 / PubChem の list) を addendum p147-rule-smk-a の規則 1〜3 で切り分ける。

規則 (rule.json の addenda p147-rule-smk-a、切り分けの前に固定。PROP-149 §6.2 の規則の写し + list の分子):
  1. NB のセルの source が参照 (δ_R の smoke の NB 87bea85b) と違うのは make_nb.py が替えたセルだけ
     (B の 4 欄 = 1・21・41・51・55、p147ap = 1・21・51・55)。cell 1 は markdown、他は A の表・list を書くセル (8・10・19) より後ろ
  2. A の表で W′ を超える差 (A_a の |差| ≥ 4e-15・A_a_rank・A_a_inB・n_B) のある分子と、eng_lists*.json・pc_lists*.json で値が違う分子の和集合が、
     全部、既知の 2 源 (同じ極性で最多の adduct が同点の分子 / |lib| < 1e-9 の行の順の入れ替わりがある分子) のどちらかに入る
  3. その分子が区画の 2% 以下
読むもの (書き換えない): data/processed/{p136/smoke_d,p147/smoke/<欄>}/<区画>/ の run.json の NB・kroot/kaggle/working/{p121/A.parquet,
  eng_lists*.json,pc_lists*.json}・入力の test.parquet
→ experiments/evidence/p147-smoke/<欄>/mismatch_cause.json (分子の数と id だけ。SMILES・値の表は書かない)
使い方: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p147/smoke_cause.py <欄>
"""
import collections, hashlib, json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
K = sys.argv[1]
assert K in ('p147b2', 'p147b2o', 'p147b3n', 'p147b3c', 'p147ap'), K
EV = os.path.join(ROOT, 'experiments/evidence/p147-smoke', K)
RUNS = {'ref': 'p136/smoke_d', 'new': f'p147/smoke/{K}'}
LANES = ['visible', 'mm2a_0', 'mm2a_1']
ABS, NEAR0, MOL_LINE = 4e-15, 1e-9, 0.02
CHANGED = {1, 21, 51, 55} if K == 'p147ap' else {1, 21, 41, 51, 55}
WRITERS = (8, 10, 19)   # A の表・engine 1・PubChem の list を書くセル (参照の NB で静的に確かめる)
JSONS = ('eng_lists.json', 'eng_lists_v5.json', 'pc_lists.json', 'pc_lists_v5.json')


def wk(r, l):
    return os.path.join(PR, RUNS[r], l, 'kroot/kaggle/working')


def nb_cells(r, l):
    nb = json.load(open(json.load(open(os.path.join(PR, RUNS[r], l, 'run.json')))['nb']))
    return [(c['cell_type'], hashlib.sha256(''.join(c['source']).encode()).hexdigest()[:12], ''.join(c['source'])) for c in nb['cells']]


def adduct_ties(r, l):
    te = pd.read_parquet(os.path.join(PR, RUNS[r], l, 'kroot/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'),
                         columns=['molecule_id', 'ionization_mode', 'adduct'])
    out = set()
    for m, g in te.groupby('molecule_id', sort=False):
        for _, h in g.groupby('ionization_mode'):
            v = collections.Counter(h.adduct).most_common()
            if len(v) > 1 and v[0][1] == v[1][1]:
                out.add(str(m))
    return out


def same_val(a, b):
    """json の値の比べ (dict の key の順は問わない、list の順は問う、float は |差| < ABS を同じとする)"""
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
            return True
        return abs(float(a) - float(b)) < ABS
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same_val(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_val(x, y) for x, y in zip(a, b))
    return a == b


def json_diff_mols(l):
    out = {}
    for f in JSONS:
        pa, pb = os.path.join(wk('ref', l), f), os.path.join(wk('new', l), f)
        assert os.path.isfile(pa) and os.path.isfile(pb), ('list の file が無い', l, f)
        a, b = json.load(open(pa)), json.load(open(pb))
        assert set(a) == set(b), ('list の分子の集合が違う', l, f, len(a), len(b))
        out[f] = sorted(str(m) for m in a if not same_val(a[m], b[m]))
    return out


def main():
    out = dict(prop='PROP-147', id='p147-smoke', kernel=K, rule='p147-rule-smk-a (rule.json の addenda)',
               what='答えの一致の A の表・list の不一致の切り分け (規則 1〜3)', params=dict(abs=ABS, near0=NEAR0, mol_line=MOL_LINE), runs=RUNS,
               changed_cells=sorted(CHANGED), writer_cells=list(WRITERS))
    lanes = {}
    # R3 (addendum のレビュー 11-17): 器の答えの一致 (answer_match_all.json) で不一致の file・列が、ここで比べる file・4 列に収まることを確かめる
    # (別の列・file が揺れたときに規則 2 が黙って通らないように)
    am = json.load(open(os.path.join(EV, 'answer_match_all.json')))
    A_COLS = {'A_a', 'A_a_rank', 'A_a_inB', 'n_B'}
    for l in LANES:
        fs = am['pairs'][l]['files']
        mis = {f for f, v in fs.items() if v['kind'] == 'mismatch'}
        assert mis <= {'p121/A.parquet', *JSONS}, ('比べない file の不一致', K, l, sorted(mis))
        if 'p121/A.parquet' in mis:
            cols = set(fs['p121/A.parquet'].get('bad', {}))
            assert cols and cols <= A_COLS, ('A の表の比べない列の不一致', K, l, sorted(cols))
    out['r3_answer_match_cols_ok'] = True
    for l in LANES:
        c_ref, c_new = nb_cells('ref', l), nb_cells('new', l)
        diff = [i for i in range(max(len(c_ref), len(c_new))) if i >= len(c_ref) or i >= len(c_new) or c_ref[i][:2] != c_new[i][:2]]
        writers_ok = all(any(w in c_ref[i][2] for w in ('A.parquet', 'eng_lists', 'pc_lists')) for i in WRITERS)
        later = all(i > max(WRITERS) for i in diff if i != 1)
        r1 = (len(c_new) == len(c_ref) and set(diff) <= CHANGED and c_new[1][0] == 'markdown' and writers_ok and later)
        A = pd.read_parquet(os.path.join(wk('ref', l), 'p121/A.parquet'), columns=['molecule_id', 'key', 'n_B', 'A_a', 'A_a_rank', 'A_a_inB', 'lib', 'lib_rank'])
        B = pd.read_parquet(os.path.join(wk('new', l), 'p121/A.parquet'), columns=A.columns.tolist())
        assert len(A) == len(B) and (A.molecule_id.values == B.molecule_id.values).all() and (A.key.values == B.key.values).all(), '行の並びが違う'
        a64, b64 = A.A_a.values.astype('float64'), B.A_a.values.astype('float64')
        bad = (np.abs(a64 - b64) >= ABS) | (A.A_a_rank.values != B.A_a_rank.values) | (A.A_a_inB.values != B.A_a_inB.values) | (A.n_B.values != B.n_B.values)
        a_mols = set(A.molecule_id[bad].astype(str))
        jd = json_diff_mols(l)
        j_mols = set().union(*jd.values())
        bad_mols = a_mols | j_mols
        l0 = (A.lib_rank.values != B.lib_rank.values) & (np.abs(A.lib.values) < NEAR0) & (np.abs(B.lib.values) < NEAR0)
        lib0_mols = set(A.molecule_id[l0].astype(str))
        lib_other = (A.lib_rank.values != B.lib_rank.values) & ~l0
        ties = adduct_ties('new', l)
        assert ties == adduct_ties('ref', l), '区画の入力が参照と違う'
        unexplained = sorted(bad_mols - ties - lib0_mols)
        n_mol = int(A.molecule_id.nunique())
        assert n_mol > 0 and len(A) > 0, '区画の A の表が空'
        r2 = len(unexplained) == 0
        r3 = len(bad_mols) <= MOL_LINE * n_mol
        lanes[l] = dict(n_cells=dict(ref=len(c_ref), new=len(c_new)), cell_diff=diff, writers_ok=writers_ok, rule1=bool(r1),
                        n_mol=n_mol, n_rows=int(len(A)), A_bad_rows=int(bad.sum()), A_bad_mols=sorted(a_mols), json_diff_mols=jd,
                        bad_mols=sorted(bad_mols), n_adduct_tie_mols=len(ties), lib0_swap_mols=len(lib0_mols),
                        lib_rank_diff_not_near0_rows=int(lib_other.sum()),
                        bad_mols_in_tie=sorted(bad_mols & ties), bad_mols_in_lib0=sorted(bad_mols & lib0_mols),
                        unexplained=unexplained, rule2=bool(r2), bad_mol_frac=round(len(bad_mols) / n_mol, 4), rule3=bool(r3),
                        A_a_max_abs=float(np.abs(a64 - b64).max()))
    out['lanes'] = lanes
    out['pass_'] = all(v['rule1'] and v['rule2'] and v['rule3'] for v in lanes.values())
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'mismatch_cause.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p147 smoke_cause]', K, json.dumps({l: dict(r1=d['rule1'], r2=d['rule2'], r3=d['rule3'], bad=len(d['bad_mols']), frac=d['bad_mol_frac'],
                                                       unexplained=d['unexplained']) for l, d in lanes.items()}, ensure_ascii=False))
    print('pass_', out['pass_'], flush=True)
    sys.exit(0 if out['pass_'] else 1)


if __name__ == '__main__':
    main()
