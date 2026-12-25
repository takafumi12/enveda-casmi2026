"""PROP-042: A+p4 (scripts/p033_make_nb_a4.py の出力 = 提出した casmi26-p033-a4b-src v2 と同じセル) の cell 19 に samanyu v14 の 2 行を足す。

採点経路の変更 (cell 19 = 融合と最終の並べ替え、出現数を assert):
  ① `(ice if CELL19_ICE else {})` の 1 か所目 → `(ice if (CELL19_ICE or not gl_of(mid)) else {})` (GL の点が無い分子だけ ICE)
  ② `def fuse2(..., n=40)` → `n=80`
採点経路の外: cell 19 の except に counter (N_C19_FAIL)、cell 19 の直後に PROP-042 の健全性セル、既存の健全性セルの
「融合後の並べ替え数 ≤ GLACIER の採点分子数」の上限に ① が効きうる分子数を足す (① で ICE だけの並べ替えが加わるため)。
usage: .venv/bin/python scripts/p042_make_nb.py --out <dir> --slug <kernel slug>
"""
import argparse, hashlib, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell

TAG = '# [PROP-042 追加'
Q1 = ("(ice if CELL19_ICE else {})", "(ice if (CELL19_ICE or not gl_of(mid)) else {})")
Q2 = ("def fuse2(v_smis, e_smis, e_keys, n=40):", "def fuse2(v_smis, e_smis, e_keys, n=80):")
FAIL_OLD = "                    print('fused ICE rerank failed', mid, repr(ex))\n"
FAIL_NEW = FAIL_OLD + "                    N_C19_FAIL += 1  # [PROP-042 追加] 黙って元の順に戻る経路を数える (採点経路は変えない)\n"
ENG_OLD = "if ENG:\n    v4 = pd.read_csv('submission.csv')\n"
ENG_NEW = "N_C19_FAIL = 0  # [PROP-042 追加]\n" + ENG_OLD
HB_OLD = "if _n_ice > (_H['gl_n_scored'] or 0): _bad.append"
HB_NEW = "if _n_ice > (_H['gl_n_scored'] or 0) + P42_H['q1_eligible']: _bad.append"   # [PROP-042] ① の ICE だけの並べ替えを上限に足す

HEALTH = '''# [PROP-042 追加] ① (GL の点が無い分子だけ ICE)・② (FUSE_N 80) の健全性 — 記録してから assert。採点の経路は変えない
import inspect as _insp
_ad = {}
for _m, _a in zip(te.molecule_id.astype(str), te.adduct.astype(str)):
    _ad.setdefault(_m, set()).add(_a)
_n_mna = int(sum(1 for s in _ad.values() if '[M+H]+' not in s and '[M+Na]+' in s))    # [M+H]+ が無く [M+Na]+ がある分子 (① が届きうる)
_fin = dict(zip(fs.molecule_id.astype(str), fs.smiles))
_elig = _chg = 0
for _mid, _s in zip(v4.molecule_id, v4.smiles):
    _e = ENG.get(str(_mid)); _ice = ICE_SCORES.get(str(_mid), {}) if isinstance(ICE_SCORES, dict) else {}
    if not (_e and _e.get('smiles') and _ice) or gl_of(_mid):
        continue
    _vs = [x for x in _s.split(';') if x and x != 'CCO']
    _fsm, _fk, _ = fuse2(_vs, _e['smiles'], _e['keys'])
    _grp = {}
    for _x, _k in zip(_fsm, _fk):
        _v = _ice.get(_x)
        if _v is None:
            _v = _ice.get(_k)
        if _v is not None:
            _grp[_form2(_x)] = _grp.get(_form2(_x), 0) + 1
    if max(_grp.values(), default=0) >= 2:
        _elig += 1
        _chg += int(_fin.get(str(_mid), '').split(';')[:25] != _fsm[:25])
P42_H = dict(fuse_n_default=_insp.signature(fuse2).parameters['n'].default, n_c19_fail=int(N_C19_FAIL),
             n_mol_mh_absent_mna=_n_mna, q1_eligible=_elig, q1_changed_top25=_chg)
json.dump(P42_H, open('p042_health.json', 'w'), indent=1)
print('[p042] HEALTH', json.dumps(P42_H), flush=True)
_p42_bad = []
if P42_H['fuse_n_default'] != 80: _p42_bad.append('fuse2 の既定 n が 80 でない')
if P42_H['n_c19_fail'] != 0: _p42_bad.append(f"cell 19 の except が {P42_H['n_c19_fail']} 回")
if _sig != '654e030e4173780e945252b4a5adf70b' and _n_mna >= 5 and _elig < 1: _p42_bad.append('hidden で ① が効きうる分子が 0')
print('[p042] HEALTH_FAIL' if _p42_bad else '[p042] HEALTH_OK', _p42_bad)
assert not _p42_bad, _p42_bad
'''


def src(c):
    return ''.join(c['source'])


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sub(s, old, new, n=1, nth=None):
    assert s.count(old) == n, (old[:70], s.count(old), n)
    if nth is None:
        return s.replace(old, new)
    i = -1
    for _ in range(nth + 1):
        i = s.index(old, i + 1)
    return s[:i] + new + s[i + len(old):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    d = tempfile.mkdtemp(prefix='p042_a4_')
    subprocess.run([sys.executable, os.path.join(HERE, 'p033_make_nb_a4.py'), '--out', d, '--slug', a.slug], check=True, stdout=subprocess.DEVNULL)
    nb = json.load(open(os.path.join(d, 'casmi26-p033-a4.ipynb')))
    md = json.load(open(os.path.join(d, 'kernel-metadata.json')))
    cells = nb['cells']
    i19 = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and 'CELL19_ICE = False' in src(c) and 'def fuse2' in src(c)]
    ih = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and src(c).startswith('# [PROP-026 追加] 段の健全性')]
    assert len(i19) == 1 and len(ih) == 1, (i19, ih)
    c19 = src(cells[i19[0]])
    n19 = sub(c19, Q1[0], Q1[1], n=2, nth=0)
    n19 = sub(n19, Q2[0], Q2[1])
    n19 = sub(n19, FAIL_OLD, FAIL_NEW)
    n19 = sub(n19, ENG_OLD, ENG_NEW)
    n19 = '# [PROP-042 置換: cell 19 に ① GL の点が無い分子だけ ICE・② FUSE_N 80 (samanyu v14 と同じ 2 行)]\n' + n19
    h = src(cells[ih[0]])
    nh = sub(h, HB_OLD, HB_NEW)
    for s in (n19, nh, HEALTH):
        compile(s, 'cell', 'exec')
    out = []
    for i, c in enumerate(cells):
        if i == i19[0]:
            out += [code_cell(n19), code_cell(HEALTH)]
        elif i == ih[0]:
            out.append(code_cell(nh))
        else:
            out.append(c)
    base_kept = [sha(src(c)) for i, c in enumerate(cells) if i not in (i19[0], ih[0])]
    kept = [sha(src(c)) for c in out if not src(c).startswith(TAG) and src(c) not in (n19, nh)]
    assert kept == base_kept, '土台のセルが変わった'
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p042.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False)   # src 方式: CPU のみで置く
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    import difflib
    diff = ''.join(difflib.unified_diff(c19.splitlines(True), n19.splitlines(True), 'a4_cell19', 'p042_cell19')) + \
        ''.join(difflib.unified_diff(h.splitlines(True), nh.splitlines(True), 'a4_health', 'p042_health'))
    open(os.path.join(a.out, 'diff_vs_a4.txt'), 'w').write(diff)
    info = dict(arm='A+p4+q1+q2', slug=a.slug, base='p033_make_nb_a4.py', n_cells_base=len(cells), n_cells_out=len(out),
                replaced={'cell19': dict(orig=sha(c19), new=sha(n19)), 'health': dict(orig=sha(h), new=sha(nh))}, added=[sha(HEALTH)])
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
