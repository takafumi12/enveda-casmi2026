"""PROP-062: 攻めの本線 (push 済みの src の NB) に「式をまたぐ GLACIER、1 位だけ替える (N0F2)」を足した提出 NB を作る。

採点経路の変更 (stereo 除去セルの直前に 1 セル足す。既存セルは無改変を sha256 で assert):
  cell 19 の出力 (submission.csv) の各分子で、cell 15 で GL の点が付いた分子 (`gl_of`) の上位 10 本を、2 回目の
  `gl_fuse.run_gl` (同じ runner・[M+H]+ の spectrum だけ・workdir gl_work2・予算 1,200 s) で全部点付けし直し、
  上位 3 本のうち 1 位と (中性化した) 式が違い z(GL) が最大の候補が 1 位より 1.0 以上高ければ 1 位へ (間は 1 つ下げる)。
  z は上位 10 本の点の分子内の標本 z (gl_fuse._z、点 < 2 なら動かさない)、電荷の残る候補・点の欠測は動かさない。
  = scripts/p062_g01.py の N0F2 (手元の G0-1b、ledger p062-g01) と同じ規則
採点経路の外: その直後に健全性セル (件数・点付け率・動いた分子・1 分子の再計算の一致)。既存の変数 (items・gl_items・
  GL_SCORES・gl_stats) は書き換えない (段の健全性セルが読む)。
usage: .venv/bin/python scripts/p062_make_nb.py --out data/processed/kaggle_push/casmi26-p062-src --slug casmi26-p062-src [--base <src dir>]
"""
import argparse, glob, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell

TAG = '# [PROP-062 追加'
BASE_DEFAULT = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p059-src')   # LB 0.440 の版の置き場
STEREO_HEAD = '# [PROP-026 追加] 採点経路の唯一の改変 = stereo 除去の後処理'

XF = '''# [PROP-062 追加 (採点経路)] 式をまたぐ GLACIER: 1 位だけ式違いに替える (N0F2、ledger p062-g01)
import math
from rdkit.Chem.MolStandardize import rdMolStandardize as _r62
_UN62 = _r62.Uncharger()
def _neu62(s):
    """中性化した分子式と、電荷が残るか。parse 不能は (s, True) = 動かさない"""
    m = _Ch2.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None:
        return s, True
    try:
        u = _UN62.uncharge(_Ch2.Mol(m))
    except Exception:
        u = m
    return _CMF2(u), any(a.GetFormalCharge() != 0 for a in u.GetAtoms())
def p62_f2(L, g, top=10, delta=1.0):
    """L: 最終 list (SMILES)、g: {SMILES: GL の点}。新しい list を返す (動かなければ L のまま)"""
    n = len(L)
    if n < 2:
        return L
    T = list(range(min(top, n)))
    v = [g.get(L[i]) for i in T]
    fin = [x is not None and math.isfinite(x) for x in v]
    if sum(fin) < 2:
        return L
    z = gl_fuse._z([x if f else None for x, f in zip(v, fin)])
    nc = [_neu62(L[i]) for i in T]
    gt = [z[k] if fin[k] and not nc[k][1] else None for k in range(len(T))]
    if gt[0] is None:
        return L
    best = [(gt[k], -k, k) for k in (1, 2) if k < len(T) and nc[k][0] != nc[0][0] and gt[k] is not None]
    if not best:
        return L
    gb, _, k = max(best)
    if gb - gt[0] >= delta:
        return [L[k]] + L[:k] + L[k + 1:]
    return L
P62 = dict(status='not run', n_mol_gl=0, n_items=0, n_cand=0, n_scored=0, n_moved=0, seconds=0.0)
P62_LISTS = {}
_t62 = time.time()
_s62 = pd.read_csv('submission.csv')
_L62 = {str(m): [x for x in s.split(';') if x and x != 'CCO'] for m, s in zip(_s62.molecule_id, _s62.smiles.fillna(''))}
_c62 = {m: L[:10] for m, L in _L62.items() if len(L) >= 2 and gl_of(m)}
P62['n_mol_gl'] = len(_c62)
GL2_SCORES = {}
if _c62:
    _p62_items = ice_fuse.build_ice_input(te, _c62)
    _p62_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in _p62_items]
    _p62_items = [it for it in _p62_items if it['spectra']]
    P62['n_items'] = len(_p62_items); P62['n_cand'] = sum(len(it['cands']) for it in _p62_items)
    gc.collect(); torch.cuda.empty_cache()
    GL2_SCORES = gl_fuse.run_gl(GL_PKG, _p62_items, workdir='/kaggle/working/gl_work2', device='cuda', budget_s=1200,
                                site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'))
    P62['n_scored'] = sum(v is not None for d in GL2_SCORES.values() for v in d.values())
    P62['status'] = 'ok' if P62['n_scored'] else 'no scores'
_o62 = []
for _m, _s in zip(_s62.molecule_id, _s62.smiles.fillna('')):
    L = _L62[str(_m)]
    g = {k: v for k, v in (GL2_SCORES.get(str(_m)) or {}).items() if v is not None} if str(_m) in _c62 else {}
    L2 = p62_f2(L, g) if g else L
    P62['n_moved'] += int(L2 != L)
    if L2 != L:
        P62_LISTS[str(_m)] = (L[:3], L2[:3])
    _o62.append((_m, ';'.join(L2[:25]) if L2 else 'CCO'))
_fs62 = pd.DataFrame(_o62, columns=['molecule_id', 'smiles'])
assert len(_fs62) == len(_s62) and (_fs62.molecule_id.values == _s62.molecule_id.values).all()
assert _fs62.smiles.map(lambda s: len(s.split(';'))).max() <= 25
_fs62.to_csv('submission.csv', index=False)
P62['seconds'] = round(time.time() - _t62, 1)
print('[p062] XF', json.dumps(P62), flush=True)
'''

HEALTH = '''# [PROP-062 追加] 式をまたぐ GLACIER の健全性 — 記録してから assert。採点の経路は変えない
_p62_bad = []
if P62['n_mol_gl'] and P62['status'] != 'ok': _p62_bad.append(f"2 回目の GL が点を返さない ({P62['status']})")
if P62['n_cand'] and P62['n_scored'] < 0.9 * P62['n_cand']: _p62_bad.append(f"点付け率 < 0.9 ({P62['n_scored']}/{P62['n_cand']})")
if _sig != '654e030e4173780e945252b4a5adf70b' and P62['n_mol_gl'] < 0.5 * te.molecule_id.nunique(): _p62_bad.append('hidden で GL の届く分子が半数未満')
_chk62 = 0
for _m, (_a, _b) in list(P62_LISTS.items())[:20]:          # 動いた分子: 新しい 1 位は元の 2-3 位、式が違う
    _chk62 += int(_b[0] in _a[1:3] and _neu62(_b[0])[0] != _neu62(_a[0])[0])
if _chk62 != min(20, len(P62_LISTS)): _p62_bad.append('動いた分子の新しい 1 位が規則と合わない')
P62_H = dict(P62, n_checked=_chk62, moved_examples=dict(list(P62_LISTS.items())[:3]))
json.dump(P62_H, open('p062_health.json', 'w'), indent=1)
print('[p062] HEALTH', json.dumps(P62_H), flush=True)
print('[p062] HEALTH_FAIL' if _p62_bad else '[p062] HEALTH_OK', _p62_bad)
assert not _p62_bad, _p62_bad
'''


def src(c):
    return ''.join(c['source'])


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    ap.add_argument('--base', default=BASE_DEFAULT)
    a = ap.parse_args()
    nbf = sorted(glob.glob(os.path.join(a.base, '*.ipynb')))
    assert len(nbf) == 1, nbf
    nb = json.load(open(nbf[0]))
    md = json.load(open(os.path.join(a.base, 'kernel-metadata.json')))
    cells = nb['cells']
    ist = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and src(c).startswith(STEREO_HEAD)]
    assert len(ist) == 1, ist
    assert not any(src(c).startswith(TAG) for c in cells), '既に PROP-062 のセルがある'
    for s in (XF, HEALTH):
        compile(s, 'cell', 'exec')
    out = cells[:ist[0]] + [code_cell(XF), code_cell(HEALTH)] + cells[ist[0]:]
    assert [sha(src(c)) for c in out if not src(c).startswith(TAG)] == [sha(src(c)) for c in cells], '土台のセルが変わった'
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p062.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False)   # src 方式: CPU のみで置く
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(arm='本線 + N0F2', slug=a.slug, base=a.base, base_nb_sha=sha(json.dumps([src(c) for c in cells])),
                n_cells_base=len(cells), n_cells_out=len(out), added=dict(xf=sha(XF), health=sha(HEALTH)), insert_before=ist[0])
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
