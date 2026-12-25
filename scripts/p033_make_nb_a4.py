"""PROP-033 (b): A (PROP-029 の b421 複製、提出版 = casmi26-p029-b421s) に v180 の部品 p4 だけを足した NB を作る。

p4 = PubChem 昇格の条件を「pop 条件 or rel > 250」に (v180 の cell 17 の 1 行。部品解析 p033-parts-e180 で効く、p033-parts-mb116 で
pool 内の 1 位を奪う向き)。p3 (μ 0.25)・p5・p6 などほかの部品は入れない。
土台は scripts/p029_make_nb.py --mode submit --rdkit-main 2025.03.6 の出力 (= 提出した b421s v1 と同じセル)。土台のセルは sha256 で
無改変を assert し、例外は b421 の cell 17 の 1 行の置き換えだけ (v180 の同じ行と文字列一致を assert)。
足すセル: 先頭に GPU ガード (p032_guard.py)、cell 17 の直後に配線検査 (commit のみ: library の gate を外して PubChem list に
旧・新の昇格条件を当て、新 = 旧 ∪ {rel > 250} になっていること)。
usage: .venv/bin/python scripts/p033_make_nb_a4.py --out <dir> --slug <kernel slug>
"""
import argparse, hashlib, json, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p029_make_nb as p029
from p032_guard import GUARD_CELL

V180 = os.path.join(ROOT, 'data/external/pub433/rajrajak99__casmi26-apex-v180-sovereign-titan/v1.ipynb')
TAG = '# [PROP-033 追加'
OLD = "        if S is not None and float(S) > S_TAU and pop_top >= POP_TAU:\n"
NEW = ("        # Skomuro LB 0.403 Rule: Promote on Popularity OR Structure-Evidence Margin!\n"
       "        # rel > 250 captures confident PubChem outliers that popularity alone misses\n"
       "        if (S is not None and float(S) > S_TAU and pop_top >= POP_TAU) or (rel > 250.0):\n")
DOCKER = 'gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f'
DATASETS = ['kanekotakafumi/casmi26-p026-b420-assets', 'kanekotakafumi/casmi26-p026-pctier']

CHECK = '''# [PROP-033 追加] arm A+p4 の配線検査 (commit だけ。採点の経路は変えない)
# 可視 test は全分子が library 一致 (untouched) で昇格は動かない → library の gate を外し、PubChem list に旧・新の昇格条件を当てて数える
if not IS_RERUN:
    _n_old = _n_new = _n_rel = 0
    for _m in te.molecule_id.unique():
        _p = PC.get(_m)
        if _p is None or not _p['pc']:
            continue
        _rel = (_p['fz_top'] if _p.get('fz_top') is not None else _p['pc_fz'][0]) - _p['best_pool_fz'] if np.isfinite(_p['best_pool_fz']) else 1e9
        _S = _p.get('S'); _pt = float(_p.get('top_pop') or 0.0)
        _old = _S is not None and float(_S) > S_TAU and _pt >= POP_TAU
        _n_old += int(_old); _n_rel += int(_rel > 250.0); _n_new += int(_old or _rel > 250.0)
    _A4 = dict(n_mol=int(te.molecule_id.nunique()), promote_old=_n_old, promote_new=_n_new, rel_gt_250=_n_rel, merge=dict(stats))
    json.dump(_A4, open('p033_a4_check.json', 'w'), indent=1)
    print('[p033] A+p4 check', _A4, flush=True)
    assert _n_new >= _n_old and _n_new >= _n_rel and _n_new <= _n_old + _n_rel, _A4
'''


def src(c):
    return ''.join(c['source'])


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def build_base():
    d = tempfile.mkdtemp(prefix='p033a4_base_')
    argv = sys.argv
    sys.argv = ['p029_make_nb.py', '--mode', 'submit', '--out', d, '--rdkit-main', '2025.03.6']
    try:
        p029.main()
    finally:
        sys.argv = argv
    return json.load(open(os.path.join(d, 'casmi26-p029-b421.ipynb'))), json.load(open(os.path.join(d, 'nb_build.json')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    v180 = [src(c) for c in json.load(open(V180))['cells']]
    assert v180[17].count(NEW) == 1, 'v180 の cell 17 に p4 の行が無い'
    nb, info0 = build_base()
    base = nb['cells']
    orig_sha = info0['src_cell_sha256']
    pos = {orig_sha.index(sha(src(c))): i for i, c in enumerate(base) if sha(src(c)) in orig_sha}
    assert sorted(pos) == list(range(21)), sorted(pos)
    c17 = src(base[pos[17]])
    assert c17.startswith('# gated PubChem merge') and c17.count(OLD) == 1
    new17 = c17.replace(OLD, NEW).replace('# gated PubChem merge', '# [PROP-033 置換 A+p4: 昇格条件に or rel > 250 (v180 の cell 17 と同じ行)] gated PubChem merge', 1)
    compile(new17, 'cell17', 'exec')
    out = []
    for i, c in enumerate(base):
        if i == pos[17]:
            out.append(p029.p026.code_cell(new17))
            out.append(p029.p026.code_cell(CHECK))
        else:
            out.append(c)
    kept = [sha(src(c)) for c in out if not src(c).startswith((TAG, '# [PROP-033 置換'))]
    assert kept == [sha(src(c)) for i, c in enumerate(base) if i != pos[17]], '土台のセルが変わった'
    out = [p029.p026.code_cell(GUARD_CELL)] + out
    for c in out:
        if c['cell_type'] == 'code':
            compile(src(c), 'cell', 'exec')
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p033-a4.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md = dict(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, language='python', kernel_type='notebook',
              is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, keywords=[],
              dataset_sources=DATASETS, kernel_sources=[], competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
              model_sources=[], docker_image=DOCKER)     # src 方式: CPU のみで置く (Web で GPU T4 に切り替える)
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(arm='A+p4', slug=a.slug, base='p029_make_nb --mode submit --rdkit-main 2025.03.6', n_cells_base=len(base), n_cells_out=len(out),
                replaced={'b421_cell17': dict(orig=sha(c17), new=sha(new17))}, added=[sha(src(c)) for c in out if src(c).startswith(TAG)])
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'cell17_orig.py'), 'w').write(c17); open(os.path.join(a.out, 'cell17_a4.py'), 'w').write(new17)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
