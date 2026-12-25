"""PROP-029: 公開 lszlst/casmi26-b421 (= b420 + cell 19 の ICE も止める) の複製 NB を作る。

足すセルは PROP-026 (scripts/p026_make_nb.py) と同じ。違いは 2 点だけ:
  - 元の NB が b421 (b420 との差は cell 15 の注釈と cell 19 の CELL19_ICE=False。元の 21 セルは sha256 で無改変を assert)
  - 健全性の「融合後の ICE 並べ替え」の検査: b421 では cell 19 の n_ice は GLACIER だけの並べ替えを数える
    (rerank_multi に ice={} を渡すと ICE の列は使われない)。CELL19_ICE が False で、n_ice が GLACIER の採点分子数以下であることを見る
usage: .venv/bin/python scripts/p029_make_nb.py --mode {submit,fullsmoke} --out <dir> --rdkit-main 2025.03.6
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p026_make_nb as p026

SRC = os.path.join(ROOT, 'data/external/pub420/casmi26-b421/casmi26-b421.ipynb')
SRC_NB_SHA = 'c07be4d6f0a842abd990dfe7d2792d3a38fe34a0c9271ce9ce3c3254bc86bfa1'   # 2026-10-07 に pull した b421 (作者の 1 版目)
N_CELLS, IDX_SMOKE, IDX_MERGE = p026.N_CELLS, p026.IDX_SMOKE, p026.IDX_MERGE

_OLD_ICE_CHECK = "if _n_ice < 0.5 * max(_H['ice_n_scored'] or 0, 1): _bad.append(f'融合後の ICE 並べ替えが少ない ({_n_ice})')\n"
_NEW_ICE_CHECK = """# [PROP-029] b421 は cell 19 の ICE を止める (CELL19_ICE=False)。n_ice は GLACIER だけの並べ替えの分子数になる
_H['cell19_ice'] = bool(CELL19_ICE)
if CELL19_ICE: _bad.append('CELL19_ICE が True (b421 では False のはず)')
if _n_ice > (_H['gl_n_scored'] or 0): _bad.append(f'融合後の並べ替え ({_n_ice}) が GLACIER の採点分子数を超える = ICE が効いている')
if (_H['gl_n_scored'] or 0) >= 10 and _n_ice <= 0: _bad.append('融合後の GLACIER 並べ替えが 0')
"""
assert p026.HEALTH_CELL.count(_OLD_ICE_CHECK) == 1
HEALTH_CELL = p026.HEALTH_CELL.replace(_OLD_ICE_CHECK, _NEW_ICE_CHECK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['submit', 'fullsmoke'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rdkit-main', required=True, help='主プロセスに入るべき rdkit の版の接頭辞 (例 2025.03.6)')
    a = ap.parse_args()
    raw = open(SRC, 'rb').read()
    assert hashlib.sha256(raw).hexdigest() == SRC_NB_SHA, '元の b421 NB が pull した版と違う'
    nb = json.loads(raw)
    cells = nb['cells']
    assert len(cells) == N_CELLS, len(cells)
    assert 'SMOKE switch' in ''.join(cells[IDX_SMOKE]['source'])
    assert 'gated PubChem merge' in ''.join(cells[IDX_MERGE]['source'])
    assert 'CELL19_ICE = False' in ''.join(cells[19]['source'])
    src_sha = [hashlib.sha256(''.join(c['source']).encode()).hexdigest() for c in cells]
    new = []
    for i, c in enumerate(cells):
        if c['cell_type'] == 'code':
            c = dict(c, outputs=[], execution_count=None)
        if i == IDX_SMOKE:
            new.append(p026.code_cell(p026.CONF_CELL.format(rdkit=a.rdkit_main)))
            if a.mode == 'fullsmoke':
                new.append(p026.code_cell(p026.FULL_CELL))
        if i == IDX_MERGE:
            new.append(p026.code_cell(p026.IDS_CELL))
        new.append(c)
    new.append(p026.code_cell(p026.STEREO_CELL))
    new.append(p026.code_cell(HEALTH_CELL))
    kept = [hashlib.sha256(''.join(c['source']).encode()).hexdigest() for c in new if not ''.join(c['source']).startswith('# [PROP-026 追加')]
    assert kept == src_sha, '元のセルが変わった'
    nb['cells'] = new
    assert nb['metadata'].get('language_info', {}).get('name', '') in ('', 'python'), nb['metadata']
    nb['metadata'].pop('language_info', None)   # PROP-026 と同じ (language_info があると起動直後に ERROR になった)
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p029-b421.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    info = dict(src=os.path.relpath(SRC, ROOT), src_sha256=SRC_NB_SHA, mode=a.mode,
                rdkit_main=a.rdkit_main, n_cells_src=len(cells), n_cells_out=len(new), src_cell_sha256=src_sha)
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != 'src_cell_sha256'}))


if __name__ == '__main__':
    main()
