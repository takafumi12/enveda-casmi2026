"""PROP-060: 攻めの本線 (push 済み casmi26-p059-src = LB 0.440 の版のコードセル) に fraggap を足した提出 NB を作る。

採点経路の変更 (p060_fg.py の文字列、出現数を assert):
  - cell 19 の直前に FG セル (公開 ahmedberatozer/casmi26-v7c-e006-fraggap v1 の code 29 を逐語 + PREFUSION_LISTS の定義 1 行)
  - cell 19: `if ice:` の前に frag の分岐 (C19_OLD → C19_NEW)、counter N_FG_REORDERED の初期化 (CNT_OLD → CNT_NEW)
採点経路の外: PROP-059 の健全性セルの後に PROP-060 の健全性セル (対象分子・frag の点・numba・1 分子の smoke)。
usage: .venv/bin/python scripts/p060_make_nb.py --out data/processed/kaggle_push/casmi26-p060-src --slug casmi26-p060-src
"""
import argparse, difflib, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell
from p060_fg import fg_cell, C19_OLD, C19_NEW, CNT_OLD, CNT_NEW, HEALTH, TAG, SRC_CELL_SHA

P059_DIR = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p059-src')   # LB 0.440 の版の置き場


def src(c):
    return ''.join(c['source'])


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    nb = json.load(open(os.path.join(P059_DIR, 'casmi26-p059.ipynb')))
    md = json.load(open(os.path.join(P059_DIR, 'kernel-metadata.json')))
    built = json.load(open(os.path.join(P059_DIR, 'nb_build.json')))
    cells = nb['cells']
    i19 = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and src(c).startswith('# [PROP-042 置換')]
    ih = [i for i, c in enumerate(cells) if c['cell_type'] == 'code' and src(c).startswith('# [PROP-059 追加]')]
    assert len(i19) == 1 and len(ih) == 1, (i19, ih)
    c19 = src(cells[i19[0]])
    # 土台 = PROP-059 で push した版 (cell 19 と健全性セルの sha256 が build 記録と一致)
    assert sha(c19) == built['replaced']['cell19']['new'] and sha(src(cells[ih[0]])) == built['added'][0], '土台が push した p059-src と違う'
    assert c19.count(C19_OLD) == 1 and c19.count(CNT_OLD) == 1
    n19 = c19.replace(C19_OLD, C19_NEW).replace(CNT_OLD, CNT_NEW)
    fgc = fg_cell()
    for s in (n19, fgc, HEALTH):
        compile(s, 'cell', 'exec')
    out = []
    for i, c in enumerate(cells):
        if i == i19[0]:
            out += [code_cell(fgc), code_cell(n19)]
        elif i == ih[0]:
            out += [c, code_cell(HEALTH)]
        else:
            out.append(c)
    base_kept = [sha(src(c)) for i, c in enumerate(cells) if i != i19[0]]
    kept = [sha(src(c)) for c in out if not src(c).startswith(TAG) and src(c) != n19]
    assert kept == base_kept, '土台のセルが変わった'
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p060.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False)   # src 方式: CPU のみで置く
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    diff = ''.join(difflib.unified_diff(c19.splitlines(True), n19.splitlines(True), 'p059_cell19', 'p060_cell19'))
    open(os.path.join(a.out, 'diff_vs_p059.txt'), 'w').write(diff)
    open(os.path.join(a.out, 'fg_cell.py'), 'w').write(fgc)
    info = dict(arm='A+p4+q1q2+mf+fg', slug=a.slug, base='casmi26-p059-src (LB 0.440 の版のコードセル)', n_cells_base=len(cells),
                n_cells_out=len(out), replaced={'cell19': dict(orig=sha(c19), new=sha(n19))}, added=[sha(fgc), sha(HEALTH)],
                fg_src_cell_sha256=SRC_CELL_SHA)
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
