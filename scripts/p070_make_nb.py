"""PROP-070: 攻めの本線 casmi26-p068-src (LB 0.442 の版のコードセル) の昇格の条件 rel > 250 を 150 に替え、健全性セルを足した提出 NB を作る。

変える場所 (文字列は scripts/p070_rel.py):
  - code 11 (cell 17、採点経路) の昇格条件 / code 12 (A+p4 の配線検査、commit だけ) の数え
  - 健全性セル (p070_rel.HEALTH) を code 12 の直後 (fraggap の前) に
他のセルは無改変 (sha256 で assert)、土台 = push 済み p068-src (build 記録の sha256 と照合)。
定数の証明 (設計レビュー R5): 出力 NB の code 11 に `(rel > 150.0)` 1 回・`(rel > 250.0)` 0 回、code 12 に `_rel > 150.0` 2 回・`_rel > 250.0` 0 回。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p070_make_nb.py --out data/processed/kaggle_push/casmi26-p070-src --slug casmi26-p070-src
"""
import argparse, ast, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell
from p070_rel import TAG, C11_OLD, C11_NEW, C12_OLD, C12_NEW, C11_HEAD, C12_HEAD, HEALTH

P068_DIR = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p068-src')


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def strip_comments(code):
    return ast.dump(ast.parse(code))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    assert os.path.abspath(a.out) != os.path.abspath(P068_DIR), '土台の dir に書かない'
    nb = json.load(open(os.path.join(P068_DIR, 'casmi26-p068.ipynb')))
    md = json.load(open(os.path.join(P068_DIR, 'kernel-metadata.json')))
    b68 = json.load(open(os.path.join(P068_DIR, 'nb_build.json')))
    cells = nb['cells']
    srcs = [src(c) for c in cells]
    assert all(h in map(sha, srcs) for h in b68['added'].values()), '土台が push した p068-src と違う'
    assert not any(s.startswith(TAG) for s in srcs)
    i11 = [i for i, s in enumerate(srcs) if cells[i]['cell_type'] == 'code' and s.startswith(C11_HEAD)]
    i12 = [i for i, s in enumerate(srcs) if cells[i]['cell_type'] == 'code' and s.startswith(C12_HEAD)]
    assert len(i11) == 1 and len(i12) == 1 and i12[0] == i11[0] + 1, (i11, i12)
    i11, i12 = i11[0], i12[0]
    s11, s12 = srcs[i11], srcs[i12]
    assert s11.count(C11_OLD) == 1 and s12.count(C12_OLD) == 1
    n11, n12 = s11.replace(C11_OLD, C11_NEW), s12.replace(C12_OLD, C12_NEW)
    # 定数の証明
    assert n11.count('(rel > 150.0)') == 1 and n11.count('(rel > 250.0)') == 0, 'code 11 の閾値'
    assert n12.count('_rel > 150.0') == 2 and n12.count('_rel > 250.0') == 0, 'code 12 の閾値'
    # gate 0 の r150 arm (p070_gate0.py は code 11 の '(rel > 250.0)' を '(rel > 150.0)' に置換) とコメントを除いて同じ
    assert strip_comments(n11) == strip_comments(s11.replace('(rel > 250.0)', '(rel > 150.0)')), 'gate 0 の r150 と意味が違う'
    out = []
    for i, c in enumerate(cells):
        if i == i11:
            c = dict(c, source=n11)
        elif i == i12:
            c = dict(c, source=n12)
        out.append(c)
        if i == i12:
            out.append(code_cell(HEALTH))
    # 土台の他のセルは無改変
    keep = [sha(src(c)) for j, c in enumerate(out) if not src(c).startswith(TAG)]
    ref = [sha(s) for s in srcs]
    ref[i11], ref[i12] = sha(n11), sha(n12)
    assert keep == ref, '土台のセルが変わった'
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p070.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False)   # src 方式: CPU のみで置く
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(arm='本線 (p068 = p064 + rank2) + rel150', slug=a.slug, base='casmi26-p068-src', n_cells_base=len(cells),
                n_cells_out=len(out), changed=dict(code11=sha(n11), code12=sha(n12)), added=dict(health=sha(HEALTH)),
                insert_after=i12, order=[src(c).split('\n', 1)[0][:60] for c in out[i11:i12 + 3]])
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
