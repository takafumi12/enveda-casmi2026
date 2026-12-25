"""PROP-064: 攻めの本線 casmi26-p060-src (fraggap、LB 0.440 の版のコードセル) に PROP-062 のセル (式をまたぐ GLACIER の
1 位入れ替え N0F2 + 健全性) を足した組み合わせ版の提出 NB を作る。

PROP-062 のセル (`p062_make_nb.XF`・`HEALTH`、p062-src と同じ文字列) を stereo 除去セルの直前に足す (p062 と同じ場所)。
土台のセルは無改変 (sha256 で assert)、土台 = push 済み p060-src (build 記録の sha256 と照合)。
usage: .venv/bin/python scripts/p064_make_nb.py --out data/processed/kaggle_push/casmi26-p064-src --slug casmi26-p064-src
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell
from p062_make_nb import XF, HEALTH, TAG, STEREO_HEAD

P060_DIR = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p060-src')
P062_DIR = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p062-src')


def src(c):
    return ''.join(c['source'])


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    nb = json.load(open(os.path.join(P060_DIR, 'casmi26-p060.ipynb')))
    md = json.load(open(os.path.join(P060_DIR, 'kernel-metadata.json')))
    b60 = json.load(open(os.path.join(P060_DIR, 'nb_build.json')))
    cells = nb['cells']
    srcs = [src(c) for c in cells]
    # 土台 = push した p060-src (cell 19 の置換と追加 2 セルの sha256)
    assert b60['replaced']['cell19']['new'] in map(sha, srcs) and all(h in map(sha, srcs) for h in b60['added']), '土台が push した p060-src と違う'
    # PROP-062 のセルは push した p062-src と同じ文字列
    s62 = [src(c) for c in json.load(open(os.path.join(P062_DIR, 'casmi26-p062.ipynb')))['cells']]
    assert XF in s62 and HEALTH in s62, 'p062_make_nb の XF・HEALTH が push した p062-src と違う'
    ist = [i for i, s in enumerate(srcs) if cells[i]['cell_type'] == 'code' and s.startswith(STEREO_HEAD)]
    assert len(ist) == 1, ist
    assert not any(s.startswith(TAG) for s in srcs)
    out = cells[:ist[0]] + [code_cell(XF), code_cell(HEALTH)] + cells[ist[0]:]
    assert [sha(src(c)) for c in out if not src(c).startswith(TAG)] == [sha(s) for s in srcs], '土台のセルが変わった'
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p064.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False)   # src 方式: CPU のみで置く
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(arm='本線 (p060 = p059 + fraggap) + N0F2', slug=a.slug, base='casmi26-p060-src', n_cells_base=len(cells),
                n_cells_out=len(out), added=dict(xf=sha(XF), health=sha(HEALTH)), insert_before=ist[0],
                order=[s.split('\n', 1)[0][:60] for s in (src(c) for c in out) if s.startswith(('# [PROP-060', '# [PROP-062', '# [PROP-059', '# [PROP-042 置換'))])
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
