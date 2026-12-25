"""PROP-068: 攻めの本線 casmi26-p064-src (LB 0.440 の版のコードセル) に rank2 の 2 セル (`p068_r2.R2`・`HEALTH`) を足した提出 NB を作る。

置き場所 = PROP-062 の XF 健全性セルの後・stereo 除去セル (`# [PROP-026 追加] 採点経路の唯一の改変`) の直前。
土台のセルは無改変 (sha256 で assert)、土台 = push 済み p064-src (build 記録の sha256 と照合)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p068_make_nb.py --out data/processed/kaggle_push/casmi26-p068-src --slug casmi26-p068-src
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell
from p062_make_nb import HEALTH as P62_HEALTH, STEREO_HEAD
from p068_r2 import R2, HEALTH, TAG

P064_DIR = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p064-src')


def src(c):
    return ''.join(c['source'])


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    assert os.path.abspath(a.out) != os.path.abspath(P064_DIR), '土台の dir に書かない'
    nb = json.load(open(os.path.join(P064_DIR, 'casmi26-p064.ipynb')))
    md = json.load(open(os.path.join(P064_DIR, 'kernel-metadata.json')))
    b64 = json.load(open(os.path.join(P064_DIR, 'nb_build.json')))
    cells = nb['cells']
    srcs = [src(c) for c in cells]
    # 土台 = push した p064-src (追加 2 セルの sha256)
    assert all(h in map(sha, srcs) for h in b64['added'].values()), '土台が push した p064-src と違う'
    ist = [i for i, s in enumerate(srcs) if cells[i]['cell_type'] == 'code' and s.startswith(STEREO_HEAD)]
    assert len(ist) == 1, ist
    assert srcs[ist[0] - 1] == P62_HEALTH, 'stereo 除去の直前が PROP-062 の健全性セルでない'
    assert not any(s.startswith(TAG) for s in srcs)
    out = cells[:ist[0]] + [code_cell(R2), code_cell(HEALTH)] + cells[ist[0]:]
    assert [sha(src(c)) for c in out if not src(c).startswith(TAG)] == [sha(s) for s in srcs], '土台のセルが変わった'
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p068.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False)   # src 方式: CPU のみで置く
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(arm='本線 (p064 = p059 + fraggap + N0F2) + rank2', slug=a.slug, base='casmi26-p064-src', n_cells_base=len(cells),
                n_cells_out=len(out), added=dict(r2=sha(R2), health=sha(HEALTH)), insert_before=ist[0],
                order=[s.split('\n', 1)[0][:60] for s in (src(c) for c in out[ist[0] - 2:ist[0] + 4])])
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
